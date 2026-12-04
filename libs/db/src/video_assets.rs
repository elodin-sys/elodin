//! Swap recorded video message logs for imported MP4 assets.
//!
//! `elodin upload` packages the source database with this overlay on top: each
//! converted `msgs/<id>` log is left out, and `assets/videos/<name>.mp4` plus
//! the frame-index component `<name>` (see [`crate::import_video`]) take its
//! place. The source is opened read-only and never modified.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use impeller::types::{ComponentId, PacketId, PrimType, Timestamp, msg_id};
use impeller_wkt::{ComponentMetadata, DbConfig};
use muxide::api::{MuxerBuilder, VideoCodec};
use muxide::codec::h264::is_h264_keyframe;
use openh264::decoder::Decoder;
use openh264::formats::YUVSource;
use re_mp4::{Mp4, StsdBoxContent, TrackKind};
use rtsp_ingest::annexb::{AnnexBConverter, ParameterSets};

use crate::export_videos::{
    self, FrameSelector, SensorEncoder, VideoTimestampStream, export_one_capped,
    sensor_camera_export_fps, starts_with_start_code,
};
use crate::import_video::write_frame_index;
use crate::msg_log::MsgLog;
use crate::{Component, ComponentSchema, DB, Error, MetadataExt, State};

/// The editor keeps showing a message-log frame for up to this long.
const FRAME_HOLD_US: i64 = 2_000_000;
/// Frame rate written for H.264 whose SPS has no timing, as `export-videos` does.
const DEFAULT_FPS: u32 = 30;

#[derive(Debug)]
pub struct Converted {
    /// Stream, frame-index component, and asset file stem.
    pub name: String,
    pub frames: usize,
    /// Source paths the overlay replaces, relative to the database root.
    pub replaces: Vec<PathBuf>,
}

/// Write an MP4 asset and a frame index under `overlay` for each video message
/// log in `source`, plus `db_state` when a raw sensor camera becomes H.264.
///
/// `portable` vets each asset path, relative to the database root. A stream
/// that cannot be capped fails the conversion.
pub fn convert(
    source: &Path,
    overlay: &Path,
    max_fps: u32,
    portable: impl Fn(&str) -> bool,
) -> Result<Vec<Converted>, Error> {
    if max_fps == 0 {
        return Err(invalid("upload video frame rate must be positive"));
    }
    let mut rollback = OverlayRollback(Some(overlay.to_path_buf()));
    let result = (|| {
        let db = DB::open_read_only(source.to_path_buf())?;
        let schematic_names = db
            .read_active_schematic()
            .map(|content| export_videos::video_name_map_from_schematic(&content))
            .unwrap_or_default();
        let recording_end = db.last_updated.latest().0;
        let videos = overlay.join("assets").join("videos");
        std::fs::create_dir_all(&videos)?;
        let staging = DB::create(overlay.to_path_buf())?;
        let mut converted = Vec::new();
        let mut camera_updates = HashMap::new();
        db.with_state(|state| -> Result<(), Error> {
            staging.with_state_mut(|staging| {
                staging.next_component_creation_index = state.next_component_creation_index;
            });
            let cameras = export_videos::sensor_cameras(state);
            let mut assets: Vec<_> = state
                .component_metadata
                .values()
                .filter(|metadata| metadata.video_asset().is_some())
                .cloned()
                .collect();
            assets.sort_by(|left, right| {
                left.name
                    .cmp(&right.name)
                    .then_with(|| left.component_id.cmp(&right.component_id))
            });
            let mut asset_keys = HashMap::new();
            for metadata in &assets {
                let key = metadata.video_asset().expect("video.asset was filtered");
                if let Some(owner) =
                    asset_keys.insert(key.to_ascii_lowercase(), metadata.name.clone())
                {
                    return Err(invalid(format!(
                        "{} and {} share video asset {key}",
                        owner, metadata.name
                    )));
                }
            }
            let shadowed: HashSet<_> = assets.iter().map(|asset| asset.name.clone()).collect();
            let mut names: HashSet<_> = assets
                .iter()
                .map(|asset| asset.name.to_ascii_lowercase())
                .collect();
            for metadata in assets {
                let asset_name = metadata.name.clone();
                let component = state.get_component(metadata.component_id).ok_or_else(|| {
                    invalid(format!(
                        "{}: video asset has no frame-index component",
                        metadata.name
                    ))
                })?;
                if let Some(frames) = cap_imported_asset(
                    source, &staging, component, &metadata, overlay, max_fps, &portable,
                )? {
                    let key = metadata
                        .video_asset()
                        .expect("video.asset was filtered")
                        .to_string();
                    converted.push(Converted {
                        name: metadata.name,
                        frames,
                        replaces: vec![
                            Path::new("assets").join(&key),
                            PathBuf::from(metadata.component_id.to_string()),
                        ],
                    });
                }
                if let Some(camera) = cameras
                    .values()
                    .find(|camera| camera.camera_name == asset_name)
                {
                    camera_updates.insert(
                        asset_name,
                        (
                            false,
                            sensor_camera_export_fps(camera, DEFAULT_FPS).min(max_fps as f32),
                        ),
                    );
                }
            }
            for (packet_id, name, msg_log) in
                export_videos::named_logs(state, &cameras, &schematic_names)
            {
                let camera = cameras.get(&packet_id);
                let video = match camera {
                    Some(camera) => !camera.render_local,
                    None => schematic_names.contains_key(&packet_id) || holds_annexb(msg_log),
                };
                if !video || msg_log.timestamps().is_empty() || shadowed.contains(&name) {
                    continue;
                }
                if let Some(reason) = refusal(
                    state, source, packet_id, msg_log, &name, &portable, &mut names,
                ) {
                    return Err(invalid(format!("{name}: {reason}")));
                }
                let asset = videos.join(format!("{name}.mp4"));
                let frames = complete(export_one_capped(
                    msg_log,
                    &name,
                    &videos,
                    DEFAULT_FPS,
                    camera,
                    max_fps,
                    &mut io::sink(),
                ))
                .map_err(|reason| invalid(format!("{name}: {reason}")))
                .inspect_err(|_| {
                    let _ = std::fs::remove_file(&asset);
                })?;
                write_frame_index(
                    &staging,
                    &name,
                    format!("videos/{name}.mp4"),
                    index_samples(msg_log.timestamps(), &frames, recording_end),
                )?;
                if let Some(camera) = camera {
                    camera_updates.insert(
                        name.clone(),
                        (
                            camera.format != "h264",
                            sensor_camera_export_fps(camera, DEFAULT_FPS).min(max_fps as f32),
                        ),
                    );
                }
                converted.push(Converted {
                    frames: frames.len(),
                    replaces: vec![
                        Path::new("msgs").join(u16::from_le_bytes(packet_id).to_string()),
                    ],
                    name,
                });
            }
            Ok(())
        })?;
        staging.flush_all()?;
        drop(staging);

        let db_state = overlay.join("db_state");
        if camera_updates.is_empty() {
            std::fs::remove_file(db_state)?;
        } else {
            let mut config = DbConfig::read(source.join("db_state"))?;
            if let Some(json) = config.metadata.get_mut("sensor_cameras") {
                *json = capped_cameras(json, &camera_updates)?;
            }
            config.write(db_state)?;
        }
        Ok(converted)
    })();
    if result.is_ok() {
        rollback.0 = None;
    }
    result
}

struct OverlayRollback(Option<PathBuf>);

impl Drop for OverlayRollback {
    fn drop(&mut self) {
        if let Some(path) = self.0.take() {
            let _ = std::fs::remove_dir_all(path);
        }
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Io(io::Error::new(io::ErrorKind::InvalidData, message.into()))
}

struct ImportedSample {
    offset: u64,
    size: u64,
}

struct ImportedVideo {
    width: u32,
    height: u32,
    nal_length_size: usize,
    sps: Vec<u8>,
    pps: Vec<u8>,
    samples: Vec<ImportedSample>,
    auxiliary_tracks: bool,
}

struct FrameIndex {
    rows: Vec<(Timestamp, i64)>,
    frame_timestamps: Vec<i64>,
}

fn cap_imported_asset(
    source: &Path,
    staging: &DB,
    component: &Component,
    metadata: &ComponentMetadata,
    overlay: &Path,
    max_fps: u32,
    portable: impl Fn(&str) -> bool,
) -> Result<Option<usize>, Error> {
    let key = metadata.video_asset().expect("video.asset was filtered");
    let relative_path = format!("assets/{key}");
    if !portable(&relative_path) {
        return Err(invalid(format!(
            "{}: nonportable video asset path {relative_path}",
            metadata.name
        )));
    }
    if component.component_id != metadata.component_id {
        return Err(invalid(format!(
            "{}: video asset metadata points at the wrong component",
            metadata.name
        )));
    }
    let source_path = source.join("assets").join(key);
    let video = read_imported_video(&source_path, &metadata.name)?;
    let FrameIndex {
        rows,
        frame_timestamps,
    } = frame_index_rows(component, video.samples.len(), &metadata.name)?;
    let mut selector = FrameSelector::new(max_fps);
    let selected: Vec<_> = rows
        .iter()
        .filter_map(|(timestamp, index)| {
            if *index == -1 {
                selector = FrameSelector::new(max_fps);
                return None;
            }
            selector
                .select(timestamp.0)
                .then_some(usize::try_from(*index).expect("frame index was validated"))
        })
        .collect();
    if selected.len() == video.samples.len() {
        return Ok(None);
    }
    if video.auxiliary_tracks {
        return Err(invalid(format!(
            "{}: over-cap video asset has auxiliary tracks",
            metadata.name
        )));
    }

    let output_path = overlay.join("assets").join(key);
    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    transcode_imported(
        &source_path,
        &output_path,
        &video,
        &frame_timestamps,
        &selected,
        max_fps,
        &metadata.name,
    )?;
    let selected_set: HashMap<_, _> = selected
        .iter()
        .enumerate()
        .map(|(new, &old)| (old, new as i64))
        .collect();
    let replacement_rows = rows.into_iter().filter_map(|(timestamp, value)| {
        if value == -1 {
            Some((timestamp, value))
        } else {
            selected_set
                .get(&(value as usize))
                .copied()
                .map(|new| (timestamp, new))
        }
    });
    write_replacement_index(staging, component, metadata, replacement_rows)?;
    Ok(Some(selected.len()))
}

fn read_imported_video(path: &Path, name: &str) -> Result<ImportedVideo, Error> {
    let file_len = std::fs::metadata(path)?.len();
    let mp4 = Mp4::read(std::io::BufReader::new(File::open(path)?), file_len)
        .map_err(|error| invalid(format!("{name}: {error}")))?;
    if !mp4.moofs.is_empty() {
        return Err(invalid(format!(
            "{name}: fragmented video assets are not supported"
        )));
    }
    let track = mp4
        .tracks()
        .values()
        .find(|track| track.kind == Some(TrackKind::Video))
        .ok_or_else(|| invalid(format!("{name}: video asset has no video track")))?;
    let auxiliary_tracks = mp4.tracks().len() > 1;
    let StsdBoxContent::Avc1(avc1) = &track.trak(&mp4).mdia.minf.stbl.stsd.contents else {
        return Err(invalid(format!("{name}: video asset is not H.264")));
    };
    if track.timescale == 0 || track.samples.is_empty() {
        return Err(invalid(format!("{name}: video asset has no frames")));
    }
    let mut previous_pts = None;
    let mut samples = Vec::with_capacity(track.samples.len());
    for (index, sample) in track.samples.iter().enumerate() {
        if sample.id as usize != index
            || sample
                .offset
                .checked_add(sample.size)
                .is_none_or(|end| end > file_len)
        {
            return Err(invalid(format!(
                "{name}: video asset sample table is invalid"
            )));
        }
        if previous_pts.is_some_and(|previous| sample.composition_timestamp <= previous) {
            return Err(invalid(format!(
                "{name}: video frames are missing or stored out of display order"
            )));
        }
        previous_pts = Some(sample.composition_timestamp);
        samples.push(ImportedSample {
            offset: sample.offset,
            size: sample.size,
        });
    }
    let avcc = &avc1.avcc.contents;
    Ok(ImportedVideo {
        width: u32::from(avc1.width),
        height: u32::from(avc1.height),
        nal_length_size: usize::from(avcc.length_size_minus_one) + 1,
        sps: avcc
            .sequence_parameter_sets
            .first()
            .map(|nal| nal.bytes.clone())
            .unwrap_or_default(),
        pps: avcc
            .picture_parameter_sets
            .first()
            .map(|nal| nal.bytes.clone())
            .unwrap_or_default(),
        samples,
        auxiliary_tracks,
    })
}

fn frame_index_rows(
    component: &Component,
    sample_count: usize,
    name: &str,
) -> Result<FrameIndex, Error> {
    if component.schema != ComponentSchema::new(PrimType::I64, &[]) {
        return Err(invalid(format!(
            "{name}: video frame index is not scalar i64"
        )));
    }
    let (timestamps, data) = component
        .time_series
        .get_range(&(Timestamp(i64::MIN)..Timestamp(i64::MAX)))
        .ok_or_else(|| invalid(format!("{name}: video frame index is empty")))?;
    let (values, remainder) = data.as_chunks::<8>();
    if !remainder.is_empty() || values.len() != timestamps.len() {
        return Err(invalid(format!("{name}: video frame index is corrupt")));
    }
    if !timestamps.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(invalid(format!(
            "{name}: video frame index timestamps go backwards or repeat"
        )));
    }
    let mut rows = Vec::with_capacity(timestamps.len());
    let mut frame_timestamps = Vec::with_capacity(sample_count);
    for (&timestamp, value) in timestamps.iter().zip(values) {
        let value = i64::from_le_bytes(*value);
        if value == -1 {
            rows.push((timestamp, value));
            continue;
        }
        let index = usize::try_from(value)
            .map_err(|_| invalid(format!("{name}: video frame index contains {value}")))?;
        if index != frame_timestamps.len() {
            return Err(invalid(format!(
                "{name}: video frame indices are not contiguous"
            )));
        }
        frame_timestamps.push(timestamp.0);
        rows.push((timestamp, value));
    }
    if frame_timestamps.len() != sample_count {
        return Err(invalid(format!(
            "{name}: video frame index has {} frames for {sample_count} MP4 samples",
            frame_timestamps.len()
        )));
    }
    Ok(FrameIndex {
        rows,
        frame_timestamps,
    })
}

fn transcode_imported(
    source: &Path,
    output: &Path,
    video: &ImportedVideo,
    timestamps: &[i64],
    selected: &[usize],
    fps: u32,
    name: &str,
) -> Result<(), Error> {
    let selected_count = selected.len();
    let result = (|| {
        let mut source = File::open(source)?;
        let file = File::create(output)?;
        let converter =
            AnnexBConverter::new(ParameterSets::new(video.sps.clone(), video.pps.clone()))
                .with_nal_length_size(video.nal_length_size)
                .map_err(|error| invalid(format!("{name}: {error}")))?;
        let mut decoder = Decoder::new().map_err(|error| invalid(format!("{name}: {error}")))?;
        let mut encoder = SensorEncoder::new(video.width, video.height, fps as f32)?;
        let mut muxer = MuxerBuilder::new(file)
            .video(VideoCodec::H264, video.width, video.height, f64::from(fps))
            .with_fast_start(true)
            .build()
            .map_err(|error| invalid(format!("{name}: muxide: {error}")))?;
        let first_timestamp = timestamps[selected[0]];
        let mut selected_frames = selected.iter().copied().peekable();
        for (index, sample) in video.samples.iter().enumerate() {
            source.seek(SeekFrom::Start(sample.offset))?;
            let size = usize::try_from(sample.size)
                .map_err(|_| invalid(format!("{name}: video sample does not fit in memory")))?;
            let mut avcc = vec![0; size];
            source.read_exact(&mut avcc)?;
            let annexb = converter
                .convert(&avcc)
                .map_err(|error| invalid(format!("{name}: sample {index}: {error}")))?;
            let decoded = decoder
                .decode(&annexb)
                .map_err(|error| invalid(format!("{name}: sample {index}: {error}")))?
                .ok_or_else(|| invalid(format!("{name}: sample {index} did not decode")))?;
            if decoded.dimensions() != (video.width as usize, video.height as usize) {
                return Err(invalid(format!(
                    "{name}: sample {index} changed resolution"
                )));
            }
            if selected_frames.peek().copied() != Some(index) {
                continue;
            }
            selected_frames.next();
            let annexb = encoder.encode_frame(&decoded)?;
            if annexb.is_empty() {
                return Err(invalid(format!("{name}: sample {index} did not encode")));
            }
            let pts_secs =
                (i128::from(timestamps[index]) - i128::from(first_timestamp)) as f64 / 1_000_000.0;
            muxer
                .write_video(pts_secs, &annexb, is_h264_keyframe(&annexb))
                .map_err(|error| invalid(format!("{name}: muxide: {error}")))?;
        }
        let delayed = decoder
            .flush_remaining()
            .map_err(|error| invalid(format!("{name}: decoder flush: {error}")))?;
        if selected_frames.next().is_some() || !delayed.is_empty() {
            return Err(invalid(format!(
                "{name}: frames are missing or stored out of display order"
            )));
        }
        muxer
            .finish_with_stats()
            .map_err(|error| invalid(format!("{name}: muxide: {error}")))?;
        if read_imported_video(output, name)?.samples.len() != selected_count {
            return Err(invalid(format!(
                "{name}: converted MP4 sample count does not match its index"
            )));
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(output);
    }
    result
}

fn write_replacement_index(
    staging: &DB,
    source: &Component,
    metadata: &ComponentMetadata,
    rows: impl IntoIterator<Item = (Timestamp, i64)>,
) -> Result<(), Error> {
    staging.with_state_mut(|state| -> Result<(), Error> {
        state.set_component_metadata(metadata.clone(), &staging.path)?;
        state.insert_component_with_start_timestamp(
            metadata.component_id,
            source.schema.clone(),
            *source.time_series.index_extra(),
            &staging.path,
        )?;
        let component = state
            .get_component(metadata.component_id)
            .expect("replacement component was just inserted");
        for (timestamp, value) in rows {
            component
                .time_series
                .push_buf(timestamp, &value.to_le_bytes())?;
        }
        Ok(())
    })
}

/// Why log `packet_id` cannot become `assets/videos/<name>.mp4`, if it cannot.
fn refusal(
    state: &State,
    source: &Path,
    packet_id: PacketId,
    msg_log: &MsgLog,
    name: &str,
    portable: impl Fn(&str) -> bool,
    names: &mut HashSet<String>,
) -> Option<String> {
    let asset = format!("assets/videos/{name}.mp4");
    if msg_id(name) != packet_id {
        return Some("no video_stream names this message log".into());
    }
    // Messages are looked up by timestamp, so a repeat would show the wrong frame.
    if !msg_log.timestamps().is_sorted_by(|a, b| a < b) {
        return Some("its timestamps go backwards or repeat".into());
    }
    if name.contains(['/', '\\', '\0']) || !portable(&asset) {
        return Some(format!("{asset} is not a portable path"));
    }
    if !names.insert(name.to_ascii_lowercase()) {
        return Some("another stream has this name in a different case".into());
    }
    let id = ComponentId::new(name);
    if state.get_component(id).is_some() || state.get_component_metadata(id).is_some() {
        return Some(format!("a component named {name} already exists"));
    }
    if source.join(&asset).exists() {
        return Some(format!("{asset} already exists"));
    }
    None
}

/// Timestamps of a complete capped export.
fn complete(export: Result<Option<VideoTimestampStream>, Error>) -> Result<Vec<i64>, String> {
    match export {
        Ok(Some(export)) if export.skipped_malformed_frames > 0 => Err(format!(
            "{} frame(s) are malformed",
            export.skipped_malformed_frames
        )),
        Ok(Some(export)) if export.skipped_missing_frames > 0 => Err(format!(
            "{} frame(s) are missing",
            export.skipped_missing_frames
        )),
        Ok(Some(export)) => Ok(export.frame_timestamps_us),
        Ok(None) => Err("no decodable frames".into()),
        Err(err) => Err(err.to_string()),
    }
}

/// True when the first message starts with an Annex B start code.
fn holds_annexb(msg_log: &MsgLog) -> bool {
    msg_log
        .timestamps()
        .first()
        .and_then(|&timestamp| msg_log.get(timestamp))
        .is_some_and(|payload| starts_with_start_code(&payload))
}

/// Frame `i` from its message timestamp on, and `-1` where the message log
/// shows no frame: before the first exported frame, and [`FRAME_HOLD_US`] after
/// a frame when neither the next frame nor the recording end comes sooner.
fn index_samples(messages: &[Timestamp], frames: &[i64], end: i64) -> Vec<(Timestamp, i64)> {
    let mut samples = Vec::with_capacity(frames.len() + 2);
    if let (Some(first_message), Some(&first_frame)) = (messages.first(), frames.first())
        && first_message.0 < first_frame
    {
        samples.push((*first_message, -1));
    }
    for (index, &at) in frames.iter().enumerate() {
        samples.push((Timestamp(at), index as i64));
        let next = frames.get(index + 1).copied().unwrap_or(end);
        if next.saturating_sub(at) > FRAME_HOLD_US {
            samples.push((Timestamp(at + FRAME_HOLD_US), -1));
        }
    }
    samples
}

/// Apply upload-only format and frame-rate changes without dropping unknown fields.
fn capped_cameras(json: &str, updates: &HashMap<String, (bool, f32)>) -> Result<String, Error> {
    let mut cameras: serde_json::Value = serde_json::from_str(json).map_err(io::Error::other)?;
    for camera in cameras.as_array_mut().into_iter().flatten() {
        let Some((change_format, fps)) = camera
            .get("camera_name")
            .and_then(|name| name.as_str())
            .and_then(|name| updates.get(name))
        else {
            continue;
        };
        if *change_format {
            camera["format"] = "h264".into();
        }
        camera["fps"] = serde_json::Number::from_f64(f64::from(*fps))
            .ok_or_else(|| invalid("invalid capped sensor camera frame rate"))?
            .into();
    }
    Ok(serde_json::to_string(&cameras).map_err(io::Error::other)?)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use impeller_wkt::{MsgMetadata, SensorCameraConfig, opaque_bytes_msg_schema};

    use super::*;
    use crate::export_videos::rgba_to_i420;
    use crate::video_frames::VideoFrames;

    const SIDE: usize = 32;

    fn camera(name: &str, format: &str) -> SensorCameraConfig {
        SensorCameraConfig {
            camera_name: name.into(),
            width: SIDE as u32,
            height: SIDE as u32,
            format: format.into(),
            fps: 30.0,
            ..Default::default()
        }
    }

    fn rgba(step: usize) -> Vec<u8> {
        (0..SIDE * SIDE)
            .flat_map(|i| {
                let (x, y) = (i % SIDE, i / SIDE);
                [(x * 6 + step * 2) as u8, (y * 6 + step) as u8, 128, 255]
            })
            .collect()
    }

    fn gray(step: usize) -> Vec<u8> {
        (0..SIDE * SIDE)
            .map(|i| ((i % SIDE) * 4 + (i / SIDE) * 2 + step * 3) as u8)
            .collect()
    }

    fn gray_as_rgba(step: usize) -> Vec<u8> {
        gray(step).iter().flat_map(|&v| [v, v, v, 255]).collect()
    }

    /// Mean absolute difference over the color channels.
    fn color_error(decoded: &[u8], expected: &[u8]) -> f64 {
        let (decoded, _) = decoded.as_chunks::<4>();
        let (expected, _) = expected.as_chunks::<4>();
        let total: u64 = decoded
            .iter()
            .zip(expected)
            .flat_map(|(d, e)| (0..3).map(move |c| u64::from(d[c].abs_diff(e[c]))))
            .sum();
        total as f64 / (expected.len() * 3) as f64
    }

    /// Every file under `dir` as upload sends it, with append logs compacted.
    fn files(dir: &Path) -> BTreeMap<PathBuf, Vec<u8>> {
        let mut files = BTreeMap::new();
        let mut stack = vec![dir.to_path_buf()];
        while let Some(next) = stack.pop() {
            for entry in std::fs::read_dir(next).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    stack.push(path);
                    continue;
                }
                let name = path.file_name().unwrap().to_str().unwrap();
                let bytes = if crate::compact::is_append_log_file(name) {
                    let len = crate::compact::compacted_file_len(&path).unwrap();
                    let mut bytes = vec![0; len as usize];
                    io::Read::read_exact(&mut std::fs::File::open(&path).unwrap(), &mut bytes)
                        .unwrap();
                    bytes
                } else {
                    std::fs::read(&path).unwrap()
                };
                files.insert(path.strip_prefix(dir).unwrap().to_path_buf(), bytes);
            }
        }
        files
    }

    /// The database a download of the upload would hold.
    fn uploaded(source: &Path, overlay: &Path, converted: &[Converted]) -> tempfile::TempDir {
        let mut merged = files(source);
        merged.retain(|path, _| {
            !converted
                .iter()
                .any(|converted| converted.replaces.iter().any(|root| path.starts_with(root)))
        });
        merged.extend(files(overlay));
        let dir = tempfile::tempdir().unwrap();
        for (path, bytes) in merged {
            let path = dir.path().join(path);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, bytes).unwrap();
        }
        dir
    }

    fn names(converted: &[Converted]) -> Vec<&str> {
        converted.iter().map(|c| c.name.as_str()).collect()
    }

    fn time_range(db: &DB) -> (Timestamp, Timestamp) {
        (db.earliest_timestamp.latest(), db.last_updated.latest())
    }

    /// A database whose `db_state` sets no start time, so the range comes from the data.
    fn create(path: &Path, cameras: &serde_json::Value) -> DB {
        let db = DB::create(path.to_path_buf()).unwrap();
        db.with_state_mut(|state| {
            state
                .db_config
                .metadata
                .insert("sensor_cameras".into(), cameras.to_string())
        });
        db.save_db_state().unwrap();
        db
    }

    fn encoded_frames(count: usize, fps: f32) -> Vec<Vec<u8>> {
        let mut encoder = SensorEncoder::new(SIDE as u32, SIDE as u32, fps).unwrap();
        (0..count)
            .map(|step| {
                let yuv = rgba_to_i420(&rgba(step), SIDE, SIDE).unwrap();
                encoder.encode_frame(&yuv).unwrap()
            })
            .collect()
    }

    fn write_clip(path: &Path, frames: &[Vec<u8>], fps: u32) {
        let mut muxer = MuxerBuilder::new(File::create(path).unwrap())
            .video(VideoCodec::H264, SIDE as u32, SIDE as u32, f64::from(fps))
            .build()
            .unwrap();
        for (index, frame) in frames.iter().enumerate() {
            muxer
                .write_video(
                    index as f64 / f64::from(fps),
                    frame,
                    is_h264_keyframe(frame),
                )
                .unwrap();
        }
        muxer.finish().unwrap();
    }

    fn component_rows(db: &DB, name: &str) -> Vec<(i64, i64)> {
        db.with_state(|state| {
            let component = state.get_component(ComponentId::new(name)).unwrap();
            let (timestamps, data) = component
                .time_series
                .get_range(&(Timestamp(i64::MIN)..Timestamp(i64::MAX)))
                .unwrap();
            timestamps
                .iter()
                .zip(data.as_chunks::<8>().0)
                .map(|(timestamp, value)| (timestamp.0, i64::from_le_bytes(*value)))
                .collect()
        })
    }

    fn selected_times(timestamps: &[i64], fps: u32) -> Vec<i64> {
        let mut selector = FrameSelector::new(fps);
        timestamps
            .iter()
            .copied()
            .filter(|&timestamp| selector.select(timestamp))
            .collect()
    }

    #[test]
    fn raw_cameras_become_h264_assets_indexed_at_their_frame_times() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("db");
        let mut cameras =
            serde_json::to_value([camera("drone.fpv", "rgba"), camera("drone.ir", "gray8")])
                .unwrap();
        cameras[0]["field_from_a_newer_build"] = 7.into();
        let db = create(&source, &cameras);
        let times: Vec<i64> = (0..12).map(|i| 1_000_000 + i * 33_333).collect();
        for (step, &at) in times.iter().enumerate() {
            db.push_msg(Timestamp(at), msg_id("drone.fpv"), &rgba(step))
                .unwrap();
            db.push_msg(Timestamp(at + 5), msg_id("drone.ir"), &gray(step))
                .unwrap();
        }
        db.flush_all().unwrap();
        drop(db);
        let before = files(&source);

        let overlay = dir.path().join("overlay");
        let converted = convert(&source, &overlay, 60, |_| true).unwrap();
        assert_eq!(names(&converted), ["drone.fpv", "drone.ir"]);
        assert_eq!(converted[0].frames, times.len());
        assert_eq!(
            converted[0].replaces,
            [Path::new("msgs").join(u16::from_le_bytes(msg_id("drone.fpv")).to_string())]
        );
        assert_eq!(files(&source), before, "the source changed");

        let uploaded = uploaded(&source, &overlay, &converted);
        let db = DB::open_read_only(uploaded.path().to_path_buf()).unwrap();
        let source = DB::open_read_only(source).unwrap();
        assert_eq!(time_range(&db), time_range(&source));
        db.with_state(|state| assert!(state.msg_logs.is_empty()));
        let cameras: serde_json::Value = serde_json::from_str(
            &db.with_state(|state| state.db_config.metadata["sensor_cameras"].clone()),
        )
        .unwrap();
        assert_eq!(cameras[0]["format"], "h264");
        assert_eq!(cameras[1]["format"], "h264");
        assert_eq!(cameras[0]["field_from_a_newer_build"], 7);
        assert_eq!(cameras[1]["width"], SIDE);

        let expected = [
            ("drone.fpv", 0, rgba as fn(usize) -> Vec<u8>),
            ("drone.ir", 5, gray_as_rgba),
        ];
        for (name, offset, frame) in expected {
            let mut video = VideoFrames::open(&db, name).unwrap().unwrap();
            assert_eq!(video.frame_at(&db, Timestamp(times[0] + offset - 1)), None);
            for (step, &at) in times.iter().enumerate() {
                let at = Timestamp(at + offset);
                assert_eq!(video.frame_at(&db, at), Some((at, step)), "{name}");
                let error = color_error(&video.rgba(step).unwrap(), &frame(step));
                assert!(error < 8.0, "{name} frame {step} is off by {error}");
            }
        }
    }

    #[test]
    fn raw_camera_is_timestamp_capped_without_upsampling() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("db");
        let mut cfg = camera("drone.ir", "gray8");
        cfg.fps = 60.0;
        let db = create(&source, &serde_json::to_value([cfg]).unwrap());
        let timestamps: Vec<_> = (0..36)
            .map(|index| {
                -400_000
                    + i64::from(index) * 16_667
                    + i64::from(index % 3) * 11
                    + i64::from(index >= 18) * 250_000
            })
            .collect();
        for (step, &timestamp) in timestamps.iter().enumerate() {
            db.push_msg(Timestamp(timestamp), msg_id("drone.ir"), &gray(step))
                .unwrap();
        }
        db.flush_all().unwrap();
        drop(db);

        let overlay = dir.path().join("overlay");
        let converted = convert(&source, &overlay, 24, |_| true).unwrap();
        let expected = selected_times(&timestamps, 24);
        assert_eq!(converted[0].frames, expected.len());
        let origin = expected[0];
        assert!(expected.windows(2).all(|pair| {
            let bucket =
                |timestamp| (i128::from(timestamp) - i128::from(origin) + 1) * 24 / 1_000_000;
            bucket(pair[0]) < bucket(pair[1])
        }));

        let uploaded = uploaded(&source, &overlay, &converted);
        let db = DB::open_read_only(uploaded.path().to_path_buf()).unwrap();
        let rows = component_rows(&db, "drone.ir");
        let retained: Vec<_> = rows
            .iter()
            .filter_map(|(timestamp, value)| (*value >= 0).then_some(*timestamp))
            .collect();
        assert_eq!(retained, expected);
        let cameras: Vec<SensorCameraConfig> = serde_json::from_str(
            &db.with_state(|state| state.db_config.metadata["sensor_cameras"].clone()),
        )
        .unwrap();
        assert_eq!(cameras[0].format, "h264");
        assert_eq!(cameras[0].fps, 24.0);
    }

    #[test]
    fn h264_log_becomes_an_asset_and_other_logs_stay_as_recorded() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("db");
        let mut local_camera = camera("drone.h264", "h264");
        local_camera.render_local = true;
        let db = create(
            &source,
            &serde_json::to_value([local_camera, camera("empty.camera", "gray8")]).unwrap(),
        );
        let mut encoder = SensorEncoder::new(SIDE as u32, SIDE as u32, 5.0).unwrap();
        let encoded: Vec<Vec<u8>> = (0..25)
            .map(|step| {
                let yuv = rgba_to_i420(&rgba(step), SIDE, SIDE).unwrap();
                encoder.encode_frame(&yuv).unwrap()
            })
            .collect();
        // Starts mid-GOP, as after a trim, and pauses for 5 s before frame 20.
        let first = 3;
        let at =
            |step: usize| 1_000_000 + step as i64 * 200_000 + 5_000_000 * i64::from(step >= 20);
        let video = msg_id("test-video");
        db.with_state_mut(|state| {
            state.set_msg_metadata(
                video,
                MsgMetadata {
                    name: "test-video".into(),
                    schema: opaque_bytes_msg_schema(),
                    metadata: Default::default(),
                },
                &db.path,
            )
        })
        .unwrap();
        for (step, frame) in encoded.iter().enumerate().skip(first) {
            db.push_msg(Timestamp(at(step)), video, frame).unwrap();
            db.push_msg(Timestamp(at(step)), msg_id("drone.h264"), frame)
                .unwrap();
        }
        db.push_msg(Timestamp(at(first)), msg_id("unnamed"), b"not video")
            .unwrap();
        let end = at(24) + 10_000_000;
        db.push_msg(Timestamp(end), msg_id("events"), b"hello")
            .unwrap();
        db.with_state_mut(|state| {
            state.get_or_insert_msg_log(msg_id("empty"), &db.path)?;
            state.get_or_insert_msg_log(msg_id("empty.camera"), &db.path)?;
            state.insert_component(
                ComponentId::new("drone.h264"),
                ComponentSchema::new(PrimType::F64, &[]),
                &db.path,
            )
        })
        .unwrap();
        db.flush_all().unwrap();
        drop(db);

        let overlay = dir.path().join("overlay");
        let converted = convert(&source, &overlay, 30, |_| true).unwrap();
        assert_eq!(names(&converted), ["test-video"]);
        assert!(
            !overlay.join("db_state").exists(),
            "no camera changed, so db_state stays as recorded"
        );

        let uploaded = uploaded(&source, &overlay, &converted);
        let db = DB::open_read_only(uploaded.path().to_path_buf()).unwrap();
        assert_eq!(
            time_range(&db),
            time_range(&DB::open_read_only(source).unwrap())
        );
        let kept = ["drone.h264", "unnamed", "events", "empty", "empty.camera"].map(msg_id);
        db.with_state(|state| {
            assert!(state.get_msg_log(video).is_none());
            assert!(kept.iter().all(|id| state.get_msg_log(*id).is_some()));
        });

        let keyframe = (first..25)
            .find(|&step| muxide::codec::h264::is_h264_keyframe(&encoded[step]))
            .unwrap();
        assert!(keyframe > first, "the log should start mid-GOP");
        let leading = db.with_state(|state| {
            let index = &state
                .get_component(ComponentId::new("test-video"))
                .unwrap()
                .time_series;
            let (timestamp, value) = index.get_at_or_before(Timestamp(at(first))).unwrap();
            (timestamp, i64::from_le_bytes(value.try_into().unwrap()))
        });
        assert_eq!(leading, (Timestamp(at(first)), -1));
        let mut frames = VideoFrames::open(&db, "test-video").unwrap().unwrap();
        for step in keyframe..25 {
            let index = step - keyframe;
            assert_eq!(
                frames.frame_at(&db, Timestamp(at(step))),
                Some((Timestamp(at(step)), index))
            );
            assert!(!frames.annexb(index).unwrap().is_empty());
        }
        let held = Timestamp(at(19) + FRAME_HOLD_US - 1);
        assert_eq!(
            frames.frame_at(&db, held),
            Some((Timestamp(at(19)), 19 - keyframe))
        );
        assert_eq!(
            frames.frame_at(&db, Timestamp(at(19) + FRAME_HOLD_US)),
            None
        );
        assert_eq!(
            frames.frame_at(&db, Timestamp(at(24) + FRAME_HOLD_US)),
            None
        );
    }

    #[test]
    fn h264_log_over_cap_is_reencoded_and_under_cap_is_lossless() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("db");
        let db = create(&source, &serde_json::json!([]));
        let frames = encoded_frames(36, 60.0);
        let timestamps: Vec<_> = (0..frames.len())
            .map(|index| {
                -700_000
                    + index as i64 * 16_667
                    + (index % 4) as i64 * 7
                    + i64::from(index >= 20) * 300_000
            })
            .collect();
        let id = msg_id("high-rate");
        db.with_state_mut(|state| {
            state.set_msg_metadata(
                id,
                MsgMetadata {
                    name: "high-rate".into(),
                    schema: opaque_bytes_msg_schema(),
                    metadata: Default::default(),
                },
                &db.path,
            )
        })
        .unwrap();
        for (&timestamp, frame) in timestamps.iter().zip(&frames) {
            db.push_msg(Timestamp(timestamp), id, frame).unwrap();
        }
        db.flush_all().unwrap();
        drop(db);

        let capped_overlay = dir.path().join("capped");
        let converted = convert(&source, &capped_overlay, 24, |_| true).unwrap();
        let expected = selected_times(&timestamps, 24);
        assert_eq!(converted[0].frames, expected.len());
        let capped = uploaded(&source, &capped_overlay, &converted);
        let capped = DB::open_read_only(capped.path().to_path_buf()).unwrap();
        let retained: Vec<_> = component_rows(&capped, "high-rate")
            .into_iter()
            .filter_map(|(timestamp, value)| (value >= 0).then_some(timestamp))
            .collect();
        assert_eq!(retained, expected);
        let mut video = VideoFrames::open(&capped, "high-rate").unwrap().unwrap();
        assert!(video.rgba(expected.len() - 1).is_ok());

        let first = dir.path().join("under-first");
        let second = dir.path().join("under-second");
        convert(&source, &first, 120, |_| true).unwrap();
        convert(&source, &second, 240, |_| true).unwrap();
        assert_eq!(
            std::fs::read(first.join("assets/videos/high-rate.mp4")).unwrap(),
            std::fs::read(second.join("assets/videos/high-rate.mp4")).unwrap()
        );
    }

    #[test]
    fn imported_asset_cap_preserves_key_metadata_gaps_and_shadowing() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("db");
        let db = create(&source, &serde_json::json!([]));
        let name = "imported";
        let key = "recordings/imported.mp4";
        let frames = encoded_frames(36, 60.0);
        let timestamps: Vec<_> = (0..frames.len())
            .map(|index| -300_000 + index as i64 * 16_667)
            .collect();
        let asset = source.join("assets").join(key);
        std::fs::create_dir_all(asset.parent().unwrap()).unwrap();
        write_clip(&asset, &frames, 60);
        let mut rows = vec![(Timestamp(timestamps[0] - 100), -1)];
        for (index, &timestamp) in timestamps.iter().enumerate() {
            rows.push((Timestamp(timestamp), index as i64));
            if index == 9 {
                rows.push((Timestamp(timestamp + 8_000), -1));
            }
        }
        rows.push((Timestamp(timestamps[timestamps.len() - 1] + 20_000), -1));
        write_frame_index(&db, name, key.into(), rows).unwrap();
        db.with_state_mut(|state| {
            let mut metadata = state
                .get_component_metadata(ComponentId::new(name))
                .unwrap()
                .clone();
            metadata.metadata.insert("custom".into(), "kept".into());
            state.set_component_metadata(metadata, &db.path)
        })
        .unwrap();
        let id = msg_id(name);
        db.with_state_mut(|state| {
            state.set_msg_metadata(
                id,
                MsgMetadata {
                    name: name.into(),
                    schema: opaque_bytes_msg_schema(),
                    metadata: Default::default(),
                },
                &db.path,
            )
        })
        .unwrap();
        for (&timestamp, frame) in timestamps.iter().zip(&frames) {
            db.push_msg(Timestamp(timestamp), id, frame).unwrap();
        }
        db.flush_all().unwrap();
        let metadata = db.with_state(|state| {
            state
                .get_component_metadata(ComponentId::new(name))
                .unwrap()
                .clone()
        });
        drop(db);
        let before = files(&source);

        let passthrough = dir.path().join("passthrough");
        assert!(
            convert(&source, &passthrough, 120, |_| true)
                .unwrap()
                .is_empty()
        );
        assert!(files(&passthrough).is_empty());
        assert_eq!(files(&source), before);

        let overlay = dir.path().join("overlay");
        let converted = convert(&source, &overlay, 24, |_| true).unwrap();
        assert_eq!(names(&converted), [name]);
        assert_eq!(
            converted[0].replaces,
            [
                PathBuf::from("assets").join(key),
                PathBuf::from(ComponentId::new(name).to_string())
            ]
        );
        let uploaded = uploaded(&source, &overlay, &converted);
        let uploaded = DB::open_read_only(uploaded.path().to_path_buf()).unwrap();
        let uploaded_metadata = uploaded.with_state(|state| {
            state
                .get_component_metadata(ComponentId::new(name))
                .unwrap()
                .clone()
        });
        assert_eq!(uploaded_metadata, metadata);
        assert_eq!(uploaded_metadata.video_asset(), Some(key));
        let output_rows = component_rows(&uploaded, name);
        let expected: Vec<_> = selected_times(&timestamps[..10], 24)
            .into_iter()
            .chain(selected_times(&timestamps[10..], 24))
            .collect();
        let positive: Vec<_> = output_rows
            .iter()
            .filter_map(|(timestamp, value)| (*value >= 0).then_some((*timestamp, *value)))
            .collect();
        assert_eq!(
            positive,
            expected
                .iter()
                .enumerate()
                .map(|(index, &timestamp)| (timestamp, index as i64))
                .collect::<Vec<_>>()
        );
        let source_negative: Vec<_> =
            component_rows(&DB::open_read_only(source.clone()).unwrap(), name)
                .into_iter()
                .filter(|(_, value)| *value == -1)
                .collect();
        let output_negative: Vec<_> = output_rows
            .into_iter()
            .filter(|(_, value)| *value == -1)
            .collect();
        assert_eq!(output_negative, source_negative);
        assert_eq!(
            read_imported_video(&uploaded.path.join("assets").join(key), name)
                .unwrap()
                .samples
                .len(),
            expected.len()
        );
        assert!(uploaded.with_state(|state| state.get_msg_log(id).is_some()));
        assert_eq!(files(&source), before);

        let bytes = std::fs::read(&asset).unwrap();
        std::fs::write(&asset, &bytes[..bytes.len() / 2]).unwrap();
        let failed = dir.path().join("failed");
        assert!(convert(&source, &failed, 24, |_| true).is_err());
        assert!(!failed.exists());
    }

    #[test]
    fn converting_twice_writes_identical_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("db");
        let db = create(
            &source,
            &serde_json::to_value([camera("drone.fpv", "rgba")]).unwrap(),
        );
        for step in 0..8 {
            db.push_msg(
                Timestamp(1_000_000 + step as i64 * 33_333),
                msg_id("drone.fpv"),
                &rgba(step),
            )
            .unwrap();
        }
        db.flush_all().unwrap();
        drop(db);

        let first = dir.path().join("first");
        let second = dir.path().join("second");
        convert(&source, &first, 24, |_| true).unwrap();
        convert(&source, &second, 24, |_| true).unwrap();
        let first = files(&first);
        assert!(first.contains_key(Path::new("assets/videos/drone.fpv.mp4")));
        assert!(first.contains_key(Path::new("db_state")));
        assert_eq!(first, files(&second));
    }

    #[test]
    fn non_portable_video_fails_and_removes_the_overlay() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("db");
        let db = create(
            &source,
            &serde_json::to_value([camera("drone:fpv", "rgba")]).unwrap(),
        );
        db.push_msg(Timestamp(1_000_000), msg_id("drone:fpv"), &rgba(0))
            .unwrap();
        db.flush_all().unwrap();
        drop(db);

        let overlay = dir.path().join("overlay");
        let error = convert(&source, &overlay, 24, |path| !path.contains(':')).unwrap_err();
        assert!(error.to_string().contains("portable"), "{error}");
        assert!(!overlay.exists());
    }

    #[test]
    fn invalid_video_timestamps_fail_and_remove_the_overlay() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("db");
        let logs = [
            ("drone.back", [1_000_000, 1_200_000, 1_100_000, 1_300_000]),
            ("drone.same", [1_000_000, 1_100_000, 1_100_000, 1_200_000]),
            ("drone.fpv", [1_000_000, 1_100_000, 1_200_000, 1_300_000]),
        ];
        let cameras: Vec<_> = logs.iter().map(|(name, _)| camera(name, "rgba")).collect();
        let db = create(&source, &serde_json::to_value(cameras).unwrap());
        for (name, times) in logs {
            for (step, at) in times.into_iter().enumerate() {
                db.push_msg(Timestamp(at), msg_id(name), &rgba(step))
                    .unwrap();
            }
        }
        db.flush_all().unwrap();
        drop(db);

        let overlay = dir.path().join("overlay");
        let error = convert(&source, &overlay, 24, |_| true).unwrap_err();
        assert!(error.to_string().contains("timestamps"), "{error}");
        assert!(!overlay.exists());
    }

    #[test]
    fn schematic_video_with_invalid_payload_fails() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("db");
        let db = create(&source, &serde_json::json!([]));
        db.store_asset("schematics/main.kdl", b"video_stream \"broken\"\n")
            .unwrap();
        db.set_active_schematic("schematics/main.kdl").unwrap();
        db.push_msg(Timestamp(1_000_000), msg_id("broken"), b"not h264")
            .unwrap();
        db.flush_all().unwrap();
        drop(db);

        let overlay = dir.path().join("overlay");
        let error = convert(&source, &overlay, 24, |_| true).unwrap_err();
        assert!(error.to_string().contains("decodable"), "{error}");
        assert!(!overlay.exists());
    }

    #[test]
    fn duplicate_video_asset_keys_fail_before_conversion() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("db");
        let db = create(&source, &serde_json::json!([]));
        let key = "videos/shared.mp4";
        let frames = encoded_frames(4, 10.0);
        let asset = source.join("assets").join(key);
        std::fs::create_dir_all(asset.parent().unwrap()).unwrap();
        write_clip(&asset, &frames, 10);
        for (name, asset_key) in [
            ("first", key.to_string()),
            ("second", "videos/SHARED.mp4".to_string()),
        ] {
            write_frame_index(
                &db,
                name,
                asset_key,
                (0..frames.len())
                    .map(|index| (Timestamp(index as i64 * 100_000), index as i64))
                    .chain([(Timestamp(400_000), -1)]),
            )
            .unwrap();
        }
        db.flush_all().unwrap();
        drop(db);

        let overlay = dir.path().join("overlay");
        let error = convert(&source, &overlay, 5, |_| true).unwrap_err();
        assert!(error.to_string().contains("share video asset"), "{error}");
        assert!(!overlay.exists());
    }
}
