//! Swap recorded video message logs for imported MP4 assets.
//!
//! `elodin upload` packages the source database with this overlay on top: each
//! converted `msgs/<id>` log is left out, and `assets/videos/<name>.mp4` plus
//! the frame-index component `<name>` (see [`crate::import_video`]) take its
//! place. The source is opened read-only and never modified.

use std::collections::HashSet;
use std::io;
use std::path::{Path, PathBuf};

use impeller::types::{ComponentId, PacketId, Timestamp, msg_id};
use impeller_wkt::DbConfig;

use crate::export_videos::{self, VideoTimestampStream, export_one, starts_with_start_code};
use crate::import_video::write_frame_index;
use crate::msg_log::MsgLog;
use crate::{DB, Error, MetadataExt, State};

/// The editor keeps showing a message-log frame for up to this long.
const FRAME_HOLD_US: i64 = 2_000_000;
/// Frame rate written for H.264 whose SPS has no timing, as `export-videos` does.
const DEFAULT_FPS: u32 = 30;

#[derive(Debug)]
pub struct Converted {
    /// Stream, frame-index component, and asset file stem.
    pub name: String,
    pub frames: usize,
    /// Message-log directory the overlay replaces, relative to the database root.
    pub replaces: PathBuf,
}

/// Write an MP4 asset and a frame index under `overlay` for each video message
/// log in `source`, plus `db_state` when a raw sensor camera becomes H.264.
///
/// `portable` vets each asset path, relative to the database root. A stream
/// that cannot be converted stays as recorded, with a warning on stderr.
pub fn convert(
    source: &Path,
    overlay: &Path,
    portable: impl Fn(&str) -> bool,
) -> Result<Vec<Converted>, Error> {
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
    let mut raw_cameras = HashSet::new();
    db.with_state(|state| -> Result<(), Error> {
        staging.with_state_mut(|staging| {
            staging.next_component_creation_index = state.next_component_creation_index;
        });
        let cameras = export_videos::sensor_cameras(state);
        let mut names = HashSet::new();
        for (packet_id, name, msg_log) in
            export_videos::named_logs(state, &cameras, &schematic_names)
        {
            let camera = cameras.get(&packet_id);
            let video = match camera {
                Some(camera) => !camera.render_local,
                None => holds_annexb(msg_log),
            };
            if !video {
                continue;
            }
            let asset = videos.join(format!("{name}.mp4"));
            let frames = match refusal(
                state, source, packet_id, msg_log, &name, &portable, &mut names,
            ) {
                Some(reason) => Err(Some(reason)),
                None => complete(export_one(
                    msg_log,
                    &name,
                    &videos,
                    DEFAULT_FPS,
                    camera,
                    &mut io::sink(),
                ))
                .inspect_err(|_| {
                    let _ = std::fs::remove_file(&asset);
                }),
            };
            let frames = match frames {
                Ok(frames) => frames,
                Err(reason) => {
                    if let Some(reason) = reason {
                        eprintln!("Kept {name} as recorded: {reason}");
                    }
                    continue;
                }
            };
            write_frame_index(
                &staging,
                &name,
                format!("videos/{name}.mp4"),
                index_samples(msg_log.timestamps(), &frames, recording_end),
            )?;
            if camera.is_some_and(|camera| camera.format != "h264") {
                raw_cameras.insert(name.clone());
            }
            converted.push(Converted {
                frames: frames.len(),
                replaces: Path::new("msgs").join(u16::from_le_bytes(packet_id).to_string()),
                name,
            });
        }
        Ok(())
    })?;
    staging.flush_all()?;
    drop(staging);

    let db_state = overlay.join("db_state");
    if raw_cameras.is_empty() {
        std::fs::remove_file(db_state)?;
    } else {
        let mut config = DbConfig::read(source.join("db_state"))?;
        if let Some(json) = config.metadata.get_mut("sensor_cameras") {
            *json = h264_cameras(json, &raw_cameras)?;
        }
        config.write(db_state)?;
    }
    Ok(converted)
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

/// Timestamps of an export that kept every frame. `Err(None)` means `export_one`
/// already said on stderr why it wrote nothing.
fn complete(
    export: Result<Option<VideoTimestampStream>, Error>,
) -> Result<Vec<i64>, Option<String>> {
    match export {
        Ok(Some(export)) if export.skipped_malformed_frames > 0 => Err(Some(format!(
            "{} frame(s) are malformed",
            export.skipped_malformed_frames
        ))),
        Ok(Some(export)) if export.skipped_missing_frames > 0 => Err(Some(format!(
            "{} frame(s) are missing",
            export.skipped_missing_frames
        ))),
        Ok(Some(export)) => Ok(export.frame_timestamps_us),
        Ok(None) => Err(None),
        Err(err) => Err(Some(err.to_string())),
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

/// `sensor_cameras` JSON with `"format": "h264"` on each camera in `names`.
/// Other fields pass through untouched, including ones this build does not know.
fn h264_cameras(json: &str, names: &HashSet<String>) -> Result<String, Error> {
    let mut cameras: serde_json::Value = serde_json::from_str(json).map_err(io::Error::other)?;
    for camera in cameras.as_array_mut().into_iter().flatten() {
        if camera
            .get("camera_name")
            .and_then(|name| name.as_str())
            .is_some_and(|name| names.contains(name))
        {
            camera["format"] = "h264".into();
        }
    }
    Ok(serde_json::to_string(&cameras).map_err(io::Error::other)?)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use impeller::types::PrimType;
    use impeller_wkt::{MsgMetadata, SensorCameraConfig, opaque_bytes_msg_schema};

    use super::*;
    use crate::ComponentSchema;
    use crate::export_videos::{SensorEncoder, rgba_to_i420};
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
        merged.retain(|path, _| !converted.iter().any(|c| path.starts_with(&c.replaces)));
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
        let converted = convert(&source, &overlay, |_| true).unwrap();
        assert_eq!(names(&converted), ["drone.fpv", "drone.ir"]);
        assert_eq!(converted[0].frames, times.len());
        assert_eq!(
            converted[0].replaces,
            Path::new("msgs").join(u16::from_le_bytes(msg_id("drone.fpv")).to_string())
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
    fn h264_log_becomes_an_asset_and_other_logs_stay_as_recorded() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("db");
        let db = create(
            &source,
            &serde_json::to_value([camera("drone.h264", "h264")]).unwrap(),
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
            db.push_msg(Timestamp(at(step)), msg_id("unnamed"), frame)
                .unwrap();
        }
        let end = at(24) + 10_000_000;
        db.push_msg(Timestamp(end), msg_id("events"), b"hello")
            .unwrap();
        db.with_state_mut(|state| {
            state.get_or_insert_msg_log(msg_id("empty"), &db.path)?;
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
        let converted = convert(&source, &overlay, |_| true).unwrap();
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
        let kept = ["drone.h264", "unnamed", "events", "empty"].map(msg_id);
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
        convert(&source, &first, |_| true).unwrap();
        convert(&source, &second, |_| true).unwrap();
        let first = files(&first);
        assert!(first.contains_key(Path::new("assets/videos/drone.fpv.mp4")));
        assert!(first.contains_key(Path::new("db_state")));
        assert_eq!(first, files(&second));
    }

    #[test]
    fn non_portable_names_and_existing_assets_stay_as_recorded() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("db");
        let db = create(
            &source,
            &serde_json::to_value([camera("drone:fpv", "rgba"), camera("drone.ir", "rgba")])
                .unwrap(),
        );
        for name in ["drone:fpv", "drone.ir"] {
            db.push_msg(Timestamp(1_000_000), msg_id(name), &rgba(0))
                .unwrap();
        }
        db.flush_all().unwrap();
        drop(db);
        std::fs::create_dir_all(source.join("assets/videos")).unwrap();
        std::fs::write(source.join("assets/videos/drone.ir.mp4"), b"imported").unwrap();

        let overlay = dir.path().join("overlay");
        let converted = convert(&source, &overlay, |path| !path.contains(':')).unwrap();
        assert!(converted.is_empty());
        assert!(!overlay.join("db_state").exists());
        assert!(files(&overlay).is_empty());
    }

    #[test]
    fn logs_whose_timestamps_go_backwards_or_repeat_stay_as_recorded() {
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
        let converted = convert(&source, &overlay, |_| true).unwrap();
        assert_eq!(names(&converted), ["drone.fpv"]);
        let config = DbConfig::read(overlay.join("db_state")).unwrap();
        let cameras: Vec<SensorCameraConfig> =
            serde_json::from_str(&config.metadata["sensor_cameras"]).unwrap();
        let formats: Vec<_> = cameras
            .iter()
            .map(|camera| camera.format.as_str())
            .collect();
        assert_eq!(formats, ["rgba", "rgba", "h264"]);
    }
}
