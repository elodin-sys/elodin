//! Import an MP4 as a database asset plus a frame-index time series.
//!
//! The file is copied to `assets/videos/<name>.mp4`, optionally after
//! re-encoding. Component `<name>` stores one `i64` sample index per frame,
//! then a `-1` sample at the end of the last frame. `video.asset` metadata
//! points at the asset key.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

use impeller::types::{ComponentId, PrimType, Timestamp};
use impeller_wkt::{ComponentMetadata, SensorCameraConfig, VIDEO_ASSET_METADATA_KEY};
use re_mp4::{Mp4, StsdBoxContent, TrackKind};

use crate::{AtomicTimestampExt, ComponentSchema, DB, Error, copy_file_native, utils};

const REENCODE: &str = "re-encode it with: ffmpeg -i in.mp4 -fps_mode vfr -enc_time_base 1/1000000 -vf pad=ceil(iw/2)*2:ceil(ih/2)*2 -c:v libx264 -bf 0 -g 30 -pix_fmt yuv420p -an out.mp4";
/// yuv420p needs an even width and height. Padding keeps every source pixel.
const EVEN_DIMENSIONS: &str = "pad=ceil(iw/2)*2:ceil(ih/2)*2";
const FASTSTART: &str = "remux it with: ffmpeg -i in.mp4 -c copy -movflags +faststart out.mp4";

fn invalid_input(message: impl Into<String>) -> Error {
    Error::Io(io::Error::new(io::ErrorKind::InvalidInput, message.into()))
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ReencodeOptions {
    pub fps: Option<f64>,
}

struct TemporaryVideo(PathBuf);

impl Drop for TemporaryVideo {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn reencode(video: &Path, fps: Option<f64>) -> Result<TemporaryVideo, Error> {
    if fps.is_some_and(|fps| !fps.is_finite() || fps <= 0.0) {
        return Err(invalid_input("fps must be a positive finite number"));
    }

    let output = std::env::temp_dir().join(format!(
        "elodin-import-video-{}-{}.mp4",
        std::process::id(),
        fastrand::u64(..)
    ));
    let temporary = TemporaryVideo(output);
    let mut command = Command::new("ffmpeg");
    command
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i"])
        .arg(video)
        .args([
            "-map",
            "0:v:0",
            "-c:v",
            "libx264",
            "-bf",
            "0",
            "-g",
            "30",
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-movflags",
            "+faststart",
        ]);
    // Without an explicit rate, keep source timestamps at microsecond resolution
    // and let VFR mode guarantee strictly increasing PTS without resampling to CFR.
    let filter = match fps {
        Some(fps) => format!("fps={fps},{EVEN_DIMENSIONS}"),
        None => {
            command.args(["-fps_mode", "vfr", "-enc_time_base", "1/1000000"]);
            EVEN_DIMENSIONS.to_string()
        }
    };
    command.args(["-vf", &filter]);
    let result = command.arg(&temporary.0).output().map_err(|err| {
        Error::Io(io::Error::new(
            err.kind(),
            format!("failed to run ffmpeg: {err}"),
        ))
    })?;
    if !result.status.success() {
        let details = String::from_utf8_lossy(&result.stderr);
        return Err(invalid_input(format!(
            "ffmpeg failed with {}: {}",
            result.status,
            details.trim()
        )));
    }
    Ok(temporary)
}

/// Deletes what an unfinished import wrote so the same import can be retried.
#[derive(Default)]
struct Rollback(Vec<PathBuf>);

impl Rollback {
    fn disarm(mut self) {
        self.0.clear();
    }
}

impl Drop for Rollback {
    fn drop(&mut self) {
        for path in self.0.drain(..).rev() {
            let _ = if path.is_dir() {
                std::fs::remove_dir_all(&path)
            } else {
                std::fs::remove_file(&path)
            };
        }
    }
}

/// Import the first video track of `video` as component `name` (default: the
/// file stem) and asset `videos/<name>.mp4`.
///
/// The first frame lands at `start_timestamp`, or `offset` after the database's
/// playback start. Times are microseconds.
pub fn run(
    db_path: PathBuf,
    video: PathBuf,
    name: Option<String>,
    offset: Option<i64>,
    start_timestamp: Option<i64>,
    reencode_options: Option<ReencodeOptions>,
) -> Result<(), Error> {
    run_with_timestamps(
        db_path,
        video,
        name,
        offset,
        start_timestamp,
        None,
        reencode_options,
    )
}

fn read_frame_timestamps(path: &Path, expected_len: usize) -> Result<Vec<i64>, Error> {
    let text = std::fs::read_to_string(path)?;
    let mut out = Vec::with_capacity(expected_len);
    for (line_no, raw) in text.lines().enumerate() {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let field = trimmed.rsplit(',').next().unwrap_or(trimmed).trim();
        let ts: i64 = field.parse().map_err(|_| {
            invalid_input(format!(
                "{}:{}: invalid microsecond timestamp {field:?}",
                path.display(),
                line_no + 1
            ))
        })?;
        if out.last().is_some_and(|&prev| ts <= prev) {
            return Err(invalid_input(format!(
                "{}:{}: frame timestamps must be strictly increasing ({ts} <= {})",
                path.display(),
                line_no + 1,
                out.last().unwrap()
            )));
        }
        out.push(ts);
    }
    if out.len() != expected_len {
        return Err(invalid_input(format!(
            "{}: expected {expected_len} frame timestamps, got {}",
            path.display(),
            out.len()
        )));
    }
    Ok(out)
}

/// Like [`run`], with optional per-frame database timestamps (microseconds,
/// one per MP4 frame) instead of uniform container PTS offset.
pub fn run_with_timestamps(
    db_path: PathBuf,
    video: PathBuf,
    name: Option<String>,
    offset: Option<i64>,
    start_timestamp: Option<i64>,
    frame_timestamps_path: Option<PathBuf>,
    reencode_options: Option<ReencodeOptions>,
) -> Result<(), Error> {
    let source = video.display().to_string();
    let name = match name {
        Some(name) => name,
        None => video
            .file_stem()
            .and_then(|stem| stem.to_str())
            .ok_or_else(|| invalid_input(format!("{source}: pass --name for this file")))?
            .to_string(),
    };
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || name == "."
        || name == ".."
    {
        return Err(invalid_input(format!(
            "{name}: video name must be a single path segment"
        )));
    }

    let created = !db_path.exists();
    if created && start_timestamp.is_none() && frame_timestamps_path.is_none() {
        return Err(invalid_input(
            "database does not exist; pass --start-timestamp or --frame-timestamps to create it, or record a simulation first",
        ));
    }

    let reencoded = reencode_options
        .map(|options| reencode(&video, options.fps))
        .transpose()?;
    let video_to_import = reencoded
        .as_ref()
        .map_or(video.as_path(), |video| video.0.as_path());
    let file_len = std::fs::metadata(video_to_import)?.len();
    let mp4 = Mp4::read(
        std::io::BufReader::new(std::fs::File::open(video_to_import)?),
        file_len,
    )
    .map_err(|err| invalid_input(format!("{source}: {err}")))?;
    if !mp4.moofs.is_empty() {
        return Err(invalid_input(format!(
            "{source}: fragmented MP4 is not supported; {FASTSTART}"
        )));
    }
    let track = mp4
        .tracks()
        .values()
        .find(|track| track.kind == Some(TrackKind::Video))
        .ok_or_else(|| invalid_input(format!("{source}: no video track")))?;
    let StsdBoxContent::Avc1(avc1) = &track.trak(&mp4).mdia.minf.stbl.stsd.contents else {
        let codec = track.codec_string(&mp4).unwrap_or_default();
        return Err(invalid_input(format!(
            "{source}: video is {codec}, not H.264; {REENCODE}"
        )));
    };
    if track.samples.is_empty() {
        return Err(invalid_input(format!(
            "{source}: video track has no frames"
        )));
    }

    let first_pts = track.samples[0].composition_timestamp;
    let mut frame_pts = Vec::with_capacity(track.samples.len());
    for sample in &track.samples {
        if sample.offset.saturating_add(sample.size) > file_len {
            return Err(invalid_input(format!("{source}: file is truncated")));
        }
        let pts_us = ((i128::from(sample.composition_timestamp) - i128::from(first_pts))
            * 1_000_000)
            .checked_div(i128::from(track.timescale))
            .ok_or_else(|| invalid_input(format!("{source}: video track has no timescale")))?;
        let pts_us = i64::try_from(pts_us)
            .map_err(|_| invalid_input(format!("{source}: frame timestamp does not fit")))?;
        if frame_pts.last().is_some_and(|&prev| pts_us <= prev) {
            return Err(invalid_input(format!(
                "{source}: frames are stored out of display order (B-frames); {REENCODE}"
            )));
        }
        frame_pts.push(pts_us);
    }
    let last_pts = *frame_pts.last().expect("track has frames");
    let last_sample = track.samples.last().expect("track has frames");
    let duration_us = (i128::from(last_sample.duration) * 1_000_000)
        .checked_div(i128::from(track.timescale))
        .ok_or_else(|| invalid_input(format!("{source}: video track has no timescale")))?;
    let duration_us = i64::try_from(duration_us).unwrap_or(1).max(1);

    let mut rollback = Rollback::default();
    let db = if created {
        let db = DB::create(db_path.clone())?;
        rollback.0.push(db_path.clone());
        db
    } else {
        DB::open(db_path.clone())?
    };
    let explicit_ts = frame_timestamps_path
        .as_deref()
        .map(|p| read_frame_timestamps(p, frame_pts.len()))
        .transpose()?;
    let (start, end) = if let Some(ref ts) = explicit_ts {
        let first = *ts.first().expect("track has frames");
        let last = *ts.last().expect("track has frames");
        let end = last
            .checked_add(duration_us)
            .ok_or_else(|| invalid_input(format!("{source}: timestamp overflow")))?;
        (first, end)
    } else {
        let start = match start_timestamp {
            Some(start) => start,
            None => {
                let playback_start = utils::resolve_playback_start(&db_path)?.ok_or_else(|| {
                    invalid_input("database has no playback start; pass --start-timestamp")
                })?;
                playback_start
                    .timestamp()
                    .checked_add(offset.unwrap_or(0))
                    .ok_or_else(|| invalid_input(format!("{source}: timestamp overflow")))?
            }
        };
        let end = last_pts
            .checked_add(duration_us)
            .and_then(|end| start.checked_add(end))
            .ok_or_else(|| invalid_input(format!("{source}: timestamp overflow")))?;
        (start, end)
    };
    if created {
        db.set_earliest_timestamp(Timestamp(start))?;
    }

    let id = ComponentId::new(&name);
    db.with_state(|state| {
        let cameras: Vec<SensorCameraConfig> = state
            .db_config
            .metadata
            .get("sensor_cameras")
            .and_then(|json| serde_json::from_str(json).ok())
            .unwrap_or_default();
        if let Some(camera) = cameras
            .iter()
            .find(|camera| camera.camera_name == name && camera.format != "h264")
        {
            return Err(invalid_input(format!(
                "{name} is a sensor camera with {} frames; import under another --name",
                camera.format
            )));
        }
        if state.get_component(id).is_some() {
            return Err(invalid_input(format!(
                "{name} already exists; use another --name"
            )));
        }
        Ok(())
    })?;

    let asset_key = format!("videos/{name}.mp4");
    let asset_path = db
        .path
        .join("assets")
        .join("videos")
        .join(format!("{name}.mp4"));
    if let Some(parent) = asset_path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let temporary = asset_path.with_extension("elodin-upload");
    copy_file_native(video_to_import, &temporary)?;
    if let Err(err) = std::fs::rename(&temporary, &asset_path) {
        let _ = std::fs::remove_file(&temporary);
        return Err(Error::Io(err));
    }
    rollback.0.push(asset_path);
    let component_dir = db.path.join(id.to_string());
    if !component_dir.exists() {
        rollback.0.push(component_dir);
    }

    let width = avc1.width;
    let height = avc1.height;
    let frame_count = frame_pts.len();
    let sample_times: Vec<Timestamp> = match explicit_ts {
        Some(ts) => ts.into_iter().map(Timestamp).collect(),
        None => frame_pts
            .iter()
            .map(|pts_us| Timestamp(start + pts_us))
            .collect(),
    };
    let samples = sample_times
        .into_iter()
        .enumerate()
        .map(|(index, ts)| (ts, index as i64))
        .chain([(Timestamp(end), -1)]);
    write_frame_index(&db, &name, asset_key, samples)?;
    db.last_updated.update_max(Timestamp(end));
    if start != 0 {
        db.earliest_timestamp.update_min(Timestamp(start));
    }
    db.bump_assets_revision()?;
    db.flush_all()?;
    rollback.disarm();

    println!(
        "Imported {frame_count} frames ({width}x{height}, {:.1}s) from {source} as \"{name}\", first frame at {start} µs",
        (end - start) as f64 / 1_000_000.0
    );
    Ok(())
}

/// Create the frame-index component `name` for asset `asset_key`. Each sample
/// is a timestamp and the MP4 sample index shown from then on, or `-1` for none.
pub(crate) fn write_frame_index(
    db: &DB,
    name: &str,
    asset_key: String,
    samples: impl IntoIterator<Item = (Timestamp, i64)>,
) -> Result<(), Error> {
    let id = ComponentId::new(name);
    db.with_state_mut(|state| -> Result<(), Error> {
        state.set_component_metadata(
            ComponentMetadata {
                component_id: id,
                name: name.to_string(),
                metadata: HashMap::from([(VIDEO_ASSET_METADATA_KEY.to_string(), asset_key)]),
            },
            &db.path,
        )?;
        state.insert_component(id, ComponentSchema::new(PrimType::I64, &[]), &db.path)?;
        let component = state
            .get_component(id)
            .expect("frame index component was just inserted");
        for (timestamp, index) in samples {
            component
                .time_series
                .push_buf(timestamp, &index.to_le_bytes())?;
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_frame_timestamps_validates_count_and_monotonicity() {
        let dir = std::env::temp_dir().join(format!("elodin-fts-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let ok_file = dir.join("ok.txt");
        std::fs::write(&ok_file, "# header\n1000\n0, 2000\n3000\n").unwrap();
        assert_eq!(
            read_frame_timestamps(&ok_file, 3).unwrap(),
            vec![1000, 2000, 3000]
        );
        assert!(read_frame_timestamps(&ok_file, 2).is_err());

        let bad_file = dir.join("non_mono.txt");
        std::fs::write(&bad_file, "1000\n1000\n2000\n").unwrap();
        assert!(read_frame_timestamps(&bad_file, 3).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
