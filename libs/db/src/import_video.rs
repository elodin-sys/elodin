//! Import an MP4 video track into a database message log.
//!
//! H.264 samples become the Annex-B access units `elodinsink` writes, with
//! SPS/PPS ahead of every IDR, so the editor and `export-videos` read an
//! imported video like a live stream.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::PathBuf;

use impeller::types::{Timestamp, msg_id};
use impeller_wkt::{MsgMetadata, SensorCameraConfig, opaque_bytes_msg_schema};
use re_mp4::{Mp4, StsdBoxContent, TrackKind};
use rtsp_ingest::annexb::{AnnexBConverter, ParameterSets};

use crate::{DB, Error, utils};

const REENCODE: &str =
    "re-encode it with: ffmpeg -i in.mp4 -c:v libx264 -bf 0 -g 30 -pix_fmt yuv420p -an out.mp4";

fn invalid_input(message: impl Into<String>) -> Error {
    Error::Io(io::Error::new(io::ErrorKind::InvalidInput, message.into()))
}

/// Import the first video track of `video` as the message log `name`
/// (default: the file stem).
///
/// The first frame lands at `start_timestamp`, or `offset` after the database's
/// playback start; later frames keep their spacing. Times are microseconds.
pub fn run(
    db_path: PathBuf,
    video: PathBuf,
    name: Option<String>,
    offset: Option<i64>,
    start_timestamp: Option<i64>,
) -> Result<(), Error> {
    let source = video.display();
    let name = match name {
        Some(name) => name,
        None => video
            .file_stem()
            .and_then(|stem| stem.to_str())
            .ok_or_else(|| invalid_input(format!("{source}: pass --name for this file")))?
            .to_string(),
    };

    let db = DB::open(db_path.clone())?;
    let start = match start_timestamp {
        Some(start) => start,
        None => {
            let playback_start = utils::resolve_playback_start(&db_path)?.ok_or_else(|| {
                invalid_input("database has no playback start; pass --start-timestamp")
            })?;
            playback_start.timestamp() + offset.unwrap_or(0)
        }
    };

    let file = File::open(&video)?;
    let file_len = file.metadata()?.len();
    let mp4 = Mp4::read(BufReader::new(&file), file_len)
        .map_err(|err| invalid_input(format!("{source}: {err}")))?;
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
    let avcc = &avc1.avcc.contents;
    let params = ParameterSets::new(
        avcc.sequence_parameter_sets
            .first()
            .map(|nal| nal.bytes.clone())
            .unwrap_or_default(),
        avcc.picture_parameter_sets
            .first()
            .map(|nal| nal.bytes.clone())
            .unwrap_or_default(),
    );
    let converter = AnnexBConverter::new(params)
        .with_nal_length_size(usize::from(avcc.length_size_minus_one) + 1)
        .map_err(|err| invalid_input(format!("{source}: {err}")))?;
    let mut reader = &file;
    let mut read_frame = |sample: &re_mp4::Sample| -> Result<Vec<u8>, Error> {
        if sample.offset.saturating_add(sample.size) > file_len {
            return Err(invalid_input(format!("{source}: file is truncated")));
        }
        let mut avc = vec![0; sample.size as usize];
        reader.seek(SeekFrom::Start(sample.offset))?;
        reader.read_exact(&mut avc)?;
        converter
            .convert(&avc)
            .map_err(|err| invalid_input(format!("{source}: frame {}: {err}", sample.id)))
    };

    // Every frame is read and converted here so a bad file writes nothing.
    let first_pts = track
        .samples
        .first()
        .map_or(0, |sample| sample.composition_timestamp);
    let mut timestamps = Vec::with_capacity(track.samples.len());
    for sample in &track.samples {
        let pts_us = ((i128::from(sample.composition_timestamp) - i128::from(first_pts))
            * 1_000_000)
            .checked_div(i128::from(track.timescale))
            .ok_or_else(|| invalid_input(format!("{source}: video track has no timescale")))?;
        let timestamp = start + pts_us as i64;
        if timestamps.last().is_some_and(|&last| timestamp <= last) {
            return Err(invalid_input(format!(
                "{source}: frames are stored out of display order (B-frames); {REENCODE}"
            )));
        }
        read_frame(sample)?;
        timestamps.push(timestamp);
    }
    let (Some(&first), Some(&last)) = (timestamps.first(), timestamps.last()) else {
        return Err(invalid_input(format!(
            "{source}: video track has no frames"
        )));
    };

    let id = msg_id(&name);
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
        if let Some(existing) = state
            .get_msg_log(id)
            .and_then(|log| log.timestamps().last())
            && existing.0 >= first
        {
            return Err(invalid_input(format!(
                "{name} already has frames up to {} µs; start after that or use another --name",
                existing.0
            )));
        }
        Ok(())
    })?;

    db.with_state_mut(|state| {
        state.set_msg_metadata(
            id,
            MsgMetadata {
                name: name.clone(),
                schema: opaque_bytes_msg_schema(),
                metadata: HashMap::new(),
            },
            &db.path,
        )
    })?;
    for (sample, &timestamp) in track.samples.iter().zip(&timestamps) {
        db.push_msg(Timestamp(timestamp), id, &read_frame(sample)?)?;
    }
    db.flush_all()?;

    println!(
        "Imported {} frames ({}x{}, {:.1}s) from {source} as \"{name}\", first frame at {first} µs",
        timestamps.len(),
        avc1.width,
        avc1.height,
        (last - first) as f64 / 1_000_000.0
    );
    Ok(())
}
