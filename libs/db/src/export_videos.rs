//! Export video message logs to MP4 files.
//!
//! Reads H.264 Annex B NAL units from `State::msg_logs`, parses SPS for
//! resolution, and muxes frames into MP4 via muxide.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Cursor, Write};
use std::path::PathBuf;

use glob::Pattern;
use impeller::types::{PacketId, Timestamp, msg_id};
use impeller_wkt::SensorCameraConfig;
use muxide::api::{MuxerBuilder, VideoCodec};
use muxide::codec::h264::is_h264_keyframe;
use openh264::OpenH264API;
use openh264::decoder::Decoder;
use openh264::encoder::{
    BitRate, Encoder, EncoderConfig, FrameRate, IntraFramePeriod, RateControlMode, SpsPpsStrategy,
};
use openh264::formats::{RgbaSliceU8, YUVBuffer, YUVSource};
use scuffle_h264::Sps;
use serde::Serialize;

use crate::msg_log::MsgLog;
use crate::{Component, DB, Error, State, copy_file_native};

/// Annex B start code (4-byte).
const START_CODE_4: &[u8] = &[0x00, 0x00, 0x00, 0x01];
/// Annex B start code (3-byte).
const START_CODE_3: &[u8] = &[0x00, 0x00, 0x01];
/// SPS NAL unit type.
const NAL_TYPE_SPS: u8 = 7;
const TIMESTAMP_MANIFEST_FILE: &str = "video-timestamps.json";
const TIMESTAMP_MANIFEST_SCHEMA: &str = "ElodinVideoTimestampManifestV1";

#[derive(Debug, Serialize)]
struct VideoTimestampManifest {
    schema: &'static str,
    streams: Vec<VideoTimestampStream>,
}

#[derive(Debug, Serialize)]
pub(crate) struct VideoTimestampStream {
    message_name: String,
    output_file: String,
    /// Database timestamp of each frame written to the MP4, in file order.
    pub(crate) frame_timestamps_us: Vec<i64>,
    source_frame_count: usize,
    skipped_leading_frames: usize,
    pub(crate) skipped_malformed_frames: usize,
    pub(crate) skipped_missing_frames: usize,
}

fn write_timestamp_manifest(
    output_path: &std::path::Path,
    mut streams: Vec<VideoTimestampStream>,
) -> Result<(), Error> {
    streams.sort_by(|left, right| {
        left.message_name
            .cmp(&right.message_name)
            .then_with(|| left.output_file.cmp(&right.output_file))
    });
    let report = VideoTimestampManifest {
        schema: TIMESTAMP_MANIFEST_SCHEMA,
        streams,
    };
    let mut json = serde_json::to_vec_pretty(&report).map_err(io::Error::other)?;
    json.push(b'\n');
    std::fs::write(output_path.join(TIMESTAMP_MANIFEST_FILE), json)?;
    Ok(())
}

fn invalid_data(message: impl Into<String>) -> Error {
    Error::Io(io::Error::new(io::ErrorKind::InvalidData, message.into()))
}

fn safe_output_name(name: &str) -> String {
    name.replace([std::path::MAIN_SEPARATOR, '/'], "_")
}

pub(crate) fn starts_with_start_code(payload: &[u8]) -> bool {
    payload.starts_with(START_CODE_4) || payload.starts_with(START_CODE_3)
}

/// Find the first SPS NAL unit in Annex B payload.
/// Returns the NAL unit bytes (including the NAL header byte), without the start code.
fn find_sps_nal(payload: &[u8]) -> Option<&[u8]> {
    let mut i = 0;
    while i < payload.len() {
        let rest = &payload[i..];
        let (start_len, nal_start) = if rest.starts_with(START_CODE_4) {
            (4, i + 4)
        } else if rest.starts_with(START_CODE_3) {
            (3, i + 3)
        } else {
            i += 1;
            continue;
        };
        i += start_len;
        if nal_start >= payload.len() {
            break;
        }
        let nal_header = payload[nal_start];
        let nal_type = nal_header & 0x1F;
        if nal_type == NAL_TYPE_SPS {
            let search_from = nal_start + 1;
            let end = payload[search_from..]
                .windows(START_CODE_4.len())
                .position(|w| w == START_CODE_4)
                .map(|p| search_from + p)
                .or_else(|| {
                    payload[search_from..]
                        .windows(START_CODE_3.len())
                        .position(|w| w == START_CODE_3)
                        .map(|p| search_from + p)
                })
                .unwrap_or(payload.len());
            return Some(&payload[nal_start..end]);
        }
        // Skip to next start code
        while i < payload.len() {
            if payload[i..].starts_with(START_CODE_4) || payload[i..].starts_with(START_CODE_3) {
                break;
            }
            i += 1;
        }
    }
    None
}

/// Convert one packed RGBA frame into the I420 layout expected by OpenH264.
pub(crate) fn rgba_to_i420(
    payload: &[u8],
    width: usize,
    height: usize,
) -> Result<YUVBuffer, Error> {
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(invalid_data(format!(
            "sensor camera dimensions must be even for I420: {}x{}",
            width, height
        )));
    }
    let expected_bytes = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| invalid_data("sensor camera frame dimensions overflow"))?;
    if payload.len() != expected_bytes {
        return Err(invalid_data(format!(
            "unexpected sensor camera frame size {} (expected {})",
            payload.len(),
            expected_bytes
        )));
    }
    let rgba = RgbaSliceU8::new(payload, (width, height));
    Ok(YUVBuffer::from_rgb_source(rgba))
}

pub(crate) fn gray8_to_i420(
    payload: &[u8],
    width: usize,
    height: usize,
) -> Result<YUVBuffer, Error> {
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(invalid_data(format!(
            "sensor camera dimensions must be even for I420: {}x{}",
            width, height
        )));
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| invalid_data("sensor camera frame dimensions overflow"))?;
    if payload.len() != pixels {
        return Err(invalid_data(format!(
            "unexpected gray8 sensor camera frame size {} (expected {})",
            payload.len(),
            pixels
        )));
    }
    let mut yuv = Vec::with_capacity(pixels + pixels / 2);
    yuv.extend(
        payload
            .iter()
            .map(|&value| ((u16::from(value) * 219 + 127) / 255 + 16) as u8),
    );
    yuv.resize(pixels + pixels / 2, 128);
    Ok(YUVBuffer::from_vec(yuv, width, height))
}

pub(crate) struct SensorEncoder {
    encoder: Encoder,
}

impl SensorEncoder {
    pub(crate) fn new(width: u32, height: u32, fps: f32) -> Result<Self, Error> {
        let fps = if fps.is_finite() && fps > 0.0 {
            fps
        } else {
            1.0
        };
        let keyframe_interval = (fps.ceil() as u32).max(1).saturating_mul(2);
        let target_bitrate = ((width as f64) * (height as f64) * (fps as f64) * 3.0)
            .clamp(300_000.0, 12_000_000.0) as u32;
        let config = EncoderConfig::new()
            .bitrate(BitRate::from_bps(target_bitrate))
            .skip_frames(false)
            .max_frame_rate(FrameRate::from_hz(fps))
            .rate_control_mode(RateControlMode::Off)
            .sps_pps_strategy(SpsPpsStrategy::ConstantId)
            .intra_frame_period(IntraFramePeriod::from_num_frames(keyframe_interval));
        let encoder = Encoder::with_api_config(OpenH264API::from_source(), config)
            .map_err(|e| invalid_data(format!("openh264 encoder init: {}", e)))?;
        Ok(Self { encoder })
    }

    pub(crate) fn encode_frame(&mut self, yuv: &impl YUVSource) -> Result<Vec<u8>, Error> {
        self.encoder
            .encode(yuv)
            .map(|bitstream| bitstream.to_vec())
            .map_err(|e| invalid_data(format!("openh264 encode: {}", e)))
    }
}

pub(crate) fn sensor_camera_export_fps(cfg: &SensorCameraConfig, default_fps: u32) -> f32 {
    if cfg.fps.is_finite() && cfg.fps > 0.0 {
        cfg.fps
    } else {
        default_fps.max(1) as f32
    }
}

pub(crate) struct FrameSelector {
    fps: u32,
    origin: Option<i64>,
    bucket: i128,
}

impl FrameSelector {
    pub(crate) fn new(fps: u32) -> Self {
        Self {
            fps,
            origin: None,
            bucket: 0,
        }
    }

    pub(crate) fn select(&mut self, current: i64) -> bool {
        let Some(origin) = self.origin else {
            self.origin = Some(current);
            return true;
        };
        // One-microsecond tolerance preserves exact-rate timestamps truncated to integer µs.
        let bucket =
            (i128::from(current) - i128::from(origin) + 1) * i128::from(self.fps) / 1_000_000;
        if bucket <= self.bucket {
            return false;
        }
        self.bucket = bucket;
        true
    }
}

/// Export a single H.264 Annex B message log to an MP4 file.
fn export_one_h264(
    msg_log: &MsgLog,
    name: &str,
    output_path: &std::path::Path,
    default_fps: u32,
    max_fps: Option<u32>,
    log: &mut dyn Write,
) -> Result<Option<VideoTimestampStream>, Error> {
    let timestamps = msg_log.timestamps();
    if timestamps.is_empty() {
        eprintln!("  {}: no frames, skipping", name);
        return Ok(None);
    }

    let mut sps_bytes: Option<Vec<u8>> = None;
    for &ts in timestamps {
        if let Some(payload) = msg_log.get(ts)
            && let Some(sps) = find_sps_nal(&payload)
        {
            sps_bytes = Some(sps.to_vec());
            break;
        }
    }
    let sps_bytes = match sps_bytes {
        Some(b) => b,
        None => {
            eprintln!("  {}: no SPS NAL found, skipping", name);
            return Ok(None);
        }
    };

    let sps = Sps::parse_with_emulation_prevention(Cursor::new(sps_bytes)).map_err(|e| {
        Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("SPS parse error: {}", e),
        ))
    })?;
    let width = sps.width() as u32;
    let height = sps.height() as u32;
    let fps = sps.frame_rate().unwrap_or(default_fps as f64);
    if let Some(max_fps) = max_fps {
        if let Some(timestamp) = timestamps
            .iter()
            .find(|&&timestamp| msg_log.get(timestamp).is_none())
        {
            return Err(invalid_data(format!(
                "{name}: frame at {} is missing",
                timestamp.0
            )));
        }
        let first_idr = timestamps.iter().position(|&timestamp| {
            msg_log
                .get(timestamp)
                .is_some_and(|payload| is_h264_keyframe(&payload))
        });
        if let Some(first_idr) = first_idr {
            let mut selector = FrameSelector::new(max_fps);
            let selected: Vec<_> = timestamps[first_idr..]
                .iter()
                .enumerate()
                .filter_map(|(offset, timestamp)| {
                    if selector.select(timestamp.0) {
                        Some(first_idr + offset)
                    } else {
                        None
                    }
                })
                .collect();
            if selected.len() < timestamps.len() - first_idr {
                return export_one_h264_capped(
                    msg_log,
                    name,
                    output_path,
                    width,
                    height,
                    max_fps,
                    first_idr,
                    &selected,
                    log,
                );
            }
        }
    }

    let safe_name = safe_output_name(name);
    let output_file = format!("{}.mp4", safe_name);
    let mp4_path = output_path.join(&output_file);
    let file = File::create(&mp4_path)?;
    let mut muxer = MuxerBuilder::new(file)
        .video(VideoCodec::H264, width, height, fps)
        .with_fast_start(true)
        .build()
        .map_err(|e| {
            Error::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("muxide: {}", e),
            ))
        })?;

    let remove_partial = |path: &std::path::Path| {
        let _ = std::fs::remove_file(path);
    };

    let mut start_ts = None;
    let mut written = 0usize;
    let mut skipped_leading_frames = 0usize;
    let mut skipped_missing_frames = 0usize;
    let mut encoded_timestamps = Vec::with_capacity(timestamps.len());
    for &ts in timestamps {
        let payload = match msg_log.get(ts) {
            Some(p) => p,
            None => {
                skipped_missing_frames += 1;
                continue;
            }
        };
        let keyframe = is_h264_keyframe(&payload);
        if start_ts.is_none() {
            if !keyframe {
                skipped_leading_frames += 1;
                continue;
            }
            start_ts = Some(ts);
        }
        let first_ts = start_ts.expect("start_ts set");
        let pts_secs = (ts.0 - first_ts.0) as f64 / 1_000_000.0;
        if let Err(e) = muxer.write_video(pts_secs, &payload, keyframe) {
            drop(muxer);
            remove_partial(&mp4_path);
            return Err(invalid_data(format!("muxide write_video: {}", e)));
        }
        written += 1;
        encoded_timestamps.push(ts.0);
    }

    if written == 0 {
        eprintln!("  {}: no IDR after leading P-frames, skipping", name);
        drop(muxer);
        remove_partial(&mp4_path);
        return Ok(None);
    }

    if let Err(e) = muxer.finish_with_stats() {
        remove_partial(&mp4_path);
        return Err(invalid_data(format!("muxide finish: {}", e)));
    }

    let first_ts = start_ts.expect("start_ts set");
    let last_ts = timestamps[timestamps.len() - 1];
    let duration_secs = (last_ts.0 - first_ts.0) as f64 / 1_000_000.0;
    let skipped = timestamps.len().saturating_sub(written);
    writeln!(log, "  {}: {} frames, {:.1}s", name, written, duration_secs)?;
    if skipped > 0 {
        writeln!(
            log,
            "    Skipped {skipped} leading non-IDR frame(s) (e.g. after trim)"
        )?;
    }
    writeln!(
        log,
        "    Detected resolution: {}x{} from SPS (frame rate: {} fps)",
        width, height, fps
    )?;
    writeln!(
        log,
        "    Exported {} ({} frames, {} fps, fast-start)",
        mp4_path.display(),
        written,
        fps
    )?;
    Ok(Some(VideoTimestampStream {
        message_name: name.to_string(),
        output_file,
        frame_timestamps_us: encoded_timestamps,
        source_frame_count: timestamps.len(),
        skipped_leading_frames,
        skipped_malformed_frames: 0,
        skipped_missing_frames,
    }))
}

#[allow(clippy::too_many_arguments)]
fn export_one_h264_capped(
    msg_log: &MsgLog,
    name: &str,
    output_path: &std::path::Path,
    width: u32,
    height: u32,
    fps: u32,
    first_idr: usize,
    selected: &[usize],
    log: &mut dyn Write,
) -> Result<Option<VideoTimestampStream>, Error> {
    let timestamps = msg_log.timestamps();
    let safe_name = safe_output_name(name);
    let output_file = format!("{safe_name}.mp4");
    let mp4_path = output_path.join(&output_file);
    let result = (|| {
        let file = File::create(&mp4_path)?;
        let mut decoder =
            Decoder::new().map_err(|e| invalid_data(format!("openh264 decoder init: {e}")))?;
        let mut encoder = SensorEncoder::new(width, height, fps as f32)?;
        let mut muxer = MuxerBuilder::new(file)
            .video(VideoCodec::H264, width, height, f64::from(fps))
            .with_fast_start(true)
            .build()
            .map_err(|e| invalid_data(format!("muxide: {e}")))?;
        let first_timestamp = timestamps[selected[0]].0;
        let mut selected = selected.iter().copied().peekable();
        let mut encoded_timestamps = Vec::new();
        for (index, &timestamp) in timestamps.iter().enumerate().skip(first_idr) {
            let payload = msg_log.get(timestamp).ok_or_else(|| {
                invalid_data(format!("{name}: frame at {} is missing", timestamp.0))
            })?;
            let decoded = decoder
                .decode(&payload)
                .map_err(|e| invalid_data(format!("{name}: frame at {}: {e}", timestamp.0)))?
                .ok_or_else(|| {
                    invalid_data(format!("{name}: frame at {} did not decode", timestamp.0))
                })?;
            if decoded.dimensions() != (width as usize, height as usize) {
                return Err(invalid_data(format!(
                    "{name}: frame at {} changed resolution",
                    timestamp.0
                )));
            }
            if selected.peek().copied() != Some(index) {
                continue;
            }
            selected.next();
            let annexb = encoder.encode_frame(&decoded)?;
            if annexb.is_empty() {
                return Err(invalid_data(format!(
                    "{name}: frame at {} did not encode",
                    timestamp.0
                )));
            }
            let pts_secs =
                (i128::from(timestamp.0) - i128::from(first_timestamp)) as f64 / 1_000_000.0;
            muxer
                .write_video(pts_secs, &annexb, is_h264_keyframe(&annexb))
                .map_err(|e| invalid_data(format!("muxide write_video: {e}")))?;
            encoded_timestamps.push(timestamp.0);
        }
        let delayed = decoder
            .flush_remaining()
            .map_err(|e| invalid_data(format!("{name}: decoder flush: {e}")))?;
        if selected.next().is_some() || !delayed.is_empty() {
            return Err(invalid_data(format!(
                "{name}: frames are missing or stored out of display order"
            )));
        }
        muxer
            .finish_with_stats()
            .map_err(|e| invalid_data(format!("muxide finish: {e}")))?;
        writeln!(
            log,
            "  {name}: {} of {} frames (capped at {fps} fps)",
            encoded_timestamps.len(),
            timestamps.len() - first_idr
        )?;
        Ok(Some(VideoTimestampStream {
            message_name: name.to_string(),
            output_file,
            frame_timestamps_us: encoded_timestamps,
            source_frame_count: timestamps.len(),
            skipped_leading_frames: first_idr,
            skipped_malformed_frames: 0,
            skipped_missing_frames: 0,
        }))
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(mp4_path);
    }
    result
}

/// Export a raw RGBA sensor-camera message log by encoding it to H.264 first.
fn export_one_sensor(
    msg_log: &MsgLog,
    name: &str,
    output_path: &std::path::Path,
    cfg: &SensorCameraConfig,
    default_fps: u32,
    max_fps: Option<u32>,
    log: &mut dyn Write,
) -> Result<Option<VideoTimestampStream>, Error> {
    if let Some(max_fps) = max_fps {
        return export_one_sensor_capped(
            msg_log,
            name,
            output_path,
            cfg,
            default_fps,
            max_fps,
            log,
        );
    }
    let timestamps = msg_log.timestamps();
    if timestamps.is_empty() {
        eprintln!("  {}: no frames, skipping", name);
        return Ok(None);
    }

    let width = cfg.width;
    let height = cfg.height;
    let fps = sensor_camera_export_fps(cfg, default_fps);
    let safe_name = safe_output_name(name);
    let output_file = format!("{}.mp4", safe_name);
    let mp4_path = output_path.join(&output_file);
    let file = File::create(&mp4_path)?;
    let mut encoder = SensorEncoder::new(width, height, fps)?;
    let mut muxer = MuxerBuilder::new(file)
        .video(VideoCodec::H264, width, height, f64::from(fps))
        .with_fast_start(true)
        .build()
        .map_err(|e| invalid_data(format!("muxide: {}", e)))?;

    let first_ts = timestamps[0];
    let mut encoded_count = 0usize;
    let mut skipped_count = 0usize;
    let mut skipped_missing_frames = 0usize;
    let mut encoded_timestamps = Vec::with_capacity(timestamps.len());
    for &ts in timestamps {
        let Some(payload) = msg_log.get(ts) else {
            skipped_missing_frames += 1;
            continue;
        };
        let yuv = match if cfg.format == "gray8" {
            gray8_to_i420(&payload, width as usize, height as usize)
        } else {
            rgba_to_i420(&payload, width as usize, height as usize)
        } {
            Ok(yuv) => yuv,
            Err(e) => {
                eprintln!("  {}: skipping frame at {}: {}", name, ts.0, e);
                skipped_count += 1;
                continue;
            }
        };
        let annexb = encoder.encode_frame(&yuv)?;
        if annexb.is_empty() {
            continue;
        }
        let pts_secs = (ts.0 - first_ts.0) as f64 / 1_000_000.0;
        let keyframe = is_h264_keyframe(&annexb);
        muxer
            .write_video(pts_secs, &annexb, keyframe)
            .map_err(|e| invalid_data(format!("muxide write_video: {}", e)))?;
        encoded_count += 1;
        encoded_timestamps.push(ts.0);
    }

    if encoded_count == 0 {
        eprintln!("  {}: no valid sensor_camera frames, skipping", name);
        drop(muxer);
        let _ = std::fs::remove_file(&mp4_path);
        return Ok(None);
    }

    let _stats = muxer
        .finish_with_stats()
        .map_err(|e| invalid_data(format!("muxide finish: {}", e)))?;

    let frame_count = timestamps.len();
    let duration_secs = if frame_count > 0 {
        (timestamps[frame_count - 1].0 - first_ts.0) as f64 / 1_000_000.0
    } else {
        0.0
    };
    writeln!(
        log,
        "  {}: {} frames, {:.1}s, {}x{} (sensor_camera, encoded)",
        name, encoded_count, duration_secs, width, height
    )?;
    if skipped_count > 0 {
        writeln!(log, "    Skipped {} malformed frame(s)", skipped_count)?;
    }
    writeln!(
        log,
        "    Exported {} ({} frames, {} fps, fast-start)",
        mp4_path.display(),
        encoded_count,
        f64::from(fps)
    )?;
    Ok(Some(VideoTimestampStream {
        message_name: name.to_string(),
        output_file,
        frame_timestamps_us: encoded_timestamps,
        source_frame_count: timestamps.len(),
        skipped_leading_frames: 0,
        skipped_malformed_frames: skipped_count,
        skipped_missing_frames,
    }))
}

fn export_one_sensor_capped(
    msg_log: &MsgLog,
    name: &str,
    output_path: &std::path::Path,
    cfg: &SensorCameraConfig,
    default_fps: u32,
    max_fps: u32,
    log: &mut dyn Write,
) -> Result<Option<VideoTimestampStream>, Error> {
    let timestamps = msg_log.timestamps();
    if timestamps.is_empty() {
        return Ok(None);
    }
    let width = cfg.width as usize;
    let height = cfg.height as usize;
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return Err(invalid_data(format!(
            "sensor camera dimensions must be even for I420: {width}x{height}"
        )));
    }
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| invalid_data("sensor camera frame dimensions overflow"))?;
    let expected_bytes = if cfg.format == "gray8" {
        pixels
    } else {
        pixels
            .checked_mul(4)
            .ok_or_else(|| invalid_data("sensor camera frame dimensions overflow"))?
    };
    let fps = sensor_camera_export_fps(cfg, default_fps).min(max_fps as f32);
    let safe_name = safe_output_name(name);
    let output_file = format!("{safe_name}.mp4");
    let mp4_path = output_path.join(&output_file);
    let result = (|| {
        let file = File::create(&mp4_path)?;
        let mut encoder = SensorEncoder::new(cfg.width, cfg.height, fps)?;
        let mut muxer = MuxerBuilder::new(file)
            .video(VideoCodec::H264, cfg.width, cfg.height, f64::from(fps))
            .with_fast_start(true)
            .build()
            .map_err(|e| invalid_data(format!("muxide: {e}")))?;
        let mut selector = FrameSelector::new(max_fps);
        let mut encoded_timestamps = Vec::new();
        for &timestamp in timestamps {
            let payload = msg_log.get(timestamp).ok_or_else(|| {
                invalid_data(format!("{name}: frame at {} is missing", timestamp.0))
            })?;
            if payload.len() != expected_bytes {
                return Err(invalid_data(format!(
                    "unexpected sensor camera frame size {} (expected {})",
                    payload.len(),
                    expected_bytes
                )));
            }
            if !selector.select(timestamp.0) {
                continue;
            }
            let yuv = if cfg.format == "gray8" {
                gray8_to_i420(&payload, width, height)?
            } else {
                rgba_to_i420(&payload, width, height)?
            };
            let annexb = encoder.encode_frame(&yuv)?;
            if annexb.is_empty() {
                return Err(invalid_data(format!(
                    "{name}: frame at {} did not encode",
                    timestamp.0
                )));
            }
            let pts_secs =
                (i128::from(timestamp.0) - i128::from(timestamps[0].0)) as f64 / 1_000_000.0;
            muxer
                .write_video(pts_secs, &annexb, is_h264_keyframe(&annexb))
                .map_err(|e| invalid_data(format!("muxide write_video: {e}")))?;
            encoded_timestamps.push(timestamp.0);
        }
        muxer
            .finish_with_stats()
            .map_err(|e| invalid_data(format!("muxide finish: {e}")))?;
        writeln!(
            log,
            "  {name}: {} of {} frames (capped at {max_fps} fps)",
            encoded_timestamps.len(),
            timestamps.len()
        )?;
        Ok(Some(VideoTimestampStream {
            message_name: name.to_string(),
            output_file,
            frame_timestamps_us: encoded_timestamps,
            source_frame_count: timestamps.len(),
            skipped_leading_frames: 0,
            skipped_malformed_frames: 0,
            skipped_missing_frames: 0,
        }))
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(mp4_path);
    }
    result
}

/// Write `<name>.mp4` under `output_path`. Progress goes to `log`, skip reasons to stderr.
pub(crate) fn export_one(
    msg_log: &MsgLog,
    name: &str,
    output_path: &std::path::Path,
    default_fps: u32,
    sensor_cfg: Option<&SensorCameraConfig>,
    log: &mut dyn Write,
) -> Result<Option<VideoTimestampStream>, Error> {
    export_one_inner(
        msg_log,
        name,
        output_path,
        default_fps,
        sensor_cfg,
        None,
        log,
    )
}

pub(crate) fn export_one_capped(
    msg_log: &MsgLog,
    name: &str,
    output_path: &std::path::Path,
    default_fps: u32,
    sensor_cfg: Option<&SensorCameraConfig>,
    max_fps: u32,
    log: &mut dyn Write,
) -> Result<Option<VideoTimestampStream>, Error> {
    export_one_inner(
        msg_log,
        name,
        output_path,
        default_fps,
        sensor_cfg,
        Some(max_fps),
        log,
    )
}

#[allow(clippy::too_many_arguments)]
fn export_one_inner(
    msg_log: &MsgLog,
    name: &str,
    output_path: &std::path::Path,
    default_fps: u32,
    sensor_cfg: Option<&SensorCameraConfig>,
    max_fps: Option<u32>,
    log: &mut dyn Write,
) -> Result<Option<VideoTimestampStream>, Error> {
    match sensor_cfg {
        Some(cfg) if cfg.format == "h264" => {
            let fps = sensor_camera_export_fps(cfg, default_fps).round().max(1.0) as u32;
            export_one_h264(msg_log, name, output_path, fps, max_fps, log)
        }
        Some(cfg) => export_one_sensor(msg_log, name, output_path, cfg, default_fps, max_fps, log),
        None => export_one_h264(msg_log, name, output_path, default_fps, max_fps, log),
    }
}

/// Sensor cameras keyed by the message log their frames are recorded to.
pub(crate) fn sensor_cameras(state: &State) -> HashMap<PacketId, SensorCameraConfig> {
    let Some(json) = state.db_config.metadata.get("sensor_cameras") else {
        return HashMap::new();
    };
    match serde_json::from_str::<Vec<SensorCameraConfig>>(json) {
        Ok(cameras) => cameras
            .into_iter()
            .map(|camera| (msg_id(&camera.camera_name), camera))
            .collect(),
        Err(e) => {
            eprintln!("Warning: failed to parse sensor_cameras metadata: {}", e);
            HashMap::new()
        }
    }
}

/// Every message log with its name, sorted by name: the log's metadata name,
/// else its sensor camera, else a schematic `video_stream` for it, else `msg-<id>`.
pub(crate) fn named_logs<'a>(
    state: &'a State,
    cameras: &HashMap<PacketId, SensorCameraConfig>,
    schematic_names: &HashMap<PacketId, String>,
) -> Vec<(PacketId, String, &'a MsgLog)> {
    let mut logs: Vec<_> = state
        .msg_logs
        .iter()
        .map(|(packet_id, msg_log)| {
            let name = msg_log
                .metadata()
                .map(|m| m.name.clone())
                .or_else(|| {
                    cameras
                        .get(packet_id)
                        .map(|camera| camera.camera_name.clone())
                })
                .or_else(|| schematic_names.get(packet_id).cloned())
                .unwrap_or_else(|| format!("msg-{}", u16::from_le_bytes(*packet_id)));
            (*packet_id, name, msg_log)
        })
        .collect();
    logs.sort_by(|left, right| left.1.cmp(&right.1).then_with(|| left.0.cmp(&right.0)));
    logs
}

/// Build a mapping from msg PacketId to friendly name by scanning the
/// schematic KDL for `video_stream "name"` entries and computing `msg_id(name)`.
pub(crate) fn video_name_map_from_schematic(schematic: &str) -> HashMap<PacketId, String> {
    let mut map = HashMap::new();
    // Parse KDL entries like:  video_stream "test-video" name="Test Pattern"
    // The first string argument after the node name is the msg_name.
    for line in schematic.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("video_stream") {
            let rest = rest.trim();
            // Extract the first quoted string argument (the msg_name)
            if let Some(start) = rest.find('"')
                && let Some(end) = rest[start + 1..].find('"')
            {
                let msg_name = &rest[start + 1..start + 1 + end];
                if !msg_name.is_empty() {
                    let id = msg_id(msg_name);
                    map.insert(id, msg_name.to_string());
                }
            }
        }
    }
    map
}

/// Export video message logs to MP4 files.
///
/// * `db_path` - Path to the database directory
/// * `output_path` - Directory to write MP4 files
/// * `pattern` - Optional glob pattern to filter message logs by name
/// * `fps` - Default frame rate when SPS has no timing_info (default 30)
pub fn run(
    db_path: PathBuf,
    output_path: PathBuf,
    pattern: Option<String>,
    fps: u32,
) -> Result<(), Error> {
    if !db_path.exists() {
        return Err(Error::MissingDbState(db_path));
    }
    let db_state_path = db_path.join("db_state");
    if !db_state_path.exists() {
        return Err(Error::MissingDbState(db_state_path));
    }

    let glob_pattern = pattern
        .as_ref()
        .map(|p| Pattern::new(p))
        .transpose()
        .map_err(|e| {
            Error::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("Invalid glob pattern: {}", e),
            ))
        })?;

    println!("Opening database: {}", db_path.display());
    let db = DB::open(db_path)?;
    std::fs::create_dir_all(&output_path)?;
    println!("Exporting videos to: {}", output_path.display());
    if let Some(ref p) = pattern {
        println!("Filter pattern: {}", p);
    }
    println!();

    // Build a fallback name map from the active schematic's video_stream entries
    // (read outside `with_state` to avoid re-entrant locking on the asset read).
    let schematic_names = db
        .read_active_schematic()
        .map(|content| video_name_map_from_schematic(&content))
        .unwrap_or_default();

    let db_path = db.path.clone();
    let exported = db.with_state(|state| {
        let sensor_by_msg_id = sensor_cameras(state);
        let mut video_logs = named_logs(state, &sensor_by_msg_id, &schematic_names);
        if let Some(ref pat) = glob_pattern {
            video_logs.retain(|(_, name, _)| pat.matches(name));
        }
        video_logs.retain(|(_, name, _)| {
            // Both would be written to <name>.mp4, and a video_stream panel plays the asset.
            let shadowed = state
                .component_metadata
                .values()
                .any(|metadata| metadata.video_asset().is_some() && metadata.name == *name);
            if shadowed {
                println!("  {name}: exporting the imported asset instead of the message log");
            }
            !shadowed
        });
        let asset_count = state
            .component_metadata
            .values()
            .filter(|metadata| {
                metadata.video_asset().is_some()
                    && glob_pattern
                        .as_ref()
                        .is_none_or(|pattern| pattern.matches(&metadata.name))
            })
            .count();
        println!("Found {} video stream(s)", video_logs.len() + asset_count);
        let mut streams = Vec::new();
        for (packet_id, name, msg_log) in video_logs {
            let sensor_cfg = sensor_by_msg_id.get(&packet_id);
            match export_one(
                msg_log,
                &name,
                &output_path,
                fps,
                sensor_cfg,
                &mut io::stdout(),
            ) {
                Ok(Some(stream)) => streams.push(stream),
                Ok(None) => {}
                Err(e) => {
                    eprintln!("  {}: error: {}", name, e);
                }
            }
        }
        for metadata in state.component_metadata.values() {
            let Some(key) = metadata.video_asset() else {
                continue;
            };
            if let Some(ref pat) = glob_pattern
                && !pat.matches(&metadata.name)
            {
                continue;
            }
            let timestamps = state
                .get_component(metadata.component_id)
                .map(frame_index_timestamps)
                .unwrap_or_default();
            let file_name = format!("{}.mp4", safe_output_name(&metadata.name));
            let destination = output_path.join(&file_name);
            let source = db_path.join("assets").join(key);
            match copy_file_native(&source, &destination) {
                Ok(()) => streams.push(VideoTimestampStream {
                    message_name: metadata.name.clone(),
                    output_file: file_name,
                    source_frame_count: timestamps.len(),
                    frame_timestamps_us: timestamps,
                    skipped_leading_frames: 0,
                    skipped_malformed_frames: 0,
                    skipped_missing_frames: 0,
                }),
                Err(err) => eprintln!("  {}: error: {}", metadata.name, err),
            }
        }
        streams
    });
    let exported_count = exported.len();
    write_timestamp_manifest(&output_path, exported)?;
    println!();
    println!("Export complete: {} video(s) exported", exported_count);
    println!(
        "Timestamp manifest: {}",
        output_path.join(TIMESTAMP_MANIFEST_FILE).display()
    );
    Ok(())
}

fn frame_index_timestamps(component: &Component) -> Vec<i64> {
    let Some((timestamps, data)) = component
        .time_series
        .get_range(&(Timestamp(i64::MIN)..Timestamp(i64::MAX)))
    else {
        return Vec::new();
    };
    let (samples, _) = data.as_chunks::<8>();
    timestamps
        .iter()
        .zip(samples)
        .filter_map(|(timestamp, bytes)| {
            let index = i64::from_le_bytes(*bytes);
            (index >= 0).then_some(timestamp.0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use openh264::formats::YUVSource;

    fn color(r: f32, g: f32, b: f32, a: f32) -> impeller_wkt::Color {
        impeller_wkt::Color { r, g, b, a }
    }

    fn sensor_camera_config(fps: f32) -> SensorCameraConfig {
        SensorCameraConfig {
            entity_name: "drone".to_string(),
            camera_name: "drone.fpv".to_string(),
            width: 32,
            height: 32,
            fov_degrees: 90.0,
            near: 0.02,
            far: 100.0,
            pos_offset: [0.0; 3],
            rot_offset: [0.0; 3],
            format: "rgba".to_string(),
            effect: "normal".to_string(),
            effect_params: serde_json::json!({}),
            create_frustum: false,
            show_ellipsoids: false,
            frustums_color: color(0.0, 1.0, 0.4, 0.4),
            projection_color: color(0.0, 1.0, 0.4, 0.1),
            frustums_thickness: 0.008,
            fps,
            ..Default::default()
        }
    }

    #[test]
    fn sensor_camera_export_fps_prefers_valid_config() {
        assert_eq!(
            sensor_camera_export_fps(&sensor_camera_config(60.0), 30),
            60.0
        );
        assert_eq!(
            sensor_camera_export_fps(&sensor_camera_config(0.0), 30),
            30.0
        );
        assert_eq!(
            sensor_camera_export_fps(&sensor_camera_config(f32::NAN), 30),
            30.0
        );
    }

    #[test]
    fn frame_cap_uses_rational_buckets_and_keeps_truncated_timestamps() {
        let mut selector = FrameSelector::new(24);
        let selected: Vec<_> = [0, 16_667, 33_334, 50_000, 66_667, 83_333]
            .into_iter()
            .filter(|timestamp| selector.select(*timestamp))
            .collect();
        assert_eq!(selected, [0, 50_000, 83_333]);

        let mut selector = FrameSelector::new(24);
        assert!(
            [0, 41_666, 83_333]
                .into_iter()
                .all(|timestamp| selector.select(timestamp))
        );
    }

    #[test]
    fn rgba_to_i420_known_colors() {
        let cases = [
            ([0, 0, 0, 255], 16, 128, 128),
            ([255, 255, 255, 255], 235, 128, 128),
            ([255, 0, 0, 255], 81, 90, 239),
            ([0, 255, 0, 255], 144, 54, 34),
            ([0, 0, 255, 255], 40, 239, 110),
        ];
        for (pixel, y, u, v) in cases {
            let frame = pixel.repeat(4);
            let yuv = rgba_to_i420(&frame, 2, 2).expect("rgba_to_i420");
            assert_eq!(yuv.y(), [y, y, y, y]);
            assert_eq!(yuv.u(), [u]);
            assert_eq!(yuv.v(), [v]);
        }
    }

    #[test]
    fn rgba_to_i420_dimensions() {
        let width = 6;
        let height = 4;
        let frame = vec![128; width * height * 4];
        let yuv = rgba_to_i420(&frame, width, height).expect("rgba_to_i420");
        assert_eq!(yuv.dimensions(), (width, height));
        assert_eq!(yuv.y().len(), width * height);
        assert_eq!(yuv.u().len(), width * height / 4);
        assert_eq!(yuv.v().len(), width * height / 4);
    }

    #[test]
    fn gray8_to_i420_maps_full_range_luma_to_video_range() {
        let yuv = gray8_to_i420(&[0, 64, 128, 255], 2, 2).expect("gray8_to_i420");
        assert_eq!(yuv.y(), [16, 71, 126, 235]);
        assert_eq!(yuv.u(), [128]);
        assert_eq!(yuv.v(), [128]);
    }
}
