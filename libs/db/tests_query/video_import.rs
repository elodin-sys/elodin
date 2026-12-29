//! `import-video` copies an MP4 into the asset tree and writes a frame index.

use std::path::Path;
use std::process::Command;

use elodin_db::DB;
use elodin_db::video_frames::{VideoFormat, VideoFrames};
use impeller::types::{ComponentId, Timestamp, msg_id};
use impeller_wkt::{
    MsgMetadata, SensorCameraConfig, VIDEO_ASSET_METADATA_KEY, opaque_bytes_msg_schema,
};
use muxide::api::{MuxerBuilder, VideoCodec};
use openh264::OpenH264API;
use openh264::decoder::Decoder;
use openh264::encoder::{Encoder, EncoderConfig, FrameRate, IntraFramePeriod, SpsPpsStrategy};
use openh264::formats::YUVSource;
use openh264::formats::{RgbaSliceU8, YUVBuffer};
use rtsp_ingest::annexb::{annexb_contains_idr, nal_type, nal_unit_type, split_annexb_nals};

const WIDTH: usize = 64;
const HEIGHT: usize = 48;
const FRAMES: usize = 30;
// 25 fps lands exactly on the MP4's 90 kHz timescale.
const FRAME_US: i64 = 40_000;
const NAME: &str = "cam";

fn rgba_frame(step: usize) -> Vec<u8> {
    (0..WIDTH * HEIGHT)
        .flat_map(|pixel| [(pixel + step * 7) as u8, (step * 40) as u8, 128, 255])
        .collect()
}

fn encode_frames() -> Vec<Vec<u8>> {
    let config = EncoderConfig::new()
        .skip_frames(false)
        .max_frame_rate(FrameRate::from_hz(25.0))
        .sps_pps_strategy(SpsPpsStrategy::ConstantId)
        .intra_frame_period(IntraFramePeriod::from_num_frames(10));
    let mut encoder =
        Encoder::with_api_config(OpenH264API::from_source(), config).expect("openh264 init");
    (0..FRAMES)
        .map(|step| {
            let frame = rgba_frame(step);
            let rgba = RgbaSliceU8::new(&frame, (WIDTH, HEIGHT));
            encoder
                .encode(&YUVBuffer::from_rgb_source(rgba))
                .expect("openh264 encode")
                .to_vec()
        })
        .collect()
}

fn avcc(annexb: &[u8]) -> Vec<u8> {
    split_annexb_nals(annexb)
        .into_iter()
        .flat_map(|nal| {
            (nal.len() as u32)
                .to_be_bytes()
                .into_iter()
                .chain(nal.iter().copied())
        })
        .collect()
}

fn new_db(path: &Path, start: i64) {
    let db = DB::create(path.to_path_buf()).expect("DB::create");
    db.set_earliest_timestamp(Timestamp(start))
        .expect("set_earliest_timestamp");
}

fn write_clip(path: &Path) -> Vec<Vec<u8>> {
    let frames = encode_frames();
    let mut muxer = MuxerBuilder::new(std::fs::File::create(path).expect("create mp4"))
        .video(VideoCodec::H264, WIDTH as u32, HEIGHT as u32, 25.0)
        .build()
        .expect("muxer");
    for (index, frame) in frames.iter().enumerate() {
        muxer
            .write_video(index as f64 / 25.0, frame, annexb_contains_idr(frame))
            .expect("write_video");
    }
    muxer.finish().expect("finish");
    frames
}

fn index_rows(db: &DB, name: &str) -> (Vec<i64>, Vec<i64>) {
    let id = ComponentId::new(name);
    db.with_state(|state| {
        let component = state
            .get_component(id)
            .unwrap_or_else(|| panic!("{name} index missing"));
        let (timestamps, data) = component
            .time_series
            .get_range(&(Timestamp(i64::MIN)..Timestamp(i64::MAX)))
            .expect("index samples");
        let timestamps = timestamps.iter().map(|timestamp| timestamp.0).collect();
        let (samples, _) = data.as_chunks::<8>();
        let values = samples
            .iter()
            .map(|bytes| i64::from_le_bytes(*bytes))
            .collect();
        (timestamps, values)
    })
}

fn assert_untouched(db_path: &Path, name: &str) {
    assert!(
        !db_path
            .join("assets/videos")
            .join(format!("{name}.mp4"))
            .exists()
    );
    let db = DB::open(db_path.to_path_buf()).expect("DB::open");
    assert!(db.with_state(|state| state.get_component(ComponentId::new(name)).is_none()));
}

#[test]
fn imported_video_is_an_asset_indexed_by_frame() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let clip = tempdir.path().join(format!("{NAME}.mp4"));
    let db_path = tempdir.path().join("db");
    write_clip(&clip);
    let clip_bytes = std::fs::read(&clip).expect("read clip");

    let start = 50_000_000;
    let offset = 5_000_000;
    new_db(&db_path, start);
    elodin_db::import_video::run(
        db_path.clone(),
        clip.clone(),
        None,
        Some(offset),
        None,
        None,
    )
    .expect("import_video");

    let asset = db_path.join("assets/videos").join(format!("{NAME}.mp4"));
    assert_eq!(std::fs::read(&asset).expect("asset"), clip_bytes);

    let db = DB::open(db_path.clone()).expect("DB::open");
    let (timestamps, values) = index_rows(&db, NAME);
    let frames: Vec<i64> = (0..FRAMES as i64).collect();
    assert_eq!(&values[..FRAMES], frames.as_slice());
    assert_eq!(values[FRAMES], -1);
    let expected: Vec<i64> = (0..FRAMES as i64)
        .map(|index| start + offset + index * FRAME_US)
        .collect();
    assert_eq!(&timestamps[..FRAMES], expected.as_slice());
    assert!(timestamps[FRAMES] > expected[FRAMES - 1]);
    let metadata = db.with_state(|state| {
        state
            .get_component_metadata(ComponentId::new(NAME))
            .expect("metadata")
            .clone()
    });
    assert_eq!(
        metadata.video_asset(),
        Some(format!("videos/{NAME}.mp4").as_str())
    );
    assert_eq!(
        metadata
            .metadata
            .get(VIDEO_ASSET_METADATA_KEY)
            .map(String::as_str),
        metadata.video_asset()
    );

    // A message log of the same name, such as a live stream, is not exported over the asset.
    db.with_state_mut(|state| {
        state.set_msg_metadata(
            msg_id(NAME),
            MsgMetadata {
                name: NAME.into(),
                schema: opaque_bytes_msg_schema(),
                metadata: Default::default(),
            },
            &db.path,
        )
    })
    .expect("set_msg_metadata");
    for (index, frame) in encode_frames().iter().enumerate() {
        db.push_msg(Timestamp(index as i64 * FRAME_US), msg_id(NAME), frame)
            .expect("push_msg");
    }
    db.flush_all().expect("flush");
    drop(db);

    let exported = tempdir.path().join("exported");
    elodin_db::export_videos::run(db_path, exported.clone(), None, 25).expect("export_videos");
    assert_eq!(
        std::fs::read(exported.join(format!("{NAME}.mp4"))).expect("exported mp4"),
        clip_bytes
    );
    let manifest: serde_json::Value = serde_json::from_slice(
        &std::fs::read(exported.join("video-timestamps.json")).expect("manifest"),
    )
    .expect("manifest json");
    let streams = manifest["streams"].as_array().expect("streams");
    assert_eq!(streams.len(), 1, "{streams:?}");
    assert_eq!(
        streams[0]["frame_timestamps_us"],
        serde_json::json!(expected)
    );
}

#[test]
fn explicit_frame_timestamps_become_the_frame_index() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let clip = tempdir.path().join(format!("{NAME}.mp4"));
    let db_path = tempdir.path().join("db");
    let times_path = tempdir.path().join("frame_ts_us.txt");
    write_clip(&clip);
    let import = |times: &[i64]| {
        let lines: String = times.iter().map(|time| format!("{time}\n")).collect();
        std::fs::write(&times_path, lines).expect("write timestamps");
        elodin_db::import_video::run_with_timestamps(
            db_path.clone(),
            clip.clone(),
            None,
            None,
            None,
            Some(times_path.clone()),
            None,
        )
    };
    // Uneven capture times, unlike the clip's own 25 fps.
    let times: Vec<i64> = (0..FRAMES as i64)
        .map(|index| 7_000_000 + index * FRAME_US + (index % 3) * 1_500)
        .collect();

    let err = import(&times[1..]).expect_err("one timestamp short");
    assert!(err.to_string().contains("expected 30"), "{err}");
    assert!(!db_path.exists(), "a failed import leaves no database");

    import(&times).expect("import creates the database");
    let playback_start = elodin_db::utils::resolve_playback_start(&db_path)
        .expect("resolve_playback_start")
        .expect("playback start");
    assert_eq!(playback_start.timestamp(), times[0]);
    let db = DB::open(db_path).expect("DB::open");
    let (timestamps, values) = index_rows(&db, NAME);
    assert_eq!(&timestamps[..FRAMES], times.as_slice());
    assert_eq!(timestamps[FRAMES], times[FRAMES - 1] + FRAME_US);
    assert_eq!(values[..2], [0, 1]);
    assert_eq!(values[FRAMES], -1);
}

#[test]
fn fps_reencodes_at_the_requested_rate() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let clip = tempdir.path().join(format!("{NAME}.mp4"));
    let db_path = tempdir.path().join("db");
    write_clip(&clip);
    new_db(&db_path, 1_000_000);

    elodin_db::import_video::run(
        db_path.clone(),
        clip,
        None,
        None,
        None,
        Some(elodin_db::import_video::ReencodeOptions { fps: Some(16.0) }),
    )
    .expect("re-encode at 16 fps");

    let db = DB::open(db_path).expect("DB::open");
    let (timestamps, values) = index_rows(&db, NAME);
    assert_eq!(values.last(), Some(&-1));
    assert!(
        values.len() < FRAMES + 1,
        "16 fps should contain fewer frames than the 25 fps input"
    );
    assert!(
        timestamps[..timestamps.len() - 1]
            .windows(2)
            .all(|pair| pair[1] - pair[0] == 62_500),
        "{timestamps:?}"
    );
}

#[test]
fn reencode_preserves_the_frame_rate() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let clip = tempdir.path().join(format!("{NAME}.mp4"));
    let db_path = tempdir.path().join("db");
    write_clip(&clip);
    new_db(&db_path, 1_000_000);

    elodin_db::import_video::run(
        db_path.clone(),
        clip,
        None,
        None,
        None,
        Some(elodin_db::import_video::ReencodeOptions { fps: None }),
    )
    .expect("re-encode");

    let db = DB::open(db_path).expect("DB::open");
    let (timestamps, values) = index_rows(&db, NAME);
    assert_eq!(values.len(), FRAMES + 1);
    assert_eq!(values.last(), Some(&-1));
    assert!(
        timestamps[..FRAMES]
            .windows(2)
            .all(|pair| pair[1] - pair[0] == FRAME_US),
        "{timestamps:?}"
    );
}

#[test]
fn reencode_keeps_variable_frame_spacing() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let clip = tempdir.path().join("vfr.mp4");
    let db_path = tempdir.path().join("db");
    ffmpeg(&[
        "-f",
        "lavfi",
        "-i",
        "testsrc=size=64x48:rate=10:duration=1",
        "-vf",
        r"setpts=if(eq(mod(N\,2)\,0)\,N*0.15/TB\,(N*0.15+0.05)/TB)",
        "-fps_mode",
        "vfr",
        "-c:v",
        "libx264",
        "-bf",
        "0",
        "-pix_fmt",
        "yuv420p",
        clip.to_str().unwrap(),
    ]);
    let source_pts = frame_pts_us(&clip);
    assert!(
        source_pts
            .windows(2)
            .any(|pair| pair[1] - pair[0] != 100_000),
        "fixture should not already be constant 10 fps: {source_pts:?}"
    );
    new_db(&db_path, 0);

    elodin_db::import_video::run(
        db_path.clone(),
        clip,
        Some("vfr".into()),
        None,
        None,
        Some(elodin_db::import_video::ReencodeOptions { fps: None }),
    )
    .expect("re-encode variable-rate video");

    let db = DB::open(db_path).expect("DB::open");
    let (timestamps, values) = index_rows(&db, "vfr");
    let frames = &timestamps[..timestamps.len() - 1];
    assert_eq!(values.len(), source_pts.len() + 1);
    assert_eq!(values.last(), Some(&-1));
    assert_eq!(frames.len(), source_pts.len());
    for (stored, source) in frames.iter().zip(&source_pts) {
        assert!(
            (stored - source).abs() <= 1,
            "stored {stored} source {source} in {frames:?}"
        );
    }
}

#[test]
fn reencode_handles_duplicate_timestamps() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let clip = tempdir.path().join("dup.mp4");
    let db_path = tempdir.path().join("db");
    let frames = encode_frames();
    // 90 kHz ticks: frames 0 and 1 share PTS 1; later frames use irregular VFR
    // spacing whose total duration is coprime to 90_000 * 15 (1_350_000).
    let pts_ticks: [u64; 15] = [
        1, 1, 1_350, 7_200, 8_600, 14_000, 15_500, 20_450, 21_800, 27_200, 29_900, 33_500, 35_000,
        39_503, 44_903,
    ];
    let mut muxer = MuxerBuilder::new(std::fs::File::create(&clip).expect("create mp4"))
        .video(VideoCodec::H264, WIDTH as u32, HEIGHT as u32, 25.0)
        .build()
        .expect("muxer");
    for (index, (frame, &ticks)) in frames.iter().zip(&pts_ticks).enumerate() {
        let dts_ticks = if index == 0 { 0 } else { ticks };
        muxer
            .write_video_with_dts(
                ticks as f64 / 90_000.0,
                dts_ticks as f64 / 90_000.0,
                frame,
                annexb_contains_idr(frame),
            )
            .expect("write_video_with_dts");
    }
    muxer.finish().expect("finish");
    new_db(&db_path, 0);

    // Without --reencode, the duplicate timestamp at frame 1 is rejected.
    elodin_db::import_video::run(
        db_path.clone(),
        clip.clone(),
        Some("dup".into()),
        None,
        None,
        None,
    )
    .expect_err("duplicate timestamps without reencode are rejected");
    assert_untouched(&db_path, "dup");

    elodin_db::import_video::run(
        db_path.clone(),
        clip,
        Some("dup".into()),
        None,
        None,
        Some(elodin_db::import_video::ReencodeOptions { fps: None }),
    )
    .expect("re-encode video with duplicate timestamps");

    let db = DB::open(db_path).expect("DB::open");
    let (timestamps, values) = index_rows(&db, "dup");
    assert_eq!(values.last(), Some(&-1));
    let stored = &timestamps[..timestamps.len() - 1];
    assert_eq!(stored.len(), pts_ticks.len());
    assert!(
        stored.windows(2).all(|pair| pair[1] > pair[0]),
        "timestamps must be strictly increasing: {stored:?}"
    );
    // Non-duplicate frames retain their source timestamps to within 1 µs.
    for (&actual, &ticks) in stored[2..].iter().zip(&pts_ticks[2..]) {
        let expected = ((i128::from(ticks - pts_ticks[0]) * 1_000_000) / 90_000) as i64;
        assert!(
            (actual - expected).abs() <= 1,
            "stored {actual} expected {expected} in {stored:?}"
        );
    }
}

#[test]
fn reencode_pads_odd_dimensions() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let raw = tempdir.path().join("odd.rgb");
    let clip = tempdir.path().join("odd.mp4");
    let db_path = tempdir.path().join("db");
    std::fs::write(&raw, vec![0u8; 321 * 241 * 3]).expect("raw frame");
    ffmpeg(&[
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "321x241",
        "-r",
        "10",
        "-i",
        raw.to_str().unwrap(),
        "-frames:v",
        "1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv444p",
        "-bf",
        "0",
        clip.to_str().unwrap(),
    ]);
    new_db(&db_path, 0);

    elodin_db::import_video::run(
        db_path.clone(),
        clip,
        Some("odd".into()),
        None,
        None,
        Some(elodin_db::import_video::ReencodeOptions { fps: None }),
    )
    .expect("re-encode odd dimensions");

    let db = DB::open(db_path.clone()).expect("DB::open");
    let (_timestamps, values) = index_rows(&db, "odd");
    assert_eq!(values, vec![0, -1]);
    let stored = db_path.join("assets/videos/odd.mp4");
    let probed = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0",
            stored.to_str().unwrap(),
        ])
        .output()
        .expect("ffprobe");
    assert!(probed.status.success(), "{probed:?}");
    assert_eq!(String::from_utf8_lossy(&probed.stdout).trim(), "322,242");
}

fn ffmpeg(args: &[&str]) {
    let output = Command::new("ffmpeg")
        .arg("-nostdin")
        .arg("-hide_banner")
        .arg("-loglevel")
        .arg("error")
        .arg("-y")
        .args(args)
        .output()
        .expect("ffmpeg");
    assert!(
        output.status.success(),
        "ffmpeg failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn frame_pts_us(path: &Path) -> Vec<i64> {
    let output = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "frame=pts_time",
            "-of",
            "csv=p=0",
        ])
        .arg(path)
        .output()
        .expect("ffprobe");
    assert!(output.status.success(), "{output:?}");
    String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|line| !line.is_empty())
        .map(|line| {
            let pts = line
                .split(',')
                .next()
                .unwrap_or(line)
                .trim()
                .parse::<f64>()
                .unwrap_or_else(|err| panic!("pts {line:?}: {err}"));
            (pts * 1_000_000.0).round() as i64
        })
        .collect()
}

#[test]
fn start_timestamp_places_the_first_frame() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let clip = tempdir.path().join(format!("{NAME}.mp4"));
    let db_path = tempdir.path().join("db");
    write_clip(&clip);
    new_db(&db_path, 1_000_000);

    let start = 10_000_000;
    elodin_db::import_video::run(db_path.clone(), clip, None, None, Some(start), None)
        .expect("import_video");
    let db = DB::open(db_path).expect("DB::open");
    let (timestamps, values) = index_rows(&db, NAME);
    assert_eq!(timestamps[0], start);
    assert_eq!(values[0], 0);
    assert_eq!(timestamps[1] - timestamps[0], FRAME_US);
}

#[test]
fn reordered_frames_are_rejected() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let mp4_path = tempdir.path().join("bframes.mp4");
    let db_path = tempdir.path().join("db");

    let frames = encode_frames();
    let mut muxer = MuxerBuilder::new(std::fs::File::create(&mp4_path).expect("create mp4"))
        .video(VideoCodec::H264, WIDTH as u32, HEIGHT as u32, 25.0)
        .build()
        .expect("muxer");
    for (frame, (pts, dts)) in frames.iter().zip([(1, 0), (3, 1), (2, 2)]) {
        muxer
            .write_video_with_dts(
                f64::from(pts) / 25.0,
                f64::from(dts) / 25.0,
                frame,
                annexb_contains_idr(frame),
            )
            .expect("write_video_with_dts");
    }
    muxer.finish().expect("finish");

    new_db(&db_path, 1_000_000);
    let err = elodin_db::import_video::run(db_path.clone(), mp4_path, None, None, None, None)
        .expect_err("B-frames are rejected");
    assert!(err.to_string().contains("B-frames"), "{err}");
    assert_untouched(&db_path, "bframes");
}

#[test]
fn fragmented_video_is_rejected() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let mp4_path = tempdir.path().join(format!("{NAME}.mp4"));
    let db_path = tempdir.path().join("db");

    let frames = encode_frames();
    let nals = split_annexb_nals(&frames[0]);
    let parameter_set = |kind| {
        nals.iter()
            .find(|nal| nal_unit_type(nal) == Some(kind))
            .expect("parameter set")
            .to_vec()
    };
    let mut muxer = MuxerBuilder::new(std::io::sink())
        .video(VideoCodec::H264, WIDTH as u32, HEIGHT as u32, 25.0)
        .with_sps(parameter_set(nal_type::SPS))
        .with_pps(parameter_set(nal_type::PPS))
        .new_with_fragment()
        .expect("fragmented muxer");
    let mut mp4 = muxer.init_segment();
    for (index, frame) in frames.iter().enumerate() {
        let dts = index as u64 * 3_600;
        muxer
            .write_video(dts + 3_600, dts, &avcc(frame), annexb_contains_idr(frame))
            .expect("write_video");
    }
    mp4.extend(muxer.flush_segment().expect("media segment"));
    std::fs::write(&mp4_path, mp4).expect("write mp4");

    new_db(&db_path, 1_000_000);
    let err = elodin_db::import_video::run(
        db_path.clone(),
        mp4_path,
        None,
        None,
        Some(10_000_000),
        None,
    )
    .expect_err("fragmented video is rejected");
    assert!(err.to_string().contains("fragmented"), "{err}");
    assert_untouched(&db_path, NAME);
}

#[test]
fn sensor_camera_name_is_rejected() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let clip = tempdir.path().join(format!("{NAME}.mp4"));
    let db_path = tempdir.path().join("db");
    write_clip(&clip);
    new_db(&db_path, 1_000_000);

    let db = DB::open(db_path.clone()).expect("DB::open");
    let camera = SensorCameraConfig {
        camera_name: NAME.to_string(),
        format: "rgba".to_string(),
        ..Default::default()
    };
    let sensor_json = serde_json::to_string(&vec![camera]).expect("sensor json");
    db.with_state_mut(|state| {
        state
            .db_config
            .metadata
            .insert("sensor_cameras".to_string(), sensor_json);
    });
    db.save_db_state().expect("save_db_state");
    drop(db);

    let err = elodin_db::import_video::run(
        db_path.clone(),
        clip,
        Some(NAME.to_string()),
        None,
        None,
        None,
    )
    .expect_err("sensor camera name is rejected");
    assert!(err.to_string().contains("sensor camera"), "{err}");
    assert_untouched(&db_path, NAME);
}

#[test]
fn sample_past_the_end_of_the_file_is_rejected() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let clip = tempdir.path().join(format!("{NAME}.mp4"));
    let db_path = tempdir.path().join("db");
    write_clip(&clip);

    let mut bytes = std::fs::read(&clip).expect("read clip");
    let stsz = bytes
        .windows(4)
        .position(|window| window == b"stsz")
        .expect("stsz");
    let size_at = stsz + 8;
    let sample_size = u32::from_be_bytes(bytes[size_at..size_at + 4].try_into().unwrap());
    if sample_size == 0 {
        let count =
            u32::from_be_bytes(bytes[size_at + 4..size_at + 8].try_into().unwrap()) as usize;
        let last = size_at + 8 + (count - 1) * 4;
        bytes[last..last + 4].copy_from_slice(&u32::MAX.to_be_bytes());
    } else {
        bytes[size_at..size_at + 4].copy_from_slice(&u32::MAX.to_be_bytes());
    }
    std::fs::write(&clip, bytes).expect("write clip");

    new_db(&db_path, 1_000_000);
    let err = elodin_db::import_video::run(db_path.clone(), clip, None, None, None, None)
        .expect_err("a sample past the end fails the import");
    assert!(err.to_string().contains("truncated"), "{err}");
    assert_untouched(&db_path, NAME);
}

#[test]
fn rejected_video_does_not_create_the_database() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let clip = tempdir.path().join(format!("{NAME}.mp4"));
    let db_path = tempdir.path().join("db");
    std::fs::write(&clip, b"not an mp4").expect("write clip");

    elodin_db::import_video::run(db_path.clone(), clip, None, None, Some(1_000_000), None)
        .expect_err("garbage is rejected");
    assert!(!db_path.exists());
}

#[test]
fn failed_index_write_can_be_retried() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let clip = tempdir.path().join(format!("{NAME}.mp4"));
    let db_path = tempdir.path().join("db");
    write_clip(&clip);
    new_db(&db_path, 1_000_000);
    // A file where the component directory goes fails the write after the asset copy.
    let blocker = db_path.join(ComponentId::new(NAME).to_string());
    std::fs::write(&blocker, b"").expect("blocker");

    elodin_db::import_video::run(db_path.clone(), clip.clone(), None, None, None, None)
        .expect_err("index write fails");
    std::fs::remove_file(&blocker).expect("remove blocker");
    assert_untouched(&db_path, NAME);

    elodin_db::import_video::run(db_path.clone(), clip, None, None, None, None).expect("retry");
    let db = DB::open(db_path).expect("DB::open");
    assert_eq!(index_rows(&db, NAME).1.len(), FRAMES + 1);
}

fn message_at(db: &DB, timestamp: i64) -> Option<(i64, Vec<u8>)> {
    db.with_state(|state| {
        let log = state.get_msg_log(msg_id("cam.raw"))?;
        let requested = Timestamp(timestamp);
        if log
            .timestamps()
            .first()
            .is_some_and(|first| requested < *first)
        {
            return None;
        }
        let (selected, payload) = log.get_nearest(requested)?;
        Some((selected.0, payload.to_vec()))
    })
}

fn walk_timestamps(mut read: impl FnMut(i64) -> Option<i64>, start: i64) -> Vec<i64> {
    let mut found = Vec::new();
    let mut cursor = start;
    while let Some(timestamp) = read(cursor) {
        found.push(timestamp);
        cursor = timestamp - 1;
    }
    found.reverse();
    found
}

fn slice_nals(packet: &[u8]) -> Vec<Vec<u8>> {
    split_annexb_nals(packet)
        .into_iter()
        .filter(|nal| {
            matches!(
                nal_unit_type(nal),
                Some(nal_type::NON_IDR_SLICE | nal_type::IDR_SLICE)
            )
        })
        .map(<[u8]>::to_vec)
        .collect()
}

fn decode_annexb(frames: &mut VideoFrames, range: std::ops::RangeInclusive<usize>) -> Vec<u8> {
    let mut decoder = Decoder::new().expect("decoder");
    let mut image = None;
    for index in range {
        let packet = frames.annexb(index).expect("annexb");
        if let Some(yuv) = decoder.decode(&packet).expect("decode") {
            let (width, height) = yuv.dimensions();
            let mut rgba = vec![0; width * height * 4];
            yuv.write_rgba8(&mut rgba);
            image = Some(rgba);
        }
    }
    image.expect("decoded frame")
}

fn green_mean(rgba: &[u8]) -> f64 {
    let mut sum = 0.0;
    let mut count = 0.0;
    for pixel in rgba.as_chunks::<4>().0 {
        sum += f64::from(pixel[1]);
        count += 1.0;
    }
    sum / count
}

#[test]
fn imported_video_reads_like_a_raw_camera_message_log() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let clip = tempdir.path().join(format!("{NAME}.mp4"));
    let db_path = tempdir.path().join("db");
    let source = encode_frames();
    let raw: Vec<Vec<u8>> = (0..FRAMES).map(rgba_frame).collect();
    let mut muxer = MuxerBuilder::new(std::fs::File::create(&clip).expect("create mp4"))
        .video(VideoCodec::H264, WIDTH as u32, HEIGHT as u32, 25.0)
        .build()
        .expect("muxer");
    for (index, frame) in source.iter().enumerate() {
        muxer
            .write_video(index as f64 / 25.0, frame, annexb_contains_idr(frame))
            .expect("write_video");
    }
    muxer.finish().expect("finish");

    let start = 50_000_000;
    let offset = 5_000_000;
    let first = start + offset;
    new_db(&db_path, start);
    {
        let db = DB::open(db_path.clone()).expect("DB::open");
        for (index, frame) in raw.iter().enumerate() {
            db.push_msg(
                Timestamp(first + index as i64 * FRAME_US),
                msg_id("cam.raw"),
                frame,
            )
            .expect("push frame");
        }
    }
    elodin_db::import_video::run(db_path.clone(), clip, None, Some(offset), None, None)
        .expect("import");

    let db = DB::open(db_path).expect("DB::open");
    let (index_times, index_values) = index_rows(&db, NAME);
    assert_eq!(index_values[FRAMES], -1);
    let mut video = VideoFrames::open(&db, NAME).expect("open").expect("asset");

    assert!(message_at(&db, first - 1).is_none());
    assert!(
        video
            .bytes_at(&db, Timestamp(first - 1), VideoFormat::Rgba)
            .unwrap()
            .is_none()
    );

    for index in 0..FRAMES {
        let at = first + index as i64 * FRAME_US;
        let (message_at_ts, message) = message_at(&db, at).expect("message frame");
        let (video_at_ts, decoded) = video
            .bytes_at(&db, Timestamp(at), VideoFormat::Rgba)
            .unwrap()
            .expect("video frame");
        assert_eq!(message_at_ts, at);
        assert_eq!(video_at_ts.0, at);
        assert_eq!(message, raw[index]);
        let green_error = (green_mean(&decoded) - f64::from((index * 40) as u8)).abs();
        assert!(
            green_error < 20.0,
            "frame {index} green error {green_error}"
        );
        let mean_abs = message
            .iter()
            .zip(&decoded)
            .map(|(raw, decoded)| i32::from(*raw).abs_diff(i32::from(*decoded)))
            .sum::<u32>() as f64
            / message.len() as f64;
        assert!(mean_abs < 40.0, "frame {index} mean abs {mean_abs}");

        if index + 1 < FRAMES {
            let between = at + FRAME_US / 2;
            let (held_message, _) = message_at(&db, between).expect("held message");
            let (held_video, _) = video
                .bytes_at(&db, Timestamp(between), VideoFormat::Rgba)
                .unwrap()
                .expect("held video");
            assert_eq!(held_message, at);
            assert_eq!(held_video.0, at);
        }
        if index > 0 {
            let delayed = at - 33_000;
            let (delayed_message, _) = message_at(&db, delayed).expect("delayed message");
            let (delayed_video, _) = video
                .bytes_at(&db, Timestamp(delayed), VideoFormat::Rgba)
                .unwrap()
                .expect("delayed video");
            assert_eq!(delayed_message, at - FRAME_US);
            assert_eq!(delayed_video.0, at - FRAME_US);
        }
    }

    let terminator = index_times[FRAMES];
    let (last_message, _) = message_at(&db, terminator).expect("message holds the last frame");
    assert_eq!(last_message, first + (FRAMES as i64 - 1) * FRAME_US);
    assert!(
        video
            .bytes_at(&db, Timestamp(terminator), VideoFormat::Rgba)
            .unwrap()
            .is_none(),
        "the -1 sample ends the clip"
    );

    let last_frame = first + (FRAMES as i64 - 1) * FRAME_US;
    let message_times = walk_timestamps(
        |cursor| message_at(&db, cursor).map(|(ts, _)| ts),
        last_frame,
    );
    let video_times = walk_timestamps(
        |cursor| video.frame_at(&db, Timestamp(cursor)).map(|(ts, _)| ts.0),
        last_frame,
    );
    assert_eq!(message_times.len(), FRAMES);
    assert_eq!(video_times, message_times);

    for (index, encoded) in source.iter().enumerate() {
        let packet = video.annexb(index).expect("annexb");
        assert_eq!(slice_nals(&packet), slice_nals(encoded));
        if video.is_sync(index) {
            let nals = split_annexb_nals(&packet);
            assert_eq!(nal_unit_type(nals[0]), Some(nal_type::SPS));
            assert_eq!(nal_unit_type(nals[1]), Some(nal_type::PPS));
        }
        let keyframe = (0..=index)
            .rev()
            .find(|n| video.is_sync(*n))
            .expect("keyframe");
        let fresh = decode_annexb(&mut video, keyframe..=index);
        assert_eq!(video.rgba(index).expect("rgba"), fresh);
    }

    let _ = video.rgba(FRAMES - 1).expect("last frame");
    let jumped = video.rgba(3).expect("frame 3 after a later frame");
    let continued = video.rgba(4).expect("frame 4 continues");
    assert_eq!(jumped, decode_annexb(&mut video, 0..=3));
    assert_eq!(continued, decode_annexb(&mut video, 0..=4));
}
