//! `import-video` on an MP4 written by `export-videos`, a fragmented MP4, and
//! files it must reject without writing anything.

use std::collections::HashMap;
use std::path::Path;

use elodin_db::DB;
use impeller::types::{Timestamp, msg_id};
use impeller_wkt::{MsgMetadata, opaque_bytes_msg_schema};
use muxide::api::{MuxerBuilder, VideoCodec};
use openh264::OpenH264API;
use openh264::encoder::{Encoder, EncoderConfig, FrameRate, IntraFramePeriod, SpsPpsStrategy};
use openh264::formats::{RgbaSliceU8, YUVBuffer};
use rtsp_ingest::annexb::{
    START_CODE, annexb_contains_idr, nal_type, nal_unit_type, split_annexb_nals,
};

const WIDTH: usize = 64;
const HEIGHT: usize = 48;
const FRAMES: usize = 30;
// 25 fps lands exactly on the MP4's 90 kHz timescale.
const FRAME_US: i64 = 40_000;
const NAME: &str = "cam";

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
            let frame: Vec<u8> = (0..WIDTH * HEIGHT)
                .flat_map(|pixel| [(pixel + step * 7) as u8, (step * 9) as u8, 128, 255])
                .collect();
            let rgba = RgbaSliceU8::new(&frame, (WIDTH, HEIGHT));
            encoder
                .encode(&YUVBuffer::from_rgb_source(rgba))
                .expect("openh264 encode")
                .to_vec()
        })
        .collect()
}

/// Keeps every NAL unit except SPS and PPS.
fn without_parameter_sets(annexb: &[u8]) -> Vec<u8> {
    split_annexb_nals(annexb)
        .into_iter()
        .filter(|nal| !matches!(nal_unit_type(nal), Some(nal_type::SPS | nal_type::PPS)))
        .flat_map(|nal| START_CODE.iter().chain(nal).copied())
        .collect()
}

/// Length-prefixed NAL units, as MP4 samples store them.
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

#[test]
fn exported_video_imports_at_the_requested_offset() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let source_path = tempdir.path().join("source");
    let videos = tempdir.path().join("videos");
    let target_path = tempdir.path().join("target");
    let id = msg_id(NAME);

    let source = DB::create(source_path.clone()).expect("DB::create");
    source
        .with_state_mut(|state| {
            state.set_msg_metadata(
                id,
                MsgMetadata {
                    name: NAME.to_string(),
                    schema: opaque_bytes_msg_schema(),
                    metadata: HashMap::new(),
                },
                &source_path,
            )
        })
        .expect("set_msg_metadata");
    // The muxer needs SPS/PPS in the first frame only, so later keyframes are
    // described by the MP4's avcC box alone, like most encoders' output.
    for (index, frame) in encode_frames().into_iter().enumerate() {
        let frame = if index == 0 {
            frame
        } else {
            without_parameter_sets(&frame)
        };
        source
            .push_msg(Timestamp(1_000_000 + index as i64 * FRAME_US), id, &frame)
            .expect("push_msg");
    }
    source.flush_all().expect("flush_all");
    drop(source);
    elodin_db::export_videos::run(source_path, videos.clone(), None, 25).expect("export_videos");

    let start = 50_000_000;
    let offset = 5_000_000;
    new_db(&target_path, start);
    elodin_db::import_video::run(
        target_path.clone(),
        videos.join(format!("{NAME}.mp4")),
        None,
        Some(offset),
        None,
    )
    .expect("import_video");

    let target = DB::open(target_path).expect("DB::open");
    target.with_state(|state| {
        let log = state.get_msg_log(id).expect("imported message log");
        let expected: Vec<_> = (0..FRAMES as i64)
            .map(|index| Timestamp(start + offset + index * FRAME_US))
            .collect();
        assert_eq!(log.timestamps(), expected.as_slice());
        assert_eq!(log.metadata().map(|meta| meta.name.as_str()), Some(NAME));

        let keyframes: Vec<_> = log
            .timestamps()
            .iter()
            .map(|ts| log.get(*ts).expect("frame"))
            .filter(|frame| annexb_contains_idr(frame))
            .collect();
        assert!(keyframes.len() > 1, "expected several keyframes");
        for frame in keyframes {
            assert!(
                split_annexb_nals(&frame)
                    .iter()
                    .any(|nal| nal_unit_type(nal) == Some(nal_type::SPS)),
                "every keyframe carries an SPS"
            );
        }
    });
}

#[test]
fn reordered_frames_are_rejected() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let mp4_path = tempdir.path().join("bframes.mp4");
    let db_path = tempdir.path().join("db");

    // Decode order I P B with display order I B P.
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
    let err = elodin_db::import_video::run(db_path.clone(), mp4_path, None, None, None)
        .expect_err("B-frames are rejected");
    assert!(err.to_string().contains("B-frames"), "{err}");

    let db = DB::open(db_path).expect("DB::open");
    assert!(db.with_state(|state| state.get_msg_log(msg_id("bframes")).is_none()));
}

#[test]
fn fragmented_video_starts_at_the_requested_timestamp() {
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
    // In 90 kHz ticks, each frame is presented one frame after it is decoded.
    for (index, frame) in frames.iter().enumerate() {
        let dts = index as u64 * 3_600;
        muxer
            .write_video(dts + 3_600, dts, &avcc(frame), annexb_contains_idr(frame))
            .expect("write_video");
    }
    mp4.extend(muxer.flush_segment().expect("media segment"));
    std::fs::write(&mp4_path, mp4).expect("write mp4");

    let start = 10_000_000;
    new_db(&db_path, 1_000_000);
    elodin_db::import_video::run(db_path.clone(), mp4_path, None, None, Some(start))
        .expect("import_video");

    let db = DB::open(db_path).expect("DB::open");
    db.with_state(|state| {
        let log = state
            .get_msg_log(msg_id(NAME))
            .expect("imported message log");
        assert_eq!(log.timestamps().first(), Some(&Timestamp(start)));
        assert_eq!(log.timestamps().len(), FRAMES);
    });
}

#[test]
fn undecodable_frame_writes_nothing() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let mp4_path = tempdir.path().join(format!("{NAME}.mp4"));
    let db_path = tempdir.path().join("db");

    let mut muxer = MuxerBuilder::new(std::fs::File::create(&mp4_path).expect("create mp4"))
        .video(VideoCodec::H264, WIDTH as u32, HEIGHT as u32, 25.0)
        .build()
        .expect("muxer");
    for (index, frame) in encode_frames().iter().enumerate() {
        muxer
            .write_video(index as f64 / 25.0, frame, annexb_contains_idr(frame))
            .expect("write_video");
    }
    muxer.finish().expect("finish");

    // Point the last frame's first NAL length past the end of its sample.
    let (mp4, mut bytes) = re_mp4::Mp4::read_file(&mp4_path).expect("parse mp4");
    let track = mp4.tracks().values().next().expect("video track");
    let offset = track.samples[FRAMES - 1].offset as usize;
    bytes[offset..offset + 4].copy_from_slice(&u32::MAX.to_be_bytes());
    std::fs::write(&mp4_path, bytes).expect("write mp4");

    new_db(&db_path, 1_000_000);
    elodin_db::import_video::run(db_path.clone(), mp4_path, None, None, None)
        .expect_err("an undecodable frame fails the import");

    let db = DB::open(db_path).expect("DB::open");
    assert!(db.with_state(|state| state.get_msg_log(msg_id(NAME)).is_none()));
}
