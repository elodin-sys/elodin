//! `import-video` copies an MP4 into the asset tree and writes a frame index.

use std::path::Path;

use elodin_db::DB;
use impeller::types::{ComponentId, Timestamp};
use impeller_wkt::{SensorCameraConfig, VIDEO_ASSET_METADATA_KEY};
use muxide::api::{MuxerBuilder, VideoCodec};
use openh264::OpenH264API;
use openh264::encoder::{Encoder, EncoderConfig, FrameRate, IntraFramePeriod, SpsPpsStrategy};
use openh264::formats::{RgbaSliceU8, YUVBuffer};
use rtsp_ingest::annexb::{annexb_contains_idr, nal_type, nal_unit_type, split_annexb_nals};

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
    elodin_db::import_video::run(db_path.clone(), clip.clone(), None, Some(offset), None)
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

    let exported = tempdir.path().join("exported");
    elodin_db::export_videos::run(db_path, exported.clone(), None, 25).expect("export_videos");
    assert_eq!(
        std::fs::read(exported.join(format!("{NAME}.mp4"))).expect("exported mp4"),
        clip_bytes
    );
}

#[test]
fn start_timestamp_places_the_first_frame() {
    let tempdir = tempfile::tempdir().expect("tempdir");
    let clip = tempdir.path().join(format!("{NAME}.mp4"));
    let db_path = tempdir.path().join("db");
    write_clip(&clip);
    new_db(&db_path, 1_000_000);

    let start = 10_000_000;
    elodin_db::import_video::run(db_path.clone(), clip, None, None, Some(start))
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
    let err = elodin_db::import_video::run(db_path.clone(), mp4_path, None, None, None)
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
    let err = elodin_db::import_video::run(db_path.clone(), mp4_path, None, None, Some(10_000_000))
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

    let err =
        elodin_db::import_video::run(db_path.clone(), clip, Some(NAME.to_string()), None, None)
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
    let err = elodin_db::import_video::run(db_path.clone(), clip, None, None, None)
        .expect_err("a sample past the end fails the import");
    assert!(err.to_string().contains("truncated"), "{err}");
    assert_untouched(&db_path, NAME);
}
