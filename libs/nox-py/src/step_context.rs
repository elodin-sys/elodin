//! StepContext provides a way for pre_step and post_step callbacks to read and write
//! component data directly to the database without needing a separate TCP connection.

use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use elodin_db::DB;
use elodin_db::video_frames::{VideoFormat, VideoFrames};
use impeller::types::{ComponentId, PrimType, Timestamp};
use numpy::{PyArray1, PyArrayDescrMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use stellarator::util::CancelToken;

use crate::Error;
use crate::prepared::CallbackCounters;

pub(crate) type VideoReaders = Arc<Mutex<HashMap<String, VideoFrames>>>;

pub(crate) fn new_video_readers() -> VideoReaders {
    Arc::new(Mutex::new(HashMap::new()))
}

/// True when `payload` begins with a 4-byte Annex-B start code and a NAL header.
fn is_annexb_access_unit(payload: &[u8]) -> bool {
    let Some(&header) = payload
        .strip_prefix(&[0, 0, 0, 1])
        .and_then(|rest| rest.first())
    else {
        return false;
    };
    if header & 0x80 != 0 {
        return false;
    }
    let kind = header & 0x1f;
    (1..=21).contains(&kind)
}

/// Helper function to convert a byte buffer to a numpy array based on primitive type.
fn buf_to_numpy_array<'py>(py: Python<'py>, buf: &[u8], prim_type: PrimType) -> Bound<'py, PyAny> {
    match prim_type {
        PrimType::F64 => {
            let data: Vec<f64> = buf
                .as_chunks::<8>()
                .0
                .iter()
                .map(|chunk| f64::from_le_bytes(*chunk))
                .collect();
            PyArray1::from_vec(py, data).into_any()
        }
        PrimType::F32 => {
            let data: Vec<f32> = buf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect();
            PyArray1::from_vec(py, data).into_any()
        }
        PrimType::I64 => {
            let data: Vec<i64> = buf
                .as_chunks::<8>()
                .0
                .iter()
                .map(|chunk| i64::from_le_bytes(*chunk))
                .collect();
            PyArray1::from_vec(py, data).into_any()
        }
        PrimType::I32 => {
            let data: Vec<i32> = buf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| i32::from_le_bytes(*chunk))
                .collect();
            PyArray1::from_vec(py, data).into_any()
        }
        PrimType::U64 => {
            let data: Vec<u64> = buf
                .as_chunks::<8>()
                .0
                .iter()
                .map(|chunk| u64::from_le_bytes(*chunk))
                .collect();
            PyArray1::from_vec(py, data).into_any()
        }
        PrimType::U32 => {
            let data: Vec<u32> = buf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| u32::from_le_bytes(*chunk))
                .collect();
            PyArray1::from_vec(py, data).into_any()
        }
        PrimType::Bool => {
            let data: Vec<bool> = buf.iter().map(|&b| b != 0).collect();
            PyArray1::from_vec(py, data).into_any()
        }
        PrimType::U8 => {
            let data: Vec<u8> = buf.to_vec();
            PyArray1::from_vec(py, data).into_any()
        }
        PrimType::U16 => {
            let data: Vec<u16> = buf
                .as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| u16::from_le_bytes(*chunk))
                .collect();
            PyArray1::from_vec(py, data).into_any()
        }
        PrimType::I8 => {
            let data: Vec<i8> = buf.iter().map(|&b| b as i8).collect();
            PyArray1::from_vec(py, data).into_any()
        }
        PrimType::I16 => {
            let data: Vec<i16> = buf
                .as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| i16::from_le_bytes(*chunk))
                .collect();
            PyArray1::from_vec(py, data).into_any()
        }
    }
}

/// Context object passed to pre_step and post_step callbacks, providing direct DB access.
///
/// This enables SITL workflows to read and write component data (like sensor readings
/// and motor commands) directly to the database within the same process, avoiding the
/// overhead of a separate TCP connection.
#[pyclass]
pub struct StepContext {
    db: Arc<DB>,
    /// Current timestamp (uses AtomicI64 for thread-safe interior mutability so truncate() can reset it)
    timestamp: AtomicI64,
    tick: u64,
    /// Shared tick counter that can be reset by truncate()
    tick_counter: Arc<AtomicU64>,
    /// Start timestamp for the simulation (used to reset timestamp after truncate)
    start_timestamp: Timestamp,
    /// Optional cancel token to gracefully terminate s10-managed recipes
    recipe_cancel_token: Option<CancelToken>,
    counters: Arc<CallbackCounters>,
    video_readers: VideoReaders,
}

impl StepContext {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        db: Arc<DB>,
        tick_counter: Arc<AtomicU64>,
        timestamp: Timestamp,
        tick: u64,
        start_timestamp: Timestamp,
        recipe_cancel_token: Option<CancelToken>,
        counters: Arc<CallbackCounters>,
        video_readers: VideoReaders,
    ) -> Self {
        Self {
            db,
            timestamp: AtomicI64::new(timestamp.0),
            tick,
            tick_counter,
            start_timestamp,
            recipe_cancel_token,
            counters,
            video_readers,
        }
    }

    fn count_operation(&self) {
        self.counters
            .legacy_operations
            .fetch_add(1, Ordering::Relaxed);
    }

    /// A message-log frame whose bytes already are the requested format.
    fn read_embedded_video<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        timestamp: i64,
        format: VideoFormat,
    ) -> Result<Option<(i64, Bound<'py, PyAny>)>, Error> {
        let msg_id = impeller::types::msg_id(name);
        self.db.with_state(|state| {
            let Some(msg_log) = state.get_msg_log(msg_id) else {
                return Ok(None);
            };
            let requested = Timestamp(timestamp);
            if msg_log
                .timestamps()
                .first()
                .is_some_and(|first| requested < *first)
            {
                return Ok(None);
            }
            let Some((selected, payload)) = msg_log.get_nearest(requested) else {
                return Ok(None);
            };
            let payload = payload.to_vec();
            let annexb = is_annexb_access_unit(&payload);
            match (format, annexb) {
                (VideoFormat::Rgba, false) | (VideoFormat::AnnexB, true) => Ok(Some((
                    selected.0,
                    PyArray1::from_vec(py, payload).into_any(),
                ))),
                (VideoFormat::Rgba, true) => Err(Error::PyO3(PyValueError::new_err(
                    "message is an H.264 access unit; read it with format=\"annexb\"",
                ))),
                (VideoFormat::AnnexB, false) => Err(Error::PyO3(PyValueError::new_err(
                    "message is raw pixels; read it with format=\"rgba\"",
                ))),
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use impeller::types::msg_id;

    #[test]
    fn truncate_reports_persistence_failure_before_resetting_simulation_time() {
        pyo3::prepare_freethreaded_python();
        let dir = tempfile::tempdir().unwrap();
        let db = Arc::new(DB::create(dir.path().join("db")).unwrap());
        let id = msg_id("truncate.failure");
        db.push_msg(Timestamp(100), id, b"keep").unwrap();
        let ticks = Arc::new(AtomicU64::new(7));
        let ctx = StepContext::new(
            db.clone(),
            ticks.clone(),
            Timestamp(100),
            7,
            Timestamp(10),
            None,
            Default::default(),
            new_video_readers(),
        );
        let pending = db
            .path
            .join("msgs")
            .join(u16::from_le_bytes(id).to_string())
            .join("follow_generation.pending");
        std::fs::create_dir(&pending).unwrap();
        let error = ctx.truncate().unwrap_err();
        Python::with_gil(|py| {
            assert!(error.is_instance_of::<pyo3::exceptions::PyRuntimeError>(py));
        });
        assert_eq!(ticks.load(Ordering::SeqCst), 7);
        assert_eq!(ctx.timestamp.load(Ordering::SeqCst), 100);
        db.with_state_mut(|state| {
            let log = state.get_or_insert_msg_log(id, &db.path).unwrap();
            assert_eq!(log.get_index(0).unwrap().1.as_ref(), b"keep");
        });

        std::fs::remove_dir(pending).unwrap();
        ctx.truncate().unwrap();
        assert_eq!(ticks.load(Ordering::SeqCst), 0);
        assert_eq!(ctx.timestamp.load(Ordering::SeqCst), 10);
        db.with_state_mut(|state| {
            assert!(
                state
                    .get_or_insert_msg_log(id, &db.path)
                    .unwrap()
                    .timestamps()
                    .is_empty()
            );
        });
    }

    #[test]
    fn read_msg_latest_returns_timestamp_and_payload() {
        pyo3::prepare_freethreaded_python();
        let dir = tempfile::tempdir().unwrap();
        let db = Arc::new(DB::create(dir.path().join("db")).unwrap());
        db.push_msg(Timestamp(42), msg_id("camera.gray"), &[1, 2, 3])
            .unwrap();
        let ctx = StepContext::new(
            db,
            Arc::new(AtomicU64::new(0)),
            Timestamp(42),
            0,
            Timestamp::EPOCH,
            None,
            Default::default(),
            new_video_readers(),
        );

        Python::with_gil(|py| {
            let (timestamp, payload) = ctx.read_msg_latest(py, "camera.gray").unwrap().unwrap();
            assert_eq!(timestamp, 42);
            assert_eq!(
                payload
                    .call_method0("tolist")
                    .unwrap()
                    .extract::<Vec<u8>>()
                    .unwrap(),
                [1, 2, 3]
            );
        });
    }

    #[test]
    fn read_msg_at_returns_selected_timestamp_and_payload() {
        pyo3::prepare_freethreaded_python();
        let dir = tempfile::tempdir().unwrap();
        let db = Arc::new(DB::create(dir.path().join("db")).unwrap());
        db.push_msg(Timestamp(32), msg_id("camera.gray"), &[1, 2])
            .unwrap();
        db.push_msg(Timestamp(48), msg_id("camera.gray"), &[3, 4])
            .unwrap();
        let ctx = StepContext::new(
            db,
            Arc::new(AtomicU64::new(0)),
            Timestamp(50),
            0,
            Timestamp::EPOCH,
            None,
            Default::default(),
            new_video_readers(),
        );

        Python::with_gil(|py| {
            let (timestamp, payload) = ctx.read_msg_at(py, "camera.gray", 40).unwrap().unwrap();
            assert_eq!(timestamp, 32);
            assert_eq!(
                payload
                    .call_method0("tolist")
                    .unwrap()
                    .extract::<Vec<u8>>()
                    .unwrap(),
                [1, 2]
            );
            assert!(ctx.read_msg_at(py, "camera.gray", 31).unwrap().is_none());
            let (exact_early, _) = ctx.read_msg_at(py, "camera.gray", 32).unwrap().unwrap();
            assert_eq!(exact_early, 32);
            let (exact_late, late_payload) =
                ctx.read_msg_at(py, "camera.gray", 48).unwrap().unwrap();
            assert_eq!(exact_late, 48);
            assert_eq!(
                late_payload
                    .call_method0("tolist")
                    .unwrap()
                    .extract::<Vec<u8>>()
                    .unwrap(),
                [3, 4]
            );
        });
    }

    #[test]
    fn read_video_at_returns_selected_timestamp_and_payload() {
        pyo3::prepare_freethreaded_python();
        let clip = super::video_fixture::import_clip();
        let ctx = StepContext::new(
            clip.db.clone(),
            Arc::new(AtomicU64::new(0)),
            Timestamp(clip.first),
            0,
            Timestamp(clip.first),
            None,
            Default::default(),
            new_video_readers(),
        );
        Python::with_gil(|py| {
            assert!(
                ctx.read_video_at(py, clip.name, clip.first - 1, "rgba")
                    .unwrap()
                    .is_none()
            );
            let (timestamp, rgba) = ctx
                .read_video_at(py, clip.name, clip.first + 1, "rgba")
                .unwrap()
                .unwrap();
            assert_eq!(timestamp, clip.first);
            assert_eq!(
                rgba.call_method0("__len__")
                    .unwrap()
                    .extract::<usize>()
                    .unwrap(),
                clip.width * clip.height * 4
            );
            let (_, annexb) = ctx
                .read_video_at(py, clip.name, clip.first, "annexb")
                .unwrap()
                .unwrap();
            let annexb = annexb
                .call_method0("tolist")
                .unwrap()
                .extract::<Vec<u8>>()
                .unwrap();
            assert_eq!(&annexb[..4], &[0, 0, 0, 1]);
            let err = ctx
                .read_video_at(py, clip.name, clip.first, "png")
                .unwrap_err();
            assert!(PyErr::from(err).is_instance_of::<pyo3::exceptions::PyValueError>(py));
        });
    }

    #[test]
    fn read_video_at_returns_a_message_when_the_format_matches() {
        pyo3::prepare_freethreaded_python();
        let dir = tempfile::tempdir().unwrap();
        let db = Arc::new(DB::create(dir.path().join("db")).unwrap());
        db.push_msg(Timestamp(32), msg_id("cam.raw"), &[9, 9, 9, 255])
            .unwrap();
        db.push_msg(Timestamp(32), msg_id("cam.h264"), &[0, 0, 0, 1, 0x65, 9])
            .unwrap();
        let ctx = StepContext::new(
            db,
            Arc::new(AtomicU64::new(0)),
            Timestamp(32),
            0,
            Timestamp::EPOCH,
            None,
            Default::default(),
            new_video_readers(),
        );
        Python::with_gil(|py| {
            assert!(
                ctx.read_video_at(py, "cam.raw", 31, "rgba")
                    .unwrap()
                    .is_none()
            );
            let (timestamp, raw) = ctx
                .read_video_at(py, "cam.raw", 40, "rgba")
                .unwrap()
                .unwrap();
            assert_eq!(timestamp, 32);
            assert_eq!(
                raw.call_method0("tolist")
                    .unwrap()
                    .extract::<Vec<u8>>()
                    .unwrap(),
                [9, 9, 9, 255]
            );
            let err = ctx.read_video_at(py, "cam.raw", 40, "annexb").unwrap_err();
            assert!(PyErr::from(err).is_instance_of::<pyo3::exceptions::PyValueError>(py));
            let (_, packet) = ctx
                .read_video_at(py, "cam.h264", 32, "annexb")
                .unwrap()
                .unwrap();
            assert_eq!(
                packet
                    .call_method0("tolist")
                    .unwrap()
                    .extract::<Vec<u8>>()
                    .unwrap(),
                [0, 0, 0, 1, 0x65, 9]
            );
            let err = ctx.read_video_at(py, "cam.h264", 32, "rgba").unwrap_err();
            assert!(PyErr::from(err).is_instance_of::<pyo3::exceptions::PyValueError>(py));
        });
    }
}

#[cfg(test)]
pub(crate) mod video_fixture {
    use std::sync::Arc;

    use elodin_db::DB;
    use impeller::types::Timestamp;
    use muxide::api::{MuxerBuilder, VideoCodec};
    use openh264::OpenH264API;
    use openh264::encoder::{Encoder, EncoderConfig, FrameRate, IntraFramePeriod, SpsPpsStrategy};
    use openh264::formats::{RgbaSliceU8, YUVBuffer};

    pub(crate) struct ImportedClip {
        pub db: Arc<DB>,
        pub name: &'static str,
        pub first: i64,
        pub width: usize,
        pub height: usize,
        _dir: tempfile::TempDir,
    }

    pub(crate) fn import_clip() -> ImportedClip {
        const WIDTH: usize = 64;
        const HEIGHT: usize = 48;
        const FRAMES: usize = 4;
        let dir = tempfile::tempdir().unwrap();
        let clip_path = dir.path().join("cam.mp4");
        let db_path = dir.path().join("db");
        let config = EncoderConfig::new()
            .skip_frames(false)
            .max_frame_rate(FrameRate::from_hz(25.0))
            .sps_pps_strategy(SpsPpsStrategy::ConstantId)
            .intra_frame_period(IntraFramePeriod::from_num_frames(10));
        let mut encoder =
            Encoder::with_api_config(OpenH264API::from_source(), config).expect("openh264 init");
        let mut muxer = MuxerBuilder::new(std::fs::File::create(&clip_path).unwrap())
            .video(VideoCodec::H264, WIDTH as u32, HEIGHT as u32, 25.0)
            .build()
            .expect("muxer");
        for step in 0..FRAMES {
            let frame: Vec<u8> = (0..WIDTH * HEIGHT)
                .flat_map(|pixel| [pixel as u8, (step * 40) as u8, 128, 255])
                .collect();
            let encoded = encoder
                .encode(&YUVBuffer::from_rgb_source(RgbaSliceU8::new(
                    &frame,
                    (WIDTH, HEIGHT),
                )))
                .expect("encode")
                .to_vec();
            muxer
                .write_video(step as f64 / 25.0, &encoded, step == 0)
                .expect("write_video");
        }
        muxer.finish().expect("finish");

        let first = 1_000_000;
        let db = DB::create(db_path.clone()).unwrap();
        db.set_earliest_timestamp(Timestamp(first)).unwrap();
        drop(db);
        elodin_db::import_video::run(
            db_path.clone(),
            clip_path,
            Some("cam".to_string()),
            None,
            None,
            None,
        )
        .expect("import");
        ImportedClip {
            db: Arc::new(DB::open(db_path).unwrap()),
            name: "cam",
            first,
            width: WIDTH,
            height: HEIGHT,
            _dir: dir,
        }
    }
}

#[pymethods]
impl StepContext {
    /// Write component data to the database.
    ///
    /// Args:
    ///     pair_name: The full component name in "entity.component" format
    ///                (e.g., "drone.motor_command")
    ///     data: NumPy array containing the component data to write
    ///     timestamp: Optional timestamp (microseconds since epoch) to write at.
    ///                If None, uses the current simulation timestamp.
    ///
    /// Raises:
    ///     RuntimeError: If the component doesn't exist in the database
    ///     ValueError: If the data size doesn't match the component schema
    ///
    /// Note:
    ///     Timestamps must be monotonically increasing per component. Writing with
    ///     a timestamp less than the last write will raise an error (TimeTravel).
    #[pyo3(signature = (pair_name, data, timestamp=None))]
    fn write_component(
        &self,
        pair_name: &str,
        data: &Bound<'_, PyUntypedArray>,
        timestamp: Option<i64>,
    ) -> Result<(), Error> {
        self.count_operation();
        let pair_id = ComponentId::new(pair_name);

        // Use provided timestamp or fall back to current simulation timestamp
        let ts = timestamp.unwrap_or_else(|| self.timestamp.load(Ordering::SeqCst));

        // Get the data buffer from the numpy array
        let buf = unsafe {
            if !data.is_c_contiguous() {
                return Err(Error::PyO3(pyo3::exceptions::PyValueError::new_err(
                    "array must be c-style contiguous",
                )));
            }
            let obj = &*data.as_array_ptr();
            let shape = data.shape();
            let elem_size = data.dtype().itemsize();
            let len = shape.iter().product::<usize>() * elem_size;
            std::slice::from_raw_parts(obj.data as *const u8, len)
        };

        self.db.with_state(|state| {
            let component = state.get_component(pair_id).ok_or_else(|| {
                Error::PyO3(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "component '{}' not found in database",
                    pair_name
                )))
            })?;

            // Validate buffer size matches schema
            let expected_size = component.schema.size();
            if buf.len() != expected_size {
                return Err(Error::PyO3(pyo3::exceptions::PyValueError::new_err(
                    format!(
                        "data size mismatch: expected {} bytes, got {} bytes",
                        expected_size,
                        buf.len()
                    ),
                )));
            }

            component
                .time_series
                .push_buf(Timestamp(ts), buf)
                .map_err(Error::from)
        })
    }

    /// Read component data from the database as a numpy array.
    ///
    /// Args:
    ///     pair_name: The full component name in "entity.component" format
    ///                (e.g., "drone.accel", "drone.gyro")
    ///     timestamp: Optional timestamp (microseconds since epoch). When None,
    ///                returns the most recent sample. When provided, returns the
    ///                sample with the greatest timestamp <= the requested one
    ///                (floor / sample-and-hold semantics). If the requested
    ///                timestamp is past the most recent write the latest sample
    ///                is returned.
    ///
    /// Returns:
    ///     NumPy array containing the component data (dtype matches component schema).
    ///     The array is always 1D; reshape if needed.
    ///
    /// Raises:
    ///     RuntimeError: If the component doesn't exist, has no data, or the
    ///                   requested timestamp is before the very first sample.
    #[pyo3(signature = (pair_name, timestamp=None))]
    fn read_component<'py>(
        &self,
        py: Python<'py>,
        pair_name: &str,
        timestamp: Option<i64>,
    ) -> Result<Bound<'py, PyAny>, Error> {
        self.count_operation();
        let pair_id = ComponentId::new(pair_name);

        self.db.with_state(|state| {
            let component = state.get_component(pair_id).ok_or_else(|| {
                Error::PyO3(pyo3::exceptions::PyRuntimeError::new_err(format!(
                    "component '{}' not found in database",
                    pair_name
                )))
            })?;

            let buf = match timestamp {
                None => {
                    let (_, buf) = component.time_series.latest().ok_or_else(|| {
                        Error::PyO3(pyo3::exceptions::PyRuntimeError::new_err(format!(
                            "component '{}' has no data",
                            pair_name
                        )))
                    })?;
                    buf
                }
                Some(ts) => {
                    let (_, buf) = component
                        .time_series
                        .get_nearest(Timestamp(ts))
                        .ok_or_else(|| {
                            Error::PyO3(pyo3::exceptions::PyRuntimeError::new_err(format!(
                                "component '{}' has no data at or before timestamp {}",
                                pair_name, ts
                            )))
                        })?;
                    buf
                }
            };

            Ok(buf_to_numpy_array(py, buf, component.schema.prim_type))
        })
    }

    /// Read a message payload from the database as a numpy byte array.
    ///
    /// This is used to read sensor camera frames produced by the headless
    /// render server (which pushes frames to the DB as `MsgWithTimestamp`
    /// packets at each camera's configured `fps`).
    ///
    /// Args:
    ///     msg_name: The message name (e.g., "drone.scene_cam").
    ///     timestamp: Optional timestamp (microseconds since epoch). When
    ///                None (the default) returns the most recent message.
    ///                When provided, returns the message with the greatest
    ///                timestamp <= the requested one (floor / sample-and-hold
    ///                semantics). If the requested timestamp is past the most
    ///                recent message the latest message is returned.
    ///
    /// Returns:
    ///     NumPy uint8 array containing the message payload, or None if no
    ///     message exists at or before the requested timestamp (or no message
    ///     exists at all).
    #[pyo3(signature = (msg_name, timestamp=None))]
    fn read_msg<'py>(
        &self,
        py: Python<'py>,
        msg_name: &str,
        timestamp: Option<i64>,
    ) -> Result<Option<Bound<'py, PyAny>>, Error> {
        self.count_operation();
        let msg_id = impeller::types::msg_id(msg_name);

        self.db.with_state(|state| {
            let Some(msg_log) = state.get_msg_log(msg_id) else {
                return Ok(None);
            };
            let entry = match timestamp {
                None => msg_log.latest(),
                Some(ts) => {
                    let requested = Timestamp(ts);
                    if msg_log
                        .timestamps()
                        .first()
                        .is_some_and(|first| requested < *first)
                    {
                        None
                    } else {
                        msg_log.get_nearest(requested)
                    }
                }
            };
            if let Some((_ts, buf)) = entry {
                let data: Vec<u8> = buf.to_vec();
                Ok(Some(numpy::PyArray1::from_vec(py, data).into_any()))
            } else {
                Ok(None)
            }
        })
    }

    /// Return the message selected at or before a timestamp and its actual timestamp.
    fn read_msg_at<'py>(
        &self,
        py: Python<'py>,
        msg_name: &str,
        timestamp: i64,
    ) -> Result<Option<(i64, Bound<'py, PyAny>)>, Error> {
        self.count_operation();
        let msg_id = impeller::types::msg_id(msg_name);
        self.db.with_state(|state| {
            let Some(msg_log) = state.get_msg_log(msg_id) else {
                return Ok(None);
            };
            let requested = Timestamp(timestamp);
            if msg_log
                .timestamps()
                .first()
                .is_some_and(|first| requested < *first)
            {
                return Ok(None);
            }
            let Some((selected, payload)) = msg_log.get_nearest(requested) else {
                return Ok(None);
            };
            let data = numpy::PyArray1::from_vec(py, payload.to_vec()).into_any();
            Ok(Some((selected.0, data)))
        })
    }

    /// The video frame at or before `timestamp`, and that frame's timestamp.
    ///
    /// An MP4 imported with `elodin-db import-video` is decoded from its frame
    /// index. `format` is `"rgba"` (pixels, the default) or `"annexb"` (one
    /// H.264 access unit). A message log of the same name is returned as stored
    /// when `format` matches the payload: raw pixels are `"rgba"`, and an
    /// Annex-B access unit is `"annexb"`.
    #[pyo3(signature = (name, timestamp, format="rgba"))]
    fn read_video_at<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        timestamp: i64,
        format: &str,
    ) -> Result<Option<(i64, Bound<'py, PyAny>)>, Error> {
        self.count_operation();
        let format = match format {
            "rgba" => VideoFormat::Rgba,
            "annexb" => VideoFormat::AnnexB,
            other => {
                return Err(Error::PyO3(PyValueError::new_err(format!(
                    "video format must be \"rgba\" or \"annexb\", got {other:?}"
                ))));
            }
        };
        let mut readers = self
            .video_readers
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        if !readers.contains_key(name) {
            match VideoFrames::open(&self.db, name)? {
                Some(frames) => {
                    readers.insert(name.to_string(), frames);
                }
                None => {
                    drop(readers);
                    return self.read_embedded_video(py, name, timestamp, format);
                }
            }
        }
        let frames = readers.get_mut(name).expect("video reader was just opened");
        let Some((selected, bytes)) = frames.bytes_at(&self.db, Timestamp(timestamp), format)?
        else {
            return Ok(None);
        };
        Ok(Some((selected.0, PyArray1::from_vec(py, bytes).into_any())))
    }

    /// Return the newest message's timestamp and payload.
    fn read_msg_latest<'py>(
        &self,
        py: Python<'py>,
        msg_name: &str,
    ) -> Result<Option<(i64, Bound<'py, PyAny>)>, Error> {
        self.count_operation();
        let msg_id = impeller::types::msg_id(msg_name);
        self.db.with_state(|state| {
            let Some(msg_log) = state.get_msg_log(msg_id) else {
                return Ok(None);
            };
            let Some((timestamp, payload)) = msg_log.latest() else {
                return Ok(None);
            };
            let data = numpy::PyArray1::from_vec(py, payload.to_vec()).into_any();
            Ok(Some((timestamp.0, data)))
        })
    }

    /// Current simulation tick count.
    #[getter]
    fn tick(&self) -> u64 {
        self.tick
    }

    /// Current simulation timestamp (microseconds since epoch).
    #[getter]
    fn timestamp(&self) -> i64 {
        self.timestamp.load(Ordering::SeqCst)
    }

    /// Truncate all component data and message logs in the database, resetting the tick counter to 0.
    ///
    /// This clears all stored time-series data while preserving component schemas and metadata.
    /// The simulation tick will be reset to 0, effectively starting fresh.
    ///
    /// Use this to control the freshness of the database and ensure reliable data from a known tick.
    ///
    /// After truncate(), any subsequent write_component() calls in the same callback will write
    /// at the start timestamp (tick 0), preventing TimeTravel errors on the next tick.
    fn truncate(&self) -> pyo3::PyResult<()> {
        self.db
            .truncate()
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(e.to_string()))?;
        self.tick_counter.store(0, Ordering::SeqCst);
        // Reset timestamp to start_timestamp (tick 0) so any subsequent write_component()
        // calls in this callback write at the correct timestamp
        self.timestamp
            .store(self.start_timestamp.0, Ordering::SeqCst);
        Ok(())
    }

    /// Gracefully terminate all s10-managed recipes (external processes).
    ///
    /// This signals all processes managed by s10 (registered via `world.recipe()`) to shut down
    /// gracefully. On Unix systems, processes receive SIGTERM and have approximately 2 seconds
    /// to clean up before being force-killed (SIGKILL). On Windows, processes are terminated
    /// immediately.
    ///
    /// Use this to ensure clean shutdown of external processes (like Betaflight SITL) before
    /// the simulation exits, preventing memory corruption or resource leaks.
    ///
    /// This is a no-op if no recipes were registered or if running with `--no-s10`.
    ///
    /// Example:
    ///     ```python
    ///     def post_step(tick: int, ctx: el.StepContext):
    ///         if tick >= MAX_TICKS - 1:
    ///             ctx.stop_recipes()  # Gracefully stop external processes
    ///     ```
    fn stop_recipes(&self) {
        if let Some(token) = &self.recipe_cancel_token {
            token.cancel();
        }
    }

    /// Perform multiple component reads and writes in a single DB operation.
    ///
    /// This is more efficient than calling read_component/write_component multiple
    /// times, as it only acquires the database lock once for all operations.
    ///
    /// Args:
    ///     reads: List of component names to read (e.g., ["drone.accel", "drone.gyro"])
    ///     writes: Dict mapping component names to numpy arrays to write
    ///             (e.g., {"drone.motor_command": motors_array})
    ///     write_timestamps: Optional dict mapping component names to timestamps
    ///                       (microseconds since epoch). Components not in this dict
    ///                       use the current simulation timestamp.
    ///     read_timestamps: Optional dict mapping component names to timestamps
    ///                      (microseconds since epoch). Components present in this
    ///                      dict are read with floor / sample-and-hold semantics
    ///                      (greatest sample with `ts' <= ts`); components not in
    ///                      this dict return the most recent sample.
    ///
    /// Returns:
    ///     Dict mapping read component names to their numpy array values
    ///
    /// Raises:
    ///     RuntimeError: If any component doesn't exist, has no data, or a
    ///                   per-read timestamp is before the first sample.
    ///     ValueError: If any write data size doesn't match the component schema
    ///
    /// Note:
    ///     Write timestamps must be monotonically increasing per component. Writing
    ///     with a timestamp less than the last write will raise an error (TimeTravel).
    #[pyo3(signature = (reads=vec![], writes=None, write_timestamps=None, read_timestamps=None))]
    fn component_batch_operation<'py>(
        &self,
        py: Python<'py>,
        reads: Vec<String>,
        writes: Option<&Bound<'py, PyDict>>,
        write_timestamps: Option<&Bound<'py, PyDict>>,
        read_timestamps: Option<&Bound<'py, PyDict>>,
    ) -> Result<Bound<'py, PyDict>, Error> {
        self.count_operation();
        // Pre-parse all component IDs outside the lock
        let read_ids: Vec<(String, ComponentId)> = reads
            .iter()
            .map(|name| (name.clone(), ComponentId::new(name)))
            .collect();

        // Pre-extract timestamps from Python dict outside the lock
        let timestamps: HashMap<String, i64> = if let Some(ts_dict) = write_timestamps {
            let mut ts_map = HashMap::new();
            for (key, value) in ts_dict.iter() {
                let name: String = key.extract().map_err(|e| {
                    Error::PyO3(pyo3::exceptions::PyValueError::new_err(format!(
                        "write_timestamps key must be a string: {}",
                        e
                    )))
                })?;
                let ts: i64 = value.extract().map_err(|e| {
                    Error::PyO3(pyo3::exceptions::PyValueError::new_err(format!(
                        "write_timestamps value for '{}' must be an integer: {}",
                        name, e
                    )))
                })?;
                ts_map.insert(name, ts);
            }
            ts_map
        } else {
            HashMap::new()
        };

        let read_ts_map: HashMap<String, i64> = if let Some(ts_dict) = read_timestamps {
            let mut ts_map = HashMap::new();
            for (key, value) in ts_dict.iter() {
                let name: String = key.extract().map_err(|e| {
                    Error::PyO3(pyo3::exceptions::PyValueError::new_err(format!(
                        "read_timestamps key must be a string: {}",
                        e
                    )))
                })?;
                let ts: i64 = value.extract().map_err(|e| {
                    Error::PyO3(pyo3::exceptions::PyValueError::new_err(format!(
                        "read_timestamps value for '{}' must be an integer: {}",
                        name, e
                    )))
                })?;
                ts_map.insert(name, ts);
            }
            ts_map
        } else {
            HashMap::new()
        };

        // Get the default timestamp once
        let default_ts = self.timestamp.load(Ordering::SeqCst);

        // Pre-extract write data from Python dict outside the lock
        let write_data: Vec<(String, ComponentId, Vec<u8>)> = if let Some(writes_dict) = writes {
            let mut data = Vec::new();
            for (key, value) in writes_dict.iter() {
                let name: String = key.extract().map_err(|e| {
                    Error::PyO3(pyo3::exceptions::PyValueError::new_err(format!(
                        "write key must be a string: {}",
                        e
                    )))
                })?;
                let pair_id = ComponentId::new(&name);

                // Extract numpy array data
                let array = value.downcast::<PyUntypedArray>().map_err(|_| {
                    Error::PyO3(pyo3::exceptions::PyValueError::new_err(format!(
                        "write value for '{}' must be a numpy array",
                        name
                    )))
                })?;

                let buf = unsafe {
                    if !array.is_c_contiguous() {
                        return Err(Error::PyO3(pyo3::exceptions::PyValueError::new_err(
                            format!("array for '{}' must be c-style contiguous", name),
                        )));
                    }
                    let obj = &*array.as_array_ptr();
                    let shape = array.shape();
                    let elem_size = array.dtype().itemsize();
                    let len = shape.iter().product::<usize>() * elem_size;
                    std::slice::from_raw_parts(obj.data as *const u8, len).to_vec()
                };

                data.push((name, pair_id, buf));
            }
            data
        } else {
            Vec::new()
        };

        // Single lock acquisition for all operations
        let read_results: HashMap<String, (Vec<u8>, PrimType)> =
            self.db.with_state(|state| -> Result<_, Error> {
                // Process all writes first
                for (name, pair_id, buf) in &write_data {
                    let component = state.get_component(*pair_id).ok_or_else(|| {
                        Error::PyO3(pyo3::exceptions::PyRuntimeError::new_err(format!(
                            "component '{}' not found in database",
                            name
                        )))
                    })?;

                    // Validate buffer size matches schema
                    let expected_size = component.schema.size();
                    if buf.len() != expected_size {
                        return Err(Error::PyO3(pyo3::exceptions::PyValueError::new_err(
                            format!(
                                "data size mismatch for '{}': expected {} bytes, got {} bytes",
                                name,
                                expected_size,
                                buf.len()
                            ),
                        )));
                    }

                    // Use per-component timestamp if provided, otherwise use default
                    let ts = timestamps.get(name).copied().unwrap_or(default_ts);
                    component
                        .time_series
                        .push_buf(Timestamp(ts), buf)
                        .map_err(Error::from)?;
                }

                // Process all reads
                let mut results = HashMap::new();
                for (name, pair_id) in &read_ids {
                    let component = state.get_component(*pair_id).ok_or_else(|| {
                        Error::PyO3(pyo3::exceptions::PyRuntimeError::new_err(format!(
                            "component '{}' not found in database",
                            name
                        )))
                    })?;

                    let buf: &[u8] = match read_ts_map.get(name).copied() {
                        None => {
                            component
                                .time_series
                                .latest()
                                .map(|(_, b)| b)
                                .ok_or_else(|| {
                                    Error::PyO3(pyo3::exceptions::PyRuntimeError::new_err(format!(
                                        "component '{}' has no data",
                                        name
                                    )))
                                })?
                        }
                        Some(ts) => component
                            .time_series
                            .get_nearest(Timestamp(ts))
                            .map(|(_, b)| b)
                            .ok_or_else(|| {
                                Error::PyO3(pyo3::exceptions::PyRuntimeError::new_err(format!(
                                    "component '{}' has no data at or before timestamp {}",
                                    name, ts
                                )))
                            })?,
                    };

                    let prim_type = component.schema.prim_type;
                    results.insert(name.clone(), (buf.to_vec(), prim_type));
                }

                Ok(results)
            })?;

        // Convert results to Python dict outside the lock
        let result_dict = PyDict::new(py);
        for (name, (buf, prim_type)) in read_results {
            let array = buf_to_numpy_array(py, &buf, prim_type);
            result_dict.set_item(name, array)?;
        }

        Ok(result_dict)
    }
}
