use bevy::asset::Assets;
use bevy::asset::RenderAssetUsages;
use bevy::ecs::query::QueryData;
use bevy::ecs::system::In;
use bevy::ecs::system::InRef;
use bevy::image::Image;
use bevy::math::UVec2;
#[cfg(target_family = "wasm")]
use bevy::prelude::{With, Without};
use bevy::render::render_resource::Extent3d;
use bevy::render::render_resource::TextureDimension;
use bevy::ui::Display;
use bevy::ui::Node;
use bevy::ui::widget::ImageNode;
use bevy::{
    ecs::system::SystemParam,
    prelude::{Commands, Component, Entity, Local, Query, Res, ResMut, World},
    ui::Val,
};
use egui::{self, Color32, Vec2};
use impeller::types::{OwnedPacket, Timestamp};
use impeller_bevy::{CommandsExt, PacketGrantR};
use impeller_wkt::{CurrentTimestamp, ErrorResponse, GetMsgs, MsgBatch, TimestampedMsgStream};
use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{self};
use web_time::Instant;

use super::{
    PaneName,
    colors::{ColorExt, EColor, get_scheme},
};
use crate::plugins::frustum_common::frustum_up_marker_color;
use crate::sensor_camera::SensorCameraConfigs;
use crate::ui::eql_slot::SampleSource;
use crate::ui::up_marker::paint_up_marker;
use crate::ui::widgets::SystemStateExt;
use impeller_wkt::FrustumUpMarker;

// ---------------------------------------------------------------------------
// Public pane types (unchanged API)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub struct VideoStreamPane {
    pub entity: Entity,
    pub name: PaneName,
}

#[derive(Clone, Copy)]
pub struct VideoStreamWidgetArgs {
    pub entity: Entity,
    pub window: Entity,
}

// ---------------------------------------------------------------------------
// VideoStream component
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RawPixelFormat {
    Rgba8,
    Gray8,
}

impl RawPixelFormat {
    fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgba8 => 4,
            Self::Gray8 => 1,
        }
    }
}

#[derive(Component)]
pub struct VideoStream {
    pub render_local: bool,
    pub msg_id: [u8; 2],
    pub msg_name: String,
    pub current_frame: Option<Image>,
    pub size: Vec2,
    pub state: StreamState,
    /// When set, incoming MsgBatch bytes bypass the H.264 decoder.
    pub raw_dims: Option<(u32, u32, RawPixelFormat)>,
}

#[derive(Component)]
pub struct IsTileVisible(pub bool);

impl Default for VideoStream {
    fn default() -> Self {
        Self {
            msg_id: [0, 0],
            render_local: false,
            msg_name: String::new(),
            current_frame: None,
            size: Vec2::ZERO,
            state: StreamState::default(),
            raw_dims: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/// Number of UI frames to wait before sending the stream request.
/// This prevents blocking during initial schematic loading.
const FRAMES_BEFORE_CONNECT: u32 = 5;

/// Maximum number of decoded RGBA frames to keep in the LRU cache.
/// At 640×512 RGBA each frame is ~1.3 MB, so 300 frames ≈ 390 MB.
#[cfg(not(target_family = "wasm"))]
const MAX_CACHED_FRAMES: usize = 300;

/// If no raw frame exists within this many microseconds of `CurrentTimestamp`,
/// show the "No video at this time" overlay.  500 ms.
const NO_DATA_THRESHOLD_US: i64 = 500_000;

/// Live follow can sit on `LastUpdated` while the last camera AU is older
/// (encode + IDR spacing). Keep showing that frame for one GOP.
const LIVE_HOLD_THRESHOLD_US: i64 = 2_000_000;

/// If the decoder's last position is within this many microseconds of
/// `current_ts` (in either direction), suppress seek retries.  This is
/// wider than `SEQUENTIAL_THRESHOLD_US` to prevent the seek loop where
/// the decoder is "close but not sequential" (e.g. OBS at 30fps with
/// wide frame spacing).  2 seconds.
const DECODER_NEAR_THRESHOLD_US: i64 = 2_000_000;

/// Raw frames fed to the decoder per UI frame. A UI running below the stream
/// rate must feed several frames per tick or it falls into a seek.
const MAX_SEQUENTIAL_PER_TICK: usize = 8;

/// A capture time names the cached frame this close to it. Capture clocks are
/// in nanoseconds, and stored timestamps are often rounded to a millisecond.
const CAPTURE_MATCH_US: u64 = 1_000;

/// Re-issue a wasm seek that has not completed after this long. A stalled
/// seek still looks sequential (its last submitted sample is near the
/// playhead), so the timeout is what unsticks it.
#[cfg(any(target_family = "wasm", test))]
const SEEK_TIMEOUT_SECS: f32 = 1.0;

/// Per-stream cap on cached raw bytes. A count cap sized for H.264 never
/// fires for raw RGBA (~1.2 MB/frame), which fills wasm linear memory.
#[cfg(target_family = "wasm")]
const MAX_RAW_BYTES: usize = 256 * 1024 * 1024;
/// About the old 50 000-frame H.264 ceiling, so encoded streams keep the
/// same headroom they had under the count cap.
#[cfg(not(target_family = "wasm"))]
const MAX_RAW_BYTES: usize = 1536 * 1024 * 1024;

/// How far behind and ahead of the playhead a fetch tries to keep raw frames.
const FETCH_WINDOW_US: i64 = 3_000_000;

/// Extra windows walked backward looking for an H.264 IDR.
const KEYFRAME_EXTEND_LIMIT: u8 = 4;

/// If the live-tail `TimestampedMsgStream` has not delivered a frame for this
/// many seconds, re-send the backfill and stream requests to recover from
/// a dropped DB connection.
const STREAM_RECOVERY_TIMEOUT_SECS: f32 = 30.0;

/// If backfill_in_flight has been true this long with no callback, reset it
/// (e.g. MsgPacketTx channel full or RequestId exhausted).
const BACKFILL_TIMEOUT_SECS: f32 = 10.0;

// ---------------------------------------------------------------------------
// H.264 keyframe detection
// ---------------------------------------------------------------------------

/// Check whether raw H.264 NAL unit data contains a keyframe (IDR, NAL type 5).
///
/// Scans for Annex B start codes (`00 00 01` or `00 00 00 01`) and checks the
/// NAL unit type in the first byte after the start code.  With
/// `h264parse config-interval=-1`, SPS/PPS are sent alongside every IDR, so
/// any packet containing a type-5 NAL is a valid seek point.
fn is_keyframe(nal_data: &[u8]) -> bool {
    let len = nal_data.len();
    let mut i = 0;
    while i < len.saturating_sub(3) {
        // 4-byte start code: 00 00 00 01
        if i + 3 < len
            && nal_data[i] == 0
            && nal_data[i + 1] == 0
            && nal_data[i + 2] == 0
            && nal_data[i + 3] == 1
        {
            let nal_byte_pos = i + 4;
            if nal_byte_pos < len && (nal_data[nal_byte_pos] & 0x1F) == 5 {
                return true;
            }
            i = nal_byte_pos;
            continue;
        }
        // 3-byte start code: 00 00 01
        if nal_data[i] == 0 && nal_data[i + 1] == 0 && nal_data[i + 2] == 1 {
            let nal_byte_pos = i + 3;
            if nal_byte_pos < len && (nal_data[nal_byte_pos] & 0x1F) == 5 {
                return true;
            }
            i = nal_byte_pos;
            continue;
        }
        i += 1;
    }
    false
}

// ---------------------------------------------------------------------------
// StreamState — simplified to 3 variants
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub enum StreamState {
    /// Startup delay before connecting to the DB.
    WaitingToConnect { frames_waited: u32 },
    /// Connected.  Raw frame cache is being populated (historical backfill +
    /// live tail).  All playback is cache-driven.
    Active,
    /// Unrecoverable error.
    Error(String),
}

impl Default for StreamState {
    fn default() -> Self {
        Self::WaitingToConnect { frames_waited: 0 }
    }
}

// ---------------------------------------------------------------------------
// VideoFrameCache — the single source of truth for video data
// ---------------------------------------------------------------------------

/// Cache of raw H.264 data and decoded RGBA frames.
///
/// Two sources fill `raw_frames`:
/// - `GetMsgs` pages for the part of a window around the playhead that this
///   cache does not already cover, re-fetched after eviction
/// - A continuous live tail (`TimestampedMsgStream`) so H.264 sensor cameras
///   land on the same clock as gray8/rgba instead of the playback tick driver.
///
/// Neither source ever touches the decoder directly.  The playback loop reads
/// `CurrentTimestamp`, looks up the cache, and feeds controlled sequences to
/// the decoder thread.
#[derive(Component)]
pub struct VideoFrameCache {
    max_decoded_bytes: usize,
    /// All raw frame data (H.264 NAL or raw RGBA), keyed by timestamp.
    /// Wrapped in Arc to avoid cloning large frame buffers on access.
    raw_frames: BTreeMap<Timestamp, Arc<Vec<u8>>>,
    /// Decoded RGBA frames (LRU-evicted to `max_frames`).
    decoded_frames: BTreeMap<Timestamp, Image>,
    /// Sorted timestamps of known keyframes (IDR NAL units).
    keyframe_index: Vec<Timestamp>,
    /// Maximum number of decoded frames to retain.
    #[cfg(not(target_family = "wasm"))]
    max_frames: usize,
    /// Cap on [`Self::raw_bytes`].
    max_raw_bytes: usize,
    /// Sum of `raw_frames` payload lengths.
    raw_bytes: usize,
    /// DB ranges whose messages have been fetched or received live.
    /// Sorted and disjoint. Gaps of at most [`NO_DATA_THRESHOLD_US`] merge.
    coverage: Vec<Range<Timestamp>>,
    /// How many extra fetch windows have been walked back looking for an IDR.
    keyframe_extend_steps: u8,
    /// Decoder feed cursor. Backlog recovery may rewind it to an IDR.
    decoder_cursor_ts: Option<Timestamp>,
    eviction_pivot: Option<Timestamp>,
    /// `true` while a `SeekBatch` is in-flight on the decoder thread.
    seeking: bool,
    /// Generation counter for `SeekBatch` coalescing.
    seek_generation: u64,
    /// Wall-clock time of the last frame received from the live-tail
    /// `TimestampedMsgStream`.  Used to detect DB disconnection and trigger
    /// recovery.  `None` until the first live frame arrives.
    last_stream_activity: Option<Instant>,
    /// `true` while a `GetMsgs` request is in-flight. Prevents duplicate
    /// requests from piling up.
    backfill_in_flight: bool,
    /// When the current `GetMsgs` request was sent; used to auto-reset
    /// `backfill_in_flight` if the reply never arrives (e.g. channel full).
    backfill_started_at: Option<Instant>,
    /// Timestamp of the frame currently displayed. Overlays follow it, and raw
    /// frames skip redundant texture uploads while it is unchanged.
    last_displayed_ts: Option<Timestamp>,
    /// Size of the encoded picture. Decoded frames can be scaled to the pane.
    source_size: Option<UVec2>,
    /// When false, raw frames are RGBA (sensor camera); skip H.264 keyframe scan.
    pub is_h264: bool,
    /// When the in-flight wasm seek was sent.
    #[cfg(target_family = "wasm")]
    seek_sent_at: Option<Instant>,
    /// Sample the last wasm seek was meant to show. Stays set after the seek
    /// finishes, so the same sample is not sought again.
    #[cfg(target_family = "wasm")]
    seek_wanted_ts: Option<Timestamp>,
}

impl Default for VideoFrameCache {
    fn default() -> Self {
        Self {
            max_decoded_bytes: usize::MAX,
            raw_frames: BTreeMap::new(),
            decoded_frames: BTreeMap::new(),
            keyframe_index: Vec::new(),
            #[cfg(not(target_family = "wasm"))]
            max_frames: MAX_CACHED_FRAMES,
            max_raw_bytes: MAX_RAW_BYTES,
            raw_bytes: 0,
            coverage: Vec::new(),
            keyframe_extend_steps: 0,
            decoder_cursor_ts: None,
            eviction_pivot: None,
            seeking: false,
            seek_generation: 0,
            last_stream_activity: None,
            backfill_in_flight: false,
            backfill_started_at: None,
            last_displayed_ts: None,
            source_size: None,
            is_h264: true,
            #[cfg(target_family = "wasm")]
            seek_sent_at: None,
            #[cfg(target_family = "wasm")]
            seek_wanted_ts: None,
        }
    }
}

impl VideoFrameCache {
    pub fn for_raw() -> Self {
        Self {
            is_h264: false,
            ..Self::default()
        }
    }
}

impl VideoFrameCache {
    /// Insert a decoded frame and evict old entries if needed.
    pub fn insert_decoded(&mut self, timestamp: Timestamp, image: Image) {
        self.decoded_frames.insert(timestamp, image);
        self.evict_if_needed();
    }

    /// Record a keyframe timestamp (maintains sorted order, deduplicates).
    pub fn record_keyframe(&mut self, timestamp: Timestamp) {
        match self.keyframe_index.binary_search(&timestamp) {
            Ok(_) => {}
            Err(pos) => self.keyframe_index.insert(pos, timestamp),
        }
    }

    /// Find the nearest keyframe at or before `target`.
    pub fn nearest_keyframe_before(&self, target: Timestamp) -> Option<Timestamp> {
        match self.keyframe_index.binary_search(&target) {
            Ok(i) => Some(self.keyframe_index[i]),
            Err(0) => None,
            Err(i) => Some(self.keyframe_index[i - 1]),
        }
    }

    /// Find the first keyframe strictly after `target`.
    pub fn first_keyframe_after(&self, target: Timestamp) -> Option<Timestamp> {
        match self.keyframe_index.binary_search(&target) {
            Ok(i) => self.keyframe_index.get(i + 1).copied(),
            Err(i) => self.keyframe_index.get(i).copied(),
        }
    }

    /// Get the decoded frame at-or-before `target` (most recent frame that
    /// should be displayed at this playback position).
    pub fn decoded_at_or_before(&self, target: Timestamp) -> Option<(Timestamp, &Image)> {
        self.decoded_frames
            .range(..=target)
            .next_back()
            .map(|(t, img)| (*t, img))
    }

    /// Get the first decoded frame at-or-after `target` (used when data
    /// only exists ahead of the playback position, e.g. after a forward-seek).
    pub fn decoded_at_or_after(&self, target: Timestamp) -> Option<(Timestamp, &Image)> {
        self.decoded_frames
            .range(target..)
            .next()
            .map(|(t, img)| (*t, img))
    }

    /// Check whether raw data exists within `threshold_us` of `target`.
    ///
    /// `abs_diff` because an asset playhead with no frame is `i64::MIN`, and
    /// subtracting that from a media timestamp overflows.
    pub fn has_raw_data_near(&self, target: Timestamp, threshold_us: i64) -> bool {
        let threshold_us = threshold_us as u64;
        if let Some((t, _)) = self.raw_frames.range(..=target).next_back()
            && target.0.abs_diff(t.0) <= threshold_us
        {
            return true;
        }
        if let Some((t, _)) = self.raw_frames.range(target..).next()
            && t.0.abs_diff(target.0) <= threshold_us
        {
            return true;
        }
        false
    }

    /// True when a tile should paint (or drop the "No video" overlay).
    ///
    /// Live follow uses `LastUpdated` as the playhead. Camera AUs can lag that
    /// by more than [`NO_DATA_THRESHOLD_US`] without being missing.
    pub fn has_video_at(&self, target: Timestamp) -> bool {
        if self.has_raw_data_near(target, NO_DATA_THRESHOLD_US) {
            return true;
        }
        self.raw_frames
            .iter()
            .next_back()
            .is_some_and(|(t, _)| target.0 >= t.0 && target.0 - t.0 <= LIVE_HOLD_THRESHOLD_US)
    }

    /// The cached frame taken at `captured`, or `captured` itself without one.
    fn frame_captured_at(&self, captured: Timestamp) -> Timestamp {
        let before = self.raw_frames.range(..=captured).next_back();
        let after = self.raw_frames.range(captured..).next();
        [before, after]
            .into_iter()
            .flatten()
            .map(|(ts, _)| *ts)
            .min_by_key(|ts| ts.0.abs_diff(captured.0))
            .filter(|ts| ts.0.abs_diff(captured.0) <= CAPTURE_MATCH_US)
            .unwrap_or(captured)
    }

    /// Extract raw frames in `[from, to]` for decoding (cloned out of cache).
    pub fn get_raw_sequence(&self, from: Timestamp, to: Timestamp) -> Vec<(Timestamp, Vec<u8>)> {
        self.raw_frames
            .range(from..=to)
            .map(|(t, d)| (*t, Arc::unwrap_or_clone(Arc::clone(d))))
            .collect()
    }

    /// Get the next raw frame strictly after `ts`.
    pub fn next_raw_frame_after(&self, ts: Timestamp) -> Option<(Timestamp, &[u8])> {
        self.raw_frames
            .range((std::ops::Bound::Excluded(ts), std::ops::Bound::Unbounded))
            .next()
            .map(|(t, d)| (*t, d.as_slice()))
    }

    fn raw_frame_fits(&self, data: &[u8]) -> bool {
        !cfg!(target_family = "wasm") || data.len() <= self.max_raw_bytes
    }

    /// Insert a raw frame, mark that instant covered, and evict away from `anchor`.
    pub fn insert_raw(&mut self, timestamp: Timestamp, data: Vec<u8>, anchor: Timestamp) {
        if !self.raw_frame_fits(&data) {
            return;
        }
        self.store_raw(timestamp, data);
        let end = Timestamp(timestamp.0.saturating_add(1));
        self.note_covered(timestamp..end);
        self.evict_raw_if_needed(anchor);
    }

    fn store_raw(&mut self, timestamp: Timestamp, data: Vec<u8>) {
        let keyframe = self.is_h264 && is_keyframe(&data);
        let len = data.len();
        if let Some(old) = self.raw_frames.insert(timestamp, Arc::new(data)) {
            self.raw_bytes = self.raw_bytes.saturating_sub(old.len());
        }
        self.raw_bytes = self.raw_bytes.saturating_add(len);
        if !self.is_h264 {
            return;
        }
        if keyframe {
            self.record_keyframe(timestamp);
        } else if let Ok(pos) = self.keyframe_index.binary_search(&timestamp) {
            self.keyframe_index.remove(pos);
        }
    }

    pub(crate) fn note_covered(&mut self, range: Range<Timestamp>) {
        if range.start.0 >= range.end.0 {
            return;
        }
        let mut start = range.start.0;
        let mut end = range.end.0;
        let mut kept = Vec::with_capacity(self.coverage.len() + 1);
        for existing in &self.coverage {
            let near = existing.end.0.saturating_add(NO_DATA_THRESHOLD_US) >= start
                && end.saturating_add(NO_DATA_THRESHOLD_US) >= existing.start.0;
            if near {
                start = start.min(existing.start.0);
                end = end.max(existing.end.0);
            } else {
                kept.push(existing.start..existing.end);
            }
        }
        kept.push(Timestamp(start)..Timestamp(end));
        kept.sort_by_key(|covered| covered.start.0);
        self.coverage = kept;
    }

    /// First sub-range of `want` that has not been fetched.
    pub(crate) fn first_uncovered(&self, want: &Range<Timestamp>) -> Option<Range<Timestamp>> {
        if want.start.0 >= want.end.0 {
            return None;
        }
        let mut cursor = want.start.0;
        for covered in &self.coverage {
            if covered.end.0 <= cursor {
                continue;
            }
            if covered.start.0 > cursor {
                let end = covered.start.0.min(want.end.0);
                if end > cursor {
                    return Some(Timestamp(cursor)..Timestamp(end));
                }
                return None;
            }
            cursor = covered.end.0;
            if cursor >= want.end.0 {
                return None;
            }
        }
        (cursor < want.end.0).then_some(Timestamp(cursor)..want.end)
    }

    fn uncover_before(&mut self, ts: Timestamp) {
        let mut kept = Vec::with_capacity(self.coverage.len());
        for range in self.coverage.drain(..) {
            if range.end.0 <= ts.0 {
                continue;
            }
            if range.start.0 < ts.0 {
                kept.push(Timestamp(ts.0)..range.end);
            } else {
                kept.push(range);
            }
        }
        self.coverage = kept;
    }

    fn uncover_from(&mut self, ts: Timestamp) {
        let mut kept = Vec::with_capacity(self.coverage.len());
        for range in self.coverage.drain(..) {
            if range.start.0 >= ts.0 {
                continue;
            }
            if range.end.0 > ts.0 {
                kept.push(range.start..Timestamp(ts.0));
            } else {
                kept.push(range);
            }
        }
        self.coverage = kept;
    }

    fn consider_keyframe_extend(&mut self, playhead: Timestamp, earliest: Timestamp) {
        if !self.is_h264 {
            self.keyframe_extend_steps = 0;
            return;
        }
        let no_keyframe = self.nearest_keyframe_before(playhead).is_none();
        let above_earliest = self
            .coverage
            .first()
            .is_some_and(|range| range.start.0 > earliest.0);
        if no_keyframe && above_earliest && self.keyframe_extend_steps < KEYFRAME_EXTEND_LIMIT {
            self.keyframe_extend_steps += 1;
        } else if !no_keyframe {
            self.keyframe_extend_steps = 0;
        }
    }

    fn clear_raw_keeping(&mut self, keep: Option<(Timestamp, Arc<Vec<u8>>)>) {
        self.raw_frames.clear();
        self.raw_bytes = 0;
        self.coverage.clear();
        self.keyframe_index.clear();
        self.decoded_frames.clear();
        self.keyframe_extend_steps = 0;
        if let Some((timestamp, frame)) = keep {
            self.raw_bytes = frame.len();
            self.raw_frames.insert(timestamp, frame);
            let end = Timestamp(timestamp.0.saturating_add(1));
            self.coverage.push(timestamp..end);
        }
    }

    fn decoded_over_budget(&self) -> bool {
        #[cfg(not(target_family = "wasm"))]
        {
            self.decoded_frames.len() > self.max_frames
        }
        #[cfg(target_family = "wasm")]
        {
            false
        }
    }

    fn evict_if_needed(&mut self) {
        while self.decoded_over_budget()
            || (self.max_decoded_bytes != usize::MAX
                && self
                    .decoded_frames
                    .values()
                    .map(|image| image.data.as_ref().map_or(0, Vec::len))
                    .sum::<usize>()
                    > self.max_decoded_bytes)
        {
            // Evict the frame farthest from where the decoder is currently
            // working.  This prevents freshly-decoded frames from being
            // immediately evicted when scrubbing backward (where new frames
            // have lower timestamps than old cached frames).
            let pivot = self
                .eviction_pivot
                .or(self.decoder_cursor_ts)
                .map(|t| t.0)
                .unwrap_or(0);
            let first_ts = self.decoded_frames.keys().next().map(|t| t.0);
            let last_ts = self.decoded_frames.keys().next_back().map(|t| t.0);
            match (first_ts, last_ts) {
                (Some(first), Some(last)) => {
                    let dist_first = pivot.abs_diff(first);
                    let dist_last = pivot.abs_diff(last);
                    if dist_last >= dist_first {
                        self.decoded_frames.pop_last();
                    } else {
                        self.decoded_frames.pop_first();
                    }
                }
                _ => break,
            }
        }
    }

    fn evict_raw_if_needed(&mut self, anchor: Timestamp) {
        self.evict_raw_frames(anchor, cfg!(target_family = "wasm"));
    }

    fn evict_raw_frames(&mut self, anchor: Timestamp, evict_last: bool) {
        while self.raw_bytes > self.max_raw_bytes && (self.raw_frames.len() > 1 || evict_last) {
            let first = *self.raw_frames.keys().next().unwrap();
            let last = *self.raw_frames.keys().next_back().unwrap();
            let drop_last = anchor.0.abs_diff(last.0) >= anchor.0.abs_diff(first.0);
            let Some((_, data)) = (if drop_last {
                self.raw_frames.pop_last()
            } else {
                self.raw_frames.pop_first()
            }) else {
                break;
            };
            self.raw_bytes = self.raw_bytes.saturating_sub(data.len());
            self.uncover_evicted_frame(drop_last);
        }
        self.trim_to_raw_span();
    }

    /// A dropped tail frame also covers the span back to the previous sample.
    /// Uncovering only from the dropped timestamp leaves that earlier span
    /// marked fetched after the pixels are gone.
    fn uncover_evicted_frame(&mut self, drop_last: bool) {
        if self.raw_frames.is_empty() {
            self.coverage.clear();
            return;
        }
        if drop_last {
            let Some(&prev) = self.raw_frames.keys().next_back() else {
                return;
            };
            self.uncover_from(Timestamp(prev.0.saturating_add(1)));
        } else if let Some(&new_first) = self.raw_frames.keys().next() {
            self.uncover_before(new_first);
        }
    }

    fn trim_to_raw_span(&mut self) {
        let Some(&first) = self.raw_frames.keys().next() else {
            self.keyframe_index.clear();
            self.decoded_frames.clear();
            return;
        };
        let &last = self.raw_frames.keys().next_back().unwrap();
        self.keyframe_index.retain(|ts| *ts >= first && *ts <= last);
        self.decoded_frames
            .retain(|ts, _| *ts >= first && *ts <= last);
    }
}

// ---------------------------------------------------------------------------
// Decoder thread interface
// ---------------------------------------------------------------------------

/// Input to the decoder background thread.
pub enum DecoderInput {
    /// Single frame for sequential playback (decoder state is warm).
    Frame(Vec<u8>, Timestamp),
    /// Seek batch: reset the decoder and decode all frames in order.
    SeekBatch {
        frames: Vec<(Timestamp, Vec<u8>)>,
        generation: u64,
    },
}

/// Output from the decoder background thread.
pub enum DecoderOutput {
    /// A decoded RGBA frame, and the size it was encoded at.
    Frame(Box<Image>, UVec2, Timestamp),
    /// All frames in a seek batch have been decoded.
    SeekComplete(u64),
}

#[derive(Component)]
pub struct VideoDecoderHandle {
    #[cfg(not(target_family = "wasm"))]
    tx: flume::Sender<DecoderInput>,
    rx: flume::Receiver<DecoderOutput>,
    width: Arc<AtomicUsize>,
    /// Shared with the decoder thread so it can skip stale seek batches.
    latest_seek_generation: Arc<AtomicU64>,
    #[cfg(not(target_family = "wasm"))]
    _handle: std::thread::JoinHandle<()>,
}

// ---------------------------------------------------------------------------
// Decoder implementations (platform-specific)
// ---------------------------------------------------------------------------

#[cfg(all(not(target_os = "macos"), not(target_family = "wasm")))]
fn decode_one_frame(
    decoder: &mut openh264::decoder::Decoder,
    packet: &[u8],
    rgba: &mut Vec<u8>,
) -> Option<(Image, UVec2)> {
    use openh264::formats::YUVSource;
    if let Ok(Some(yuv)) = decoder.decode(packet) {
        let (width, height) = yuv.dimensions();
        rgba.clear();
        rgba.resize(width * height * 4, 0);
        yuv.write_rgba8(rgba);
        let image = Image::new(
            Extent3d {
                width: width as u32,
                height: height as u32,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            rgba.clone(),
            bevy_render::render_resource::TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
        );
        Some((image, UVec2::new(width as u32, height as u32)))
    } else {
        None
    }
}

#[cfg(all(not(target_os = "macos"), not(target_family = "wasm")))]
fn decode_video(
    _frame_width: Arc<AtomicUsize>,
    packet_rx: flume::Receiver<DecoderInput>,
    image_tx: flume::Sender<DecoderOutput>,
    latest_generation: Arc<AtomicU64>,
) {
    let mut decoder = openh264::decoder::Decoder::new().unwrap();
    let mut rgba = vec![];

    while let Ok(input) = packet_rx.recv() {
        match input {
            DecoderInput::Frame(packet, timestamp) => {
                if let Some((image, size)) = decode_one_frame(&mut decoder, &packet, &mut rgba) {
                    let _ =
                        image_tx.try_send(DecoderOutput::Frame(Box::new(image), size, timestamp));
                }
            }
            DecoderInput::SeekBatch { frames, generation } => {
                // If a newer seek has been requested, skip this stale batch
                // entirely — no point decoding 60 frames for a position the
                // user has already scrubbed past.
                if latest_generation.load(atomic::Ordering::Relaxed) != generation {
                    let _ = image_tx.send(DecoderOutput::SeekComplete(generation));
                    continue;
                }
                decoder = openh264::decoder::Decoder::new().unwrap();
                let mut last_image: Option<((Image, UVec2), Timestamp)> = None;
                for (timestamp, packet) in &frames {
                    // Check mid-decode too — bail early if superseded.
                    if latest_generation.load(atomic::Ordering::Relaxed) != generation {
                        break;
                    }
                    if let Some(decoded) = decode_one_frame(&mut decoder, packet, &mut rgba) {
                        last_image = Some((decoded, *timestamp));
                    }
                }
                if let Some(((image, size), ts)) = last_image {
                    let _ = image_tx.send(DecoderOutput::Frame(Box::new(image), size, ts));
                }
                let _ = image_tx.send(DecoderOutput::SeekComplete(generation));
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn decode_one_frame_vt(
    video_toolbox: &mut video_toolbox::VideoToolboxDecoder,
    packet: &[u8],
    frame_count: u64,
) -> Option<(Image, UVec2)> {
    match video_toolbox.decode(packet, 0) {
        Ok(Some(frame)) => {
            if frame_count <= 3 {
                bevy::log::info!(
                    "VideoToolbox: frame {} decoded {}x{}",
                    frame_count,
                    frame.width,
                    frame.height
                );
            }
            let source_size = UVec2::new(frame.source_width as u32, frame.source_height as u32);
            let image = Image::new(
                Extent3d {
                    width: frame.width as u32,
                    height: frame.height as u32,
                    depth_or_array_layers: 1,
                },
                TextureDimension::D2,
                frame.rgba,
                bevy_render::render_resource::TextureFormat::Rgba8UnormSrgb,
                RenderAssetUsages::MAIN_WORLD | RenderAssetUsages::RENDER_WORLD,
            );
            Some((image, source_size))
        }
        Ok(None) => {
            if frame_count <= 3 {
                bevy::log::info!(
                    "VideoToolbox: packet {} produced no frame (parameter sets or empty)",
                    frame_count
                );
            }
            None
        }
        Err(e) => {
            if frame_count <= 10 {
                bevy::log::warn!("VideoToolbox decode error (frame {}): {}", frame_count, e);
            }
            None
        }
    }
}

#[cfg(target_os = "macos")]
fn decode_video(
    frame_width: Arc<AtomicUsize>,
    packet_rx: flume::Receiver<DecoderInput>,
    image_tx: flume::Sender<DecoderOutput>,
    latest_generation: Arc<AtomicU64>,
) {
    let mut video_toolbox = video_toolbox::VideoToolboxDecoder::new(frame_width.clone()).unwrap();
    let mut frame_count = 0u64;

    while let Ok(input) = packet_rx.recv() {
        match input {
            DecoderInput::Frame(packet, timestamp) => {
                frame_count += 1;
                if frame_count <= 3 {
                    let nal_units = video_toolbox::find_nal_units(&packet);
                    let nal_info: Vec<String> = nal_units
                        .iter()
                        .map(|n| format!("{:?}({}B)", n.nal_type, n.data.len()))
                        .collect();
                    bevy::log::info!(
                        "VideoToolbox: packet {} size={} NALs=[{}]",
                        frame_count,
                        packet.len(),
                        nal_info.join(", ")
                    );
                }
                if let Some((image, size)) =
                    decode_one_frame_vt(&mut video_toolbox, &packet, frame_count)
                {
                    let _ =
                        image_tx.try_send(DecoderOutput::Frame(Box::new(image), size, timestamp));
                }
            }
            DecoderInput::SeekBatch { frames, generation } => {
                // Skip stale seek batches.
                if latest_generation.load(atomic::Ordering::Relaxed) != generation {
                    let _ = image_tx.send(DecoderOutput::SeekComplete(generation));
                    continue;
                }
                video_toolbox =
                    video_toolbox::VideoToolboxDecoder::new(frame_width.clone()).unwrap();
                frame_count = 0;
                let mut last_image: Option<((Image, UVec2), Timestamp)> = None;
                for (timestamp, packet) in &frames {
                    if latest_generation.load(atomic::Ordering::Relaxed) != generation {
                        break;
                    }
                    frame_count += 1;
                    if let Some(decoded) =
                        decode_one_frame_vt(&mut video_toolbox, packet, frame_count)
                    {
                        last_image = Some((decoded, *timestamp));
                    }
                }
                if let Some(((image, size), ts)) = last_image {
                    let _ = image_tx.send(DecoderOutput::Frame(Box::new(image), size, ts));
                }
                let _ = image_tx.send(DecoderOutput::SeekComplete(generation));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// VideoDecoderHandle
// ---------------------------------------------------------------------------

#[cfg(not(target_family = "wasm"))]
impl Default for VideoDecoderHandle {
    fn default() -> Self {
        let (packet_tx, packet_rx) = flume::bounded::<DecoderInput>(32);
        let (image_tx, image_rx) = flume::bounded::<DecoderOutput>(32);
        let width = Arc::new(AtomicUsize::new(0));
        let frame_width = width.clone();
        let latest_gen = Arc::new(AtomicU64::new(0));
        let decoder_gen = latest_gen.clone();
        let _handle =
            std::thread::spawn(move || decode_video(frame_width, packet_rx, image_tx, decoder_gen));
        VideoDecoderHandle {
            tx: packet_tx,
            rx: image_rx,
            _handle,
            width,
            latest_seek_generation: latest_gen,
        }
    }
}

#[cfg(target_family = "wasm")]
impl Default for VideoDecoderHandle {
    fn default() -> Self {
        let (_, rx) = flume::bounded::<DecoderOutput>(1);
        VideoDecoderHandle {
            rx,
            width: Arc::new(AtomicUsize::new(0)),
            latest_seek_generation: Arc::new(AtomicU64::new(0)),
        }
    }
}

impl VideoDecoderHandle {
    /// Send a single raw H.264 frame for sequential decode (warm decoder).
    /// Returns `true` if the frame was successfully enqueued.
    #[cfg(not(target_family = "wasm"))]
    pub fn process_frame(&self, timestamp: Timestamp, frame_data: &[u8]) -> bool {
        self.tx
            .try_send(DecoderInput::Frame(frame_data.to_vec(), timestamp))
            .is_ok()
    }

    /// Wasm playback feeds `webcodecs_video::bevy::VideoStream` directly.
    #[cfg(target_family = "wasm")]
    pub fn process_frame(&self, _timestamp: Timestamp, _frame_data: &[u8]) -> bool {
        false
    }

    /// Send a batch of raw frames for seek-decode (resets the decoder).
    /// Returns `true` if the batch was successfully enqueued.
    /// Also publishes `generation` to the shared atomic so the decoder
    /// thread can skip any older (stale) batches still in the queue.
    #[cfg(not(target_family = "wasm"))]
    pub fn send_seek_batch(&self, frames: Vec<(Timestamp, Vec<u8>)>, generation: u64) -> bool {
        self.latest_seek_generation
            .store(generation, atomic::Ordering::Relaxed);
        self.tx
            .try_send(DecoderInput::SeekBatch { frames, generation })
            .is_ok()
    }

    /// Wasm playback feeds `webcodecs_video::bevy::VideoStream` directly.
    #[cfg(target_family = "wasm")]
    pub fn send_seek_batch(&self, _frames: Vec<(Timestamp, Vec<u8>)>, _generation: u64) -> bool {
        false
    }

    /// Drain decoded frames from the decoder thread into the cache.
    /// Returns `true` if a `SeekComplete` for the *current* generation
    /// was received (stale completions from older batches are ignored).
    pub fn drain_into_cache(&self, cache: &mut VideoFrameCache) -> bool {
        let mut seek_completed = false;
        while let Ok(output) = self.rx.try_recv() {
            match output {
                DecoderOutput::Frame(frame, source_size, timestamp) => {
                    cache.source_size = Some(source_size);
                    cache.insert_decoded(timestamp, *frame);
                    // Only initialize feed cursor when unset; overwriting it with an
                    // older decoded output rewinds the feed cursor and re-submits
                    // already-queued P-frames out of order, breaking H.264 references.
                    if cache.decoder_cursor_ts.is_none() {
                        cache.decoder_cursor_ts = Some(timestamp);
                    }
                }
                DecoderOutput::SeekComplete(completed_gen) => {
                    // Only acknowledge if this matches the current generation.
                    // A stale completion from an older batch must not clear
                    // `seeking` while a newer seek is still in flight.
                    if completed_gen == cache.seek_generation {
                        seek_completed = true;
                    }
                }
            }
        }
        seek_completed
    }
}

// ---------------------------------------------------------------------------
// Widget query & params
// ---------------------------------------------------------------------------

#[derive(QueryData)]
#[query_data(mutable)]
pub struct WidgetQuery {
    stream: &'static mut VideoStream,
    decoder: &'static mut VideoDecoderHandle,
    cache: &'static mut VideoFrameCache,
    asset: Option<&'static mut crate::ui::video_asset::VideoAsset>,
    overlays: Option<&'static mut crate::ui::video_overlay::VideoOverlays>,
    ui_node: &'static mut Node,
    image_node: &'static mut ImageNode,
    #[cfg(target_family = "wasm")]
    wc: Option<&'static mut webcodecs_video::bevy::VideoStream>,
}

#[derive(SystemParam)]
pub struct VideoStreamWidget<'w, 's> {
    query: Query<'w, 's, WidgetQuery>,
    current_time: Res<'w, CurrentTimestamp>,
    #[cfg(target_family = "wasm")]
    paused: Res<'w, super::Paused>,
    #[cfg(target_family = "wasm")]
    speed: Res<'w, super::timeline::PlaybackSpeed>,
    images: ResMut<'w, Assets<Image>>,
    telemetry: Res<'w, impeller_bevy::TelemetryCache>,
    entity_map: Res<'w, impeller_bevy::EntityMap>,
    component_values: Query<'w, 's, &'static impeller_wkt::ComponentValue>,
    window_settings: Query<'w, 's, &'static bevy_egui::EguiContextSettings>,
    sensor_camera_configs: Option<Res<'w, SensorCameraConfigs>>,
    local_sensor_images: Option<Res<'w, crate::sensor_camera::LocalSensorImages>>,
}

// ---------------------------------------------------------------------------
// DB request helpers
// ---------------------------------------------------------------------------

#[derive(SystemParam)]
pub struct StreamTimeSource<'w, 's> {
    telemetry: Res<'w, impeller_bevy::TelemetryCache>,
    entity_map: Res<'w, impeller_bevy::EntityMap>,
    component_values: Query<'w, 's, &'static impeller_wkt::ComponentValue>,
    time: Res<'w, CurrentTimestamp>,
}

impl StreamTimeSource<'_, '_> {
    fn query_db_time(
        &self,
        overlays: Option<&crate::ui::video_overlay::VideoOverlays>,
    ) -> Timestamp {
        let samples = SampleSource {
            entity_map: &self.entity_map,
            values: &self.component_values,
            cache: &self.telemetry,
        };
        let raw_capture_ts = overlays.and_then(|o| o.capture_time(samples, self.time.0));
        resolve_asset_query_db_time(self.time.0, raw_capture_ts)
    }
}

/// Start the live-tail stream for cache population.
///
/// The callback **only** inserts raw frames into the cache and records
/// keyframe timestamps.  It never touches the decoder.
fn send_stream_request(commands: &mut Commands, entity: Entity, msg_id: [u8; 2]) {
    let handler = move |InRef(pkt): InRef<OwnedPacket<PacketGrantR>>,
                        mut caches: Query<(
        &mut VideoFrameCache,
        Option<&crate::ui::video_overlay::VideoOverlays>,
    )>,
                        time_source: StreamTimeSource| {
        if let OwnedPacket::Msg(msg_buf) = pkt
            && let Some(timestamp) = msg_buf.timestamp
            && let Ok((mut cache, overlays)) = caches.get_mut(entity)
        {
            let anchor = time_source.query_db_time(overlays);
            cache.insert_raw(timestamp, msg_buf.buf.to_vec(), anchor);
            cache.last_stream_activity = Some(Instant::now());
        }
        false
    };

    commands.send_msg_req_reply_raw(TimestampedMsgStream { msg_id }, handler);
}

/// Maximum payload size (in bytes) for a single backfill `GetMsgs` batch.
/// Sized so that each batch processes within ~10 ms in the editor sink,
/// avoiding the 80-130 ms stalls that the old 32 MB limit caused when
/// raw RGBA sensor camera frames accumulated. The paginated backfill
/// callback requests the next page immediately, keeping total throughput
/// high while preventing any single response from dominating a frame.
/// Also kept low enough that two camera streams won't exceed the u8
/// RequestId space (256) during a full backfill.
const BACKFILL_MAX_BATCH_BYTES: usize = 5 * 1024 * 1024;

/// Assumed max raw RGBA frame size when dims unknown (640×480×4).
/// Keeps first backfill page within BACKFILL_MAX_BATCH_BYTES for replay DBs.
const BACKFILL_ASSUMED_MAX_RAW_FRAME: usize = 640 * 480 * 4;

/// Typical H.264 frame size when dims unknown (~25–50 KB); avoids 4-frame batch for video_stream.
const BACKFILL_ASSUMED_H264_FRAME: usize = 50 * 1024;

fn stream_frame_bytes(raw_dims: Option<(u32, u32, RawPixelFormat)>, is_h264: bool) -> usize {
    match raw_dims {
        Some((w, h, format)) => (w as usize * h as usize * format.bytes_per_pixel()).max(1),
        None if is_h264 => BACKFILL_ASSUMED_H264_FRAME,
        None => BACKFILL_ASSUMED_MAX_RAW_FRAME,
    }
}

fn stream_fps(configs: Option<&SensorCameraConfigs>, camera_name: &str) -> f32 {
    configs
        .and_then(|configs| {
            configs
                .0
                .iter()
                .find(|config| config.camera_name == camera_name)
        })
        .map(|config| config.fps)
        .filter(|fps| *fps > 0.0)
        .unwrap_or(30.0)
}

/// `2 * window * frame_bytes * fps <= budget / 2`, and never more than
/// [`FETCH_WINDOW_US`]. Keeps a fetched window from being evicted on arrival.
///
/// `budget` of `None` is no byte budget. `Some(0)` is a budget of zero.
fn fetch_window_us(frame_bytes: usize, fps: f32, budget: Option<usize>) -> i64 {
    let Some(budget) = budget else {
        return FETCH_WINDOW_US;
    };
    if frame_bytes == 0 || fps <= 0.0 {
        return FETCH_WINDOW_US;
    }
    let denom = 4.0 * frame_bytes as f64 * f64::from(fps);
    if denom <= 0.0 {
        return FETCH_WINDOW_US;
    }
    let max_us = (budget as f64 * 1_000_000.0 / denom) as i64;
    FETCH_WINDOW_US.min(max_us.max(1))
}

pub(crate) fn playback_window(playhead: Timestamp) -> Range<Timestamp> {
    Timestamp(playhead.0.saturating_sub(FETCH_WINDOW_US))
        ..Timestamp(playhead.0.saturating_add(FETCH_WINDOW_US))
}

fn clamped_fetch_window(
    playhead: Timestamp,
    behind_us: i64,
    ahead_us: i64,
    earliest: Timestamp,
    last_updated: Timestamp,
) -> Option<Range<Timestamp>> {
    if earliest.0 == i64::MAX || last_updated.0 == i64::MIN || earliest.0 > last_updated.0 {
        return None;
    }
    let start = playhead.0.saturating_sub(behind_us).max(earliest.0);
    let end = playhead.0.saturating_add(ahead_us).min(last_updated.0);
    (start < end).then_some(Timestamp(start)..Timestamp(end))
}

/// Compute the backfill frame limit from a byte budget.
fn backfill_frame_limit(raw_dims: Option<(u32, u32, RawPixelFormat)>, is_h264: bool) -> usize {
    let frame_bytes = stream_frame_bytes(raw_dims, is_h264);
    (BACKFILL_MAX_BATCH_BYTES / frame_bytes).max(1)
}

/// Store a backfill page. Coverage follows frames still resident after eviction.
/// A page of frames that cannot fit is marked covered so playback does not retry it.
fn apply_backfill_page(
    cache: &mut VideoFrameCache,
    frames: Vec<(Timestamp, Vec<u8>)>,
    range: Range<Timestamp>,
    limit: usize,
    anchor: Timestamp,
) -> Option<Range<Timestamp>> {
    let mut count = 0usize;
    let mut stored = 0usize;
    let mut first_ts = range.start;
    let mut last_ts = range.start;
    for (timestamp, data) in frames {
        if count == 0 {
            first_ts = timestamp;
        }
        last_ts = timestamp;
        count += 1;
        if !cache.raw_frame_fits(&data) {
            continue;
        }
        cache.store_raw(timestamp, data);
        stored += 1;
    }
    // `GetMsgs` snaps the start to the message at or before it, so the
    // first sample can sit just outside `range`.
    let covered_start = if count == 0 {
        range.start
    } else {
        Timestamp(first_ts.0.min(range.start.0))
    };
    let covered_end = if count >= limit {
        Timestamp(last_ts.0.saturating_add(1))
    } else {
        range.end
    };
    if count == 0 || stored > 0 {
        cache.note_covered(covered_start..covered_end);
    }
    if stored > 0 {
        cache.evict_raw_if_needed(anchor);
    } else if count > 0 {
        // Nothing fit. Cover the page so playback does not refetch a frame
        // the cache has to reject.
        cache.note_covered(covered_start..covered_end);
    }
    (count >= limit && covered_end.0 < range.end.0).then_some(covered_end..range.end)
}

/// Fetch one page of `range`. A full page continues from the last timestamp;
/// a short page marks the whole range covered, including stretches with no frames.
fn send_window_request(
    commands: &mut Commands,
    entity: Entity,
    msg_id: [u8; 2],
    range: Range<Timestamp>,
    limit: usize,
) {
    let range_end = range.end;
    // GetMsgs uses an inclusive end; WASM blocks are half-open.
    let query_end = if cfg!(target_family = "wasm") {
        Timestamp(range_end.0.saturating_sub(1))
    } else {
        range_end
    };
    commands.send_msg_req_reply(
        GetMsgs {
            msg_id,
            range: range.start..query_end,
            limit: Some(limit),
        },
        move |In(result): In<Result<MsgBatch, ErrorResponse>>,
              mut caches: Query<(
            &mut VideoFrameCache,
            Option<&crate::ui::video_overlay::VideoOverlays>,
        )>,
              time_source: StreamTimeSource,
              earliest: Res<impeller_wkt::EarliestTimestamp>,
              mut cmds: Commands| {
            let Ok((mut cache, overlays)) = caches.get_mut(entity) else {
                return true;
            };
            cache.backfill_in_flight = false;
            cache.backfill_started_at = None;
            let Ok(batch) = result else {
                return true;
            };
            let anchor = time_source.query_db_time(overlays);
            let next = apply_backfill_page(
                &mut cache,
                batch.data,
                range.start..range_end,
                limit,
                anchor,
            );
            cache.consider_keyframe_extend(anchor, earliest.0);
            if let Some(next) = next {
                cache.backfill_in_flight = true;
                cache.backfill_started_at = Some(Instant::now());
                send_window_request(&mut cmds, entity, msg_id, next, limit);
            }
            true
        },
    );
}

// ---------------------------------------------------------------------------
// GPU texture upload helper
// ---------------------------------------------------------------------------

/// Upload a decoded frame to the GPU, reusing the existing texture when
/// the resolution has not changed.
#[cfg(not(target_family = "wasm"))]
fn upload_frame(
    frame: Image,
    image_node: &mut bevy::prelude::Mut<'_, ImageNode>,
    images: &mut Assets<Image>,
) {
    let reused = if let Some(mut existing) = images.get_mut(&image_node.image) {
        if existing.width() == frame.width()
            && existing.height() == frame.height()
            && let Some(dst) = &mut existing.data
            && let Some(src) = &frame.data
        {
            dst.copy_from_slice(src);
            true
        } else {
            false
        }
    } else {
        false
    };
    if !reused {
        image_node.image = images.add(frame);
    }
}

fn copy_raw_frame_to_rgba(src: &[u8], dst: &mut [u8], format: RawPixelFormat) -> bool {
    match format {
        RawPixelFormat::Rgba8 if src.len() == dst.len() => {
            dst.copy_from_slice(src);
            true
        }
        RawPixelFormat::Gray8 if src.len().checked_mul(4) == Some(dst.len()) => {
            for (&gray, pixel) in src.iter().zip(dst.as_chunks_mut::<4>().0) {
                pixel.copy_from_slice(&[gray, gray, gray, 255]);
            }
            true
        }
        _ => false,
    }
}

#[cfg(target_family = "wasm")]
type PendingWebcodecs = (
    With<VideoDecoderHandle>,
    Without<webcodecs_video::bevy::VideoStream>,
);

/// Insert the library decoder beside a video tile. Spawn sites stay shared
/// with native; this runs once per entity on wasm.
#[cfg(target_family = "wasm")]
pub fn attach_webcodecs(
    mut commands: Commands,
    query: Query<(Entity, &VideoStream), PendingWebcodecs>,
) {
    for (entity, stream) in &query {
        if stream.render_local {
            continue;
        }
        commands
            .entity(entity)
            .insert(webcodecs_video::bevy::VideoStream::new());
    }
}

/// Whether the wasm feeder should start a seek this tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(any(target_family = "wasm", test))]
enum WasmSeekDecision {
    /// A seek is in flight and still inside [`SEEK_TIMEOUT_SECS`].
    Wait,
    /// Decode from the keyframe at or before the playhead.
    /// `stale` means the previous seek timed out or the decoder failed.
    Seek {
        stale: bool,
    },
    Idle,
}

/// Inputs for [`wasm_seek_decision`]. Timestamps are microseconds.
#[derive(Clone, Copy)]
#[cfg(any(target_family = "wasm", test))]
struct WasmSeekQuery {
    current_us: i64,
    decoder_cursor_us: Option<i64>,
    last_presented_us: Option<i64>,
    /// Seconds since the in-flight seek was sent. `None` when nothing is in flight.
    seek_age_secs: Option<f32>,
    seeking: bool,
    decoder_failed: bool,
    needs_keyframe: bool,
    /// Sample the playhead maps to: newest raw at or before it, or the first
    /// keyframe after it.
    wanted_us: Option<i64>,
    /// The wanted sample is pending in or ready from WebCodecs.
    wanted_buffered: bool,
    /// Sample the last seek was meant to show.
    seek_wanted_us: Option<i64>,
    /// Raw frames cover the playhead and this tick has not already fed one.
    can_seek: bool,
    /// The playhead is one media sample. A nearby picture is not that sample.
    exact_sample: bool,
}

/// Seek when the playhead maps to a sample the last seek was not for.
/// That record only holds while the presented frame is still at or before
/// the sample, so a rewind back to it seeks again. A seek older than
/// [`SEEK_TIMEOUT_SECS`] is re-issued for that same sample, which is the
/// live-edge case where the decoder never emits the target pts.
#[cfg(any(target_family = "wasm", test))]
fn wasm_seek_decision(query: &WasmSeekQuery) -> WasmSeekDecision {
    let decoder_near = query
        .decoder_cursor_us
        .is_some_and(|last| query.current_us.abs_diff(last) < DECODER_NEAR_THRESHOLD_US as u64);
    let can_feed_forward = query.decoder_cursor_us.is_some_and(|last| {
        query.current_us >= last && query.current_us - last < DECODER_NEAR_THRESHOLD_US
    });
    let at_playhead = if query.exact_sample {
        query
            .wanted_us
            .is_some_and(|wanted| query.last_presented_us == Some(wanted))
    } else {
        query
            .last_presented_us
            .is_some_and(|pts| query.current_us.abs_diff(pts) <= NO_DATA_THRESHOLD_US as u64)
    };
    let seek_stale = query.seeking
        && query
            .seek_age_secs
            .is_some_and(|age| age >= SEEK_TIMEOUT_SECS);
    // Once a later frame is on screen the recorded sample is behind us, and
    // rewinding to it has to seek. Nothing presented yet means the seek is
    // still in flight.
    let already_sought = query.wanted_us.is_some_and(|wanted| {
        query.seek_wanted_us == Some(wanted)
            && query
                .last_presented_us
                .is_none_or(|presented| presented <= wanted)
    });
    let wanted_buffered = query.exact_sample
        && query.wanted_buffered
        && !query.needs_keyframe
        && query.wanted_us.is_some_and(|wanted| {
            query
                .last_presented_us
                .is_none_or(|presented| presented < wanted)
        });

    let wants_seek = query.can_seek
        && (query.decoder_failed
            || (!at_playhead
                && (seek_stale
                    || (!wanted_buffered
                        && !already_sought
                        && (query.needs_keyframe || !can_feed_forward || !decoder_near)))));
    if !wants_seek {
        return WasmSeekDecision::Idle;
    }
    if query.seeking && !seek_stale && !query.decoder_failed {
        return WasmSeekDecision::Wait;
    }
    WasmSeekDecision::Seek {
        stale: seek_stale || query.decoder_failed,
    }
}

/// Samples to submit, and the sample that should appear.
///
/// A following sample is included when one exists, so the decoder releases
/// the target. The target stays the selected sample when the clip ends there.
#[cfg(any(target_family = "wasm", test))]
fn seek_submission(
    mut frames: Vec<(Timestamp, Vec<u8>)>,
    following: Option<(Timestamp, Vec<u8>)>,
) -> Option<(Vec<(Timestamp, Vec<u8>)>, Timestamp)> {
    let target = frames.last().map(|(timestamp, _)| *timestamp)?;
    if let Some(following) = following {
        frames.push(following);
    }
    Some((frames, target))
}

/// Feed the wasm decoder from the raw Annex-B cache and keep the playhead in sync.
#[cfg(target_family = "wasm")]
fn drive_webcodecs(
    current_ts: Timestamp,
    playing: bool,
    exact_sample: bool,
    cache: &mut VideoFrameCache,
    wc: &mut webcodecs_video::bevy::VideoStream,
    duration_us: impl Fn(i64) -> Option<i64>,
) {
    wc.set_time(current_ts.0);
    wc.set_playing(playing);

    let decoder_seeking = wc.is_seeking();
    cache.seeking = decoder_seeking;
    let seek_age_secs = cache.seek_sent_at.map(|sent| sent.elapsed().as_secs_f32());
    let seek_timed_out =
        decoder_seeking && seek_age_secs.is_some_and(|age| age >= SEEK_TIMEOUT_SECS);
    if !decoder_seeking {
        // Seek finished (or never started). `decoder_cursor_ts` already points
        // at the last sample submitted, so sequential feeding resumes after
        // it. Also drops a timestamp left behind by a seek we abandoned.
        cache.seek_sent_at = None;
    } else if seek_timed_out {
        // The target pts never arrived. Drop the cache-side flag so
        // sequential feeding can resume if the decoder leaves the seek on
        // its own. This tick still re-seeks from the keyframe.
        cache.seeking = false;
    }

    let can_feed_forward = cache.decoder_cursor_ts.is_some_and(|last| {
        current_ts.0 >= last.0 && (current_ts.0 - last.0) < DECODER_NEAR_THRESHOLD_US
    });
    let has_raw = cache.has_video_at(current_ts);

    let mut fed = false;
    // `decoder_seeking` rather than `cache.seeking`: a timed-out seek clears
    // the cache flag above, but the decoder is still inside that seek.
    if can_feed_forward && !decoder_seeking && !wc.needs_keyframe() {
        // A UI slower than the stream falls behind feeding frame by frame. An
        // IDR resets the decoder's references, so skip to the newest keyframe
        // once the backlog is longer than the no-data threshold.
        if let Some(last) = cache.decoder_cursor_ts
            && current_ts.0 - last.0 > NO_DATA_THRESHOLD_US
            && let Some(kf) = cache.nearest_keyframe_before(current_ts)
            && kf > last
            && let Some((&prev, _)) = cache.raw_frames.range(..kf).next_back()
        {
            cache.decoder_cursor_ts = Some(prev);
        }
        for _ in 0..MAX_SEQUENTIAL_PER_TICK {
            let Some(last) = cache.decoder_cursor_ts else {
                break;
            };
            let Some((ts, data)) = cache.next_raw_frame_after(last) else {
                break;
            };
            if ts.0 > current_ts.0 + DECODER_NEAR_THRESHOLD_US {
                break;
            }
            let data = data.to_vec();
            let duration = duration_us(ts.0).map(|duration| duration as f64);
            if !wc.push_with_duration(ts.0, &data, duration) {
                break;
            }
            cache.decoder_cursor_ts = Some(ts);
            fed = true;
        }
    }

    // The native path can step backward inside `decoder_near` from its RGBA
    // cache. Wasm only has the texture, so a playhead that maps to a
    // different sample seeks. The same sample is not sought again: a
    // live-edge flush sets `needs_keyframe` while the playhead sits ahead of
    // that sample.
    let wanted = cache
        .raw_frames
        .range(..=current_ts)
        .next_back()
        .map(|(ts, _)| *ts)
        .or_else(|| cache.first_keyframe_after(current_ts));
    let decision = wasm_seek_decision(&WasmSeekQuery {
        current_us: current_ts.0,
        decoder_cursor_us: cache.decoder_cursor_ts.map(|ts| ts.0),
        last_presented_us: wc.last_presented,
        seek_age_secs,
        seeking: decoder_seeking,
        decoder_failed: wc.has_decoder_error(),
        needs_keyframe: wc.needs_keyframe(),
        wanted_us: wanted.map(|ts| ts.0),
        wanted_buffered: wanted.is_some_and(|wanted| wc.has_buffered_pts(wanted.0)),
        seek_wanted_us: cache.seek_wanted_ts.map(|ts| ts.0),
        can_seek: has_raw && !fed,
        exact_sample,
    });
    let WasmSeekDecision::Seek { stale } = decision else {
        return;
    };
    // The samples below already start at the keyframe. Move `decoder_cursor_ts`
    // there too, so a bail-out (no samples yet) does not look sequential and
    // swallow the next timeout.
    if stale && let Some(kf) = cache.nearest_keyframe_before(current_ts) {
        cache.decoder_cursor_ts = Some(kf);
    }

    let Some(kf) = cache
        .nearest_keyframe_before(current_ts)
        .or_else(|| cache.first_keyframe_after(current_ts))
    else {
        return;
    };
    // The decoder discards everything before the target and completes only on
    // an exact match, so the target has to be a real sample, not the playhead.
    let frames = cache.get_raw_sequence(kf, current_ts.max(kf));
    let selected = frames.last().map(|(ts, _)| *ts);
    let following = selected.and_then(|selected| {
        cache
            .next_raw_frame_after(selected)
            .map(|(ts, data)| (ts, data.to_vec()))
    });
    // Decoders hold the last submitted picture until the next one arrives
    // (Safari always, Chrome for some streams), so submit one sample past the
    // target when it exists. The selected sample stays the target either way;
    // with nothing after it, the decoder is flushed.
    let Some((frames, target)) = seek_submission(frames, following) else {
        return;
    };
    let last_submitted = frames[frames.len() - 1].0;
    let tail_duration = duration_us(last_submitted.0).map(|duration| duration as f64);
    let samples = frames.into_iter().map(|(ts, data)| (ts.0, data)).collect();
    wc.seek_through(samples, target.0, tail_duration);
    // `reset` can fail. Leave the recorded sample alone so the next tick retries.
    if !wc.is_seeking() {
        return;
    }
    if let Some(wanted) = wanted {
        cache.seek_wanted_ts = Some(wanted);
    }
    cache.seeking = true;
    cache.decoder_cursor_ts = Some(last_submitted);
    cache.seek_sent_at = Some(Instant::now());
}

// ---------------------------------------------------------------------------
// Widget implementation — cache-first playback
// ---------------------------------------------------------------------------

fn resolve_asset_query_db_time(db_time: Timestamp, raw_capture_ts: Option<Timestamp>) -> Timestamp {
    raw_capture_ts.unwrap_or(db_time)
}

fn resolve_overlay_time(
    render_local: bool,
    has_video: bool,
    last_displayed_ts: Option<Timestamp>,
    current_ts: Timestamp,
    db_time: Timestamp,
    has_capture_time: bool,
    fallback_db_ts: Option<Timestamp>,
) -> Option<Timestamp> {
    if render_local || !has_video {
        return Some(db_time);
    }
    match last_displayed_ts {
        Some(disp_ts) if disp_ts != current_ts => {
            if has_capture_time {
                None
            } else {
                fallback_db_ts
            }
        }
        Some(_) => Some(db_time),
        None => None,
    }
}

impl super::widgets::WidgetSystem for VideoStreamWidget<'_, '_> {
    type Args = VideoStreamWidgetArgs;
    type Output = ();

    fn ui_system(
        world: &mut World,
        state: &mut bevy::ecs::system::SystemState<Self>,
        ui: &mut egui::Ui,
        VideoStreamWidgetArgs { entity, window }: Self::Args,
    ) -> Self::Output {
        let mut state = state.params_mut(world);

        let Ok(WidgetQueryItem {
            mut stream,
            decoder,
            mut cache,
            #[cfg(target_family = "wasm")]
            mut asset,
            #[cfg(not(target_family = "wasm"))]
            asset,
            mut overlays,
            mut image_node,
            mut ui_node,
            #[cfg(target_family = "wasm")]
            mut wc,
        }) = state.query.get_mut(entity)
        else {
            return;
        };

        let db_time = state.current_time.0;
        let samples = SampleSource {
            entity_map: &state.entity_map,
            values: &state.component_values,
            cache: &state.telemetry,
        };
        let raw_capture_ts = overlays
            .as_ref()
            .and_then(|overlays| overlays.capture_time(samples, db_time));
        let query_db_time = resolve_asset_query_db_time(db_time, raw_capture_ts);
        let captured_ts = raw_capture_ts
            .filter(|_| asset.is_none())
            .map(|captured| cache.frame_captured_at(captured));
        let current_ts = {
            #[cfg(target_family = "wasm")]
            {
                match asset.as_deref_mut() {
                    Some(asset) if asset.is_ready() => asset.playback_media(
                        &state.telemetry,
                        query_db_time,
                        state.paused.0,
                        state.speed.0,
                    ),
                    _ => captured_ts.unwrap_or(db_time),
                }
            }
            #[cfg(not(target_family = "wasm"))]
            {
                match asset.as_ref() {
                    Some(asset) if asset.is_ready() => asset
                        .media_timestamp(&state.telemetry, query_db_time)
                        .unwrap_or(Timestamp(i64::MIN)),
                    _ => captured_ts.unwrap_or(db_time),
                }
            }
        };
        if stream.render_local
            && let Some(handle) = state
                .local_sensor_images
                .as_ref()
                .and_then(|images| images.0.get(&stream.msg_name))
        {
            image_node.image = handle.clone();
            stream.state = StreamState::Active;
        }

        // ---------------------------------------------------------------
        // State machine
        // ---------------------------------------------------------------
        if !stream.render_local {
            match &mut stream.state {
                StreamState::WaitingToConnect { .. } => {
                    // Connection + drain handled by `connect_streams` system.
                }
                StreamState::Active => {
                    if let Some((w, h, format)) = stream.raw_dims {
                        if let Some((found_ts, data)) =
                            cache.raw_frames.range(..=current_ts).next_back()
                        {
                            let found_ts = *found_ts;
                            if cache.last_displayed_ts != Some(found_ts) {
                                let expected = w as usize * h as usize * format.bytes_per_pixel();
                                if data.len() == expected {
                                    let data = Arc::clone(data);
                                    let mut wrote_direct = false;
                                    if let Some(mut existing) =
                                        state.images.get_mut(&image_node.image)
                                        && existing.width() == w
                                        && existing.height() == h
                                        && let Some(dst) = &mut existing.data
                                    {
                                        wrote_direct = copy_raw_frame_to_rgba(&data, dst, format);
                                    }
                                    if !wrote_direct {
                                        let mut rgba = vec![0; w as usize * h as usize * 4];
                                        let copied =
                                            copy_raw_frame_to_rgba(&data, &mut rgba, format);
                                        debug_assert!(copied);
                                        let img = Image::new(
                                        Extent3d {
                                            width: w,
                                            height: h,
                                            depth_or_array_layers: 1,
                                        },
                                        TextureDimension::D2,
                                        rgba,
                                        bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
                                        RenderAssetUsages::MAIN_WORLD
                                            | RenderAssetUsages::RENDER_WORLD,
                                    );
                                        image_node.image = state.images.add(img);
                                    }
                                    if stream.size == Vec2::ZERO {
                                        stream.size = Vec2::new(w as f32, h as f32);
                                    }
                                    cache.last_displayed_ts = Some(found_ts);
                                }
                            }
                        }
                    } else {
                        #[cfg(not(target_family = "wasm"))]
                        {
                            // H.264 decoded video: existing decode pipeline.
                            let seek_done = decoder.drain_into_cache(&mut cache);
                            if seek_done {
                                cache.seeking = false;
                            }

                            if let Some((ts, img)) = cache.decoded_at_or_before(current_ts)
                                && (current_ts.0.abs_diff(ts.0) <= NO_DATA_THRESHOLD_US as u64
                                    || (current_ts.0 >= ts.0
                                        && current_ts.0 - ts.0 <= LIVE_HOLD_THRESHOLD_US))
                            {
                                stream.current_frame = Some(img.clone());
                                cache.last_displayed_ts = Some(ts);
                            } else if let Some((ts, img)) = cache.decoded_at_or_after(current_ts)
                                && ts.0.abs_diff(current_ts.0) <= NO_DATA_THRESHOLD_US as u64
                            {
                                stream.current_frame = Some(img.clone());
                                cache.last_displayed_ts = Some(ts);
                            }

                            let decoder_near = if let Some(last) = cache.decoder_cursor_ts {
                                current_ts.0.abs_diff(last.0) < DECODER_NEAR_THRESHOLD_US as u64
                            } else {
                                false
                            };

                            let can_feed_forward = if let Some(last) = cache.decoder_cursor_ts {
                                current_ts.0 >= last.0
                                    && (current_ts.0 - last.0) < DECODER_NEAR_THRESHOLD_US
                            } else {
                                false
                            };

                            let has_raw = cache.has_video_at(current_ts);

                            if can_feed_forward && !cache.seeking {
                                for _ in 0..MAX_SEQUENTIAL_PER_TICK {
                                    let Some(cursor) = cache.decoder_cursor_ts else {
                                        break;
                                    };
                                    if cursor >= current_ts {
                                        break;
                                    }
                                    let Some((ts, data)) = cache.next_raw_frame_after(cursor)
                                    else {
                                        break;
                                    };
                                    if ts.0 > current_ts.0 + DECODER_NEAR_THRESHOLD_US {
                                        break;
                                    }
                                    if !decoder.process_frame(ts, data) {
                                        break;
                                    }
                                    cache.decoder_cursor_ts = Some(ts);
                                }
                            } else if !decoder_near && has_raw {
                                let (seek_start, seek_end) = if let Some(kf) =
                                    cache.nearest_keyframe_before(current_ts)
                                {
                                    (kf, current_ts)
                                } else if let Some(kf) = cache.first_keyframe_after(current_ts) {
                                    let end = cache
                                        .raw_frames
                                        .range(kf..)
                                        .nth(1)
                                        .map(|(t, _)| *t)
                                        .unwrap_or(kf);
                                    (kf, end)
                                } else {
                                    (current_ts, current_ts)
                                };

                                let frames = cache.get_raw_sequence(seek_start, seek_end);
                                if let Some(&(last_submitted, _)) = frames.last() {
                                    cache.seek_generation += 1;
                                    if decoder.send_seek_batch(frames, cache.seek_generation) {
                                        cache.seeking = true;
                                        cache.decoder_cursor_ts = Some(last_submitted);
                                    }
                                }
                            } else if current_ts.0 == i64::MIN
                                && cache.decoder_cursor_ts.is_none()
                                && !cache.seeking
                                && let Some((&first_ts, _)) = cache.raw_frames.first_key_value()
                                && cache.nearest_keyframe_before(first_ts) == Some(first_ts)
                            {
                                // Pre-decode opening keyframe so frame 0 renders on its first tick.
                                let frames = cache.get_raw_sequence(first_ts, first_ts);
                                if !frames.is_empty() {
                                    cache.seek_generation += 1;
                                    if decoder.send_seek_batch(frames, cache.seek_generation) {
                                        cache.seeking = true;
                                        cache.decoder_cursor_ts = Some(first_ts);
                                    }
                                }
                            }
                        }
                        #[cfg(target_family = "wasm")]
                        {
                            if let Some(wc) = wc.as_deref_mut() {
                                let exact_sample =
                                    asset.as_deref().is_some_and(|asset| asset.is_ready());
                                let duration_of = |pts: i64| {
                                    asset
                                        .as_deref()
                                        .and_then(|asset| asset.sample_duration_us(pts))
                                };
                                drive_webcodecs(
                                    current_ts,
                                    !state.paused.0,
                                    exact_sample,
                                    &mut cache,
                                    wc,
                                    duration_of,
                                );
                                cache.last_displayed_ts = wc.last_presented.map(Timestamp);
                            }
                        }
                    }
                }
                StreamState::Error(_) => {}
            }
        }
        // ---------------------------------------------------------------
        // Layout
        // ---------------------------------------------------------------
        let max_rect = ui.max_rect();

        // Guard: only lay out when the window still has an egui context.
        // bevy_egui 0.40 removed `EguiContextSettings::scale_factor` (zoom is
        // handled via egui's native pixels-per-point now); egui points map
        // 1:1 onto Bevy UI logical pixels.
        if state.window_settings.get(window).is_err() {
            return;
        };

        let viewport_pos = max_rect.left_top().to_vec2();
        let viewport_size = max_rect.size();

        // The wasm decoder's texture is render-world only, so it is absent
        // from `Assets<Image>`; fall back to the stream's reported size.
        let frame_size = state
            .images
            .get(&image_node.image)
            .filter(|image| image.width() > 1 || image.height() > 1)
            .map(|image| Vec2::new(image.width() as f32, image.height() as f32))
            .or_else(|| (stream.size != Vec2::ZERO).then_some(stream.size))
            .or_else(|| {
                overlays
                    .as_ref()
                    .and_then(|overlays| overlays.nominal_size())
            });
        let (width, height) = if let Some(frame_size) = frame_size {
            let aspect_ratio = frame_size.y / frame_size.x;
            let height = viewport_size.x * aspect_ratio;
            if height > viewport_size.y {
                let width = viewport_size.y / aspect_ratio;
                (width, viewport_size.y)
            } else {
                (viewport_size.x, height)
            }
        } else {
            (viewport_size.x, viewport_size.y)
        };

        let x_offset = (viewport_size.x - width) / 2.0;
        let y_offset = (viewport_size.y - height) / 2.0;
        ui_node.left = Val::Px(viewport_pos.x + x_offset);
        ui_node.top = Val::Px(viewport_pos.y + y_offset);
        ui_node.width = Val::Px(width);
        ui_node.height = Val::Px(height);
        ui_node.max_width = Val::Px(viewport_size.x);
        ui_node.max_height = Val::Px(viewport_size.y);

        // ---------------------------------------------------------------
        // Rendering
        // ---------------------------------------------------------------
        match &stream.state {
            StreamState::WaitingToConnect { frames_waited } => {
                decoder
                    .width
                    .store(width as usize, atomic::Ordering::Relaxed);
                ui.centered_and_justified(|ui| {
                    let progress =
                        (*frames_waited as f32 / FRAMES_BEFORE_CONNECT as f32 * 100.0) as u32;
                    ui.label(format!("Initializing video stream... {}%", progress));
                });
            }
            StreamState::Active => {
                decoder
                    .width
                    .store(width as usize, atomic::Ordering::Relaxed);

                // Native copies a decoded RGBA image into the tile. Wasm points the
                // tile at the decoder's persistent GPU texture.
                #[cfg(not(target_family = "wasm"))]
                if let Some(frame) = stream.current_frame.take() {
                    if let Some(size) = cache.source_size {
                        stream.size = Vec2::new(size.x as f32, size.y as f32);
                    }
                    upload_frame(frame, &mut image_node, &mut state.images);
                }
                #[cfg(target_family = "wasm")]
                if !stream.render_local
                    && stream.raw_dims.is_none()
                    && let Some(wc) = wc.as_ref()
                    && let Some(handle) = wc.image.as_ref()
                {
                    if stream.size == Vec2::ZERO
                        && let Some((w, h)) = wc.size
                    {
                        stream.size = Vec2::new(w as f32, h as f32);
                    }
                    if image_node.image != *handle {
                        image_node.image = handle.clone();
                    }
                }

                let image_rect = egui::Rect::from_min_size(
                    egui::pos2(viewport_pos.x + x_offset, viewport_pos.y + y_offset),
                    Vec2::new(width, height),
                );
                let has_video = stream.render_local || cache.has_video_at(current_ts);
                // Overlay coordinates are source pixels, or the declared size's.
                let overlays = overlays.as_mut().filter(|overlays| !overlays.is_empty());
                let overlays = overlays.and_then(|overlays| {
                    let source = (stream.size != Vec2::ZERO).then_some(stream.size);
                    let space = overlays.nominal_size().or(source).or(frame_size)?;
                    Some((overlays, space))
                });

                // "No video at this time" overlay when there is no raw data
                // near the current playback position.
                if !has_video {
                    ui.painter()
                        .rect_filled(max_rect, 0, Color32::BLACK.opacity(0.85));
                    if overlays.is_none() {
                        ui.put(
                            egui::Rect::from_center_size(
                                max_rect.center_top() + egui::vec2(0., 64.0),
                                egui::vec2(max_rect.width(), 20.0),
                            ),
                            egui::Label::new(
                                egui::RichText::new("No video at this time")
                                    .size(16.0)
                                    .color(get_scheme().highlight),
                            ),
                        );
                    }
                }

                if let Some((overlays, src_size)) = overlays {
                    // Pin overlays to the actually displayed video frame when the decoder lags;
                    // suppress overlays while an out-of-range seek keyframe is temporarily shown.
                    let fallback_db_ts =
                        cache
                            .last_displayed_ts
                            .and_then(|disp_ts| match asset.as_ref() {
                                Some(asset) if asset.is_ready() => {
                                    asset.db_timestamp_for_media(&state.telemetry, disp_ts, db_time)
                                }
                                None => Some(disp_ts),
                                _ => None,
                            });
                    let overlay_time = resolve_overlay_time(
                        stream.render_local,
                        has_video,
                        cache.last_displayed_ts,
                        current_ts,
                        db_time,
                        raw_capture_ts.is_some(),
                        fallback_db_ts,
                    );
                    if let Some(overlay_time) = overlay_time {
                        crate::ui::video_overlay::paint_video_overlays(
                            ui.painter(),
                            image_rect,
                            src_size,
                            overlays,
                            samples,
                            overlay_time,
                            has_video,
                        );
                    }
                }

                if let Some(config) = state
                    .sensor_camera_configs
                    .as_ref()
                    .and_then(|configs| {
                        configs
                            .0
                            .iter()
                            .find(|config| config.camera_name == stream.msg_name)
                    })
                    // Gated on create_frustum like the 3D marker, so deleting the
                    // frustum cannot strand a bar the inspector no longer exposes.
                    .filter(|config| {
                        config.create_frustum
                            && config.frustums_up_marker_overlay
                            && config.frustums_up_marker != FrustumUpMarker::None
                    })
                {
                    paint_up_marker(
                        ui.painter(),
                        image_rect,
                        config.frustums_up_marker,
                        config.frustums_color.into_color32(),
                        frustum_up_marker_color(config.frustums_color).into_color32(),
                    );
                }
            }
            StreamState::Error(error) => {
                ui.centered_and_justified(|ui| {
                    ui.colored_label(get_scheme().error, format!("Error: {}", error));
                });
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Eager connection system — runs for ALL video streams, even hidden ones
// ---------------------------------------------------------------------------

#[derive(SystemParam)]
pub struct StreamClock<'w, 's> {
    time_source: StreamTimeSource<'w, 's>,
    earliest: Res<'w, impeller_wkt::EarliestTimestamp>,
    paused: Res<'w, super::Paused>,
    speed: Res<'w, super::timeline::PlaybackSpeed>,
}

#[derive(QueryData)]
#[query_data(mutable)]
pub struct ConnectStreamQuery {
    entity: Entity,
    stream: &'static mut VideoStream,
    decoder: &'static VideoDecoderHandle,
    cache: &'static mut VideoFrameCache,
    asset: Option<&'static mut crate::ui::video_asset::VideoAsset>,
    overlays: Option<&'static crate::ui::video_overlay::VideoOverlays>,
}

/// Bevy system that transitions every `VideoStream` from `WaitingToConnect`
/// to `Active` after the startup delay, regardless of whether the panel is
/// currently visible.  This ensures the raw-frame cache starts filling
/// immediately for all streams.
pub fn connect_streams(
    mut query: Query<ConnectStreamQuery>,
    mut commands: Commands,
    last_updated: Res<impeller_wkt::LastUpdated>,
    limits: Res<impeller_bevy::PlaybackCacheLimits>,
    clock: StreamClock,
    sensor_configs: Option<Res<SensorCameraConfigs>>,
) {
    let count = query.iter().count().max(1);
    for ConnectStreamQueryItem {
        entity,
        mut stream,
        decoder,
        mut cache,
        mut asset,
        overlays,
    } in &mut query
    {
        if stream.render_local
            || sensor_configs.as_ref().is_some_and(|configs| {
                configs
                    .0
                    .iter()
                    .any(|c| c.camera_name == stream.msg_name && c.render_local)
            })
        {
            stream.render_local = true;
            continue;
        }
        if cfg!(target_family = "wasm") {
            cache.max_raw_bytes = limits.video_bytes / count;
            cache.max_decoded_bytes = limits.decoded_bytes / count;
        }
        let query_db_time = clock.time_source.query_db_time(overlays);
        if let Some(asset) = asset.as_mut() {
            asset.drive(
                &mut cache,
                query_db_time,
                clock.paused.0,
                clock.speed.0,
                &clock.time_source.telemetry,
            );
            #[cfg(target_family = "wasm")]
            {
                let pivot = asset.eviction_pivot(query_db_time).unwrap_or(query_db_time);
                cache.eviction_pivot = Some(pivot);
                cache.evict_raw_if_needed(pivot);
                cache.evict_if_needed();
            }
            if let Some(message) = asset.failure() {
                stream.state = StreamState::Error(message.to_string());
                continue;
            }
            if asset.is_ready() {
                if matches!(stream.state, StreamState::WaitingToConnect { .. }) {
                    stream.state = StreamState::Active;
                }
                if decoder.drain_into_cache(&mut cache) {
                    cache.seeking = false;
                }
            }
            continue;
        }
        #[cfg(target_family = "wasm")]
        {
            cache.eviction_pivot = Some(query_db_time);
            cache.evict_raw_if_needed(query_db_time);
            cache.evict_if_needed();
        }
        match &mut stream.state {
            StreamState::WaitingToConnect { frames_waited } => {
                *frames_waited += 1;
                if *frames_waited >= FRAMES_BEFORE_CONNECT {
                    let msg_id = stream.msg_id;
                    bevy::log::debug!(
                        "video stream connected: msg_name={}, raw_dims={:?}",
                        stream.msg_name,
                        stream.raw_dims
                    );
                    send_stream_request(&mut commands, entity, msg_id);
                    stream.state = StreamState::Active;
                }
            }
            StreamState::Active => {
                let seek_done = decoder.drain_into_cache(&mut cache);
                if seek_done {
                    cache.seeking = false;
                }

                if cache.backfill_in_flight
                    && let Some(started) = cache.backfill_started_at
                    && started.elapsed().as_secs_f32() >= BACKFILL_TIMEOUT_SECS
                {
                    bevy::log::warn!(
                        "backfill_in_flight stuck for {BACKFILL_TIMEOUT_SECS}s, resetting"
                    );
                    cache.backfill_in_flight = false;
                    cache.backfill_started_at = None;
                }

                if let Some(last) = cache.last_stream_activity
                    && last.elapsed().as_secs_f32() > STREAM_RECOVERY_TIMEOUT_SECS
                {
                    send_stream_request(&mut commands, entity, stream.msg_id);
                    cache.last_stream_activity = None;
                }

                if !cache.backfill_in_flight {
                    request_playhead_window(
                        &mut commands,
                        entity,
                        &stream,
                        &mut cache,
                        (query_db_time, clock.earliest.0, last_updated.0),
                        sensor_configs.as_deref(),
                    );
                }
            }
            StreamState::Error(_) => {}
        }
    }
}

fn request_playhead_window(
    commands: &mut Commands,
    entity: Entity,
    stream: &VideoStream,
    cache: &mut VideoFrameCache,
    (playhead, earliest, last_updated): (Timestamp, Timestamp, Timestamp),
    sensor_configs: Option<&SensorCameraConfigs>,
) {
    let frame_bytes = stream_frame_bytes(stream.raw_dims, cache.is_h264);
    let fps = stream_fps(sensor_configs, &stream.msg_name);
    let ahead_us = fetch_window_us(frame_bytes, fps, Some(cache.max_raw_bytes));
    let behind_us = if cache.is_h264 {
        ahead_us.saturating_mul(1 + i64::from(cache.keyframe_extend_steps))
    } else {
        ahead_us
    };
    let Some(want) = clamped_fetch_window(playhead, behind_us, ahead_us, earliest, last_updated)
    else {
        return;
    };
    let Some(gap) = cache.first_uncovered(&want) else {
        return;
    };
    #[cfg(target_family = "wasm")]
    let gap = {
        let start = impeller_bevy::block_start(gap.start.0);
        Timestamp(start)..Timestamp(start.saturating_add(1_000_000))
    };
    let limit = backfill_frame_limit(stream.raw_dims, cache.is_h264);
    cache.backfill_in_flight = true;
    cache.backfill_started_at = Some(Instant::now());
    send_window_request(commands, entity, stream.msg_id, gap, limit);
}

// ---------------------------------------------------------------------------
// Visibility system
// ---------------------------------------------------------------------------

pub fn set_visibility(mut query: Query<(&mut Node, &IsTileVisible)>) {
    for (mut ui_node, is_visible) in &mut query {
        if is_visible.0 {
            ui_node.display = Display::Flex;
        } else {
            ui_node.display = Display::None;
        }
    }
}

pub(crate) fn invalidate_sensor_frames_if_loaded_skybox_differs(
    loaded_skybox: Option<&str>,
    config: &impeller_wkt::DbConfig,
    caches: &mut Query<&mut VideoFrameCache>,
) {
    if loaded_skybox == config.skybox_active() {
        return;
    }
    clear_sensor_raw_frame_caches(caches);
}

pub(crate) fn invalidate_sensor_frames_on_db_skybox_change(
    config: Res<impeller_wkt::DbConfig>,
    #[cfg(not(target_family = "wasm"))] skybox_ui: Option<
        Res<bevy_ai_skybox::prelude::SkyboxGenerationUi>,
    >,
    #[cfg(not(target_family = "wasm"))] mut locally_pushed: ResMut<
        crate::skybox_generation::LocallyPushedSkyboxActive,
    >,
    mut last_active: Local<Option<String>>,
    mut caches: Query<&mut VideoFrameCache>,
) {
    let active = config.skybox_active().map(str::to_string);
    if *last_active == active {
        return;
    }
    #[cfg(not(target_family = "wasm"))]
    {
        if locally_pushed.consume_matching(active.as_deref()) {
            *last_active = active;
            return;
        }
        if let (Some(active), Some(skybox_ui)) = (active.as_deref(), skybox_ui.as_deref())
            && skybox_ui.is_busy()
            && skybox_ui.target_name.as_deref() == Some(active)
        {
            *last_active = Some(active.to_string());
            return;
        }
    }
    *last_active = active;
    clear_sensor_raw_frame_caches(&mut caches);
}

fn clear_sensor_raw_frame_caches(caches: &mut Query<&mut VideoFrameCache>) {
    for mut cache in caches {
        if cache.is_h264 {
            continue;
        }
        let displayed = cache
            .last_displayed_ts
            .and_then(|timestamp| cache.raw_frames.get(&timestamp).cloned());
        let keep = cache.last_displayed_ts.zip(displayed);
        cache.clear_raw_keeping(keep);
        if cache.raw_frames.is_empty() {
            cache.last_displayed_ts = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decoded_budget_counts_pixels_instead_of_frames() {
        let mut cache = VideoFrameCache {
            max_decoded_bytes: 20,
            eviction_pivot: Some(Timestamp(0)),
            ..Default::default()
        };
        let image = |width| {
            Image::new_fill(
                Extent3d {
                    width,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                TextureDimension::D2,
                &[0, 0, 0, 255],
                bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
                RenderAssetUsages::default(),
            )
        };
        cache.decoded_frames.insert(Timestamp(0), image(1));
        cache.decoded_frames.insert(Timestamp(1_000_000), image(4));
        cache.decoded_frames.insert(Timestamp(60_000_000), image(2));
        cache.evict_if_needed();
        assert_eq!(cache.decoded_frames.len(), 2);
        assert!(!cache.decoded_frames.contains_key(&Timestamp(60_000_000)));
        cache.max_decoded_bytes = 4;
        cache.evict_if_needed();
        assert_eq!(cache.decoded_frames.len(), 1);
        assert!(cache.decoded_frames.contains_key(&Timestamp(0)));
    }

    #[test]
    fn gray8_expands_to_opaque_rgba() {
        let mut rgba = [0; 8];
        assert!(copy_raw_frame_to_rgba(
            &[16, 235],
            &mut rgba,
            RawPixelFormat::Gray8
        ));
        assert_eq!(rgba, [16, 16, 16, 255, 235, 235, 235, 255]);
    }

    #[test]
    fn gray8_backfill_uses_one_byte_per_pixel() {
        let gray = backfill_frame_limit(Some((640, 512, RawPixelFormat::Gray8)), false);
        let rgba = backfill_frame_limit(Some((640, 512, RawPixelFormat::Rgba8)), false);
        assert_eq!(gray, rgba * 4);
    }

    #[test]
    fn live_hold_keeps_video_when_playhead_is_ahead() {
        let mut cache = VideoFrameCache::default();
        cache.insert_raw(
            Timestamp(1_000_000),
            vec![0, 0, 0, 1, 0x65],
            Timestamp(1_000_000),
        );
        assert!(cache.has_video_at(Timestamp(1_000_000)));
        assert!(cache.has_video_at(Timestamp(2_500_000)));
        assert!(!cache.has_video_at(Timestamp(4_000_000)));
        assert!(!cache.has_video_at(Timestamp(0)));
        assert!(!cache.has_video_at(Timestamp(i64::MIN)));
    }

    #[test]
    fn raw_bytes_track_insert_replace_and_clear() {
        let mut cache = VideoFrameCache::for_raw();
        cache.max_raw_bytes = 1_000;
        let anchor = Timestamp(1);
        cache.insert_raw(Timestamp(1), vec![0; 4], anchor);
        cache.insert_raw(Timestamp(1), vec![0; 7], anchor);
        assert_eq!(cache.raw_bytes, 7);
        assert_eq!(cache.raw_frames.len(), 1);

        cache.insert_raw(Timestamp(2), vec![0; 3], anchor);
        assert_eq!(cache.raw_bytes, 10);
        let kept = cache.raw_frames.get(&Timestamp(1)).unwrap().clone();
        cache.clear_raw_keeping(Some((Timestamp(1), kept)));
        assert_eq!(cache.raw_bytes, 7);
        assert_eq!(cache.raw_frames.len(), 1);
        assert_eq!(cache.coverage.len(), 1);
    }

    #[test]
    fn eviction_drops_the_end_farthest_from_the_anchor() {
        let mut cache = VideoFrameCache::for_raw();
        cache.max_raw_bytes = 10;
        cache.insert_raw(Timestamp(1_000), vec![0; 6], Timestamp(1_000));
        cache.insert_raw(Timestamp(2_000), vec![0; 6], Timestamp(1_000));
        assert!(cache.raw_frames.contains_key(&Timestamp(1_000)));
        assert!(!cache.raw_frames.contains_key(&Timestamp(2_000)));
        assert_eq!(cache.raw_bytes, 6);
        assert!(
            cache
                .first_uncovered(&(Timestamp(1_500)..Timestamp(2_500)))
                .is_some()
        );
        assert!(
            cache
                .first_uncovered(&(Timestamp(1_000)..Timestamp(1_001)))
                .is_none()
        );

        let mut cache = VideoFrameCache::for_raw();
        cache.max_raw_bytes = 10;
        cache.insert_raw(Timestamp(1_000), vec![0; 6], Timestamp(2_000));
        cache.insert_raw(Timestamp(2_000), vec![0; 6], Timestamp(2_000));
        assert!(!cache.raw_frames.contains_key(&Timestamp(1_000)));
        assert!(cache.raw_frames.contains_key(&Timestamp(2_000)));
    }

    #[test]
    fn evicting_a_tail_frame_reopens_coverage_to_the_previous_frame() {
        let mut cache = VideoFrameCache::for_raw();
        cache.max_raw_bytes = 10;
        cache.store_raw(Timestamp(1_000), vec![0; 6]);
        cache.store_raw(Timestamp(2_000), vec![0; 6]);
        cache.note_covered(Timestamp(0)..Timestamp(3_000));
        cache.evict_raw_if_needed(Timestamp(1_000));
        assert!(cache.raw_frames.contains_key(&Timestamp(1_000)));
        assert!(!cache.raw_frames.contains_key(&Timestamp(2_000)));
        let gap = cache
            .first_uncovered(&(Timestamp(0)..Timestamp(3_000)))
            .expect("dropped tail is fetched again");
        assert_eq!(gap.start.0, 1_001);
        assert_eq!(gap.end.0, 3_000);
    }

    #[test]
    fn evicting_the_only_raw_frame_clears_earlier_coverage() {
        let mut cache = VideoFrameCache::for_raw();
        cache.max_raw_bytes = 4;
        cache.store_raw(Timestamp(1_000), vec![0; 8]);
        cache.note_covered(Timestamp(0)..Timestamp(2_000));
        cache.evict_raw_frames(Timestamp(1_000), true);
        assert!(cache.raw_frames.is_empty());
        assert!(cache.coverage.is_empty());
        assert!(
            cache
                .first_uncovered(&(Timestamp(0)..Timestamp(2_000)))
                .is_some()
        );
    }

    #[test]
    fn backfill_page_does_not_keep_a_frame_the_budget_rejects() {
        let mut cache = VideoFrameCache::for_raw();
        cache.max_raw_bytes = 4;
        let next = apply_backfill_page(
            &mut cache,
            vec![(Timestamp(1_000), vec![0; 8])],
            Timestamp(0)..Timestamp(2_000),
            8,
            Timestamp(1_000),
        );
        assert!(next.is_none());
        if cfg!(target_family = "wasm") {
            assert!(cache.raw_frames.is_empty());
            assert!(
                cache
                    .first_uncovered(&(Timestamp(0)..Timestamp(2_000)))
                    .is_none()
            );
        } else {
            assert!(cache.raw_frames.contains_key(&Timestamp(1_000)));
        }
    }

    #[test]
    fn coverage_merges_within_tolerance_and_reports_the_gap() {
        let mut cache = VideoFrameCache::for_raw();
        cache.note_covered(Timestamp(0)..Timestamp(1_000));
        cache.note_covered(Timestamp(1_000 + NO_DATA_THRESHOLD_US)..Timestamp(2_000_000));
        assert_eq!(cache.coverage.len(), 1);
        assert_eq!(cache.coverage[0].end.0, 2_000_000);

        let gap_start = 2_000_000 + NO_DATA_THRESHOLD_US + 1;
        cache.note_covered(Timestamp(gap_start)..Timestamp(3_000_000));
        assert_eq!(cache.coverage.len(), 2);
        let gap = cache
            .first_uncovered(&(Timestamp(0)..Timestamp(3_000_000)))
            .unwrap();
        assert_eq!(gap.start.0, 2_000_000);
        assert_eq!(gap.end.0, gap_start);
    }

    #[test]
    fn fetch_window_clamps_to_db_bounds_and_skips_covered_ranges() {
        let want = clamped_fetch_window(
            Timestamp(1_000_000),
            100_000,
            100_000,
            Timestamp(950_000),
            Timestamp(1_050_000),
        )
        .unwrap();
        assert_eq!(want.start.0, 950_000);
        assert_eq!(want.end.0, 1_050_000);

        assert!(
            clamped_fetch_window(
                Timestamp(1_000),
                10,
                10,
                Timestamp(i64::MAX),
                Timestamp(2_000),
            )
            .is_none()
        );

        let mut cache = VideoFrameCache::for_raw();
        cache.note_covered(want.start..want.end);
        assert!(cache.first_uncovered(&want).is_none());

        let rgba = stream_frame_bytes(Some((640, 480, RawPixelFormat::Rgba8)), false);
        let window = fetch_window_us(rgba, 30.0, Some(256 * 1024 * 1024));
        assert!(window < FETCH_WINDOW_US);
        let h264 = fetch_window_us(BACKFILL_ASSUMED_H264_FRAME, 30.0, Some(256 * 1024 * 1024));
        assert_eq!(h264, FETCH_WINDOW_US);
        assert_eq!(fetch_window_us(rgba, 30.0, None), FETCH_WINDOW_US);
        assert_eq!(fetch_window_us(rgba, 30.0, Some(0)), 1);
    }

    fn seek_query() -> WasmSeekQuery {
        WasmSeekQuery {
            current_us: 5_000_000,
            decoder_cursor_us: None,
            last_presented_us: None,
            seek_age_secs: None,
            seeking: false,
            decoder_failed: false,
            needs_keyframe: false,
            wanted_us: None,
            wanted_buffered: false,
            seek_wanted_us: None,
            can_seek: true,
            exact_sample: false,
        }
    }

    #[test]
    fn seek_decision_accepts_the_no_frame_playhead() {
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: i64::MIN,
            decoder_cursor_us: Some(0),
            last_presented_us: Some(0),
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Seek { stale: false });
    }

    #[test]
    fn seek_when_playhead_is_not_sequential() {
        let decision = wasm_seek_decision(&WasmSeekQuery {
            decoder_cursor_us: Some(0),
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Seek { stale: false });
    }

    #[test]
    fn in_flight_seek_is_not_reissued() {
        let decision = wasm_seek_decision(&WasmSeekQuery {
            decoder_cursor_us: Some(0),
            seeking: true,
            seek_age_secs: Some(SEEK_TIMEOUT_SECS - 0.1),
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Wait);
    }

    #[test]
    fn timed_out_seek_retries_when_decoder_looks_sequential() {
        // Live follow: the last submitted sample is just behind the playhead,
        // so the decoder looks sequential and near. That used to suppress the
        // timeout retry and leave the tile black.
        let playhead = 5_000_000;
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: playhead,
            decoder_cursor_us: Some(playhead - 50_000),
            seeking: true,
            seek_age_secs: Some(SEEK_TIMEOUT_SECS),
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Seek { stale: true });
    }

    #[test]
    fn decoder_error_restarts_an_in_flight_seek_at_the_playhead() {
        let playhead = 5_000_000;
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: playhead,
            decoder_cursor_us: Some(playhead),
            last_presented_us: Some(playhead),
            wanted_us: Some(playhead),
            seek_wanted_us: Some(playhead),
            seeking: true,
            decoder_failed: true,
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Seek { stale: true });
    }

    #[test]
    fn no_seek_when_presented_frame_is_at_the_playhead() {
        let playhead = 5_000_000;
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: playhead,
            decoder_cursor_us: Some(0),
            last_presented_us: Some(playhead - 100_000),
            seeking: true,
            seek_age_secs: Some(SEEK_TIMEOUT_SECS),
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Idle);
    }

    #[test]
    fn no_seek_when_the_latest_frame_is_already_showing() {
        // Live follow: LastUpdated leads the newest access unit, and the
        // live-edge flush left the decoder needing a keyframe. The last seek
        // was already for that sample.
        let latest = 1_000_000;
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: latest + NO_DATA_THRESHOLD_US + 1,
            decoder_cursor_us: Some(latest),
            last_presented_us: Some(latest),
            wanted_us: Some(latest),
            seek_wanted_us: Some(latest),
            needs_keyframe: true,
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Idle);
    }

    #[test]
    fn no_seek_while_the_live_edge_predecessor_is_showing() {
        // Paused live edge: the seek presents the previous access unit first
        // and the newest arrives a tick later. The playhead is past the
        // no-data window, but the seek was already for the newest sample.
        let previous = 900_000;
        let newest = 1_000_000;
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: newest + NO_DATA_THRESHOLD_US + 1,
            decoder_cursor_us: Some(newest),
            last_presented_us: Some(previous),
            wanted_us: Some(newest),
            seek_wanted_us: Some(newest),
            needs_keyframe: true,
            seeking: false,
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Idle);
    }

    #[test]
    fn seek_backward_while_showing_the_latest_frame() {
        let latest = 5_000_000;
        let earlier = 1_000_000;
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: earlier,
            decoder_cursor_us: Some(latest),
            last_presented_us: Some(latest),
            wanted_us: Some(earlier),
            seek_wanted_us: Some(latest),
            needs_keyframe: true,
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Seek { stale: false });
    }

    #[test]
    fn seek_when_a_newer_frame_needs_a_keyframe() {
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: 5_000_000,
            decoder_cursor_us: Some(4_000_000),
            last_presented_us: Some(4_000_000),
            wanted_us: Some(4_900_000),
            seek_wanted_us: Some(4_000_000),
            needs_keyframe: true,
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Seek { stale: false });
    }

    #[test]
    fn seek_back_to_a_previously_sought_sample() {
        // Playback moved past the sample the last seek was for. Rewinding to
        // it must seek again; the record no longer describes the picture.
        let sample = 1_000_000;
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: sample,
            decoder_cursor_us: Some(sample + 3_000_000),
            last_presented_us: Some(sample + 3_000_000),
            wanted_us: Some(sample),
            seek_wanted_us: Some(sample),
            seeking: false,
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Seek { stale: false });
    }

    #[test]
    fn exact_sample_already_buffered_does_not_seek() {
        let wanted = 5_000_000;
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: wanted,
            decoder_cursor_us: Some(wanted + 128_000),
            last_presented_us: Some(wanted - 16_000),
            wanted_us: Some(wanted),
            wanted_buffered: true,
            exact_sample: true,
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Idle);
    }

    #[test]
    fn exact_sample_missing_between_presented_and_cursor_seeks() {
        let wanted = 5_000_000;
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: wanted,
            decoder_cursor_us: Some(wanted + 128_000),
            last_presented_us: Some(wanted - 16_000),
            wanted_us: Some(wanted),
            exact_sample: true,
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Seek { stale: false });
    }

    #[test]
    fn buffered_sample_does_not_suppress_stale_seek_or_rewind() {
        let wanted = 5_000_000;
        let stale = wasm_seek_decision(&WasmSeekQuery {
            current_us: wanted,
            decoder_cursor_us: Some(wanted + 128_000),
            last_presented_us: Some(wanted - 16_000),
            wanted_us: Some(wanted),
            wanted_buffered: true,
            seeking: true,
            seek_age_secs: Some(SEEK_TIMEOUT_SECS),
            exact_sample: true,
            ..seek_query()
        });
        assert_eq!(stale, WasmSeekDecision::Seek { stale: true });

        let rewind = wasm_seek_decision(&WasmSeekQuery {
            current_us: wanted,
            decoder_cursor_us: Some(wanted + 128_000),
            last_presented_us: Some(wanted + 500_000),
            wanted_us: Some(wanted),
            wanted_buffered: true,
            exact_sample: true,
            ..seek_query()
        });
        assert_eq!(rewind, WasmSeekDecision::Seek { stale: false });

        let needs_keyframe = wasm_seek_decision(&WasmSeekQuery {
            current_us: wanted,
            decoder_cursor_us: Some(wanted + 128_000),
            last_presented_us: Some(wanted - 16_000),
            wanted_us: Some(wanted),
            wanted_buffered: true,
            needs_keyframe: true,
            exact_sample: true,
            ..seek_query()
        });
        assert_eq!(needs_keyframe, WasmSeekDecision::Seek { stale: false });
    }

    #[test]
    fn buffered_feed_ahead_stays_warm_across_a_gop() {
        let presented = 4_984_000;
        for wanted in (5_000_000..5_500_000).step_by(16_000) {
            let decision = wasm_seek_decision(&WasmSeekQuery {
                current_us: wanted,
                decoder_cursor_us: Some(wanted + 128_000),
                last_presented_us: Some(presented),
                wanted_us: Some(wanted),
                wanted_buffered: true,
                exact_sample: true,
                ..seek_query()
            });
            assert_eq!(decision, WasmSeekDecision::Idle, "wanted {wanted}");
        }
    }

    #[test]
    fn exact_sample_seeks_when_a_nearby_picture_is_not_the_sample() {
        // A flushed decoder will not take the next delta. The picture 33 ms
        // back used to count as the playhead and suppress the seek.
        let sample = 5_000_000;
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: sample,
            decoder_cursor_us: Some(sample - 33_333),
            last_presented_us: Some(sample - 33_333),
            wanted_us: Some(sample),
            needs_keyframe: true,
            exact_sample: true,
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Seek { stale: false });
    }

    #[test]
    fn exact_sample_steps_back_one_frame() {
        // One frame back is inside the 500 ms hold. Asset playback still has
        // to show that sample.
        let shown = 5_000_000;
        let previous = shown - 33_333;
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: previous,
            decoder_cursor_us: Some(shown),
            last_presented_us: Some(shown),
            wanted_us: Some(previous),
            seek_wanted_us: Some(shown),
            needs_keyframe: true,
            exact_sample: true,
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Seek { stale: false });
    }

    #[test]
    fn exact_sample_stays_warm_one_frame_behind() {
        // Continuous play and resume keep feeding deltas. A picture one frame
        // behind the selected sample is not a seek.
        let sample = 5_000_000;
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: sample,
            decoder_cursor_us: Some(sample - 33_333),
            last_presented_us: Some(sample - 33_333),
            wanted_us: Some(sample),
            needs_keyframe: false,
            exact_sample: true,
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Idle);
    }

    #[test]
    fn exact_sample_retries_a_timed_out_seek() {
        let sample = 5_000_000;
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: sample,
            decoder_cursor_us: Some(sample - 33_333),
            last_presented_us: Some(sample - 33_333),
            wanted_us: Some(sample),
            seeking: true,
            seek_age_secs: Some(SEEK_TIMEOUT_SECS),
            needs_keyframe: true,
            exact_sample: true,
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Seek { stale: true });
    }

    #[test]
    fn exact_sample_holds_when_that_sample_is_showing() {
        let sample = 5_000_000;
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: sample + 10_000,
            decoder_cursor_us: Some(sample),
            last_presented_us: Some(sample),
            wanted_us: Some(sample),
            seek_wanted_us: Some(sample),
            exact_sample: true,
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Idle);
    }

    #[test]
    fn seek_submission_keeps_the_final_sample_as_the_target() {
        let frames = vec![(Timestamp(0), vec![1]), (Timestamp(33_333), vec![2])];
        let (submitted, target) = seek_submission(frames.clone(), None).unwrap();
        assert_eq!(target, Timestamp(33_333));
        assert_eq!(submitted.len(), 2);

        let (submitted, target) =
            seek_submission(frames, Some((Timestamp(66_666), vec![3]))).unwrap();
        assert_eq!(target, Timestamp(33_333));
        assert_eq!(submitted.last().unwrap().0, Timestamp(66_666));
    }

    #[test]
    fn timed_out_seek_retries_for_the_same_sample() {
        let sample = 1_000_000;
        let decision = wasm_seek_decision(&WasmSeekQuery {
            current_us: sample + NO_DATA_THRESHOLD_US + 1,
            decoder_cursor_us: Some(sample),
            wanted_us: Some(sample),
            seek_wanted_us: Some(sample),
            seeking: true,
            seek_age_secs: Some(SEEK_TIMEOUT_SECS),
            needs_keyframe: true,
            ..seek_query()
        });
        assert_eq!(decision, WasmSeekDecision::Seek { stale: true });
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn drain_into_cache_preserves_advanced_feed_cursor() {
        let (in_tx, _in_rx) = flume::bounded(4);
        let (out_tx, out_rx) = flume::bounded(4);
        let handle = VideoDecoderHandle {
            tx: in_tx,
            rx: out_rx,
            width: Arc::new(AtomicUsize::new(0)),
            latest_seek_generation: Arc::new(AtomicU64::new(0)),
            _handle: std::thread::spawn(|| {}),
        };
        let mut cache = VideoFrameCache {
            decoder_cursor_ts: Some(Timestamp(500_000)),
            ..Default::default()
        };
        let img = Image::new_fill(
            Extent3d {
                width: 2,
                height: 2,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            &[0, 0, 0, 255],
            bevy::render::render_resource::TextureFormat::Rgba8UnormSrgb,
            RenderAssetUsages::MAIN_WORLD,
        );
        out_tx
            .send(DecoderOutput::Frame(
                Box::new(img),
                UVec2::new(4, 4),
                Timestamp(200_000),
            ))
            .unwrap();
        handle.drain_into_cache(&mut cache);
        assert_eq!(cache.source_size, Some(UVec2::new(4, 4)));
        assert_eq!(cache.decoder_cursor_ts, Some(Timestamp(500_000)));
        assert!(cache.decoded_frames.contains_key(&Timestamp(200_000)));
    }

    #[test]
    fn capture_times_match_the_nearest_frame_despite_rounding() {
        let mut cache = VideoFrameCache::for_raw();
        for ts in [100_000, 133_333, 166_667] {
            cache.insert_raw(Timestamp(ts), vec![0; 4], Timestamp(ts));
        }
        for (captured, frame) in [
            (133_333, 133_333),
            (133_332, 133_333),
            (133_334, 133_333),
            (134_000, 133_333),
            // Between frames: keep the time, so the frame before it is shown.
            (150_000, 150_000),
        ] {
            assert_eq!(
                cache.frame_captured_at(Timestamp(captured)),
                Timestamp(frame),
                "captured at {captured}"
            );
        }
    }

    #[test]
    fn video_asset_query_and_overlay_time_honor_frame_time_eql() {
        let db_time = Timestamp(1_000_000);
        let capture_time = Timestamp(912_000);
        assert_eq!(
            resolve_asset_query_db_time(db_time, Some(capture_time)),
            capture_time
        );
        assert_eq!(resolve_asset_query_db_time(db_time, None), db_time);

        // Displayed frame matches requested media time -> render overlays at db_time.
        assert_eq!(
            resolve_overlay_time(
                false,
                true,
                Some(Timestamp(500_000)),
                Timestamp(500_000),
                db_time,
                true,
                Some(Timestamp(800_000)),
            ),
            Some(db_time),
        );
        // Decoder lagging behind a frame_time_eql seek -> suppress stale overlays.
        assert_eq!(
            resolve_overlay_time(
                false,
                true,
                Some(Timestamp(400_000)),
                Timestamp(500_000),
                db_time,
                true,
                Some(Timestamp(800_000)),
            ),
            None,
        );
        // Without frame_time_eql, lagging decoder pins overlays to displayed frame's db time.
        assert_eq!(
            resolve_overlay_time(
                false,
                true,
                Some(Timestamp(400_000)),
                Timestamp(500_000),
                db_time,
                false,
                Some(Timestamp(800_000)),
            ),
            Some(Timestamp(800_000)),
        );
    }
}
