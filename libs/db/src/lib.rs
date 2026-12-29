use datafusion::common::HashSet;
use futures_lite::StreamExt;
use impeller::registry::VTableRegistry;
use impeller::types::{PacketHeader, PacketTy};
use impeller::vtable::builder::{
    OpBuilder, component, raw_field, raw_table, schema, timestamp, vtable,
};
use impeller::vtable::{Op, RealizedField, TIMESTAMP_NS_EXT_ID, builder};
use impeller::{
    com_de::Decomponentize,
    registry,
    schema::Schema,
    types::{
        ComponentId, ComponentView, IntoLenPacket, LenPacket, Msg, OwnedPacket as Packet, PacketId,
        PrimType, RequestId, Timestamp,
    },
    vtable::VTable,
};
use impeller_stellar::{PacketSink, PacketStream};
use impeller_wkt::*;
use msg_log::MsgLog;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use smallvec::SmallVec;
use std::{
    borrow::Cow,
    collections::HashMap,
    ffi::OsStr,
    fs::{self, File},
    io::{self},
    net::{SocketAddr, ToSocketAddrs},
    ops::Range,
    path::{Path, PathBuf},
    sync::{
        Arc, RwLock,
        atomic::{self, AtomicBool, AtomicI64, AtomicU64},
    },
    time::{Duration, Instant},
};
use stellarator::{
    buf::Slice,
    io::{AsyncRead, AsyncWrite, OwnedReader, OwnedWriter, SplitExt},
    net::{TcpListener, TcpStream, UdpSocket},
    struc_con::Joinable,
    sync::{Mutex, WaitQueue},
    util::AtomicCell,
};
use time_series::TimeSeries;
use tracing::{debug, info, trace, warn};
use vtable_stream::handle_vtable_stream;
use zerocopy::IntoBytes;

pub use error::Error;
pub use watch::WatchCursor;

pub(crate) const COMPONENT_CREATION_INDEX_METADATA_KEY: &str = "_creation_index";
pub const TX_WRITE_TIMEOUT: Duration = Duration::from_secs(2);
const RESPONSE_PACKET_CAPACITY: usize = 8 * 1024 * 1024;

pub mod append_log;
mod arrow;
pub use arrow::sanitize_sql_table_name;
pub use eql::sql_table_name;
#[cfg(feature = "axum")]
pub mod assets;
#[cfg(feature = "axum")]
pub mod assets_http;
#[cfg(feature = "axum")]
pub mod axum;
pub mod cancellation;
pub(crate) mod coalescing_sink;
pub mod compact;
pub mod drop;
mod error;
pub mod export;
#[cfg(feature = "mcap-export")]
pub mod export_mcap;
#[cfg(feature = "video-export")]
pub mod export_videos;
pub mod fix_timestamps;
pub mod follow;
mod follow_identity;
mod follow_stream;
#[cfg(feature = "grpc")]
pub mod grpc;
pub mod import_video;
pub mod list_components;
pub mod merge;
pub mod msg_log;
pub mod prune;
pub mod query;
pub mod time_align;
pub(crate) mod time_series;
pub mod time_shift;
pub mod trim;
pub mod utils;
#[cfg(feature = "video-export")]
pub mod video_assets;
#[cfg(feature = "video-export")]
pub mod video_frames;
mod vtable_stream;
mod watch;

/// Analyzes a VTable to find byte ranges that are used as timestamp sources.
/// Returns a vector of (offset, end) tuples representing the byte ranges.
fn find_timestamp_source_ranges<Ops, Data, Fields>(
    vtable: &impeller::vtable::VTable<Ops, Data, Fields>,
) -> Vec<(usize, usize)>
where
    Ops: impeller::buf::Buf<Op>,
    Data: impeller::buf::Buf<u8>,
    Fields: impeller::buf::Buf<impeller::vtable::Field>,
{
    let mut ranges = Vec::new();
    for (op_idx, op) in vtable.ops.as_slice().iter().enumerate() {
        if let Op::Timestamp { source, .. } = op {
            debug!(op_idx, "found timestamp operation");
            // Resolve source to get the actual Table op
            match vtable.realize(*source, None) {
                Ok(resolved) => {
                    if let Some(range) = resolved.as_table_range() {
                        debug!(
                            op_idx,
                            range_start = range.start,
                            range_end = range.end,
                            "timestamp source range resolved"
                        );
                        ranges.push((range.start, range.end));
                    } else {
                        warn!(
                            op_idx,
                            "timestamp operation source resolved but has no table range"
                        );
                    }
                }
                Err(e) => {
                    warn!(?e, op_idx, "failed to resolve timestamp operation source");
                }
            }
        }
        // Handle nanosecond timestamp ext (same role as Op::Timestamp but source is in ns)
        if let Op::Ext { data, id, .. } = op
            && *id == TIMESTAMP_NS_EXT_ID
        {
            debug!(op_idx, "found nanosecond timestamp ext");
            match vtable.realize(*data, None) {
                Ok(resolved) => {
                    if let Some(range) = resolved.as_table_range() {
                        debug!(
                            op_idx,
                            range_start = range.start,
                            range_end = range.end,
                            "timestamp_ns ext source range resolved"
                        );
                        ranges.push((range.start, range.end));
                    }
                }
                Err(e) => {
                    warn!(?e, op_idx, "failed to resolve timestamp_ns ext data source");
                }
            }
        }
    }
    if ranges.is_empty() {
        debug!("no timestamp source ranges found in vtable");
    } else {
        debug!(range_count = ranges.len(), "found timestamp source ranges");
    }
    ranges
}

/// Checks if a field's byte range overlaps with any timestamp source range.
fn field_overlaps_timestamp_source(
    field_offset: usize,
    field_len: usize,
    timestamp_source_ranges: &[(usize, usize)],
) -> bool {
    let field_end = field_offset + field_len;
    for &(ts_start, ts_end) in timestamp_source_ranges {
        // Check for overlap: ranges overlap if they are not disjoint
        // Disjoint means: field_end <= ts_start OR ts_end <= field_offset
        if !(field_end <= ts_start || ts_end <= field_offset) {
            return true;
        }
    }
    false
}

/// Fallback detection: checks if a component name suggests it's a timestamp source.
/// This is used as a last resort when range-based detection fails.
/// Only matches clear patterns to avoid false positives.
fn looks_like_timestamp_source_by_name(component_name: &str) -> bool {
    let name_upper = component_name.to_uppercase();
    // Match common timestamp source patterns
    name_upper.contains("TIME_MONOTONIC")
        || name_upper.contains("TIMESTAMP_SOURCE")
        || (name_upper.contains("TIMESTAMP") && name_upper.ends_with("_SOURCE"))
        || (name_upper.contains("TIME") && name_upper.contains("MONOTONIC"))
}

pub(crate) fn sync_dir(path: &Path) -> io::Result<()> {
    #[cfg(target_family = "unix")]
    {
        let dir = File::open(path)?;
        dir.sync_all()
    }
    #[cfg(not(target_family = "unix"))]
    {
        let _ = path;
        Ok(())
    }
}

pub(crate) fn copy_file_native(src: &Path, dst: &Path) -> Result<(), Error> {
    let metadata = fs::metadata(src)?;
    reflink_copy::reflink_or_copy(src, dst)?;
    fs::set_permissions(dst, metadata.permissions())?;
    let file = File::open(dst)?;
    file.sync_all()?;
    if let Some(parent) = dst.parent() {
        sync_dir(parent)?;
    }
    Ok(())
}

pub(crate) fn copy_dir_native(src: &Path, dst: &Path) -> Result<(), Error> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        if file_type.is_dir() {
            copy_dir_native(&src_path, &dst_path)?;
        } else if file_type.is_file() {
            copy_file_native(&src_path, &dst_path)?;
        } else {
            // skip non-regular entries
            warn!(
                "Skipping irregular file for db copy {:?}",
                src_path.display()
            );
        }
    }
    let metadata = fs::metadata(src)?;
    fs::set_permissions(dst, metadata.permissions())?;
    let _ = sync_dir(dst);
    Ok(())
}

pub struct DB {
    pub vtable_gen: AtomicCell<u64>,
    /// Bumped on every metadata change, so real-time streams re-send a
    /// component's metadata that changed after they first announced it.
    pub metadata_gen: AtomicCell<u64>,
    state: RwLock<State>,
    pub recording_cell: PlayingCell,

    // metadata
    pub path: PathBuf,
    pub default_stream_time_step: AtomicU64,
    pub last_updated: AtomicCell<Timestamp>,
    pub earliest_timestamp: AtomicCell<Timestamp>,
    /// Bumped whenever `db_config` changes (metadata patch or asset write), so
    /// subscribers can be woken to re-read the config without polling (RFD #724).
    pub db_config_gen: AtomicCell<u64>,
    // Wall-clock timestamp at the moment the DB start anchor was set.
    db_start_wall_clock: AtomicCell<Timestamp>,
    /// When true, last_updated advances with playback position instead of

    /// Component IDs being replicated from a followed source database.
    /// When a local (non-follower) writer writes to one of these, a warning
    /// is logged to highlight potential data corruption.
    pub followed_components: RwLock<HashSet<ComponentId>>,
    /// Fast-path flag: true when `followed_components` is non-empty.
    /// Avoids acquiring the read lock on every `apply_value` call.
    has_followed_components: std::sync::atomic::AtomicBool,
    /// True when this database was opened with [`DB::open_read_only`]. Every
    /// mutation entry point rejects with [`Error::ReadOnly`], and time-series
    /// files are mapped read-only.
    pub read_only: AtomicBool,
    /// True on a follower replica: the asset tree is a read-only mirror of the
    /// source, so client-originated asset writes (Impeller `StoreAsset`) are
    /// rejected, matching the HTTP `PUT` 405 gate. Otherwise a TCP client could
    /// diverge the mirror until the next full mirror pass (RFD #724).
    pub assets_read_only: AtomicBool,
    /// Serializes follower full-tree asset mirrors so overlapping
    /// `SetDbConfig`-driven syncs can't prune/download against each other
    /// (RFD #724, Bug 1). Idle on a non-follower DB. Only present with the asset
    /// server (`axum`), which is the sole producer of mirror requests.
    #[cfg(feature = "axum")]
    pub asset_mirror: crate::assets_http::AssetMirrorCoordinator,
}

#[derive(Default)]
pub struct State {
    components: HashMap<ComponentId, Component>,
    component_metadata: HashMap<ComponentId, ComponentMetadata>,
    next_component_creation_index: u64,

    msg_logs: HashMap<PacketId, MsgLog>,

    vtable_registry: registry::HashMapRegistry,
    streams: HashMap<StreamId, Arc<FixedRateStreamState>>,
    real_time_stream_filters: HashMap<StreamId, Arc<RealTimeStreamFilter>>,
    pending_real_time_stream_filters: HashMap<StreamId, (Vec<ComponentId>, Option<u64>)>,

    udp_vtable_streams: HashSet<(SocketAddr, [u8; 2])>,

    pub db_config: DbConfig,
}

struct RealTimeStreamFilter {
    component_ids: RwLock<Option<HashSet<ComponentId>>>,
    frequency: AtomicU64,
    generation: AtomicU64,
    changed: WaitQueue,
}

impl RealTimeStreamFilter {
    fn new() -> Self {
        Self {
            component_ids: RwLock::new(None),
            frequency: AtomicU64::new(0),
            generation: AtomicU64::new(0),
            changed: WaitQueue::new(),
        }
    }

    fn set(&self, component_ids: Vec<ComponentId>, frequency: Option<u64>) {
        let mut current = self.component_ids.write().unwrap();
        *current = Some(component_ids.into_iter().collect());
        self.frequency
            .store(frequency.unwrap_or(0), atomic::Ordering::Release);
        self.generation.fetch_add(1, atomic::Ordering::Release);
        drop(current);
        self.changed.wake_all();
    }

    fn generation(&self) -> u64 {
        self.generation.load(atomic::Ordering::Acquire)
    }

    fn component_ids(&self) -> Option<HashSet<ComponentId>> {
        self.component_ids.read().unwrap().clone()
    }

    fn frequency(&self) -> Option<u64> {
        match self.frequency.load(atomic::Ordering::Acquire) {
            0 => None,
            frequency => Some(frequency),
        }
    }
}

fn stream_interval_us(frequency: u64) -> i64 {
    (1_000_000 / frequency.max(1)).max(1) as i64
}

pub(crate) fn component_creation_index(metadata: &ComponentMetadata) -> Option<u64> {
    metadata
        .metadata
        .get(COMPONENT_CREATION_INDEX_METADATA_KEY)
        .and_then(|value| value.parse().ok())
}

fn next_component_creation_index_from_metadata(
    component_metadata: &HashMap<ComponentId, ComponentMetadata>,
) -> u64 {
    component_metadata
        .values()
        .filter_map(component_creation_index)
        .max()
        .map_or(0, |index| index.saturating_add(1))
}

impl DB {
    pub fn create(path: PathBuf) -> Result<Self, Error> {
        // Default to 1/60 s which gives 1x real-time at 60 Hz playback frequency.
        Self::with_time_step(path, Duration::from_secs_f64(1.0 / 60.0))
    }

    pub fn with_time_step(path: PathBuf, time_step: Duration) -> Result<Self, Error> {
        info!(?path, "created db");

        std::fs::create_dir_all(&path)?;
        let now = Timestamp::now();
        let default_stream_time_step = AtomicU64::new(time_step.as_nanos() as u64);
        let mut db_config = DbConfig {
            default_stream_time_step: time_step,
            ..Default::default()
        };
        db_config.set_version_created(env!("CARGO_PKG_VERSION"));
        db_config.set_version_last_opened(env!("CARGO_PKG_VERSION"));
        let state = State {
            db_config,
            ..Default::default()
        };
        let db = DB {
            state: RwLock::new(state),
            recording_cell: PlayingCell::new(true),
            path,
            vtable_gen: AtomicCell::new(0),
            metadata_gen: AtomicCell::new(0),
            default_stream_time_step,
            last_updated: AtomicCell::new(Timestamp(i64::MIN)),
            earliest_timestamp: AtomicCell::new(now),
            db_config_gen: AtomicCell::new(0),
            db_start_wall_clock: AtomicCell::new(now),
            followed_components: RwLock::new(HashSet::default()),
            has_followed_components: std::sync::atomic::AtomicBool::new(false),
            read_only: AtomicBool::new(false),
            assets_read_only: AtomicBool::new(false),
            #[cfg(feature = "axum")]
            asset_mirror: crate::assets_http::AssetMirrorCoordinator::default(),
        };
        db.save_db_state()?;
        Ok(db)
    }

    pub(crate) fn ensure_writable(&self) -> Result<(), Error> {
        if self.read_only.load(atomic::Ordering::Acquire) {
            Err(Error::ReadOnly)
        } else {
            Ok(())
        }
    }

    pub fn with_state<O, F: FnOnce(&State) -> O>(&self, f: F) -> O {
        let state = self.state.read().unwrap();
        f(&state)
    }

    pub fn with_state_mut<O, F: FnOnce(&mut State) -> O>(&self, f: F) -> O {
        let mut state = self.state.write().unwrap();
        f(&mut state)
    }

    /// Sets a component's metadata and wakes real-time streams to re-send it.
    pub fn set_component_metadata(&self, metadata: ComponentMetadata) -> Result<(), Error> {
        self.ensure_writable()?;
        self.with_state_mut(|state| state.set_component_metadata(metadata, &self.path))?;
        self.metadata_gen.fetch_add(1, atomic::Ordering::SeqCst);
        Ok(())
    }

    fn db_config(&self) -> DbConfig {
        self.with_state(|db| db.db_config.clone())
    }

    /// `DbConfig` for client replies, including runtime capability flags.
    fn client_db_config(&self) -> DbConfig {
        let mut config = self.db_config();
        config.advertise_exact_stream_filter();
        config
    }

    pub fn save_db_state(&self) -> Result<(), Error> {
        self.ensure_writable()?;
        let earliest = self.earliest_timestamp.latest();
        let has_data = self.last_updated.latest().0 != i64::MIN;
        self.with_state_mut(|state| {
            if state.db_config.time_start_timestamp_micros().is_none()
                && has_data
                && earliest.0 != i64::MAX
                && earliest.0 != i64::MIN
            {
                state.db_config.set_time_start_timestamp_micros(earliest.0);
            }
        });
        let db_state = self.db_config();
        db_state.write(self.path.join("db_state"))
    }

    /// Apply a `SetDbConfig` patch and persist.
    ///
    /// Returns whether schematic assets should be re-synced (`schematic.active`
    /// or `skybox.active` in the patch). The schematic bytes themselves travel
    /// as an asset via [`store_asset`](Self::store_asset) (RFD #724), so a patch
    /// only repoints `schematic.active`; this never carries inline content.
    pub fn apply_set_db_config(&self, update: SetDbConfig) -> Result<bool, Error> {
        self.ensure_writable()?;
        // A follower must re-mirror when the pointer moves (`schematic.active`,
        // `skybox.active`) *or* when asset bytes change under an unchanged
        // pointer — the latter arrives as an `assets.revision` bump (RFD #724).
        let needs_asset_sync = update.metadata.contains_key("schematic.active")
            || update.metadata.contains_key("skybox.active")
            || update.metadata.contains_key(DbConfig::ASSETS_REVISION_KEY);
        if let Some(recording) = update.recording {
            self.with_state_mut(|s| s.db_config.recording = recording);
            self.recording_cell.set_playing(recording);
        }
        self.with_state_mut(|s| {
            for (key, value) in update.metadata {
                // `skybox.active` uses empty-string as an explicit "cleared"
                // signal (distinct from an absent key); keep it so consumers can
                // tell a user clear apart from "never set". Other keys drop on
                // empty as a delete.
                if value.is_empty() && key != "skybox.active" {
                    s.db_config.metadata.remove(&key);
                } else {
                    s.db_config.metadata.insert(key, value);
                }
            }
        });
        self.save_db_state()?;
        self.db_config_gen.fetch_add(1, atomic::Ordering::SeqCst);
        Ok(needs_asset_sync)
    }

    /// [`apply_set_db_config`](Self::apply_set_db_config) entry point for client
    /// connections. On a follower the db_config is replicated from the source,
    /// so a patch touching the asset pointers (`schematic.active`,
    /// `skybox.active`, `assets.revision`) is rejected — the metadata
    /// counterpart of [`store_asset_from_client`](Self::store_asset_from_client)
    /// (RFD #724); otherwise a local TCP client could diverge the mirror and
    /// trigger spurious re-syncs. The follow stream applies source patches via
    /// `apply_set_db_config` directly and is unaffected.
    pub fn apply_set_db_config_from_client(&self, update: SetDbConfig) -> Result<bool, Error> {
        self.ensure_writable()?;
        const GUARDED_KEYS: [&str; 3] = [
            "schematic.active",
            "skybox.active",
            DbConfig::ASSETS_REVISION_KEY,
        ];
        if self.assets_read_only.load(atomic::Ordering::Acquire)
            && let Some(key) = GUARDED_KEYS
                .iter()
                .find(|key| update.metadata.contains_key(**key))
        {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                format!("'{key}' is replicated from the source on a follower mirror"),
            )));
        }
        self.apply_set_db_config(update)
    }

    /// Bump `assets.revision` and persist, waking config subscribers. Called on
    /// every asset write (HTTP `PUT`, `StoreAsset`) so consumers reload/re-mirror
    /// when bytes change without the `schematic.active` pointer moving.
    pub fn bump_assets_revision(&self) -> Result<(), Error> {
        self.ensure_writable()?;
        self.with_state_mut(|s| s.db_config.bump_assets_revision());
        self.save_db_state()?;
        self.db_config_gen.fetch_add(1, atomic::Ordering::SeqCst);
        Ok(())
    }

    /// Read the active schematic's KDL from its asset file under `{db}/assets/`,
    /// if `schematic.active` is set and the file is valid UTF-8. This is the
    /// single source consumers use instead of any inline mirror (RFD #724).
    pub fn read_active_schematic(&self) -> Option<String> {
        let key = self.with_state(|s| s.db_config.schematic_active().map(str::to_owned))?;
        let assets_dir = crate::assets_http::assets_dir(&self.path);
        let bytes = crate::assets_http::read_asset_file(&assets_dir, &key).ok()?;
        String::from_utf8(bytes).ok()
    }

    /// Store an uploaded asset at `{db}/assets/<key>`.
    ///
    /// `key` is sanitized (rejects `..` and absolute paths) by
    /// `assets_http::write_asset_file`, so an out-of-tree key is refused rather
    /// than escaping the assets directory.
    ///
    /// A stored `.kdl` schematic has its local asset paths rewritten to `db:`
    /// (same path as tree ingest), so uploads route their assets through the
    /// Asset Server too. Unparsable or non-schematic `.kdl` is stored verbatim.
    pub fn store_asset(&self, key: &str, bytes: &[u8]) -> std::io::Result<()> {
        self.ensure_writable().map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "database is read-only",
            )
        })?;
        let assets_dir = crate::assets_http::assets_dir(&self.path);
        crate::assets::write_uploaded_asset(&assets_dir, key, bytes)?;
        // Bytes changed: bump the revision so followers re-mirror and editors
        // reload even if `schematic.active` is unchanged. A persistence hiccup
        // must not fail the (already written) asset, so log rather than error.
        if let Err(err) = self.bump_assets_revision() {
            tracing::warn!(asset = %key, ?err, "failed to bump asset revision after store");
        }
        Ok(())
    }

    /// [`store_asset`](Self::store_asset) entry point for client connections
    /// (Impeller `StoreAsset`). On a follower the asset tree is a read-only
    /// mirror of the source, so the write is rejected — the TCP counterpart of
    /// the asset HTTP server's `PUT` 405 gate (RFD #724). Internal writers
    /// (e.g. the follow mirror) call `store_asset` directly and are unaffected.
    pub fn store_asset_from_client(&self, key: &str, bytes: &[u8]) -> std::io::Result<()> {
        if self.assets_read_only.load(atomic::Ordering::Acquire) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "asset writes are disabled on a read-only follower mirror",
            ));
        }
        self.store_asset(key, bytes)
    }

    /// Point `schematic.active` at a stored schematic asset and persist.
    ///
    /// `key` must already be stored via [`store_asset`](Self::store_asset); it is
    /// validated as a readable in-tree asset so the pointer never dangles.
    /// Consumers fetch the bytes over the Asset Server HTTP (RFD #724).
    pub fn set_active_schematic(&self, key: &str) -> Result<(), Error> {
        self.ensure_writable()?;
        let assets_dir = crate::assets_http::assets_dir(&self.path);
        // Validate the asset exists and is readable before repointing.
        crate::assets_http::read_asset_file(&assets_dir, key)?;
        self.with_state_mut(|s| s.db_config.set_schematic_active(key));
        self.save_db_state()?;
        // Wake the subscribe loop's config push so clients observe the new
        // `schematic.active` promptly, matching `apply_set_db_config` and
        // `bump_assets_revision` (RFD #724).
        self.db_config_gen.fetch_add(1, atomic::Ordering::SeqCst);
        Ok(())
    }

    pub fn flush_all(&self) -> Result<(), Error> {
        self.with_state(|state| -> Result<(), Error> {
            // Ensure time-series data is fully flushed
            for component in state.components.values() {
                component.sync_all()?;
            }
            // Ensure message logs are fully flushed
            for msg_log in state.msg_logs.values() {
                msg_log.sync_all()?;
            }
            // Additionally, make metadata and schema durable for each component
            for component_id in state.components.keys() {
                let comp_dir = self.path.join(component_id.to_string());
                let schema_path = comp_dir.join("schema");
                if schema_path.exists() {
                    let file = File::open(&schema_path)?;
                    file.sync_all()?;
                }
                let metadata_path = comp_dir.join("metadata");
                if metadata_path.exists() {
                    let file = File::open(&metadata_path)?;
                    file.sync_all()?;
                }
                if comp_dir.exists() {
                    // Best-effort sync of the component directory entry
                    let _ = sync_dir(&comp_dir);
                }
            }
            Ok(())
        })?;

        let db_state_path = self.path.join("db_state");
        if db_state_path.exists() {
            File::open(&db_state_path)?.sync_all()?;
        }
        File::open(&self.path)?.sync_all()?;
        Ok(())
    }

    /// Set the earliest timestamp for this database.
    ///
    /// This is typically called during initialization to set the starting timestamp
    /// for the simulation. If not called, defaults to the current system time.
    pub fn set_earliest_timestamp(&self, timestamp: Timestamp) -> Result<(), Error> {
        self.ensure_writable()?;
        self.with_state_mut(|state| {
            state.db_config.set_time_start_timestamp_micros(timestamp.0);
        });
        self.earliest_timestamp.store(timestamp);
        self.db_start_wall_clock.store(Timestamp::now());
        self.save_db_state()
    }

    pub fn apply_implicit_timestamp(&self) -> Timestamp {
        let start = self.earliest_timestamp.latest();
        let base = self.db_start_wall_clock.latest();
        let now = Timestamp::now();
        let delta = now.0.saturating_sub(base.0);
        Timestamp(start.0.saturating_add(delta))
    }

    pub fn open(path: PathBuf) -> Result<Self, Error> {
        Self::open_with(path, false)
    }

    /// Open an existing database without persisting anything and with every
    /// time-series file mapped read-only. Missing databases are not created.
    pub fn open_read_only(path: PathBuf) -> Result<Self, Error> {
        Self::open_with(path, true)
    }

    fn open_with(path: PathBuf, read_only: bool) -> Result<Self, Error> {
        let mut component_metadata = HashMap::new();
        let mut components = HashMap::new();
        let mut msg_logs = HashMap::new();
        let mut last_updated = i64::MIN;
        let mut start_timestamp = i64::MAX;

        info!("Opening database: {}", path.display());
        let db_state_path = path.join("db_state");
        if !db_state_path.exists() {
            return Err(Error::MissingDbState(db_state_path));
        }
        for elem in std::fs::read_dir(&path)? {
            let Ok(elem) = elem else { continue };
            let path = elem.path();
            if !path.is_dir()
                || path.file_name() == Some(OsStr::new("msgs"))
                || path.file_name() == Some(OsStr::new("assets"))
                || path.file_name() == Some(OsStr::new("simulation_source"))
                || path.file_name() == Some(OsStr::new("follow_messages"))
            {
                trace!("Skipping non-component directory: {}", path.display());
                continue;
            }

            let component_id = ComponentId(
                path.file_name()
                    .and_then(|p| p.to_str())
                    .and_then(|p| p.parse().ok())
                    .ok_or(Error::InvalidComponentId)?,
            );

            let metadata_path = path.join("metadata");
            if metadata_path.exists() {
                let metadata = ComponentMetadata::read(metadata_path)?;
                trace!("Read component metadata for {}", metadata.name);
                component_metadata.insert(component_id, metadata);
            }

            let schema_path = path.join("schema");
            if !schema_path.exists() {
                // Entities are metadata-only directories, so only orphaned samples are worth a warning.
                if path.join("index").exists() || path.join("data").exists() {
                    warn!(
                        component.id = ?component_id.0,
                        component.dir = %path.display(),
                        "Skipping component without schema while opening database"
                    );
                }
                continue;
            }

            trace!("Opening component file {}", path.display());
            let schema = ComponentSchema::read(schema_path)?;
            let name = component_metadata
                .get(&component_id)
                .map(|m| m.name.clone())
                .unwrap_or_else(|| component_id.to_string());
            let component = Component::open(&path, component_id, name, schema.clone(), read_only)?;

            // Check if this component is a timestamp source - if so, exclude from time calculations
            let is_timestamp_source = component_metadata
                .get(&component_id)
                .map(|m| m.is_timestamp_source())
                .unwrap_or(false);

            if !is_timestamp_source {
                if let Some((timestamp, _)) = component.time_series.latest() {
                    last_updated = timestamp.0.max(last_updated);
                };
                // Timestamp 0 is treated as an init-message sentinel; negative
                // timestamps (pre-1970 epochs) are valid data.
                let comp_start = component.time_series.start_timestamp().0;
                if comp_start != 0 && comp_start != i64::MAX {
                    start_timestamp = start_timestamp.min(comp_start);
                }
            } else {
                trace!(
                    component.id = ?component_id.0,
                    "Excluding timestamp source component from time range calculations"
                );
            }
            components.insert(component_id, component);
        }
        if let Ok(msgs_dir) = std::fs::read_dir(path.join("msgs")) {
            for elem in msgs_dir {
                let Ok(elem) = elem else { continue };

                let path = elem.path();
                let msg_id: u16 = path
                    .file_name()
                    .and_then(|p| p.to_str())
                    .and_then(|p| p.parse().ok())
                    .ok_or(Error::InvalidMsgId)?;
                let msg_log = if read_only {
                    MsgLog::open_read_only(path)?
                } else {
                    MsgLog::open(path)?
                };
                if let Some(first_timestamp) = msg_log.timestamps().first()
                    && first_timestamp.0 != 0
                {
                    start_timestamp = start_timestamp.min(first_timestamp.0);
                }

                if let Some((timestamp, _)) = msg_log.latest() {
                    last_updated = timestamp.0.max(last_updated);
                };
                msg_logs.insert(msg_id.to_le_bytes(), msg_log);
            }
        }

        info!(db.path = ?path, "opened db");
        let mut db_state = DbConfig::read(db_state_path)?;
        // Update the version that last opened this database
        db_state.set_version_last_opened(env!("CARGO_PKG_VERSION"));
        let now = Timestamp::now();
        let next_component_creation_index =
            next_component_creation_index_from_metadata(&component_metadata);
        let state = State {
            components,
            component_metadata,
            next_component_creation_index,
            msg_logs,
            db_config: db_state.clone(),
            ..Default::default()
        };
        // A configured start of 0 is treated as unset (init-message sentinel);
        // negative values are valid pre-1970 starts (e.g. historical replays).
        let earliest_timestamp = db_state
            .time_start_timestamp_micros()
            .filter(|&ts| ts != 0)
            .map(Timestamp)
            .unwrap_or_else(|| {
                if start_timestamp != i64::MAX {
                    Timestamp(start_timestamp)
                } else if last_updated != i64::MIN {
                    Timestamp(last_updated)
                } else {
                    now
                }
            });
        // Validate: ensure earliest_timestamp is not beyond the actual data range.
        // This handles databases where time_start_timestamp_micros was set to
        // wall-clock time but data uses monotonic timestamps (or vice versa).
        let earliest_timestamp = if start_timestamp != i64::MAX && last_updated != i64::MIN {
            if earliest_timestamp.0 > last_updated {
                warn!(
                    earliest_timestamp = earliest_timestamp.0,
                    last_updated,
                    start_timestamp,
                    "time_start_timestamp_micros in db_state exceeds data range; \
                     adjusting earliest_timestamp to match data"
                );
            }
            Timestamp(earliest_timestamp.0.min(start_timestamp))
        } else {
            earliest_timestamp
        };
        // If the > 0 filters caused a degenerate range (earliest >= last_updated),
        // fall back to scanning the actual first data timestamp from components.
        // This handles databases where all data legitimately starts at timestamp 0
        // (e.g., simulations using relative time) without breaking the init-message
        // filtering for databases with a single outlier point at timestamp 0.
        let earliest_timestamp = if earliest_timestamp.0 >= last_updated && last_updated != i64::MIN
        {
            let actual_first = state
                .components
                .iter()
                .filter(|(id, _)| {
                    !state
                        .component_metadata
                        .get(id)
                        .map(|m| m.is_timestamp_source())
                        .unwrap_or(false)
                })
                .map(|(_, c)| c.time_series.start_timestamp().0)
                .filter(|&ts| ts < i64::MAX)
                .min();
            if let Some(first) = actual_first {
                warn!(
                    earliest_timestamp = earliest_timestamp.0,
                    last_updated,
                    actual_first_timestamp = first,
                    "degenerate earliest_timestamp range; recovering from actual data"
                );
                Timestamp(first)
            } else {
                earliest_timestamp
            }
        } else {
            earliest_timestamp
        };
        let db = DB {
            state: RwLock::new(state),
            path,
            vtable_gen: AtomicCell::new(0),
            metadata_gen: AtomicCell::new(0),
            recording_cell: PlayingCell::new(db_state.recording),
            default_stream_time_step: AtomicU64::new(
                db_state.default_stream_time_step.as_nanos() as u64
            ),
            last_updated: AtomicCell::new(Timestamp(last_updated)),
            earliest_timestamp: AtomicCell::new(earliest_timestamp),
            db_config_gen: AtomicCell::new(0),
            db_start_wall_clock: AtomicCell::new(now),
            followed_components: RwLock::new(HashSet::default()),
            has_followed_components: std::sync::atomic::AtomicBool::new(false),
            read_only: AtomicBool::new(read_only),
            assets_read_only: AtomicBool::new(read_only),
            #[cfg(feature = "axum")]
            asset_mirror: crate::assets_http::AssetMirrorCoordinator::default(),
        };
        // A read-only open keeps the in-memory version bump but must not
        // rewrite `db_state` on an archival database.
        if !read_only {
            db.save_db_state()?;
        }
        Ok(db)
    }

    pub fn insert_vtable(&self, vtable: VTableMsg) -> Result<(), Error> {
        self.ensure_writable()?;
        info!(id = ?vtable.id, "inserting vtable");

        // Find byte ranges that are used as timestamp sources
        let timestamp_source_ranges = find_timestamp_source_ranges(&vtable.vtable);
        debug!(
            vtable_id = ?vtable.id,
            timestamp_range_count = timestamp_source_ranges.len(),
            ranges = ?timestamp_source_ranges,
            "timestamp source ranges found"
        );

        self.with_state_mut(|state| {
            if let Err(err) = vtable.vtable.validate_field_alignment(vtable.id) {
                return Err(match err {
                    impeller::error::Error::VtableFieldMisaligned {
                        packet_id,
                        component_id,
                        offset,
                        prim_type,
                        required_align,
                    } => {
                        let component_name = state
                            .component_metadata
                            .get(&component_id)
                            .map(|m| m.name.clone());
                        Error::VtableFieldMisaligned {
                            packet_id,
                            component_id,
                            component_name,
                            offset,
                            prim_type,
                            required_align,
                        }
                    }
                    other => other.into(),
                });
            }

            // We need to iterate over fields to get offset/len for timestamp source detection
            let fields: Vec<_> = vtable.vtable.fields.as_slice().to_vec();
            debug!(
                vtable_id = ?vtable.id,
                field_count = fields.len(),
                "processing vtable fields"
            );

            // Track component IDs that are referenced by timestamp operations
            let mut timestamp_source_component_ids = std::collections::HashSet::new();

            // First pass: identify components referenced by timestamp operations
            for op in vtable.vtable.ops.as_slice() {
                if let Op::Timestamp { source, arg } = op {
                    // Try to resolve the arg to get the component ID
                    if let Ok(resolved_arg) = vtable.vtable.realize(*arg, None)
                        && let Some(comp_id) = resolved_arg.as_component_id()
                    {
                        debug!(
                            component_id = ?comp_id.0,
                            "timestamp operation references component"
                        );
                        // Also check if the source itself resolves to a component
                        if let Ok(resolved_source) = vtable.vtable.realize(*source, None)
                            && let Some(source_comp_id) = resolved_source.as_component_id()
                        {
                            debug!(
                                component_id = ?source_comp_id.0,
                                "timestamp source is itself a component"
                            );
                            timestamp_source_component_ids.insert(source_comp_id);
                        }
                    }
                }
                // Handle nanosecond timestamp ext: data is the ns source, arg is the component
                if let Op::Ext { data, id, arg } = op
                    && *id == TIMESTAMP_NS_EXT_ID
                    && let Ok(resolved_arg) = vtable.vtable.realize(*arg, None)
                    && let Some(comp_id) = resolved_arg.as_component_id()
                {
                    debug!(
                        component_id = ?comp_id.0,
                        "timestamp_ns ext references component"
                    );
                    if let Ok(resolved_data) = vtable.vtable.realize(*data, None)
                        && let Some(source_comp_id) = resolved_data.as_component_id()
                    {
                        debug!(
                            component_id = ?source_comp_id.0,
                            "timestamp_ns ext source is itself a component"
                        );
                        timestamp_source_component_ids.insert(source_comp_id);
                    }
                }
            }

            for (field_idx, (field, res)) in fields
                .iter()
                .zip(vtable.vtable.realize_fields(None))
                .enumerate()
            {
                let RealizedField {
                    component_id,
                    shape,
                    ty,
                    ..
                } = res?;

                // Get component name for logging and fallback detection
                let component_name = state
                    .component_metadata
                    .get(&component_id)
                    .map(|m| m.name.clone())
                    .unwrap_or_else(|| component_id.to_string());

                // Check if this field overlaps with any timestamp source range
                let is_timestamp_source_by_range = field_overlaps_timestamp_source(
                    field.offset.to_index(),
                    field.len as usize,
                    &timestamp_source_ranges,
                );

                // Also check if this component ID is directly referenced as a timestamp source
                let is_timestamp_source_by_id =
                    timestamp_source_component_ids.contains(&component_id);

                // Fallback: check component name pattern (only if other methods didn't detect it)
                let is_timestamp_source_by_name =
                    if !is_timestamp_source_by_range && !is_timestamp_source_by_id {
                        let looks_like = looks_like_timestamp_source_by_name(&component_name);
                        if looks_like {
                            debug!(
                                component_id = ?component_id.0,
                                component_name = ?component_name,
                                "fallback detection: component name suggests timestamp source"
                            );
                        }
                        looks_like
                    } else {
                        false
                    };

                let is_timestamp_source = is_timestamp_source_by_range
                    || is_timestamp_source_by_id
                    || is_timestamp_source_by_name;

                debug!(
                    vtable_id = ?vtable.id,
                    field_idx,
                    component_id = ?component_id.0,
                    component_name = ?component_name,
                    field_offset = field.offset.to_index(),
                    field_len = field.len,
                    is_timestamp_source_by_range,
                    is_timestamp_source_by_id,
                    is_timestamp_source_by_name,
                    is_timestamp_source,
                    "processing field"
                );

                let component_schema = ComponentSchema::new(ty, shape.as_slice());
                state.insert_component_with_timestamp_source_flag(
                    component_id,
                    component_schema,
                    is_timestamp_source,
                    &self.path,
                )?;
                self.vtable_gen.fetch_add(1, atomic::Ordering::SeqCst);
            }
            state.vtable_registry.map.insert(vtable.id, vtable.vtable);
            Ok::<_, Error>(())
        })?;
        Ok(())
    }

    /// Existing message log for a subscribe. Read-only databases do not create
    /// a log directory for a stream that was never recorded.
    fn msg_log_for_stream(&self, id: PacketId) -> Result<MsgLog, Error> {
        if self.read_only.load(atomic::Ordering::Acquire) {
            self.with_state(|state| {
                state
                    .msg_logs
                    .get(&id)
                    .cloned()
                    .ok_or(Error::MsgNotFound(id))
            })
        } else {
            self.with_state_mut(|state| state.get_or_insert_msg_log(id, &self.path).cloned())
        }
    }

    pub fn push_msg(&self, timestamp: Timestamp, id: PacketId, msg: &[u8]) -> Result<(), Error> {
        self.ensure_writable()?;
        let exists = self.with_state(|s| {
            if let Some(msg_log) = s.msg_logs.get(&id) {
                msg_log.push(timestamp, msg)?;
                Ok::<_, Error>(true)
            } else {
                Ok(false)
            }
        })?;
        if !exists {
            self.with_state_mut(move |s| {
                let msg_log = s.get_or_insert_msg_log(id, &self.path)?;
                msg_log.push(timestamp, msg)?;
                Ok::<_, Error>(())
            })?;
        }
        self.last_updated.update_max(timestamp);
        if timestamp.0 != 0 {
            self.earliest_timestamp.update_min(timestamp);
        }
        Ok(())
    }

    // Repairs components missing from a partially persisted historical row.
    // Complete rows always append, even when their content matches.
    #[cfg(feature = "grpc")]
    pub(crate) fn apply_component_row(
        &self,
        timestamp: Timestamp,
        values: &[(ComponentId, Vec<u8>)],
        repair_partial: bool,
    ) -> Result<(), ComponentRowApplyError> {
        self.ensure_writable()
            .map_err(ComponentRowApplyError::Internal)?;
        self.with_state_mut(|state| {
            let mut seen = HashSet::with_capacity(values.len());
            let mut occurrences = Vec::with_capacity(values.len());
            let mut max_occurrences = 0;
            let mut would_time_travel = false;
            for (component_id, value) in values {
                if !seen.insert(*component_id) {
                    return Err(ComponentRowApplyError::Internal(Error::BadMessage));
                }
                let component =
                    state
                        .components
                        .get(component_id)
                        .ok_or(ComponentRowApplyError::Internal(Error::ComponentNotFound(
                            *component_id,
                        )))?;
                if value.len() != component.schema.size() {
                    return Err(ComponentRowApplyError::Internal(Error::BadMessage));
                }
                let count = component
                    .time_series
                    .get_all(timestamp)
                    .map_or(0, |data| data.len() / value.len());
                would_time_travel |= component
                    .time_series
                    .latest()
                    .is_some_and(|(latest, _)| *latest > timestamp);
                max_occurrences = max_occurrences.max(count);
                occurrences.push(count);
            }

            let mut pending = vec![true; values.len()];
            if repair_partial {
                let mut complete_historical_match = false;
                for occurrence in 0..max_occurrences {
                    let mut candidate = Vec::with_capacity(values.len());
                    let mut matched = false;
                    let mut valid = true;
                    for ((component_id, value), count) in values.iter().zip(&occurrences) {
                        if occurrence < *count {
                            let component = state.components.get(component_id).unwrap();
                            let data = component.time_series.get_all(timestamp).unwrap();
                            let start = occurrence * value.len();
                            if data.get(start..start + value.len()) != Some(value.as_slice()) {
                                valid = false;
                                break;
                            }
                            matched = true;
                            candidate.push(false);
                        } else if occurrence == *count {
                            candidate.push(true);
                        } else {
                            valid = false;
                            break;
                        }
                    }
                    if valid && matched {
                        if candidate.iter().any(|write| *write) {
                            pending = candidate;
                            break;
                        }
                        complete_historical_match |= would_time_travel;
                    }
                }
                if complete_historical_match && pending.iter().all(|write| *write) {
                    return Ok(());
                }
            }

            for ((component_id, _), should_write) in values.iter().zip(&pending) {
                if *should_write
                    && state
                        .components
                        .get(component_id)
                        .unwrap()
                        .time_series
                        .latest()
                        .is_some_and(|(latest, _)| *latest > timestamp)
                {
                    return Err(ComponentRowApplyError::TimeTravel(*component_id));
                }
            }

            let mut sink = DBSink {
                components: &state.components,
                component_metadata: &state.component_metadata,
                last_updated: &self.last_updated,
                earliest_timestamp: &self.earliest_timestamp,
                sunk_new_time_series: false,
                table_received: timestamp,
                followed_components: &self.followed_components,
                has_followed_components: self
                    .has_followed_components
                    .load(atomic::Ordering::Acquire),
                is_follower: false,
                batch_max_ts: Timestamp(i64::MIN),
                batch_min_ts: Timestamp(i64::MAX),
                batch_has_ts: false,
            };
            for ((component_id, value), should_write) in values.iter().zip(pending) {
                if !should_write {
                    continue;
                }
                sink.apply_buf(*component_id, value, Some(timestamp))
                    .map_err(|err| match err {
                        Error::TimeTravel => ComponentRowApplyError::TimeTravel(*component_id),
                        other => ComponentRowApplyError::Internal(other),
                    })?;
            }
            sink.flush_timestamps();
            if sink.sunk_new_time_series {
                self.vtable_gen.fetch_add(1, atomic::Ordering::SeqCst);
            }
            Ok(())
        })
    }

    /// Truncate a specific message log (clears all messages, preserves metadata).
    /// Used when the log hits MapOverflow so sensor camera frames can continue.
    pub fn truncate_msg_log(&self, id: PacketId) -> Result<(), Error> {
        self.with_state_mut(|s| {
            if let Some(log) = s.msg_logs.get(&id) {
                log.truncate()?;
            }
            Ok(())
        })
    }

    pub fn get_or_insert_fixed_rate_state(
        &self,
        stream_id: StreamId,
        behavior: FixedRateBehavior,
    ) -> Arc<FixedRateStreamState> {
        let mut state = self.state.write().expect("poisoned lock");
        let stream_state = state
            .streams
            .entry(stream_id)
            .or_insert_with(|| {
                Arc::new(FixedRateStreamState::new(
                    stream_id,
                    Duration::from_nanos(behavior.timestep),
                    match behavior.initial_timestamp {
                        InitialTimestamp::Earliest => self.earliest_timestamp.latest(),
                        InitialTimestamp::Latest => self.last_updated.latest(),
                        InitialTimestamp::Manual(timestamp) => timestamp,
                    },
                    behavior.frequency,
                ))
            })
            .clone();
        // Spawn a dedicated tick driver if one hasn't been spawned yet
        if !stream_state
            .driver_spawned
            .swap(true, atomic::Ordering::SeqCst)
        {
            let driver_state = stream_state.clone();
            stellarator::struc_con::stellar(move || run_tick_driver(driver_state));
        }
        stream_state
    }
}

impl State {
    fn next_component_creation_index(&mut self) -> u64 {
        let index = self.next_component_creation_index;
        self.next_component_creation_index = self.next_component_creation_index.saturating_add(1);
        index
    }

    fn update_next_component_creation_index(&mut self, metadata: &ComponentMetadata) {
        if let Some(index) = component_creation_index(metadata) {
            self.next_component_creation_index = self
                .next_component_creation_index
                .max(index.saturating_add(1));
        }
    }

    fn ensure_component_creation_index(
        &mut self,
        component_id: ComponentId,
        db_path: &Path,
    ) -> Result<(), Error> {
        if self
            .component_metadata
            .get(&component_id)
            .and_then(component_creation_index)
            .is_some()
        {
            return Ok(());
        }

        let index = self.next_component_creation_index();
        let mut metadata = self
            .component_metadata
            .get(&component_id)
            .cloned()
            .unwrap_or_else(|| ComponentMetadata {
                component_id,
                name: component_id.to_string(),
                metadata: Default::default(),
            });
        metadata.metadata.insert(
            COMPONENT_CREATION_INDEX_METADATA_KEY.to_string(),
            index.to_string(),
        );
        self.set_component_metadata(metadata, db_path)
    }

    pub fn insert_component(
        &mut self,
        component_id: ComponentId,
        schema: ComponentSchema,
        db_path: &Path,
    ) -> Result<(), Error> {
        self.insert_component_with_timestamp_source_flag(component_id, schema, false, db_path)
    }

    /// Insert a component with an explicit start_timestamp.
    /// Used by the follower to match the source's start_timestamp exactly
    /// so that on-disk binary representations are identical.
    pub fn insert_component_with_start_timestamp(
        &mut self,
        component_id: ComponentId,
        schema: ComponentSchema,
        start_timestamp: Timestamp,
        db_path: &Path,
    ) -> Result<(), Error> {
        if self.components.contains_key(&component_id) {
            return Ok(());
        }
        info!(component.id = ?component_id.0, "inserting with explicit start_timestamp");
        let name = self
            .component_metadata
            .get(&component_id)
            .map(|m| m.name.clone())
            .unwrap_or_else(|| component_id.to_string());
        let component =
            Component::create(db_path, component_id, name.clone(), schema, start_timestamp)?;
        if !self.component_metadata.contains_key(&component_id) {
            self.set_component_metadata(
                ComponentMetadata {
                    component_id,
                    name,
                    metadata: Default::default(),
                },
                db_path,
            )?;
        }
        self.ensure_component_creation_index(component_id, db_path)?;
        self.components.insert(component_id, component);
        Ok(())
    }

    /// Inserts a component, optionally marking it as a timestamp source.
    /// Timestamp source components contain raw clock values used as timestamps
    /// for other components, and should be excluded from time range calculations.
    pub fn insert_component_with_timestamp_source_flag(
        &mut self,
        component_id: ComponentId,
        schema: ComponentSchema,
        is_timestamp_source: bool,
        db_path: &Path,
    ) -> Result<(), Error> {
        if let Some(existing_component) = self.components.get(&component_id) {
            if existing_component.schema != schema {
                warn!( ?existing_component.schema, new_component.schema = ?schema,
                       ?existing_component.component_id,
                      "schema mismatch");
                return Err(Error::SchemaMismatch);
            }
            // Sync the flag with the current declaration in both directions:
            // a stale sticky flag would keep the sink from advancing
            // last_updated for a component that is no longer a clock.
            if let Some(existing_meta) = self.component_metadata.get_mut(&component_id)
                && existing_meta.is_timestamp_source() != is_timestamp_source
            {
                existing_meta.set_timestamp_source(is_timestamp_source);
                // Re-save the metadata - ensure directory exists first
                let component_metadata_dir = db_path.join(component_id.to_string());
                if let Err(err) = std::fs::create_dir_all(&component_metadata_dir) {
                    warn!(
                        ?err,
                        ?component_id,
                        "failed to create component metadata directory"
                    );
                }
                let metadata_path = component_metadata_dir.join("metadata");
                if let Err(err) = existing_meta.write(&metadata_path) {
                    warn!(
                        ?err,
                        ?component_id,
                        "failed to update timestamp source metadata"
                    );
                }
            }
            return Ok(());
        }
        info!(component.id = ?component_id.0, is_timestamp_source, "inserting");
        // Check if custom metadata was previously set (e.g., via SetComponentMetadata)
        // If so, use the existing name; otherwise fall back to the component ID
        let name = self
            .component_metadata
            .get(&component_id)
            .map(|m| m.name.clone())
            .unwrap_or_else(|| component_id.to_string());
        let mut component_metadata = ComponentMetadata {
            component_id,
            name: name.clone(),
            metadata: Default::default(),
        };
        if is_timestamp_source {
            component_metadata.set_timestamp_source(true);
        }
        let component =
            Component::create(db_path, component_id, name, schema, Timestamp(i64::MAX))?;
        // Always update metadata if this is a timestamp source, or if metadata doesn't exist yet
        // This ensures the timestamp source flag is preserved even if metadata was set earlier
        if is_timestamp_source || !self.component_metadata.contains_key(&component_id) {
            self.set_component_metadata(component_metadata, db_path)?;
        }
        self.ensure_component_creation_index(component_id, db_path)?;
        self.components.insert(component_id, component);
        Ok(())
    }

    pub fn get_component_metadata(&self, component_id: ComponentId) -> Option<&ComponentMetadata> {
        self.component_metadata.get(&component_id)
    }

    pub fn get_component(&self, component_id: ComponentId) -> Option<&Component> {
        self.components.get(&component_id)
    }

    pub fn get_msg_log(&self, id: PacketId) -> Option<&MsgLog> {
        self.msg_logs.get(&id)
    }

    pub fn set_component_metadata(
        &mut self,
        mut metadata: ComponentMetadata,
        db_path: &Path,
    ) -> Result<(), Error> {
        let component_metadata_path = db_path.join(metadata.component_id.to_string());
        std::fs::create_dir_all(&component_metadata_path)?;
        let component_metadata_path = component_metadata_path.join("metadata");

        // Preserve existing metadata flags, especially _is_timestamp_source
        // This is critical because SetComponentMetadata may be called after
        // insert_component_with_timestamp_source_flag has already set the flag
        if let Some(existing_metadata) = self.component_metadata.get(&metadata.component_id) {
            // Preserve the timestamp source flag if it was already set
            if existing_metadata.is_timestamp_source() {
                metadata.set_timestamp_source(true);
            }
            // Merge other metadata flags from existing metadata
            for (key, value) in existing_metadata.metadata.iter() {
                // Only preserve internal flags (starting with _) that aren't being overwritten
                if key.starts_with('_') && !metadata.metadata.contains_key(key) {
                    metadata.metadata.insert(key.clone(), value.clone());
                }
            }
        }
        self.update_next_component_creation_index(&metadata);

        if component_metadata_path.exists()
            && ComponentMetadata::read(&component_metadata_path)? == metadata
        {
            return Ok(());
        }
        info!(component.name= ?metadata.name, component.id = ?metadata.component_id.0, is_timestamp_source = metadata.is_timestamp_source(), "setting component metadata");
        metadata.write(&component_metadata_path)?;
        // Sync the name to the Component for better warning messages
        if let Some(component) = self.components.get(&metadata.component_id) {
            component.set_name(metadata.name.clone());
        }
        self.component_metadata
            .insert(metadata.component_id, metadata);
        Ok(())
    }

    pub fn get_or_insert_msg_log(
        &mut self,
        id: PacketId,
        db_path: &Path,
    ) -> Result<&mut MsgLog, Error> {
        Ok(match self.msg_logs.entry(id) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let msg_log = MsgLog::create(
                    db_path
                        .join("msgs")
                        .join(u16::from_le_bytes(id).to_string()),
                )?;
                entry.insert(msg_log)
            }
        })
    }

    pub fn set_msg_metadata(
        &mut self,
        id: PacketId,
        metadata: MsgMetadata,
        db_path: &Path,
    ) -> Result<(), Error> {
        let msg_log = self.get_or_insert_msg_log(id, db_path)?;
        msg_log.set_metadata(metadata)?;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ComponentSchema {
    pub prim_type: PrimType,
    pub dim: SmallVec<[usize; 4]>,
}

impl Serialize for ComponentSchema {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let schema = self.to_schema();
        schema.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for ComponentSchema {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let schema = Schema::<Vec<u64>>::deserialize(deserializer)?;
        Ok(schema.into())
    }
}

impl ComponentSchema {
    pub fn new(prim_type: PrimType, shape: &[usize]) -> Self {
        let dim = shape.into();
        ComponentSchema { prim_type, dim }
    }

    pub fn size(&self) -> usize {
        self.dim.iter().product::<usize>() * self.prim_type.size()
    }

    pub fn read(path: impl AsRef<Path>) -> Result<Self, Error> {
        let data = std::fs::read(path)?;
        Ok(postcard::from_bytes(&data)?)
    }

    fn write(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        let data = postcard::to_allocvec(&self)?;
        std::fs::write(path, data)?;
        Ok(())
    }

    pub fn to_schema(&self) -> Schema<Vec<u64>> {
        Schema::new(self.prim_type, self.shape()).expect("failed to create shape")
    }

    pub fn shape(&self) -> SmallVec<[u64; 4]> {
        self.dim.iter().map(|&x| x as u64).collect()
    }

    pub fn parse_value<'a>(&'a self, buf: &'a [u8]) -> Result<(usize, ComponentView<'a>), Error> {
        let size = self.size();
        let buf = buf
            .get(..size)
            .ok_or(Error::Impeller(impeller::error::Error::BufferOverflow))?;
        let dim = &self.dim;
        let view = match self.prim_type {
            PrimType::U8 => ComponentView::U8(
                nox::ArrayView::from_bytes_shape_unchecked(buf, dim)
                    .ok_or(Error::Impeller(impeller::error::Error::BufferOverflow))?,
            ),
            PrimType::U16 => ComponentView::U16(
                nox::ArrayView::from_bytes_shape_unchecked(buf, dim)
                    .ok_or(Error::Impeller(impeller::error::Error::BufferOverflow))?,
            ),
            PrimType::U32 => ComponentView::U32(
                nox::ArrayView::from_bytes_shape_unchecked(buf, dim)
                    .ok_or(Error::Impeller(impeller::error::Error::BufferOverflow))?,
            ),
            PrimType::U64 => ComponentView::U64(
                nox::ArrayView::from_bytes_shape_unchecked(buf, dim)
                    .ok_or(Error::Impeller(impeller::error::Error::BufferOverflow))?,
            ),
            PrimType::I8 => ComponentView::I8(
                nox::ArrayView::from_bytes_shape_unchecked(buf, dim)
                    .ok_or(Error::Impeller(impeller::error::Error::BufferOverflow))?,
            ),
            PrimType::I16 => ComponentView::I16(
                nox::ArrayView::from_bytes_shape_unchecked(buf, dim)
                    .ok_or(Error::Impeller(impeller::error::Error::BufferOverflow))?,
            ),
            PrimType::I32 => ComponentView::I32(
                nox::ArrayView::from_bytes_shape_unchecked(buf, dim)
                    .ok_or(Error::Impeller(impeller::error::Error::BufferOverflow))?,
            ),
            PrimType::I64 => ComponentView::I64(
                nox::ArrayView::from_bytes_shape_unchecked(buf, dim)
                    .ok_or(Error::Impeller(impeller::error::Error::BufferOverflow))?,
            ),
            PrimType::Bool => ComponentView::Bool(
                nox::ArrayView::from_bytes_shape_unchecked(buf, dim)
                    .ok_or(Error::Impeller(impeller::error::Error::BufferOverflow))?,
            ),
            PrimType::F32 => ComponentView::F32(
                nox::ArrayView::from_bytes_shape_unchecked(buf, dim)
                    .ok_or(Error::Impeller(impeller::error::Error::BufferOverflow))?,
            ),
            PrimType::F64 => ComponentView::F64(
                nox::ArrayView::from_bytes_shape_unchecked(buf, dim)
                    .ok_or(Error::Impeller(impeller::error::Error::BufferOverflow))?,
            ),
        };
        Ok((size, view))
    }
}

impl From<Schema<Vec<u64>>> for ComponentSchema {
    fn from(value: Schema<Vec<u64>>) -> Self {
        let prim_type = value.prim_type();
        ComponentSchema {
            prim_type,
            dim: value.shape().into(),
        }
    }
}

impl From<ComponentSchema> for Schema<Vec<u64>> {
    fn from(value: ComponentSchema) -> Self {
        value.to_schema()
    }
}

pub trait MetadataExt: Sized + Serialize + DeserializeOwned {
    fn read(path: impl AsRef<Path>) -> Result<Self, Error> {
        let data = std::fs::read(path)?;
        Ok(postcard::from_bytes(&data)?)
    }
    fn write(&self, path: impl AsRef<Path>) -> Result<(), Error> {
        let data = postcard::to_allocvec(&self)?;
        std::fs::write(path, data)?;
        Ok(())
    }
}

impl MetadataExt for EntityMetadata {}
impl MetadataExt for ComponentMetadata {}
impl MetadataExt for MsgMetadata {}

#[derive(Clone)]
pub struct Component {
    pub component_id: ComponentId,
    pub time_series: TimeSeries,
    pub schema: ComponentSchema,
}

impl Component {
    pub fn create(
        db_path: &Path,
        component_id: ComponentId,
        name: String,
        schema: ComponentSchema,
        start_timestamp: Timestamp,
    ) -> Result<Self, Error> {
        let component_path = db_path.join(component_id.to_string());
        std::fs::create_dir_all(&component_path)?;
        let component_schema_path = component_path.join("schema");
        if !component_schema_path.exists() {
            schema.write(component_schema_path)?;
        }
        let time_series = TimeSeries::create(
            component_path.clone(),
            name,
            start_timestamp,
            schema.size() as u64,
        )?;
        Ok(Component {
            component_id,
            time_series,
            schema,
        })
    }

    pub fn open(
        path: impl AsRef<Path>,
        component_id: ComponentId,
        name: String,
        schema: ComponentSchema,
        read_only: bool,
    ) -> Result<Self, Error> {
        let time_series = if read_only {
            TimeSeries::open_read_only(path, name)?
        } else {
            TimeSeries::open(path, name)?
        };
        Ok(Component {
            component_id,
            time_series,
            schema,
        })
    }

    fn as_vtable_op(&self) -> Arc<OpBuilder> {
        schema(
            self.schema.prim_type,
            &self.schema.shape(),
            component(self.component_id),
        )
    }

    fn get_nearest(&self, timestamp: Timestamp) -> Option<(Timestamp, &[u8])> {
        self.time_series.get_nearest(timestamp)
    }

    fn get_range(&self, range: &Range<Timestamp>) -> Option<(&[Timestamp], &[u8])> {
        self.time_series.get_range(range)
    }

    fn sync_all(&self) -> Result<(), Error> {
        self.time_series.sync_all()
    }

    /// Returns the raw start_timestamp from the index file header.
    pub fn index_extra(&self) -> &Timestamp {
        self.time_series.index_extra()
    }

    /// Update the human-readable name for this component.
    ///
    /// This is used to provide better context in warning messages.
    pub fn set_name(&self, name: String) {
        self.time_series.set_name(name);
    }
}

#[cfg(feature = "grpc")]
#[derive(Debug)]
pub(crate) enum ComponentRowApplyError {
    TimeTravel(ComponentId),
    Internal(Error),
}

pub(crate) struct DBSink<'a> {
    pub(crate) components: &'a HashMap<ComponentId, Component>,
    pub(crate) component_metadata: &'a HashMap<ComponentId, ComponentMetadata>,
    pub(crate) last_updated: &'a AtomicCell<Timestamp>,
    pub(crate) earliest_timestamp: &'a AtomicCell<Timestamp>,
    pub(crate) sunk_new_time_series: bool,
    pub(crate) table_received: Timestamp,
    /// Set of component IDs replicated from a followed source.
    /// When a non-follower writes to one of these, we warn.
    pub(crate) followed_components: &'a RwLock<HashSet<ComponentId>>,
    /// Fast-path: skip the lock when no followed components exist.
    pub(crate) has_followed_components: bool,
    /// True when the writer is the follower itself (suppresses the warning).
    pub(crate) is_follower: bool,
    /// Tracks the maximum timestamp seen across all apply_value calls in this
    /// batch. Flushed once via `flush_timestamps()` after the batch completes,
    /// avoiding per-component `wake_all()` overhead.
    batch_max_ts: Timestamp,
    /// Tracks the minimum nonzero timestamp seen in this batch (timestamp 0 is
    /// the init-message sentinel).
    batch_min_ts: Timestamp,
    batch_has_ts: bool,
}

impl DBSink<'_> {
    /// Flush the accumulated max/min timestamps to the shared atomics.
    /// Call once after `table.sink()` instead of per-component.
    pub(crate) fn flush_timestamps(&self) {
        if self.batch_has_ts {
            self.last_updated.update_max(self.batch_max_ts);
            if self.batch_min_ts.0 < i64::MAX {
                self.earliest_timestamp.update_min(self.batch_min_ts);
            }
        }
    }

    fn apply_buf(
        &mut self,
        component_id: ComponentId,
        value_buf: &[u8],
        timestamp: Option<Timestamp>,
    ) -> Result<(), Error> {
        let _span = tracing::trace_span!("apply_value", %component_id).entered();
        if !self.is_follower
            && self.has_followed_components
            && self
                .followed_components
                .read()
                .is_ok_and(|f| f.contains(&component_id))
        {
            warn!(
                component_id = ?component_id,
                "component is being written by both the followed source and a local connection; \
                 this may result in data corruption if not intentionally done"
            );
        }
        let implicit_timestamp = timestamp.is_none();
        let mut timestamp = timestamp.unwrap_or(self.table_received);
        let Some(component) = self.components.get(&component_id) else {
            return Err(Error::ComponentNotFound(component_id));
        };
        if self.is_follower
            && component
                .time_series
                .latest()
                .is_some_and(|(last_ts, _)| timestamp <= *last_ts)
        {
            return Ok(());
        }
        let time_series_empty = component.time_series.index().is_empty();
        if let Err(err) = component.time_series.push_buf(timestamp, value_buf) {
            match err {
                Error::TimeTravel if implicit_timestamp => {
                    let mut attempts = 0u8;
                    loop {
                        if let Some((last_ts, _)) = component.time_series.latest() {
                            timestamp = Timestamp(last_ts.0.saturating_add(1));
                        } else {
                            timestamp = self.table_received;
                        }
                        match component.time_series.push_buf(timestamp, value_buf) {
                            Ok(()) => break,
                            Err(Error::TimeTravel) if attempts < 8 => {
                                attempts = attempts.saturating_add(1);
                            }
                            Err(e) => return Err(e),
                        }
                    }
                }
                other => return Err(other),
            }
        }
        if time_series_empty {
            debug!("sunk new time series for component {}", component_id);
            self.sunk_new_time_series = true;
        }
        let is_ts_source = self
            .component_metadata
            .get(&component_id)
            .map(|m| m.is_timestamp_source())
            .unwrap_or(false);
        if !is_ts_source {
            if timestamp > self.batch_max_ts {
                self.batch_max_ts = timestamp;
            }
            if timestamp.0 != 0 && timestamp < self.batch_min_ts {
                self.batch_min_ts = timestamp;
            }
            self.batch_has_ts = true;
        }
        Ok(())
    }
}

impl Decomponentize for DBSink<'_> {
    type Error = Error;
    fn apply_value(
        &mut self,
        component_id: ComponentId,
        value: impeller::types::ComponentView<'_>,
        timestamp: Option<Timestamp>,
    ) -> Result<(), Error> {
        self.apply_buf(component_id, value.as_bytes(), timestamp)
    }
}

pub struct Server {
    pub listener: TcpListener,
    pub db: Arc<DB>,
}

impl Server {
    pub fn new(path: impl AsRef<Path>, addr: SocketAddr) -> Result<Server, Error> {
        let path = path.as_ref();
        info!(?addr, "listening with path {:?}", path.display());
        let listener = TcpListener::bind(addr)?;
        Server::from_listener(listener, path)
    }

    pub fn new_read_only(path: impl AsRef<Path>, addr: SocketAddr) -> Result<Server, Error> {
        let path = path.as_ref();
        info!(?addr, "listening read-only with path {:?}", path.display());
        let listener = TcpListener::bind(addr)?;
        Server::from_listener_read_only(listener, path)
    }

    pub fn from_listener(listener: TcpListener, path: impl AsRef<Path>) -> Result<Server, Error> {
        let path = path.as_ref().to_path_buf();
        let db = if path.exists() {
            DB::open(path)?
        } else {
            DB::create(path)?
        };
        let db = Arc::new(db);
        Ok(Server { listener, db })
    }

    /// Serve an existing database. Does not create a database when `path` is missing.
    pub fn from_listener_read_only(
        listener: TcpListener,
        path: impl AsRef<Path>,
    ) -> Result<Server, Error> {
        let db = Arc::new(DB::open_read_only(path.as_ref().to_path_buf())?);
        Ok(Server { listener, db })
    }

    pub async fn run(self) -> Result<(), Error> {
        let Self { listener, db } = self;
        let addr = listener.local_addr()?;
        let udp_db = db.clone();
        stellarator::struc_con::stellar(move || Self::handle_udp(addr, udp_db));
        loop {
            let stream = listener.accept().await?;
            let conn_db = db.clone();
            stellarator::struc_con::stellar(move || handle_conn(stream, conn_db));
        }
    }

    pub async fn handle_udp(addr: SocketAddr, db: Arc<DB>) -> Result<(), Error> {
        let socket = UdpSocket::bind(addr)?;
        let (rx, tx) = socket.split();
        let rx = PacketStream::new(rx).with_max_len(MAX_PACKET_LEN);
        let tx = Arc::new(Mutex::new(PacketSink::new(tx)));
        handle_conn_inner(tx, rx, db, None).await?;
        Ok(())
    }
}

/// Upper bound on a single inbound packet. Large asset uploads (e.g. skybox
/// cubemaps, several MB) arrive as one [`StoreAsset`] message, so the
/// per-connection read buffer grows on demand; this caps that growth to bound
/// memory and reject malformed/hostile length prefixes.
const MAX_PACKET_LEN: usize = 256 * 1024 * 1024;

async fn run_until_cancelled<F, T>(
    cancel: Option<&stellarator::util::CancelToken>,
    fut: F,
) -> Option<T>
where
    F: std::future::Future<Output = T>,
{
    match cancel {
        Some(cancel) => {
            if cancel.is_cancelled() {
                return None;
            }
            futures_lite::future::race(async { Some(fut.await) }, async {
                cancel.wait().await;
                None
            })
            .await
        }
        None => Some(fut.await),
    }
}

fn finish_stream_result(
    result: Result<(), Error>,
    conn_cancel: Option<&stellarator::util::CancelToken>,
    stream_name: &'static str,
) {
    match result {
        Ok(()) => {}
        Err(Error::WriteTimeout) => {
            warn!(
                stream = stream_name,
                "stream write timed out; closing connection"
            );
            if let Some(cancel) = conn_cancel {
                cancel.cancel();
            }
        }
        Err(err) if err.is_stream_closed() => {
            if let Some(cancel) = conn_cancel {
                cancel.cancel();
            }
        }
        Err(err) => {
            warn!(?err, stream = stream_name, "error streaming data");
        }
    }
}

pub async fn handle_conn(stream: TcpStream, db: Arc<DB>) {
    let (rx, tx) = stream.split();
    let tcp = rx.inner().clone();
    let rx = PacketStream::new(rx).with_max_len(MAX_PACKET_LEN);
    let tx = Arc::new(Mutex::new(PacketSink::new(tx)));
    let conn_cancel = stellarator::util::CancelToken::new();
    let _conn_cancel_guard = conn_cancel.clone().drop_guard();
    match handle_conn_inner(tx, rx, db, Some(conn_cancel.clone())).await {
        Ok(_) => {}
        Err(err) if err.is_stream_closed() => {}
        Err(err) => {
            warn!(?err, "error handling stream")
        }
    }
    conn_cancel.cancel();
    let _ = tcp.shutdown(std::net::Shutdown::Both);
}

async fn handle_conn_inner<A: AsyncRead + AsyncWrite + Send + Sync + 'static>(
    mut tx: Arc<Mutex<PacketSink<OwnedWriter<A>>>>,
    mut rx: PacketStream<OwnedReader<A>>,
    db: Arc<DB>,
    conn_cancel: Option<stellarator::util::CancelToken>,
) -> Result<(), Error> {
    let _conn_span = tracing::info_span!("handle_conn").entered();
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    let mut resp_pkt = LenPacket::new(PacketTy::Msg, [0, 0], RESPONSE_PACKET_CAPACITY);
    let mut silent = false;
    loop {
        // `next_grow` lets the buffer grow past its initial 8 MiB for large
        // asset uploads; `with_max_len` above bounds that growth.
        let Some(pkt) = run_until_cancelled(conn_cancel.as_ref(), rx.next_grow(buf)).await else {
            return Ok(());
        };
        let pkt = pkt?;
        let req_id = pkt.req_id();
        let mut pkt_tx = PacketTx {
            req_id,
            tx,
            pkt: Some(resp_pkt),
            silent,
        };
        let result = handle_packet(&pkt, &db, &mut pkt_tx, silent, conn_cancel.clone()).await;
        buf = pkt.into_buf().into_inner();
        match result {
            Ok(PacketAction::Continue) => {}
            Ok(PacketAction::SetSilent(new_silent)) => {
                silent = new_silent;
            }
            Ok(PacketAction::StartFollowStream {
                target_packet_size,
                indexed,
                req_id: follow_req_id,
            }) => {
                // The connection is now dedicated to the follow stream.
                // Take back ownership of the tx Arc and hold the lock for
                // the lifetime of the follow stream.
                let follow_tx = pkt_tx.tx;
                let sink = follow_tx.lock().await;
                info!("connection entering follow-stream mode");
                follow_stream::handle_follow_stream(
                    db,
                    sink.writer(),
                    target_packet_size,
                    follow_req_id,
                    indexed,
                )
                .await?;
                return Ok(());
            }
            Err(Error::WriteTimeout) => return Ok(()),
            Err(err) if err.is_stream_closed() => {}
            Err(err) => {
                debug!(?err, "error handling packet");
                if silent {
                    resp_pkt = pkt_tx.pkt.expect("len pkt taken and not given back");
                    tx = pkt_tx.tx;
                    continue;
                }
                if let Err(err) = pkt_tx
                    .send_msg(&ErrorResponse {
                        description: err.to_string(),
                    })
                    .await
                {
                    warn!(?err, "error sending err resp");
                    if matches!(err, Error::WriteTimeout) {
                        return Ok(());
                    }
                }
            }
        }
        resp_pkt = pkt_tx.pkt.expect("len pkt taken and not given back");
        tx = pkt_tx.tx;
    }
}

/// Action returned by [`handle_packet`] to signal whether the connection
/// should continue its normal read loop or switch to a special mode.
enum PacketAction {
    Continue,
    SetSilent(bool),
    /// Transition the connection into follow-stream mode.
    StartFollowStream {
        target_packet_size: u32,
        indexed: bool,
        req_id: u8,
    },
}

pub struct PacketTx<A: AsyncWrite + 'static> {
    req_id: RequestId,
    tx: Arc<Mutex<PacketSink<OwnedWriter<A>>>>,
    pkt: Option<LenPacket>,
    silent: bool,
}

impl<A: AsyncWrite + 'static> Clone for PacketTx<A> {
    fn clone(&self) -> Self {
        Self {
            req_id: self.req_id,
            tx: self.tx.clone(),
            pkt: self.pkt.clone(),
            silent: self.silent,
        }
    }
}

pub(crate) async fn send_with_timeout<A: AsyncWrite>(
    tx: &Arc<Mutex<PacketSink<A>>>,
    pkt: LenPacket,
) -> Result<LenPacket, Error> {
    let tx = tx.lock().await;
    send_locked_with_timeout(&tx, pkt).await
}

async fn send_locked_with_timeout<A: AsyncWrite>(
    tx: &PacketSink<A>,
    pkt: LenPacket,
) -> Result<LenPacket, Error> {
    enum SendOutcome {
        Sent(stellarator::BufResult<(), LenPacket>),
        TimedOut,
    }

    let send = async { SendOutcome::Sent(tx.send(pkt).await) };
    let timeout = async {
        stellarator::sleep(TX_WRITE_TIMEOUT).await;
        SendOutcome::TimedOut
    };

    match futures_lite::future::race(send, timeout).await {
        SendOutcome::Sent((Ok(()), pkt)) => Ok(pkt),
        SendOutcome::Sent((Err(err), _pkt)) => Err(Error::from(err)),
        SendOutcome::TimedOut => Err(Error::WriteTimeout),
    }
}

impl<A: AsyncWrite + 'static> PacketTx<A> {
    pub async fn send_msg<M: Msg>(&mut self, msg: &M) -> Result<(), Error> {
        let req_id = self.req_id;
        self.send_with_builder(|pkt| {
            let header = PacketHeader {
                packet_ty: impeller::types::PacketTy::Msg,
                id: M::ID,
                req_id,
            };
            pkt.as_mut_packet().header = header;
            pkt.clear();
            postcard::serialize_with_flavor(&msg, pkt).map_err(Error::from)
        })
        .await
    }

    pub async fn send_with_builder(
        &mut self,
        builder: impl FnOnce(&mut LenPacket) -> Result<(), Error> + '_,
    ) -> Result<(), Error> {
        if self.silent {
            return Ok(());
        }
        let mut pkt = self.pkt.take().expect("missing len pkt");
        pkt.clear();
        if let Err(err) = builder(&mut pkt) {
            self.pkt = Some(pkt);
            return Err(err);
        }
        pkt.as_mut_packet().header.req_id = self.req_id;
        match send_with_timeout(&self.tx, pkt).await {
            Ok(pkt) => {
                self.pkt = Some(pkt);
                Ok(())
            }
            Err(err) => {
                self.pkt = Some(LenPacket::new(
                    PacketTy::Msg,
                    [0, 0],
                    RESPONSE_PACKET_CAPACITY,
                ));
                Err(err)
            }
        }
    }

    pub async fn send_time_series(
        &mut self,
        id: PacketId,
        timestamps: &[Timestamp],
        data: &[u8],
    ) -> Result<(), Error> {
        let req_id = self.req_id;
        self.send_with_builder(|pkt| {
            let header = PacketHeader {
                packet_ty: impeller::types::PacketTy::TimeSeries,
                id,
                req_id,
            };
            pkt.as_mut_packet().header = header;
            pkt.clear();
            pkt.extend_from_slice(&(timestamps.len() as u64).to_le_bytes());
            pkt.extend_from_slice(timestamps.as_bytes());
            pkt.extend_from_slice(data);
            Ok(())
        })
        .await
    }
}

fn silent_connection_ignores_msg(id: PacketId) -> bool {
    [
        UdpUnicast::ID,
        Stream::ID,
        GetSchema::ID,
        GetTimeSeries::ID,
        GetTimeSeriesPredecessor::ID,
        GetComponentMetadata::ID,
        DumpMetadata::ID,
        DumpSchema::ID,
        DumpTimeRanges::ID,
        SubscribeLastUpdated::ID,
        GetEarliestTimestamp::ID,
        GetDbSettings::ID,
        SQLQuery::ID,
        SparklineQuery::ID,
        PlotOverviewQuery::ID,
        MsgStream::ID,
        FixedRateMsgStream::ID,
        GetMsgMetadata::ID,
        GetMsgs::ID,
        VTableStream::ID,
        UdpVTableStream::ID,
        FollowStream::ID,
        TimestampedMsgStream::ID,
    ]
    .contains(&id)
}

async fn handle_packet<A: AsyncWrite + Send + Sync + 'static>(
    pkt: &Packet<Slice<Vec<u8>>>,
    db: &Arc<DB>,
    tx: &mut PacketTx<A>,
    silent: bool,
    conn_cancel: Option<stellarator::util::CancelToken>,
) -> Result<PacketAction, Error> {
    let _pkt_span = tracing::info_span!("handle_packet").entered();
    trace!(?pkt, "handling pkt");

    if let Packet::Msg(m) = pkt {
        if m.id == ConnectionSettings::ID {
            let settings = m.parse::<ConnectionSettings>()?;
            trace!(silent = settings.silent, "connection settings updated");
            return Ok(PacketAction::SetSilent(settings.silent));
        }
        if silent && silent_connection_ignores_msg(m.id) {
            trace!(id = ?m.id, "ignoring reply-producing message on silent connection");
            return Ok(PacketAction::Continue);
        }
    }

    match &pkt {
        Packet::Msg(m) if m.id == VTableMsg::ID => {
            let vtable = m.parse::<VTableMsg>()?;
            db.insert_vtable(vtable)?;
        }
        Packet::Msg(m) if m.id == UdpUnicast::ID => {
            let udp_broadcast = m.parse::<UdpUnicast>()?;
            let db = db.clone();
            let addr = udp_broadcast
                .addr
                .to_socket_addrs()?
                .next()
                .ok_or_else(|| {
                    Error::Io(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        "missing socket ip",
                    ))
                })?;
            handle_unicast_stream(addr, udp_broadcast.stream, db);
        }
        Packet::Msg(m) if m.id == Stream::ID => {
            let stream = m.parse::<Stream>()?;
            let tx = tx.tx.clone();
            let db = db.clone();
            handle_stream(tx, stream, db, m.req_id, conn_cancel);
        }
        Packet::Msg(m) if m.id == SetStreamFilter::ID => {
            let filter = m.parse::<SetStreamFilter>()?;
            db.with_state_mut(|state| {
                if let Some(live) = state.real_time_stream_filters.get(&filter.id) {
                    live.set(filter.component_ids.clone(), filter.frequency);
                }
                state
                    .pending_real_time_stream_filters
                    .insert(filter.id, (filter.component_ids, filter.frequency));
            });
        }
        Packet::Msg(m) if m.id == SetStreamState::ID => {
            let set_stream_state = m.parse::<SetStreamState>()?;
            let stream_id = set_stream_state.id;
            db.with_state(|s| {
                let Some(state) = s.streams.get(&stream_id) else {
                    return Err(Error::StreamNotFound(stream_id));
                };
                debug!(msg = ?set_stream_state, "set_stream_state received");
                if let Some(playing) = set_stream_state.playing {
                    state.set_playing(playing);
                }
                if let Some(timestamp) = set_stream_state.timestamp {
                    state.set_timestamp(timestamp);
                }
                if let Some(frequency) = set_stream_state.frequency {
                    state.set_frequency(frequency);
                }
                if let Some(time_step) = set_stream_state.time_step {
                    state.set_time_step(time_step);
                }
                Ok(())
            })?;
        }
        Packet::Msg(m) if m.id == GetSchema::ID => {
            let get_schema = m.parse::<GetSchema>()?;
            let schema = db.with_state(|state| {
                state
                    .components
                    .iter()
                    .filter(|(component_id, _)| *component_id == &get_schema.component_id)
                    .map(|(_, component)| component.schema.to_schema())
                    .next()
                    .ok_or(Error::ComponentNotFound(get_schema.component_id))
            })?;
            tx.send_msg(&SchemaMsg(schema)).await?;
        }
        Packet::Msg(m) if m.id == GetTimeSeries::ID => {
            let get_time_series = m.parse::<GetTimeSeries>()?;
            let GetTimeSeries {
                component_id,
                range,
                limit,
                id,
            } = get_time_series;
            let component = db.with_state(|state| {
                let Some(component) = state.components.get(&component_id) else {
                    return Err(Error::ComponentNotFound(component_id));
                };
                Ok(component.clone())
            })?;
            let Some((timestamps, data)) = component.get_range(&range) else {
                tx.send_time_series(id, &[], &[]).await?;
                return Ok(PacketAction::Continue);
            };
            let size = component.schema.size();
            let (timestamps, data) = if let Some(limit) = limit {
                let len = timestamps.len().min(limit);
                (&timestamps[..len], &data[..len * size])
            } else {
                (timestamps, data)
            };
            tx.send_time_series(id, timestamps, data).await?;
        }
        Packet::Msg(m) if m.id == GetTimeSeriesPredecessor::ID => {
            let request = m.parse::<GetTimeSeriesPredecessor>()?;
            let component = db.with_state(|state| {
                state
                    .components
                    .get(&request.component_id)
                    .cloned()
                    .ok_or(Error::ComponentNotFound(request.component_id))
            })?;
            if let Some((timestamp, data)) =
                component.time_series.get_at_or_before(request.timestamp)
            {
                tx.send_time_series(request.id, &[timestamp], data).await?;
            } else {
                tx.send_time_series(request.id, &[], &[]).await?;
            }
        }
        Packet::Msg(m) if m.id == SetComponentMetadata::ID => {
            let SetComponentMetadata(metadata) = m.parse::<SetComponentMetadata>()?;
            db.set_component_metadata(metadata)?;
        }
        Packet::Msg(m) if m.id == GetComponentMetadata::ID => {
            let GetComponentMetadata { component_id } = m.parse::<GetComponentMetadata>()?;

            tx.send_with_builder(|pkt| {
                let header = PacketHeader {
                    packet_ty: impeller::types::PacketTy::Msg,
                    id: ComponentMetadata::ID,
                    req_id: m.req_id,
                };
                pkt.as_mut_packet().header = header;
                pkt.clear();
                db.with_state(|state| {
                    let Some(metadata) = state.component_metadata.get(&component_id) else {
                        return Err(Error::ComponentNotFound(component_id));
                    };
                    postcard::serialize_with_flavor(&metadata, pkt).map_err(Error::from)
                })
            })
            .await?;
        }

        Packet::Msg(m) if m.id == DumpMetadata::ID => {
            let msg = db.with_state(|state| {
                let component_metadata = state.component_metadata.values().cloned().collect();

                let msg_metadata = state
                    .msg_logs
                    .values()
                    .flat_map(|m| m.metadata())
                    .cloned()
                    .collect();
                DumpMetadataResp {
                    component_metadata,
                    msg_metadata,
                    db_config: state.db_config.clone(),
                }
            });
            tx.send_msg(&msg).await?;
        }
        Packet::Msg(m) if m.id == DumpSchema::ID => {
            let msg = db.with_state(|state| {
                let schemas = state
                    .components
                    .values()
                    .map(|c| (c.component_id, c.schema.to_schema()))
                    .collect();
                let start_timestamps = state
                    .components
                    .values()
                    .map(|c| {
                        let ts = *c.time_series.index_extra();
                        (c.component_id, ts)
                    })
                    .collect();
                DumpSchemaResp {
                    schemas,
                    start_timestamps,
                }
            });

            tx.send_msg(&msg).await?;
        }
        Packet::Msg(m) if m.id == DumpTimeRanges::ID => {
            let msg = db.with_state(|state| {
                let ranges = state
                    .components
                    .values()
                    .filter_map(|c| {
                        let timestamps = c.time_series.timestamps();
                        let (&min, &max) = (timestamps.first()?, timestamps.last()?);
                        Some((
                            c.component_id,
                            ComponentTimeRange {
                                min,
                                max,
                                count: timestamps.len() as u64,
                            },
                        ))
                    })
                    .collect();
                DumpTimeRangesResp { ranges }
            });
            tx.send_msg(&msg).await?;
        }

        Packet::Msg(m) if m.id == SubscribeLastUpdated::ID => {
            let mut tx = tx.clone();
            let db = db.clone();
            // Read before spawning, so a change made before the task starts is still pushed.
            let mut last_config_gen = db.db_config_gen.latest();
            stellarator::spawn(async move {
                let result = run_until_cancelled(conn_cancel.as_ref(), async {
                    loop {
                        let last_updated = db.last_updated.latest();
                        // Push a fresh DbConfig whenever it changed (metadata patch
                        // or asset write) so passive clients reload/re-mirror without
                        // polling — asset bytes can change under an unchanged
                        // `schematic.active` (RFD #724).
                        let config_gen = db.db_config_gen.latest();
                        if config_gen != last_config_gen {
                            last_config_gen = config_gen;
                            tx.send_msg(&db.client_db_config()).await?;
                        }
                        tx.send_msg(&LastUpdated(last_updated)).await?;
                        // Wake on any change (not only increase) so rolling windows
                        // track correctly, or on a config change so the push above
                        // fires without waiting for the next data tick.
                        let last_seen_gen = last_config_gen;
                        futures_lite::future::race(
                            db.last_updated.wait_for(|time| time != last_updated),
                            db.db_config_gen.wait_for(move |cur| cur != last_seen_gen),
                        )
                        .await;
                    }
                })
                .await;
                if let Some(result) = result {
                    finish_stream_result(result, conn_cancel.as_ref(), "subscribe_last_updated");
                }
            });
        }
        Packet::Msg(m) if m.id == SetDbConfig::ID => {
            let update = m.parse::<SetDbConfig>()?;
            // A rejected patch (read-only follower guarding its replicated
            // asset pointers) is logged but must not drop the connection; the
            // echoed config lets the client observe the actual state. A fully
            // read-only database reports `Error::ReadOnly` like other writes.
            if let Err(err) = db.apply_set_db_config_from_client(update) {
                if matches!(err, Error::ReadOnly) {
                    return Err(err);
                }
                tracing::warn!(?err, "rejected db config patch");
            }
            tx.send_msg(&db.client_db_config()).await?;
        }
        Packet::Msg(m) if m.id == StoreAsset::ID => {
            let StoreAsset { key, bytes } = m.parse::<StoreAsset>()?;
            db.ensure_writable()?;
            // A bad/unwritable asset (or a read-only follower rejecting the
            // write) is logged but must not drop the connection.
            match db.store_asset_from_client(&key, &bytes) {
                Ok(()) => {
                    tracing::info!(asset = %key, len = bytes.len(), "stored uploaded asset")
                }
                Err(err) => {
                    tracing::warn!(asset = %key, ?err, "failed to store uploaded asset")
                }
            }
        }
        Packet::Msg(m) if m.id == GetEarliestTimestamp::ID => {
            tx.send_msg(&EarliestTimestamp(db.earliest_timestamp.latest()))
                .await?;
        }
        Packet::Msg(m) if m.id == GetDbSettings::ID => {
            tx.send_msg(&db.client_db_config()).await?;
        }
        Packet::Table(table) => {
            db.ensure_writable()?;
            let _table_span = tracing::info_span!("sink_table").entered();
            trace!(table.len = table.buf.len(), "sinking table");
            let table_id = table.id;
            let table_buf_len = table.buf.len();
            if let Err(err) = db.with_state(|state| {
                let mut sink = DBSink {
                    components: &state.components,
                    component_metadata: &state.component_metadata,
                    last_updated: &db.last_updated,
                    earliest_timestamp: &db.earliest_timestamp,
                    sunk_new_time_series: false,
                    table_received: db.apply_implicit_timestamp(),
                    followed_components: &db.followed_components,
                    has_followed_components: db
                        .has_followed_components
                        .load(std::sync::atomic::Ordering::Acquire),
                    is_follower: false,
                    batch_max_ts: Timestamp(i64::MIN),
                    batch_min_ts: Timestamp(i64::MAX),
                    batch_has_ts: false,
                };
                table.sink(&state.vtable_registry, &mut sink)??;
                sink.flush_timestamps();
                if sink.sunk_new_time_series {
                    db.vtable_gen.fetch_add(1, atomic::Ordering::SeqCst);
                }
                Ok::<_, Error>(())
            }) {
                debug!(?err, ?table_id, table_buf_len, "error sinking table packet");
                return Err(err);
            }
        }

        Packet::Msg(m) if m.id == SQLQuery::ID => {
            let SQLQuery(query) = m.parse::<SQLQuery>()?;
            let db = db.clone();
            let mut tx = tx.clone();
            stellarator::spawn(async move {
                let Some(result) = run_until_cancelled(conn_cancel.as_ref(), async {
                    let (tokio_tx, rx) = thingbuf::mpsc::channel::<Vec<u8>>(4);
                    let res = stellarator::struc_con::tokio_spawn(move |_| async move {
                        let mut ctx = db.as_session_context()?;
                        db.insert_views(&mut ctx).await?;
                        let df = ctx.sql(&query).await?;
                        let mut stream = df.execute_stream().await?;

                        while let Some(batch) = stream.next().await {
                            let batch = batch?;
                            let mut buf = vec![];
                            let mut writer = ::arrow::ipc::writer::StreamWriter::try_new(
                                &mut buf,
                                batch.schema_ref(),
                            )?;
                            writer.write(&batch)?;
                            writer.finish()?;
                            if tokio_tx.send(buf).await.is_err() {
                                break;
                            }
                        }
                        Ok::<_, Error>(())
                    })
                    .join();
                    while let Some(batch) = rx.recv().await {
                        tx.send_msg(&ArrowIPC {
                            batch: Some(Cow::Owned(batch)),
                        })
                        .await?;
                    }
                    res.await??;
                    tx.send_msg(&ArrowIPC { batch: None }).await?;
                    Ok::<_, Error>(())
                })
                .await
                else {
                    return;
                };
                match result {
                    Ok(()) => {}
                    Err(Error::WriteTimeout) => {
                        finish_stream_result(
                            Err(Error::WriteTimeout),
                            conn_cancel.as_ref(),
                            "sql_query",
                        );
                    }
                    Err(err) if err.is_stream_closed() => {
                        finish_stream_result(Err(err), conn_cancel.as_ref(), "sql_query");
                    }
                    Err(err) => {
                        debug!(?err, "error handling sql query");
                        if let Err(send_err) = tx
                            .send_msg(&ErrorResponse {
                                description: err.to_string(),
                            })
                            .await
                        {
                            finish_stream_result(Err(send_err), conn_cancel.as_ref(), "sql_query");
                        }
                    }
                }
            });
        }
        Packet::Msg(m) if m.id == SparklineQuery::ID => {
            let query = m.parse::<SparklineQuery>()?;
            let table_name = query.table_name;
            let max_points = query.max_points as usize;

            // Find the component matching this table name
            let result = db.with_state(|state| {
                for component in state.components.values() {
                    // Skip components without metadata instead of returning None,
                    // which would abort the search and miss other valid components
                    let Some(component_metadata) =
                        state.component_metadata.get(&component.component_id)
                    else {
                        continue;
                    };
                    let component_name = eql::sql_table_name(&component_metadata.name);

                    if component_name == table_name {
                        // Get the raw data as byte slices
                        let time_bytes = component.time_series.index().data();
                        let value_bytes = component.time_series.data().data();

                        // Get the number of data points
                        let timestamp_size = std::mem::size_of::<Timestamp>();
                        let num_points = time_bytes.len() / timestamp_size;

                        if num_points == 0 {
                            return Some((vec![], vec![]));
                        }

                        // Convert timestamps to i64 array
                        let times: Vec<i64> = (0..num_points)
                            .map(|i| {
                                let offset = i * timestamp_size;
                                let bytes: [u8; 8] = time_bytes[offset..offset + 8]
                                    .try_into()
                                    .unwrap_or([0u8; 8]);
                                i64::from_le_bytes(bytes)
                            })
                            .collect();

                        // Extract scalar values from the data column
                        // For vector types, we take just the first element
                        let element_size = component.time_series.element_size();
                        let dim: usize = component.schema.dim.iter().product();
                        let scalar_size = element_size / dim.max(1);

                        let prim_type = component.schema.prim_type;
                        let values: Vec<f64> = (0..num_points)
                            .map(|i| {
                                let offset = i * element_size;
                                if offset + scalar_size > value_bytes.len() {
                                    return f64::NAN;
                                }
                                crate::utils::read_prim_as_f64(prim_type, value_bytes, offset)
                            })
                            .collect();

                        return Some((times, values));
                    }
                }
                None
            });

            match result {
                Some((times, values)) => {
                    // Apply LTTB downsampling
                    let (ds_times, ds_values) =
                        crate::arrow::lttb::lttb_downsample_arrays(&times, &values, max_points);

                    // Build Arrow RecordBatch
                    use ::arrow::array::{Float64Array, TimestampMicrosecondArray};
                    use ::arrow::datatypes::{DataType, Field, Schema, TimeUnit};
                    use ::arrow::record_batch::RecordBatch;

                    let time_array = TimestampMicrosecondArray::from(ds_times);
                    let value_array = Float64Array::from(ds_values);

                    let schema = Arc::new(Schema::new(vec![
                        Field::new(
                            "time",
                            DataType::Timestamp(TimeUnit::Microsecond, None),
                            false,
                        ),
                        Field::new("value", DataType::Float64, true),
                    ]));

                    let batch = RecordBatch::try_new(
                        schema.clone(),
                        vec![Arc::new(time_array), Arc::new(value_array)],
                    )
                    .map_err(Error::Arrow)?;

                    // Serialize to Arrow IPC
                    let mut buf = vec![];
                    let mut writer =
                        ::arrow::ipc::writer::StreamWriter::try_new(&mut buf, &schema)?;
                    writer.write(&batch)?;
                    writer.finish()?;

                    tx.send_msg(&ArrowIPC {
                        batch: Some(Cow::Owned(buf)),
                    })
                    .await?;
                }
                None => {
                    // Table not found - send empty result
                    use ::arrow::datatypes::{DataType, Field, Schema, TimeUnit};
                    use ::arrow::record_batch::RecordBatch;

                    let schema = Arc::new(Schema::new(vec![
                        Field::new(
                            "time",
                            DataType::Timestamp(TimeUnit::Microsecond, None),
                            false,
                        ),
                        Field::new("value", DataType::Float64, true),
                    ]));

                    let batch = RecordBatch::new_empty(schema.clone());

                    let mut buf = vec![];
                    let mut writer =
                        ::arrow::ipc::writer::StreamWriter::try_new(&mut buf, &schema)?;
                    writer.write(&batch)?;
                    writer.finish()?;

                    tx.send_msg(&ArrowIPC {
                        batch: Some(Cow::Owned(buf)),
                    })
                    .await?;
                }
            }

            // Send completion marker
            tx.send_msg(&ArrowIPC { batch: None }).await?;
        }
        Packet::Msg(m) if m.id == PlotOverviewQuery::ID => {
            let query = m.parse::<PlotOverviewQuery>()?;
            let PlotOverviewQuery {
                id: request_id,
                component_id,
                range,
                max_points,
                element_index,
            } = query;

            let component = db.with_state(|state| {
                let Some(component) = state.components.get(&component_id) else {
                    return Err(Error::ComponentNotFound(component_id));
                };
                Ok(component.clone())
            })?;

            // Get the data for the requested range
            // The range is already in Timestamp format from the query
            let (timestamps, data) = match component.get_range(&range) {
                Some(result) => result,
                None => {
                    // Range out of bounds - send empty result
                    tx.send_time_series(request_id, &[], &[]).await?;
                    return Ok(PacketAction::Continue);
                }
            };

            let num_points = timestamps.len();
            if num_points == 0 {
                tx.send_time_series(request_id, &[], &[]).await?;
                return Ok(PacketAction::Continue);
            }

            // Extract values for the specified element_index
            let element_size = component.time_series.element_size();
            let dim: usize = component.schema.dim.iter().product();

            // Validate element_index is within bounds
            if element_index >= dim {
                // Invalid element_index - send empty result rather than reading wrong data
                tracing::warn!(
                    component_id = ?component_id,
                    element_index = element_index,
                    dim = dim,
                    "PlotOverviewQuery element_index out of bounds"
                );
                tx.send_time_series(request_id, &[], &[]).await?;
                return Ok(PacketAction::Continue);
            }

            let scalar_size = element_size / dim.max(1);
            let element_offset = element_index * scalar_size;

            // Convert timestamps to i64 for LTTB (Timestamp wraps i64)
            let times: Vec<i64> = timestamps.iter().map(|t| t.0).collect();

            // Extract values as f64 for the specified element
            let prim_type = component.schema.prim_type;
            let values: Vec<f64> = (0..num_points)
                .map(|i| {
                    let offset = i * element_size + element_offset;
                    if offset + scalar_size > data.len() {
                        return f64::NAN;
                    }
                    crate::utils::read_prim_as_f64(prim_type, data, offset)
                })
                .collect();

            // Apply LTTB downsampling
            let (ds_times, ds_values) =
                crate::arrow::lttb::lttb_downsample_arrays(&times, &values, max_points as usize);

            // Convert back to the format expected by the client
            let ds_timestamps: Vec<Timestamp> = ds_times.iter().map(|t| Timestamp(*t)).collect();

            // Convert f64 values back to the original type's byte representation
            // For simplicity, we'll send as f32 since that's what the plot panel uses internally
            let ds_data: Vec<u8> = ds_values
                .iter()
                .flat_map(|v| (*v as f32).to_le_bytes())
                .collect();

            tx.send_time_series(request_id, &ds_timestamps, &ds_data)
                .await?;
        }
        Packet::Msg(m) if m.id == SetMsgMetadata::ID => {
            let SetMsgMetadata { id, metadata } = m.parse::<SetMsgMetadata>()?;
            info!(
                msg.name = %metadata.name,
                msg.id = ?id,
                "setting msg metadata"
            );
            db.ensure_writable()?;
            db.with_state_mut(|s| s.set_msg_metadata(id, metadata, &db.path))?;
        }
        Packet::Msg(m) if m.id == MsgStream::ID => {
            let MsgStream { msg_id } = m.parse::<MsgStream>()?;
            let msg_log = db.msg_log_for_stream(msg_id)?;
            let req_id = m.req_id;
            let tx = tx.tx.clone();
            stellarator::spawn(async move {
                let result = run_until_cancelled(
                    conn_cancel.as_ref(),
                    handle_msg_stream(msg_id, req_id, msg_log, tx),
                )
                .await;
                if let Some(result) = result {
                    finish_stream_result(result, conn_cancel.as_ref(), "msg_stream");
                }
            });
        }
        Packet::Msg(m) if m.id == FixedRateMsgStream::ID => {
            let FixedRateMsgStream { msg_id, fixed_rate } = m.parse::<FixedRateMsgStream>()?;
            let msg_log = db.msg_log_for_stream(msg_id)?;
            let stream_state =
                db.get_or_insert_fixed_rate_state(fixed_rate.stream_id, fixed_rate.behavior);
            {
                let req_id = m.req_id;
                let tx = tx.tx.clone();
                stellarator::struc_con::stellar(move || async move {
                    let result = run_until_cancelled(
                        conn_cancel.as_ref(),
                        handle_fixed_rate_msg_stream(msg_id, req_id, msg_log, tx, stream_state),
                    )
                    .await;
                    if let Some(result) = result {
                        finish_stream_result(result, conn_cancel.as_ref(), "fixed_rate_msg_stream");
                    }
                });
            }
        }
        Packet::Msg(m) if m.id == GetMsgMetadata::ID => {
            let GetMsgMetadata { msg_id } = m.parse::<GetMsgMetadata>()?;
            let Some(metadata) =
                db.with_state(|s| s.msg_logs.get(&msg_id).and_then(|m| m.metadata().cloned()))
            else {
                return Err(Error::MsgNotFound(msg_id));
            };
            tx.send_msg(&metadata).await?;
        }
        Packet::Msg(m) if m.id == GetMsgs::ID => {
            let GetMsgs {
                msg_id,
                range,
                limit,
            } = m.parse::<GetMsgs>()?;
            let msg_log = db.with_state_mut(|s| {
                s.msg_logs
                    .get(&msg_id)
                    .ok_or(Error::MsgNotFound(msg_id))
                    .cloned()
            })?;
            let iter = msg_log.get_range(&range).map(|(t, b)| (t, b.to_vec()));
            let data = if let Some(limit) = limit {
                iter.take(limit).collect()
            } else {
                iter.collect()
            };
            tx.send_msg(&MsgBatch { data }).await?;
        }
        Packet::Msg(m) if m.id == SaveArchive::ID => {
            let SaveArchive { path, format } = m.parse()?;
            db.ensure_writable()?;
            db.save_archive(&path, format)?;
            tx.send_msg(&ArchiveSaved { path }).await?;
        }
        Packet::Msg(m) if m.id == VTableStream::ID => {
            let VTableStream { id } = m.parse::<VTableStream>()?;
            let vtable = db
                .with_state(|state| state.vtable_registry.get(&id).cloned())
                .ok_or(Error::InvalidMsgId)?;
            let db = db.clone();
            let tx = tx.tx.clone();
            let req_id = m.req_id;
            stellarator::spawn(async move {
                let result = run_until_cancelled(
                    conn_cancel.as_ref(),
                    handle_vtable_stream(id, vtable, db, tx, req_id),
                )
                .await;
                if let Some(result) = result {
                    finish_stream_result(result, conn_cancel.as_ref(), "vtable_stream");
                }
            });
        }
        Packet::Msg(m) if m.id == UdpVTableStream::ID => {
            let UdpVTableStream { id, addr } = m.parse::<UdpVTableStream>()?;
            let addr = addr.to_socket_addrs()?.next().ok_or_else(|| {
                Error::Io(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    "missing socket ip",
                ))
            })?;
            db.with_state_mut(|state| {
                // ensure idempotency
                if state.udp_vtable_streams.contains(&(addr, id)) {
                    return Ok(());
                }
                let vtable = state
                    .vtable_registry
                    .get(&id)
                    .ok_or(Error::InvalidMsgId)?
                    .clone();
                let db = db.clone();
                let req_id = m.req_id;
                stellarator::struc_con::stellar(move || async move {
                    info!("VTable streaming to udp://{}", addr);
                    let mut socket = UdpSocket::ephemeral()?;
                    socket.connect(addr);
                    let (_, tx) = socket.split();
                    let tx = Arc::new(Mutex::new(PacketSink::new(tx)));
                    handle_vtable_stream(id, vtable, db, tx, req_id).await
                });
                state.udp_vtable_streams.insert((addr, id));
                Ok::<_, Error>(())
            })?;
        }
        Packet::Msg(m) if m.id == FollowStream::ID => {
            let follow = m.parse::<FollowStream>()?;
            let indexed = match m.parse::<FollowStreamV2>() {
                Ok(extension) if extension.version == 2 => true,
                Ok(_) => return Err(Error::FollowProtocolUnsupported),
                Err(_) => false,
            };
            return Ok(PacketAction::StartFollowStream {
                target_packet_size: follow.target_packet_size,
                indexed,
                req_id: m.req_id,
            });
        }
        Packet::Msg(m) if m.id == TimestampedMsgStream::ID => {
            let stream = m.parse::<TimestampedMsgStream>()?;
            let msg_log = db.msg_log_for_stream(stream.msg_id)?;
            let req_id = m.req_id;
            let tx = tx.tx.clone();
            stellarator::spawn(async move {
                let result = run_until_cancelled(
                    conn_cancel.as_ref(),
                    handle_timestamped_msg_stream(stream.msg_id, req_id, msg_log, tx),
                )
                .await;
                if let Some(result) = result {
                    finish_stream_result(result, conn_cancel.as_ref(), "timestamped_msg_stream");
                }
            });
        }
        Packet::Msg(m) => {
            let timestamp = m.timestamp.unwrap_or_else(|| db.apply_implicit_timestamp());
            db.push_msg(timestamp, m.id, &m.buf)?
        }
        _ => {}
    }
    Ok(PacketAction::Continue)
}

pub async fn handle_msg_stream<A: AsyncWrite>(
    msg_id: PacketId,
    req_id: RequestId,
    msg_log: MsgLog,
    tx: Arc<Mutex<PacketSink<A>>>,
) -> Result<(), Error> {
    let mut pkt = LenPacket::msg(msg_id, 64).with_request_id(req_id);
    let mut seen = msg_log.cursor();
    loop {
        let (_timestamp, msg) = msg_log.next_latest(&mut seen).await;
        pkt.clear();
        pkt.extend_from_slice(&msg);
        pkt = send_with_timeout(&tx, pkt).await?;
    }
}

/// Like [`handle_msg_stream`] but uses `MsgWithTimestamp` packets so the
/// receiver gets the original source timestamp for each message.
pub async fn handle_timestamped_msg_stream<A: AsyncWrite>(
    msg_id: PacketId,
    req_id: RequestId,
    msg_log: MsgLog,
    tx: Arc<Mutex<PacketSink<A>>>,
) -> Result<(), Error> {
    let mut pkt = LenPacket::msg_with_timestamp(msg_id, Timestamp(0), 64).with_request_id(req_id);
    let mut seen = msg_log.cursor();
    loop {
        let (timestamp, msg) = msg_log.next_latest(&mut seen).await;
        pkt.clear();
        pkt.extend_from_slice(timestamp.as_bytes());
        pkt.extend_from_slice(&msg);
        pkt = send_with_timeout(&tx, pkt).await?;
    }
}

pub async fn handle_fixed_rate_msg_stream<A: AsyncWrite + Send + Sync>(
    msg_id: PacketId,
    req_id: RequestId,
    msg_log: MsgLog,
    tx: Arc<Mutex<PacketSink<A>>>,
    stream_state: Arc<FixedRateStreamState>,
) -> Result<(), Error> {
    let mut pkt = LenPacket::msg_with_timestamp(msg_id, Timestamp(0), 64).with_request_id(req_id);
    let mut last_sent_timestamp: Option<Timestamp> = None;
    let mut current_timestamp;
    loop {
        if !stream_state.wait_for_playing().await {
            return Ok(());
        }
        // Refresh after waking so scrub-while-paused renders the correct tick
        // (is_scrubbed is consumed by wait_for_playing, so we must pick up
        // the new current_tick here before using it).
        current_timestamp = stream_state.current_timestamp();
        let Some((msg_timestamp, msg)) = msg_log.get_nearest(current_timestamp) else {
            // Wait for data to arrive in the msg_log.
            // This yields to the runtime (preventing scheduler starvation) without
            // advancing the stream timestamp, so we don't skip past incoming video frames.
            let _ = msg_log
                .waiter()
                .wait_for(|| !msg_log.timestamps().is_empty())
                .await;
            continue;
        };

        if Some(msg_timestamp) == last_sent_timestamp {
            futures_lite::future::race(
                msg_log.wait(),
                futures_lite::future::race(
                    async {
                        let _ = stream_state.wait_for_next_tick(current_timestamp).await;
                    },
                    stellarator::sleep(stream_state.sleep_time()),
                ),
            )
            .await;
            continue;
        }

        {
            pkt.clear();
            pkt.extend_from_slice(msg_timestamp.as_bytes());
            pkt.extend_from_slice(&msg);
            pkt = send_with_timeout(&tx, pkt).await?;
        }
        last_sent_timestamp = Some(msg_timestamp);

        futures_lite::future::race(
            async {
                let _ = stream_state.wait_for_next_tick(current_timestamp).await;
            },
            stellarator::sleep(stream_state.sleep_time()),
        )
        .await;
    }
}

pub struct FixedRateStreamState {
    stream_id: StreamId,
    time_step: AtomicU64,
    frequency: AtomicU64,
    is_scrubbed: AtomicBool,
    current_tick: AtomicI64,
    playing_cell: PlayingCell,
    tick_notify: WaitQueue,
    driver_spawned: AtomicBool,
}

impl FixedRateStreamState {
    fn new(
        stream_id: StreamId,
        time_step: Duration,
        current_tick: Timestamp,
        frequency: u64,
    ) -> FixedRateStreamState {
        FixedRateStreamState {
            stream_id,
            time_step: AtomicU64::new(time_step.as_nanos() as u64),
            is_scrubbed: AtomicBool::new(false),
            current_tick: AtomicI64::new(current_tick.0),
            playing_cell: PlayingCell::new(true),
            frequency: AtomicU64::new(frequency),
            tick_notify: WaitQueue::new(),
            driver_spawned: AtomicBool::new(false),
        }
    }

    fn is_scrubbed(&self) -> bool {
        self.is_scrubbed.swap(false, atomic::Ordering::Relaxed)
    }

    fn set_timestamp(&self, timestamp: Timestamp) {
        self.is_scrubbed.store(true, atomic::Ordering::SeqCst);
        self.current_tick
            .store(timestamp.0, atomic::Ordering::SeqCst);
        self.playing_cell.wait_cell.wake_all();
        // Only wake tick consumers when paused (scrubbing while paused).
        // During playback, the tick driver incorporates the new position on its
        // next advance via fetch_add on the updated current_tick. Waking
        // tick_notify here while playing causes the consumer to spin because the
        // editor sends set_timestamp at its frame rate (~60 Hz), creating a
        // feedback loop that fights the tick driver.
        if !self.is_playing() {
            self.tick_notify.wake_all();
        }
    }

    fn set_frequency(&self, frequency: u64) {
        self.frequency.store(frequency, atomic::Ordering::SeqCst);
    }

    fn set_time_step(&self, time_step: Duration) {
        self.time_step
            .store(time_step.as_nanos() as u64, atomic::Ordering::SeqCst);
    }

    fn sleep_time(&self) -> Duration {
        Duration::from_micros(1_000_000 / self.frequency.load(atomic::Ordering::Relaxed))
    }

    fn current_timestamp(&self) -> Timestamp {
        Timestamp(self.current_tick.load(atomic::Ordering::Relaxed))
    }

    /// Advance the tick by a wall-clock duration scaled by the current speed.
    /// speed_ratio = time_step_us * frequency / 1_000_000 (sim-µs per real-µs).
    fn advance_tick_wall(&self, wall_elapsed: Duration) {
        let time_step_us = self.time_step.load(atomic::Ordering::Relaxed) / 1000;
        let frequency = self.frequency.load(atomic::Ordering::Relaxed);
        // advance = wall_elapsed_µs * (time_step_µs * frequency / 1_000_000)
        // Rewritten to avoid floating point: (wall_µs * ts_µs * freq) / 1_000_000
        let wall_us = wall_elapsed.as_micros() as i64;
        let advance_us = wall_us * time_step_us as i64 * frequency as i64 / 1_000_000;
        if advance_us > 0 {
            self.current_tick
                .fetch_add(advance_us, atomic::Ordering::Release);
            self.tick_notify.wake_all();
        }
    }

    async fn wait_for_next_tick(&self, last_seen: Timestamp) -> Timestamp {
        let _ = self
            .tick_notify
            .wait_for(|| self.current_timestamp() != last_seen)
            .await;
        self.current_timestamp()
    }

    fn is_playing(&self) -> bool {
        self.playing_cell.is_playing()
    }

    fn set_playing(&self, playing: bool) {
        self.playing_cell.set_playing(playing)
    }

    async fn wait_for_playing(&self) -> bool {
        self.playing_cell
            .wait_cell
            .wait_for(|| self.is_playing() || self.is_scrubbed())
            .await
            .is_ok()
    }
}

async fn run_tick_driver(state: Arc<FixedRateStreamState>) {
    #[allow(unused_assignments)]
    let mut last_advance: Option<Instant> = None;
    loop {
        // Wait for playing only (not scrubbed) -- the tick driver does not need
        // to respond to scrub events. Letting the consumer own the is_scrubbed
        // flag avoids a race where the driver consumes it first.
        if !state.playing_cell.wait().await {
            return;
        }
        // Reset the advance anchor as soon as we (re)enter playing. If we were
        // paused, we just woke from wait() and last_advance was from before the
        // pause; resetting here ensures the next elapsed doesn't include the
        // pause duration and we don't jump the playback timestamp on resume.
        last_advance = Some(Instant::now());

        let sleep_time = state.sleep_time();
        // Sleep for one tick period, interruptible by play/pause changes.
        futures_lite::future::race(
            async {
                state.playing_cell.wait_for_change().await;
            },
            stellarator::sleep(sleep_time),
        )
        .await;
        // Advance by the exact wall-clock time that elapsed since the last
        // advance, scaled by the playback speed. This produces smooth
        // timestamps regardless of cooperative-scheduling jitter: whether the
        // driver runs after 16 ms or after 150 ms, the advance is always
        // proportional to real time.
        if state.is_playing() {
            let elapsed = last_advance.unwrap().elapsed();
            state.advance_tick_wall(elapsed);
        }
        // When paused, do not reset last_advance here: the next iteration
        // blocks on wait() until resume, and we reset above when wait() returns.
    }
}

fn handle_unicast_stream(addr: SocketAddr, stream: Stream, db: Arc<DB>) {
    stellarator::struc_con::stellar(move || async move {
        info!("UDP unicasting to {}", addr);
        let mut socket = UdpSocket::ephemeral()?;
        socket.connect(addr);
        let (_, tx) = socket.split();
        let tx = Arc::new(Mutex::new(PacketSink::new(tx)));
        handle_stream(tx.clone(), stream.clone(), db.clone(), 0, None)
            .await
            .unwrap();
        Ok::<_, Error>(())
    });
}

fn handle_stream<A: AsyncWrite + 'static>(
    tx: Arc<Mutex<PacketSink<A>>>,
    stream: Stream,
    db: Arc<DB>,
    req_id: RequestId,
    conn_cancel: Option<stellarator::util::CancelToken>,
) -> stellarator::JoinHandle<()> {
    match stream.behavior {
        StreamBehavior::RealTime => stellarator::spawn(async move {
            let result = run_until_cancelled(
                conn_cancel.as_ref(),
                handle_real_time_stream(tx, req_id, db, conn_cancel.clone()),
            )
            .await;
            if let Some(result) = result {
                finish_stream_result(result, conn_cancel.as_ref(), "real_time");
            }
        }),
        StreamBehavior::FixedRate(fixed_rate) => {
            let state = Arc::new(FixedRateStreamState::new(
                stream.id,
                Duration::from_nanos(fixed_rate.timestep),
                match fixed_rate.initial_timestamp {
                    InitialTimestamp::Earliest => db.earliest_timestamp.latest(),
                    InitialTimestamp::Latest => db.last_updated.latest(),
                    InitialTimestamp::Manual(timestamp) => timestamp,
                },
                fixed_rate.frequency,
            ));
            debug!(stream.id = ?stream.id, "inserting stream");
            db.with_state_mut(|s| s.streams.insert(stream.id, state.clone()));
            // Spawn a dedicated tick driver for this stream state
            if !state.driver_spawned.swap(true, atomic::Ordering::SeqCst) {
                let driver_state = state.clone();
                stellarator::struc_con::stellar(move || run_tick_driver(driver_state));
            }
            stellarator::spawn(async move {
                let result = run_until_cancelled(
                    conn_cancel.as_ref(),
                    handle_fixed_stream(tx, req_id, state, db),
                )
                .await;
                if let Some(result) = result {
                    finish_stream_result(result, conn_cancel.as_ref(), "fixed_rate");
                }
            })
        }
        StreamBehavior::RealTimeBatched => {
            let stream_id = stream.id;
            let filter = Arc::new(RealTimeStreamFilter::new());
            db.with_state_mut(|state| {
                if let Some((component_ids, frequency)) =
                    state.pending_real_time_stream_filters.remove(&stream_id)
                {
                    filter.set(component_ids, frequency);
                }
                state
                    .real_time_stream_filters
                    .insert(stream_id, filter.clone());
            });
            stellarator::spawn(async move {
                let result = run_until_cancelled(
                    conn_cancel.as_ref(),
                    handle_real_time_stream_batched(tx, req_id, db.clone(), filter.clone()),
                )
                .await;
                db.with_state_mut(
                    |state| match state.real_time_stream_filters.get(&stream_id) {
                        Some(current) if Arc::ptr_eq(current, &filter) => {
                            state.real_time_stream_filters.remove(&stream_id);
                        }
                        _ => {}
                    },
                );
                if let Some(result) = result {
                    finish_stream_result(result, conn_cancel.as_ref(), "real_time_batched");
                }
            })
        }
    }
}

async fn handle_real_time_stream<A: AsyncWrite + 'static>(
    sink: Arc<Mutex<PacketSink<A>>>,
    req_id: RequestId,
    db: Arc<DB>,
    conn_cancel: Option<stellarator::util::CancelToken>,
) -> Result<(), Error> {
    let mut visited_ids = HashSet::new();
    loop {
        // Collect new components along with their metadata and schema
        let new_components: Vec<(Component, Option<ComponentMetadata>, Schema<Vec<u64>>)> = db
            .with_state(|state| {
                let mut new_comps = Vec::new();
                for component in state.components.values() {
                    if visited_ids.contains(&component.component_id) {
                        continue;
                    }
                    let metadata = state
                        .get_component_metadata(component.component_id)
                        .cloned();
                    let schema = component.schema.to_schema();
                    new_comps.push((component.clone(), metadata, schema));
                }
                new_comps
            });

        // Send metadata and schema for each new component, then spawn data handlers
        for (component, metadata, schema) in new_components {
            visited_ids.insert(component.component_id);

            // Send ComponentMetadata so the editor knows about this component
            if let Some(metadata) = metadata {
                send_with_timeout(&sink, metadata.into_len_packet().with_request_id(req_id))
                    .await?;
            }

            // Send schema for this component
            let start_ts = *component.index_extra();
            let schema_msg = DumpSchemaResp {
                schemas: [(component.component_id, schema)].into_iter().collect(),
                start_timestamps: [(component.component_id, start_ts)].into_iter().collect(),
            };
            send_with_timeout(&sink, schema_msg.into_len_packet().with_request_id(req_id)).await?;

            // Spawn the data handler for this component
            let sink_clone = sink.clone();
            let component_clone = component.clone();
            let component_cancel = conn_cancel.clone();
            stellarator::spawn(async move {
                let result = run_until_cancelled(
                    component_cancel.as_ref(),
                    handle_real_time_component(sink_clone, component_clone, req_id),
                )
                .await;
                if let Some(result) = result {
                    finish_stream_result(result, component_cancel.as_ref(), "real_time_component");
                }
            });
        }

        db.vtable_gen.wait().await;
    }
}

async fn handle_real_time_component<A: AsyncWrite>(
    stream: Arc<Mutex<PacketSink<A>>>,
    component: Component,
    req_id: RequestId,
) -> Result<(), Error> {
    let timestamp_loc = raw_table(0, size_of::<Timestamp>() as u16);
    let prim_type = component.schema.prim_type;
    let vtable = vtable([raw_field(
        (prim_type.padding(8) + size_of::<Timestamp>()) as u16,
        component.schema.size() as u16,
        timestamp(timestamp_loc, component.as_vtable_op()),
    )]);
    let mut seen = component.time_series.cursor();
    let vtable_id: PacketId = fastrand::u16(..).to_le_bytes();
    {
        let pkt = VTableMsg {
            id: vtable_id,
            vtable,
        }
        .into_len_packet();
        send_with_timeout(&stream, pkt.with_request_id(req_id)).await?;
    }

    let mut table = LenPacket::table(vtable_id, 2048 - 16);
    loop {
        let (&timestamp, buf) = component.time_series.next_latest(&mut seen).await;
        table.push_aligned(timestamp);
        table.pad_for_type(prim_type);
        table.extend_from_slice(buf);
        table = send_with_timeout(&stream, table.with_request_id(req_id)).await?;
        table.clear();
    }
}

/// Batched real-time stream handler.
///
/// Unlike `handle_real_time_stream` which spawns one task per component (N
/// tasks, N wake-ups per sim tick), this handler uses a **single task** that
/// wakes once per `db.last_updated` notification and sends all components'
/// latest data in one table packet.
///
/// Component discovery (metadata + schema) works identically to the original
/// `handle_real_time_stream`.
async fn handle_real_time_stream_batched<A: AsyncWrite + 'static>(
    sink: Arc<Mutex<PacketSink<A>>>,
    req_id: RequestId,
    db: Arc<DB>,
    filter: Arc<RealTimeStreamFilter>,
) -> Result<(), Error> {
    let mut current_vtable_gen = u64::MAX;
    let mut current_metadata_gen = u64::MAX;
    let mut current_filter_gen = u64::MAX;
    let mut table = LenPacket::table([0; 2], 2048 - 16);
    let mut all_components = HashMap::new();
    let mut sent_metadata: HashMap<ComponentId, ComponentMetadata> = HashMap::new();
    let mut stream_layout = DBVisitor::default();
    let mut last_sent = None;

    loop {
        // Created before reading the generations: a `Wait` sees every `wake_all`
        // from creation, so changes made while this pass sends still wake it.
        let changed = futures_lite::future::race(
            db.last_updated.wait_queue.wait(),
            futures_lite::future::race(
                filter.changed.wait(),
                futures_lite::future::race(
                    db.metadata_gen.wait_queue.wait(),
                    db.vtable_gen.wait_queue.wait(),
                ),
            ),
        );
        let vtable_gen = db.vtable_gen.latest();
        let filter_gen = filter.generation();
        let metadata_gen = db.metadata_gen.latest();
        // A writer may register a table before naming its components; the
        // DB names them by ID until their metadata arrives.
        if metadata_gen != current_metadata_gen {
            let changed: Vec<ComponentMetadata> = db.with_state(|state| {
                sent_metadata
                    .iter()
                    .filter_map(|(id, sent)| {
                        let current = state.get_component_metadata(*id)?;
                        (current != sent).then(|| current.clone())
                    })
                    .collect()
            });
            for metadata in changed {
                send_with_timeout(
                    &sink,
                    metadata.clone().into_len_packet().with_request_id(req_id),
                )
                .await?;
                sent_metadata.insert(metadata.component_id, metadata);
            }
            current_metadata_gen = metadata_gen;
        }
        if vtable_gen != current_vtable_gen {
            let new_components: Vec<(Component, Option<ComponentMetadata>, Schema<Vec<u64>>)> = db
                .with_state(|state| {
                    let mut new_comps = Vec::new();
                    for component in state.components.values() {
                        if all_components.contains_key(&component.component_id) {
                            continue;
                        }
                        let metadata = state
                            .get_component_metadata(component.component_id)
                            .cloned();
                        let schema = component.schema.to_schema();
                        new_comps.push((component.clone(), metadata, schema));
                    }
                    new_comps
                });

            for (component, metadata, schema) in new_components {
                if let Some(metadata) = metadata {
                    send_with_timeout(
                        &sink,
                        metadata.clone().into_len_packet().with_request_id(req_id),
                    )
                    .await?;
                    sent_metadata.insert(component.component_id, metadata);
                }

                let start_ts = *component.index_extra();
                let schema_msg = DumpSchemaResp {
                    schemas: [(component.component_id, schema)].into_iter().collect(),
                    start_timestamps: [(component.component_id, start_ts)].into_iter().collect(),
                };
                send_with_timeout(&sink, schema_msg.into_len_packet().with_request_id(req_id))
                    .await?;

                all_components.insert(component.component_id, component);
            }
        }

        let stream_changed = vtable_gen != current_vtable_gen || filter_gen != current_filter_gen;
        if stream_changed {
            let component_filter = filter.component_ids();
            let next_layout = DBVisitor::snapshot(
                all_components
                    .values()
                    .filter(|component| {
                        component_filter
                            .as_ref()
                            .is_none_or(|filter| filter.contains(&component.component_id))
                    })
                    .cloned(),
            );
            // A new component anywhere in the DB bumps `vtable_gen`. Compare
            // against the frozen advertised layout, not the old components'
            // current non-empty state: their first sample or truncation may
            // have changed membership since the last VTable was sent.
            if !next_layout.same_layout(&stream_layout) || filter_gen != current_filter_gen {
                let vtable_msg = next_layout.vtable()?;
                let id: PacketId = fastrand::u16(..).to_le_bytes();
                table = LenPacket::table(id, 2048 - 16);
                let pkt = VTableMsg {
                    id,
                    vtable: vtable_msg,
                }
                .into_len_packet();
                send_with_timeout(&sink, pkt.with_request_id(req_id)).await?;
            }
            stream_layout = next_layout;
            current_vtable_gen = vtable_gen;
            current_filter_gen = filter_gen;
        }

        let timestamp = db.last_updated.latest();
        let due = filter.frequency().is_none_or(|frequency| {
            let interval_us = stream_interval_us(frequency);
            last_sent
                .is_none_or(|last: Timestamp| timestamp.0.saturating_sub(last.0) >= interval_us)
        });
        if stream_changed || (due && !stream_layout.components.is_empty()) {
            table.clear();
            stream_layout.populate_table_latest(&mut table);
            table = send_with_timeout(&sink, table.with_request_id(req_id)).await?;
            last_sent = Some(timestamp);
        }
        let _ = changed.await;
    }
}

async fn handle_fixed_stream<A: AsyncWrite>(
    stream: Arc<Mutex<PacketSink<A>>>,
    req_id: RequestId,
    state: Arc<FixedRateStreamState>,
    db: Arc<DB>,
) -> Result<(), Error> {
    let mut current_gen = u64::MAX;
    let mut table = LenPacket::table([0; 2], 2048 - 16);
    let mut stream_layout = DBVisitor::default();
    let mut current_timestamp;

    // Lightweight profiling: accumulate timings and log every LOG_INTERVAL frames.
    // Captures both the work time (populate + send) and the wall-clock
    // frame-to-frame time (work + wait) so we can see scheduling overhead.
    const LOG_INTERVAL: u64 = 120;
    let mut frame_count: u64 = 0;
    let mut accum_populate_us: u64 = 0;
    let mut accum_send_us: u64 = 0;
    let mut accum_work_us: u64 = 0;
    let mut accum_wall_us: u64 = 0;
    let mut last_frame_wall = Instant::now();

    loop {
        if !state.wait_for_playing().await {
            return Ok(());
        }
        // Refresh the timestamp immediately after waking.  When we wake
        // because of a scrub (is_scrubbed consumed above), current_tick
        // already holds the scrubbed-to position and we must use it for
        // the render that follows -- otherwise we'd display a stale frame
        // and then block again without ever rendering the correct one.
        current_timestamp = state.current_timestamp();
        let frame_start = Instant::now();
        let wall_since_last = last_frame_wall.elapsed();
        last_frame_wall = frame_start;

        let vtable_gen = db.vtable_gen.latest();
        if vtable_gen != current_gen {
            stream_layout =
                db.with_state(|state| DBVisitor::snapshot(state.components.values().cloned()));
            let id: PacketId = state.stream_id.to_le_bytes()[..2].try_into().unwrap();
            table = LenPacket::table(id, 2048 - 16);
            let vtable = stream_layout.vtable()?;
            let msg = VTableMsg { id, vtable };
            send_with_timeout(&stream, msg.into_len_packet().with_request_id(req_id)).await?;
            current_gen = vtable_gen;
        }
        table.clear();
        let t0 = Instant::now();
        if let Err(err) = stream_layout
            .populate_table(&mut table, current_timestamp)
            .await
        {
            warn!(?err, "failed to populate table");
        }
        let populate_elapsed = t0.elapsed();
        // Yield once more after populating to give the tick driver a chance
        // to run before we acquire the stream lock.
        stellarator::yield_now().await;
        // Pre-serialize the timestamp message before sending so the
        // writer critical section is limited to the two TCP writes.
        let ts_pkt = StreamTimestamp {
            timestamp: current_timestamp,
            stream_id: state.stream_id,
        }
        .with_request_id(req_id);
        let t1 = Instant::now();
        {
            let stream = stream.lock().await;
            send_locked_with_timeout(&stream, ts_pkt.into_len_packet()).await?;
            table = send_locked_with_timeout(&stream, table.with_request_id(req_id)).await?;
            let send_elapsed = t1.elapsed();

            accum_populate_us += populate_elapsed.as_micros() as u64;
            accum_send_us += send_elapsed.as_micros() as u64;
        }
        let work_elapsed = frame_start.elapsed();
        accum_work_us += work_elapsed.as_micros() as u64;
        accum_wall_us += wall_since_last.as_micros() as u64;
        frame_count += 1;

        if frame_count.is_multiple_of(LOG_INTERVAL) {
            let n = LOG_INTERVAL as f64;
            let wall_fps = n / (accum_wall_us as f64 / 1_000_000.0);
            debug!(
                populate_avg_ms = accum_populate_us as f64 / n / 1000.0,
                send_avg_ms = accum_send_us as f64 / n / 1000.0,
                work_avg_ms = accum_work_us as f64 / n / 1000.0,
                wall_avg_ms = accum_wall_us as f64 / n / 1000.0,
                wall_fps,
                components = stream_layout.components.len(),
                "fixed_stream consumer stats"
            );
            accum_populate_us = 0;
            accum_send_us = 0;
            accum_work_us = 0;
            accum_wall_us = 0;
        }

        // Race between the tick notification and a timer so the consumer
        // updates at least once per sleep_time (~16 ms at 60 Hz).  Under heavy
        // cooperative-scheduling load the tick driver may run infrequently; this
        // timer ensures we still pick up its wall-clock-proportional timestamp
        // advances at a smooth visual rate.
        futures_lite::future::race(
            async {
                let _ = state.wait_for_next_tick(current_timestamp).await;
            },
            stellarator::sleep(state.sleep_time()),
        )
        .await;
    }
}

/// One advertised stream layout. Values stay live, but field membership and
/// order cannot change between VTable publication and any table using it.
#[derive(Default)]
pub(crate) struct DBVisitor {
    components: Vec<Component>,
}

impl DBVisitor {
    fn snapshot(components: impl IntoIterator<Item = Component>) -> Self {
        let mut components: Vec<_> = components
            .into_iter()
            .filter(|component| !component.time_series.index().is_empty())
            .collect();
        // Stable ordering lets an unchanged filtered layout reuse its VTable,
        // regardless of the iteration order of a rebuilt component map.
        components.sort_by_key(|component| component.component_id);
        Self { components }
    }

    fn same_layout(&self, other: &Self) -> bool {
        self.components
            .iter()
            .map(|component| (component.component_id, &component.schema))
            .eq(other
                .components
                .iter()
                .map(|component| (component.component_id, &component.schema)))
    }

    fn vtable(&self) -> Result<VTable, Error> {
        let mut fields = vec![];
        let mut offset = 0;
        for component in &self.components {
            offset += PrimType::U64.padding(offset);
            let op = timestamp(
                builder::raw_table(offset as u16, 8),
                component.as_vtable_op(),
            );
            offset += size_of::<Timestamp>();
            offset += component.schema.prim_type.padding(offset);
            let len = component.schema.size();
            let size = len as u16;
            fields.push(raw_field(offset as u16, size, op));
            offset += len;
        }
        Ok(vtable(fields))
    }

    /// Populate the table with data for all components at the given timestamp.
    ///
    /// Cooperatively yields every `YIELD_EVERY` components so that the tick
    /// driver and other tasks on the single-threaded stellarator runtime get
    /// CPU time.  Without these yields, heavy simulations (many components)
    /// starve the tick driver and produce choppy visual updates at ~6-10 FPS.
    async fn populate_table(
        &self,
        table: &mut LenPacket,
        timestamp: Timestamp,
    ) -> Result<(), Error> {
        const YIELD_EVERY: usize = 8;
        for (i, component) in self.components.iter().enumerate() {
            let tick = component.time_series.start_timestamp().max(timestamp);
            match component.get_nearest(tick) {
                Some((ts, buf)) => {
                    table.push_aligned(ts);
                    table.pad_for_type(component.schema.prim_type);
                    table.extend_from_slice(buf);
                }
                None => {
                    // A selected component may have been truncated since the
                    // layout was published. Its field must retain its offset.
                    table.push_aligned(Timestamp(0));
                    table.pad_for_type(component.schema.prim_type);
                    for _ in 0..component.schema.size() {
                        table.push(0);
                    }
                }
            }
            if (i + 1) % YIELD_EVERY == 0 {
                stellarator::yield_now().await;
            }
        }
        Ok(())
    }

    /// Populate the table with every component's most recent data point.
    ///
    /// Used by the `RealTimeBatched` stream handler which always wants the
    /// freshest value, unlike `populate_table` which looks up data at a
    /// specific playback timestamp.
    fn populate_table_latest(&self, table: &mut LenPacket) {
        for component in &self.components {
            let elem_size = component.schema.size();
            let prim_type = component.schema.prim_type;
            match component.time_series.latest() {
                Some((&ts, buf)) => {
                    table.push_aligned(ts);
                    table.pad_for_type(prim_type);
                    table.extend_from_slice(buf);
                }
                None => {
                    // Truncation or an incomplete latest sample must not
                    // remove a field from the already-advertised layout.
                    table.push_aligned(Timestamp(0));
                    table.pad_for_type(prim_type);
                    for _ in 0..elem_size {
                        table.push(0);
                    }
                }
            }
        }
    }
}

pub struct PlayingCell {
    is_playing: AtomicBool,
    wait_cell: WaitQueue,
}

impl PlayingCell {
    fn new(is_playing: bool) -> Self {
        Self {
            is_playing: AtomicBool::new(is_playing),
            wait_cell: WaitQueue::new(),
        }
    }

    pub fn set_playing(&self, playing: bool) {
        self.is_playing.store(playing, atomic::Ordering::SeqCst);
        self.wait_cell.wake_all();
    }

    pub fn is_playing(&self) -> bool {
        self.is_playing.load(atomic::Ordering::Relaxed)
    }

    pub async fn wait(&self) -> bool {
        self.wait_cell.wait_for(|| self.is_playing()).await.is_ok()
    }

    async fn wait_for_change(&self) {
        let _ = self.wait_cell.wait().await;
    }
}

impl MetadataExt for DbConfig {}

pub trait AtomicTimestampExt {
    fn update_max(&self, val: Timestamp);
    fn update_min(&self, val: Timestamp);
}

impl AtomicTimestampExt for AtomicCell<Timestamp> {
    fn update_max(&self, val: Timestamp) {
        self.value.fetch_max(val.0, atomic::Ordering::AcqRel);
        self.wait_queue.wake_all();
    }

    fn update_min(&self, val: Timestamp) {
        self.value.fetch_min(val.0, atomic::Ordering::AcqRel);
        self.wait_queue.wake_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream_layout_component(
        path: &Path,
        name: &str,
        prim_type: PrimType,
        shape: &[usize],
        value: Option<&[u8]>,
    ) -> Component {
        let component = Component::create(
            path,
            ComponentId::new(name),
            name.into(),
            ComponentSchema::new(prim_type, shape),
            Timestamp(0),
        )
        .unwrap();
        if let Some(value) = value {
            component
                .time_series
                .push_buf(Timestamp(10), value)
                .unwrap();
        }
        component
    }

    fn assert_stream_layout_packet(
        vtable: &VTable,
        packet: &LenPacket,
        expected: &[(ComponentId, Timestamp, Vec<u8>)],
    ) {
        let body = &packet.as_packet().body;
        let advertised_len = vtable
            .fields
            .iter()
            .map(|field| field.offset.to_index() + usize::from(field.len))
            .max()
            .unwrap_or(0);
        assert_eq!(
            body.len(),
            advertised_len,
            "table must use its advertised field set"
        );
        let mut decoded = HashMap::new();
        let mut sink = |id, value: ComponentView<'_>, timestamp| {
            assert!(
                decoded
                    .insert(id, (timestamp, value.as_bytes().to_vec()))
                    .is_none()
            );
        };
        vtable.apply(body, &mut sink).unwrap().unwrap();
        assert_eq!(decoded.len(), expected.len());
        for (id, timestamp, value) in expected {
            assert_eq!(decoded.get(id), Some(&(Some(*timestamp), value.clone())));
        }
    }

    #[stellarator::test]
    async fn stream_layout_first_write_cannot_shift_an_advertised_epoch() {
        for latest in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let late = stream_layout_component(dir.path(), "late", PrimType::U8, &[], None);
            let epoch = stream_layout_component(
                dir.path(),
                "epoch",
                PrimType::U32,
                &[],
                Some(&1_u32.to_le_bytes()),
            );
            let wide = stream_layout_component(
                dir.path(),
                "wide",
                PrimType::F64,
                &[],
                Some(&1.5_f64.to_le_bytes()),
            );
            // Snapshot ordering is deterministic: no randomized HashMap order
            // or stress scheduling is needed to reproduce the interleaving.
            let components = [late.clone(), epoch.clone(), wide.clone()];
            let layout = DBVisitor::snapshot(components.clone());
            let advertised = layout.vtable().unwrap();
            assert_eq!(advertised.fields.len(), 2);
            // The exact interleaving at the stream's VTable-send await: first
            // data arrives after the layout was built, before population.
            late.time_series.push_buf(Timestamp(20), &[2]).unwrap();
            let mut packet = LenPacket::table([1, 0], 128);
            if latest {
                layout.populate_table_latest(&mut packet);
            } else {
                layout
                    .populate_table(&mut packet, Timestamp(20))
                    .await
                    .unwrap();
            }
            let expected = vec![
                (
                    epoch.component_id,
                    Timestamp(10),
                    1_u32.to_le_bytes().to_vec(),
                ),
                (
                    wide.component_id,
                    Timestamp(10),
                    1.5_f64.to_le_bytes().to_vec(),
                ),
            ];
            assert_stream_layout_packet(&advertised, &packet, &expected);
            // The next schema-generation rebuild adds the first-written field
            // and its offsets together; excluding it is not permanent.
            let rebuilt = DBVisitor::snapshot(components);
            assert!(!rebuilt.same_layout(&layout));
            let advertised = rebuilt.vtable().unwrap();
            packet.clear();
            if latest {
                rebuilt.populate_table_latest(&mut packet);
            } else {
                rebuilt
                    .populate_table(&mut packet, Timestamp(20))
                    .await
                    .unwrap();
            }
            let mut expected = expected;
            expected.push((late.component_id, Timestamp(20), vec![2]));
            assert_stream_layout_packet(&advertised, &packet, &expected);
        }
    }

    #[stellarator::test]
    async fn stream_layout_truncation_keeps_zero_slots_and_mixed_alignment() {
        for latest in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let values = [
                vec![7],
                0x1234_u16.to_le_bytes().to_vec(),
                0x12345678_u32.to_le_bytes().to_vec(),
                0x123456789abcdef0_u64.to_le_bytes().to_vec(),
                vec![3, 4, 5],
                42.5_f64.to_le_bytes().to_vec(),
            ];
            let types = [
                PrimType::U8,
                PrimType::U16,
                PrimType::U32,
                PrimType::U64,
                PrimType::U8,
                PrimType::F64,
            ];
            let components: Vec<_> = types
                .into_iter()
                .enumerate()
                .map(|(index, prim_type)| {
                    let shape: &[usize] = if index == 4 { &[3] } else { &[] };
                    stream_layout_component(
                        dir.path(),
                        &format!("field{index}"),
                        prim_type,
                        shape,
                        Some(&values[index]),
                    )
                })
                .collect();
            let layout = DBVisitor::snapshot(components.clone());
            let advertised = layout.vtable().unwrap();
            for index in [0, 2, 4] {
                components[index].time_series.index().truncate();
                components[index].time_series.data().truncate();
            }
            // Caching must compare frozen membership too: re-reading both
            // snapshots' current emptiness would incorrectly call this equal.
            assert!(!DBVisitor::snapshot(components.clone()).same_layout(&layout));
            let mut packet = LenPacket::table([2, 0], 256);
            if latest {
                layout.populate_table_latest(&mut packet);
            } else {
                layout
                    .populate_table(&mut packet, Timestamp(20))
                    .await
                    .unwrap();
            }
            let expected: Vec<_> = components
                .iter()
                .enumerate()
                .map(|(index, component)| {
                    let empty = index % 2 == 0;
                    (
                        component.component_id,
                        Timestamp(if empty { 0 } else { 10 }),
                        if empty {
                            vec![0; values[index].len()]
                        } else {
                            values[index].clone()
                        },
                    )
                })
                .collect();
            assert_stream_layout_packet(&advertised, &packet, &expected);
        }
    }

    #[cfg(feature = "axum")]
    #[stellarator::test]
    async fn direct_first_write_refreshes_advertised_stream() {
        for http in [false, true] {
            for timestamp_source in [false, true] {
                let dir = tempfile::tempdir().unwrap();
                let listener = TcpListener::bind("127.0.0.1:0").unwrap();
                let address = listener.local_addr().unwrap();
                let server = Server::from_listener(listener, dir.path().join("db")).unwrap();
                let db = server.db.clone();
                let name = "direct.first";
                let component_id = ComponentId::new(name);
                db.with_state_mut(|state| {
                    state.insert_component_with_timestamp_source_flag(
                        component_id,
                        ComponentSchema::new(PrimType::F64, &[]),
                        timestamp_source,
                        &db.path,
                    )
                })
                .unwrap();
                stellarator::struc_con::stellar(move || server.run());
                let mut client = impeller_stellar::Client::connect(address).await.unwrap();
                let mut stream = client
                    .stream(&Stream {
                        behavior: StreamBehavior::RealTimeBatched,
                        id: 91,
                    })
                    .await
                    .unwrap();
                futures_lite::future::race(
                    async {
                        loop {
                            if let StreamReply::VTable(msg) = stream.next().await.unwrap() {
                                assert!(msg.vtable.fields.is_empty());
                                break;
                            }
                        }
                    },
                    async {
                        stellarator::sleep(Duration::from_secs(3)).await;
                        panic!("initial empty VTable was not published");
                    },
                )
                .await;

                let generation = db.vtable_gen.latest();
                let last_updated = db.last_updated.latest();
                let earliest = db.earliest_timestamp.latest();
                if http {
                    assert!(
                        crate::axum::push_entity_table(
                            ::axum::extract::Path(name.to_owned()),
                            ::axum::extract::State(db.clone()),
                            ::axum::Json(ComponentValue::zeros(&[], PrimType::U32)),
                        )
                        .await
                        .is_err()
                    );
                } else {
                    // Incomplete packets and reconnect dedup must not publish
                    // a layout or move the clock without an appended sample.
                    crate::follow::apply_follow_time_series(
                        &db,
                        component_id,
                        &[Timestamp(100)],
                        &[],
                        0,
                    )
                    .unwrap();
                    crate::follow::apply_follow_time_series(
                        &db,
                        component_id,
                        &[Timestamp(100)],
                        &42.5_f64.to_le_bytes(),
                        1,
                    )
                    .unwrap();
                }
                assert_eq!(db.vtable_gen.latest(), generation);
                assert_eq!(db.last_updated.latest(), last_updated);
                assert_eq!(db.earliest_timestamp.latest(), earliest);
                if http {
                    crate::axum::push_entity_table(
                        ::axum::extract::Path(name.to_owned()),
                        ::axum::extract::State(db.clone()),
                        ::axum::Json(ComponentValue::zeros(&[], PrimType::F64)),
                    )
                    .await
                    .unwrap();
                } else {
                    crate::follow::apply_follow_time_series(
                        &db,
                        component_id,
                        &[Timestamp(100)],
                        &42.5_f64.to_le_bytes(),
                        0,
                    )
                    .unwrap();
                }
                assert_eq!(db.vtable_gen.latest(), generation + 1);
                let written_timestamp = db.with_state(|state| {
                    *state.components[&component_id]
                        .time_series
                        .latest()
                        .unwrap()
                        .0
                });
                if timestamp_source {
                    assert_eq!(db.last_updated.latest(), last_updated);
                    assert_eq!(db.earliest_timestamp.latest(), earliest);
                } else {
                    assert_eq!(db.last_updated.latest(), written_timestamp);
                    assert_eq!(
                        db.earliest_timestamp.latest(),
                        earliest.min(written_timestamp)
                    );
                }
                futures_lite::future::race(
                    async {
                        let mut advertised = None;
                        loop {
                            match stream.next().await.unwrap() {
                                StreamReply::VTable(msg) => {
                                    assert_eq!(msg.vtable.fields.len(), 1);
                                    advertised = Some(msg);
                                }
                                StreamReply::Table(table) if advertised.is_some() => {
                                    let advertised = advertised.as_ref().unwrap();
                                    assert_eq!(table.id, advertised.id);
                                    let mut decoded = Vec::new();
                                    advertised
                                        .vtable
                                        .apply(
                                            &table.buf,
                                            &mut |id, value: ComponentView<'_>, timestamp| {
                                                decoded.push((
                                                    id,
                                                    timestamp,
                                                    value.as_bytes().to_vec(),
                                                ));
                                            },
                                        )
                                        .unwrap()
                                        .unwrap();
                                    let value = if http { 0.0_f64 } else { 42.5_f64 };
                                    assert_eq!(
                                        decoded,
                                        [(
                                            component_id,
                                            Some(written_timestamp),
                                            value.to_le_bytes().to_vec()
                                        )]
                                    );
                                    break;
                                }
                                _ => {}
                            }
                        }
                    },
                    async {
                        stellarator::sleep(Duration::from_secs(3)).await;
                        panic!("direct first write did not publish its layout and value");
                    },
                )
                .await;
                if http {
                    crate::axum::push_entity_table(
                        ::axum::extract::Path(name.to_owned()),
                        ::axum::extract::State(db.clone()),
                        ::axum::Json(ComponentValue::zeros(&[], PrimType::F64)),
                    )
                    .await
                    .unwrap();
                } else {
                    crate::follow::apply_follow_time_series(
                        &db,
                        component_id,
                        &[Timestamp(90)],
                        &0.0_f64.to_le_bytes(),
                        0,
                    )
                    .unwrap();
                    if !timestamp_source {
                        assert_eq!(db.earliest_timestamp.latest(), Timestamp(100));
                    }
                    // Only timestamp 200 has a complete value; 300 must not
                    // advance the DB clock when its trailing bytes are absent.
                    crate::follow::apply_follow_time_series(
                        &db,
                        component_id,
                        &[Timestamp(200), Timestamp(300)],
                        &1.0_f64.to_le_bytes(),
                        0,
                    )
                    .unwrap();
                    if !timestamp_source {
                        assert_eq!(db.last_updated.latest(), Timestamp(200));
                        assert_eq!(db.earliest_timestamp.latest(), Timestamp(100));
                    }
                }
                assert_eq!(db.vtable_gen.latest(), generation + 1);
                if timestamp_source {
                    assert_eq!(db.last_updated.latest(), last_updated);
                    assert_eq!(db.earliest_timestamp.latest(), earliest);
                }
            }
        }
    }

    #[test]
    fn realtime_vtable_columns_follow_component_id_order() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();
        let later = ComponentId::new("zz.later");
        let earlier = ComponentId::new("aa.earlier");
        let empty = ComponentId::new("mm.empty");
        let schema = ComponentSchema::new(PrimType::F64, &[7]);
        db.with_state_mut(|state| {
            for id in [later, earlier, empty] {
                state
                    .insert_component(id, schema.clone(), &db.path)
                    .unwrap();
            }
        });
        db.with_state(|state| {
            let mut sink = DBSink {
                components: &state.components,
                component_metadata: &state.component_metadata,
                last_updated: &db.last_updated,
                earliest_timestamp: &db.earliest_timestamp,
                sunk_new_time_series: false,
                table_received: Timestamp(1),
                followed_components: &db.followed_components,
                has_followed_components: false,
                is_follower: false,
                batch_max_ts: Timestamp(i64::MIN),
                batch_min_ts: Timestamp(i64::MAX),
                batch_has_ts: false,
            };
            let sample = [0u8; 56];
            sink.apply_buf(later, &sample, Some(Timestamp(1))).unwrap();
            sink.apply_buf(earlier, &sample, Some(Timestamp(1)))
                .unwrap();
        });

        let components = db.with_state(|state| state.components.clone());
        let mut reversed = HashMap::new();
        for id in [later, empty, earlier] {
            reversed.insert(id, components.get(&id).unwrap().clone());
        }
        let forward_layout = DBVisitor::snapshot(components.into_values());
        let backward_layout = DBVisitor::snapshot(reversed.into_values());
        assert!(forward_layout.same_layout(&backward_layout));
        let forward = forward_layout.vtable().unwrap();
        let backward = backward_layout.vtable().unwrap();
        let ids = |vtable: &VTable| {
            vtable
                .realize_fields(None)
                .map(|field| field.unwrap().component_id)
                .collect::<Vec<_>>()
        };
        assert_eq!(ids(&forward), ids(&backward));
        assert_eq!(ids(&forward), vec![earlier, later]);
    }

    #[test]
    fn stream_interval_matches_microsecond_timestamps() {
        assert_eq!(stream_interval_us(60), 16_666);
        assert_eq!(stream_interval_us(120), 8_333);
        assert_eq!(stream_interval_us(2_000_000), 1);
    }

    #[test]
    fn empty_real_time_stream_filter_selects_nothing() {
        let filter = RealTimeStreamFilter::new();
        assert!(filter.component_ids().is_none());
        filter.set(vec![ComponentId::new("a")], Some(60));
        assert_eq!(
            filter.component_ids(),
            Some([ComponentId::new("a")].into_iter().collect())
        );
        filter.set(vec![], Some(60));
        assert_eq!(filter.component_ids(), Some(HashSet::new()));
        assert_eq!(filter.frequency(), Some(60));
    }

    struct PendingWrite;

    struct ReadyWrite;

    impl AsyncWrite for PendingWrite {
        async fn write<B: stellarator::buf::IoBuf>(
            &self,
            buf: B,
        ) -> stellarator::BufResult<usize, B> {
            stellarator::sleep(TX_WRITE_TIMEOUT + Duration::from_secs(30)).await;
            (Ok(buf.init_len()), buf)
        }
    }

    impl AsyncWrite for ReadyWrite {
        async fn write<B: stellarator::buf::IoBuf>(
            &self,
            buf: B,
        ) -> stellarator::BufResult<usize, B> {
            (Ok(buf.init_len()), buf)
        }
    }

    /// Pushes `second` while the first packet is being written.
    struct PushDuringFirstWrite {
        log: MsgLog,
        written: Arc<std::sync::Mutex<Vec<u8>>>,
    }

    impl AsyncWrite for PushDuringFirstWrite {
        async fn write<B: stellarator::buf::IoBuf>(
            &self,
            buf: B,
        ) -> stellarator::BufResult<usize, B> {
            let first = self.written.lock().unwrap().is_empty();
            if first {
                self.log.push(Timestamp(2), b"second").unwrap();
            }
            self.written
                .lock()
                .unwrap()
                .extend_from_slice(stellarator::buf::deref(&buf));
            (Ok(buf.init_len()), buf)
        }
    }

    #[stellarator::test]
    async fn msg_stream_sends_a_push_made_during_a_send() {
        let dir = tempfile::tempdir().unwrap();
        let log = MsgLog::create(dir.path()).unwrap();
        let written = Arc::new(std::sync::Mutex::new(Vec::new()));
        let tx = Arc::new(Mutex::new(PacketSink::new(PushDuringFirstWrite {
            log: log.clone(),
            written: written.clone(),
        })));
        let stream = handle_timestamped_msg_stream([1, 0], 0, log.clone(), tx);
        let delivered = async {
            stellarator::sleep(Duration::from_millis(10)).await;
            log.push(Timestamp(1), b"first").unwrap();
            for _ in 0..100 {
                if written.lock().unwrap().ends_with(b"second") {
                    return true;
                }
                stellarator::sleep(Duration::from_millis(10)).await;
            }
            false
        };
        let stream = async {
            let _ = stream.await;
            false
        };
        let delivered = futures_lite::future::race(stream, delivered).await;
        assert!(
            delivered,
            "the message pushed during the first send never arrived"
        );
    }

    /// Pushes `second_value` onto `series` while the first table packet is being written.
    struct PushSeriesDuringFirstTableWrite {
        series: TimeSeries,
        second_ts: Timestamp,
        second_value: [u8; 8],
        writes: std::sync::atomic::AtomicUsize,
        written: Arc<std::sync::Mutex<Vec<Vec<u8>>>>,
    }

    impl AsyncWrite for PushSeriesDuringFirstTableWrite {
        async fn write<B: stellarator::buf::IoBuf>(
            &self,
            buf: B,
        ) -> stellarator::BufResult<usize, B> {
            let bytes = stellarator::buf::deref(&buf).to_vec();
            let write_idx = self.writes.fetch_add(1, atomic::Ordering::SeqCst);
            // Write 0 is the initial VTableMsg; write 1 is the first table sample.
            if write_idx == 1 {
                self.series
                    .push_buf(self.second_ts, &self.second_value)
                    .unwrap();
            }
            self.written.lock().unwrap().push(bytes);
            (Ok(buf.init_len()), buf)
        }
    }

    #[stellarator::test]
    async fn vtable_stream_sends_a_push_made_during_a_send() {
        let dir = tempfile::tempdir().unwrap();
        let db = Arc::new(DB::create(dir.path().join("db")).unwrap());
        let component_id = ComponentId::new("imu.sample");
        db.with_state_mut(|state| {
            state
                .insert_component(
                    component_id,
                    ComponentSchema::new(PrimType::U64, &[]),
                    &db.path,
                )
                .unwrap();
        });
        let series = db.with_state(|state| state.components[&component_id].time_series.clone());
        let first_val = 0x1111_2222_3333_4444u64.to_le_bytes();
        let second_val = 0x5555_6666_7777_8888u64.to_le_bytes();
        let vtable_id = [0x12, 0x34];
        let vtable_def = vtable([raw_field(
            0,
            8,
            impeller::vtable::builder::schema(
                PrimType::U64,
                &[],
                impeller::vtable::builder::component("imu.sample"),
            ),
        )]);
        let written = Arc::new(std::sync::Mutex::new(Vec::new()));
        let tx = Arc::new(Mutex::new(PacketSink::new(
            PushSeriesDuringFirstTableWrite {
                series: series.clone(),
                second_ts: Timestamp(2000),
                second_value: second_val,
                writes: std::sync::atomic::AtomicUsize::new(0),
                written: written.clone(),
            },
        )));

        let stream = handle_vtable_stream(vtable_id, vtable_def, db.clone(), tx, 0);
        let delivered = async {
            stellarator::sleep(Duration::from_millis(20)).await;
            series.push_buf(Timestamp(1000), &first_val).unwrap();
            for _ in 0..100 {
                if written
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|pkt| pkt.ends_with(&second_val))
                {
                    return true;
                }
                stellarator::sleep(Duration::from_millis(10)).await;
            }
            false
        };
        let stream = async {
            let _ = stream.await;
            false
        };
        let delivered = futures_lite::future::race(stream, delivered).await;
        assert!(
            delivered,
            "the sample pushed during the first VTableStream send never arrived"
        );
    }

    #[stellarator::test]
    async fn real_time_component_sends_a_push_made_during_a_send() {
        let dir = tempfile::tempdir().unwrap();
        let db = Arc::new(DB::create(dir.path().join("db")).unwrap());
        let component_id = ComponentId::new("imu.single");
        db.with_state_mut(|state| {
            state
                .insert_component(
                    component_id,
                    ComponentSchema::new(PrimType::U64, &[]),
                    &db.path,
                )
                .unwrap();
        });
        let component = db.with_state(|state| state.components[&component_id].clone());
        let series = component.time_series.clone();
        let first_val = 0xaaaa_bbbb_cccc_ddddu64.to_le_bytes();
        let second_val = 0x9999_8888_7777_6666u64.to_le_bytes();
        let written = Arc::new(std::sync::Mutex::new(Vec::new()));
        let tx = Arc::new(Mutex::new(PacketSink::new(
            PushSeriesDuringFirstTableWrite {
                series: series.clone(),
                second_ts: Timestamp(2000),
                second_value: second_val,
                writes: std::sync::atomic::AtomicUsize::new(0),
                written: written.clone(),
            },
        )));

        let stream = handle_real_time_component(tx, component, 0);
        let delivered = async {
            stellarator::sleep(Duration::from_millis(20)).await;
            series.push_buf(Timestamp(1000), &first_val).unwrap();
            for _ in 0..100 {
                if written
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|pkt| pkt.ends_with(&second_val))
                {
                    return true;
                }
                stellarator::sleep(Duration::from_millis(10)).await;
            }
            false
        };
        let stream = async {
            let _ = stream.await;
            false
        };
        let delivered = futures_lite::future::race(stream, delivered).await;
        assert!(
            delivered,
            "the sample pushed during the first RealTime component send never arrived"
        );
    }

    #[stellarator::test]
    async fn send_with_timeout_fails_when_client_write_never_completes() {
        let tx = Arc::new(Mutex::new(PacketSink::new(PendingWrite)));
        let started = Instant::now();
        let err = match send_with_timeout(&tx, LenPacket::msg([1, 0], 0)).await {
            Ok(_) => panic!("send unexpectedly completed"),
            Err(err) => err,
        };

        assert!(matches!(err, Error::WriteTimeout));
        assert!(started.elapsed() >= TX_WRITE_TIMEOUT);
        assert!(started.elapsed() < TX_WRITE_TIMEOUT + Duration::from_secs(10));
    }

    #[stellarator::test]
    async fn send_with_timeout_does_not_count_mutex_wait_time() {
        enum Outcome {
            Send(Result<LenPacket, Error>),
            Released,
        }

        let tx = Arc::new(Mutex::new(PacketSink::new(ReadyWrite)));
        let guard = tx.lock().await;
        let mut send = Box::pin(send_with_timeout(&tx, LenPacket::msg([1, 0], 0)));

        let outcome =
            futures_lite::future::race(async { Outcome::Send(send.as_mut().await) }, async {
                stellarator::sleep(TX_WRITE_TIMEOUT + Duration::from_millis(100)).await;
                drop(guard);
                Outcome::Released
            })
            .await;

        match outcome {
            Outcome::Send(Err(Error::WriteTimeout)) => {
                panic!("timeout fired while waiting for tx mutex")
            }
            Outcome::Send(Err(err)) => panic!("send failed unexpectedly: {err:?}"),
            Outcome::Send(Ok(_)) => panic!("send completed while tx mutex was held"),
            Outcome::Released => {}
        }

        send.await
            .expect("send should complete after mutex release");
    }

    #[test]
    fn db_sink_preserves_distinct_values_at_one_timestamp() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();
        let component_id = ComponentId::new("test.duplicate");
        db.with_state_mut(|state| {
            state
                .insert_component(
                    component_id,
                    ComponentSchema::new(PrimType::U64, &[]),
                    &db.path,
                )
                .unwrap();
        });

        db.with_state(|state| {
            let mut sink = DBSink {
                components: &state.components,
                component_metadata: &state.component_metadata,
                last_updated: &db.last_updated,
                earliest_timestamp: &db.earliest_timestamp,
                sunk_new_time_series: false,
                table_received: Timestamp(10),
                followed_components: &db.followed_components,
                has_followed_components: false,
                is_follower: false,
                batch_max_ts: Timestamp(i64::MIN),
                batch_min_ts: Timestamp(i64::MAX),
                batch_has_ts: false,
            };
            let value = 42_u64.to_le_bytes();
            sink.apply_buf(component_id, &value, Some(Timestamp(10)))
                .unwrap();
            sink.apply_buf(component_id, &43_u64.to_le_bytes(), Some(Timestamp(10)))
                .unwrap();
        });

        assert_eq!(
            db.with_state(|state| state
                .get_component(component_id)
                .unwrap()
                .time_series
                .sample_count()),
            2
        );
    }

    #[test]
    fn exact_stream_filter_capability_is_advertised_but_not_persisted() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("db");
        let db = DB::create(path.clone()).unwrap();
        assert!(db.client_db_config().supports_exact_stream_filter());
        assert!(!db.db_config().supports_exact_stream_filter());
        db.save_db_state().unwrap();
        let persisted = DbConfig::read(path.join("db_state")).unwrap();
        assert!(!persisted.supports_exact_stream_filter());
    }

    #[test]
    fn apply_set_db_config_empty_metadata_removes_key() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();
        db.apply_set_db_config(SetDbConfig {
            metadata: HashMap::from([("ui.theme".to_string(), "dark".to_string())]),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            db.with_state(|s| s.db_config.metadata.get("ui.theme").cloned()),
            Some("dark".to_string())
        );

        db.apply_set_db_config(SetDbConfig {
            metadata: HashMap::from([("ui.theme".to_string(), String::new())]),
            ..Default::default()
        })
        .unwrap();

        assert_eq!(
            db.with_state(|s| s.db_config.metadata.get("ui.theme").cloned()),
            None
        );
    }

    #[test]
    fn apply_set_db_config_keeps_empty_skybox_active_as_clear_signal() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();

        // An explicit clear pushes `skybox.active=""`; it must survive so
        // `skybox_active_desired()` reports `Some(None)` (cleared) rather than
        // `None` (never set).
        db.apply_set_db_config(SetDbConfig {
            metadata: HashMap::from([("skybox.active".to_string(), String::new())]),
            ..Default::default()
        })
        .unwrap();

        db.with_state(|s| {
            assert_eq!(s.db_config.skybox_active(), None);
            assert_eq!(s.db_config.skybox_active_desired(), Some(None));
        });
    }

    #[test]
    fn store_asset_writes_into_assets_dir() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();

        db.store_asset("skyboxes/manifest.ron", b"manifest")
            .unwrap();

        let assets_dir = crate::assets_http::assets_dir(&db.path);
        assert_eq!(
            std::fs::read(assets_dir.join("skyboxes/manifest.ron")).unwrap(),
            b"manifest".to_vec()
        );
    }

    #[test]
    fn store_asset_rejects_path_traversal() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();

        let err = db.store_asset("../escape.bin", b"x").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        assert!(!dir.path().join("escape.bin").exists());
    }

    #[test]
    fn store_asset_rewrites_kdl_to_db() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();
        let assets_dir = crate::assets_http::assets_dir(&db.path);

        // The referenced asset must be present for the path to be rewritten.
        db.store_asset("meshes/rocket.glb", b"glb").unwrap();
        db.store_asset(
            "schematics/main.kdl",
            b"object_3d \"rocket.world_pos\" {\n    glb path=\"meshes/rocket.glb\"\n}\n",
        )
        .unwrap();

        let stored = std::fs::read_to_string(assets_dir.join("schematics/main.kdl")).unwrap();
        assert!(
            stored.contains("path=\"db:meshes/rocket.glb\""),
            "expected db: rewrite, got:\n{stored}"
        );
    }

    #[test]
    fn store_asset_keeps_kdl_local_when_asset_absent() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();
        let assets_dir = crate::assets_http::assets_dir(&db.path);

        // No glb stored, so the path must NOT be rewritten (would 404).
        db.store_asset(
            "schematics/main.kdl",
            b"object_3d \"rocket.world_pos\" {\n    glb path=\"meshes/rocket.glb\"\n}\n",
        )
        .unwrap();

        let stored = std::fs::read_to_string(assets_dir.join("schematics/main.kdl")).unwrap();
        assert!(stored.contains("path=\"meshes/rocket.glb\""));
        assert!(!stored.contains("db:meshes/rocket.glb"));
    }

    #[test]
    fn store_asset_stores_unparsable_kdl_verbatim() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();
        let assets_dir = crate::assets_http::assets_dir(&db.path);

        db.store_asset("schematics/broken.kdl", b"object_3d {\n")
            .unwrap();

        assert_eq!(
            std::fs::read(assets_dir.join("schematics/broken.kdl")).unwrap(),
            b"object_3d {\n".to_vec()
        );
    }

    #[test]
    fn store_asset_from_client_rejected_on_read_only_follower() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();
        db.assets_read_only.store(true, atomic::Ordering::Release);

        let gen0 = db.db_config_gen.latest();
        let err = db
            .store_asset_from_client("meshes/injected.glb", b"tampered")
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);

        // Nothing written, no revision bump advertised to subscribers.
        let assets_dir = crate::assets_http::assets_dir(&db.path);
        assert!(!assets_dir.join("meshes/injected.glb").exists());
        assert_eq!(db.with_state(|s| s.db_config.assets_revision()), 0);
        assert_eq!(db.db_config_gen.latest(), gen0);
    }

    #[test]
    fn set_db_config_from_client_guards_asset_keys_on_read_only_follower() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();
        db.assets_read_only.store(true, atomic::Ordering::Release);

        // Asset-pointer keys are replicated from the source: a local client
        // patch must be rejected without touching state or waking subscribers.
        let gen0 = db.db_config_gen.latest();
        for key in ["schematic.active", "skybox.active", "assets.revision"] {
            let err = db
                .apply_set_db_config_from_client(SetDbConfig {
                    metadata: [(key.to_string(), "hijacked".to_string())]
                        .into_iter()
                        .collect(),
                    ..Default::default()
                })
                .unwrap_err();
            assert!(
                matches!(&err, Error::Io(io) if io.kind() == std::io::ErrorKind::PermissionDenied),
                "{key}: {err:?}"
            );
        }
        db.with_state(|s| {
            assert!(s.db_config.schematic_active().is_none());
            assert!(!s.db_config.metadata.contains_key("skybox.active"));
            assert_eq!(s.db_config.assets_revision(), 0);
        });
        assert_eq!(db.db_config_gen.latest(), gen0);

        // Non-asset patches (recording toggle, plain metadata) still apply.
        db.apply_set_db_config_from_client(SetDbConfig {
            metadata: [("ui.theme".to_string(), "dark".to_string())]
                .into_iter()
                .collect(),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            db.with_state(|s| s.db_config.metadata.get("ui.theme").cloned()),
            Some("dark".to_string())
        );
    }

    #[test]
    fn apply_set_db_config_repoints_active_and_requests_sync() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();

        // The schematic bytes travel as an asset; the patch only repoints.
        db.store_asset("schematics/main.kdl", b"viewport {\n}\n")
            .unwrap();
        let needs_sync = db
            .apply_set_db_config(SetDbConfig {
                metadata: [(
                    "schematic.active".to_string(),
                    "schematics/main.kdl".to_string(),
                )]
                .into_iter()
                .collect(),
                ..Default::default()
            })
            .unwrap();

        assert!(needs_sync);
        db.with_state(|s| assert_eq!(s.db_config.schematic_active(), Some("schematics/main.kdl")));
    }

    #[test]
    fn store_asset_bumps_revision_and_config_gen() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();

        let gen0 = db.db_config_gen.latest();
        assert_eq!(db.with_state(|s| s.db_config.assets_revision()), 0);

        db.store_asset("schematics/main.kdl", b"viewport {\n}\n")
            .unwrap();

        // A byte write bumps the revision and wakes config subscribers so
        // followers re-mirror / editors reload without a pointer move (Bug 1/2).
        assert_eq!(db.with_state(|s| s.db_config.assets_revision()), 1);
        assert!(db.db_config_gen.latest() > gen0);
    }

    #[test]
    fn apply_set_db_config_requests_sync_on_revision_bump_alone() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();

        // A follower receives a bare `assets.revision` bump (a source PUT with no
        // pointer move) and must still re-mirror its asset tree (Bug 2).
        let needs_sync = db
            .apply_set_db_config(SetDbConfig {
                metadata: [(DbConfig::ASSETS_REVISION_KEY.to_string(), "7".to_string())]
                    .into_iter()
                    .collect(),
                ..Default::default()
            })
            .unwrap();

        assert!(needs_sync);
        assert_eq!(db.with_state(|s| s.db_config.assets_revision()), 7);
    }

    #[test]
    fn read_active_schematic_returns_stored_asset_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();

        assert_eq!(db.read_active_schematic(), None);

        db.store_asset("schematics/main.kdl", b"viewport {\n}\n")
            .unwrap();
        db.set_active_schematic("schematics/main.kdl").unwrap();

        // `read_active_schematic` returns the full stored asset bytes as UTF-8,
        // not a parsed token. `store_asset` may re-serialize a `.kdl` (path
        // rewrite / normalization), so compare against what actually landed on
        // disk rather than the raw input bytes.
        let stored = String::from_utf8(
            crate::assets_http::read_asset_file(
                &crate::assets_http::assets_dir(&db.path),
                "schematics/main.kdl",
            )
            .unwrap(),
        )
        .unwrap();
        assert!(
            stored.contains("viewport"),
            "stored active schematic should carry the full KDL body, got {stored:?}"
        );
        assert_eq!(db.read_active_schematic(), Some(stored));
    }

    #[test]
    fn set_active_schematic_bumps_config_gen() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();
        db.store_asset("schematics/main.kdl", b"viewport {\n}\n")
            .unwrap();

        let gen0 = db.db_config_gen.latest();
        db.set_active_schematic("schematics/main.kdl").unwrap();

        // Repointing the active schematic must wake the subscribe loop's config
        // push so clients observe the new pointer promptly (Bug 3).
        assert!(db.db_config_gen.latest() > gen0);
    }

    #[test]
    fn set_active_schematic_rejects_missing_asset() {
        let dir = tempfile::tempdir().unwrap();
        let db = DB::create(dir.path().join("db")).unwrap();

        assert!(db.set_active_schematic("schematics/missing.kdl").is_err());
        db.with_state(|s| assert_eq!(s.db_config.schematic_active(), None));
    }

    #[test]
    fn read_only_open_rejects_writes_and_preserves_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("db");
        let component_id = ComponentId::new("archive.value");
        {
            let db = DB::create(path.clone()).unwrap();
            db.with_state_mut(|state| {
                state
                    .insert_component_with_start_timestamp(
                        component_id,
                        ComponentSchema::new(PrimType::F64, &[]),
                        Timestamp(0),
                        &db.path,
                    )
                    .unwrap();
                state.components[&component_id]
                    .time_series
                    .push_buf(Timestamp(10), &1.0_f64.to_le_bytes())
                    .unwrap();
            });
            db.set_component_metadata(ComponentMetadata {
                component_id,
                name: "archive.value".into(),
                metadata: Default::default(),
            })
            .unwrap();
            db.flush_all().unwrap();
        }

        let db_state_before = std::fs::read(path.join("db_state")).unwrap();
        let data_path = path.join(component_id.to_string()).join("data");
        let data_before = std::fs::read(&data_path).unwrap();
        assert!(DB::open_read_only(dir.path().join("missing")).is_err());

        let db = DB::open_read_only(path.clone()).unwrap();
        assert!(db.read_only.load(atomic::Ordering::Acquire));
        assert!(db.assets_read_only.load(atomic::Ordering::Acquire));

        let err = db
            .set_component_metadata(ComponentMetadata {
                component_id,
                name: "hijacked".into(),
                metadata: Default::default(),
            })
            .unwrap_err();
        assert!(matches!(err, Error::ReadOnly));

        let err = db
            .apply_set_db_config(SetDbConfig {
                metadata: [("ui.theme".to_string(), "dark".to_string())]
                    .into_iter()
                    .collect(),
                ..Default::default()
            })
            .unwrap_err();
        assert!(matches!(err, Error::ReadOnly));

        let err = db.store_asset("schematics/evil.kdl", b"nope").unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::PermissionDenied);

        let err = db
            .insert_vtable(VTableMsg {
                id: [1, 0],
                vtable: vtable(std::iter::empty()),
            })
            .unwrap_err();
        assert!(matches!(err, Error::ReadOnly));

        let err = db.push_msg(Timestamp(11), [9, 9], b"nope").unwrap_err();
        assert!(matches!(err, Error::ReadOnly));

        let err = db.set_earliest_timestamp(Timestamp(1)).unwrap_err();
        assert!(matches!(err, Error::ReadOnly));

        let err = db
            .with_state(|state| {
                state.components[&component_id]
                    .time_series
                    .push_buf(Timestamp(11), &2.0_f64.to_le_bytes())
            })
            .unwrap_err();
        assert!(matches!(err, Error::ReadOnly));

        db.with_state(|state| {
            let (timestamp, value) = state.components[&component_id]
                .time_series
                .latest()
                .unwrap();
            assert_eq!(*timestamp, Timestamp(10));
            assert_eq!(value, &1.0_f64.to_le_bytes());
            assert_eq!(
                state.component_metadata[&component_id].name,
                "archive.value"
            );
            assert!(!state.db_config.metadata.contains_key("ui.theme"));
        });

        drop(db);
        assert_eq!(
            std::fs::read(path.join("db_state")).unwrap(),
            db_state_before
        );
        assert_eq!(std::fs::read(&data_path).unwrap(), data_before);
        assert!(!path.join("msgs").join("2313").exists());
        assert!(
            !crate::assets_http::assets_dir(&path)
                .join("schematics/evil.kdl")
                .exists()
        );
    }

    #[test]
    fn opening_warns_only_about_samples_without_a_schema() {
        use tracing_subscriber::util::SubscriberInitExt;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("db");
        let entity = ComponentId::new("drone");
        let db = DB::create(path.clone()).unwrap();
        db.set_component_metadata(ComponentMetadata {
            component_id: entity,
            name: "drone".into(),
            metadata: Default::default(),
        })
        .unwrap();
        db.save_db_state().unwrap();
        drop(db);
        let warnings = dir.path().join("warnings");
        let open = || {
            let _log = tracing_subscriber::fmt()
                .with_writer(std::sync::Arc::new(
                    std::fs::File::create(&warnings).unwrap(),
                ))
                .with_max_level(tracing::Level::WARN)
                .set_default();
            DB::open_read_only(path.clone()).unwrap();
            std::fs::read_to_string(&warnings).unwrap()
        };
        assert_eq!(open(), "");
        std::fs::write(path.join(entity.to_string()).join("index"), []).unwrap();
        assert!(open().contains("Skipping component without schema"));
    }

    #[stellarator::test]
    async fn stalled_real_time_batched_client_closes_connection_on_write_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let db = Arc::new(DB::create(dir.path().join("db")).unwrap());
        let component_id = ComponentId::new("blob.payload");
        let payload_len = 64 * 1024;
        db.with_state_mut(|state| {
            state
                .insert_component(
                    component_id,
                    ComponentSchema::new(PrimType::U8, &[payload_len]),
                    &db.path,
                )
                .unwrap();
        });
        let sample = vec![0x5au8; payload_len];
        let push_sample = |ts: i64| {
            db.with_state(|state| {
                state.components[&component_id]
                    .time_series
                    .push_buf(Timestamp(ts), &sample)
                    .unwrap();
            });
            db.last_updated.update_max(Timestamp(ts));
        };
        push_sample(1);

        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).unwrap();
        let addr = listener.local_addr().unwrap();
        let server_db = db.clone();
        let server = stellarator::spawn(async move {
            let stream = listener.accept().await.unwrap();
            handle_conn(stream, server_db).await;
        });

        let client = TcpStream::connect(addr).await.unwrap();
        let (client_rx, client_tx) = client.split();
        let client_tx = PacketSink::new(client_tx);
        let stream_id = 42;
        client_tx
            .send(
                Stream {
                    behavior: StreamBehavior::RealTimeBatched,
                    id: stream_id,
                }
                .into_len_packet(),
            )
            .await
            .0
            .unwrap();
        client_tx
            .send(SubscribeLastUpdated.into_len_packet())
            .await
            .0
            .unwrap();

        // Wait for the server to register the batched stream filter, then stop reading
        // on the client socket while continuously writing large samples.
        for _ in 0..100 {
            if db.with_state(|s| s.real_time_stream_filters.contains_key(&stream_id)) {
                break;
            }
            stellarator::sleep(Duration::from_millis(10)).await;
        }
        assert!(db.with_state(|s| s.real_time_stream_filters.contains_key(&stream_id)));

        let stop_writing = Arc::new(AtomicBool::new(false));
        let stop_flag = stop_writing.clone();
        let writer_db = db.clone();
        let writer = stellarator::spawn(async move {
            let payload = vec![0x5au8; payload_len];
            let mut ts = 2i64;
            while !stop_flag.load(atomic::Ordering::Acquire) {
                writer_db.with_state(|state| {
                    state.components[&component_id]
                        .time_series
                        .push_buf(Timestamp(ts), &payload)
                        .unwrap();
                });
                writer_db.last_updated.update_max(Timestamp(ts));
                ts += 1;
                stellarator::sleep(Duration::from_millis(2)).await;
            }
        });

        enum Outcome {
            Closed,
            TimedOut,
        }
        let outcome = futures_lite::future::race(
            async {
                server.await.unwrap();
                Outcome::Closed
            },
            async {
                stellarator::sleep(TX_WRITE_TIMEOUT + Duration::from_secs(5)).await;
                Outcome::TimedOut
            },
        )
        .await;
        stop_writing.store(true, atomic::Ordering::Release);
        writer.await.unwrap();

        assert!(
            matches!(outcome, Outcome::Closed),
            "handle_conn did not close connection after real-time stream WriteTimeout"
        );
        // Yield briefly so the cancelled stream task finishes removing its filter.
        for _ in 0..50 {
            if !db.with_state(|s| s.real_time_stream_filters.contains_key(&stream_id)) {
                break;
            }
            stellarator::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            !db.with_state(|s| s.real_time_stream_filters.contains_key(&stream_id)),
            "stream filter leaked after WriteTimeout teardown"
        );
        // Keep client socket alive until after the server tears down the connection.
        drop((client_rx, client_tx));
    }

    #[stellarator::test]
    async fn disconnecting_idle_real_time_batched_client_cleans_up_filter() {
        let dir = tempfile::tempdir().unwrap();
        let db = Arc::new(DB::create(dir.path().join("db")).unwrap());
        let listener = TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0))).unwrap();
        let addr = listener.local_addr().unwrap();
        let server_db = db.clone();
        let server = stellarator::spawn(async move {
            let stream = listener.accept().await.unwrap();
            handle_conn(stream, server_db).await;
        });

        let client = TcpStream::connect(addr).await.unwrap();
        let (_client_rx, client_tx) = client.split();
        let client_tx = PacketSink::new(client_tx);
        let stream_id = 77;
        client_tx
            .send(
                Stream {
                    behavior: StreamBehavior::RealTimeBatched,
                    id: stream_id,
                }
                .into_len_packet(),
            )
            .await
            .0
            .unwrap();

        for _ in 0..100 {
            if db.with_state(|s| s.real_time_stream_filters.contains_key(&stream_id)) {
                break;
            }
            stellarator::sleep(Duration::from_millis(10)).await;
        }
        assert!(db.with_state(|s| s.real_time_stream_filters.contains_key(&stream_id)));

        // Close the client socket while the DB receives zero further writes.
        drop((_client_rx, client_tx));
        server.await.unwrap();

        for _ in 0..50 {
            if !db.with_state(|s| s.real_time_stream_filters.contains_key(&stream_id)) {
                break;
            }
            stellarator::sleep(Duration::from_millis(10)).await;
        }
        assert!(
            !db.with_state(|s| s.real_time_stream_filters.contains_key(&stream_id)),
            "idle RealTimeBatched stream filter was not cleaned up on disconnect"
        );
    }
}
