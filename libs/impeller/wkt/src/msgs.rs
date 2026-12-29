use impeller::{
    buf::IoBuf,
    schema::Schema,
    types::{
        ComponentId, Msg, MsgBuf, OwnedTable, OwnedTimeSeries, PacketId, Request, Timestamp,
        TryFromPacket,
    },
    vtable::{Field, Op, VTable},
};
use postcard_schema::Schema as PostcardSchema;
use postcard_schema::schema::owned::OwnedNamedType;
use serde::{Deserialize, Serialize};
use std::{borrow::Cow, path::PathBuf, time::Duration};
use std::{collections::HashMap, ops::Range};

use crate::{LastUpdated, metadata::ComponentMetadata};

#[derive(Serialize, Deserialize, Clone, postcard_schema::Schema)]
pub struct VTableMsg {
    pub id: PacketId,
    pub vtable: VTable<Vec<Op>, Vec<u8>, Vec<Field>>,
}

#[derive(Serialize, Deserialize, Debug, Clone, postcard_schema::Schema)]
pub struct Stream {
    #[serde(default)]
    pub behavior: StreamBehavior,
    #[serde(default)]
    pub id: StreamId,
}

/// Select the exact components delivered by a `RealTimeBatched` stream. An
/// empty `component_ids` list selects no component values.
#[derive(Serialize, Deserialize, Debug, Clone, postcard_schema::Schema)]
pub struct SetStreamFilter {
    pub id: StreamId,
    pub component_ids: Vec<ComponentId>,
    #[serde(default)]
    pub frequency: Option<u64>,
}

#[derive(Serialize, Deserialize, Debug, Clone, postcard_schema::Schema)]
pub struct VTableStream {
    pub id: PacketId,
}

impl Request for VTableStream {
    type Reply<B: IoBuf + Clone> = StreamReply<B>;
}

#[derive(Clone)]
pub enum StreamReply<B: IoBuf> {
    Table(OwnedTable<B>),
    VTable(VTableMsg),
    Timestamp(StreamTimestamp),
    ComponentMetadata(ComponentMetadata),
    Schema(DumpSchemaResp),
}

impl<B: IoBuf + Clone> TryFromPacket<B> for StreamReply<B> {
    fn try_from_packet(
        packet: &impeller::types::OwnedPacket<B>,
    ) -> Result<Self, impeller::error::Error> {
        match packet {
            impeller::types::OwnedPacket::Msg(m) if m.id == VTableMsg::ID => {
                let msg = m.parse::<VTableMsg>()?;
                Ok(Self::VTable(msg))
            }
            impeller::types::OwnedPacket::Msg(m) if m.id == StreamTimestamp::ID => {
                let msg = m.parse::<StreamTimestamp>()?;
                Ok(Self::Timestamp(msg))
            }
            impeller::types::OwnedPacket::Msg(m) if m.id == ComponentMetadata::ID => {
                let msg = m.parse::<ComponentMetadata>()?;
                Ok(Self::ComponentMetadata(msg))
            }
            impeller::types::OwnedPacket::Msg(m) if m.id == DumpSchemaResp::ID => {
                let msg = m.parse::<DumpSchemaResp>()?;
                Ok(Self::Schema(msg))
            }
            impeller::types::OwnedPacket::Table(table) => Ok(Self::Table(table.clone())),
            _ => Err(impeller::error::Error::InvalidPacket),
        }
    }
}

impl Request for Stream {
    type Reply<B: IoBuf + Clone> = StreamReply<B>;
}

#[derive(Serialize, Deserialize, Default, Debug, Clone, postcard_schema::Schema)]
pub struct FixedRateOp {
    pub stream_id: StreamId,
    pub behavior: FixedRateBehavior,
}

#[derive(Serialize, Deserialize, Debug, Clone, postcard_schema::Schema)]
pub struct FixedRateBehavior {
    pub initial_timestamp: InitialTimestamp,
    /// The time interval between each tick in nanoseconds
    pub timestep: u64,
    /// The number of ticks per second
    pub frequency: u64,
}

impl Default for FixedRateBehavior {
    fn default() -> Self {
        Self {
            initial_timestamp: Default::default(),
            timestep: (1e9 / 60.0) as u64,
            frequency: 60,
        }
    }
}

#[derive(Serialize, Deserialize, Default, Debug, Clone, postcard_schema::Schema)]
pub enum InitialTimestamp {
    #[default]
    Earliest,
    Latest,
    Manual(Timestamp),
}

#[derive(Serialize, Deserialize, Default, Debug, Clone, postcard_schema::Schema)]
pub enum StreamBehavior {
    #[default]
    RealTime,
    FixedRate(FixedRateBehavior),
    /// Like `RealTime`, but batches all components into a single handler that
    /// wakes once per `db.last_updated` notification instead of spawning a
    /// separate task per component.  This dramatically reduces scheduler
    /// pressure in simulations with many components (e.g. 37 components at
    /// 300 Hz drops from 11 100 wake-ups/sec to 300).
    ///
    /// Use `RealTime` for latency-sensitive real-world telemetry where each
    /// component must be sent as soon as it arrives.
    RealTimeBatched,
}

pub type StreamId = u64;

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct SetStreamState {
    pub id: StreamId,
    pub playing: Option<bool>,
    pub timestamp: Option<Timestamp>,
    pub time_step: Option<Duration>,
    pub frequency: Option<u64>,
}

impl SetStreamState {
    pub fn rewind(id: StreamId, tick: Timestamp) -> Self {
        Self {
            id,
            playing: None,
            timestamp: Some(tick),
            time_step: None,
            frequency: None,
        }
    }
}

impl Msg for SetStreamState {
    const ID: PacketId = [224, 2];
}

#[derive(Serialize, Deserialize, Debug)]
pub struct GetTimeSeries {
    pub id: PacketId,
    pub range: Range<Timestamp>,
    pub component_id: ComponentId,
    pub limit: Option<usize>,
}

impl Msg for GetTimeSeries {
    const ID: PacketId = [224, 3];
}

impl Request for GetTimeSeries {
    type Reply<B: IoBuf + Clone> = OwnedTimeSeries<B>;
}

#[derive(Serialize, Deserialize, Debug)]
pub struct GetTimeSeriesPredecessor {
    pub id: PacketId,
    pub timestamp: Timestamp,
    pub component_id: ComponentId,
}

impl Msg for GetTimeSeriesPredecessor {
    const ID: PacketId = [224, 7];
}

impl Request for GetTimeSeriesPredecessor {
    type Reply<B: IoBuf + Clone> = OwnedTimeSeries<B>;
}

#[derive(Serialize, Deserialize)]
pub struct SchemaMsg(pub Schema<Vec<u64>>);
impl Msg for SchemaMsg {
    const ID: PacketId = [224, 4];
}

#[derive(Serialize, Deserialize)]
pub struct GetSchema {
    pub component_id: ComponentId,
}

impl Msg for GetSchema {
    const ID: PacketId = [224, 5];
}

impl Request for GetSchema {
    type Reply<B: IoBuf + Clone> = SchemaMsg;
}

#[derive(Clone, Serialize, Deserialize)]
pub struct GetComponentMetadata {
    pub component_id: ComponentId,
}

impl Msg for GetComponentMetadata {
    const ID: PacketId = [224, 6];
}

impl Request for GetComponentMetadata {
    type Reply<B: IoBuf + Clone> = crate::ComponentMetadata;
}

#[derive(Clone, Serialize, Deserialize, Debug, postcard_schema::Schema)]
#[serde(transparent)]
pub struct SetComponentMetadata(pub ComponentMetadata);

impl SetComponentMetadata {
    pub fn new(component_id: impl Into<ComponentId>, name: impl ToString) -> Self {
        let component_id = component_id.into();
        let name = name.to_string();
        Self(ComponentMetadata {
            component_id,
            metadata: Default::default(),
            name,
        })
    }

    pub fn metadata(mut self, metadata: std::collections::HashMap<String, String>) -> Self {
        self.0.metadata = metadata;
        self
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct DumpMetadata;

impl Msg for DumpMetadata {
    const ID: PacketId = [224, 14];
}

impl Request for DumpMetadata {
    type Reply<B: IoBuf + Clone> = DumpMetadataResp;
}

#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct DumpMetadataResp {
    pub component_metadata: Vec<ComponentMetadata>,
    pub msg_metadata: Vec<MsgMetadata>,
    pub db_config: DbConfig,
}

impl Msg for DumpMetadataResp {
    const ID: PacketId = [224, 15];
}

#[derive(Serialize, Deserialize, Debug)]
pub struct SubscribeLastUpdated;

impl Msg for SubscribeLastUpdated {
    const ID: PacketId = [224, 17];
}

impl Msg for LastUpdated {
    const ID: PacketId = [224, 18];
}

impl Request for SubscribeLastUpdated {
    type Reply<B: IoBuf + Clone> = LastUpdated;
}

#[derive(Serialize, Deserialize, Debug, Default)]
pub struct SetDbConfig {
    pub recording: Option<bool>,
    pub metadata: HashMap<String, String>,
}

pub const EDITOR_STARTUP_GATE_ENV: &str = "ELODIN_EDITOR_STARTUP_GATE";
pub const EDITOR_STARTUP_GATE_METADATA_KEY: &str = "editor.startup_gate";

impl Msg for SetDbConfig {
    const ID: PacketId = [224, 19];
}

/// Editor→DB asset upload: stores `bytes` at `{db}/assets/<key>`.
///
/// `key` is sanitized server-side (rejects `..` and absolute paths). Used to
/// mirror assets added at runtime (e.g. a generated skybox's `manifest.ron`
/// and cubemap) so followers and the render-server can fetch them over the DB
/// asset HTTP server. It is a generic asset feature, not skybox-specific.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct StoreAsset {
    pub key: String,
    pub bytes: Vec<u8>,
}

impl Msg for StoreAsset {
    const ID: PacketId = [224, 40];
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Resource))]
pub struct DbConfig {
    pub recording: bool,
    pub default_stream_time_step: Duration,
    #[serde(serialize_with = "crate::metadata::sorted")]
    pub metadata: HashMap<String, String>,
}

impl DbConfig {
    const TIME_START_TIMESTAMP_KEY: &'static str = "time.start_timestamp";
    const VERSION_CREATED_KEY: &'static str = "version.created";
    const VERSION_LAST_OPENED_KEY: &'static str = "version.last_opened";
    /// Monotonic counter bumped on every asset write (HTTP `PUT`, `StoreAsset`).
    /// Consumers watch it to reload/re-mirror when asset *bytes* change without
    /// the `schematic.active` pointer moving (RFD #724).
    pub const ASSETS_REVISION_KEY: &'static str = "assets.revision";

    /// Set the version that created this database
    pub fn set_version_created(&mut self, version: impl Into<String>) {
        self.metadata
            .insert(Self::VERSION_CREATED_KEY.to_string(), version.into());
    }

    /// Get the version that created this database
    pub fn version_created(&self) -> Option<&str> {
        self.metadata
            .get(Self::VERSION_CREATED_KEY)
            .map(String::as_str)
    }

    /// Set the version that last opened this database
    pub fn set_version_last_opened(&mut self, version: impl Into<String>) {
        self.metadata
            .insert(Self::VERSION_LAST_OPENED_KEY.to_string(), version.into());
    }

    /// Get the version that last opened this database
    pub fn version_last_opened(&self) -> Option<&str> {
        self.metadata
            .get(Self::VERSION_LAST_OPENED_KEY)
            .map(String::as_str)
    }

    /// Asset key of the active schematic under `{db}/assets/`
    /// (e.g. `schematics/main.kdl`). Consumers fetch it over the Asset Server
    /// HTTP (RFD #724).
    pub fn set_schematic_active(&mut self, key: impl Into<String>) {
        self.metadata
            .insert("schematic.active".to_string(), key.into());
    }

    pub fn schematic_active(&self) -> Option<&str> {
        self.metadata
            .get("schematic.active")
            .filter(|key| !key.is_empty())
            .map(String::as_str)
    }

    pub fn set_skybox_active(&mut self, name: Option<&str>) {
        match name {
            Some(name) => {
                self.metadata
                    .insert("skybox.active".to_string(), name.to_string());
            }
            None => {
                self.metadata.remove("skybox.active");
            }
        }
    }

    pub fn skybox_active(&self) -> Option<&str> {
        self.metadata
            .get("skybox.active")
            .filter(|name| !name.is_empty())
            .map(String::as_str)
    }

    /// Headless/render-server skybox intent from metadata alone.
    ///
    /// - `None` — key absent (no opinion; derive from the active schematic instead)
    /// - `Some(None)` — key present but empty (explicit clear)
    /// - `Some(Some(name))` — active skybox name
    pub fn skybox_active_desired(&self) -> Option<Option<String>> {
        self.metadata.get("skybox.active").map(|raw| {
            if raw.is_empty() {
                None
            } else {
                Some(raw.clone())
            }
        })
    }

    /// Current asset revision (0 when never written).
    pub fn assets_revision(&self) -> u64 {
        self.metadata
            .get(Self::ASSETS_REVISION_KEY)
            .and_then(|value| value.parse().ok())
            .unwrap_or(0)
    }

    /// Bump the asset revision, returning the new value. Saturates rather than
    /// wrapping so consumers never observe a spurious "went backwards".
    pub fn bump_assets_revision(&mut self) -> u64 {
        let next = self.assets_revision().saturating_add(1);
        self.metadata
            .insert(Self::ASSETS_REVISION_KEY.to_string(), next.to_string());
        next
    }

    pub fn set_time_start_timestamp_micros(&mut self, timestamp: i64) {
        self.metadata.insert(
            Self::TIME_START_TIMESTAMP_KEY.to_string(),
            timestamp.to_string(),
        );
    }

    /// Recorded by a simulation as `playback.default_speed`. Absent on a
    /// database that never declared one: the 10 ms stream step is a server
    /// default, not a playback speed, so it must not be inverted into one.
    pub const DEFAULT_PLAYBACK_SPEED_KEY: &'static str = "playback.default_speed";

    pub fn default_playback_speed(&self) -> Option<f64> {
        let speed: f64 = self
            .metadata
            .get(Self::DEFAULT_PLAYBACK_SPEED_KEY)?
            .parse()
            .ok()?;
        (speed.is_finite() && speed > 0.0).then_some(speed)
    }

    pub fn time_start_timestamp_micros(&self) -> Option<i64> {
        self.metadata
            .get(Self::TIME_START_TIMESTAMP_KEY)
            .and_then(|value| value.parse().ok())
    }

    /// Advertised by the serving DB on client-facing replies only; never
    /// persisted or replicated, so it reflects the running binary.
    const EXACT_STREAM_FILTER_KEY: &'static str = "capability.exact_stream_filter";

    pub fn advertise_exact_stream_filter(&mut self) {
        self.metadata
            .insert(Self::EXACT_STREAM_FILTER_KEY.to_string(), "1".to_string());
    }

    /// Whether the DB treats an empty [`SetStreamFilter`] as "no components".
    /// Older DBs treat it as unfiltered, and DBs predating the message log it
    /// as telemetry instead of applying it.
    pub fn supports_exact_stream_filter(&self) -> bool {
        self.metadata.contains_key(Self::EXACT_STREAM_FILTER_KEY)
    }
}

impl Default for DbConfig {
    fn default() -> Self {
        Self {
            recording: true,
            default_stream_time_step: Duration::from_millis(10),
            metadata: Default::default(),
        }
    }
}

impl Msg for DbConfig {
    const ID: PacketId = [224, 20];
}

#[derive(Serialize, Deserialize, Debug)]
pub struct GetDbSettings;

impl Msg for GetDbSettings {
    const ID: PacketId = [224, 21];
}

#[derive(Serialize, Deserialize)]
pub struct NewConnection;

impl Msg for NewConnection {
    const ID: PacketId = [225, 1];
}

#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct ConnectionSettings {
    /// When true, the server sends no replies on this connection.
    pub silent: bool,
}

impl Msg for ConnectionSettings {
    const ID: PacketId = [224, 39];
}

macro_rules! impl_user_data_msg {
    ($t: ty) => {
        #[cfg(feature = "mlua")]
        impl mlua::UserData for $t {
            fn add_methods<T: mlua::UserDataMethods<Self>>(methods: &mut T) {
                methods.add_method("msg", |_, this, ()| {
                    use impeller::types::IntoLenPacket;
                    let msg = this.into_len_packet().inner;
                    Ok(msg)
                });
            }
        }
        #[cfg(feature = "mlua")]
        impl mlua::FromLua for $t {
            fn from_lua(value: mlua::Value, lua: &mlua::Lua) -> mlua::Result<Self> {
                mlua::LuaSerdeExt::from_value(lua, value)
            }
        }
    };
}

impl_user_data_msg!(VTableStream);
impl_user_data_msg!(VTableMsg);
impl_user_data_msg!(Stream);
impl_user_data_msg!(MsgStream);
impl_user_data_msg!(SetStreamState);
impl_user_data_msg!(SetComponentMetadata);
impl_user_data_msg!(ConnectionSettings);
impl_user_data_msg!(UdpUnicast);
impl_user_data_msg!(UdpVTableStream);

#[derive(Serialize, Deserialize)]
pub struct GetEarliestTimestamp;

impl Msg for GetEarliestTimestamp {
    const ID: PacketId = [224, 22];
}

impl Request for GetEarliestTimestamp {
    type Reply<B: IoBuf + Clone> = EarliestTimestamp;
}

#[derive(Serialize, Deserialize, Clone, Copy)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Resource))]
pub struct EarliestTimestamp(pub Timestamp);

impl Msg for EarliestTimestamp {
    const ID: PacketId = [224, 23];
}

#[derive(Serialize, Deserialize, Clone, Copy)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Resource))]
pub struct DumpSchema;

impl Msg for DumpSchema {
    const ID: PacketId = [224, 24];
}

#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct DumpSchemaResp {
    pub schemas: HashMap<ComponentId, Schema<Vec<u64>>>,
    /// Per-component start timestamps (the `extra` field from the index
    /// AppendLog header).  Used by followers to create components with
    /// matching on-disk binary representations.
    #[serde(default)]
    pub start_timestamps: HashMap<ComponentId, Timestamp>,
}

impl Msg for DumpSchemaResp {
    const ID: PacketId = [224, 25];
}

impl Request for DumpSchema {
    type Reply<B: IoBuf + Clone> = DumpSchemaResp;
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
pub struct DumpTimeRanges;

impl Msg for DumpTimeRanges {
    const ID: PacketId = [224, 44];
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComponentTimeRange {
    pub min: Timestamp,
    pub max: Timestamp,
    pub count: u64,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq, Eq)]
pub struct DumpTimeRangesResp {
    pub ranges: HashMap<ComponentId, ComponentTimeRange>,
}

impl Msg for DumpTimeRangesResp {
    const ID: PacketId = [224, 45];
}

impl Request for DumpTimeRanges {
    type Reply<B: IoBuf + Clone> = DumpTimeRangesResp;
}

#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct StreamTimestamp {
    pub timestamp: Timestamp,
    pub stream_id: StreamId,
}

impl Msg for StreamTimestamp {
    const ID: PacketId = [224, 26];
}

#[derive(Clone, Serialize, Deserialize, Debug)]
#[repr(transparent)]
pub struct SQLQuery(pub String);

impl Msg for SQLQuery {
    const ID: PacketId = [224, 27];
}

impl_user_data_msg!(SQLQuery);

/// Query for sparkline data with server-side LTTB downsampling.
/// Returns downsampled time series data optimized for visualization.
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct SparklineQuery {
    /// The table name to query (sanitized component name)
    pub table_name: String,
    /// Maximum number of points to return (will use LTTB downsampling if data exceeds this)
    pub max_points: u32,
}

impl Msg for SparklineQuery {
    const ID: PacketId = [224, 36];
}

impl_user_data_msg!(SparklineQuery);

impl Request for SparklineQuery {
    type Reply<B: IoBuf + Clone> = ArrowIPC<'static>;
}

/// Query for plot overview data with server-side LTTB downsampling.
/// Used for initial load of large historical datasets in the plot panel.
/// Returns downsampled time series data optimized for visualization.
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct PlotOverviewQuery {
    /// Packet ID for request/response correlation
    pub id: PacketId,
    /// The component ID to query
    pub component_id: ComponentId,
    /// Time range to query
    pub range: Range<Timestamp>,
    /// Maximum number of points to return per element (will use LTTB downsampling if data exceeds this)
    pub max_points: u32,
    /// Which element of a vector component to query (0 for scalar components)
    pub element_index: usize,
}

impl Msg for PlotOverviewQuery {
    const ID: PacketId = [224, 32];
}

impl_user_data_msg!(PlotOverviewQuery);

impl Request for PlotOverviewQuery {
    type Reply<B: IoBuf + Clone> = OwnedTimeSeries<B>;
}

#[derive(Clone, Serialize, Deserialize, Debug)]
#[repr(transparent)]
pub struct ArrowIPC<'a> {
    pub batch: Option<Cow<'a, [u8]>>,
}

impl Msg for ArrowIPC<'_> {
    const ID: PacketId = [224, 28];
}

#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct ErrorResponse {
    pub description: String,
}

impl std::fmt::Display for ErrorResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.description)
    }
}

impl Msg for ErrorResponse {
    const ID: PacketId = [224, 29];
}

impl Request for SQLQuery {
    type Reply<B: IoBuf + Clone> = ArrowIPC<'static>;
}

/// Schema identity for raw-byte message streams (e.g. H.264 NAL).
/// Used as `MsgMetadata.schema` when payload is opaque bytes, not postcard-encoded.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq, postcard_schema::Schema)]
pub struct OpaqueBytes {
    pub data: Vec<u8>,
}

/// Returns the schema for [`OpaqueBytes`], for use in [`MsgMetadata`] when the stream
/// payload is raw bytes (e.g. H.264 Annex B).
pub fn opaque_bytes_msg_schema() -> OwnedNamedType {
    <OpaqueBytes as PostcardSchema>::SCHEMA.into()
}

/// A structured log entry for flight-software text logging via [`MsgLog`].
///
/// Level values: 0 = trace, 1 = debug, 2 = info, 3 = warn, 4 = error.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq, postcard_schema::Schema)]
pub struct LogEntry {
    pub level: u8,
    pub message: String,
}

/// Returns the schema for [`LogEntry`], for use in [`MsgMetadata`] when the
/// stream carries structured log messages.
pub fn log_entry_msg_schema() -> OwnedNamedType {
    <LogEntry as PostcardSchema>::SCHEMA.into()
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct MsgMetadata {
    pub name: String,
    pub schema: OwnedNamedType,
    pub metadata: HashMap<String, String>,
}

impl Msg for MsgMetadata {
    const ID: PacketId = [224, 30];
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct SetMsgMetadata {
    pub id: PacketId,
    pub metadata: MsgMetadata,
}

impl Msg for SetMsgMetadata {
    const ID: PacketId = [224, 31];
}

#[derive(Serialize, Deserialize, Debug, Clone, postcard_schema::Schema)]
pub struct MsgStream {
    pub msg_id: PacketId,
}

impl Request for MsgStream {
    type Reply<B: IoBuf + Clone> = MsgBuf<B>;
}

#[derive(Serialize, Deserialize, Debug, Clone, postcard_schema::Schema)]
pub struct FixedRateMsgStream {
    pub msg_id: PacketId,
    pub fixed_rate: FixedRateOp,
}

impl Request for FixedRateMsgStream {
    type Reply<B: IoBuf + Clone> = MsgBuf<B>;
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct GetMsgMetadata {
    pub msg_id: PacketId,
}

impl Msg for GetMsgMetadata {
    const ID: PacketId = [224, 33];
}

impl Request for GetMsgMetadata {
    type Reply<B: IoBuf + Clone> = MsgMetadata;
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct GetMsgs {
    pub msg_id: PacketId,
    pub range: Range<Timestamp>,
    pub limit: Option<usize>,
}

impl Msg for GetMsgs {
    const ID: PacketId = [224, 34];
}

impl Request for GetMsgs {
    type Reply<B: IoBuf + Clone> = MsgBatch;
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct MsgBatch {
    pub data: Vec<(Timestamp, Vec<u8>)>,
}

impl Msg for MsgBatch {
    const ID: PacketId = [224, 35];
}

#[derive(Serialize, Deserialize, Debug, Clone, postcard_schema::Schema)]
pub struct UdpUnicast {
    pub stream: Stream,
    pub addr: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, postcard_schema::Schema)]
pub struct UdpVTableStream {
    pub id: PacketId,
    pub addr: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, postcard_schema::Schema)]
pub struct SaveArchive {
    pub path: PathBuf,
    pub format: ArchiveFormat,
}

#[derive(Serialize, Deserialize, Debug, Clone, postcard_schema::Schema)]
pub struct ArchiveSaved {
    pub path: PathBuf,
}

impl Request for SaveArchive {
    type Reply<B: IoBuf + Clone> = ArchiveSaved;
}

#[derive(Serialize, Deserialize, Debug, Clone, postcard_schema::Schema)]
#[serde(rename_all = "snake_case")]
pub enum ArchiveFormat {
    ArrowIpc,
    Parquet,
    Csv,
}

/// Request a unified replication stream from the source database.
///
/// The source will stream ALL data (components, messages, metadata, schemas)
/// through a coalescing buffer that batches small packets into writes of
/// approximately `target_packet_size` bytes, reducing network overhead when
/// the source has many components.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct FollowStream {
    /// Target size in bytes for coalesced TCP writes (default: 1500).
    /// Small outgoing packets are buffered until this size is reached
    /// or a flush timeout expires.
    pub target_packet_size: u32,
}

impl Msg for FollowStream {
    const ID: PacketId = [224, 37];
}

/// Indexed follow protocol extension. The legacy prefix stays readable by old
/// sources, but followers require an explicit acknowledgement before replication.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct FollowStreamV2 {
    pub target_packet_size: u32,
    pub version: u8,
}
impl Msg for FollowStreamV2 {
    const ID: PacketId = FollowStream::ID;
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct FollowStreamReady {
    pub message_logs: Vec<PacketId>,
}
impl Msg for FollowStreamReady {
    const ID: PacketId = [224, 42];
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum FollowMessage {
    Log {
        id: PacketId,
        generation: [u8; 16],
        count: u64,
    },
    Entry {
        id: PacketId,
        generation: [u8; 16],
        index: u64,
        timestamp: Timestamp,
        payload: Vec<u8>,
    },
}
impl Msg for FollowMessage {
    const ID: PacketId = [224, 43];
}

/// Like [`MsgStream`], but responses use `MsgWithTimestamp` packets that
/// preserve the original source timestamps.  Used by the `FollowStream`
/// handler for message replication.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct TimestampedMsgStream {
    pub msg_id: PacketId,
}

impl Request for TimestampedMsgStream {
    type Reply<B: IoBuf + Clone> = MsgBuf<B>;
}

impl Msg for TimestampedMsgStream {
    const ID: PacketId = [224, 38];
}

#[derive(Serialize, Deserialize, Default, Debug, Clone, postcard_schema::Schema)]
pub struct MeanOp {
    pub window: u16,
}

#[cfg(test)]
mod skybox_metadata_tests {
    use super::DbConfig;

    #[test]
    fn skybox_active_desired_distinguishes_clear_from_missing_key() {
        let mut config = DbConfig::default();
        assert!(config.skybox_active_desired().is_none());

        config
            .metadata
            .insert("skybox.active".to_string(), String::new());
        assert_eq!(config.skybox_active_desired(), Some(None));

        config.set_skybox_active(Some("seaport"));
        assert_eq!(
            config.skybox_active_desired(),
            Some(Some("seaport".to_string()))
        );
    }

    #[test]
    fn default_playback_speed_ignores_a_database_that_never_declared_one() {
        let config = DbConfig::default();
        assert!(config.default_playback_speed().is_none());

        let mut declared = DbConfig::default();
        declared.metadata.insert(
            DbConfig::DEFAULT_PLAYBACK_SPEED_KEY.to_string(),
            "30".to_string(),
        );
        assert_eq!(declared.default_playback_speed(), Some(30.0));
    }
}
