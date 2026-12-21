use crate::Timestamp;
use impeller::types::{ComponentId, PacketId, PrimType};
use impeller_wkt::{ErrorResponse, StreamId};
use std::{io, ops::Range, path::PathBuf};
use thiserror::Error;

fn fmt_misaligned_component(name: &Option<String>, id: &ComponentId) -> String {
    match name {
        Some(name) => format!("{name} ({id})"),
        None => id.to_string(),
    }
}

#[derive(Debug, Error)]
pub enum Error {
    #[error("follow message history diverged for {id:?}; use a fresh follower database")]
    FollowHistoryChanged { id: PacketId },
    #[error("source does not support indexed follow replication; upgrade the source database")]
    FollowProtocolUnsupported,
    #[error("map overflow")]
    MapOverflow,
    #[error("stellarator {0}")]
    Stellar(stellarator::Error),
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("impeller_stella {0}")]
    ImpellerStella(impeller_stellar::Error),
    #[error("impeller {0}")]
    Impeller(#[from] impeller::error::Error),
    #[error("component not found {0}")]
    ComponentNotFound(ComponentId),
    #[error(
        "vtable {packet_id:?} layout misaligned at component {}: offset {offset} is not {required_align}-byte aligned for {prim_type}; check prior fields/padding",
        fmt_misaligned_component(component_name, component_id)
    )]
    VtableFieldMisaligned {
        packet_id: PacketId,
        component_id: ComponentId,
        component_name: Option<String>,
        offset: usize,
        prim_type: PrimType,
        required_align: usize,
    },
    #[error("postcard error {0}")]
    Postcard(#[from] postcard::Error),
    #[error("invalid component id")]
    InvalidComponentId,
    #[error("time travel - you tried to push a time stamp in the past")]
    TimeTravel,
    #[error("datafusion {0}")]
    DataFusion(#[from] datafusion::error::DataFusionError),
    #[error("arrow  {0}")]
    Arrow(#[from] arrow::error::ArrowError),
    #[error("stream not found {0}")]
    StreamNotFound(StreamId),
    #[error(
        "time range out of bounds {range:?} for component {component_id} with latest timestamp {latest:?}"
    )]
    TimeRangeOutOfBounds {
        range: Range<Timestamp>,
        latest: Option<Timestamp>,
        component_id: ComponentId,
    },
    #[error("invalid msg id")]
    InvalidMsgId,
    #[error("msg not found {0:?}")]
    MsgNotFound(PacketId),
    #[error("bad message")]
    BadMessage,
    #[error("unsupported archive format")]
    UnsupportedArchiveFormat,
    #[cfg(feature = "parquet")]
    #[error("parquet {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    #[cfg(feature = "mcap-export")]
    #[error("mcap {0}")]
    Mcap(#[from] mcap::McapError),
    #[error("schema mismatch")]
    SchemaMismatch,
    #[error("missing db_state file at {0}")]
    MissingDbState(PathBuf),
    #[error("fix_timestamps: {0}")]
    FixTimestamps(String),
    #[error("operation cancelled")]
    Cancelled,
    #[error("write timeout (client not reading)")]
    WriteTimeout,
    #[error("database is read-only")]
    ReadOnly,
}

impl From<impeller_stellar::Error> for Error {
    fn from(value: impeller_stellar::Error) -> Self {
        match value {
            impeller_stellar::Error::Stellar(error) => Error::from(error),
            err => Error::ImpellerStella(err),
        }
    }
}

impl From<stellarator::Error> for Error {
    fn from(value: stellarator::Error) -> Self {
        match value {
            stellarator::Error::Io(err) => Error::from(err),
            err => Error::Stellar(err),
        }
    }
}

impl Error {
    pub fn is_stream_closed(&self) -> bool {
        match self {
            Error::WriteTimeout => true,
            Error::Stellar(stellarator::Error::EOF) => true,
            Error::Io(err)
                if err.kind() == io::ErrorKind::BrokenPipe
                    || err.kind() == io::ErrorKind::ConnectionReset =>
            {
                true
            }
            _ => false,
        }
    }
}

impl From<Error> for ErrorResponse {
    fn from(val: Error) -> Self {
        ErrorResponse {
            description: val.to_string(),
        }
    }
}
