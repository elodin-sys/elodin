use std::{io::Write, net::SocketAddr, path::PathBuf};

use clap::{Parser, Subcommand, ValueEnum};
use elodin_db::Server;
use impeller::vtable;
use miette::IntoDiagnostic;
use postcard_c_codegen::SchemaExt;
use tracing::info;
use tracing_subscriber::EnvFilter;
#[cfg(feature = "tracy")]
use tracing_subscriber::prelude::*;

#[derive(Parser, Clone)]
#[command(
    version = concat!(env!("CARGO_PKG_VERSION"), "+", env!("GIT_HASH")),
    about,
    long_about = None
)]
pub struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Clone)]
enum Commands {
    #[command(about = "Run the Elodin database server")]
    Run(RunArgs),
    #[command(about = "Run a Lua script or launch a REPL")]
    Lua(impeller_cli::Args),
    #[command(about = "Generate C++ header files")]
    GenCpp,
    #[command(
        name = "fix-timestamps",
        about = "Fix monotonic timestamps in a database"
    )]
    FixTimestamps(FixTimestampsArgs),
    #[command(about = "Merge two databases into one with optional prefixes")]
    Merge(MergeArgs),
    #[command(about = "Remove empty components from a database")]
    Prune(PruneArgs),
    #[command(
        about = "Truncate preallocated (sparse) database files to their real size for archival"
    )]
    Compact(CompactArgs),
    #[command(about = "Trim a database to a time range, removing data outside the window")]
    Trim(TrimArgs),
    #[command(about = "Clear all data from a database, preserving schemas")]
    Truncate(TruncateArgs),
    #[command(
        name = "time-align",
        about = "Align component timestamps to a target timestamp"
    )]
    TimeAlign(TimeAlignArgs),
    #[command(
        name = "time-shift",
        about = "Add one timestamp offset to every selected component"
    )]
    TimeShift(TimeShiftArgs),
    #[command(about = "Drop (delete) components from a database")]
    Drop(DropArgs),
    #[command(about = "Display information about a database")]
    Info(InfoArgs),
    #[command(about = "Run query from a database file and print results")]
    Query(elodin_db::query::QueryArgs),
    #[command(
        name = "list-components",
        about = "List all component names in a database"
    )]
    ListComponents(ListComponentsArgs),
    #[command(about = "Export database contents to parquet, arrow-ipc, or csv files")]
    Export(ExportArgs),
    #[cfg(feature = "video-export")]
    #[command(
        name = "export-videos",
        about = "Export video message logs to MP4 files"
    )]
    ExportVideos(ExportVideosArgs),
    #[command(
        name = "import-video",
        about = "Import an H.264 MP4 as an asset and a frame-index time series"
    )]
    ImportVideo(ImportVideoArgs),
}

#[derive(clap::Args, Clone, Debug)]
struct RunArgs {
    #[clap(default_value = "[::]:2240", help = "Address to bind the server to")]
    addr: SocketAddr,
    #[clap(help = "Path to the data directory")]
    path: Option<PathBuf>,
    #[clap(
        long,
        value_enum,
        default_value = "info",
        help = "Log level (error, warn, info, debug, trace)"
    )]
    log_level: LogLevel,
    #[clap(
        long,
        value_name = "TIMESTAMP",
        value_parser = clap::value_parser!(elodin_db::query::RowDescription),
        allow_negative_numbers = true,
        allow_hyphen_values = true,
        conflicts_with = "read_only",
        help = "Absolute timestamp since the Unix epoch, e.g. 1764547200s or 1764547200000000us (a bare number is microseconds)"
    )]
    start_timestamp: Option<elodin_db::query::RowDescription>,
    #[clap(long, help = "Path to the configuration file")]
    pub config: Option<PathBuf>,
    #[cfg(feature = "axum")]
    #[clap(long, help = "Address to bind the HTTP server to")]
    http_addr: Option<SocketAddr>,
    #[cfg(feature = "grpc")]
    #[clap(
        long,
        value_parser = clap::builder::NonEmptyStringValueParser::new(),
        help = "Bearer token required by the gRPC server"
    )]
    grpc_auth_token: Option<String>,
    #[cfg(feature = "grpc")]
    #[clap(
        long,
        conflicts_with = "grpc_auth_token",
        help = "Don't start the gRPC server or bind its port"
    )]
    no_grpc: bool,
    #[clap(long, hide = true, conflicts_with = "read_only")]
    reset: bool,
    #[clap(
        long,
        help = "Source assets/ tree to ingest into the DB on creation (overrides ELODIN_ASSETS)"
    )]
    assets: Option<PathBuf>,
    #[clap(
        long,
        conflicts_with = "read_only",
        help = "Follow another elodin-db instance, replicating all data"
    )]
    follows: Option<SocketAddr>,
    #[clap(
        long,
        default_value = "1500",
        help = "Target packet size in bytes for follow streaming (data is buffered to this size before sending)"
    )]
    follow_packet_size: usize,
    #[clap(
        long,
        conflicts_with_all = ["follows", "reset", "start_timestamp"],
        help = "Open an existing database read-only and reject client writes"
    )]
    read_only: bool,
}

#[derive(clap::Args, Clone, Debug)]
struct FixTimestampsArgs {
    #[clap(help = "Path to the database directory")]
    path: PathBuf,
    #[clap(long, help = "Show what would be changed without modifying")]
    dry_run: bool,
    #[clap(long, short, help = "Skip confirmation prompt")]
    yes: bool,
    #[clap(
        long,
        value_enum,
        default_value = "wall-clock",
        help = "Clock to use as reference when computing offsets"
    )]
    reference: ReferenceClockArg,
}

#[derive(clap::Args, Clone, Debug)]
struct PruneArgs {
    #[clap(help = "Path to the database directory")]
    path: PathBuf,
    #[clap(long, help = "Show what would be pruned without modifying")]
    dry_run: bool,
    #[clap(long, short, help = "Skip confirmation prompt")]
    yes: bool,
}

#[derive(clap::Args, Clone, Debug)]
struct CompactArgs {
    #[clap(help = "Path to the database directory")]
    path: PathBuf,
    #[clap(long, help = "Show what would be reclaimed without modifying")]
    dry_run: bool,
}

#[derive(clap::Args, Clone, Debug)]
struct TrimArgs {
    #[clap(help = "Path to the database directory")]
    path: PathBuf,
    #[clap(
        long,
        help = "Remove the first N microseconds of data (from the start of the recording)"
    )]
    from_start: Option<i64>,
    #[clap(
        long,
        help = "Remove the last N microseconds of data (from the end of the recording)"
    )]
    from_end: Option<i64>,
    #[clap(long, short, help = "Output path (modifies in place if not specified)")]
    output: Option<PathBuf>,
    #[clap(long, help = "Show what would be trimmed without modifying")]
    dry_run: bool,
    #[clap(long, short, help = "Skip confirmation prompt")]
    yes: bool,
}

#[derive(clap::Args, Clone, Debug)]
struct TruncateArgs {
    #[clap(help = "Path to the database directory")]
    path: PathBuf,
    #[clap(long, help = "Show what would be truncated without modifying")]
    dry_run: bool,
    #[clap(long, short, help = "Skip confirmation prompt")]
    yes: bool,
}

#[derive(clap::Args, Clone, Debug)]
struct TimeAlignArgs {
    #[clap(help = "Path to the database directory")]
    path: PathBuf,
    #[clap(long, help = "Target timestamp (seconds) to align first sample to")]
    timestamp: f64,
    #[clap(long, help = "Align all components")]
    all: bool,
    #[clap(long, help = "Specific component name to align")]
    component: Option<String>,
    #[clap(long, help = "Show what would be changed without modifying")]
    dry_run: bool,
    #[clap(long, short, help = "Skip confirmation prompt")]
    yes: bool,
}

#[derive(clap::Args, Clone, Debug)]
struct TimeShiftArgs {
    #[clap(help = "Path to the database directory. Stop the database first")]
    path: PathBuf,
    #[clap(
        long,
        value_name = "DURATION",
        value_parser = clap::value_parser!(elodin_db::query::RowDescription),
        allow_negative_numbers = true,
        allow_hyphen_values = true,
        help = "Offset added to every selected timestamp, e.g. -310454165us, -5s, 1500ms (a bare number is microseconds)"
    )]
    offset: elodin_db::query::RowDescription,
    #[clap(
        long,
        help = "Glob pattern (* and ?) matched against component names (e.g., 'vehicle_19.*')"
    )]
    pattern: Option<String>,
    #[clap(long, help = "Exact component name to shift")]
    component: Option<String>,
    #[clap(long, help = "Shift every component that has samples")]
    all: bool,
    #[clap(long, help = "Show what would be changed without modifying")]
    dry_run: bool,
    #[clap(long, short, help = "Skip confirmation prompt")]
    yes: bool,
}

#[derive(clap::Args, Clone, Debug)]
struct DropArgs {
    #[clap(help = "Path to the database directory")]
    path: PathBuf,
    #[clap(long, help = "Component name to match (fuzzy)")]
    component: Option<String>,
    #[clap(
        long,
        help = "Glob pattern to match component names (e.g., 'rocket.*')"
    )]
    pattern: Option<String>,
    #[clap(long, help = "Drop all components")]
    all: bool,
    #[clap(long, help = "Show what would be dropped without modifying")]
    dry_run: bool,
    #[clap(long, short, help = "Skip confirmation prompt")]
    yes: bool,
}

#[derive(ValueEnum, Clone, Debug)]
enum ReferenceClockArg {
    WallClock,
    Monotonic,
}

#[derive(clap::Args, Clone, Debug)]
pub struct MergeArgs {
    #[clap(help = "Path to the first source database")]
    pub db1: PathBuf,
    #[clap(help = "Path to the second source database")]
    pub db2: PathBuf,
    #[clap(long, short, help = "Path for the merged output database")]
    pub output: PathBuf,
    #[clap(long, help = "Prefix to apply to first database components")]
    pub prefix1: Option<String>,
    #[clap(long, help = "Prefix to apply to second database components")]
    pub prefix2: Option<String>,
    #[clap(long, help = "Show what would be merged without creating output")]
    pub dry_run: bool,
    #[clap(long, short, help = "Skip confirmation prompt")]
    pub yes: bool,
    #[clap(long, help = "Alignment timestamp (microseconds) for an event in DB1")]
    pub align1: Option<i64>,
    #[clap(
        long,
        help = "Alignment timestamp (microseconds) for the same event in DB2. DB2 is shifted to align with DB1."
    )]
    pub align2: Option<i64>,
    #[clap(
        long,
        help = "Interpret --align1/--align2 as offsets from each database's playback start rather than absolute timestamps"
    )]
    pub from_playback_start: bool,
}

#[derive(clap::Args, Clone, Debug)]
struct InfoArgs {
    #[clap(help = "Path to the database directory (defaults to standard location)")]
    path: Option<PathBuf>,
}

#[derive(clap::Args, Clone, Debug)]
struct ListComponentsArgs {
    #[clap(
        long,
        short,
        help = "Show first/last timestamp and entry count per component"
    )]
    long: bool,
    #[clap(help = "Path to the database directory")]
    dbfile: PathBuf,
}

#[derive(clap::Args, Clone, Debug)]
struct ExportArgs {
    #[clap(help = "Path to the database directory")]
    path: PathBuf,
    #[clap(long, short, help = "Output directory for exported files")]
    output: PathBuf,
    #[clap(
        long,
        value_enum,
        default_value = "parquet",
        help = "Export format (parquet, arrow-ipc, csv)"
    )]
    format: elodin_db::export::ExportFormat,
    #[clap(
        long,
        help = "Flatten vector columns to separate columns (e.g., vel_ned -> vel_ned_x, vel_ned_y, vel_ned_z)"
    )]
    flatten: bool,
    #[clap(long, help = "Filter components by glob pattern (e.g., 'NavNED.*')")]
    pattern: Option<String>,
    #[clap(
        long,
        help = "CSV-only: use ryu for f32/f64 (much faster, slightly different but still round-trippable text format). Off by default."
    )]
    csv_fast_floats: bool,
    #[clap(
        long,
        help = "Group components by name prefix (everything before the last '.') and emit one file per group. Components in a group are joined on time."
    )]
    join: bool,
    #[clap(
        long,
        conflicts_with = "mono_us",
        help = "Replace the time column with integer nanoseconds since unix epoch (column renamed to `time_ns`). Mutually exclusive with --mono-us."
    )]
    mono_ns: bool,
    #[clap(
        long,
        conflicts_with = "mono_ns",
        help = "Replace the time column with integer microseconds since unix epoch (column renamed to `time_us`). Mutually exclusive with --mono-ns."
    )]
    mono_us: bool,
    #[clap(
        long,
        help = "Include components whose metadata has `private: true`. Off by default \u{2014} those components are skipped."
    )]
    include_private: bool,
    #[clap(
        long,
        help = "MCAP-only: attach every file under {db}/assets/ instead of only schematic-referenced assets"
    )]
    all_assets: bool,
    #[clap(
        long,
        help = "MCAP-only: microsecond offset added to all timestamps (auto-computed when earliest < 0)"
    )]
    epoch_offset_us: Option<i64>,
    #[clap(
        long,
        default_value = "32",
        help = "MCAP-only: max GLB embed size in MiB; larger models are attached but not base64-inlined"
    )]
    max_embed_mb: u64,
}

#[cfg(feature = "video-export")]
#[derive(clap::Args, Clone, Debug)]
struct ExportVideosArgs {
    #[clap(help = "Path to the database directory")]
    path: PathBuf,
    #[clap(long, short, help = "Output directory for MP4 files")]
    output: PathBuf,
    #[clap(long, help = "Filter message logs by name glob (e.g., 'test-*')")]
    pattern: Option<String>,
    #[clap(
        long,
        default_value = "30",
        help = "Frame rate when SPS has no timing_info"
    )]
    fps: u32,
}

#[derive(clap::Args, Clone, Debug)]
struct ImportVideoArgs {
    #[clap(help = "Path to the database directory")]
    path: PathBuf,
    #[clap(help = "MP4 or MOV file with an H.264 video track")]
    video: PathBuf,
    #[clap(
        long,
        value_name = "FPS",
        value_parser = parse_fps,
        help = "Re-encode the video at this frame rate before importing"
    )]
    fps: Option<f64>,
    #[clap(
        long,
        help = "Re-encode as importable H.264 without changing the frame rate"
    )]
    reencode: bool,
    #[clap(
        long,
        help = "Component name for the video (defaults to the file stem)"
    )]
    name: Option<String>,
    #[clap(
        long,
        value_name = "DURATION",
        value_parser = clap::value_parser!(elodin_db::query::RowDescription),
        allow_negative_numbers = true,
        allow_hyphen_values = true,
        help = "Time from the database's playback start to the first frame, e.g. 5s, 1500ms, 5000000us (a bare number is microseconds)"
    )]
    offset: Option<elodin_db::query::RowDescription>,
    #[clap(
        long,
        value_name = "TIMESTAMP",
        value_parser = clap::value_parser!(elodin_db::query::RowDescription),
        allow_negative_numbers = true,
        allow_hyphen_values = true,
        conflicts_with = "offset",
        help = "Absolute timestamp of the first frame since the Unix epoch, e.g. 1764547200s or 1764547200000000us (a bare number is microseconds)"
    )]
    start_timestamp: Option<elodin_db::query::RowDescription>,
}

fn parse_fps(value: &str) -> Result<f64, String> {
    let fps = value
        .parse::<f64>()
        .map_err(|_| "FPS must be a number".to_string())?;
    if !fps.is_finite() || fps <= 0.0 {
        return Err("FPS must be a positive finite number".to_string());
    }
    Ok(fps)
}

#[derive(ValueEnum, Clone, Copy, Debug)]
enum LogLevel {
    Error,
    Warn,
    Info,
    Debug,
    Trace,
}

impl LogLevel {
    fn as_str(self) -> &'static str {
        match self {
            LogLevel::Error => "error",
            LogLevel::Warn => "warn",
            LogLevel::Info => "info",
            LogLevel::Debug => "debug",
            LogLevel::Trace => "trace",
        }
    }
}

#[stellarator::main]
async fn main() -> miette::Result<()> {
    let args = Cli::parse();
    let log_level = match &args.command {
        Commands::Run(args) => args.log_level,
        _ => LogLevel::Info,
    };

    // TracyClient binds its port from a C++ static constructor (before main),
    // so TRACY_PORT must be in the environment before the process starts.
    #[cfg(all(feature = "tracy", not(target_os = "windows")))]
    if std::env::var("TRACY_PORT").is_err() {
        use std::os::unix::process::CommandExt;
        let exe = std::env::current_exe().expect("failed to get current exe path");
        let err = std::process::Command::new(exe)
            .args(&std::env::args().collect::<Vec<_>>()[1..])
            .env("TRACY_PORT", "8090")
            .exec();
        return Err(miette::miette!("re-exec failed: {err}"));
    }

    let filter = if std::env::var("RUST_LOG").is_ok() {
        EnvFilter::builder().from_env_lossy()
    } else {
        EnvFilter::builder().parse_lossy(format!("elodin_db={}", log_level.as_str()))
    };

    #[cfg(feature = "tracy")]
    {
        let fmt_layer = tracing_subscriber::fmt::layer()
            .with_writer(std::io::stderr)
            .with_target(false)
            .with_timer(tracing_subscriber::fmt::time::ChronoLocal::new(
                "%Y-%m-%d %H:%M:%S%.3f".to_string(),
            ));
        let _ = tracing_subscriber::registry()
            .with(filter)
            .with(fmt_layer)
            .with(tracing_tracy::TracyLayer::default())
            .try_init();
    }

    #[cfg(not(feature = "tracy"))]
    let _ = tracing_subscriber::fmt::fmt()
        .with_writer(std::io::stderr)
        .with_target(false)
        .with_env_filter(filter)
        .with_timer(tracing_subscriber::fmt::time::ChronoLocal::new(
            "%Y-%m-%d %H:%M:%S%.3f".to_string(),
        ))
        .try_init();

    match args.command {
        Commands::Run(RunArgs {
            addr,
            #[cfg(feature = "axum")]
            http_addr,
            #[cfg(feature = "grpc")]
            grpc_auth_token,
            #[cfg(feature = "grpc")]
            no_grpc,
            path,
            config,
            reset,
            assets,
            start_timestamp,
            follows,
            follow_packet_size,
            read_only,
            ..
        }) => {
            let path = path.unwrap_or_else(|| {
                if follows.is_some() {
                    // Follower mode without an explicit path: use a temp directory
                    // so we don't pollute (or inherit stale data from) the default
                    // system data directory.
                    let tmp = std::env::temp_dir()
                        .join(format!("elodin-db-follower-{}", std::process::id()));
                    info!(?tmp, "follower mode: using temp data directory");
                    tmp
                } else {
                    let dirs =
                        directories::ProjectDirs::from("systems", "elodin", "db").expect("no dirs");
                    dirs.data_dir().join("data")
                }
            });
            if reset && path.exists() {
                info!(?path, "resetting db");
                std::fs::remove_dir_all(&path).unwrap_or_else(|_| {
                    tracing::warn!("failed to remove existing data directory");
                });
            }
            info!(?path, read_only, "starting db");
            let server = if read_only {
                Server::new_read_only(&path, addr).into_diagnostic()?
            } else {
                Server::new(&path, addr).into_diagnostic()?
            };
            let follow_config = follows.map(|source_addr| elodin_db::follow::FollowConfig {
                source_addr,
                target_packet_size: follow_packet_size,
                reconnect_delay: std::time::Duration::from_secs(2),
            });
            if let Some(ref config) = follow_config {
                info!(source = %config.source_addr, "priming follower before accepting clients");
                elodin_db::follow::prime_follower_state(config, &server.db)
                    .await
                    .into_diagnostic()?;
            }
            #[cfg(feature = "axum")]
            if follow_config.is_none() && !read_only {
                let sources = assets.clone().map_or_else(
                    || elodin_db::assets::resolve_assets_roots(None),
                    |assets| vec![assets],
                );
                if let Some(missing) = sources.iter().find(|source| !source.is_dir()) {
                    tracing::warn!(
                        source = %missing.display(),
                        "asset source path does not exist; starting without asset ingest"
                    );
                } else if !sources.is_empty() {
                    match elodin_db::assets::ingest_asset_dirs(&path, &sources) {
                        Ok(report) if report.skipped => {
                            info!(?sources, "assets already ingested; skipping")
                        }
                        Ok(report) => info!(
                            ?sources,
                            files = report.file_count,
                            bytes = report.byte_count,
                            "ingested assets into db"
                        ),
                        Err(err) => {
                            tracing::warn!(?err, ?sources, "failed to ingest assets")
                        }
                    }
                }

                // A CLI-started DB should also advertise an active schematic so
                // connected editors auto-load it over HTTP (RFD #724), matching
                // what the Python SDK primes. If the ingested tree carries the
                // conventional schematics/main.kdl and no active pointer is set
                // yet, point at it so clients fetch it over the Asset Server.
                if !server
                    .db
                    .with_state(|s| s.db_config.schematic_active().is_some())
                {
                    match server.db.set_active_schematic("schematics/main.kdl") {
                        Ok(()) => info!("set active schematic to schematics/main.kdl"),
                        Err(err) => {
                            tracing::debug!(?err, "no schematics/main.kdl to set active; skipping")
                        }
                    }
                }
            }
            #[cfg(feature = "axum")]
            // A follower mirrors its source read-only; only a primary DB accepts
            // asset uploads.
            elodin_db::assets_http::spawn_assets_http(
                &path,
                addr,
                follows.is_none() && !read_only,
                Some(server.db.clone()),
            )
            .into_diagnostic()?;
            #[cfg(feature = "grpc")]
            let grpc_listener = if no_grpc {
                None
            } else {
                let grpc_addr = elodin_db::grpc::grpc_addr(addr);
                Some(std::net::TcpListener::bind(grpc_addr).map_err(|e| {
                    miette::miette!("failed to bind gRPC server at {grpc_addr}: {e}")
                })?)
            };
            if let Some(start_timestamp) = start_timestamp {
                server
                    .db
                    .set_earliest_timestamp(impeller::types::Timestamp(
                        elodin_db::utils::timestamp_micros(&start_timestamp),
                    ))
                    .into_diagnostic()?;
            }
            #[cfg(feature = "axum")]
            let axum_db = server.db.clone();
            #[cfg(feature = "grpc")]
            let grpc_db = server.db.clone();
            if let Some(config) = follow_config {
                let follow_db = server.db.clone();
                stellarator::struc_con::stellar(move || {
                    elodin_db::follow::run_follower(config, follow_db)
                });
            }
            let db = stellarator::spawn(server.run());
            #[cfg(feature = "axum")]
            if let Some(http_addr) = http_addr {
                stellarator::struc_con::tokio(move |_| async move {
                    elodin_db::axum::serve(http_addr, axum_db).await.unwrap()
                });
            }
            #[cfg(feature = "grpc")]
            if let Some(grpc_listener) = grpc_listener {
                stellarator::struc_con::tokio(move |_| async move {
                    if let Err(error) = elodin_db::grpc::serve_listener_with_auth(
                        grpc_listener,
                        grpc_db,
                        grpc_auth_token,
                    )
                    .await
                    {
                        tracing::error!(?error, "gRPC server exited");
                    }
                });
            }
            if let Some(lua_config) = config {
                let args = impeller_cli::Args {
                    config: Some(lua_config),
                    db: Some(path.clone()),
                    lua_args: vec![],
                };
                impeller_cli::run(args)
                    .await
                    .map_err(|e| miette::miette!(e))?;
            }
            db.await.unwrap().into_diagnostic()
        }
        Commands::Lua(args) => impeller_cli::run(args)
            .await
            .map_err(|e| miette::miette!(e)),
        Commands::GenCpp => {
            let header = postcard_c_codegen::hpp_header(
                "ELODIN_DB",
                [
                    include_str!("../../postcard-c/postcard.h").to_string(),
                    impeller_wkt::InitialTimestamp::to_cpp()?,
                    impeller_wkt::FixedRateBehavior::to_cpp()?,
                    impeller_wkt::StreamBehavior::to_cpp()?,
                    impeller_wkt::Stream::to_cpp()?,
                    impeller_wkt::MsgStream::to_cpp()?,
                    vtable::Field::to_cpp()?,
                    vtable::Op::to_cpp()?,
                    vtable::OpRef::to_cpp()?,
                    impeller::types::PrimType::to_cpp()?,
                    vtable::VTable::<Vec<vtable::Op>, Vec<u8>, Vec<vtable::Field>>::to_cpp()?,
                    impeller_wkt::VTableMsg::to_cpp()?,
                    impeller_wkt::VTableStream::to_cpp()?,
                    impeller_wkt::ComponentMetadata::to_cpp()?,
                    impeller_wkt::SetComponentMetadata::to_cpp()?,
                    impeller_wkt::LogEntry::to_cpp()?,
                    include_str!("../cpp/helpers.hpp").to_string(),
                    gen_log_helpers()?,
                    include_str!("../cpp/vtable.hpp").to_string(),
                ],
            )?;
            std::io::stdout()
                .write_all(header.as_bytes())
                .into_diagnostic()?;
            Ok(())
        }
        Commands::FixTimestamps(FixTimestampsArgs {
            path,
            dry_run,
            yes,
            reference,
        }) => {
            let reference = match reference {
                ReferenceClockArg::WallClock => {
                    elodin_db::fix_timestamps::ReferenceClock::WallClock
                }
                ReferenceClockArg::Monotonic => {
                    elodin_db::fix_timestamps::ReferenceClock::Monotonic
                }
            };
            elodin_db::fix_timestamps::run(path, dry_run, yes, reference).into_diagnostic()
        }
        Commands::Prune(PruneArgs { path, dry_run, yes }) => {
            elodin_db::prune::run(path, dry_run, yes).into_diagnostic()
        }
        Commands::Compact(CompactArgs { path, dry_run }) => {
            elodin_db::compact::run(path, dry_run).into_diagnostic()
        }
        Commands::Merge(MergeArgs {
            db1,
            db2,
            output,
            prefix1,
            prefix2,
            dry_run,
            yes,
            align1,
            align2,
            from_playback_start,
        }) => {
            let (align1, align2) = if from_playback_start {
                let resolve = |db_path: &std::path::Path,
                               val: Option<i64>,
                               db_label: &str|
                 -> miette::Result<Option<i64>> {
                    match val {
                        Some(v) => {
                            let playback_start = elodin_db::utils::resolve_playback_start(db_path)
                                .into_diagnostic()?;
                            match playback_start {
                                Some(ps) => {
                                    if ps.is_from_data() {
                                        eprintln!(
                                            "Warning: {db_label} does not have time_start_timestamp_micros set; \
                                             deriving playback start from data ({:.3}s)",
                                            ps.timestamp() as f64 / 1_000_000.0
                                        );
                                    }
                                    Ok(Some(ps.timestamp().saturating_add(v)))
                                }
                                None => Err(miette::miette!(
                                    "{db_label} has no time_start_timestamp_micros and no data to derive playback start from; \
                                     cannot use --from-playback-start"
                                )),
                            }
                        }
                        None => Ok(None),
                    }
                };
                (resolve(&db1, align1, "DB1")?, resolve(&db2, align2, "DB2")?)
            } else {
                (align1, align2)
            };
            elodin_db::merge::run(
                db1, db2, output, prefix1, prefix2, dry_run, yes, align1, align2,
            )
            .into_diagnostic()
        }
        Commands::Trim(TrimArgs {
            path,
            from_start,
            from_end,
            output,
            dry_run,
            yes,
        }) => {
            elodin_db::trim::run(path, from_start, from_end, output, dry_run, yes).into_diagnostic()
        }
        Commands::Truncate(TruncateArgs { path, dry_run, yes }) => {
            elodin_db::truncate::run(path, dry_run, yes).into_diagnostic()
        }
        Commands::TimeAlign(TimeAlignArgs {
            path,
            timestamp,
            all,
            component,
            dry_run,
            yes,
        }) => elodin_db::time_align::run(path, timestamp, all, component, dry_run, yes)
            .into_diagnostic(),
        Commands::TimeShift(TimeShiftArgs {
            path,
            offset,
            pattern,
            component,
            all,
            dry_run,
            yes,
        }) => {
            let mode_count = [pattern.is_some(), component.is_some(), all]
                .into_iter()
                .filter(|set| *set)
                .count();
            if mode_count != 1 {
                return Err(miette::miette!(
                    "Must specify exactly one of --pattern, --component, or --all"
                ));
            }
            elodin_db::time_shift::run(
                path,
                elodin_db::utils::offset_micros(&offset),
                pattern,
                component,
                all,
                dry_run,
                yes,
            )
            .into_diagnostic()
        }
        Commands::Drop(DropArgs {
            path,
            component,
            pattern,
            all,
            dry_run,
            yes,
        }) => {
            // Validate that exactly one matching mode is specified
            let mode_count = [component.is_some(), pattern.is_some(), all]
                .iter()
                .filter(|&&x| x)
                .count();

            if mode_count == 0 {
                return Err(miette::miette!(
                    "Must specify one of --component, --pattern, or --all"
                ));
            }
            if mode_count > 1 {
                return Err(miette::miette!(
                    "Cannot combine --component, --pattern, and --all. Specify only one."
                ));
            }

            let match_mode = if let Some(name) = component {
                elodin_db::drop::MatchMode::Fuzzy(name)
            } else if let Some(pat) = pattern {
                elodin_db::drop::MatchMode::Pattern(pat)
            } else {
                elodin_db::drop::MatchMode::All
            };

            elodin_db::drop::run(path, match_mode, dry_run, yes).into_diagnostic()
        }
        Commands::Info(args) => run_info(args),
        Commands::Query(args) => {
            let rt = tokio::runtime::Runtime::new().into_diagnostic()?;
            rt.block_on(elodin_db::query::run(args))?;
            Ok(())
        }
        Commands::ListComponents(args) => {
            elodin_db::list_components::run(args.dbfile, args.long).into_diagnostic()
        }
        Commands::Export(ExportArgs {
            path,
            output,
            format,
            flatten,
            pattern,
            csv_fast_floats,
            join,
            mono_ns,
            mono_us,
            include_private,
            all_assets,
            epoch_offset_us,
            max_embed_mb,
        }) => {
            // Install signal handlers only for Export command which uses check_cancelled()
            elodin_db::cancellation::install_signal_handlers();

            if matches!(format, elodin_db::export::ExportFormat::Mcap) {
                if flatten || join || csv_fast_floats || mono_ns || mono_us {
                    return Err(miette::miette!(
                        "--flatten, --join, --csv-fast-floats, --mono-ns, and --mono-us do not apply to --format mcap"
                    ));
                }
                #[cfg(feature = "mcap-export")]
                {
                    let options = elodin_db::export_mcap::McapExportOptions {
                        pattern,
                        include_private,
                        all_assets,
                        epoch_offset_us,
                        max_embed_mb,
                    };
                    return elodin_db::export_mcap::run(path, output, options).into_diagnostic();
                }
                #[cfg(not(feature = "mcap-export"))]
                return Err(miette::miette!(
                    "this build of elodin-db was compiled without the `mcap-export` feature"
                ));
            }
            let _ = all_assets;

            // clap's `conflicts_with` ensures these aren't both set.
            let time_format = match (mono_ns, mono_us) {
                (true, false) => elodin_db::export::TimeFormat::MonoNanoseconds,
                (false, true) => elodin_db::export::TimeFormat::MonoMicroseconds,
                _ => elodin_db::export::TimeFormat::Iso8601,
            };

            let options = elodin_db::export::ExportOptions {
                flatten,
                pattern,
                csv_fast_floats,
                join,
                time_format,
                include_private,
            };
            elodin_db::export::run(path, output, format, options).into_diagnostic()
        }
        #[cfg(feature = "video-export")]
        Commands::ExportVideos(args) => {
            elodin_db::export_videos::run(args.path, args.output, args.pattern, args.fps)
                .into_diagnostic()
        }
        Commands::ImportVideo(args) => {
            let reencode_options = (args.reencode || args.fps.is_some())
                .then_some(elodin_db::import_video::ReencodeOptions { fps: args.fps });
            elodin_db::import_video::run(
                args.path,
                args.video,
                args.name,
                args.offset.as_ref().map(elodin_db::utils::offset_micros),
                args.start_timestamp
                    .as_ref()
                    .map(elodin_db::utils::timestamp_micros),
                reencode_options,
            )
            .into_diagnostic()
        }
    }
}

fn run_info(args: InfoArgs) -> miette::Result<()> {
    use impeller_wkt::DbConfig;

    let db_state_path = match args.path {
        Some(path) => {
            let state_path = path.join("db_state");
            if state_path.exists() {
                state_path
            } else if path.is_dir() {
                return Err(miette::miette!(
                    "db_state not found in directory: {}",
                    path.display()
                ));
            } else {
                path
            }
        }
        None => {
            let dirs = directories::ProjectDirs::from("systems", "elodin", "db").expect("no dirs");
            dirs.data_dir().join("data").join("db_state")
        }
    };

    if !db_state_path.exists() {
        return Err(miette::miette!(
            "db_state not found: {}",
            db_state_path.display()
        ));
    }

    let bytes = std::fs::read(&db_state_path)
        .map_err(|e| miette::miette!("failed to read {}: {e}", db_state_path.display()))?;
    let config: DbConfig =
        postcard::from_bytes(&bytes).map_err(|e| miette::miette!("decode error: {e}"))?;

    println!("db_state: {}", db_state_path.display());

    // Display version information prominently
    if let Some(version) = config.version_created() {
        println!("version_created: {}", version);
    }
    if let Some(version) = config.version_last_opened() {
        println!("version_last_opened: {}", version);
    }

    println!("recording: {}", config.recording);
    println!(
        "default_stream_time_step: {}",
        format_duration(config.default_stream_time_step)
    );

    print_metadata(&config);

    Ok(())
}

fn format_duration(duration: std::time::Duration) -> String {
    let nanos = duration.as_nanos();
    if nanos >= 1_000_000_000 {
        format!("{} s", nanos / 1_000_000_000)
    } else if nanos >= 1_000_000 {
        format!("{} ms", nanos / 1_000_000)
    } else if nanos >= 1_000 {
        format!("{} µs", nanos / 1_000)
    } else {
        format!("{} ns", nanos)
    }
}

fn print_metadata(config: &impeller_wkt::DbConfig) {
    let meta = &config.metadata;

    // Filter out version keys (displayed separately) and collect remaining metadata
    let mut keys: Vec<&String> = meta.keys().filter(|k| !k.starts_with("version.")).collect();
    keys.sort();

    if keys.is_empty() {
        println!("metadata: <empty>");
        return;
    }

    println!("metadata:");
    for key in keys {
        if let Some(value) = meta.get(key) {
            println!("  {key}: {value}");
        }
    }
}

/// Generate C++ logging helpers with precomputed LogEntry schema bytes.
fn gen_log_helpers() -> miette::Result<String> {
    use impeller::types::Msg;
    use impeller_wkt::{MsgMetadata, SetMsgMetadata, log_entry_msg_schema};

    let schema = log_entry_msg_schema();
    let set_msg_meta_id = SetMsgMetadata::ID;

    // Precompute a full SetMsgMetadata message for a placeholder name, then extract
    // the schema bytes. We serialize the full metadata to get the exact postcard
    // encoding of the OwnedNamedType portion.
    let placeholder_metadata = MsgMetadata {
        name: String::new(),
        schema,
        metadata: Default::default(),
    };
    let metadata_bytes =
        postcard::to_stdvec(&placeholder_metadata).map_err(|e| miette::miette!("{}", e))?;
    // The metadata bytes are: varint(0) for empty name, then schema bytes, then varint(0) for empty map.
    // Skip the leading name length (1 byte for length 0) and trailing map length (1 byte for length 0)
    // to extract just the schema bytes.
    let schema_bytes = &metadata_bytes[1..metadata_bytes.len() - 1];

    let bytes_literal = schema_bytes
        .iter()
        .map(|b| format!("0x{b:02x}"))
        .collect::<Vec<_>>()
        .join(", ");

    Ok(format!(
        r#"
#ifndef ELO_DB_LOGGING_H
#define ELO_DB_LOGGING_H

#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

enum LogLevel : uint8_t {{
    LOG_TRACE = 0,
    LOG_DEBUG = 1,
    LOG_INFO  = 2,
    LOG_WARN  = 3,
    LOG_ERROR = 4,
}};

// Precomputed postcard-serialized OwnedNamedType for LogEntry.
static const uint8_t LOG_ENTRY_SCHEMA_BYTES[] = {{ {bytes_literal} }};
static const size_t  LOG_ENTRY_SCHEMA_LEN     = {schema_len};

// PacketId for the SetMsgMetadata message type.
static const std::array<uint8_t, 2> SET_MSG_METADATA_ID = {{ 0x{id0:02x}, 0x{id1:02x} }};

/// Build a SetMsgMetadata packet that registers a LogEntry message log.
/// Send this once at startup before writing log entries.
inline std::vector<uint8_t> set_log_metadata_packet(const std::string& log_name)
{{
    auto log_msg_id = msg_id(log_name);

    // Compute payload size:
    //   id: 2 bytes (two raw u8)
    //   metadata.name: varint(len) + len
    //   metadata.schema: LOG_ENTRY_SCHEMA_LEN
    //   metadata.metadata: varint(0) for empty map
    size_t name_enc_size = postcard_size_string(log_name.length());
    size_t payload_size = 2 + name_enc_size + LOG_ENTRY_SCHEMA_LEN + 1;

    std::vector<uint8_t> buf(sizeof(PacketHeader) + payload_size + 16);
    postcard_slice_t slice;
    postcard_init_slice(&slice, buf.data() + sizeof(PacketHeader), buf.size() - sizeof(PacketHeader));
    postcard_error_t result;

    // SetMsgMetadata.id
    result = postcard_encode_u8(&slice, log_msg_id[0]);
    if (result != POSTCARD_SUCCESS) {{
        return {{}};
    }}
    result = postcard_encode_u8(&slice, log_msg_id[1]);
    if (result != POSTCARD_SUCCESS) {{
        return {{}};
    }}

    // MsgMetadata.name
    result = postcard_encode_string(&slice, log_name.c_str(), log_name.length());
    if (result != POSTCARD_SUCCESS) {{
        return {{}};
    }}

    // MsgMetadata.schema (precomputed)
    if (slice.len + LOG_ENTRY_SCHEMA_LEN > slice.capacity) {{
        return {{}};
    }}
    std::memcpy(slice.data + slice.len, LOG_ENTRY_SCHEMA_BYTES, LOG_ENTRY_SCHEMA_LEN);
    slice.len += LOG_ENTRY_SCHEMA_LEN;

    // MsgMetadata.metadata (empty HashMap)
    result = postcard_start_map(&slice, 0);
    if (result != POSTCARD_SUCCESS) {{
        return {{}};
    }}

    // Write packet header
    PacketHeader header {{
        .len = static_cast<uint32_t>(slice.len + 4),
        .ty = PacketType::MSG,
        .packet_id = SET_MSG_METADATA_ID,
        .request_id = 0,
    }};
    std::memcpy(buf.data(), &header, sizeof(header));
    buf.resize(sizeof(header) + slice.len);
    return buf;
}}

/// Send a log entry to the database.
/// Postcard-encodes a LogEntry (level: u8, message: String) and sends it
/// as a MSG packet with the given log stream name.
template <typename SocketT>
void send_log(SocketT& sock, const std::string_view log_name, LogLevel level, const std::string_view message)
{{
    auto id = msg_id(log_name);

    uint8_t payload_buf[4096];
    postcard_slice_t slice;
    postcard_init_slice(&slice, payload_buf, sizeof(payload_buf));

    postcard_error_t result;
    result = postcard_encode_u8(&slice, static_cast<uint8_t>(level));
    if (result != POSTCARD_SUCCESS) {{
        return;
    }}
    result = postcard_encode_string(&slice, message.data(), message.length());
    if (result != POSTCARD_SUCCESS) {{
        return;
    }}

    PacketHeader header {{
        .len = static_cast<uint32_t>(slice.len + 4),
        .ty = PacketType::MSG,
        .packet_id = id,
        .request_id = 0,
    }};

    sock.write_all(&header, sizeof(header));
    sock.write_all(payload_buf, slice.len);
}}

#endif
"#,
        bytes_literal = bytes_literal,
        schema_len = schema_bytes.len(),
        id0 = set_msg_meta_id[0],
        id1 = set_msg_meta_id[1],
    ))
}

#[cfg(test)]
mod read_only_cli_tests {
    use super::*;

    #[test]
    fn read_only_opens_an_existing_database() {
        let cli = Cli::try_parse_from([
            "elodin-db",
            "run",
            "127.0.0.1:2240",
            "/tmp/elodin-db-ro",
            "--read-only",
        ])
        .unwrap();
        let Commands::Run(args) = cli.command else {
            panic!("expected run command");
        };
        assert!(args.read_only);
    }

    #[test]
    fn read_only_conflicts_with_writers() {
        assert!(
            Cli::try_parse_from([
                "elodin-db",
                "run",
                "127.0.0.1:2240",
                "/tmp/elodin-db-ro",
                "--read-only",
                "--reset",
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "elodin-db",
                "run",
                "127.0.0.1:2240",
                "/tmp/elodin-db-ro",
                "--read-only",
                "--follows",
                "127.0.0.1:2230",
            ])
            .is_err()
        );
        assert!(
            Cli::try_parse_from([
                "elodin-db",
                "run",
                "127.0.0.1:2240",
                "/tmp/elodin-db-ro",
                "--read-only",
                "--start-timestamp",
                "1",
            ])
            .is_err()
        );
    }

    fn parsed_run_timestamp(value: &str) -> i64 {
        let cli = Cli::try_parse_from([
            "elodin-db",
            "run",
            "127.0.0.1:2240",
            "/tmp/elodin-db-ts",
            "--start-timestamp",
            value,
        ])
        .unwrap();
        let Commands::Run(args) = cli.command else {
            panic!("expected run command");
        };
        elodin_db::utils::timestamp_micros(args.start_timestamp.as_ref().unwrap())
    }

    fn parsed_import_timestamp(value: &str) -> i64 {
        let cli = Cli::try_parse_from([
            "elodin-db",
            "import-video",
            "/tmp/elodin-db-ts",
            "clip.mp4",
            "--start-timestamp",
            value,
        ])
        .unwrap();
        let Commands::ImportVideo(args) = cli.command else {
            panic!("expected import-video command");
        };
        elodin_db::utils::timestamp_micros(args.start_timestamp.as_ref().unwrap())
    }

    #[test]
    fn start_timestamp_parses_bare_and_suffixed() {
        assert_eq!(
            parsed_run_timestamp("1764547200000000"),
            1_764_547_200_000_000
        );
        assert_eq!(parsed_run_timestamp("1764547200s"), 1_764_547_200_000_000);
        assert_eq!(
            parsed_import_timestamp("1764547200000000"),
            1_764_547_200_000_000
        );
        assert_eq!(
            parsed_import_timestamp("1764547200s"),
            1_764_547_200_000_000
        );
    }

    #[test]
    fn import_video_reencode_options_parse() {
        let cli = Cli::try_parse_from([
            "elodin-db",
            "import-video",
            "/tmp/elodin-db-ts",
            "clip.mp4",
            "--fps",
            "16",
            "--reencode",
        ])
        .unwrap();
        let Commands::ImportVideo(args) = cli.command else {
            panic!("expected import-video command");
        };
        assert_eq!(args.fps, Some(16.0));
        assert!(args.reencode);
    }

    #[test]
    fn import_video_rejects_invalid_fps() {
        for fps in ["0", "-1", "NaN", "inf"] {
            assert!(
                Cli::try_parse_from([
                    "elodin-db",
                    "import-video",
                    "/tmp/elodin-db-ts",
                    "clip.mp4",
                    "--fps",
                    fps,
                ])
                .is_err(),
                "{fps}"
            );
        }
    }
}

#[cfg(all(test, feature = "grpc"))]
mod tests {
    use super::*;

    #[test]
    fn grpc_addr_is_not_a_run_flag() {
        assert!(
            Cli::try_parse_from([
                "elodin-db",
                "run",
                "127.0.0.1:2240",
                "/tmp/elodin-db-grpc-cli-test",
                "--grpc-addr",
                "127.0.0.1:2242",
            ])
            .is_err()
        );
    }

    #[test]
    fn grpc_auth_token_uses_derived_address() {
        let cli = Cli::try_parse_from([
            "elodin-db",
            "run",
            "127.0.0.1:2240",
            "/tmp/elodin-db-grpc-cli-test",
            "--grpc-auth-token",
            "secret",
        ])
        .unwrap();
        let Commands::Run(args) = cli.command else {
            panic!("expected run command");
        };
        assert_eq!(args.grpc_auth_token.as_deref(), Some("secret"));
        assert!(!args.no_grpc);
    }

    #[test]
    fn no_grpc_disables_the_server_and_rejects_a_token() {
        let cli = Cli::try_parse_from([
            "elodin-db",
            "run",
            "127.0.0.1:2240",
            "/tmp/elodin-db-grpc-cli-test",
            "--no-grpc",
        ])
        .unwrap();
        let Commands::Run(args) = cli.command else {
            panic!("expected run command");
        };
        assert!(args.no_grpc);
        assert!(
            Cli::try_parse_from([
                "elodin-db",
                "run",
                "127.0.0.1:2240",
                "/tmp/elodin-db-grpc-cli-test",
                "--no-grpc",
                "--grpc-auth-token",
                "secret",
            ])
            .is_err()
        );
    }
}
