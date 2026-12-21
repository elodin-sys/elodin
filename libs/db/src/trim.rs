//! Database trim tool
//!
//! Removes component and message log data outside a specified time range,
//! producing a trimmed database that can be played, followed, and replayed
//! correctly.
//!
//! Timestamps are **relative**:
//! - `--from-start X` removes the first X microseconds from the start (keeps data >= start+X)
//! - `--from-end Y` removes the last Y microseconds from the end (keeps data <= end-Y)
//! - Together they trim both ends of the recording

use std::fmt;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write as IoWrite};
use std::path::{Path, PathBuf};

use impeller_wkt::DbConfig;

use crate::msg_log::MsgLog;
use crate::utils::{
    INDEX_HEADER_SIZE, MSG_HEADER_SIZE, is_timestamp_source_component, read_msg_timestamp_range,
};
use crate::{Error, MetadataExt, copy_dir_native, copy_file_native, sync_dir};

const HEADER_SIZE: usize = INDEX_HEADER_SIZE;
const TIME_START_TIMESTAMP_KEY: &str = "time.start_timestamp";
/// Unix microseconds of 2000-01-01T00:00:00Z; values at or above this are wall-clock Unix timestamps.
const WALL_CLOCK_UNIX_MICROS: i64 = 946_684_800 * 1_000_000;

/// Trim a database to only include data within the specified time range.
///
/// - `from_start`: remove the first N microseconds from the start
/// - `from_end`: remove the last N microseconds from the end
///
/// At least one must be provided. If `output` is `None`, modifies in place.
pub fn run(
    db_path: PathBuf,
    from_start: Option<i64>,
    from_end: Option<i64>,
    output: Option<PathBuf>,
    dry_run: bool,
    auto_confirm: bool,
) -> Result<(), Error> {
    if from_start.is_none() && from_end.is_none() {
        return Err(Error::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Must specify at least one of --from-start or --from-end",
        )));
    }
    if let Some(s) = from_start
        && s < 0
    {
        return Err(Error::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("--from-start must be non-negative (got {s})"),
        )));
    }
    if let Some(e) = from_end
        && e < 0
    {
        return Err(Error::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("--from-end must be non-negative (got {e})"),
        )));
    }

    if !db_path.exists() {
        return Err(Error::MissingDbState(db_path));
    }

    let db_state_path = db_path.join("db_state");
    if !db_state_path.exists() {
        return Err(Error::MissingDbState(db_state_path));
    }

    let in_place = output.is_none();
    let final_output = output.unwrap_or_else(|| db_path.clone());

    if !in_place {
        if final_output.exists() {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!(
                    "Output directory already exists: {}",
                    final_output.display()
                ),
            )));
        }
        ensure_output_outside_source(&db_path, &final_output)?;
    }

    let info = analyze_database(&db_path)?;

    let config = DbConfig::read(db_state_path)?;
    let resolved_start = resolve_recording_start(&config, &info);
    if let Some(warning) = &resolved_start.warning {
        eprintln!("Warning: {warning}");
    }
    let recording_start = resolved_start.start;
    let recording_end = info.time_range.map_or(i64::MAX, |(_, end)| end);
    // A zero trim amount is an explicit no-op for that bound and must not drop
    // samples earlier than `recording_start` (such as timestamp-0 init entries).
    let abs_start = from_start
        .filter(|&s| s > 0)
        .map(|s| recording_start.saturating_add(s));
    let abs_end = from_end
        .filter(|&e| e > 0)
        .map(|e| recording_end.saturating_sub(e));

    let kept_range = info.time_range.map(|(ds, de)| {
        let kept_start = abs_start.map_or(ds, |s| s.max(ds));
        let kept_end = abs_end.map_or(de, |e| e.min(de));
        (kept_start, kept_end)
    });

    if let (Some(start), Some(end)) = (abs_start, abs_end)
        && start > end
    {
        let duration = info
            .time_range
            .map_or(0, |(_, e)| e.saturating_sub(recording_start));
        return Err(Error::Io(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Trim amounts exceed recording duration: \
                 --from-start {} + --from-end {} = {} us > {} us duration",
                from_start.unwrap_or(0),
                from_end.unwrap_or(0),
                from_start
                    .unwrap_or(0)
                    .saturating_add(from_end.unwrap_or(0)),
                duration
            ),
        )));
    }

    println!("Trimming database: {}", db_path.display());
    print_trim_plan(
        &info,
        from_start,
        from_end,
        kept_range,
        &final_output,
        in_place,
    );

    if dry_run {
        println!("\nDRY RUN - no changes will be made");
        return Ok(());
    }

    if !auto_confirm {
        print!("\nProceed? [y/N] ");
        io::stdout().flush()?;
        let mut input = String::new();
        io::stdin().read_line(&mut input)?;
        if !input.trim().eq_ignore_ascii_case("y") {
            println!("Aborted.");
            return Ok(());
        }
    }

    let parent_dir = final_output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| PathBuf::from("."));
    fs::create_dir_all(&parent_dir)?;

    let tmp_output = parent_dir.join(format!(
        "{}.trim-tmp",
        final_output
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
    ));
    if tmp_output.exists() {
        fs::remove_dir_all(&tmp_output)?;
    }
    fs::create_dir_all(&tmp_output)?;

    let keep_start = abs_start.unwrap_or(i64::MIN);
    let keep_end = abs_end.unwrap_or(i64::MAX);

    let result = do_trim(&db_path, &tmp_output, recording_start, keep_start, keep_end);

    if result.is_err() {
        eprintln!("Trim failed, cleaning up temporary directory...");
        if let Err(cleanup_err) = fs::remove_dir_all(&tmp_output) {
            eprintln!(
                "Warning: Failed to clean up temporary directory {}: {}",
                tmp_output.display(),
                cleanup_err
            );
        }
        return result;
    }

    result?;

    sync_dir(&tmp_output)?;

    if in_place {
        let backup = parent_dir.join(format!(
            "{}.trim-old",
            db_path.file_name().unwrap_or_default().to_string_lossy()
        ));
        if backup.exists() {
            fs::remove_dir_all(&backup)?;
        }
        fs::rename(&db_path, &backup)?;
        fs::rename(&tmp_output, &final_output)?;
        fs::remove_dir_all(&backup)?;
    } else {
        fs::rename(&tmp_output, &final_output)?;
    }
    sync_dir(&parent_dir)?;

    println!(
        "\nSuccessfully trimmed database to {}",
        final_output.display()
    );
    Ok(())
}

struct TrimInfo {
    component_count: usize,
    msg_log_count: usize,
    time_range: Option<(i64, i64)>,
    has_zero_component_start: bool,
    has_nonzero_component_start: bool,
    has_nonzero_data_start: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StartOriginWarning {
    InvalidMetadata(String),
    AfterDataEnd {
        configured: i64,
        data_start: i64,
        data_end: i64,
    },
    AfterDataStart {
        configured: i64,
        data_start: i64,
    },
    ZeroSentinel {
        data_start: i64,
    },
    ClockDomainMismatch {
        configured: i64,
        data_start: i64,
    },
}

impl fmt::Display for StartOriginWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMetadata(raw) => write!(
                f,
                "db_state has invalid time.start_timestamp ({raw:?}); \
                 using earliest data sample as recording start"
            ),
            Self::AfterDataEnd {
                configured,
                data_start,
                data_end,
            } => write!(
                f,
                "db_state time.start_timestamp ({configured} us) is after all data samples \
                 ({data_start}..={data_end} us); using earliest data sample ({data_start} us) \
                 as recording start"
            ),
            Self::AfterDataStart {
                configured,
                data_start,
            } => write!(
                f,
                "db_state time.start_timestamp ({configured} us) is later than earliest data \
                 sample ({data_start} us); using earliest data sample ({data_start} us) \
                 as recording start"
            ),
            Self::ZeroSentinel { data_start } => write!(
                f,
                "db_state time.start_timestamp is 0 while data starts at {data_start} us; \
                 using earliest data sample ({data_start} us) as recording start"
            ),
            Self::ClockDomainMismatch {
                configured,
                data_start,
            } => write!(
                f,
                "db_state time.start_timestamp ({configured} us) does not match wall-clock \
                 data start ({data_start} us); using earliest data sample ({data_start} us) \
                 as recording start"
            ),
        }
    }
}

struct ResolvedStart {
    start: i64,
    warning: Option<StartOriginWarning>,
}

fn resolve_recording_start(config: &DbConfig, info: &TrimInfo) -> ResolvedStart {
    let (configured_start, parse_warning) = match config.metadata.get(TIME_START_TIMESTAMP_KEY) {
        Some(raw) => match raw.parse::<i64>() {
            Ok(ts) => (Some(ts), None),
            Err(_) => (None, Some(StartOriginWarning::InvalidMetadata(raw.clone()))),
        },
        None => (None, None),
    };

    let Some((data_start, data_end)) = info.time_range else {
        return ResolvedStart {
            start: configured_start.unwrap_or(0),
            warning: parse_warning,
        };
    };

    match configured_start {
        None => ResolvedStart {
            start: data_start,
            warning: parse_warning,
        },
        Some(cfg) if cfg > data_end => ResolvedStart {
            start: data_start,
            warning: Some(StartOriginWarning::AfterDataEnd {
                configured: cfg,
                data_start,
                data_end,
            }),
        },
        Some(cfg) if cfg > data_start => {
            // When the only observed start is 0 (init-message sentinel), match DB::open_with
            // by keeping a configured start strictly before `data_end` (equal is degenerate).
            if data_start == 0 && !info.has_nonzero_data_start && cfg < data_end {
                ResolvedStart {
                    start: cfg,
                    warning: None,
                }
            } else {
                ResolvedStart {
                    start: data_start,
                    warning: Some(StartOriginWarning::AfterDataStart {
                        configured: cfg,
                        data_start,
                    }),
                }
            }
        }
        Some(cfg) if cfg < WALL_CLOCK_UNIX_MICROS && data_start >= WALL_CLOCK_UNIX_MICROS => {
            ResolvedStart {
                start: data_start,
                warning: Some(StartOriginWarning::ClockDomainMismatch {
                    configured: cfg,
                    data_start,
                }),
            }
        }
        Some(0)
            if data_start > 0
                && (!info.has_zero_component_start || info.has_nonzero_component_start) =>
        {
            ResolvedStart {
                start: data_start,
                warning: Some(StartOriginWarning::ZeroSentinel { data_start }),
            }
        }
        Some(cfg) => ResolvedStart {
            start: cfg,
            warning: None,
        },
    }
}

fn ensure_output_outside_source(db_path: &Path, output: &Path) -> Result<(), Error> {
    let canonical_db = fs::canonicalize(db_path)?;
    // Walk up until an existing ancestor so we can canonicalize before creating output dirs.
    let existing_ancestor = output
        .ancestors()
        .find(|p| !p.as_os_str().is_empty() && p.exists())
        .or_else(|| output.is_relative().then_some(Path::new(".")));
    if let Some(ancestor) = existing_ancestor {
        let canonical_ancestor = fs::canonicalize(ancestor)?;
        if canonical_ancestor.starts_with(&canonical_db) {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Output directory cannot be inside the source database: {}",
                    output.display()
                ),
            )));
        }
    }
    Ok(())
}

fn read_index_range_and_start_ts(index_path: &Path) -> Result<Option<(i64, i64, i64)>, io::Error> {
    if !index_path.exists() {
        return Ok(None);
    }

    let mut file = File::open(index_path)?;
    let mut header = [0u8; HEADER_SIZE];
    let bytes_read = file.read(&mut header)?;
    if bytes_read < HEADER_SIZE {
        return Ok(None);
    }

    let committed_len = u64::from_le_bytes(header[0..8].try_into().unwrap()) as usize;
    let committed_len = committed_len.max(HEADER_SIZE);
    let data_len = committed_len.saturating_sub(HEADER_SIZE);
    if data_len < 8 {
        return Ok(None);
    }

    let header_start_ts = i64::from_le_bytes(header[16..24].try_into().unwrap());
    let num_timestamps = data_len / 8;

    let mut first_ts_bytes = [0u8; 8];
    file.read_exact(&mut first_ts_bytes)?;
    let first_ts = i64::from_le_bytes(first_ts_bytes);

    if num_timestamps == 1 {
        return Ok(Some((header_start_ts, first_ts, first_ts)));
    }

    file.seek(SeekFrom::Start(
        (HEADER_SIZE + (num_timestamps - 1) * 8) as u64,
    ))?;
    let mut last_ts_bytes = [0u8; 8];
    file.read_exact(&mut last_ts_bytes)?;
    let last_ts = i64::from_le_bytes(last_ts_bytes);

    Ok(Some((header_start_ts, first_ts, last_ts)))
}

fn analyze_database(db_path: &Path) -> Result<TrimInfo, Error> {
    let mut component_count = 0;
    let mut msg_log_count = 0;
    let mut raw_min_timestamp = i64::MAX;
    let mut nonzero_min_timestamp = i64::MAX;
    let mut max_timestamp = i64::MIN;
    let mut has_zero_component_start = false;
    let mut has_nonzero_component_start = false;

    for entry in fs::read_dir(db_path)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let dir_name = path.file_name().unwrap_or_default().to_string_lossy();
        if dir_name == "msgs" {
            if let Ok(msgs_dir) = fs::read_dir(&path) {
                for msg_entry in msgs_dir.flatten() {
                    let msg_path = msg_entry.path();
                    if !msg_path.is_dir() {
                        continue;
                    }
                    msg_log_count += 1;
                    let ts_path = msg_path.join("timestamps");
                    if let Ok(Some((start, end))) = read_msg_timestamp_range(&ts_path) {
                        raw_min_timestamp = raw_min_timestamp.min(start);
                        if start != 0 {
                            nonzero_min_timestamp = nonzero_min_timestamp.min(start);
                        }
                        max_timestamp = max_timestamp.max(end);
                    }
                }
            }
            continue;
        }
        if dir_name.parse::<u64>().is_err() {
            continue;
        }
        if path.join("schema").exists() {
            component_count += 1;
            if !is_timestamp_source_component(&path)
                && let Ok(Some((header_start_ts, start, end))) =
                    read_index_range_and_start_ts(&path.join("index"))
            {
                raw_min_timestamp = raw_min_timestamp.min(start);
                max_timestamp = max_timestamp.max(end);
                if header_start_ts.min(start) == 0 {
                    has_zero_component_start = true;
                } else {
                    has_nonzero_component_start = true;
                    nonzero_min_timestamp = nonzero_min_timestamp.min(start);
                }
            }
        }
    }

    // Match DB::open_with: ignore timestamp-0 init sentinels when non-zero starts exist.
    let has_nonzero_data_start =
        nonzero_min_timestamp != i64::MAX && nonzero_min_timestamp <= max_timestamp;
    let min_timestamp = if has_nonzero_data_start {
        nonzero_min_timestamp
    } else {
        raw_min_timestamp
    };

    let time_range = if min_timestamp <= max_timestamp && min_timestamp != i64::MAX {
        Some((min_timestamp, max_timestamp))
    } else {
        None
    };

    Ok(TrimInfo {
        component_count,
        msg_log_count,
        time_range,
        has_zero_component_start,
        has_nonzero_component_start,
        has_nonzero_data_start,
    })
}

fn format_duration(us: i64) -> String {
    let secs = us as f64 / 1_000_000.0;
    if secs >= 60.0 {
        let mins = (secs / 60.0).floor();
        let rem = secs - mins * 60.0;
        format!("{:.0}m {:.1}s", mins, rem)
    } else {
        format!("{:.3}s", secs)
    }
}

fn print_trim_plan(
    info: &TrimInfo,
    from_start: Option<i64>,
    from_end: Option<i64>,
    kept_range: Option<(i64, i64)>,
    output: &Path,
    in_place: bool,
) {
    println!("  Components: {}", info.component_count);
    if info.msg_log_count > 0 {
        println!("  Message logs: {}", info.msg_log_count);
    }
    if let Some((start, end)) = info.time_range {
        let duration = end - start;
        println!(
            "  Data duration: {} ({} components)",
            format_duration(duration),
            info.component_count
        );
    }
    println!();

    println!("Trim parameters:");
    if let Some(s) = from_start {
        println!(
            "  Remove first {} from start (--from-start {})",
            format_duration(s),
            s
        );
    }
    if let Some(e) = from_end {
        println!(
            "  Remove last {} from end (--from-end {})",
            format_duration(e),
            e
        );
    }

    if let Some((kept_start, kept_end)) = kept_range {
        if kept_start <= kept_end {
            let new_duration = kept_end - kept_start;
            let original = info.time_range.map_or(0, |(s, e)| e - s);
            println!(
                "  Resulting duration: {} (from {})",
                format_duration(new_duration),
                format_duration(original),
            );
        } else {
            println!("  Warning: trim amounts exceed recording duration -- result will be empty");
        }
    }

    if in_place {
        println!("\n  Output: {} (in-place)", output.display());
    } else {
        println!("\n  Output: {}", output.display());
    }
}

fn do_trim(
    db_path: &Path,
    tmp_output: &Path,
    recording_start: i64,
    keep_start: i64,
    keep_end: i64,
) -> Result<(), Error> {
    let mut trimmed_start_ts = i64::MAX;
    let mut actual_component_first = i64::MAX;
    let mut trimmed_max = i64::MIN;
    let mut components_trimmed = 0usize;
    let mut msg_logs_trimmed = 0usize;

    for entry in fs::read_dir(db_path)? {
        let entry = entry?;
        let path = entry.path();
        if path == tmp_output {
            continue;
        }

        // Follow symlinks so symlinked component, message, and asset directories
        // are trimmed/copied just like DB::open_with reads them; fail on broken links.
        let metadata = fs::metadata(&path)?;
        let file_name = entry.file_name();

        if metadata.is_file() {
            if file_name == "db_state" {
                continue;
            }
            copy_file_native(&path, &tmp_output.join(&file_name))?;
            continue;
        }

        if !metadata.is_dir() {
            return Err(Error::Io(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported entry in database root: {}", path.display()),
            )));
        }

        let dir_name = file_name.to_string_lossy();

        if dir_name == "msgs" {
            let target_msgs = tmp_output.join("msgs");
            fs::create_dir_all(&target_msgs)?;
            if let Ok(msgs_dir) = fs::read_dir(&path) {
                for msg_entry in msgs_dir.flatten() {
                    let msg_path = msg_entry.path();
                    let msg_metadata = fs::metadata(&msg_path)?;
                    if !msg_metadata.is_dir() {
                        if msg_metadata.is_file() {
                            copy_file_native(&msg_path, &target_msgs.join(msg_entry.file_name()))?;
                        }
                        continue;
                    }
                    let target_msg_dir = target_msgs.join(msg_entry.file_name());

                    let (msg_min, msg_max) =
                        trim_msg_log(&msg_path, &target_msg_dir, keep_start, keep_end)?;

                    if msg_min <= msg_max {
                        if msg_min != 0 {
                            trimmed_start_ts = trimmed_start_ts.min(msg_min);
                        }
                        trimmed_max = trimmed_max.max(msg_max);
                        msg_logs_trimmed += 1;
                    }
                }
            }
            sync_dir(&target_msgs)?;
            continue;
        }

        if dir_name.parse::<u64>().is_ok() && path.join("schema").exists() {
            let target_component = tmp_output.join(&file_name);
            let trimmed = trim_component(&path, &target_component, keep_start, keep_end)?;

            if !is_timestamp_source_component(&path) {
                if trimmed.start_ts != 0 && trimmed.start_ts != i64::MAX {
                    trimmed_start_ts = trimmed_start_ts.min(trimmed.start_ts);
                }
                if trimmed.start_ts < i64::MAX {
                    actual_component_first = actual_component_first.min(trimmed.start_ts);
                }
                if let Some((_, comp_max)) = trimmed.kept_range {
                    trimmed_max = trimmed_max.max(comp_max);
                }
            }
            components_trimmed += 1;
            continue;
        }

        copy_dir_native(&path, &tmp_output.join(&file_name))?;
    }

    print!("Writing db_state... ");
    io::stdout().flush()?;

    // Mirror DB::open_with's earliest_timestamp computation so db_state agrees with reopening.
    let effective_start = if trimmed_max == i64::MIN {
        None
    } else {
        let configured =
            (keep_start == i64::MIN && recording_start != 0).then_some(recording_start);
        let fallback = if trimmed_start_ts != i64::MAX {
            trimmed_start_ts
        } else {
            trimmed_max
        };
        let mut candidate = configured.unwrap_or(fallback);
        if trimmed_start_ts != i64::MAX {
            candidate = candidate.min(trimmed_start_ts);
        }
        if candidate >= trimmed_max && actual_component_first != i64::MAX {
            candidate = actual_component_first;
        }
        Some(candidate)
    };
    write_trimmed_db_state(db_path, tmp_output, effective_start)?;
    println!("done");

    println!(
        "Trimmed {} components, {} message logs",
        components_trimmed, msg_logs_trimmed
    );

    Ok(())
}

struct TrimmedComponent {
    start_ts: i64,
    kept_range: Option<(i64, i64)>,
}

/// Trim a single component directory, keeping only data in [keep_start, keep_end].
fn trim_component(
    src_dir: &Path,
    dst_dir: &Path,
    keep_start: i64,
    keep_end: i64,
) -> Result<TrimmedComponent, Error> {
    fs::create_dir_all(dst_dir)?;

    let schema_src = src_dir.join("schema");
    if schema_src.exists() {
        copy_file_native(&schema_src, &dst_dir.join("schema"))?;
    }

    let metadata_src = src_dir.join("metadata");
    if metadata_src.exists() {
        copy_file_native(&metadata_src, &dst_dir.join("metadata"))?;
    }

    let index_src = src_dir.join("index");
    let data_src = src_dir.join("data");

    if !index_src.exists() || !data_src.exists() {
        write_empty_index(&dst_dir.join("index"), 0)?;
        write_empty_data(&dst_dir.join("data"), 8)?;
        sync_dir(dst_dir)?;
        return Ok(TrimmedComponent {
            start_ts: 0,
            kept_range: None,
        });
    }

    let (src_header, timestamps) = read_index_timestamps(&index_src)?;
    let element_size = read_data_element_size(&data_src)?;

    if timestamps.is_empty() {
        write_empty_index(&dst_dir.join("index"), src_header.start_ts)?;
        write_empty_data(&dst_dir.join("data"), element_size)?;
        sync_dir(dst_dir)?;
        return Ok(TrimmedComponent {
            start_ts: src_header.start_ts,
            kept_range: None,
        });
    }

    let start_idx = timestamps.partition_point(|&ts| ts < keep_start);
    let end_idx = timestamps.partition_point(|&ts| ts <= keep_end);

    if start_idx >= end_idx {
        write_empty_index(&dst_dir.join("index"), src_header.start_ts)?;
        write_empty_data(&dst_dir.join("data"), element_size)?;
        sync_dir(dst_dir)?;
        return Ok(TrimmedComponent {
            start_ts: src_header.start_ts,
            kept_range: None,
        });
    }

    let kept_timestamps = &timestamps[start_idx..end_idx];
    let min_kept = kept_timestamps[0];
    let max_kept = *kept_timestamps.last().unwrap();

    let new_start_ts = min_kept.min(src_header.start_ts.max(keep_start));
    write_trimmed_index(&dst_dir.join("index"), new_start_ts, kept_timestamps)?;

    write_trimmed_data(
        &data_src,
        &dst_dir.join("data"),
        element_size,
        start_idx,
        end_idx - 1,
    )?;

    sync_dir(dst_dir)?;
    Ok(TrimmedComponent {
        start_ts: new_start_ts,
        kept_range: Some((min_kept, max_kept)),
    })
}

/// Trim a single message log directory, keeping only messages in [keep_start, keep_end].
///
/// Returns (min_kept_timestamp, max_kept_timestamp). If no messages are kept,
/// returns (i64::MAX, i64::MIN).
fn trim_msg_log(
    src_dir: &Path,
    dst_dir: &Path,
    keep_start: i64,
    keep_end: i64,
) -> Result<(i64, i64), Error> {
    fs::create_dir_all(dst_dir)?;

    let metadata_src = src_dir.join("metadata");
    if metadata_src.exists() {
        copy_file_native(&metadata_src, &dst_dir.join("metadata"))?;
    }

    let timestamps_src = src_dir.join("timestamps");
    let offsets_src = src_dir.join("offsets");
    if !timestamps_src.exists() || !offsets_src.exists() || !src_dir.join("data_log").exists() {
        write_empty_appendlog(&dst_dir.join("timestamps"))?;
        write_empty_appendlog(&dst_dir.join("offsets"))?;
        write_empty_appendlog(&dst_dir.join("data_log"))?;
        sync_dir(dst_dir)?;
        return Ok((i64::MAX, i64::MIN));
    }

    let src_log = MsgLog::open(src_dir)?;
    let msg_timestamps = src_log.timestamps();

    if msg_timestamps.is_empty() {
        write_empty_appendlog(&dst_dir.join("timestamps"))?;
        write_empty_appendlog(&dst_dir.join("offsets"))?;
        write_empty_appendlog(&dst_dir.join("data_log"))?;
        sync_dir(dst_dir)?;
        return Ok((i64::MAX, i64::MIN));
    }

    let start_idx = msg_timestamps.partition_point(|ts| ts.0 < keep_start);
    let end_idx = msg_timestamps.partition_point(|ts| ts.0 <= keep_end);

    if start_idx >= end_idx {
        write_empty_appendlog(&dst_dir.join("timestamps"))?;
        write_empty_appendlog(&dst_dir.join("offsets"))?;
        write_empty_appendlog(&dst_dir.join("data_log"))?;
        sync_dir(dst_dir)?;
        return Ok((i64::MAX, i64::MIN));
    }

    let min_kept = msg_timestamps[start_idx].0;
    let max_kept = msg_timestamps[end_idx - 1].0;
    let dst_log = MsgLog::create(dst_dir)?;
    for index in start_idx..end_idx {
        let (ts, payload) = src_log.get_index(index).ok_or(Error::BadMessage)?;
        dst_log.push(ts, &payload)?;
    }
    dst_log.sync_all()?;
    Ok((min_kept, max_kept))
}

fn write_trimmed_db_state(
    source_db: &Path,
    target_db: &Path,
    effective_start: Option<i64>,
) -> Result<(), Error> {
    let mut config = DbConfig::read(source_db.join("db_state"))?;

    if let Some(start) = effective_start {
        config.set_time_start_timestamp_micros(start);
    }

    config.write(target_db.join("db_state"))?;
    Ok(())
}

// -- Index/Data file I/O helpers --

struct IndexHeader {
    start_ts: i64,
}

fn read_index_timestamps(index_path: &Path) -> Result<(IndexHeader, Vec<i64>), Error> {
    let mut file = File::open(index_path)?;
    let mut header = [0u8; HEADER_SIZE];
    let bytes_read = file.read(&mut header)?;

    if bytes_read < HEADER_SIZE {
        return Ok((IndexHeader { start_ts: 0 }, Vec::new()));
    }

    let committed_len = u64::from_le_bytes(header[0..8].try_into().unwrap()) as usize;
    let committed_len = committed_len.max(HEADER_SIZE);
    let start_ts = i64::from_le_bytes(header[16..24].try_into().unwrap());

    let data_len = committed_len.saturating_sub(HEADER_SIZE);
    let num_timestamps = data_len / 8;

    if num_timestamps == 0 {
        return Ok((IndexHeader { start_ts }, Vec::new()));
    }

    let mut ts_data = vec![0u8; num_timestamps * 8];
    file.read_exact(&mut ts_data)?;

    let timestamps: Vec<i64> = ts_data
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect();

    Ok((IndexHeader { start_ts }, timestamps))
}

fn read_data_element_size(data_path: &Path) -> Result<u64, Error> {
    let mut file = File::open(data_path)?;
    let mut header = [0u8; HEADER_SIZE];
    file.read_exact(&mut header)?;
    let element_size = u64::from_le_bytes(header[16..24].try_into().unwrap());
    Ok(element_size)
}

fn write_empty_index(path: &Path, start_ts: i64) -> Result<(), Error> {
    let mut data = [0u8; HEADER_SIZE];
    let committed_len = HEADER_SIZE as u64;
    data[0..8].copy_from_slice(&committed_len.to_le_bytes());
    data[16..24].copy_from_slice(&start_ts.to_le_bytes());
    let mut file = File::create(path)?;
    file.write_all(&data)?;
    file.sync_all()?;
    Ok(())
}

fn write_empty_data(path: &Path, element_size: u64) -> Result<(), Error> {
    let mut data = [0u8; HEADER_SIZE];
    let committed_len = HEADER_SIZE as u64;
    data[0..8].copy_from_slice(&committed_len.to_le_bytes());
    data[16..24].copy_from_slice(&element_size.to_le_bytes());
    let mut file = File::create(path)?;
    file.write_all(&data)?;
    file.sync_all()?;
    Ok(())
}

fn write_trimmed_index(path: &Path, start_ts: i64, timestamps: &[i64]) -> Result<(), Error> {
    let data_len = timestamps.len() * 8;
    let committed_len = (HEADER_SIZE + data_len) as u64;

    let mut header = [0u8; HEADER_SIZE];
    header[0..8].copy_from_slice(&committed_len.to_le_bytes());
    header[16..24].copy_from_slice(&start_ts.to_le_bytes());

    let mut file = File::create(path)?;
    file.write_all(&header)?;

    for ts in timestamps {
        file.write_all(&ts.to_le_bytes())?;
    }

    file.sync_all()?;
    if let Some(parent) = path.parent() {
        sync_dir(parent)?;
    }
    Ok(())
}

fn write_trimmed_data(
    src_data: &Path,
    dst_data: &Path,
    element_size: u64,
    start_idx: usize,
    end_idx: usize,
) -> Result<(), Error> {
    let elem_size = element_size as usize;
    let num_kept = end_idx - start_idx + 1;
    let kept_data_len = num_kept * elem_size;
    let committed_len = (HEADER_SIZE + kept_data_len) as u64;

    let mut src_file = File::open(src_data)?;

    let mut header = [0u8; HEADER_SIZE];
    src_file.read_exact(&mut header)?;

    header[0..8].copy_from_slice(&committed_len.to_le_bytes());
    header[8..16].copy_from_slice(&0u64.to_le_bytes());

    let mut dst_file = File::create(dst_data)?;
    dst_file.write_all(&header)?;

    let skip_bytes = (start_idx * elem_size) as u64;
    src_file.seek(SeekFrom::Current(skip_bytes as i64))?;

    const CHUNK_SIZE: usize = 64 * 1024;
    let mut remaining = kept_data_len;
    let mut buf = vec![0u8; CHUNK_SIZE];

    while remaining > 0 {
        let to_read = remaining.min(CHUNK_SIZE);
        src_file.read_exact(&mut buf[..to_read])?;
        dst_file.write_all(&buf[..to_read])?;
        remaining -= to_read;
    }

    dst_file.sync_all()?;
    if let Some(parent) = dst_data.parent() {
        sync_dir(parent)?;
    }
    Ok(())
}

// -- Message log I/O helpers --

#[cfg(test)]
fn read_msg_timestamps(path: &Path) -> Result<Vec<i64>, Error> {
    let mut file = File::open(path)?;
    let mut header = [0u8; MSG_HEADER_SIZE];
    let bytes_read = file.read(&mut header)?;

    if bytes_read < MSG_HEADER_SIZE {
        return Ok(Vec::new());
    }

    let committed_len = u64::from_le_bytes(header[0..8].try_into().unwrap()) as usize;
    let committed_len = committed_len.max(MSG_HEADER_SIZE);
    let data_len = committed_len.saturating_sub(MSG_HEADER_SIZE);
    let num_timestamps = data_len / 8;

    if num_timestamps == 0 {
        return Ok(Vec::new());
    }

    let mut ts_data = vec![0u8; num_timestamps * 8];
    file.read_exact(&mut ts_data)?;

    let timestamps: Vec<i64> = ts_data
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect();

    Ok(timestamps)
}

fn write_msg_appendlog(path: &Path, data: &[u8]) -> Result<(), Error> {
    let committed_len = (MSG_HEADER_SIZE + data.len()) as u64;
    let mut header = [0u8; MSG_HEADER_SIZE];
    header[0..8].copy_from_slice(&committed_len.to_le_bytes());

    let mut file = File::create(path)?;
    file.write_all(&header)?;
    file.write_all(data)?;
    file.sync_all()?;

    if let Some(parent) = path.parent() {
        sync_dir(parent)?;
    }
    Ok(())
}

fn write_empty_appendlog(path: &Path) -> Result<(), Error> {
    write_msg_appendlog(path, &[])
}

#[cfg(test)]
mod tests {
    use super::*;
    use impeller::buf::UmbraBuf;
    use impeller::types::{ComponentId, Timestamp};
    use impeller_wkt::ComponentMetadata;
    use std::collections::HashMap;
    use tempfile::TempDir;

    fn create_index_file(path: &Path, start_ts: i64, timestamps: &[i64]) {
        let data_len = timestamps.len() * 8;
        let committed_len = (HEADER_SIZE + data_len) as u64;

        let mut data = vec![0u8; HEADER_SIZE + data_len];
        data[0..8].copy_from_slice(&committed_len.to_le_bytes());
        data[16..24].copy_from_slice(&start_ts.to_le_bytes());

        for (i, ts) in timestamps.iter().enumerate() {
            let offset = HEADER_SIZE + i * 8;
            data[offset..offset + 8].copy_from_slice(&ts.to_le_bytes());
        }

        let mut file = File::create(path).unwrap();
        file.write_all(&data).unwrap();
    }

    fn create_data_file(path: &Path, element_size: u64, num_entries: usize) {
        let data_len = num_entries * element_size as usize;
        let committed_len = (HEADER_SIZE + data_len) as u64;

        let mut data = vec![0u8; HEADER_SIZE + data_len];
        data[0..8].copy_from_slice(&committed_len.to_le_bytes());
        data[16..24].copy_from_slice(&element_size.to_le_bytes());

        for i in 0..num_entries {
            let offset = HEADER_SIZE + i * element_size as usize;
            let val = (i as f64) * 1.0;
            data[offset..offset + 8].copy_from_slice(&val.to_le_bytes());
        }

        let mut file = File::create(path).unwrap();
        file.write_all(&data).unwrap();
    }

    fn read_index_file(path: &Path) -> (i64, Vec<i64>) {
        let mut file = File::open(path).unwrap();
        let mut data = Vec::new();
        file.read_to_end(&mut data).unwrap();

        let committed_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        let start_ts = i64::from_le_bytes(data[16..24].try_into().unwrap());

        let data_len = committed_len.saturating_sub(HEADER_SIZE);
        let num_timestamps = data_len / 8;

        let mut timestamps = Vec::new();
        for i in 0..num_timestamps {
            let offset = HEADER_SIZE + i * 8;
            if offset + 8 <= data.len() {
                let ts = i64::from_le_bytes(data[offset..offset + 8].try_into().unwrap());
                timestamps.push(ts);
            }
        }

        (start_ts, timestamps)
    }

    fn create_test_db(dir: &Path, components: &[(&str, i64, &[i64])]) -> Result<(), Error> {
        fs::create_dir_all(dir)?;

        let min_start = components
            .iter()
            .map(|(_, start, _)| *start)
            .min()
            .unwrap_or(0);
        let mut config = DbConfig {
            recording: false,
            default_stream_time_step: std::time::Duration::from_millis(10),
            metadata: HashMap::new(),
        };
        config.set_time_start_timestamp_micros(min_start);
        config.write(dir.join("db_state"))?;

        for (name, start_ts, timestamps) in components {
            let component_id = ComponentId::new(name);
            let component_dir = dir.join(component_id.to_string());
            fs::create_dir_all(&component_dir)?;

            let metadata = ComponentMetadata {
                component_id,
                name: name.to_string(),
                metadata: HashMap::new(),
            };
            metadata.write(component_dir.join("metadata"))?;

            let schema_data = [10u8, 0, 0, 0, 0, 0, 0, 0, 0];
            fs::write(component_dir.join("schema"), schema_data)?;

            create_index_file(&component_dir.join("index"), *start_ts, timestamps);
            create_data_file(&component_dir.join("data"), 8, timestamps.len());
        }

        Ok(())
    }

    type MsgLogSpec<'a> = (&'a str, &'a [i64], &'a [&'a [u8]]);

    fn create_test_db_with_msgs(
        dir: &Path,
        components: &[(&str, i64, &[i64])],
        msg_logs: &[MsgLogSpec<'_>],
    ) -> Result<(), Error> {
        create_test_db(dir, components)?;

        let msgs_dir = dir.join("msgs");
        fs::create_dir_all(&msgs_dir)?;

        for (msg_id, timestamps, payloads) in msg_logs {
            let msg_dir = msgs_dir.join(msg_id);
            fs::create_dir_all(&msg_dir)?;

            let mut ts_data = Vec::new();
            for ts in *timestamps {
                ts_data.extend_from_slice(&ts.to_le_bytes());
            }
            write_msg_appendlog(&msg_dir.join("timestamps"), &ts_data)?;

            let mut offsets_data = Vec::new();
            let mut data_log_data = Vec::new();

            for payload in *payloads {
                let len = payload.len() as u32;
                let buf = if len > 12 {
                    let prefix: [u8; 4] = payload[..4].try_into().unwrap();
                    let offset = data_log_data.len() as u32;
                    data_log_data.extend_from_slice(payload);
                    UmbraBuf::with_offset(len, prefix, offset)
                } else {
                    let mut inline = [0u8; 12];
                    inline[..payload.len()].copy_from_slice(payload);
                    UmbraBuf::with_inline(len, inline)
                };
                offsets_data.extend_from_slice(zerocopy::IntoBytes::as_bytes(&buf));
            }

            write_msg_appendlog(&msg_dir.join("offsets"), &offsets_data)?;
            write_msg_appendlog(&msg_dir.join("data_log"), &data_log_data)?;
        }

        Ok(())
    }

    // --from-start 3M: remove first 3s, keep data >= 3M → [3M,4M,5M]
    #[test]
    fn test_trim_before_only() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("db");
        let output_path = temp.path().join("trimmed");

        create_test_db(
            &db_path,
            &[(
                "rocket.velocity",
                0,
                &[1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
            )],
        )
        .unwrap();

        run(
            db_path,
            Some(3_000_000), // before=3M: remove data before 3M
            None,
            Some(output_path.clone()),
            false,
            true,
        )
        .unwrap();

        assert!(output_path.exists());

        let comp_id = ComponentId::new("rocket.velocity");
        let (start_ts, timestamps) =
            read_index_file(&output_path.join(comp_id.to_string()).join("index"));

        assert_eq!(timestamps, vec![3_000_000, 4_000_000, 5_000_000]);
        assert_eq!(start_ts, 3_000_000);
    }

    // --from-end 2M: remove last 2 seconds from end.
    // Data [1M..5M] with end=5M → keep <= 5M-2M = 3M → [1M, 2M, 3M]
    #[test]
    fn test_trim_after_only() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("db");
        let output_path = temp.path().join("trimmed");

        create_test_db(
            &db_path,
            &[(
                "rocket.velocity",
                0,
                &[1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
            )],
        )
        .unwrap();

        run(
            db_path,
            None,
            Some(2_000_000), // remove last 2 seconds
            Some(output_path.clone()),
            false,
            true,
        )
        .unwrap();

        let comp_id = ComponentId::new("rocket.velocity");
        let (_start_ts, timestamps) =
            read_index_file(&output_path.join(comp_id.to_string()).join("index"));

        assert_eq!(timestamps, vec![1_000_000, 2_000_000, 3_000_000]);
    }

    // --from-start 2M --from-end 1M: trim 2s from start and 1s from end.
    // Data [1M..5M], start=0, end=5M → keep [0+2M, 5M-1M] = [2M, 4M]
    #[test]
    fn test_trim_both() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("db");
        let output_path = temp.path().join("trimmed");

        create_test_db(
            &db_path,
            &[(
                "rocket.velocity",
                0,
                &[1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
            )],
        )
        .unwrap();

        run(
            db_path,
            Some(2_000_000), // remove first 2s
            Some(1_000_000), // remove last 1s
            Some(output_path.clone()),
            false,
            true,
        )
        .unwrap();

        let comp_id = ComponentId::new("rocket.velocity");
        let (_start_ts, timestamps) =
            read_index_file(&output_path.join(comp_id.to_string()).join("index"));

        assert_eq!(timestamps, vec![2_000_000, 3_000_000, 4_000_000]);
    }

    #[test]
    fn test_trim_in_place() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("db");

        create_test_db(
            &db_path,
            &[(
                "rocket.velocity",
                0,
                &[1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
            )],
        )
        .unwrap();

        run(
            db_path.clone(),
            Some(2_000_000), // remove first 2s
            Some(1_000_000), // remove last 1s
            None,            // in-place
            false,
            true,
        )
        .unwrap();

        let comp_id = ComponentId::new("rocket.velocity");
        let (_start_ts, timestamps) =
            read_index_file(&db_path.join(comp_id.to_string()).join("index"));

        assert_eq!(timestamps, vec![2_000_000, 3_000_000, 4_000_000]);
    }

    #[test]
    fn test_trim_msg_logs() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("db");
        let output_path = temp.path().join("trimmed");

        let small_msg: &[u8] = b"hello";
        let large_msg: &[u8] = b"this is a longer message payload!";
        create_test_db_with_msgs(
            &db_path,
            &[("comp", 0, &[1_000_000, 2_000_000, 3_000_000])],
            &[(
                "42",
                &[1_000_000, 2_000_000, 3_000_000],
                &[small_msg, large_msg, small_msg],
            )],
        )
        .unwrap();

        // Data range: 1M-3M (3s duration, start=0, end=3M)
        // --from-start 1.5M → keep >= 1.5M, --from-end 0.5M → keep <= 3M-0.5M = 2.5M
        // Keeps only 2M
        run(
            db_path,
            Some(1_500_000),
            Some(500_000),
            Some(output_path.clone()),
            false,
            true,
        )
        .unwrap();

        let msg_timestamps = read_msg_timestamps(&output_path.join("msgs/42/timestamps")).unwrap();
        assert_eq!(msg_timestamps, vec![2_000_000]);
    }

    #[test]
    fn test_trim_segmented_msg_log() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("db");
        let output_path = temp.path().join("trimmed");
        create_test_db(&db_path, &[("comp", 0, &[1_000_000, 2_000_000, 3_000_000])]).unwrap();

        let msg_dir = db_path.join("msgs/42");
        let log = MsgLog::create_with_segment_limit(&msg_dir, 32).unwrap();
        log.push(Timestamp(1_000_000), &[1u8; 20]).unwrap();
        log.push(Timestamp(2_000_000), &[2u8; 20]).unwrap();
        log.push(Timestamp(3_000_000), &[3u8; 20]).unwrap();

        run(
            db_path,
            Some(1_500_000),
            None,
            Some(output_path.clone()),
            false,
            true,
        )
        .unwrap();

        let trimmed = MsgLog::open(output_path.join("msgs/42")).unwrap();
        assert_eq!(
            trimmed.timestamps(),
            &[Timestamp(2_000_000), Timestamp(3_000_000)]
        );
        assert_eq!(trimmed.get_index(0).unwrap().1.as_ref(), &[2u8; 20]);
        assert_eq!(trimmed.get_index(1).unwrap().1.as_ref(), &[3u8; 20]);
    }

    #[test]
    fn test_trim_updates_db_state() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("db");
        let output_path = temp.path().join("trimmed");

        create_test_db(
            &db_path,
            &[(
                "rocket.velocity",
                0,
                &[1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
            )],
        )
        .unwrap();

        // --from-start 2M → keep >= 2M, --from-end 1M → keep <= 5M-1M = 4M
        // Keeps [2M, 3M, 4M], earliest = 2M
        run(
            db_path,
            Some(2_000_000),
            Some(1_000_000),
            Some(output_path.clone()),
            false,
            true,
        )
        .unwrap();

        let config = DbConfig::read(output_path.join("db_state")).unwrap();
        assert_eq!(config.time_start_timestamp_micros(), Some(2_000_000));
    }

    #[test]
    fn test_trim_dry_run() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("db");
        let output_path = temp.path().join("trimmed");

        create_test_db(&db_path, &[("test", 0, &[1_000_000, 2_000_000, 3_000_000])]).unwrap();

        run(
            db_path,
            None,
            Some(1_000_000), // remove last 1s
            Some(output_path.clone()),
            true, // dry_run
            true,
        )
        .unwrap();

        assert!(!output_path.exists());
    }

    #[test]
    fn test_trim_no_bounds_error() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("db");

        create_test_db(&db_path, &[("test", 0, &[1_000_000])]).unwrap();

        let result = run(db_path, None, None, None, false, true);
        assert!(result.is_err());
    }

    // Trim amounts that exceed the recording duration should error
    #[test]
    fn test_trim_exceeds_duration_error() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("db");

        // 4s duration (1M to 5M, start=0)
        create_test_db(
            &db_path,
            &[(
                "test",
                0,
                &[1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000],
            )],
        )
        .unwrap();

        // --from-start 3M + --from-end 3M = trim 6s from a 5s recording → error
        let result = run(db_path, Some(3_000_000), Some(3_000_000), None, false, true);
        assert!(result.is_err());
    }

    // --from-start with non-zero base: remove first 2s of a recording starting at 100s
    #[test]
    fn test_trim_before_relative_to_recording_start() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("db");
        let output_path = temp.path().join("trimmed");

        let base = 100_000_000i64;
        create_test_db(
            &db_path,
            &[(
                "sensor.data",
                base,
                &[
                    base,
                    base + 1_000_000,
                    base + 2_000_000,
                    base + 3_000_000,
                    base + 4_000_000,
                    base + 5_000_000,
                ],
            )],
        )
        .unwrap();

        run(
            db_path,
            Some(2_000_000),
            None,
            Some(output_path.clone()),
            false,
            true,
        )
        .unwrap();

        let comp_id = ComponentId::new("sensor.data");
        let (_start_ts, timestamps) =
            read_index_file(&output_path.join(comp_id.to_string()).join("index"));

        assert_eq!(
            timestamps,
            vec![
                base + 2_000_000,
                base + 3_000_000,
                base + 4_000_000,
                base + 5_000_000,
            ]
        );
    }

    // --from-end with non-zero base: remove last 2s from a recording starting at 100s
    // Data: base..base+5M, end = base+5M → keep <= (base+5M) - 2M = base+3M
    #[test]
    fn test_trim_after_relative_to_recording_end() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("db");
        let output_path = temp.path().join("trimmed");

        let base = 100_000_000i64;
        create_test_db(
            &db_path,
            &[(
                "sensor.data",
                base,
                &[
                    base,
                    base + 1_000_000,
                    base + 2_000_000,
                    base + 3_000_000,
                    base + 4_000_000,
                    base + 5_000_000,
                ],
            )],
        )
        .unwrap();

        // --from-end 2M: remove last 2 seconds
        run(
            db_path,
            None,
            Some(2_000_000),
            Some(output_path.clone()),
            false,
            true,
        )
        .unwrap();

        let comp_id = ComponentId::new("sensor.data");
        let (_start_ts, timestamps) =
            read_index_file(&output_path.join(comp_id.to_string()).join("index"));

        assert_eq!(
            timestamps,
            vec![base, base + 1_000_000, base + 2_000_000, base + 3_000_000,]
        );
    }

    // --from-end with a value exceeding the recording duration should produce
    // an empty database (not incorrectly keep the first data point).
    #[test]
    fn test_trim_from_end_exceeds_duration_gives_empty() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("db");
        let output_path = temp.path().join("trimmed");

        create_test_db(
            &db_path,
            &[("sensor.data", 0, &[1_000_000, 2_000_000, 3_000_000])],
        )
        .unwrap();

        // --from-end 10M on a 3s recording (end=3M): keep <= 3M - 10M = -7M
        // All data is above -7M so this should keep everything... but the
        // resolved abs_end is negative, which is below all timestamps, so
        // the result should be empty.
        run(
            db_path,
            None,
            Some(10_000_000),
            Some(output_path.clone()),
            false,
            true,
        )
        .unwrap();

        let comp_id = ComponentId::new("sensor.data");
        let (_start_ts, timestamps) =
            read_index_file(&output_path.join(comp_id.to_string()).join("index"));

        assert_eq!(timestamps, Vec::<i64>::new());
    }

    fn populate_auxiliary_entries(db_path: &Path) {
        fs::create_dir_all(db_path.join("assets/videos")).unwrap();
        fs::create_dir_all(db_path.join("assets/schematics")).unwrap();
        fs::write(db_path.join("assets/videos/flight.mp4"), b"fake-mp4-bytes").unwrap();
        fs::write(
            db_path.join("assets/schematics/main.kdl"),
            b"window {\n    viewport\n}\n",
        )
        .unwrap();
        fs::write(db_path.join("assets/.elodin-ingested"), b"{}\n").unwrap();

        fs::create_dir_all(db_path.join("simulation_source")).unwrap();
        fs::write(db_path.join("simulation_source/sim.py"), b"print('hi')\n").unwrap();

        fs::create_dir_all(db_path.join("follow_messages")).unwrap();
        fs::write(db_path.join("follow_messages/log.bin"), b"\x01\x02\x03").unwrap();

        // Entity metadata-only numeric directory (no schema file).
        let entity_id = ComponentId::new("drone");
        let entity_dir = db_path.join(entity_id.to_string());
        fs::create_dir_all(&entity_dir).unwrap();
        let entity_meta = ComponentMetadata {
            component_id: entity_id,
            name: "drone".to_string(),
            metadata: HashMap::new(),
        };
        entity_meta.write(entity_dir.join("metadata")).unwrap();

        fs::write(db_path.join("custom_marker.txt"), b"keep-me").unwrap();
    }

    fn assert_auxiliary_entries_preserved(db_path: &Path) {
        assert_eq!(
            fs::read(db_path.join("assets/videos/flight.mp4")).unwrap(),
            b"fake-mp4-bytes"
        );
        assert_eq!(
            fs::read(db_path.join("assets/schematics/main.kdl")).unwrap(),
            b"window {\n    viewport\n}\n"
        );
        assert_eq!(
            fs::read(db_path.join("assets/.elodin-ingested")).unwrap(),
            b"{}\n"
        );
        assert_eq!(
            fs::read(db_path.join("simulation_source/sim.py")).unwrap(),
            b"print('hi')\n"
        );
        assert_eq!(
            fs::read(db_path.join("follow_messages/log.bin")).unwrap(),
            b"\x01\x02\x03"
        );
        let entity_id = ComponentId::new("drone");
        let entity_meta =
            ComponentMetadata::read(db_path.join(entity_id.to_string()).join("metadata")).unwrap();
        assert_eq!(entity_meta.name, "drone");
        assert_eq!(
            fs::read(db_path.join("custom_marker.txt")).unwrap(),
            b"keep-me"
        );
    }

    #[test]
    fn test_trim_from_start_zero_is_noop_when_configured_start_after_earliest_sample() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("db");
        let output_path = temp.path().join("trimmed");

        let data_start = 500_000_000i64;
        let samples = [
            data_start,
            data_start + 100_000_000,
            data_start + 200_000_000,
            data_start + 387_800_000,
        ];
        create_test_db(&db_path, &[("sensor.data", data_start, &samples)]).unwrap();

        // Simulate inconsistent db_state where time.start_timestamp is 200s later than earliest data.
        let mut config = DbConfig::read(db_path.join("db_state")).unwrap();
        config.set_time_start_timestamp_micros(data_start + 200_000_000);
        config.write(db_path.join("db_state")).unwrap();

        let opened_before = crate::DB::open(db_path.clone()).unwrap();
        assert_eq!(opened_before.earliest_timestamp.latest().0, data_start);
        drop(opened_before);

        run(
            db_path,
            Some(0),
            None,
            Some(output_path.clone()),
            false,
            true,
        )
        .unwrap();

        let comp_id = ComponentId::new("sensor.data");
        let (start_ts, timestamps) =
            read_index_file(&output_path.join(comp_id.to_string()).join("index"));
        assert_eq!(timestamps, samples);
        assert_eq!(start_ts, data_start);

        let trimmed_config = DbConfig::read(output_path.join("db_state")).unwrap();
        assert_eq!(
            trimmed_config.time_start_timestamp_micros(),
            Some(data_start)
        );

        let opened_after = crate::DB::open(output_path).unwrap();
        assert_eq!(opened_after.earliest_timestamp.latest().0, data_start);
        assert_eq!(
            opened_after.last_updated.latest().0,
            data_start + 387_800_000
        );
    }

    #[test]
    fn test_trim_anchors_to_earliest_sample_when_configured_start_later() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("db");
        let output_path = temp.path().join("trimmed");

        let data_start = 500_000_000i64;
        let samples = [
            data_start,
            data_start + 30_000_000,
            data_start + 60_000_000,
            data_start + 120_000_000,
            data_start + 300_000_000,
        ];
        create_test_db(&db_path, &[("sensor.data", data_start, &samples)]).unwrap();

        let mut config = DbConfig::read(db_path.join("db_state")).unwrap();
        config.set_time_start_timestamp_micros(data_start + 200_000_000);
        config.write(db_path.join("db_state")).unwrap();

        run(
            db_path,
            Some(60_000_000),
            None,
            Some(output_path.clone()),
            false,
            true,
        )
        .unwrap();

        let comp_id = ComponentId::new("sensor.data");
        let (_start_ts, timestamps) =
            read_index_file(&output_path.join(comp_id.to_string()).join("index"));
        assert_eq!(
            timestamps,
            vec![
                data_start + 60_000_000,
                data_start + 120_000_000,
                data_start + 300_000_000,
            ]
        );

        let trimmed_config = DbConfig::read(output_path.join("db_state")).unwrap();
        assert_eq!(
            trimmed_config.time_start_timestamp_micros(),
            Some(data_start + 60_000_000)
        );
    }

    #[test]
    fn test_trim_configured_start_after_all_data_uses_earliest_sample() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("db");
        let output_path = temp.path().join("trimmed");

        let samples = [100_000_000, 200_000_000, 300_000_000, 400_000_000];
        create_test_db(&db_path, &[("sensor.data", 100_000_000, &samples)]).unwrap();

        // Wall-clock time.start_timestamp on monotonic data.
        let mut config = DbConfig::read(db_path.join("db_state")).unwrap();
        config.set_time_start_timestamp_micros(1_700_000_000_000_000);
        config.write(db_path.join("db_state")).unwrap();

        run(
            db_path,
            Some(100_000_000),
            Some(100_000_000),
            Some(output_path.clone()),
            false,
            true,
        )
        .unwrap();

        let comp_id = ComponentId::new("sensor.data");
        let (_start_ts, timestamps) =
            read_index_file(&output_path.join(comp_id.to_string()).join("index"));
        assert_eq!(timestamps, vec![200_000_000, 300_000_000]);
    }

    #[test]
    fn test_resolve_recording_start_warnings() {
        let make_config = |raw: Option<&str>| {
            let mut config = DbConfig::default();
            if let Some(val) = raw {
                config
                    .metadata
                    .insert(TIME_START_TIMESTAMP_KEY.to_string(), val.to_string());
            }
            config
        };

        let info = TrimInfo {
            component_count: 1,
            msg_log_count: 0,
            time_range: Some((500_000_000, 887_800_000)),
            has_zero_component_start: false,
            has_nonzero_component_start: true,
            has_nonzero_data_start: true,
        };

        let res = resolve_recording_start(&make_config(Some("700000000")), &info);
        assert_eq!(res.start, 500_000_000);
        assert_eq!(
            res.warning,
            Some(StartOriginWarning::AfterDataStart {
                configured: 700_000_000,
                data_start: 500_000_000,
            })
        );

        let res = resolve_recording_start(&make_config(Some("1700000000000000")), &info);
        assert_eq!(res.start, 500_000_000);
        assert_eq!(
            res.warning,
            Some(StartOriginWarning::AfterDataEnd {
                configured: 1_700_000_000_000_000,
                data_start: 500_000_000,
                data_end: 887_800_000,
            })
        );

        let res = resolve_recording_start(&make_config(Some("0")), &info);
        assert_eq!(res.start, 500_000_000);
        assert_eq!(
            res.warning,
            Some(StartOriginWarning::ZeroSentinel {
                data_start: 500_000_000,
            })
        );

        let res = resolve_recording_start(&make_config(Some("not-a-timestamp")), &info);
        assert_eq!(res.start, 500_000_000);
        assert_eq!(
            res.warning,
            Some(StartOriginWarning::InvalidMetadata(
                "not-a-timestamp".to_string()
            ))
        );

        let wall_clock_info = TrimInfo {
            component_count: 1,
            msg_log_count: 0,
            time_range: Some((1_700_000_000_000_000, 1_700_000_300_000_000)),
            has_zero_component_start: false,
            has_nonzero_component_start: true,
            has_nonzero_data_start: true,
        };
        let res = resolve_recording_start(&make_config(Some("10000000")), &wall_clock_info);
        assert_eq!(res.start, 1_700_000_000_000_000);
        assert_eq!(
            res.warning,
            Some(StartOriginWarning::ClockDomainMismatch {
                configured: 10_000_000,
                data_start: 1_700_000_000_000_000,
            })
        );

        // Mixed zero + non-zero component starts still treat configured 0 as a sentinel,
        // matching DB::open_with.
        let mixed_info = TrimInfo {
            component_count: 2,
            msg_log_count: 0,
            time_range: Some((500_000_000, 887_800_000)),
            has_zero_component_start: true,
            has_nonzero_component_start: true,
            has_nonzero_data_start: true,
        };
        let res = resolve_recording_start(&make_config(Some("0")), &mixed_info);
        assert_eq!(res.start, 500_000_000);
        assert_eq!(
            res.warning,
            Some(StartOriginWarning::ZeroSentinel {
                data_start: 500_000_000,
            })
        );

        // Legitimate pre-roll and exact match produce no warnings.
        let res = resolve_recording_start(&make_config(Some("499000000")), &info);
        assert_eq!(res.start, 499_000_000);
        assert_eq!(res.warning, None);

        let res = resolve_recording_start(&make_config(Some("500000000")), &info);
        assert_eq!(res.start, 500_000_000);
        assert_eq!(res.warning, None);

        // Pre-1970 negative timestamps (e.g. historical replays) work without warning.
        let negative_info = TrimInfo {
            component_count: 1,
            msg_log_count: 0,
            time_range: Some((-14_000_000_000_000, -13_999_000_000_000)),
            has_zero_component_start: false,
            has_nonzero_component_start: true,
            has_nonzero_data_start: true,
        };
        let res = resolve_recording_start(&make_config(Some("-14000000000000")), &negative_info);
        assert_eq!(res.start, -14_000_000_000_000);
        assert_eq!(res.warning, None);
    }

    #[test]
    fn test_trim_in_place_preserves_assets_and_auxiliary_entries() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("telemetry");

        create_test_db(
            &db_path,
            &[(
                "rocket.velocity",
                0,
                &[1_000_000, 2_000_000, 3_000_000, 4_000_000],
            )],
        )
        .unwrap();
        populate_auxiliary_entries(&db_path);

        run(db_path.clone(), Some(2_000_000), None, None, false, true).unwrap();

        let comp_id = ComponentId::new("rocket.velocity");
        let (_start_ts, timestamps) =
            read_index_file(&db_path.join(comp_id.to_string()).join("index"));
        assert_eq!(timestamps, vec![2_000_000, 3_000_000, 4_000_000]);
        assert_auxiliary_entries_preserved(&db_path);
    }

    #[test]
    fn test_trim_output_preserves_assets_and_auxiliary_entries() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("telemetry");
        let output_path = temp.path().join("trimmed");

        create_test_db(
            &db_path,
            &[(
                "rocket.velocity",
                0,
                &[1_000_000, 2_000_000, 3_000_000, 4_000_000],
            )],
        )
        .unwrap();
        populate_auxiliary_entries(&db_path);

        run(
            db_path.clone(),
            Some(2_000_000),
            None,
            Some(output_path.clone()),
            false,
            true,
        )
        .unwrap();

        let comp_id = ComponentId::new("rocket.velocity");
        let (_start_ts, timestamps) =
            read_index_file(&output_path.join(comp_id.to_string()).join("index"));
        assert_eq!(timestamps, vec![2_000_000, 3_000_000, 4_000_000]);
        assert_auxiliary_entries_preserved(&output_path);
        assert_auxiliary_entries_preserved(&db_path);
    }

    #[test]
    fn test_trim_rejects_output_inside_source_db() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("telemetry");
        let nested_output = db_path.join("nested").join("trimmed");

        create_test_db(&db_path, &[("sensor.data", 0, &[1_000_000, 2_000_000])]).unwrap();

        let result = run(
            db_path.clone(),
            Some(0),
            None,
            Some(nested_output),
            false,
            true,
        );
        assert!(result.is_err());
        assert!(!db_path.join("nested").exists());
    }

    #[test]
    fn test_trim_rejects_negative_amounts() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("telemetry");
        create_test_db(&db_path, &[("sensor.data", 0, &[1_000_000, 2_000_000])]).unwrap();

        assert!(run(db_path.clone(), Some(-1), None, None, false, true).is_err());
        assert!(run(db_path, None, Some(-1), None, false, true).is_err());
    }

    #[test]
    fn test_trim_ignores_zero_init_sentinel_for_origin() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("telemetry");
        let trimmed_start = temp.path().join("trimmed_start");
        let trimmed_end = temp.path().join("trimmed_end");

        let base = 1_700_000_000_000_000i64;
        let samples = [
            base,
            base + 60_000_000,
            base + 120_000_000,
            base + 180_000_000,
        ];
        create_test_db_with_msgs(
            &db_path,
            &[("sensor.imu", base, &samples), ("init.sentinel", 0, &[0])],
            &[("7", &[0], &[b"init"])],
        )
        .unwrap();

        let mut config = DbConfig::read(db_path.join("db_state")).unwrap();
        config.set_time_start_timestamp_micros(base);
        config.write(db_path.join("db_state")).unwrap();

        let info = analyze_database(&db_path).unwrap();
        assert_eq!(info.time_range, Some((base, base + 180_000_000)));
        let resolved = resolve_recording_start(&config, &info);
        assert_eq!(resolved.start, base);
        assert_eq!(resolved.warning, None);

        // Trimming 60s from start must anchor to `base`, not the timestamp-0 init sentinel.
        run(
            db_path.clone(),
            Some(60_000_000),
            None,
            Some(trimmed_start.clone()),
            false,
            true,
        )
        .unwrap();

        let imu_id = ComponentId::new("sensor.imu");
        let (_start_ts, timestamps) =
            read_index_file(&trimmed_start.join(imu_id.to_string()).join("index"));
        assert_eq!(
            timestamps,
            vec![base + 60_000_000, base + 120_000_000, base + 180_000_000]
        );

        // Trimming from end alone must not overwrite db_state time.start_timestamp with 0.
        run(
            db_path.clone(),
            None,
            Some(60_000_000),
            Some(trimmed_end.clone()),
            false,
            true,
        )
        .unwrap();

        let end_config = DbConfig::read(trimmed_end.join("db_state")).unwrap();
        assert_eq!(end_config.time_start_timestamp_micros(), Some(base));

        // --from-start 0 must keep every sample, including timestamp-0 init data.
        let trimmed_zero = temp.path().join("trimmed_zero");
        run(
            db_path,
            Some(0),
            None,
            Some(trimmed_zero.clone()),
            false,
            true,
        )
        .unwrap();

        let init_id = ComponentId::new("init.sentinel");
        let (_init_start, init_ts) =
            read_index_file(&trimmed_zero.join(init_id.to_string()).join("index"));
        assert_eq!(init_ts, vec![0]);
        let msg_ts = read_msg_timestamps(&trimmed_zero.join("msgs/7/timestamps")).unwrap();
        assert_eq!(msg_ts, vec![0]);
        let (_imu_start, imu_ts) =
            read_index_file(&trimmed_zero.join(imu_id.to_string()).join("index"));
        assert_eq!(imu_ts, samples);
    }

    #[test]
    fn test_trim_zero_based_recording_with_start_at_data_end() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("telemetry");
        let output_path = temp.path().join("trimmed");

        let samples = [0, 1_000_000, 2_000_000, 3_000_000];
        create_test_db(&db_path, &[("sim.pos", 0, &samples)]).unwrap();

        // Degenerate db_state where time.start_timestamp equals the last sample.
        let mut config = DbConfig::read(db_path.join("db_state")).unwrap();
        config.set_time_start_timestamp_micros(3_000_000);
        config.write(db_path.join("db_state")).unwrap();

        let info = analyze_database(&db_path).unwrap();
        let resolved = resolve_recording_start(&config, &info);
        assert_eq!(resolved.start, 0);
        assert_eq!(
            resolved.warning,
            Some(StartOriginWarning::AfterDataStart {
                configured: 3_000_000,
                data_start: 0,
            })
        );

        run(
            db_path,
            Some(1_000_000),
            None,
            Some(output_path.clone()),
            false,
            true,
        )
        .unwrap();

        let comp_id = ComponentId::new("sim.pos");
        let (_start_ts, timestamps) =
            read_index_file(&output_path.join(comp_id.to_string()).join("index"));
        assert_eq!(timestamps, vec![1_000_000, 2_000_000, 3_000_000]);
    }

    #[test]
    fn test_trim_from_start_zero_preserves_configured_origin_with_leading_zero_sample() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("telemetry");
        let output_path = temp.path().join("trimmed");

        let samples = [0, 500_000_000, 700_000_000, 887_800_000];
        create_test_db(&db_path, &[("sensor.data", 0, &samples)]).unwrap();

        let mut config = DbConfig::read(db_path.join("db_state")).unwrap();
        config.set_time_start_timestamp_micros(500_000_000);
        config.write(db_path.join("db_state")).unwrap();

        run(
            db_path.clone(),
            Some(0),
            None,
            Some(output_path.clone()),
            false,
            true,
        )
        .unwrap();

        let comp_id = ComponentId::new("sensor.data");
        let (_start_ts, timestamps) =
            read_index_file(&output_path.join(comp_id.to_string()).join("index"));
        assert_eq!(timestamps, samples);

        let trimmed_config = DbConfig::read(output_path.join("db_state")).unwrap();
        assert_eq!(
            trimmed_config.time_start_timestamp_micros(),
            Some(500_000_000)
        );

        let opened = crate::DB::open(output_path).unwrap();
        assert_eq!(opened.earliest_timestamp.latest().0, 500_000_000);
        drop(opened);

        // End-trimming so the last kept sample equals the configured origin leaves
        // a degenerate range for DB::open_with; db_state must match the recovered start (0).
        let collapsed_end = temp.path().join("collapsed_end");
        run(
            db_path,
            None,
            Some(387_800_000),
            Some(collapsed_end.clone()),
            false,
            true,
        )
        .unwrap();

        let collapsed_config = DbConfig::read(collapsed_end.join("db_state")).unwrap();
        assert_eq!(collapsed_config.time_start_timestamp_micros(), Some(0));
        let opened_collapsed = crate::DB::open(collapsed_end).unwrap();
        assert_eq!(opened_collapsed.earliest_timestamp.latest().0, 0);
    }

    #[test]
    fn test_trim_single_kept_sample_with_zero_msg_keeps_component_origin() {
        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("telemetry");
        let output_path = temp.path().join("trimmed");

        let base = 500_000_000i64;
        create_test_db_with_msgs(
            &db_path,
            &[("sensor.imu", base, &[base, base + 60_000_000])],
            &[("7", &[0], &[b"init"])],
        )
        .unwrap();

        let mut config = DbConfig::read(db_path.join("db_state")).unwrap();
        config.set_time_start_timestamp_micros(base);
        config.write(db_path.join("db_state")).unwrap();

        // Trimming to a single non-zero component sample alongside a kept timestamp-0 message
        // must keep `base` in db_state, matching DB::open_with.
        run(
            db_path,
            None,
            Some(60_000_000),
            Some(output_path.clone()),
            false,
            true,
        )
        .unwrap();

        let trimmed_config = DbConfig::read(output_path.join("db_state")).unwrap();
        assert_eq!(trimmed_config.time_start_timestamp_micros(), Some(base));
        let opened = crate::DB::open(output_path).unwrap();
        assert_eq!(opened.earliest_timestamp.latest().0, base);
    }

    #[cfg(unix)]
    #[test]
    fn test_trim_preserves_symlinked_component_and_assets_dirs() {
        use std::os::unix::fs::symlink;

        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("telemetry");
        let external_comp = temp.path().join("external_comp");
        let external_assets = temp.path().join("external_assets");

        create_test_db(
            &db_path,
            &[("sensor.local", 0, &[1_000_000, 2_000_000, 3_000_000])],
        )
        .unwrap();

        // Create a real component dir outside the DB and symlink it in by numeric ID.
        let linked_id = ComponentId::new("sensor.linked");
        fs::create_dir_all(&external_comp).unwrap();
        let meta = ComponentMetadata {
            component_id: linked_id,
            name: "sensor.linked".to_string(),
            metadata: HashMap::new(),
        };
        meta.write(external_comp.join("metadata")).unwrap();
        fs::write(external_comp.join("schema"), [10u8, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
        create_index_file(
            &external_comp.join("index"),
            0,
            &[1_000_000, 2_000_000, 3_000_000],
        );
        create_data_file(&external_comp.join("data"), 8, 3);
        symlink(&external_comp, db_path.join(linked_id.to_string())).unwrap();

        fs::create_dir_all(external_assets.join("videos")).unwrap();
        fs::write(external_assets.join("videos/cam.mp4"), b"mp4-data").unwrap();
        symlink(&external_assets, db_path.join("assets")).unwrap();

        run(db_path.clone(), Some(2_000_000), None, None, false, true).unwrap();

        let (_start_ts, linked_ts) =
            read_index_file(&db_path.join(linked_id.to_string()).join("index"));
        assert_eq!(linked_ts, vec![2_000_000, 3_000_000]);
        assert_eq!(
            fs::read(db_path.join("assets/videos/cam.mp4")).unwrap(),
            b"mp4-data"
        );
    }

    #[cfg(unix)]
    #[test]
    fn test_trim_rejects_broken_symlink_in_db_root() {
        use std::os::unix::fs::symlink;

        let temp = TempDir::new().unwrap();
        let db_path = temp.path().join("telemetry");
        create_test_db(&db_path, &[("sensor.data", 0, &[1_000_000, 2_000_000])]).unwrap();

        let broken_id = ComponentId::new("sensor.broken");
        symlink(
            temp.path().join("does-not-exist"),
            db_path.join(broken_id.to_string()),
        )
        .unwrap();

        assert!(run(db_path.clone(), Some(0), None, None, false, true).is_err());
        // Source database must remain intact on failure.
        let comp_id = ComponentId::new("sensor.data");
        let (_start_ts, timestamps) =
            read_index_file(&db_path.join(comp_id.to_string()).join("index"));
        assert_eq!(timestamps, vec![1_000_000, 2_000_000]);
    }
}
