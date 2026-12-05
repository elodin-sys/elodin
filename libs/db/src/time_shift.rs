//! Shift every selected component by the same timestamp offset.
//!
//! `time-align` gives each component its own offset so its first sample lands
//! on one target. This command adds one delta to the index header and every
//! sample timestamp, so the spacing between a vehicle's channels stays put.
//! Sample payloads, message logs, and `time.start_timestamp` are left as they are.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write as IoWrite};
use std::path::{Path, PathBuf};

use impeller_wkt::ComponentMetadata;

use crate::time_align::{check_time_shift, commit_time_shifts, stage_time_shift};
use crate::utils::component_label;
use crate::{Error, MetadataExt};

const HEADER_SIZE: usize = 24;

struct ComponentInfo {
    path: PathBuf,
    name: String,
    first: i64,
    last: i64,
    count: usize,
}

/// Add `offset` microseconds to every selected component that has samples.
///
/// Exactly one of `pattern` (a `*`/`?` glob), `component` (an exact name), or
/// `all` must be set. Empty indexes are skipped. The database must be stopped.
pub fn run(
    db_path: PathBuf,
    offset: i64,
    pattern: Option<String>,
    component: Option<String>,
    all: bool,
    dry_run: bool,
    auto_confirm: bool,
) -> Result<(), Error> {
    let mode_count = [pattern.is_some(), component.is_some(), all]
        .into_iter()
        .filter(|set| *set)
        .count();
    if mode_count != 1 {
        return Err(invalid_input(
            "Must specify exactly one of --pattern, --component, or --all",
        ));
    }

    if !db_path.exists() {
        return Err(Error::MissingDbState(db_path));
    }
    let db_state_path = db_path.join("db_state");
    if !db_state_path.exists() {
        return Err(Error::MissingDbState(db_state_path));
    }

    println!("Shifting database: {}", db_path.display());
    if dry_run {
        println!("DRY RUN - no changes will be made");
    }
    println!();

    let components = collect_components(&db_path, pattern.as_deref(), component.as_deref(), all)?;
    if components.is_empty() {
        if let Some(name) = &component {
            println!("Component \"{name}\" not found, or it has no samples.");
        } else {
            println!("No components with samples matched.");
        }
        return Ok(());
    }

    for component in &components {
        check_time_shift(&component.path.join("index"), offset)
            .map_err(|err| with_component_context(&component.name, err))?;
    }

    println!("Offset: {offset} us");
    println!();
    println!("Components to shift:");
    for component in &components {
        let new_first = component
            .first
            .checked_add(offset)
            .expect("overflow checked above");
        let new_last = component
            .last
            .checked_add(offset)
            .expect("overflow checked above");
        println!(
            "  {}: {} -> {new_first}, last {} -> {new_last} ({} samples)",
            component.name, component.first, component.last, component.count
        );
    }
    println!();

    if dry_run {
        println!("Dry run complete. Run without --dry-run to apply changes.");
        return Ok(());
    }

    if !auto_confirm {
        print!(
            "Shift {} component{} by {offset} us? [y/N] ",
            components.len(),
            if components.len() == 1 { "" } else { "s" }
        );
        std::io::stdout().flush()?;
        let mut input = String::new();
        std::io::stdin().read_line(&mut input)?;
        if !input.trim().eq_ignore_ascii_case("y") {
            println!("Aborted.");
            return Ok(());
        }
    }

    println!("Shifting components...");
    if offset != 0 {
        let mut staged = Vec::with_capacity(components.len());
        for component in &components {
            staged.push(
                stage_time_shift(&component.path.join("index"), offset, "time-shift")
                    .map_err(|err| with_component_context(&component.name, err))?,
            );
        }
        commit_time_shifts(staged)?;
    }
    for component in &components {
        println!(
            "  Shifted: {} ({} samples)",
            component.name, component.count
        );
    }

    println!();
    println!(
        "Done! Shifted {} component{}.",
        components.len(),
        if components.len() == 1 { "" } else { "s" }
    );
    Ok(())
}

fn collect_components(
    db_path: &Path,
    pattern: Option<&str>,
    component_name: Option<&str>,
    all: bool,
) -> Result<Vec<ComponentInfo>, Error> {
    let mut components = Vec::new();

    for entry in fs::read_dir(db_path)? {
        let path = entry?.path();
        if !path.is_dir() {
            continue;
        }
        let dir_name = path.file_name().unwrap().to_string_lossy();
        if dir_name.parse::<u64>().is_err() {
            continue;
        }
        let index_path = path.join("index");
        if !index_path.is_file() {
            continue;
        }

        let metadata_path = path.join("metadata");
        let name = if metadata_path.exists() {
            match ComponentMetadata::read(&metadata_path) {
                Ok(metadata) => metadata.name,
                Err(_) => component_label(&path),
            }
        } else {
            component_label(&path)
        };

        let selected = if all {
            true
        } else if let Some(target) = component_name {
            name == target
        } else if let Some(pattern) = pattern {
            crate::drop::glob_matches(&name, pattern)
        } else {
            false
        };
        if !selected {
            continue;
        }

        let Some((first, last, count)) = index_span(&index_path)? else {
            continue;
        };
        components.push(ComponentInfo {
            path,
            name,
            first,
            last,
            count,
        });
    }

    components.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(components)
}

/// First timestamp, last timestamp, and sample count. `None` when the index has no samples.
fn index_span(index_path: &Path) -> Result<Option<(i64, i64, usize)>, Error> {
    let mut file = File::open(index_path)?;
    let mut header = [0u8; HEADER_SIZE];
    file.read_exact(&mut header)?;

    let committed_len = u64::from_le_bytes(header[0..8].try_into().unwrap()) as usize;
    let data_len = committed_len.saturating_sub(HEADER_SIZE);
    if !data_len.is_multiple_of(8) {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("Malformed index file: data length {data_len} is not a multiple of 8 bytes"),
        )));
    }
    let count = data_len / 8;
    if count == 0 {
        return Ok(None);
    }

    let mut first_bytes = [0u8; 8];
    file.read_exact(&mut first_bytes)?;
    let first = i64::from_le_bytes(first_bytes);
    let last = if count == 1 {
        first
    } else {
        file.seek(SeekFrom::Start((HEADER_SIZE + (count - 1) * 8) as u64))?;
        let mut last_bytes = [0u8; 8];
        file.read_exact(&mut last_bytes)?;
        i64::from_le_bytes(last_bytes)
    };
    Ok(Some((first, last, count)))
}

fn invalid_input(message: &str) -> Error {
    Error::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        message,
    ))
}

fn with_component_context(name: &str, err: Error) -> Error {
    match err {
        Error::Io(io_err) => Error::Io(std::io::Error::new(
            io_err.kind(),
            format!("{name}: {io_err}"),
        )),
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use impeller::types::ComponentId;
    use impeller_wkt::DbConfig;
    use tempfile::TempDir;

    fn create_index(path: &Path, start_ts: i64, timestamps: &[i64]) {
        let data_len = timestamps.len() * 8;
        let committed_len = (HEADER_SIZE + data_len) as u64;
        let mut data = vec![0u8; HEADER_SIZE + data_len];
        data[0..8].copy_from_slice(&committed_len.to_le_bytes());
        data[16..24].copy_from_slice(&start_ts.to_le_bytes());
        for (i, ts) in timestamps.iter().enumerate() {
            let offset = HEADER_SIZE + i * 8;
            data[offset..offset + 8].copy_from_slice(&ts.to_le_bytes());
        }
        fs::write(path, data).unwrap();
    }

    fn read_index(path: &Path) -> (i64, Vec<i64>) {
        let data = fs::read(path).unwrap();
        let committed_len = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        let start_ts = i64::from_le_bytes(data[16..24].try_into().unwrap());
        let count = committed_len.saturating_sub(HEADER_SIZE) / 8;
        let timestamps = (0..count)
            .map(|i| {
                let offset = HEADER_SIZE + i * 8;
                i64::from_le_bytes(data[offset..offset + 8].try_into().unwrap())
            })
            .collect();
        (start_ts, timestamps)
    }

    fn create_db(dir: &Path, components: &[(&str, i64, &[i64], &[u8])]) -> Result<(), Error> {
        fs::create_dir_all(dir)?;
        let config = DbConfig {
            recording: false,
            default_stream_time_step: std::time::Duration::from_millis(10),
            metadata: HashMap::new(),
        };
        config.write(dir.join("db_state"))?;

        for (name, start_ts, timestamps, payload) in components {
            let component_dir = dir.join(ComponentId::new(name).to_string());
            fs::create_dir_all(&component_dir)?;
            ComponentMetadata {
                component_id: ComponentId::new(name),
                name: (*name).to_string(),
                metadata: HashMap::new(),
            }
            .write(component_dir.join("metadata"))?;
            create_index(&component_dir.join("index"), *start_ts, timestamps);

            let element_size = 8u64;
            let mut data_file = vec![0u8; HEADER_SIZE + payload.len()];
            let committed_len = data_file.len() as u64;
            data_file[0..8].copy_from_slice(&committed_len.to_le_bytes());
            data_file[16..24].copy_from_slice(&element_size.to_le_bytes());
            data_file[HEADER_SIZE..].copy_from_slice(payload);
            fs::write(component_dir.join("data"), data_file)?;
        }
        Ok(())
    }

    fn component_dir(db: &Path, name: &str) -> PathBuf {
        db.join(ComponentId::new(name).to_string())
    }

    #[test]
    fn shifts_matching_components_by_the_same_delta() {
        let temp = TempDir::new().unwrap();
        let db = temp.path().join("db");
        let payload_a = vec![1u8, 2, 3, 4];
        let payload_b = vec![5u8, 6, 7, 8];
        let payload_17 = vec![9u8, 9];
        create_db(
            &db,
            &[
                ("vehicle_19.a", 1_000, &[1_000, 1_500], &payload_a),
                ("vehicle_19.b", 4_000, &[4_000, 4_250, 4_500], &payload_b),
                ("vehicle_17.a", 50, &[50, 80], &payload_17),
            ],
        )
        .unwrap();

        let offset = -310i64;
        run(
            db.clone(),
            offset,
            Some("vehicle_19.*".into()),
            None,
            false,
            false,
            true,
        )
        .unwrap();

        let (start_a, ts_a) = read_index(&component_dir(&db, "vehicle_19.a").join("index"));
        assert_eq!(start_a, 1_000 + offset);
        assert_eq!(ts_a, vec![1_000 + offset, 1_500 + offset]);

        let (start_b, ts_b) = read_index(&component_dir(&db, "vehicle_19.b").join("index"));
        assert_eq!(start_b, 4_000 + offset);
        assert_eq!(ts_b, vec![4_000 + offset, 4_250 + offset, 4_500 + offset]);

        let (start_17, ts_17) = read_index(&component_dir(&db, "vehicle_17.a").join("index"));
        assert_eq!(start_17, 50);
        assert_eq!(ts_17, vec![50, 80]);

        assert_eq!(
            fs::read(component_dir(&db, "vehicle_19.a").join("data")).unwrap()[HEADER_SIZE..],
            payload_a
        );
        assert_eq!(
            fs::read(component_dir(&db, "vehicle_19.b").join("data")).unwrap()[HEADER_SIZE..],
            payload_b
        );
        assert_eq!(
            fs::read(component_dir(&db, "vehicle_17.a").join("data")).unwrap()[HEADER_SIZE..],
            payload_17
        );
    }

    #[test]
    fn skips_empty_components() {
        let temp = TempDir::new().unwrap();
        let db = temp.path().join("db");
        create_db(
            &db,
            &[
                ("vehicle_19.empty", 42, &[], &[]),
                ("vehicle_19.filled", 1_000, &[1_000, 2_000], &[7, 7]),
            ],
        )
        .unwrap();

        run(
            db.clone(),
            25,
            Some("vehicle_19.*".into()),
            None,
            false,
            false,
            true,
        )
        .unwrap();

        let (empty_start, empty_ts) =
            read_index(&component_dir(&db, "vehicle_19.empty").join("index"));
        assert_eq!(empty_start, 42);
        assert!(empty_ts.is_empty());

        let (filled_start, filled_ts) =
            read_index(&component_dir(&db, "vehicle_19.filled").join("index"));
        assert_eq!(filled_start, 1_025);
        assert_eq!(filled_ts, vec![1_025, 2_025]);
    }

    #[test]
    fn overflow_leaves_files_unchanged() {
        let temp = TempDir::new().unwrap();
        let db = temp.path().join("db");
        create_db(
            &db,
            &[
                ("vehicle_19.early", 10, &[10, 20], &[1]),
                ("vehicle_19.late", i64::MAX, &[i64::MAX], &[2]),
            ],
        )
        .unwrap();

        let early = fs::read(component_dir(&db, "vehicle_19.early").join("index")).unwrap();
        let late = fs::read(component_dir(&db, "vehicle_19.late").join("index")).unwrap();

        let err = run(
            db.clone(),
            1,
            Some("vehicle_19.*".into()),
            None,
            false,
            false,
            true,
        )
        .unwrap_err();
        assert!(err.to_string().contains("overflows i64"));
        assert_eq!(
            fs::read(component_dir(&db, "vehicle_19.early").join("index")).unwrap(),
            early
        );
        assert_eq!(
            fs::read(component_dir(&db, "vehicle_19.late").join("index")).unwrap(),
            late
        );
    }

    #[test]
    fn partial_write_failure_leaves_all_components_unchanged_for_safe_retry() {
        let temp = TempDir::new().unwrap();
        let db = temp.path().join("db");
        create_db(
            &db,
            &[
                ("vehicle_19.a", 1_000, &[1_000, 1_500], &[1, 2]),
                ("vehicle_19.b", 4_000, &[4_000, 4_500], &[3, 4]),
            ],
        )
        .unwrap();

        let dir_a = component_dir(&db, "vehicle_19.a");
        let dir_b = component_dir(&db, "vehicle_19.b");
        let index_a = dir_a.join("index");
        let index_b = dir_b.join("index");
        let orig_a = fs::read(&index_a).unwrap();
        let orig_b = fs::read(&index_b).unwrap();

        let orig_perms = fs::metadata(&index_b).unwrap().permissions();
        let mut readonly = orig_perms.clone();
        readonly.set_readonly(true);
        fs::set_permissions(&index_b, readonly).unwrap();

        let offset = -310i64;
        let err = run(
            db.clone(),
            offset,
            Some("vehicle_19.*".into()),
            None,
            false,
            false,
            true,
        )
        .unwrap_err();
        assert!(err.to_string().contains("vehicle_19.b"));

        // Neither component was shifted and no staging files were left behind.
        assert_eq!(fs::read(&index_a).unwrap(), orig_a);
        assert_eq!(fs::read(&index_b).unwrap(), orig_b);
        for dir in [&dir_a, &dir_b] {
            let leftover: Vec<_> = fs::read_dir(dir)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .filter(|name| name.contains("time-shift"))
                .collect();
            assert!(leftover.is_empty(), "leftover temp files: {leftover:?}");
        }

        // Retrying after fixing permissions applies `offset` exactly once to both.
        fs::set_permissions(&index_b, orig_perms).unwrap();
        run(
            db.clone(),
            offset,
            Some("vehicle_19.*".into()),
            None,
            false,
            false,
            true,
        )
        .unwrap();

        assert_eq!(
            read_index(&index_a),
            (1_000 + offset, vec![1_000 + offset, 1_500 + offset])
        );
        assert_eq!(
            read_index(&index_b),
            (4_000 + offset, vec![4_000 + offset, 4_500 + offset])
        );
    }

    #[test]
    fn compatible_with_trim_and_auxiliary_directories() {
        let temp = TempDir::new().unwrap();
        let db = temp.path().join("db");
        let trimmed = temp.path().join("trimmed");

        let payload_two_f64 = [0u8; 16];
        create_db(
            &db,
            &[
                (
                    "vehicle_19.imu",
                    1_000_000,
                    &[1_000_000, 2_000_000],
                    &payload_two_f64,
                ),
                (
                    "vehicle_17.imu",
                    1_000_000,
                    &[1_000_000, 2_000_000],
                    &payload_two_f64,
                ),
            ],
        )
        .unwrap();

        let schema_f64 = [10u8, 0, 0, 0, 0, 0, 0, 0, 0];
        for name in ["vehicle_19.imu", "vehicle_17.imu"] {
            fs::write(component_dir(&db, name).join("schema"), schema_f64).unwrap();
        }
        let mut config = DbConfig::read(db.join("db_state")).unwrap();
        config.set_time_start_timestamp_micros(1_000_000);
        config.write(db.join("db_state")).unwrap();

        // Populate auxiliary directories preserved by `trim` (including a non-component `index`).
        fs::create_dir_all(db.join("assets/videos")).unwrap();
        fs::write(db.join("assets/videos/flight.mp4"), b"mp4-bytes").unwrap();
        fs::create_dir_all(db.join("simulation_source")).unwrap();
        fs::write(db.join("simulation_source/index"), b"not-an-append-log").unwrap();
        fs::create_dir_all(db.join("follow_messages")).unwrap();
        fs::write(db.join("follow_messages/log.bin"), b"follow").unwrap();
        let entity_dir = db.join(ComponentId::new("vehicle_19").to_string());
        fs::create_dir_all(&entity_dir).unwrap();
        ComponentMetadata {
            component_id: ComponentId::new("vehicle_19"),
            name: "vehicle_19".to_string(),
            metadata: HashMap::new(),
        }
        .write(entity_dir.join("metadata"))
        .unwrap();

        // Shift vehicle_19 earlier than db_state's time.start_timestamp, then trim --from-start 0.
        run(
            db.clone(),
            -500_000,
            Some("vehicle_19.*".into()),
            None,
            false,
            false,
            true,
        )
        .unwrap();

        crate::trim::run(db, Some(0), None, Some(trimmed.clone()), false, true).unwrap();

        assert_eq!(
            read_index(&component_dir(&trimmed, "vehicle_19.imu").join("index")),
            (500_000, vec![500_000, 1_500_000])
        );
        assert_eq!(
            read_index(&component_dir(&trimmed, "vehicle_17.imu").join("index")),
            (1_000_000, vec![1_000_000, 2_000_000])
        );
        assert_eq!(
            DbConfig::read(trimmed.join("db_state"))
                .unwrap()
                .time_start_timestamp_micros(),
            Some(500_000)
        );
        assert_eq!(
            fs::read(trimmed.join("assets/videos/flight.mp4")).unwrap(),
            b"mp4-bytes"
        );
        assert_eq!(
            fs::read(trimmed.join("simulation_source/index")).unwrap(),
            b"not-an-append-log"
        );

        let opened = crate::DB::open(trimmed.clone()).unwrap();
        assert_eq!(opened.earliest_timestamp.latest().0, 500_000);
        drop(opened);

        // Shift the trimmed database forward and verify it still reopens cleanly.
        run(trimmed.clone(), 100_000, None, None, true, false, true).unwrap();
        assert_eq!(
            read_index(&component_dir(&trimmed, "vehicle_19.imu").join("index")),
            (600_000, vec![600_000, 1_600_000])
        );
        let reopened = crate::DB::open(trimmed).unwrap();
        assert_eq!(reopened.last_updated.latest().0, 2_100_000);
    }
}
