use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::fs::File;
use std::mem::size_of;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use elodin_witness::{Block, Header, Kind, Labels, Schema, Writer};

use super::{
    ELODIN_MODEL_ERR_ARGUMENT, ELODIN_MODEL_ERR_STATE, ELODIN_MODEL_ERR_STEP, fail, ffi_status,
    input_bytes, panic_message,
};

const ELODIN_WITNESS_KIND_FIELD: u32 = 0;
const ELODIN_WITNESS_KIND_CHANNEL: u32 = 1;
const ELODIN_WITNESS_KIND_EXTERNAL: u32 = 2;
const ELODIN_WITNESS_KIND_DEFERRED: u32 = 3;
const ELODIN_WITNESS_KIND_RECORDED: u32 = 4;
/// A BLAKE3-256 root in hex and its NUL.
const ROOT_HEX_CAPACITY: usize = 65;

#[repr(C)]
pub struct ElodinWitnessRecord {
    pub struct_size: usize,
    pub stage: usize,
    pub kind: u32,
    pub name: *const c_char,
    pub batch: i64,
    pub index: usize,
    pub row_bytes: usize,
    pub hashed: u32,
}

struct RecordMeta {
    stage: usize,
    kind: u32,
    name: CString,
    batch: i64,
    index: usize,
    row_bytes: usize,
    hashed: bool,
}

pub struct ElodinWitness {
    schema: Schema,
    stages: Vec<CString>,
    records: Vec<RecordMeta>,
    writer: Option<Writer>,
    block: Block,
    in_tick: bool,
    raw: bool,
    ticks: u64,
}

fn kind_code(kind: Kind) -> u32 {
    match kind {
        Kind::Field => ELODIN_WITNESS_KIND_FIELD,
        Kind::Channel => ELODIN_WITNESS_KIND_CHANNEL,
        Kind::External => ELODIN_WITNESS_KIND_EXTERNAL,
        Kind::Deferred => ELODIN_WITNESS_KIND_DEFERRED,
        Kind::Recorded => ELODIN_WITNESS_KIND_RECORDED,
    }
}

fn open_witness(
    path: *const c_char,
    schema_json: *const c_char,
    schema_json_len: usize,
    labels_json: *const c_char,
    labels_json_len: usize,
    raw: u32,
) -> Result<ElodinWitness, String> {
    if path.is_null() {
        return Err("witness path is null".into());
    }
    let path = unsafe { CStr::from_ptr(path) }
        .to_str()
        .map_err(|e| format!("invalid witness path: {e}"))?;
    let schema_bytes = unsafe { input_bytes(schema_json.cast(), schema_json_len) }?;
    let schema: Schema =
        serde_json::from_slice(schema_bytes).map_err(|e| format!("invalid witness schema: {e}"))?;
    let labels = if labels_json.is_null() || labels_json_len == 0 {
        Labels {
            build: "elodin-model".into(),
            start_timestamp: 0,
            hooks: Vec::new(),
        }
    } else {
        let label_bytes = unsafe { input_bytes(labels_json.cast(), labels_json_len) }?;
        serde_json::from_slice(label_bytes).map_err(|e| format!("invalid witness labels: {e}"))?
    };

    let stages = schema
        .stages
        .iter()
        .map(|s| CString::new(s.as_str()).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    let records = schema
        .records
        .iter()
        .map(|r| {
            Ok(RecordMeta {
                stage: r.stage,
                kind: kind_code(r.kind),
                name: CString::new(r.name.as_str()).map_err(|e| e.to_string())?,
                batch: r.batch.map_or(-1, |b| b as i64),
                index: r.index,
                row_bytes: r.row_bytes as usize,
                hashed: r.hashed(),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;

    let header = Header::new(schema.clone(), labels);
    let file = File::create(path).map_err(|e| format!("cannot create witness {path}: {e}"))?;
    let writer = Writer::new(file, &header).map_err(|e| format!("cannot write witness: {e}"))?;

    Ok(ElodinWitness {
        schema,
        stages,
        records,
        writer: Some(writer),
        block: Block::default(),
        in_tick: false,
        raw: raw != 0,
        ticks: 0,
    })
}

/// # Safety
/// `path` is a NUL-terminated string; `schema_json` holds `schema_json_len` readable bytes;
/// when non-null, `labels_json` holds `labels_json_len` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn elodin_witness_open(
    path: *const c_char,
    schema_json: *const c_char,
    schema_json_len: usize,
    labels_json: *const c_char,
    labels_json_len: usize,
    raw: u32,
) -> *mut ElodinWitness {
    match catch_unwind(AssertUnwindSafe(|| {
        open_witness(
            path,
            schema_json,
            schema_json_len,
            labels_json,
            labels_json_len,
            raw,
        )
    })) {
        Ok(Ok(witness)) => Box::into_raw(Box::new(witness)),
        Ok(Err(error)) => {
            fail(error);
            ptr::null_mut()
        }
        Err(payload) => {
            fail(panic_message(payload));
            ptr::null_mut()
        }
    }
}

/// # Safety
/// `witness` is null or from `elodin_witness_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn elodin_witness_stage_count(witness: *const ElodinWitness) -> usize {
    unsafe { witness.as_ref() }.map_or(0, |w| w.stages.len())
}

/// # Safety
/// `witness` is null or from `elodin_witness_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn elodin_witness_stage_name(
    witness: *const ElodinWitness,
    stage: usize,
) -> *const c_char {
    unsafe { witness.as_ref() }
        .and_then(|w| w.stages.get(stage))
        .map_or(ptr::null(), |s| s.as_ptr())
}

/// # Safety
/// `witness` is null or from `elodin_witness_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn elodin_witness_record_count(witness: *const ElodinWitness) -> usize {
    unsafe { witness.as_ref() }.map_or(0, |w| w.records.len())
}

/// # Safety
/// `witness` is null or live; `output` is null or points to its declared `struct_size`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn elodin_witness_record_info(
    witness: *const ElodinWitness,
    record: usize,
    output: *mut ElodinWitnessRecord,
) -> c_int {
    ffi_status(ELODIN_MODEL_ERR_ARGUMENT, || {
        let witness = unsafe { witness.as_ref() }.ok_or("witness is null")?;
        let output = unsafe { output.as_mut() }.ok_or("record output is null")?;
        if output.struct_size < size_of::<ElodinWitnessRecord>() {
            return Err(format!(
                "witness record struct is {} bytes, need {}",
                output.struct_size,
                size_of::<ElodinWitnessRecord>()
            ));
        }
        let meta = witness
            .records
            .get(record)
            .ok_or_else(|| format!("no witness record {record}"))?;
        *output = ElodinWitnessRecord {
            struct_size: size_of::<ElodinWitnessRecord>(),
            stage: meta.stage,
            kind: meta.kind,
            name: meta.name.as_ptr(),
            batch: meta.batch,
            index: meta.index,
            row_bytes: meta.row_bytes,
            hashed: u32::from(meta.hashed),
        };
        Ok(())
    })
}

/// # Safety
/// `witness` is null or live and used by one thread at a time.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn elodin_witness_begin_tick(
    witness: *mut ElodinWitness,
    tick: u64,
    timestamp: i64,
) -> c_int {
    ffi_status(ELODIN_MODEL_ERR_STATE, || {
        let witness = unsafe { witness.as_mut() }.ok_or("witness is null")?;
        if witness.writer.is_none() {
            return Err("witness is already finished".into());
        }
        if witness.in_tick {
            return Err("witness tick is already in progress".into());
        }
        witness.block.clear();
        witness.block.tick = tick;
        witness.block.timestamp = timestamp;
        witness.in_tick = true;
        Ok(())
    })
}

/// # Safety
/// `witness` is null or live; when `size` is nonzero, `bytes` holds `size` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn elodin_witness_add_record(
    witness: *mut ElodinWitness,
    bytes: *const c_void,
    size: usize,
) -> c_int {
    ffi_status(ELODIN_MODEL_ERR_STATE, || {
        let witness = unsafe { witness.as_mut() }.ok_or("witness is null")?;
        if !witness.in_tick {
            return Err("no witness tick in progress".into());
        }
        let data = unsafe { input_bytes(bytes, size) }?;
        witness.block.push_record(data);
        Ok(())
    })
}

/// # Safety
/// `witness` is null or live and used by one thread at a time.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn elodin_witness_end_tick(witness: *mut ElodinWitness) -> c_int {
    ffi_status(ELODIN_MODEL_ERR_STEP, || {
        let witness = unsafe { witness.as_mut() }.ok_or("witness is null")?;
        if !witness.in_tick {
            return Err("no witness tick in progress".into());
        }
        witness.in_tick = false;
        let expected = witness.schema.records.len();
        if witness.block.ends.len() != expected {
            return Err(format!(
                "witness tick has {} records, expected {expected}",
                witness.block.ends.len()
            ));
        }
        let writer = witness
            .writer
            .as_mut()
            .ok_or("witness is already finished")?;
        witness.schema.digest_block(&mut witness.block);
        writer
            .tick(&witness.block, witness.raw)
            .map_err(|e| format!("cannot write witness tick: {e}"))?;
        witness.ticks = writer.ticks;
        Ok(())
    })
}

/// # Safety
/// `witness` is null or from `elodin_witness_open`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn elodin_witness_ticks(witness: *const ElodinWitness) -> u64 {
    unsafe { witness.as_ref() }.map_or(0, |w| w.ticks)
}

/// # Safety
/// `witness` is null or live; `failure` is null or NUL-terminated; when non-null, `root_hex`
/// points to `root_hex_capacity` writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn elodin_witness_finish(
    witness: *mut ElodinWitness,
    failure: *const c_char,
    root_hex: *mut c_char,
    root_hex_capacity: usize,
) -> c_int {
    ffi_status(ELODIN_MODEL_ERR_STATE, || {
        let witness = unsafe { witness.as_mut() }.ok_or("witness is null")?;
        if witness.in_tick {
            return Err("cannot finish witness while a tick is in progress".into());
        }
        if !root_hex.is_null() && root_hex_capacity < ROOT_HEX_CAPACITY {
            return Err(format!(
                "root buffer is {root_hex_capacity} bytes, need {ROOT_HEX_CAPACITY}"
            ));
        }
        let failure = (!failure.is_null()).then(|| {
            unsafe { CStr::from_ptr(failure) }
                .to_string_lossy()
                .into_owned()
        });
        let mut writer = witness.writer.take().ok_or("witness is already finished")?;
        let trailer = writer
            .finish(failure)
            .map_err(|e| format!("cannot finish witness: {e}"))?;
        witness.ticks = trailer.ticks;
        if !root_hex.is_null() {
            let root_bytes = trailer.root.as_bytes();
            unsafe {
                ptr::copy_nonoverlapping(root_bytes.as_ptr(), root_hex.cast(), root_bytes.len());
                *root_hex.add(root_bytes.len()) = 0;
            }
        }
        Ok(())
    })
}

/// # Safety
/// `witness` is null or from `elodin_witness_open` and has not been closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn elodin_witness_close(witness: *mut ElodinWitness) {
    if !witness.is_null() {
        drop(unsafe { Box::from_raw(witness) });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use elodin_witness::{BatchSchema, FieldSchema, Reader, RecordSchema, Tick};

    #[test]
    fn witness_c_abi_roundtrips_with_reader() {
        let schema = Schema {
            entities: vec![(1, "e1".into())],
            batches: vec![BatchSchema {
                name: "b".into(),
                fields: vec![FieldSchema {
                    name: "x".into(),
                    component: "x".into(),
                    dtype: "uint64".into(),
                    shape: vec![1],
                    row_bytes: 8,
                    access: "write".into(),
                    entities: vec![1],
                }],
            }],
            channels: Vec::new(),
            stages: vec!["after_systems".into()],
            records: vec![RecordSchema {
                stage: 0,
                kind: Kind::Field,
                name: "b.x".into(),
                batch: Some(0),
                index: 0,
                row_bytes: 8,
            }],
        };
        let schema_json = serde_json::to_string_pretty(&schema).unwrap();
        let path =
            std::env::temp_dir().join(format!("elodin_witness_test_{}.bin", std::process::id()));
        let path_c = CString::new(path.to_str().unwrap()).unwrap();

        unsafe {
            let handle = elodin_witness_open(
                path_c.as_ptr(),
                schema_json.as_ptr().cast(),
                schema_json.len(),
                ptr::null(),
                0,
                1,
            );
            assert!(!handle.is_null());
            assert_eq!(elodin_witness_stage_count(handle), 1);
            assert_eq!(
                CStr::from_ptr(elodin_witness_stage_name(handle, 0)),
                c"after_systems"
            );
            assert_eq!(elodin_witness_record_count(handle), 1);
            let mut rec = ElodinWitnessRecord {
                struct_size: size_of::<ElodinWitnessRecord>(),
                stage: 0,
                kind: 0,
                name: ptr::null(),
                batch: 0,
                index: 0,
                row_bytes: 0,
                hashed: 0,
            };
            assert_eq!(elodin_witness_record_info(handle, 0, &raw mut rec), 0);
            assert_eq!(rec.kind, ELODIN_WITNESS_KIND_FIELD);
            assert_eq!(rec.hashed, 1);

            let val: u64 = 42;
            assert_eq!(elodin_witness_begin_tick(handle, 0, 1000), 0);
            assert_eq!(
                elodin_witness_add_record(handle, (&raw const val).cast(), size_of::<u64>()),
                0
            );
            assert_eq!(elodin_witness_end_tick(handle), 0);
            assert_eq!(elodin_witness_ticks(handle), 1);

            let mut short = [0 as c_char; 64];
            assert_ne!(
                elodin_witness_finish(handle, ptr::null(), short.as_mut_ptr(), short.len()),
                0
            );
            let mut root = [0 as c_char; 65];
            assert_eq!(
                elodin_witness_finish(handle, ptr::null(), root.as_mut_ptr(), root.len()),
                0
            );
            elodin_witness_close(handle);

            let mut reader = Reader::open(&path).unwrap();
            let mut tick = Tick::default();
            assert!(reader.next(&mut tick).unwrap());
            assert_eq!(tick.block.tick, 0);
            assert_eq!(tick.block.timestamp, 1000);
            assert_eq!(tick.block.record(0), &val.to_le_bytes());
            assert!(!reader.next(&mut tick).unwrap());
            let trailer = reader.trailer.as_ref().unwrap();
            assert_eq!(trailer.ticks, 1);
            assert_eq!(
                trailer.root,
                CStr::from_ptr(root.as_ptr()).to_str().unwrap()
            );
        }
        let _ = std::fs::remove_file(&path);
    }
}
