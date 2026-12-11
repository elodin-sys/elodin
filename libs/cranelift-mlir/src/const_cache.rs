use std::sync::Arc;

use crate::ir::ElementType;

/// Constants larger than this many decoded bytes are interned into the
/// memory-mapped constant cache instead of living in the JIT arena.
pub const EXTERNAL_CONST_MIN_BYTES: usize = 1_000_000;

/// Prefix for externalized constant references inside cached StableHLO text:
/// `dense<"elodin-const:<64-hex-blake3>:<byte_len>">`.
pub const CACHED_CONST_PREFIX: &str = "elodin-const:";

const HEX_STREAM_CHUNK_BYTES: usize = 64 * 1024;

const HEX_LUT: [u8; 256] = {
    let mut table = [0xFFu8; 256];
    let mut i = 0usize;
    while i < 10 {
        table[(b'0' as usize) + i] = i as u8;
        i += 1;
    }
    let mut i = 0usize;
    while i < 6 {
        table[(b'a' as usize) + i] = (10 + i) as u8;
        table[(b'A' as usize) + i] = (10 + i) as u8;
        i += 1;
    }
    table
};

#[inline]
pub fn decode_hex_pair(hi: u8, lo: u8) -> Option<u8> {
    let h = HEX_LUT[hi as usize];
    let l = HEX_LUT[lo as usize];
    if (h | l) & 0xF0 != 0 {
        None
    } else {
        Some((h << 4) | l)
    }
}

pub fn decode_hex_into(hex: &[u8], out: &mut [u8]) -> Result<(), String> {
    if hex.len() != out.len() * 2 {
        return Err("hex input length mismatch".to_string());
    }
    for (pair, dst) in hex.as_chunks::<2>().0.iter().zip(out.iter_mut()) {
        *dst = decode_hex_pair(pair[0], pair[1])
            .ok_or_else(|| "invalid hex digit in dense constant".to_string())?;
    }
    Ok(())
}

pub fn is_valid_hash(hash: &str) -> bool {
    hash.len() == 64 && hash.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub fn parse_cached_ref(value: &str) -> Option<(&str, usize)> {
    let rest = value.strip_prefix(CACHED_CONST_PREFIX)?;
    let (hash, len_str) = rest.split_once(':')?;
    if !is_valid_hash(hash) {
        return None;
    }
    let byte_len = len_str.parse::<usize>().ok()?;
    (byte_len > 0).then_some((hash, byte_len))
}

#[cfg(not(target_family = "wasm"))]
mod native {
    use super::*;
    use std::{
        fs::{self, File, OpenOptions},
        io::{BufWriter, Write},
        path::{Path, PathBuf},
        sync::atomic::{AtomicU64, Ordering},
    };

    use memmap2::MmapRaw;

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    #[derive(Debug)]
    pub struct CachedConst {
        pub hash: String,
        pub symbol: String,
        pub byte_len: usize,
        pub path: PathBuf,
        map: MmapRaw,
    }

    impl CachedConst {
        pub fn ptr(&self) -> *const u8 {
            self.map.as_mut_ptr().cast_const()
        }

        pub fn as_bytes(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr(), self.byte_len) }
        }
    }

    pub fn intern_bytes(elem_type: ElementType, bytes: &[u8]) -> Result<Arc<CachedConst>, String> {
        intern_bytes_in(&cache_dir(), elem_type, bytes)
    }

    pub(crate) fn intern_bytes_in(
        dir: &Path,
        elem_type: ElementType,
        bytes: &[u8],
    ) -> Result<Arc<CachedConst>, String> {
        if !cfg!(target_endian = "little") {
            return Err("large constant cache requires a little-endian target".to_string());
        }

        let hash = super::hash_bytes(elem_type, bytes);
        fs::create_dir_all(dir).map_err(|e| format!("create constant cache dir {dir:?}: {e}"))?;
        let path = dir.join(format!("{hash}.bin"));

        if !entry_matches(&path, bytes.len()) {
            let _ = fs::remove_file(&path);
            write_atomic(&path, |w| w.write_all(bytes))?;
        }

        mmap_entry(hash, path, bytes.len())
    }

    /// Streams ASCII hex into BLAKE3 and (on a miss) directly to disk in 64 KB
    /// chunks so multi-hundred-MB constants never allocate a transient `Vec<u8>`.
    pub fn intern_hex(elem_type: ElementType, hex_data: &str) -> Result<Arc<CachedConst>, String> {
        intern_hex_in(&cache_dir(), elem_type, hex_data)
    }

    pub(crate) fn intern_hex_in(
        dir: &Path,
        elem_type: ElementType,
        hex_data: &str,
    ) -> Result<Arc<CachedConst>, String> {
        if !cfg!(target_endian = "little") {
            return Err("large constant cache requires a little-endian target".to_string());
        }
        let hex_bytes = hex_data.as_bytes();
        if !hex_bytes.len().is_multiple_of(2) {
            return Err("hex constant has odd length".to_string());
        }
        let byte_len = hex_bytes.len() / 2;

        let mut hasher = super::start_hasher(elem_type, byte_len);
        let mut chunk = [0u8; HEX_STREAM_CHUNK_BYTES];
        for src in hex_bytes.chunks(HEX_STREAM_CHUNK_BYTES * 2) {
            let out = &mut chunk[..src.len() / 2];
            super::decode_hex_into(src, out)?;
            hasher.update(out);
        }
        let hash = hasher.finalize().to_hex().to_string();

        fs::create_dir_all(dir).map_err(|e| format!("create constant cache dir {dir:?}: {e}"))?;
        let path = dir.join(format!("{hash}.bin"));

        if !entry_matches(&path, byte_len) {
            let _ = fs::remove_file(&path);
            write_atomic(&path, |w| {
                let mut writer = BufWriter::with_capacity(HEX_STREAM_CHUNK_BYTES, w);
                for src in hex_bytes.chunks(HEX_STREAM_CHUNK_BYTES * 2) {
                    let out = &mut chunk[..src.len() / 2];
                    super::decode_hex_into(src, out).map_err(std::io::Error::other)?;
                    writer.write_all(out)?;
                }
                writer.flush()
            })?;
        }

        mmap_entry(hash, path, byte_len)
    }

    pub fn open_cached(
        elem_type: ElementType,
        hash: &str,
        byte_len: usize,
    ) -> Result<Arc<CachedConst>, String> {
        open_cached_in(&cache_dir(), elem_type, hash, byte_len)
    }

    pub(crate) fn open_cached_in(
        dir: &Path,
        _elem_type: ElementType,
        hash: &str,
        byte_len: usize,
    ) -> Result<Arc<CachedConst>, String> {
        if !cfg!(target_endian = "little") {
            return Err("large constant cache requires a little-endian target".to_string());
        }
        if !super::is_valid_hash(hash) || byte_len == 0 {
            return Err(format!(
                "invalid cached constant reference: {hash}:{byte_len}"
            ));
        }
        let path = dir.join(format!("{hash}.bin"));
        if !entry_matches(&path, byte_len) {
            return Err(format!(
                "cached constant missing or size mismatch: {path:?} (expected {byte_len} bytes)"
            ));
        }
        mmap_entry(hash.to_string(), path, byte_len)
    }

    pub fn has_cached(hash: &str, byte_len: usize) -> bool {
        has_cached_in(&cache_dir(), hash, byte_len)
    }

    pub(crate) fn has_cached_in(dir: &Path, hash: &str, byte_len: usize) -> bool {
        if !super::is_valid_hash(hash) || byte_len == 0 {
            return false;
        }
        entry_matches(&dir.join(format!("{hash}.bin")), byte_len)
    }

    pub fn cache_dir() -> PathBuf {
        if let Ok(dir) = std::env::var("ELODIN_CACHE_DIR") {
            return PathBuf::from(dir);
        }
        let home = std::env::var("HOME")
            .or_else(|_| std::env::var("USERPROFILE"))
            .unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home).join(".cache/elodin/const-cache")
    }

    fn entry_matches(path: &Path, byte_len: usize) -> bool {
        fs::metadata(path)
            .map(|metadata| metadata.len() as usize == byte_len)
            .unwrap_or(false)
    }

    fn mmap_entry(
        hash: String,
        path: PathBuf,
        byte_len: usize,
    ) -> Result<Arc<CachedConst>, String> {
        let symbol = format!("__elodin_const_{hash}");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|e| format!("open cached constant {path:?}: {e}"))?;
        let map = MmapRaw::map_raw(&file).map_err(|e| format!("mmap {path:?}: {e}"))?;
        Ok(Arc::new(CachedConst {
            hash,
            symbol,
            byte_len,
            path,
            map,
        }))
    }

    fn write_atomic(
        path: &Path,
        write_body: impl FnOnce(&mut File) -> std::io::Result<()>,
    ) -> Result<(), String> {
        let parent = path
            .parent()
            .ok_or_else(|| format!("cached constant path has no parent: {path:?}"))?;
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = parent.join(format!(
            ".{}.{}.{}.tmp",
            path.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("constant"),
            std::process::id(),
            seq
        ));

        let write_result = (|| -> std::io::Result<()> {
            let mut file = File::create(&tmp)?;
            write_body(&mut file)?;
            file.sync_all()
        })();
        if let Err(err) = write_result {
            let _ = fs::remove_file(&tmp);
            return Err(format!("write temp constant {tmp:?}: {err}"));
        }

        match fs::hard_link(&tmp, path) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {}
            Err(err) => {
                let _ = fs::remove_file(&tmp);
                return Err(format!(
                    "publish cached constant {tmp:?} -> {path:?}: {err}"
                ));
            }
        }
        let _ = fs::remove_file(&tmp);
        Ok(())
    }
}

#[cfg(target_family = "wasm")]
mod wasm {
    use super::*;
    use std::path::PathBuf;

    #[derive(Debug)]
    pub struct CachedConst {
        pub hash: String,
        pub symbol: String,
        pub byte_len: usize,
        bytes: Vec<u8>,
    }

    impl CachedConst {
        pub fn ptr(&self) -> *const u8 {
            self.bytes.as_ptr()
        }

        pub fn as_bytes(&self) -> &[u8] {
            &self.bytes
        }
    }

    pub fn intern_bytes(elem_type: ElementType, bytes: &[u8]) -> Result<Arc<CachedConst>, String> {
        if !cfg!(target_endian = "little") {
            return Err("large constant cache requires a little-endian target".to_string());
        }
        let hash = super::hash_bytes(elem_type, bytes);
        Ok(Arc::new(CachedConst {
            symbol: format!("__elodin_const_{hash}"),
            hash,
            byte_len: bytes.len(),
            bytes: bytes.to_vec(),
        }))
    }

    pub fn intern_hex(elem_type: ElementType, hex_data: &str) -> Result<Arc<CachedConst>, String> {
        let hex_bytes = hex_data.as_bytes();
        if !hex_bytes.len().is_multiple_of(2) {
            return Err("hex constant has odd length".to_string());
        }
        let mut bytes = vec![0u8; hex_bytes.len() / 2];
        super::decode_hex_into(hex_bytes, &mut bytes)?;
        intern_bytes(elem_type, &bytes)
    }

    pub fn open_cached(
        _elem_type: ElementType,
        hash: &str,
        byte_len: usize,
    ) -> Result<Arc<CachedConst>, String> {
        Err(format!(
            "cached constant references are unsupported on wasm: {hash}:{byte_len}"
        ))
    }

    pub fn has_cached(_hash: &str, _byte_len: usize) -> bool {
        false
    }

    pub fn cache_dir() -> PathBuf {
        PathBuf::new()
    }
}

#[cfg(not(target_family = "wasm"))]
pub use native::{CachedConst, cache_dir, has_cached, intern_bytes, intern_hex, open_cached};
#[cfg(target_family = "wasm")]
pub use wasm::{CachedConst, cache_dir, has_cached, intern_bytes, intern_hex, open_cached};

fn start_hasher(elem_type: ElementType, byte_len: usize) -> blake3::Hasher {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"elodin-const-cache-v1");
    hasher.update(&[element_tag(elem_type)]);
    hasher.update(&(byte_len as u64).to_le_bytes());
    hasher
}

fn hash_bytes(elem_type: ElementType, bytes: &[u8]) -> String {
    let mut hasher = start_hasher(elem_type, bytes.len());
    hasher.update(bytes);
    hasher.finalize().to_hex().to_string()
}

fn element_tag(elem_type: ElementType) -> u8 {
    match elem_type {
        ElementType::F64 => 1,
        ElementType::F32 => 2,
        ElementType::I64 => 3,
        ElementType::I32 => 4,
        ElementType::I1 => 5,
        ElementType::UI32 => 6,
        ElementType::UI64 => 7,
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;

    #[test]
    fn intern_hex_matches_intern_bytes_and_open_cached() {
        let dir = std::env::temp_dir().join(format!(
            "elodin-const-cache-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();

        let payload: Vec<u8> = (0..131_072u32)
            .flat_map(|i| (i as f64 * 0.25).to_le_bytes())
            .collect();
        let mut hex = String::with_capacity(payload.len() * 2);
        for b in &payload {
            use std::fmt::Write;
            let _ = write!(&mut hex, "{b:02X}");
        }

        let from_hex = native::intern_hex_in(&dir, ElementType::F64, &hex).unwrap();
        let from_bytes = native::intern_bytes_in(&dir, ElementType::F64, &payload).unwrap();
        assert_eq!(from_hex.hash, from_bytes.hash);
        assert_eq!(from_hex.as_bytes(), payload.as_slice());
        assert!(native::has_cached_in(&dir, &from_hex.hash, payload.len()));

        let reopened =
            native::open_cached_in(&dir, ElementType::F64, &from_hex.hash, payload.len()).unwrap();
        assert_eq!(reopened.hash, from_hex.hash);
        assert_eq!(reopened.as_bytes(), payload.as_slice());

        assert!(!native::has_cached_in(
            &dir,
            &from_hex.hash,
            payload.len() + 8
        ));
        assert!(
            native::open_cached_in(&dir, ElementType::F64, &from_hex.hash, payload.len() + 8)
                .is_err()
        );
        std::fs::remove_file(&from_hex.path).unwrap();
        assert!(!native::has_cached_in(&dir, &from_hex.hash, payload.len()));
        assert!(
            native::open_cached_in(&dir, ElementType::F64, &from_hex.hash, payload.len()).is_err()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
