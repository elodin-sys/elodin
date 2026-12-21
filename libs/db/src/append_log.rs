use memmap2::MmapRaw;
use zerocopy::{Immutable, IntoBytes};

use crate::Error;
use std::{
    fs::{File, OpenOptions},
    io::{Seek, SeekFrom, Write as _},
    marker::PhantomData,
    mem::size_of,
    path::{Path, PathBuf},
    slice::{self, SliceIndex},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

/// [`AppendLog`] is a memory-mapped append-only time-series data file.
/// It works by mapping a large amount of memory ~8g to a sparse file. The file contains a
/// a `Header`, a series of committed data, and finally the uncommitted `head` data.
///
/// ```ignore
/// | Header | Committed Data | Head |
/// ```
///
/// When a `AppendLog` is created or opened you get access to both a [`TimeSeries`] and an associated [`TimeSeriesWriter`]. [`TimeSeries`] is a read only view into the time series,
/// giving you access to only the committed data. [`AppendLogWriter`] provides write access to the `head` of the [`TimeSeries`] with [`TimeSeriesWriter::write_head`].
pub struct AppendLog<E> {
    map: Arc<memmap2::MmapRaw>,
    header_extra: PhantomData<E>,
    write_lock: Arc<Mutex<()>>,
    path: Arc<PathBuf>,
    read_only: bool,
}

impl<E> Clone for AppendLog<E> {
    fn clone(&self) -> Self {
        Self {
            map: self.map.clone(),
            header_extra: PhantomData,
            write_lock: self.write_lock.clone(),
            path: self.path.clone(),
            read_only: self.read_only,
        }
    }
}

#[repr(C)]
struct Header<E> {
    pub committed_len: AtomicU64,
    pub head_len: AtomicU64,
    pub extra: E,
}

impl<E: IntoBytes + Immutable> AppendLog<E> {
    pub fn create(path: impl AsRef<Path>, extra: E) -> Result<Self, Error> {
        const FILE_SIZE: u64 = 1024 * 1024 * 1024 * 8; // 8gb
        let path = path.as_ref();
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .read(true)
            .open(path)?;
        file.seek(SeekFrom::Start(FILE_SIZE))?;
        file.write_all(&[0])?;
        let map = Arc::new(memmap2::MmapRaw::map_raw(&file)?);
        #[cfg(unix)]
        map.advise(memmap2::Advice::Random)?;
        let map = Self {
            map,
            header_extra: PhantomData,
            write_lock: Arc::new(Mutex::new(())),
            path: Arc::new(path.to_path_buf()),
            read_only: false,
        };
        unsafe {
            let map = map.map.as_mut_ptr().add(size_of::<AtomicU64>() * 2);
            let extra_buf = std::slice::from_raw_parts_mut(map, size_of::<E>());
            extra_buf.copy_from_slice(extra.as_bytes());
        }
        map.committed_len()
            .store(size_of::<Header<E>>() as u64, Ordering::SeqCst);
        map.head_len().store(0, Ordering::SeqCst);
        Ok(map)
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open_inner(path, false)
    }

    /// Map an existing append log `PROT_READ`. Writes return [`Error::ReadOnly`]
    /// instead of faulting on the read-only mapping.
    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open_inner(path, true)
    }

    fn open_inner(path: impl AsRef<Path>, read_only: bool) -> Result<Self, Error> {
        let path = path.as_ref();
        let file = if read_only {
            OpenOptions::new().read(true).open(path)?
        } else {
            OpenOptions::new().write(true).read(true).open(path)?
        };
        let map = if read_only {
            memmap2::MmapOptions::new().map_raw_read_only(&file)?
        } else {
            memmap2::MmapRaw::map_raw(&file)?
        };
        Ok(Self {
            map: Arc::new(map),
            header_extra: PhantomData,
            write_lock: Arc::new(Mutex::new(())),
            path: Arc::new(path.to_path_buf()),
            read_only,
        })
    }

    /// Returns a slice of data offset into the committed data region of the [`AppendLog`]
    pub fn get(&self, range: impl SliceIndex<[u8], Output = [u8]>) -> Option<&'_ [u8]> {
        self.data().get(range)
    }

    fn header(&self) -> &Header<E> {
        let ptr = self.map.as_mut_ptr();
        unsafe { &*(ptr as *const Header<E>) }
    }

    /// Returns a reference to the [`AppendLog`]'s committed_len
    ///
    /// Since this is an `AtomicU64` we can use `committed_len` to push the committed length forward
    ///
    /// NOTE: `committed_len` represents the region including the header. So even when zero data is in the time-series
    /// `committed_len` will be `HEADER_SIZE`
    fn committed_len(&self) -> &AtomicU64 {
        &self.header().committed_len
    }

    /// Returns a reference to the [`AppendLog`]'s head length. This is the length of the current "head" of the writer -- aka the data waiting to be committed.
    fn head_len(&self) -> &AtomicU64 {
        &self.header().head_len
    }

    /// The extra data stored in the header
    pub fn extra(&self) -> &E {
        &self.header().extra
    }

    /// Overwrite the extra data in the header.
    /// This is used by the follower to match the source's start_timestamp.
    pub fn set_extra(&self, extra: E) {
        if self.read_only {
            return;
        }
        unsafe {
            let ptr = self.map.as_mut_ptr().add(size_of::<AtomicU64>() * 2);
            let extra_buf = std::slice::from_raw_parts_mut(ptr, size_of::<E>());
            extra_buf.copy_from_slice(extra.as_bytes());
        }
    }

    /// The current committed length, excluding the `HEADER_SIZE`
    pub fn len(&self) -> u64 {
        self.committed_len().load(Ordering::Acquire) - size_of::<Header<E>>() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn data(&self) -> &[u8] {
        let slice: &[u8] = unsafe { slice::from_raw_parts(self.map.as_mut_ptr(), self.map.len()) };
        let end = self.committed_len().load(Ordering::Acquire) as usize;
        &slice[size_of::<Header<E>>()..end]
    }

    pub(crate) fn raw_mmap(&self) -> &Arc<MmapRaw> {
        &self.map
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn sync_all(&self) -> Result<(), Error> {
        self.map.flush()?;
        let file = File::open(&*self.path)?;
        file.sync_all()?;
        if let Some(parent) = self.path.parent() {
            let dir = File::open(parent)?;
            dir.sync_all()?;
        }
        Ok(())
    }

    pub fn write(&self, buf: &[u8]) -> Result<usize, Error> {
        if self.read_only {
            return Err(Error::ReadOnly);
        }
        let guard = self.write_lock.lock().unwrap();
        let slice: &mut [u8] =
            unsafe { slice::from_raw_parts_mut(self.map.as_mut_ptr(), self.map.len()) };

        let end = self.committed_len().load(Ordering::Acquire) as usize;
        let head_end = end.checked_add(buf.len()).ok_or(Error::MapOverflow)?;
        if head_end > slice.len() {
            return Err(Error::MapOverflow);
        }
        let slice = slice.get_mut(end..head_end).ok_or(Error::MapOverflow)?;
        slice.copy_from_slice(buf);

        self.committed_len()
            .store(head_end as u64, Ordering::Release);
        drop(guard);
        Ok(end - size_of::<Header<E>>())
    }

    /// Truncate the append log, clearing all data while preserving the header.
    ///
    /// This resets the committed_len back to just the header size, effectively
    /// removing all stored data without deallocating the memory-mapped file.
    pub fn truncate(&self) {
        if self.read_only {
            return;
        }
        let _guard = self.write_lock.lock().unwrap();
        self.committed_len()
            .store(size_of::<Header<E>>() as u64, Ordering::SeqCst);
    }
}
