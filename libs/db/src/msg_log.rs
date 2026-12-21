use std::{
    borrow::Cow,
    fs::File,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard},
};

use impeller::{buf::UmbraBuf, types::Timestamp};
use impeller_wkt::MsgMetadata;
use stellarator::sync::WaitQueue;
use zerocopy::{FromBytes, IntoBytes};

use crate::{Error, MetadataExt, append_log::AppendLog};

const DATA_LOG_SEGMENT_LIMIT: u64 = u32::MAX as u64;

pub(crate) type MsgCursor = ([u8; 16], usize);

#[derive(Clone)]
pub struct MsgLog {
    timestamps: AppendLog<()>,
    bufs: BufLog,
    waker: Arc<WaitQueue>,
    metadata: Option<MsgMetadata>,
    path: PathBuf,
    pub(crate) follow_generation: Arc<Mutex<[u8; 16]>>,
}

/// Holds the generation lock until an already-prepared truncation is applied.
pub(crate) struct PreparedTruncate<'a> {
    log: &'a MsgLog,
    _generation: MutexGuard<'a, [u8; 16]>,
}

impl PreparedTruncate<'_> {
    pub(crate) fn commit(self) {
        self.log.timestamps.truncate();
        self.log.bufs.truncate();
    }
}

impl MsgLog {
    pub fn create(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::create_with_segment_limit(path, DATA_LOG_SEGMENT_LIMIT)
    }

    pub(crate) fn create_with_segment_limit(
        path: impl AsRef<Path>,
        segment_limit: u64,
    ) -> Result<Self, Error> {
        let path = path.as_ref();
        std::fs::create_dir_all(path)?;
        let timestamps = AppendLog::create(path.join("timestamps"), ())?;
        let bufs = BufLog::create(path, segment_limit)?;
        let waker = Arc::new(WaitQueue::new());
        let time_series = Self {
            waker,
            timestamps,
            bufs,
            metadata: None,
            path: path.to_path_buf(),
            follow_generation: Arc::new(Mutex::new({
                let generation = fastrand::u128(..).to_le_bytes();
                crate::follow_identity::write(&path.join("follow_generation"), generation)?;
                generation
            })),
        };
        Ok(time_series)
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open_inner(path, false)
    }

    pub fn open_read_only(path: impl AsRef<Path>) -> Result<Self, Error> {
        Self::open_inner(path, true)
    }

    fn open_inner(path: impl AsRef<Path>, read_only: bool) -> Result<Self, Error> {
        let path = path.as_ref();
        let timestamps = if read_only {
            AppendLog::open_read_only(path.join("timestamps"))?
        } else {
            AppendLog::open(path.join("timestamps"))?
        };
        let bufs = BufLog::open(path, DATA_LOG_SEGMENT_LIMIT, read_only)?;
        let waker = Arc::new(WaitQueue::new());
        let metadata_path = path.join("metadata");
        let metadata = if metadata_path.exists() {
            Some(MsgMetadata::read(metadata_path)?)
        } else {
            None
        };
        let generation_path = path.join("follow_generation");
        let follow_generation = if read_only {
            crate::follow_identity::read(&generation_path)?.unwrap_or([0; 16])
        } else {
            crate::follow_identity::load_or_create(&generation_path)?
        };
        let time_series = Self {
            waker,
            timestamps,
            bufs,
            path: path.to_path_buf(),
            follow_generation: Arc::new(Mutex::new(follow_generation)),
            metadata,
        };
        Ok(time_series)
    }

    pub fn push(&self, timestamp: Timestamp, msg: &[u8]) -> Result<(), Error> {
        self.bufs.insert_msg(msg)?;
        self.timestamps.write(&timestamp.to_le_bytes())?;
        self.waker.wake_all();
        Ok(())
    }

    pub fn timestamps(&self) -> &[Timestamp] {
        <[Timestamp]>::ref_from_bytes(self.timestamps.get(..).expect("couldn't get full range"))
            .expect("mmep unaligned")
    }

    pub fn get(&self, timestamp: Timestamp) -> Option<Cow<'_, [u8]>> {
        let timestamps = self.timestamps();
        let i = timestamps.binary_search(&timestamp).ok()?;
        self.bufs.get_msg(i)
    }

    pub fn get_nearest(&self, timestamp: Timestamp) -> Option<(Timestamp, Cow<'_, [u8]>)> {
        let timestamps = self.timestamps();
        let i = match timestamps.binary_search(&timestamp) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let timestamp = timestamps.get(i)?;
        let buf = self.bufs.get_msg(i)?;
        Some((*timestamp, buf))
    }

    pub fn latest(&self) -> Option<(Timestamp, Cow<'_, [u8]>)> {
        let timestamps = self.timestamps();
        let i = timestamps.len().saturating_sub(1);
        let timestamp = timestamps.get(i)?;
        let buf = self.bufs.get_msg(i)?;
        Some((*timestamp, buf))
    }

    pub fn get_index(&self, index: usize) -> Option<(Timestamp, Cow<'_, [u8]>)> {
        let timestamp = self.timestamps().get(index)?;
        let buf = self.bufs.get_msg(index)?;
        Some((*timestamp, buf))
    }

    pub fn get_range(
        &self,
        range: &std::ops::Range<Timestamp>,
    ) -> impl Iterator<Item = (Timestamp, Cow<'_, [u8]>)> {
        let timestamps = self.timestamps();
        let start_index = match timestamps.binary_search(&range.start) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let end_index = match timestamps.binary_search(&range.end) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        (start_index..=end_index).flat_map(|i| {
            let timestamp = timestamps.get(i)?;
            let buf = self.bufs.get_msg(i)?;
            Some((*timestamp, buf))
        })
    }

    pub async fn wait(&self) {
        let _ = self.waker.wait().await;
    }

    pub fn waiter(&self) -> Arc<WaitQueue> {
        self.waker.clone()
    }

    /// Identifies the newest message: a push changes the length, a truncate the generation.
    pub(crate) fn cursor(&self) -> MsgCursor {
        let generation = self.follow_generation.lock().unwrap();
        (*generation, self.timestamps().len())
    }

    /// Waits for a message newer than `seen` and returns the newest; bursts coalesce to it.
    /// Subscribes before it checks, so a push made between two calls is never missed.
    pub(crate) async fn next_latest(&self, seen: &mut MsgCursor) -> (Timestamp, Cow<'_, [u8]>) {
        loop {
            let _ = self.waker.wait_for(|| self.cursor() != *seen).await;
            *seen = self.cursor();
            if let Some(msg) = seen.1.checked_sub(1).and_then(|i| self.get_index(i)) {
                return msg;
            }
        }
    }

    pub fn sync_all(&self) -> Result<(), Error> {
        self.timestamps.sync_all()?;
        self.bufs.sync_all()?;
        let metadata_path = self.path.join("metadata");
        if metadata_path.exists() {
            File::open(&metadata_path)?.sync_all()?;
        }
        File::open(&self.path)?.sync_all()?;
        Ok(())
    }

    /// Truncate the message log, clearing all messages while preserving metadata.
    ///
    /// Extra `data_log.N` segments are dropped so the next write starts at
    /// `data_log` again.
    pub fn truncate(&self) -> Result<(), Error> {
        self.prepare_truncate()?.commit();
        Ok(())
    }

    /// Complete fallible identity writes before any samples are removed.
    pub(crate) fn prepare_truncate(&self) -> Result<PreparedTruncate<'_>, Error> {
        let mut generation = self.follow_generation.lock().unwrap();
        let next = fastrand::u128(..).to_le_bytes();
        crate::follow_identity::write(&self.path.join("follow_generation"), next)?;
        *generation = next;
        Ok(PreparedTruncate {
            log: self,
            _generation: generation,
        })
    }

    pub fn set_metadata(&mut self, metadata: MsgMetadata) -> Result<(), Error> {
        let metadata = self.metadata.insert(metadata);
        let metadata_path = self.path.join("metadata");
        metadata.write(&metadata_path)?;
        Ok(())
    }

    pub fn metadata(&self) -> Option<&MsgMetadata> {
        self.metadata.as_ref()
    }
}

#[derive(Clone)]
struct BufLog {
    offsets: AppendLog<()>,
    data_logs: Arc<DataLogSegment>,
    path: Arc<PathBuf>,
    segment_limit: u64,
    write_lock: Arc<Mutex<()>>,
}

struct DataLogSegment {
    log: AppendLog<()>,
    next: Mutex<Option<Arc<DataLogSegment>>>,
}

impl DataLogSegment {
    fn new(log: AppendLog<()>) -> Self {
        Self {
            log,
            next: Mutex::new(None),
        }
    }
}

impl BufLog {
    fn create(path: &Path, segment_limit: u64) -> Result<Self, Error> {
        if segment_limit == 0 || segment_limit > DATA_LOG_SEGMENT_LIMIT {
            return Err(Error::MapOverflow);
        }
        Ok(Self {
            offsets: AppendLog::create(path.join("offsets"), ())?,
            data_logs: Arc::new(DataLogSegment::new(AppendLog::create(
                data_log_path(path, 0),
                (),
            )?)),
            path: Arc::new(path.to_path_buf()),
            segment_limit,
            write_lock: Arc::new(Mutex::new(())),
        })
    }

    fn open(path: &Path, segment_limit: u64, read_only: bool) -> Result<Self, Error> {
        let open_log = |segment: PathBuf| -> Result<AppendLog<()>, Error> {
            if read_only {
                AppendLog::open_read_only(segment)
            } else {
                AppendLog::open(segment)
            }
        };
        let data_logs = Arc::new(DataLogSegment::new(open_log(data_log_path(path, 0))?));
        let mut current = data_logs.clone();
        let mut index = 1u32;
        loop {
            let segment_path = data_log_path(path, index);
            if !segment_path.exists() {
                break;
            }
            let next = Arc::new(DataLogSegment::new(open_log(segment_path)?));
            *current.next.lock().unwrap() = Some(next.clone());
            current = next;
            index = index.checked_add(1).ok_or(Error::MapOverflow)?;
        }
        Ok(Self {
            offsets: open_log(path.join("offsets"))?,
            data_logs,
            path: Arc::new(path.to_path_buf()),
            segment_limit,
            write_lock: Arc::new(Mutex::new(())),
        })
    }

    pub fn bufs(&self) -> &[UmbraBuf] {
        <[UmbraBuf]>::ref_from_bytes(self.offsets.data()).expect("offsets buf invalid")
    }

    /// Clone each link so a concurrent `truncate` cannot drop a segment
    /// still being read. The mmap stays alive until this `Arc` is dropped.
    fn segment(&self, index: u32) -> Option<Arc<DataLogSegment>> {
        let mut segment = self.data_logs.clone();
        for _ in 0..index {
            let next = segment.next.lock().unwrap().clone()?;
            segment = next;
        }
        Some(segment)
    }

    fn last_segment(&self) -> (u32, Arc<DataLogSegment>) {
        let mut index = 0u32;
        let mut segment = self.data_logs.clone();
        loop {
            let next = segment.next.lock().unwrap().clone();
            let Some(next) = next else {
                return (index, segment);
            };
            index += 1;
            segment = next;
        }
    }

    fn sync_all(&self) -> Result<(), Error> {
        self.offsets.sync_all()?;
        let mut segment = Some(self.data_logs.clone());
        while let Some(current) = segment {
            current.log.sync_all()?;
            segment = current.next.lock().unwrap().clone();
        }
        Ok(())
    }

    fn truncate(&self) {
        let _guard = self.write_lock.lock().unwrap();
        self.offsets.truncate();
        self.data_logs.log.truncate();
        let mut current = self.data_logs.next.lock().unwrap().take();
        let mut index = 1u32;
        while let Some(segment) = current {
            current = segment.next.lock().unwrap().take();
            drop(segment);
            let _ = std::fs::remove_file(data_log_path(&self.path, index));
            index = index.saturating_add(1);
        }
    }

    pub fn get_msg(&self, index: usize) -> Option<Cow<'_, [u8]>> {
        let buf = self.bufs().get(index)?;
        match buf.len as usize {
            len @ ..=12 => {
                let inline = unsafe { &buf.data.inline[..len] };
                Some(Cow::Owned(inline.to_vec()))
            }
            len => {
                let segment_index = buf.segment_index()?;
                let offset = buf.offset()? as usize;
                let prefix = buf.prefix()?;
                self.long_payload(segment_index, offset, len, prefix)
                    .map(Cow::Owned)
            }
        }
    }

    fn long_payload(
        &self,
        segment_index: u32,
        offset: usize,
        len: usize,
        prefix: [u8; 4],
    ) -> Option<Vec<u8>> {
        let copy = |segment: &DataLogSegment, start: usize| {
            segment
                .log
                .get(start..start + len)
                .filter(|data| data.get(..4) == Some(&prefix[..]))
                .map(|data| data.to_vec())
        };
        if let Some(data) = self
            .segment(segment_index)
            .and_then(|segment| copy(&segment, offset))
        {
            return Some(data);
        }
        // Single-segment logs that stored the file offset in the middle word
        // (legacy `_index` slot) instead of the last word.
        if segment_index != 0 {
            self.segment(0)
                .and_then(|segment| copy(&segment, segment_index as usize))
        } else {
            None
        }
    }

    pub fn insert_msg(&self, msg: &[u8]) -> Result<(), Error> {
        let len = u32::try_from(msg.len()).map_err(|_| Error::MapOverflow)?;
        let buf = if len > 12 {
            let _guard = self.write_lock.lock().unwrap();
            if msg.len() as u64 > self.segment_limit {
                return Err(Error::MapOverflow);
            }
            let (mut segment_index, mut segment) = self.last_segment();
            if segment.log.len() + msg.len() as u64 > self.segment_limit {
                segment_index = segment_index.checked_add(1).ok_or(Error::MapOverflow)?;
                {
                    let mut next = segment.next.lock().unwrap();
                    if next.is_none() {
                        *next = Some(Arc::new(DataLogSegment::new(AppendLog::create(
                            data_log_path(&self.path, segment_index),
                            (),
                        )?)));
                    }
                }
                segment = self.segment(segment_index).ok_or(Error::BadMessage)?;
            }
            let prefix = msg[..4].try_into().expect("trivial cast failed");
            let offset = u32::try_from(segment.log.write(msg)?).map_err(|_| Error::MapOverflow)?;
            UmbraBuf::with_segment_offset(len, prefix, segment_index, offset)
        } else {
            let mut inline = [0u8; 12];
            inline[..msg.len()].copy_from_slice(msg);
            UmbraBuf::with_inline(len, inline)
        };
        self.offsets.write(buf.as_bytes())?;
        Ok(())
    }
}

fn data_log_path(path: &Path, segment_index: u32) -> PathBuf {
    if segment_index == 0 {
        path.join("data_log")
    } else {
        path.join(format!("data_log.{segment_index}"))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn failed_generation_write_does_not_truncate_messages() {
        let directory = tempfile::tempdir().unwrap();
        let log = super::MsgLog::create(directory.path()).unwrap();
        log.push(impeller::types::Timestamp(100), b"keep").unwrap();
        let generation = *log.follow_generation.lock().unwrap();
        std::fs::create_dir(directory.path().join("follow_generation.pending")).unwrap();
        assert!(log.truncate().is_err());
        assert_eq!(*log.follow_generation.lock().unwrap(), generation);
        assert_eq!(log.get_index(0).unwrap().1.as_ref(), b"keep");
    }

    #[test]
    fn replication_generation_survives_reopen_and_changes_on_truncate() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("log");
        let log = super::MsgLog::create(&path).unwrap();
        let first = *log.follow_generation.lock().unwrap();
        log.push(impeller::types::Timestamp(100), b"same").unwrap();
        log.sync_all().unwrap();
        drop(log);
        let log = super::MsgLog::open(&path).unwrap();
        assert_eq!(*log.follow_generation.lock().unwrap(), first);
        log.truncate().unwrap();
        let next = *log.follow_generation.lock().unwrap();
        assert_ne!(next, first);
        log.push(impeller::types::Timestamp(100), b"same").unwrap();
        log.sync_all().unwrap();
        drop(log);
        assert_eq!(
            *super::MsgLog::open(&path)
                .unwrap()
                .follow_generation
                .lock()
                .unwrap(),
            next
        );
    }
    use super::*;
    use std::sync::Arc;
    use tempfile::TempDir;

    #[test]
    fn rotates_and_reopens_segmented_payloads() {
        let temp = TempDir::new().unwrap();
        let payloads = [[1u8; 20], [2u8; 20], [3u8; 20]];
        let log = MsgLog::create_with_segment_limit(temp.path(), 32).unwrap();

        for (index, payload) in payloads.iter().enumerate() {
            log.push(Timestamp(index as i64), payload).unwrap();
        }

        assert!(temp.path().join("data_log.1").exists());
        assert!(temp.path().join("data_log.2").exists());
        for (index, payload) in payloads.iter().enumerate() {
            assert_eq!(log.get_index(index).unwrap().1.as_ref(), payload);
        }

        drop(log);
        let reopened = MsgLog::open(temp.path()).unwrap();
        for (index, payload) in payloads.iter().enumerate() {
            assert_eq!(reopened.get_index(index).unwrap().1.as_ref(), payload);
        }
    }

    #[test]
    fn truncate_clears_every_segment() {
        let temp = TempDir::new().unwrap();
        let log = MsgLog::create_with_segment_limit(temp.path(), 32).unwrap();
        log.push(Timestamp(1), &[1u8; 20]).unwrap();
        log.push(Timestamp(2), &[2u8; 20]).unwrap();
        assert!(temp.path().join("data_log.1").exists());

        log.truncate().unwrap();
        assert!(log.timestamps().is_empty());
        assert!(!temp.path().join("data_log.1").exists());
        log.push(Timestamp(3), &[3u8; 20]).unwrap();
        assert_eq!(log.get_index(0).unwrap().0, Timestamp(3));
        assert_eq!(log.get_index(0).unwrap().1.as_ref(), &[3u8; 20]);
        assert!(!temp.path().join("data_log.1").exists());

        drop(log);
        let reopened = MsgLog::open(temp.path()).unwrap();
        assert_eq!(reopened.get_index(0).unwrap().0, Timestamp(3));
        assert_eq!(reopened.get_index(0).unwrap().1.as_ref(), &[3u8; 20]);
        assert!(!temp.path().join("data_log.1").exists());
    }

    async fn next_or_timeout(log: &MsgLog, seen: &mut MsgCursor) -> Option<Timestamp> {
        futures_lite::future::race(async { Some(log.next_latest(seen).await.0) }, async {
            stellarator::sleep(std::time::Duration::from_millis(50)).await;
            None
        })
        .await
    }

    #[stellarator::test]
    async fn next_latest_sees_pushes_between_calls_once() {
        let temp = TempDir::new().unwrap();
        let log = MsgLog::create(temp.path()).unwrap();
        log.push(Timestamp(1), b"old").unwrap();
        let mut seen = log.cursor();
        assert_eq!(next_or_timeout(&log, &mut seen).await, None);

        log.push(Timestamp(2), b"a").unwrap();
        assert_eq!(next_or_timeout(&log, &mut seen).await, Some(Timestamp(2)));
        assert_eq!(next_or_timeout(&log, &mut seen).await, None);

        for timestamp in 3..=12 {
            log.push(Timestamp(timestamp), b"burst").unwrap();
        }
        assert_eq!(next_or_timeout(&log, &mut seen).await, Some(Timestamp(12)));
        assert_eq!(next_or_timeout(&log, &mut seen).await, None);
    }

    #[stellarator::test]
    async fn next_latest_sees_a_truncate_that_refills_to_the_same_length() {
        let temp = TempDir::new().unwrap();
        let log = MsgLog::create(temp.path()).unwrap();
        log.push(Timestamp(1), b"before").unwrap();
        let mut seen = log.cursor();
        log.truncate().unwrap();
        log.push(Timestamp(5), b"after").unwrap();
        assert_eq!(next_or_timeout(&log, &mut seen).await, Some(Timestamp(5)));
    }

    #[test]
    fn get_survives_concurrent_truncate() {
        let temp = TempDir::new().unwrap();
        let log = MsgLog::create_with_segment_limit(temp.path(), 32).unwrap();
        for index in 0..8 {
            log.push(Timestamp(index), &[index as u8; 20]).unwrap();
        }
        assert!(temp.path().join("data_log.1").exists());

        let log = Arc::new(log);
        let reader = {
            let log = log.clone();
            std::thread::spawn(move || {
                for _ in 0..8_000 {
                    let _ = log.get_index(0);
                    let _ = log.get_index(7);
                    let _ = log.latest();
                    let _ = log.get_range(&(Timestamp(0)..Timestamp(100))).count();
                }
            })
        };
        std::thread::yield_now();
        log.truncate().unwrap();
        reader.join().unwrap();
        assert!(log.timestamps().is_empty());
        assert!(!temp.path().join("data_log.1").exists());
    }
}
