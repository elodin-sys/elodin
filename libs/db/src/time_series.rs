use std::{
    ops::Range,
    path::Path,
    sync::{
        Arc, RwLock,
        atomic::{AtomicU64, Ordering},
    },
};

use impeller::types::Timestamp;
use stellarator::sync::WaitQueue;
use tracing::warn;
use zerocopy::FromBytes;

use crate::watch::{WatchCursor, Watchers};
use crate::{Error, append_log::AppendLog};

#[derive(Clone)]
pub struct TimeSeries {
    name: Arc<RwLock<String>>,
    index: AppendLog<Timestamp>,
    data: AppendLog<u64>,
    data_waker: Arc<WaitQueue>,
    write_gen: Arc<AtomicU64>,
    watchers: Watchers,
}

impl TimeSeries {
    pub fn create(
        path: impl AsRef<Path>,
        name: String,
        start_timestamp: Timestamp,
        element_size: u64,
    ) -> Result<Self, Error> {
        let path = path.as_ref();
        std::fs::create_dir_all(path)?;
        let index = AppendLog::create(path.join("index"), start_timestamp)?;
        let data = AppendLog::create(path.join("data"), element_size)?;
        let data_waker = Arc::new(WaitQueue::new());
        let time_series = Self {
            name: Arc::new(RwLock::new(name)),
            index,
            data,
            data_waker: data_waker.clone(),
            write_gen: Arc::new(AtomicU64::new(0)),
            watchers: Watchers::default(),
        };
        Ok(time_series)
    }

    pub fn open(path: impl AsRef<Path>, name: String) -> Result<Self, Error> {
        Self::open_inner(path, name, false)
    }

    pub fn open_read_only(path: impl AsRef<Path>, name: String) -> Result<Self, Error> {
        Self::open_inner(path, name, true)
    }

    fn open_inner(path: impl AsRef<Path>, name: String, read_only: bool) -> Result<Self, Error> {
        let path = path.as_ref();
        let (index, data) = if read_only {
            (
                AppendLog::open_read_only(path.join("index"))?,
                AppendLog::open_read_only(path.join("data"))?,
            )
        } else {
            (
                AppendLog::open(path.join("index"))?,
                AppendLog::open(path.join("data"))?,
            )
        };
        let data_waker = Arc::new(WaitQueue::new());
        let time_series = Self {
            name: Arc::new(RwLock::new(name)),
            index,
            data,
            data_waker: data_waker.clone(),
            write_gen: Arc::new(AtomicU64::new(0)),
            watchers: Watchers::default(),
        };
        Ok(time_series)
    }

    pub fn start_timestamp(&self) -> Timestamp {
        let index_ts = *self.index.extra();
        match self.timestamps().first() {
            Some(first_ts) => index_ts.min(*first_ts),
            None => index_ts,
        }
    }

    /// Returns the raw `extra` value from the index AppendLog header.
    /// This is the start_timestamp set at creation time.
    pub fn index_extra(&self) -> &Timestamp {
        self.index.extra()
    }

    /// Overwrite the start_timestamp stored in the index file header.
    /// Used by the follower to match the source's start_timestamp exactly.
    pub fn set_start_timestamp(&self, ts: Timestamp) {
        self.index.set_extra(ts);
    }

    pub(crate) fn timestamps(&self) -> &[Timestamp] {
        <[Timestamp]>::ref_from_bytes(self.index.get(..).expect("couldn't get full range"))
            .expect("mmep unaligned")
    }

    pub fn element_size(&self) -> usize {
        *self.data.extra() as usize
    }

    pub fn get(&self, timestamp: Timestamp) -> Option<&[u8]> {
        let timestamps = self.timestamps();
        let index = timestamps.binary_search(&timestamp).ok()?;
        let element_size = self.element_size();
        let i = index * element_size;
        self.data.get(i..i + element_size)
    }

    #[cfg(feature = "grpc")]
    pub(crate) fn get_all(&self, timestamp: Timestamp) -> Option<&[u8]> {
        self.get_range(&(timestamp..timestamp))
            .map(|(_, data)| data)
    }

    pub fn get_nearest(&self, timestamp: Timestamp) -> Option<(Timestamp, &[u8])> {
        let timestamps = self.timestamps();
        let index = match timestamps.binary_search(&timestamp) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let element_size = self.element_size();
        let timestamp = timestamps.get(index)?;
        let i = index * element_size;
        let buf = self.data.get(i..i + element_size)?;
        Some((*timestamp, buf))
    }

    pub fn get_at_or_before(&self, timestamp: Timestamp) -> Option<(Timestamp, &[u8])> {
        let timestamps = self.timestamps();
        let index = timestamps.partition_point(|&candidate| candidate <= timestamp);
        let index = index.checked_sub(1)?;
        let element_size = self.element_size();
        let timestamp = *timestamps.get(index)?;
        let offset = index * element_size;
        Some((timestamp, self.data.get(offset..offset + element_size)?))
    }

    pub fn get_range(&self, range: &Range<Timestamp>) -> Option<(&[Timestamp], &[u8])> {
        let indices = self.range_indices(range)?;
        self.get_indices(indices)
    }

    #[cfg(feature = "grpc")]
    pub(crate) fn get_range_chunk(
        &self,
        range: &Range<Timestamp>,
        offset: usize,
        limit: usize,
    ) -> Option<(&[Timestamp], &[u8])> {
        let indices = self.range_indices(range)?;
        let start = indices.start.saturating_add(offset).min(indices.end);
        let end = start.saturating_add(limit).min(indices.end);
        if start >= end {
            return None;
        }
        self.get_indices(start..end)
    }

    fn range_indices(&self, range: &Range<Timestamp>) -> Option<Range<usize>> {
        let timestamps = self.timestamps();
        let start_index = timestamps.partition_point(|&t| t < range.start);
        let end_index = timestamps.partition_point(|&t| t <= range.end);
        if start_index >= end_index {
            return None;
        }
        Some(start_index..end_index)
    }

    fn get_indices(&self, indices: Range<usize>) -> Option<(&[Timestamp], &[u8])> {
        let timestamps = self.timestamps().get(indices.clone())?;
        let element_size = self.element_size();
        let data = self
            .data
            .get(indices.start * element_size..indices.end * element_size)?;
        Some((timestamps, data))
    }

    pub async fn wait(&self) {
        let _ = self.data_waker.wait().await;
    }

    pub fn waiter(&self) -> Arc<WaitQueue> {
        self.data_waker.clone()
    }

    /// Monotonic write generation, bumped on every append.
    pub(crate) fn cursor(&self) -> u64 {
        self.write_gen.load(Ordering::Acquire)
    }

    /// Waits for a sample appended after `seen` and returns the newest; bursts
    /// coalesce to it. Subscribes before checking `write_gen`, so an append made
    /// between two calls (for instance while sending the previous packet) is
    /// never missed.
    pub(crate) async fn next_latest(&self, seen: &mut u64) -> (&Timestamp, &[u8]) {
        loop {
            let _ = self.data_waker.wait_for(|| self.cursor() != *seen).await;
            // Read the cursor before reading `latest()` so an append landing
            // concurrently with `latest()` cannot be skipped.
            let generation = self.cursor();
            *seen = generation;
            if let Some(latest) = self.latest() {
                return latest;
            }
        }
    }

    pub fn latest(&self) -> Option<(&Timestamp, &[u8])> {
        if self.index.is_empty() {
            return None;
        }
        let index = self.index.len() as usize / size_of::<Timestamp>() - 1;
        let element_size = self.element_size();
        let i = index * element_size;
        let data = self.data.get(i..i + element_size)?;
        let timestamp = self.timestamps().get(index)?;
        Some((timestamp, data))
    }

    pub(crate) fn data(&self) -> &AppendLog<u64> {
        &self.data
    }

    pub(crate) fn index(&self) -> &AppendLog<Timestamp> {
        &self.index
    }

    pub fn sync_all(&self) -> Result<(), Error> {
        self.index.sync_all()?;
        self.data.sync_all()?;
        Ok(())
    }

    /// Update the human-readable name for this time series.
    ///
    /// This is used to provide better context in warning messages.
    pub fn set_name(&self, name: String) {
        if let Ok(mut guard) = self.name.write() {
            *guard = name;
        }
    }

    /// Marks `slot` of `cursor` on every append, until the cursor is dropped.
    pub fn watch(&self, cursor: &Arc<WatchCursor>, slot: usize) {
        self.watchers.add(cursor, slot);
    }

    pub fn push_buf(&self, timestamp: Timestamp, buf: &[u8]) -> Result<(), Error> {
        self.push_buf_from(None, timestamp, buf)
    }

    /// Appends like [`Self::push_buf`] without marking `writer`, the appender's own cursor.
    pub fn push_buf_from(
        &self,
        writer: Option<&WatchCursor>,
        timestamp: Timestamp,
        buf: &[u8],
    ) -> Result<(), Error> {
        let _span = tracing::trace_span!("push_buf").entered();
        let len = self.index.len() as usize;

        // check if timestamp is greater than the last timestamp
        // to ensure index is ordered
        if len > 0 {
            let last_timestamp = self
                .index
                .get(len - size_of::<i64>()..len)
                .expect("couldn't find last timestamp");
            let last_timestamp = Timestamp::from_le_bytes(
                last_timestamp
                    .try_into()
                    .expect("last_timestamp was wrong size"),
            );
            if last_timestamp > timestamp {
                let component_name = self.name.read().map(|g| g.clone()).unwrap_or_default();
                warn!(component = %component_name, ?last_timestamp, ?timestamp, "time travel");
                return Err(Error::TimeTravel);
            }
        }

        // write new data to head of data writer
        self.data.write(buf)?;

        // always write index last so we get consistent reads
        self.index.write(&timestamp.to_le_bytes())?;

        self.write_gen.fetch_add(1, Ordering::Release);
        self.watchers.mark(writer);
        self.data_waker.wake_all();
        Ok(())
    }

    /// Returns the number of samples currently stored.
    pub fn sample_count(&self) -> usize {
        self.index.len() as usize / size_of::<i64>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_at_or_before_respects_boundaries() {
        let dir = tempfile::tempdir().unwrap();
        let series = TimeSeries::create(dir.path(), "test".into(), Timestamp(0), 8).unwrap();
        assert!(series.get_at_or_before(Timestamp(10)).is_none());

        series.push_buf(Timestamp(20), &2u64.to_le_bytes()).unwrap();
        series.push_buf(Timestamp(40), &4u64.to_le_bytes()).unwrap();

        assert!(series.get_at_or_before(Timestamp(19)).is_none());
        for (query, expected_timestamp, expected_value) in [
            (20, 20, 2u64),
            (30, 20, 2u64),
            (40, 40, 4u64),
            (50, 40, 4u64),
        ] {
            let (timestamp, data) = series.get_at_or_before(Timestamp(query)).unwrap();
            assert_eq!(timestamp, Timestamp(expected_timestamp));
            assert_eq!(data, expected_value.to_le_bytes());
        }
    }
}
