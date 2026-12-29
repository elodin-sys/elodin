use bevy::{
    app::Plugin,
    ecs::{
        hierarchy::ChildOf,
        system::{EntityCommands, SystemId},
    },
    prelude::{Command, In, InRef, IntoSystem, Message, Mut, Single, System, With},
};
use bevy::{ecs::system::SystemParam, platform::hash::FixedHasher, prelude::World};
use bevy::{
    ecs::system::SystemState,
    prelude::{
        Commands, Component, Deref, DerefMut, Entity, Name, Query, Res, ResMut, Resource, debug,
    },
};
use impeller::types::IntoLenPacket;
use impeller::types::RequestId;
use impeller::{
    com_de::Decomponentize,
    registry::HashMapRegistry,
    types::{OwnedPacket, PacketId, Request},
};
use impeller::{
    schema::Schema,
    types::{ComponentId, ComponentView, LenPacket, Msg, Timestamp},
};
use impeller_wkt::{
    ComponentMetadata, CurrentTimestamp, DbConfig, DumpMetadata, DumpMetadataResp, DumpSchema,
    DumpSchemaResp, EarliestTimestamp, ErrorResponse, GetDbSettings, GetEarliestTimestamp,
    GetTimeSeries, IsRecording, LastUpdated, NewConnection, SetStreamFilter, Stream,
    StreamBehavior, StreamId, StreamTimestamp, SubscribeLastUpdated, VTableMsg, WorldPos,
};
use serde::de::DeserializeOwned;
use std::{
    collections::{BTreeMap, BTreeSet, HashMap, VecDeque},
    convert::Infallible,
    hash::BuildHasher,
    marker::PhantomData,
    ops::Bound,
    time::Duration,
};
use stellarator_buf::Slice;
use web_time::Instant;

pub use impeller_bbq::PacketGrantR;
pub use impeller_wkt::ComponentValue;
pub use impeller_wkt::ElementValueMut;
pub use impeller_wkt::{ComponentPart, ComponentPath};

pub use address;
pub use url;
pub mod interpolation;
pub mod playback;
pub mod prefetch;
pub mod replay;
pub use playback::{PlaybackCacheLimits, block_start};
pub use prefetch::{
    HoldAnchorDecision, PrefetchKey, PrefetchRequestState, VISIBLE_PREFETCH_LIMIT,
    VisiblePageOutcome, VisiblePrefetchState, apply_hold_anchor_payload,
    apply_visible_prefetch_payload, hold_anchor_decision, prefetch_visible_window,
};

#[derive(Resource, Default)]
pub struct ReplayCachePolicy {
    pub enabled: bool,
}
pub mod channels;
pub use channels::{
    ConnectionAddr, ConnectionStatus, DbEndpoint, HostOrUrl, HostOrUrlError, MsgPacketRx,
    MsgPacketTx, PacketRx, PacketTx, QUEUE_LEN, ThreadConnectionStatus,
};

#[cfg(feature = "tcp")]
mod tcp;
#[cfg(feature = "tcp")]
pub use tcp::*;

#[cfg(target_family = "wasm")]
mod ws;
#[cfg(target_family = "wasm")]
pub use ws::*;

#[derive(Debug, Message)]
pub enum DbMessage {
    UpdateConfig,
}

/// Per-component time-series cache. Stores raw component values keyed by
/// timestamp so the Editor can display data at any `CurrentTimestamp` without
/// a DB round-trip.
///
/// Populated by allowlisted backfill + live table stream for **subscribed**
/// components only ([`SeriesFetchPriority`]). Unsubscribed IDs are not stored.
/// Plots project visible windows from this store into GPU LineTrees.
#[derive(Resource, Default)]
pub struct TelemetryCache {
    resident_bytes: usize,
    /// `None` is no byte budget. `Some(0)` admits nothing.
    byte_limit: Option<usize>,
    pivot: Timestamp,
    /// Block a sparse sample is kept for, and that sample's timestamp.
    predecessors: HashMap<ComponentId, BTreeMap<i64, Timestamp>>,
    /// Exact query timestamps confirmed by predecessor replies, keyed by retention block.
    predecessor_confirmations: HashMap<ComponentId, BTreeMap<i64, Timestamp>>,
    /// Bytes charged to each one-second block. A predecessor is charged to its closest claim.
    block_bytes: HashMap<ComponentId, BTreeMap<i64, usize>>,
    components: HashMap<ComponentId, BTreeMap<Timestamp, ComponentValue>>,
    /// Merged half-open coverage intervals `[start, end)` per component (micros).
    coverage: HashMap<ComponentId, Vec<(i64, i64)>>,
    /// Intervals certified to hold every DB-recorded sample (never extended into
    /// future time by empty/short prefetch tails), used for sample adjacency.
    recorded_coverage: HashMap<ComponentId, Vec<(i64, i64)>>,
    /// Per component, bumped by every change a live consumer appending at the
    /// tip has not seen: backfill, live samples older than the newest, removal.
    revisions: HashMap<ComponentId, SeriesRevisions>,
    /// Bumped by [`Self::reset`], so revisions taken before it never match.
    epoch: u64,
    generation: u64,
}

/// A component's series state as of a [`TelemetryCache::revision`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SeriesRevision {
    epoch: u64,
    revision: u64,
}

/// Recent revisions keep the oldest timestamp they changed.
const SERIES_REVISION_LOG_LEN: usize = 256;

#[derive(Default)]
struct SeriesRevisions {
    current: u64,
    changes: VecDeque<(u64, Timestamp)>,
}

/// Alias used by the telemetry-cache / SeriesStore work.
pub type SeriesStore = TelemetryCache;

/// Progressive backfill progress — playback never waits on `complete`.
#[derive(Resource, Default, Debug, Clone)]
pub struct SeriesStoreLoadState {
    pub components_started: usize,
    pub components_complete: usize,
    pub samples_loaded: u64,
    pub complete: bool,
}

fn floor_pow2(value: usize) -> usize {
    if value == 0 {
        return 0;
    }
    1usize << (usize::BITS - 1 - value.leading_zeros())
}

impl TelemetryCache {
    /// Drops every sample and series.
    pub fn reset(&mut self) {
        *self = Self {
            epoch: self.epoch + 1,
            ..Default::default()
        };
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn total_sample_count(&self) -> u64 {
        self.components.values().map(|s| s.len() as u64).sum()
    }

    /// A historical (backfill) sample: it changes the component's revision.
    pub fn insert(&mut self, component_id: ComponentId, ts: Timestamp, value: ComponentValue) {
        if self.insert_value(component_id, ts, value) {
            self.bump_revision(component_id, ts);
        }
    }

    /// Insert a batch of historical samples for one component, recording a single
    /// revision entry at the oldest newly-inserted timestamp so large pages do not
    /// overflow the revision log. Stops on the first `Err` after recording any
    /// samples already inserted.
    pub fn try_insert_batch<E>(
        &mut self,
        component_id: ComponentId,
        samples: impl IntoIterator<Item = Result<(Timestamp, ComponentValue), E>>,
    ) -> Result<usize, E> {
        let mut oldest_inserted: Option<Timestamp> = None;
        let mut inserted = 0usize;
        let mut error = None;
        for sample in samples {
            match sample {
                Ok((ts, value)) => {
                    if self.insert_value(component_id, ts, value) {
                        oldest_inserted = Some(oldest_inserted.map_or(ts, |prev| prev.min(ts)));
                        inserted += 1;
                    }
                }
                Err(err) => {
                    error = Some(err);
                    break;
                }
            }
        }
        if let Some(oldest) = oldest_inserted {
            self.bump_revision(component_id, oldest);
        }
        match error {
            Some(err) => Err(err),
            None => Ok(inserted),
        }
    }

    /// Insert a batch of historical samples for one component with a single
    /// revision entry at the oldest newly-inserted timestamp.
    pub fn insert_batch(
        &mut self,
        component_id: ComponentId,
        samples: impl IntoIterator<Item = (Timestamp, ComponentValue)>,
    ) -> usize {
        let Ok(inserted) =
            self.try_insert_batch::<Infallible>(component_id, samples.into_iter().map(Ok));
        inserted
    }

    /// A live sample: only one at or behind the series' newest changes the revision.
    /// At the newest it replaces: a first tick shares the initial state's timestamp.
    pub fn insert_live(&mut self, component_id: ComponentId, ts: Timestamp, value: ComponentValue) {
        let newest = self
            .components
            .get_mut(&component_id)
            .and_then(|series| series.last_entry());
        let behind_tip = newest.as_ref().is_some_and(|newest| ts < *newest.key());
        if let Some(mut newest) = newest.filter(|newest| ts == *newest.key()) {
            if newest.get().as_bytes() != value.as_bytes() {
                newest.insert(value);
                self.generation = self.generation.wrapping_add(1);
                self.bump_revision(component_id, ts);
            }
            return;
        }
        if self.insert_value(component_id, ts, value) {
            // Live delivery is latest-only and can skip intermediate samples;
            // revoke recorded adjacency across the interval around a new live insert.
            if let Some(series) = self.components.get(&component_id) {
                let clear_start = series
                    .range(..ts)
                    .next_back()
                    .map_or(i64::MIN, |(&prev, _)| prev.0.saturating_add(1));
                let clear_end = series
                    .range((Bound::Excluded(ts), Bound::Unbounded))
                    .next()
                    .map_or(i64::MAX, |(&next, _)| next.0);
                subtract_coverage(
                    &mut self.recorded_coverage,
                    component_id,
                    clear_start,
                    clear_end,
                );
            }
            if behind_tip {
                self.bump_revision(component_id, ts);
            }
        }
    }

    fn insert_value(
        &mut self,
        component_id: ComponentId,
        ts: Timestamp,
        value: ComponentValue,
    ) -> bool {
        let bytes = Self::value_bytes(&value);
        if self
            .components
            .get(&component_id)
            .is_some_and(|series| series.contains_key(&ts))
        {
            return false;
        }
        if self.byte_limit.is_some() && !self.admit_block(block_start(ts.0), bytes) {
            return false;
        }
        let series = self.components.entry(component_id).or_default();
        // Keep the first value seen for a timestamp, except a live rewrite of the
        // newest. In mixed backfill+live streaming, the same timestamp can be
        // replayed; replacing it can make rendered poses jump between two states
        // for the same tick.
        let inserted = if let std::collections::btree_map::Entry::Vacant(entry) = series.entry(ts) {
            entry.insert(value);
            self.resident_bytes = self.resident_bytes.saturating_add(bytes);
            self.generation = self.generation.wrapping_add(1);
            true
        } else {
            false
        };
        if inserted {
            self.add_block_bytes(component_id, block_start(ts.0), bytes);
        }
        inserted
    }

    fn value_bytes(value: &ComponentValue) -> usize {
        value.as_view().as_bytes().len().saturating_add(8)
    }

    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    pub fn playback_pivot(&self) -> Timestamp {
        self.pivot
    }

    pub fn set_playback_budget(&mut self, bytes: usize, pivot: Timestamp) {
        self.byte_limit = Some(bytes);
        if self.pivot == pivot {
            return;
        }
        let old_pivot = self.pivot;
        self.pivot = pivot;
        self.rebucket_predecessors(old_pivot);
    }

    /// Largest page that fits beside samples `block` cannot evict.
    ///
    /// `max_limit` of `None` is no page-count cap. `Some(0)` is a cap of zero.
    /// Returns `None` when one sample cannot fit, or when the cache and `max_limit` are both uncapped.
    pub fn fitting_page_limit(
        &self,
        sample_bytes: usize,
        max_limit: Option<usize>,
        block: i64,
    ) -> Option<usize> {
        let Some(budget) = self.byte_limit else {
            return max_limit;
        };
        if sample_bytes == 0 {
            return max_limit;
        }
        if sample_bytes > budget {
            return None;
        }
        let available = budget.saturating_sub(self.retained_bytes(block));
        if sample_bytes > available {
            return None;
        }
        let fit = available / sample_bytes;
        let fit = max_limit.map_or(fit, |limit| fit.min(limit));
        Some(floor_pow2(fit))
    }

    /// Bytes in blocks at least as close to the pivot as `start`. Admission will not evict them.
    fn retained_bytes(&self, start: i64) -> usize {
        let wanted = start.abs_diff(self.pivot.0);
        self.block_bytes
            .values()
            .flat_map(|blocks| blocks.iter())
            .filter(|(block, _)| block.abs_diff(self.pivot.0) <= wanted)
            .fold(0, |sum, (_, bytes)| sum.saturating_add(*bytes))
    }

    fn add_block_bytes(&mut self, id: ComponentId, block: i64, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let total = self
            .block_bytes
            .entry(id)
            .or_default()
            .entry(block)
            .or_default();
        *total = total.saturating_add(bytes);
    }

    fn sub_block_bytes(&mut self, id: ComponentId, block: i64, bytes: usize) {
        let Some(blocks) = self.block_bytes.get_mut(&id) else {
            return;
        };
        let Some(total) = blocks.get_mut(&block) else {
            return;
        };
        *total = total.saturating_sub(bytes);
        if *total == 0 {
            blocks.remove(&block);
        }
        if blocks.is_empty() {
            self.block_bytes.remove(&id);
        }
    }

    fn relocate_block_bytes(&mut self, id: ComponentId, from: i64, to: i64, bytes: usize) {
        if bytes == 0 || from == to {
            return;
        }
        self.sub_block_bytes(id, from, bytes);
        self.add_block_bytes(id, to, bytes);
    }

    /// Closest block that claims `time`, or the sample's own block when nothing does.
    fn accounting_block(&self, id: ComponentId, time: Timestamp) -> i64 {
        self.predecessors
            .get(&id)
            .and_then(|claims| {
                claims
                    .iter()
                    .filter(|(_, claimed)| **claimed == time)
                    .map(|(block, _)| *block)
                    .min_by_key(|block| block.abs_diff(self.pivot.0))
            })
            .unwrap_or_else(|| block_start(time.0))
    }

    fn closest_claim(
        claims: &BTreeMap<i64, Timestamp>,
        time: Timestamp,
        pivot: i64,
    ) -> Option<i64> {
        claims
            .iter()
            .filter(|(_, claimed)| **claimed == time)
            .map(|(block, _)| *block)
            .min_by_key(|block| block.abs_diff(pivot))
    }

    fn rebucket_predecessors(&mut self, old_pivot: Timestamp) {
        let mut moves = Vec::new();
        for (&id, claims) in &self.predecessors {
            let mut seen = Vec::new();
            for &time in claims.values() {
                if seen.contains(&time) {
                    continue;
                }
                seen.push(time);
                let Some(from) = Self::closest_claim(claims, time, old_pivot.0) else {
                    continue;
                };
                let Some(to) = Self::closest_claim(claims, time, self.pivot.0) else {
                    continue;
                };
                if from == to {
                    continue;
                }
                let Some(bytes) = self
                    .components
                    .get(&id)
                    .and_then(|series| series.get(&time))
                    .map(Self::value_bytes)
                else {
                    continue;
                };
                moves.push((id, from, to, bytes));
            }
        }
        for (id, from, to, bytes) in moves {
            self.relocate_block_bytes(id, from, to, bytes);
        }
    }

    /// Admission only evicts blocks strictly farther away than the wanted block.
    pub fn admit_block(&mut self, start: i64, bytes: usize) -> bool {
        let Some(limit) = self.byte_limit else {
            return true;
        };
        if bytes > limit {
            return false;
        }
        while self.resident_bytes.saturating_add(bytes) > limit {
            let candidate = self
                .components
                .iter()
                .flat_map(|(&id, series)| {
                    let claims = self.predecessors.get(&id);
                    let mut ordinary = series.keys().filter(|time| {
                        claims.is_none_or(|claims| claims.values().all(|claimed| claimed != *time))
                    });
                    let first = ordinary.next().copied();
                    let last = ordinary.next_back().copied();
                    [first, last]
                        .into_iter()
                        .flatten()
                        .map(|time| block_start(time.0))
                        .chain(claims.into_iter().flat_map(|claims| claims.keys().copied()))
                        .map(move |block| (id, block))
                })
                .max_by_key(|(_, time)| time.abs_diff(self.pivot.0));
            let Some((id, time)) = candidate else {
                return false;
            };
            if time.abs_diff(self.pivot.0) <= start.abs_diff(self.pivot.0) {
                return false;
            }
            self.drop_block(id, time);
        }
        true
    }

    /// A sparse predecessor belongs to its wanted block, regardless of its sample time.
    pub fn insert_predecessor(
        &mut self,
        id: ComponentId,
        time: Timestamp,
        confirmed_through: i64,
        value: ComponentValue,
    ) {
        let block = block_start(confirmed_through);
        let bytes = if self
            .components
            .get(&id)
            .is_some_and(|series| series.contains_key(&time))
        {
            0
        } else {
            Self::value_bytes(&value)
        };
        let sample_bytes = Self::value_bytes(&value);
        if !self.admit_block(block, bytes) {
            return;
        }
        let from = if bytes == 0 {
            self.accounting_block(id, time)
        } else {
            block_start(time.0)
        };
        let limit = self.byte_limit;
        self.byte_limit = None;
        self.insert(id, time, value);
        self.byte_limit = limit;
        self.predecessors.entry(id).or_default().insert(block, time);
        self.predecessor_confirmations
            .entry(id)
            .or_default()
            .insert(block, Timestamp(confirmed_through));
        let to = self.accounting_block(id, time);
        self.relocate_block_bytes(id, from, to, sample_bytes);
    }

    /// Drops the one-second blocks before the one holding each series' sample at `ts`.
    /// That sample can be old: a component that stops changing has no newer one.
    pub fn drop_before(&mut self, ts: Timestamp) {
        let mut stale = Vec::new();
        for (&id, series) in &self.components {
            let Some((held, _)) = series.range(..=ts).next_back() else {
                continue;
            };
            if let Some(blocks) = self.block_bytes.get(&id) {
                stale.extend(blocks.range(..block_start(held.0)).map(|(&b, _)| (id, b)));
            }
        }
        for (id, block) in stale {
            self.drop_block(id, block);
        }
    }

    pub fn drop_block(&mut self, id: ComponentId, start: i64) {
        if let Some(confirmations) = self.predecessor_confirmations.get_mut(&id) {
            confirmations.remove(&start);
            if confirmations.is_empty() {
                self.predecessor_confirmations.remove(&id);
            }
        }
        let end = start.saturating_add(1_000_000);
        let dropped_anchor = self
            .predecessors
            .get(&id)
            .and_then(|claims| claims.get(&start).copied());
        let before = dropped_anchor.map(|time| self.accounting_block(id, time));
        if let Some(claims) = self.predecessors.get_mut(&id) {
            claims.remove(&start);
        }
        if self
            .predecessors
            .get(&id)
            .is_some_and(|claims| claims.is_empty())
        {
            self.predecessors.remove(&id);
        }
        let after = dropped_anchor.map(|time| self.accounting_block(id, time));
        let still_claimed: BTreeSet<_> = self
            .predecessors
            .get(&id)
            .into_iter()
            .flat_map(|claims| claims.values().copied())
            .collect();
        let mut removed_bytes = BTreeMap::<i64, usize>::new();
        if let Some(series) = self.components.get_mut(&id) {
            // A hold can sit outside the evicted interval. Charge its removal
            // to the block that owned it before we dropped the claim.
            if let (Some(time), Some(block)) = (dropped_anchor, before)
                && !still_claimed.contains(&time)
                && let Some(value) = series.remove(&time)
            {
                removed_bytes.insert(block, Self::value_bytes(&value));
            }
            for (time, value) in series.extract_if(Timestamp(start)..Timestamp(end), |time, _| {
                !still_claimed.contains(time)
            }) {
                *removed_bytes.entry(block_start(time.0)).or_default() += Self::value_bytes(&value);
            }
        }
        for (block, bytes) in removed_bytes {
            self.resident_bytes = self.resident_bytes.saturating_sub(bytes);
            self.sub_block_bytes(id, block, bytes);
        }
        if let (Some(time), Some(from), Some(to)) = (dropped_anchor, before, after)
            && from != to
            && self
                .components
                .get(&id)
                .is_some_and(|series| series.contains_key(&time))
            && let Some(bytes) = self
                .components
                .get(&id)
                .and_then(|series| series.get(&time))
                .map(Self::value_bytes)
        {
            self.relocate_block_bytes(id, from, to, bytes);
        }
        self.drop_coverage(id, start, end);
        if let Some(timestamp) =
            dropped_anchor.filter(|timestamp| !still_claimed.contains(timestamp))
        {
            self.drop_coverage(id, timestamp.0, timestamp.0.saturating_add(1));
        }
        self.generation = self.generation.wrapping_add(1);
        let changed = dropped_anchor.map_or(start, |timestamp| timestamp.0.min(start));
        self.bump_revision(id, Timestamp(changed));
    }

    fn drop_coverage(&mut self, id: ComponentId, start: i64, end: i64) {
        subtract_coverage(&mut self.coverage, id, start, end);
        subtract_coverage(&mut self.recorded_coverage, id, start, end);
    }

    fn bump_revision(&mut self, component_id: ComponentId, from: Timestamp) {
        let revisions = self.revisions.entry(component_id).or_default();
        revisions.current += 1;
        revisions.changes.push_back((revisions.current, from));
        if revisions.changes.len() > SERIES_REVISION_LOG_LEN {
            revisions.changes.pop_front();
        }
    }

    /// Unchanged while the component's series has only grown at its tip by
    /// [`Self::insert_live`].
    pub fn revision(&self, component_id: &ComponentId) -> SeriesRevision {
        SeriesRevision {
            epoch: self.epoch,
            revision: self.revisions.get(component_id).map_or(0, |r| r.current),
        }
    }

    /// The oldest timestamp changed since `since`; `None` when unchanged,
    /// `Timestamp(i64::MIN)` when that is no longer known (a reset, a trimmed
    /// log, a removed series).
    pub fn changed_since(
        &self,
        component_id: &ComponentId,
        since: SeriesRevision,
    ) -> Option<Timestamp> {
        let now = self.revision(component_id);
        if now == since {
            return None;
        }
        if since.epoch != self.epoch || since.revision > now.revision {
            return Some(Timestamp(i64::MIN));
        }
        let revisions = self.revisions.get(component_id)?;
        let logged_from = revisions
            .changes
            .front()
            .map_or(u64::MAX, |(revision, _)| *revision);
        if logged_from > since.revision + 1 {
            return Some(Timestamp(i64::MIN));
        }
        revisions
            .changes
            .iter()
            .filter(|(revision, _)| *revision > since.revision)
            .map(|(_, from)| *from)
            .min()
    }

    pub fn get_at_or_before(
        &self,
        component_id: &ComponentId,
        ts: Timestamp,
    ) -> Option<&ComponentValue> {
        self.sample_at_or_before(component_id, ts).map(|(_, v)| v)
    }

    /// Cached sample at or before `ts`, including that sample's database time.
    /// This does not request anything from the database.
    pub fn sample_at_or_before(
        &self,
        component_id: &ComponentId,
        ts: Timestamp,
    ) -> Option<(Timestamp, &ComponentValue)> {
        let series = self.components.get(component_id)?;
        series
            .range(..=ts)
            .next_back()
            .map(|(ts, value)| (*ts, value))
    }

    /// First cached sample strictly after `ts`.
    pub fn sample_after(
        &self,
        component_id: &ComponentId,
        ts: Timestamp,
    ) -> Option<(Timestamp, &ComponentValue)> {
        let series = self.components.get(component_id)?;
        series
            .range((Bound::Excluded(ts), Bound::Unbounded))
            .next()
            .map(|(ts, value)| (*ts, value))
    }

    /// Whether the cached hold is known to be the latest sample at `ts`.
    /// A best-effort display value alone must not suppress a predecessor fetch.
    pub fn has_covered_hold(&self, component_id: &ComponentId, ts: Timestamp) -> bool {
        let Some((&sample, _)) = self
            .components
            .get(component_id)
            .and_then(|series| series.range(..=ts).next_back())
        else {
            return false;
        };
        if sample == ts {
            return true;
        }
        let confirmed = self
            .predecessors
            .get(component_id)
            .into_iter()
            .flat_map(|claims| claims.iter())
            .filter(|(_, time)| **time == sample)
            .filter_map(|(block, _)| {
                self.predecessor_confirmations
                    .get(component_id)?
                    .get(block)
                    .map(|time| time.0)
            })
            .max()
            .unwrap_or(sample.0)
            .max(sample.0);
        confirmed >= ts.0
            || ts.0.checked_add(1).is_some_and(|end| {
                self.is_covered(component_id, &(Timestamp(confirmed + 1)..Timestamp(end)))
            })
    }

    /// True when any samples have been cached for this component.
    pub fn has_series(&self, component_id: &ComponentId) -> bool {
        self.components.contains_key(component_id)
    }

    pub fn component_ids(&self) -> impl Iterator<Item = &ComponentId> {
        self.components.keys()
    }

    pub fn series(
        &self,
        component_id: &ComponentId,
    ) -> Option<&BTreeMap<Timestamp, ComponentValue>> {
        self.components.get(component_id)
    }

    /// Sorted unique sample times from any of `component_ids` in `[range.start, range.end)`.
    ///
    /// Mixed-rate formulas and kernels sample on this union and hold other inputs
    /// with [`Self::get_at_or_before`].
    pub fn union_timestamps<'a>(
        &self,
        component_ids: impl IntoIterator<Item = &'a ComponentId>,
        range: std::ops::Range<Timestamp>,
    ) -> Vec<Timestamp> {
        let mut timestamps = BTreeSet::new();
        for id in component_ids {
            let Some(series) = self.components.get(id) else {
                continue;
            };
            timestamps.extend(series.range(range.clone()).map(|(&ts, _)| ts));
        }
        timestamps.into_iter().collect()
    }

    /// Drop all samples and coverage for a component (unsubscribe / reclaim RAM).
    pub fn remove_series(&mut self, component_id: &ComponentId) {
        self.predecessors.remove(component_id);
        self.predecessor_confirmations.remove(component_id);
        self.block_bytes.remove(component_id);
        let removed = self.components.remove(component_id);
        if let Some(series) = &removed {
            self.resident_bytes = self
                .resident_bytes
                .saturating_sub(series.values().map(Self::value_bytes).sum::<usize>());
        }
        let removed_components = removed.is_some();
        let removed_coverage = self.coverage.remove(component_id).is_some()
            | self.recorded_coverage.remove(component_id).is_some();
        if removed_components || removed_coverage {
            self.generation = self.generation.wrapping_add(1);
            self.bump_revision(*component_id, Timestamp(i64::MIN));
        }
    }

    /// Record that historical fetch has covered `[start, end)` (micros half-open).
    pub fn mark_covered(&mut self, component_id: ComponentId, start: Timestamp, end: Timestamp) {
        insert_coverage(&mut self.coverage, component_id, start, end);
        insert_coverage(&mut self.recorded_coverage, component_id, start, end);
    }

    pub(crate) fn mark_prefetch_covered(
        &mut self,
        component_id: ComponentId,
        start: Timestamp,
        end: Timestamp,
    ) {
        insert_coverage(&mut self.coverage, component_id, start, end);
    }

    pub fn mark_page_covered(
        &mut self,
        id: ComponentId,
        start: Timestamp,
        end: Timestamp,
        timestamps: &[Timestamp],
    ) {
        self.mark_page_covered_inner(id, start, end, timestamps, false);
    }

    pub(crate) fn mark_page_covered_closed(
        &mut self,
        id: ComponentId,
        start: Timestamp,
        end: Timestamp,
        timestamps: &[Timestamp],
    ) {
        self.mark_page_covered_inner(id, start, end, timestamps, true);
    }

    fn mark_page_covered_inner(
        &mut self,
        id: ComponentId,
        start: Timestamp,
        end: Timestamp,
        timestamps: &[Timestamp],
        certify_empty_tail: bool,
    ) {
        let retained = self.components.get(&id);
        let missing = timestamps
            .iter()
            .any(|time| retained.is_none_or(|series| !series.contains_key(time)));
        if !missing {
            let has_unreturned_tail = certify_empty_tail
                && retained.is_some_and(|series| {
                    let tail_start = timestamps
                        .last()
                        .map_or(start, |last| Timestamp(last.0.saturating_add(1)));
                    tail_start < end && series.range(tail_start..end).next().is_some()
                });
            self.mark_prefetch_covered(id, start, end);
            if certify_empty_tail && !has_unreturned_tail {
                let recorded_end = timestamps
                    .last()
                    .map_or(end, |last| end.max(Timestamp(last.0.saturating_add(1))));
                insert_coverage(&mut self.recorded_coverage, id, start, recorded_end);
            } else if let Some(&last) = timestamps.last() {
                insert_coverage(
                    &mut self.recorded_coverage,
                    id,
                    start,
                    Timestamp(last.0.saturating_add(1)),
                );
            }
        } else if let Some(series) = retained {
            let mut present = timestamps
                .iter()
                .copied()
                .filter(|time| series.contains_key(time));
            if let Some(first) = present.next() {
                let last = present.next_back().unwrap_or(first);
                self.mark_prefetch_covered(id, first, Timestamp(last.0.saturating_add(1)));
            }
        }
    }

    /// True when `range` is fully contained in fetch coverage for this component.
    pub fn is_covered(
        &self,
        component_id: &ComponentId,
        range: &std::ops::Range<Timestamp>,
    ) -> bool {
        self.first_uncovered(component_id, range).is_none()
    }

    /// True when `range` is certified to contain every DB-recorded sample.
    pub fn is_recorded_covered(
        &self,
        component_id: &ComponentId,
        range: &std::ops::Range<Timestamp>,
    ) -> bool {
        first_uncovered_in(self.recorded_coverage.get(component_id), range).is_none()
    }

    /// The start of the first gap in fetch coverage inside `range`.
    pub fn first_uncovered(
        &self,
        component_id: &ComponentId,
        range: &std::ops::Range<Timestamp>,
    ) -> Option<Timestamp> {
        first_uncovered_in(self.coverage.get(component_id), range)
    }

    /// Sample count in `[range.start, range.end)`.
    pub fn sample_count_in_range(
        &self,
        component_id: &ComponentId,
        range: &std::ops::Range<Timestamp>,
    ) -> usize {
        self.components
            .get(component_id)
            .map(|s| s.range(range.start..range.end).count())
            .unwrap_or(0)
    }

    /// True if at least one sample exists in `[range.start, range.end)`.
    /// O(log n), unlike `sample_count_in_range` which walks the whole range.
    pub fn has_samples_in_range(
        &self,
        component_id: &ComponentId,
        range: &std::ops::Range<Timestamp>,
    ) -> bool {
        self.components
            .get(component_id)
            .is_some_and(|s| s.range(range.start..range.end).next().is_some())
    }

    /// First cached sample strictly after `after`. `None` unless recorded coverage
    /// vouches for the whole gap: outside a recorded span the next cached sample
    /// is not necessarily the next recorded one.
    pub fn next_sample_after(
        &self,
        component_id: &ComponentId,
        after: Timestamp,
    ) -> Option<Timestamp> {
        let series = self.components.get(component_id)?;
        let next = *series
            .range((Bound::Excluded(after), Bound::Unbounded))
            .next()?
            .0;
        // `[after, next)` certified recorded ⇒ nothing recorded hides in between.
        self.is_recorded_covered(component_id, &(after..next))
            .then_some(next)
    }

    /// Last cached sample strictly before `before`, under the same coverage
    /// condition as [`Self::next_sample_after`].
    pub fn prev_sample_before(
        &self,
        component_id: &ComponentId,
        before: Timestamp,
    ) -> Option<Timestamp> {
        let series = self.components.get(component_id)?;
        let prev = *series
            .range((Bound::Unbounded, Bound::Excluded(before)))
            .next_back()?
            .0;
        self.is_recorded_covered(component_id, &(prev..before))
            .then_some(prev)
    }

    /// First/last sample timestamps in range, if any.
    pub fn sample_span_in_range(
        &self,
        component_id: &ComponentId,
        range: &std::ops::Range<Timestamp>,
    ) -> Option<(Timestamp, Timestamp)> {
        let series = self.components.get(component_id)?;
        let mut iter = series.range(range.start..range.end);
        let (first, _) = iter.next()?;
        let (last, _) = series.range(range.start..range.end).next_back()?;
        Some((*first, *last))
    }
}

fn insert_coverage(
    map: &mut HashMap<ComponentId, Vec<(i64, i64)>>,
    component_id: ComponentId,
    start: Timestamp,
    end: Timestamp,
) {
    if end.0 <= start.0 {
        return;
    }
    // Refuse bogus "cover everything" marks.
    if end.0 == i64::MAX {
        bevy::log::warn!(
            target: "elodin_series_store",
            component = %component_id,
            start = start.0,
            "refusing mark_covered to i64::MAX"
        );
        return;
    }
    let intervals = map.entry(component_id).or_default();
    intervals.push((start.0, end.0));
    merge_intervals(intervals);
}

fn subtract_coverage(
    map: &mut HashMap<ComponentId, Vec<(i64, i64)>>,
    id: ComponentId,
    start: i64,
    end: i64,
) {
    if end <= start {
        return;
    }
    if let Some(coverage) = map.get_mut(&id) {
        let mut kept = Vec::new();
        for &(a, b) in coverage.iter() {
            if b <= start || a >= end {
                kept.push((a, b));
            } else {
                if a < start {
                    kept.push((a, start));
                }
                if b > end {
                    kept.push((end, b));
                }
            }
        }
        *coverage = kept;
    }
}

fn first_uncovered_in(
    intervals: Option<&Vec<(i64, i64)>>,
    range: &std::ops::Range<Timestamp>,
) -> Option<Timestamp> {
    if range.end.0 <= range.start.0 {
        return None;
    }
    let Some(intervals) = intervals else {
        return Some(range.start);
    };
    let mut cursor = range.start.0;
    let end = range.end.0;
    for &(a, b) in intervals {
        if b <= cursor {
            continue;
        }
        if a > cursor {
            return Some(Timestamp(cursor));
        }
        cursor = cursor.max(b);
        if cursor >= end {
            return None;
        }
    }
    (cursor < end).then_some(Timestamp(cursor))
}

fn merge_intervals(intervals: &mut Vec<(i64, i64)>) {
    if intervals.is_empty() {
        return;
    }
    intervals.sort_by_key(|&(a, _)| a);
    let mut out = Vec::with_capacity(intervals.len());
    let mut cur = intervals[0];
    for &(a, b) in intervals.iter().skip(1) {
        if a <= cur.1 {
            cur.1 = cur.1.max(b);
        } else {
            out.push(cur);
            cur = (a, b);
        }
    }
    out.push(cur);
    *intervals = out;
}

/// Allowlist of component IDs that may be stored in SeriesStore / TelemetryCache
/// (enabled plots, Line3d, viewport adapters). Empty ⇒ no backfill / no live cache inserts.
#[derive(Resource, Default)]
pub struct SeriesFetchPriority {
    pub high: std::collections::HashSet<ComponentId>,
}

/// Nearest recorded sample boundary after `after` across the subscribed
/// components — the next moment something the user is actually looking at
/// changes, which is what a frame step should land on.
///
/// A component whose coverage cannot vouch for the gap is skipped rather than
/// vetoing the step: the answer is still a real boundary of a displayed series,
/// which beats a nominal step. `None` when nothing can answer, leaving the
/// caller to fall back.
pub fn next_subscribed_sample(
    cache: &TelemetryCache,
    priority: &SeriesFetchPriority,
    after: Timestamp,
) -> Option<Timestamp> {
    priority
        .high
        .iter()
        .filter_map(|id| cache.next_sample_after(id, after))
        .min()
}

/// Mirror of [`next_subscribed_sample`] walking backwards.
pub fn prev_subscribed_sample(
    cache: &TelemetryCache,
    priority: &SeriesFetchPriority,
    before: Timestamp,
) -> Option<Timestamp> {
    priority
        .high
        .iter()
        .filter_map(|id| cache.prev_sample_before(id, before))
        .max()
}

/// Single vtable pass for incoming tables: append allowlisted samples to the
/// pending cache buffer and run [`WorldSink`] entity/path setup in the same traversal.
/// Each cached component's newest sample, queued or stored: the live stream
/// resends it with every table until the component updates.
#[derive(Default)]
struct LiveTips(HashMap<ComponentId, (Timestamp, u64)>);

impl LiveTips {
    /// Records the sample. False when it repeats the newest one.
    fn advance(&mut self, id: ComponentId, ts: Timestamp, value: &[u8]) -> bool {
        let tip = (ts, FixedHasher.hash_one(value));
        self.0.insert(id, tip) != Some(tip)
    }
}

struct TableCacheAndWorldSink<'a, 'w, 's> {
    pending_cache: &'a mut Vec<(ComponentId, Timestamp, ComponentValue)>,
    /// When `None`, treat as empty allowlist (cache nothing). When `Some`, only
    /// push samples whose id is in the set.
    allowlist: Option<&'a std::collections::HashSet<ComponentId>>,
    tips: &'a mut LiveTips,
    world: &'a mut WorldSink<'w, 's>,
}

impl Decomponentize for TableCacheAndWorldSink<'_, '_, '_> {
    type Error = Infallible;
    fn apply_value(
        &mut self,
        component_id: ComponentId,
        view: ComponentView<'_>,
        timestamp: Option<Timestamp>,
    ) -> Result<(), Infallible> {
        if let Some(ts) = timestamp {
            let allowed = self
                .allowlist
                .is_some_and(|set| set.contains(&component_id));
            if allowed && self.tips.advance(component_id, ts, view.as_bytes()) {
                let value = ComponentValue::from_view(view);
                self.pending_cache.push((component_id, ts, value));
            }
        }
        self.world.apply_value(component_id, view, timestamp)?;
        Ok(())
    }
}

/// Bevy system that reads the TelemetryCache at `CurrentTimestamp` and
/// overwrites entity `ComponentValue` components and adapted components
/// (like `WorldPos`) with the cached data. This allows the viewport to
/// display data at any timestamp the user scrubs to, without waiting for
/// the DB stream to deliver it.
#[allow(clippy::too_many_arguments)]
pub fn apply_cached_data(
    current_ts: bevy::prelude::Res<CurrentTimestamp>,
    cache: bevy::prelude::Res<TelemetryCache>,
    mut entity_map: ResMut<EntityMap>,
    mut query: Query<&mut ComponentValue>,
    adapters: bevy::prelude::Res<ComponentAdapters>,
    path_reg: bevy::prelude::Res<ComponentPathRegistry>,
    mut commands: Commands,
    mut last_applied: bevy::prelude::Local<(Timestamp, u64)>,
) {
    let ts = current_ts.0;
    let cache_gen = cache.generation;
    if ts == last_applied.0 && cache_gen == last_applied.1 {
        return;
    }
    *last_applied = (ts, cache_gen);
    for component_id in cache.component_ids().copied().collect::<Vec<_>>() {
        let Some(value) = cache.get_at_or_before(&component_id, ts) else {
            continue;
        };
        let Some(&entity) = entity_map.get(&component_id) else {
            continue;
        };
        if let Ok(mut cv) = query.get_mut(entity) {
            *cv = value.clone();
        } else {
            commands.entity(entity).insert(value.clone());
        }
        // Adapters are keyed by type leaf (`world_pos`), while live/DB series use
        // pair IDs (`ball_1.world_pos`). Resolve via path tail.
        let adapter_key = path_reg
            .0
            .get(&component_id)
            .map(|path| path.tail().id)
            .unwrap_or(component_id);
        if let Some(adapter) = adapters.get(&adapter_key) {
            let view = value.as_view();
            adapter.insert(&mut commands, &mut entity_map, component_id, view);
        }
    }
}

/// Tracks which components have had their backfill requests sent.
#[derive(Resource, Default)]
pub struct BackfillState {
    requested: std::collections::HashSet<ComponentId>,
    complete: std::collections::HashSet<ComponentId>,
}

impl BackfillState {
    /// Clear backfill bookkeeping for a component so it can be re-fetched if
    /// re-subscribed.
    pub fn clear_component(&mut self, component_id: ComponentId) {
        self.requested.remove(&component_id);
        self.complete.remove(&component_id);
    }
}

const BACKFILL_CHUNK_SIZE: usize = 4096;
/// Aggressive concurrent historical pages — does not block playback.
const BACKFILL_MAX_CONCURRENT: usize = 96;

/// Component IDs that should receive begin→end SeriesStore backfill: the
/// allowlist intersected with components that have a known schema.
pub fn series_store_backfill_candidates(
    allowlist: &std::collections::HashSet<ComponentId>,
    schema_reg: &ComponentSchemaRegistry,
) -> Vec<ComponentId> {
    allowlist
        .iter()
        .copied()
        .filter(|id| schema_reg.0.contains_key(id))
        .collect()
}

/// Bevy system that sends paginated `GetTimeSeries` requests for each
/// **allowlisted** component to populate the `TelemetryCache` with historical data.
/// Starts from the beginning of each series so early timeline scrubbing works
/// as soon as the first pages land. Playback never waits for
/// `SeriesStoreLoadState.complete`. Empty allowlist ⇒ no backfill.
#[allow(clippy::too_many_arguments)]
pub fn backfill_cache(
    schema_reg: bevy::prelude::Res<ComponentSchemaRegistry>,
    msg_request_handlers: bevy::prelude::Res<MsgRequestIdHandlers>,
    mut backfill: ResMut<BackfillState>,
    priority: bevy::prelude::Res<SeriesFetchPriority>,
    mut load_state: ResMut<SeriesStoreLoadState>,
    mut commands: Commands,
    current: Option<bevy::prelude::Res<CurrentTimestamp>>,
    limits: Res<PlaybackCacheLimits>,
    mut prefetch: ResMut<VisiblePrefetchState>,
    mut cache: ResMut<TelemetryCache>,
) {
    if cfg!(target_family = "wasm") {
        if let Some(current) = current {
            playback::update(
                current.0,
                &limits,
                &priority,
                &schema_reg,
                &mut prefetch,
                &mut cache,
                &mut commands,
            );
        }
        return;
    }
    if msg_request_handlers.len() >= BACKFILL_MAX_CONCURRENT {
        return;
    }
    let mut dispatched = 0usize;
    let available = BACKFILL_MAX_CONCURRENT - msg_request_handlers.len();

    let ordered = series_store_backfill_candidates(&priority.high, &schema_reg);
    let eligible = ordered.len();
    load_state.components_started = backfill.requested.len().max(load_state.components_started);
    load_state.components_complete = backfill.complete.len();
    load_state.complete =
        eligible > 0 && backfill.complete.len() >= eligible && msg_request_handlers.is_empty();

    for component_id in ordered {
        if dispatched >= available {
            break;
        }
        if backfill.requested.contains(&component_id) || prefetch.has_window_in_flight(component_id)
        {
            continue;
        }
        backfill.requested.insert(component_id);
        load_state.components_started = backfill.requested.len();
        // Always stream from the series start so jump-to-beginning / early
        // windows become usable as soon as the first pages arrive.
        send_backfill_page(&mut commands, component_id, Timestamp(i64::MIN));
        dispatched += 1;
    }
}

/// Half-open coverage span `[start, end)` to record for a completed backfill
/// page. Starts at the page's requested `page_start`, *not* the first returned
/// sample: the DB scanned `[page_start, ..)`, so nothing hides in
/// `[page_start, first_sample)`. Because each subsequent page is requested from
/// the previous `last_ts + 1`, chaining these spans leaves no unvouched seam —
/// otherwise frame stepping would stall at every chunk boundary for sparse
/// series (see [`TelemetryCache::next_sample_after`]).
fn backfill_page_coverage(page_start: Timestamp, last_ts: Timestamp) -> (Timestamp, Timestamp) {
    (page_start, Timestamp(last_ts.0.saturating_add(1)))
}

fn send_backfill_page(commands: &mut Commands, component_id: ComponentId, start: Timestamp) {
    let page_start = start;
    let msg = GetTimeSeries {
        id: PacketId::default(),
        range: start..Timestamp(i64::MAX),
        component_id,
        limit: Some(BACKFILL_CHUNK_SIZE),
    };

    commands.send_msg_req_reply_raw::<_, GetTimeSeries, _>(
        msg,
        move |pkt: bevy::prelude::InRef<OwnedPacket<PacketGrantR>>,
              mut cache: ResMut<TelemetryCache>,
              schema_reg: bevy::prelude::Res<ComponentSchemaRegistry>,
              priority: bevy::prelude::Res<SeriesFetchPriority>,
              mut backfill: ResMut<BackfillState>,
              mut load_state: ResMut<SeriesStoreLoadState>,
              mut cmds: Commands| {
            // Component may have left the allowlist while this page was in flight.
            if !priority.high.contains(&component_id) {
                return true;
            }
            let OwnedPacket::TimeSeries(ts) = &*pkt else {
                return true;
            };
            let Ok(timestamps) = ts.timestamps() else {
                return true;
            };
            let Ok(data) = ts.data() else {
                return true;
            };

            let Some(schema) = schema_reg.0.get(&component_id) else {
                return true;
            };

            let elem_size = schema.size();
            let count = timestamps.len();
            let mut last_ts = start;

            cache.insert_batch(
                component_id,
                timestamps
                    .iter()
                    .enumerate()
                    .take_while(|(i, _)| i * elem_size + elem_size <= data.len())
                    .filter_map(|(i, &timestamp)| {
                        if timestamps.get(i + 1) == Some(&timestamp) {
                            return None;
                        }
                        let offset = i * elem_size;
                        let bytes = &data[offset..offset + elem_size];
                        let view = impeller::types::ComponentView::try_from_bytes_shape(
                            bytes,
                            schema.shape(),
                            schema.prim_type(),
                        )
                        .ok()?;
                        last_ts = timestamp;
                        Some((timestamp, ComponentValue::from_view(view)))
                    }),
            );

            if count > 0 {
                let (cover_start, cover_end) = backfill_page_coverage(page_start, last_ts);
                cache.mark_covered(component_id, cover_start, cover_end);
                load_state.samples_loaded = load_state.samples_loaded.saturating_add(count as u64);
            }

            // Re-check after inserts: allowlist may have changed mid-handler.
            if !priority.high.contains(&component_id) {
                cache.remove_series(&component_id);
                return true;
            }

            if count >= BACKFILL_CHUNK_SIZE {
                // Skip spans already covered by visible-window prefetch so late-connect
                // does not re-fetch the same history twice.
                let next_start = Timestamp(last_ts.0.saturating_add(1));
                if let Some(gap_start) =
                    cache.first_uncovered(&component_id, &(next_start..Timestamp(i64::MAX)))
                {
                    send_backfill_page(&mut cmds, component_id, gap_start);
                } else {
                    backfill.complete.insert(component_id);
                    load_state.components_complete = backfill.complete.len();
                }
            } else {
                backfill.complete.insert(component_id);
                load_state.components_complete = backfill.complete.len();
            }
            true
        },
    );
}

/// Bounded retries so a component that never gets a sample cannot spin.
const SIM_TIME_STEP_MAX_ATTEMPTS: u8 = 8;
/// Reply handlers are dropped both on reconnect and on a failed send (no msg
/// connection yet), so pacing comes from this interval rather than an
/// in-flight flag, which would latch forever the first time one is dropped.
const SIM_TIME_STEP_RETRY_INTERVAL: Duration = Duration::from_secs(1);

/// Where the current [`impeller_wkt::SimulationTimeStep`] came from.
#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub enum SimTimeStepSource {
    /// Nothing resolved yet, so the step is 0 and consumers treat stepping as
    /// unavailable rather than inventing a rate.
    #[default]
    Unknown,
    /// The rate the simulation publishes as `Globals.simulation_time_step`.
    Declared,
    /// Measured from the spacing of recorded samples, for DBs that never
    /// declare a rate. Only as regular as the data itself.
    Estimated,
}

/// Paced, bounded retry budget for one resolution strategy.
#[derive(Default)]
struct Attempts {
    count: u8,
    last: Option<Instant>,
}

impl Attempts {
    fn is_due(&self) -> bool {
        !self.exhausted()
            && !self
                .last
                .is_some_and(|at| at.elapsed() < SIM_TIME_STEP_RETRY_INTERVAL)
    }

    fn exhausted(&self) -> bool {
        self.count >= SIM_TIME_STEP_MAX_ATTEMPTS
    }

    fn record(&mut self) {
        self.count += 1;
        self.last = Some(Instant::now());
    }
}

/// Resolution state for [`impeller_wkt::SimulationTimeStep`]: the rate the sim
/// declares, else a rate measured from how densely the recording was sampled.
#[derive(Resource, Default)]
pub struct SimTimeStepFetch {
    source: SimTimeStepSource,
    declared: Attempts,
    /// Finest sample spacing measured so far, in micros.
    best_estimate_micros: Option<i64>,
    /// Bumped by [`SimTimeStepFetch::rearm`] to disown replies in flight.
    generation: u64,
}

impl SimTimeStepFetch {
    /// Private so it cannot be called without also clearing the published
    /// step; see [`rearm_sim_time_step`].
    fn rearm(&mut self) {
        let disowned = self.generation.wrapping_add(1);
        *self = Self::default();
        self.generation = disowned;
    }

    /// Whether a reply still belongs to the recording that asked for it.
    ///
    /// `Declared` is terminal: it short-circuits [`fetch_sim_time_step`] so
    /// nothing asks again, and no measured rate may override it. A single
    /// reply landing after a re-arm would therefore pin the new recording to
    /// the previous one's dt for good.
    fn accepts(&self, generation: u64) -> bool {
        self.generation == generation
    }

    pub fn source(&self) -> SimTimeStepSource {
        self.source
    }

    /// Record a measured sample spacing. Returns the step in seconds when it is
    /// finer than anything measured so far, and so should be published: a slow
    /// component describes its own rate, not the resolution the recording as a
    /// whole can be stepped at.
    ///
    /// A declared rate is authoritative over anything recorded here, but it
    /// asserts itself by overriding: see [`fetch_sim_time_step`].
    pub fn record_estimate(&mut self, micros: i64) -> Option<f64> {
        if micros <= 0 || self.best_estimate_micros.is_some_and(|best| best <= micros) {
            return None;
        }
        self.best_estimate_micros = Some(micros);
        self.source = SimTimeStepSource::Estimated;
        Some(micros as f64 / 1_000_000.0)
    }
}

/// Re-arm rate resolution after a reconnect or a recording identity change,
/// which may run at a different rate.
///
/// Drops the published step as well as the resolution state. Keeping the
/// previous recording's dt would leave the status bar quoting a rate while its
/// tooltip says none is resolved, and every nominal step, tick label and
/// jump-to-tick using it — until the new recording publishes one, or forever if
/// it never does.
pub fn rearm_sim_time_step(
    fetch: &mut SimTimeStepFetch,
    time_step: &mut impeller_wkt::SimulationTimeStep,
) {
    fetch.rearm();
    time_step.0 = 0.0;
}

/// Every id the connected DB might key `simulation_time_step` under: the pair
/// id its path resolves to (`Globals.simulation_time_step`), and the bare
/// type-leaf id.
///
/// All of them are asked rather than one being picked. The registries
/// accumulate across connections and are never cleared, so a schema entry
/// proves only that some DB once used that id — picking by it lets a leftover
/// entry shadow the id the current recording actually uses, and the empty
/// replies that follow burn the retry budget without ever resolving. The
/// recording itself settles it: the ids it does not have return empty series,
/// which [`parse_sim_time_step`] rejects.
fn sim_time_step_component_ids(
    path_reg: &ComponentPathRegistry,
    schema_reg: &ComponentSchemaRegistry,
) -> Vec<ComponentId> {
    let leaf = <impeller_wkt::SimulationTimeStep as impeller::component::Component>::COMPONENT_ID;
    let mut ids: Vec<ComponentId> = path_reg
        .0
        .iter()
        .filter(|(id, path)| path.tail().id == leaf && schema_reg.0.contains_key(id))
        .map(|(&id, _)| id)
        .collect();
    if schema_reg.0.contains_key(&leaf) && !ids.contains(&leaf) {
        ids.push(leaf);
    }
    ids
}

/// `simulation_time_step` is a constant sim global, not telemetry. It would only
/// reach [`apply_cached_data`] if a UI consumer put it in the
/// [`SeriesFetchPriority`] allowlist, which never happens, leaving the resource
/// unresolved and making timeline tick stepping a no-op (#834). Fetch it
/// directly instead, once per connection.
pub fn fetch_sim_time_step(
    path_reg: bevy::prelude::Res<ComponentPathRegistry>,
    schema_reg: bevy::prelude::Res<ComponentSchemaRegistry>,
    last_updated: bevy::prelude::Res<LastUpdated>,
    mut fetch: ResMut<SimTimeStepFetch>,
    mut commands: Commands,
) {
    // A retry may overlap a reply still in flight; both write the same value.
    if fetch.source == SimTimeStepSource::Declared || !fetch.declared.is_due() {
        return;
    }
    // An empty series has nothing to read; wait until the DB reports data.
    if last_updated.0 == Timestamp(i64::MIN) {
        return;
    }
    let candidates = sim_time_step_component_ids(&path_reg, &schema_reg);
    if candidates.is_empty() {
        return;
    }
    // One attempt covers the whole candidate set: they are alternative
    // spellings of the same question, not separate chances.
    fetch.declared.record();
    // Queued as a command, so these replies outlive the frame and survive the
    // handler cancellation a reconnect does.
    let generation = fetch.generation;

    for component_id in candidates {
        commands.send_msg_req_reply_raw::<_, GetTimeSeries, _>(
            GetTimeSeries {
                id: PacketId::default(),
                range: Timestamp(i64::MIN)..Timestamp(i64::MAX),
                component_id,
                limit: Some(1),
            },
            move |pkt: bevy::prelude::InRef<OwnedPacket<PacketGrantR>>,
                  schema_reg: bevy::prelude::Res<ComponentSchemaRegistry>,
                  mut time_step: ResMut<impeller_wkt::SimulationTimeStep>,
                  mut fetch: ResMut<SimTimeStepFetch>| {
                if !fetch.accepts(generation) {
                    return true;
                }
                match parse_sim_time_step(&pkt, &schema_reg, component_id) {
                    Some(dt) if dt > 0.0 => {
                        time_step.0 = dt;
                        // Authoritative: overrides any interval-based estimate.
                        fetch.source = SimTimeStepSource::Declared;
                    }
                    _ => debug!("simulation_time_step reply carried no usable value"),
                }
                true
            },
        );
    }
}

fn parse_sim_time_step(
    pkt: &OwnedPacket<PacketGrantR>,
    schema_reg: &ComponentSchemaRegistry,
    component_id: ComponentId,
) -> Option<f64> {
    let OwnedPacket::TimeSeries(ts) = pkt else {
        return None;
    };
    if ts.timestamps().ok()?.is_empty() {
        return None;
    }
    let schema = schema_reg.0.get(&component_id)?;
    let elem_size = schema.size();
    if elem_size == 0 {
        return None;
    }
    let bytes = ts.data().ok()?.get(..elem_size)?;
    let view =
        ComponentView::try_from_bytes_shape(bytes, schema.shape(), schema.prim_type()).ok()?;
    let mut value = impeller_wkt::SimulationTimeStep::default();
    value
        .apply_value(
            <impeller_wkt::SimulationTimeStep as impeller::component::Component>::COMPONENT_ID,
            view,
            None,
        )
        .ok()?;
    Some(value.0)
}

fn sink_inner(
    world: &mut World,
    packet_rx: &mut PacketRx,
    vtable_registry: &mut HashMapRegistry,
    packet_handlers: &mut PacketHandlers,
    new_connection_handlers: &mut NewConnectionHandlers,
    world_sink_state: &mut SystemState<WorldSink>,
) -> Result<(), impeller::error::Error> {
    let mut count = 0;
    let mut last_updated_count = 0usize;
    let mut saturated = false;
    let sink_deadline = Instant::now() + Duration::from_millis(8);
    let mut pending_cache_entries: Vec<(ComponentId, Timestamp, ComponentValue)> = Vec::new();
    let allowlist = world
        .get_resource::<SeriesFetchPriority>()
        .map(|p| p.high.clone());
    let mut tips = LiveTips::default();
    if let (Some(allowlist), Some(cache)) = (&allowlist, world.get_resource::<TelemetryCache>()) {
        for id in allowlist {
            if let Some((ts, value)) = cache.series(id).and_then(|s| s.last_key_value()) {
                tips.advance(*id, *ts, value.as_bytes());
            }
        }
    }
    loop {
        if !pending_cache_entries.is_empty()
            && let Some(mut cache) = world.get_resource_mut::<TelemetryCache>()
        {
            for (cid, ts, val) in pending_cache_entries.drain(..) {
                cache.insert_live(cid, ts, val);
            }
        }
        if count > 2048
            || ((count >= 16 || last_updated_count >= 256) && Instant::now() > sink_deadline)
        {
            saturated = true;
            break;
        }
        let Some(pkt) = packet_rx.try_recv_pkt() else {
            break;
        };
        // Fast-path unsolicited `LastUpdated` pushes: update the monotonic tip
        // directly without dispatching per-packet Bevy systems or world commands.
        if let OwnedPacket::Msg(m) = &pkt
            && m.id == LastUpdated::ID
            && m.req_id == 0
            && !world
                .get_resource::<PacketIdHandlers>()
                .is_some_and(|h| h.contains_key(&LastUpdated::ID))
            && !world
                .get_resource::<RequestIdHandlers>()
                .is_some_and(|h| h.contains_key(&0))
        {
            let m = m.parse::<LastUpdated>()?;
            if let Some(mut max_tick) = world.get_resource_mut::<LastUpdated>()
                && m.0 > max_tick.0
            {
                *max_tick = m;
            }
            last_updated_count += 1;
            continue;
        }
        count += 1;
        {
            let pkt_id = match &pkt {
                OwnedPacket::Msg(m) => m.id,
                OwnedPacket::Table(table) => table.id,
                OwnedPacket::TimeSeries(time_series) => time_series.id,
            };
            let handler = world
                .get_resource_mut::<PacketIdHandlers>()
                .and_then(|mut handlers| handlers.remove(&pkt_id));
            if let Some(handler) = handler {
                if let Err(err) = world.run_system_with(handler, &pkt) {
                    bevy::log::error!(?err, "packet id handler error");
                }
                if let Err(err) = world.unregister_system(handler) {
                    bevy::log::error!(?err, "unregister packet handler error");
                }
            }
        }

        {
            let req_id = match &pkt {
                OwnedPacket::Msg(m) => m.req_id,
                OwnedPacket::Table(table) => table.req_id,
                OwnedPacket::TimeSeries(time_series) => time_series.req_id,
            };

            let handler = world
                .get_resource_mut::<RequestIdHandlers>()
                .and_then(|mut handlers| handlers.remove(&req_id));
            if let Some(handler) = handler {
                match world.run_system_with(handler, &pkt) {
                    Ok(completed) => {
                        if !completed {
                            world
                                .get_resource_mut::<RequestIdHandlers>()
                                .and_then(|mut handlers| handlers.insert(req_id, handler));
                        } else if let Err(err) = world.unregister_system(handler) {
                            bevy::log::error!(?err, "unregister request id handler error");
                        }
                    }
                    Err(err) => {
                        bevy::log::error!(?err, "packet id handler error");
                        if let Err(unreg) = world.unregister_system(handler) {
                            bevy::log::error!(?unreg, "unregister request id handler error");
                        }
                    }
                }
            }
        }

        if matches!(&pkt, OwnedPacket::Msg(m) if m.id == NewConnection::ID) {
            tips.0.clear();
            for handler in new_connection_handlers.0.iter() {
                if let Err(err) = world.run_system_with(*handler, (&pkt, vtable_registry)) {
                    bevy::log::error!(?err, "new connection handler error");
                }
            }
        }

        for handler in packet_handlers.0.iter() {
            if let Err(err) = world.run_system_with(*handler, (&pkt, vtable_registry)) {
                bevy::log::error!(?err, "packet handler error");
            }
        }
        track_component_filter_support(world, &pkt)?;
        let mut world_sink = world_sink_state
            .get_mut(world)
            .expect("WorldSink params invalid");
        match &pkt {
            OwnedPacket::Msg(m) if m.id == VTableMsg::ID => {
                let vtable = m.parse::<VTableMsg>()?;
                vtable_registry.map.insert(vtable.id, vtable.vtable);
            }
            OwnedPacket::Msg(m) if m.id == ComponentMetadata::ID => {
                let metadata = m.parse::<ComponentMetadata>()?;
                // Create the full path hierarchy so the component appears in UI
                // under DbComponentsRoot (not just an orphaned leaf entity).
                let path = ComponentPath::from_name(&metadata.name);
                // Replace an ID-only placeholder: its leaf hashes the placeholder name,
                // not the component's ID, so `apply_cached_data` never gave it a value.
                if let Some(old) = world_sink.path_reg.0.get(&metadata.component_id)
                    && old.id != path.id
                    && let Some(entity) = world_sink.entity_map.0.remove(&old.id)
                {
                    world_sink.metadata_reg.0.remove(&old.id);
                    world_sink.commands.entity(entity).despawn();
                }
                ensure_component_path_hierarchy(
                    &mut world_sink.entity_map,
                    &mut world_sink.metadata_reg,
                    &mut world_sink.commands,
                    &path,
                    world_sink.db_components_root.as_ref().map(|r| **r),
                );
                world_sink.path_reg.0.insert(metadata.component_id, path);
                world_sink
                    .metadata_reg
                    .insert(metadata.component_id, metadata);
            }
            OwnedPacket::Msg(m) if m.id == DumpMetadataResp::ID => {
                let metadata = m.parse::<DumpMetadataResp>()?;
                for item in metadata.component_metadata.into_iter() {
                    let id = item.component_id;
                    let path = ComponentPath::from_name(&item.name);
                    let path_changed = world_sink.path_reg.as_ref().0.get(&id) != Some(&path);
                    let meta_changed = world_sink.metadata_reg.as_ref().get(&id) != Some(&item);
                    // A reconnect clears the entities but keeps both registries.
                    let entity_missing = !world_sink.entity_map.0.contains_key(&path.id);
                    if path_changed || meta_changed || entity_missing {
                        ensure_component_path_hierarchy(
                            &mut world_sink.entity_map,
                            &mut world_sink.metadata_reg,
                            &mut world_sink.commands,
                            &path,
                            world_sink.db_components_root.as_ref().map(|r| **r),
                        );
                    }
                    if path_changed {
                        world_sink.path_reg.0.insert(id, path);
                    }
                    if meta_changed {
                        world_sink.metadata_reg.insert(id, item);
                    }
                }
                if *world_sink.db_config.as_ref() != metadata.db_config {
                    *world_sink.db_config = metadata.db_config.clone();
                    world_sink.commands.write_message(DbMessage::UpdateConfig);
                }
            }
            OwnedPacket::Msg(m) if m.id == LastUpdated::ID => {
                let m = m.parse::<LastUpdated>()?;
                // Keep LastUpdated monotonic on the client. In mixed/reconnect
                // conditions, out-of-order packets can otherwise move the
                // playback clock backward and cause visible pose flicker.
                if m.0 > world_sink.max_tick.0 {
                    *world_sink.max_tick = m;
                }
            }
            OwnedPacket::Msg(m) if m.id == DbConfig::ID => {
                let config = m.parse::<DbConfig>()?;
                world_sink.recording.0 = config.recording;
                world_sink.replay_policy.enabled = !config.recording;
                *world_sink.db_config = config;
                world_sink.commands.write_message(DbMessage::UpdateConfig);
            }
            OwnedPacket::Msg(m) if m.id == DumpSchemaResp::ID => {
                let dump_schema = m.parse::<DumpSchemaResp>()?;
                world_sink.schema_reg.0.extend(dump_schema.schemas);
            }
            OwnedPacket::Table(table) => {
                let _span = tracing::info_span!("impeller_table_sink").entered();
                let mut combined = TableCacheAndWorldSink {
                    pending_cache: &mut pending_cache_entries,
                    allowlist: allowlist.as_ref(),
                    tips: &mut tips,
                    world: &mut world_sink,
                };
                let _ = table.sink(vtable_registry, &mut combined)?;
            }
            OwnedPacket::Msg(m) if m.id == EarliestTimestamp::ID => {
                let new_earliest = m.parse::<EarliestTimestamp>()?;
                apply_earliest_timestamp(
                    &mut world_sink.earliest_timestamp,
                    &mut world_sink.current_timestamp,
                    new_earliest,
                );
            }
            OwnedPacket::Msg(m) if m.id == StreamTimestamp::ID => {
                let _ = m;
            }
            OwnedPacket::Msg(_) => {}
            OwnedPacket::TimeSeries(_) => {}
        }
        world_sink_state.apply(world);
    }
    if !pending_cache_entries.is_empty()
        && let Some(mut cache) = world.get_resource_mut::<TelemetryCache>()
    {
        for (cid, ts, val) in pending_cache_entries.drain(..) {
            cache.insert_live(cid, ts, val);
        }
    }
    if let Some(mut bp) = world.get_resource_mut::<SinkBackpressure>() {
        bp.saturated = saturated;
    }
    Ok(())
}

/// Apply a server `EarliestTimestamp` update.
///
/// On the first bound after reset (`earliest == MAX`), adopt the new earliest.
/// Snap the playhead to that earliest only when it is still uninitialized
/// (`CurrentTimestamp == EPOCH`) — soft reconnect preserves a non-EPOCH playhead.
pub(crate) fn apply_earliest_timestamp(
    earliest: &mut EarliestTimestamp,
    current: &mut CurrentTimestamp,
    new_earliest: EarliestTimestamp,
) {
    let is_first = earliest.0 == Timestamp(i64::MAX);
    if is_first {
        *earliest = new_earliest;
    } else if new_earliest.0 < earliest.0 {
        // Keep EarliestTimestamp monotonic (min) to avoid narrowing
        // the clamp window from stale/out-of-order updates.
        *earliest = new_earliest;
    }
    if is_first && current.0 == Timestamp::EPOCH {
        current.0 = new_earliest.0;
    }
}

pub fn sink(world: &mut World, world_sink_state: &mut SystemState<WorldSink>) {
    world.resource_scope(|world, mut packet_rx: Mut<PacketRx>| {
        world.resource_scope(|world, mut vtable_reg: Mut<HashMapRegistry>| {
            world.resource_scope(|world, mut packet_handlers: Mut<PacketHandlers>| {
                world.resource_scope(
                    |world, mut new_connection_handlers: Mut<NewConnectionHandlers>| {
                        if let Err(err) = sink_inner(
                            world,
                            &mut packet_rx,
                            &mut vtable_reg,
                            &mut packet_handlers,
                            &mut new_connection_handlers,
                            world_sink_state,
                        ) {
                            bevy::log::error!(?err, "sink failed")
                        }
                    },
                )
            })
        })
    })
}

#[derive(SystemParam)]
pub struct MsgSinkState<'w> {
    msg_rx: ResMut<'w, MsgPacketRx>,
}

pub fn msg_sink(world: &mut World, msg_sink_state: &mut SystemState<MsgSinkState>) {
    let sink_deadline = Instant::now() + Duration::from_millis(8);
    let mut count = 0;
    loop {
        if count > 2048 || (count >= 16 && Instant::now() > sink_deadline) {
            return;
        }
        let pkt = {
            let MsgSinkState { mut msg_rx } = msg_sink_state
                .get_mut(world)
                .expect("MsgSinkState params invalid");
            msg_rx.try_recv_pkt()
        };
        let Some(pkt) = pkt else {
            break;
        };
        count += 1;
        let pkt_id = match &pkt {
            OwnedPacket::Msg(m) => m.id,
            OwnedPacket::Table(table) => table.id,
            OwnedPacket::TimeSeries(time_series) => time_series.id,
        };
        let handler = world
            .get_resource_mut::<PacketIdHandlers>()
            .and_then(|mut handlers| handlers.remove(&pkt_id));
        if let Some(handler) = handler {
            if let Err(err) = world.run_system_with(handler, &pkt) {
                bevy::log::error!(?err, "msg packet id handler error");
            }
            if let Err(err) = world.unregister_system(handler) {
                bevy::log::error!(?err, "unregister packet handler error");
            }
        }
        let req_id = match &pkt {
            OwnedPacket::Msg(m) => m.req_id,
            OwnedPacket::Table(table) => table.req_id,
            OwnedPacket::TimeSeries(time_series) => time_series.req_id,
        };
        let handler = world
            .get_resource_mut::<MsgRequestIdHandlers>()
            .and_then(|mut handlers| handlers.remove(&req_id));
        if let Some(handler) = handler {
            match world.run_system_with(handler, &pkt) {
                Ok(completed) => {
                    if !completed {
                        world
                            .get_resource_mut::<MsgRequestIdHandlers>()
                            .and_then(|mut handlers| handlers.insert(req_id, handler));
                    } else if let Err(err) = world.unregister_system(handler) {
                        bevy::log::error!(?err, "unregister msg request id handler error");
                    }
                }
                Err(err) => {
                    bevy::log::error!(?err, "msg request id handler error");
                    if let Err(unreg) = world.unregister_system(handler) {
                        bevy::log::error!(?unreg, "unregister msg request id handler error");
                    }
                }
            }
        }
    }
}

#[allow(clippy::type_complexity)]
#[derive(Resource, Default, Deref, DerefMut)]
pub struct PacketIdHandlers(
    pub HashMap<PacketId, SystemId<InRef<'static, OwnedPacket<PacketGrantR>>, ()>>,
);

#[derive(Resource, Default, Deref, DerefMut)]
pub struct PacketHandlers(pub Vec<SystemId<PacketHandlerInput<'static>, ()>>);

/// Packet handlers invoked only on [`NewConnection`] packets, avoiding
/// per-packet exclusive-world system dispatches for reconnect-only work.
#[derive(Resource, Default, Deref, DerefMut)]
pub struct NewConnectionHandlers(pub Vec<SystemId<PacketHandlerInput<'static>, ()>>);

/// Reports whether the last [`sink`] drain hit its per-frame time or count
/// budget while packets remained queued.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SinkBackpressure {
    pub saturated: bool,
}

pub struct PacketHandlerInput<'a> {
    pub packet: &'a OwnedPacket<PacketGrantR>,
    pub registry: &'a HashMapRegistry,
}

impl bevy::prelude::SystemInput for PacketHandlerInput<'_> {
    type Param<'i> = PacketHandlerInput<'i>;

    type Inner<'i> = (&'i OwnedPacket<PacketGrantR>, &'i HashMapRegistry);

    fn wrap((packet, registry): Self::Inner<'_>) -> Self::Param<'_> {
        PacketHandlerInput { packet, registry }
    }
}

#[allow(clippy::type_complexity)]
#[derive(Resource, Default, Deref, DerefMut)]
pub struct RequestIdHandlers(
    pub HashMap<RequestId, SystemId<InRef<'static, OwnedPacket<PacketGrantR>>, bool>>,
);

#[allow(clippy::type_complexity)]
#[derive(Resource, Default, Deref, DerefMut)]
pub struct MsgRequestIdHandlers(
    pub HashMap<RequestId, SystemId<InRef<'static, OwnedPacket<PacketGrantR>>, bool>>,
);

type MsgReplySystemId = SystemId<InRef<'static, OwnedPacket<PacketGrantR>>, bool>;

/// Bounds memory when the DB stops answering; past them a request fails locally.
const MAX_QUEUED_REQUESTS: usize = 1024;
const MAX_QUEUED_REQUEST_BYTES: usize = 8 * 1024 * 1024;

#[derive(Default)]
pub struct PendingRequestQueue {
    pending: VecDeque<(LenPacket, MsgReplySystemId)>,
    bytes: usize,
}

impl PendingRequestQueue {
    /// Drops every queued request without calling its handler.
    pub fn cancel(&mut self, commands: &mut Commands) {
        for (_, handler) in self.pending.drain(..) {
            commands.unregister_system(handler);
        }
        self.bytes = 0;
    }

    fn enqueue(&mut self, request: LenPacket, system_id: MsgReplySystemId) -> bool {
        if self.pending.len() >= MAX_QUEUED_REQUESTS
            || request.inner.len() > MAX_QUEUED_REQUEST_BYTES - self.bytes
        {
            return false;
        }
        self.bytes += request.inner.len();
        self.pending.push_back((request, system_id));
        true
    }

    fn take_stale_series(&mut self) -> VecDeque<(LenPacket, MsgReplySystemId)> {
        let (stale, kept): (VecDeque<_>, VecDeque<_>) = std::mem::take(&mut self.pending)
            .into_iter()
            .partition(|(request, _)| {
                let id = [request.inner[5], request.inner[6]];
                id == GetTimeSeries::ID || id == impeller_wkt::GetTimeSeriesPredecessor::ID
            });
        self.pending = kept;
        self.bytes -= stale
            .iter()
            .map(|(request, _)| request.inner.len())
            .sum::<usize>();
        stale
    }

    fn take_all(&mut self) -> VecDeque<(LenPacket, MsgReplySystemId)> {
        self.bytes = 0;
        std::mem::take(&mut self.pending)
    }
}

/// Msg-connection requests waiting for a free request ID or outgoing channel room.
#[derive(Resource, Default, Deref, DerefMut)]
pub struct MsgRequestQueue(pub PendingRequestQueue);

/// Main-connection requests waiting for a free request ID or outgoing channel room.
#[derive(Resource, Default, Deref, DerefMut)]
pub struct RequestQueue(pub PendingRequestQueue);

/// A seek makes queued series reads stale. They fail locally so their callers
/// read the new position instead of waiting behind them; other queued
/// requests, such as schema and metadata reads, keep their order.
pub fn cancel_queued_series_requests(world: &mut World) {
    let mut stale = VecDeque::new();
    if let Some(mut queue) = world.get_resource_mut::<RequestQueue>() {
        stale.extend(queue.take_stale_series());
    }
    if let Some(mut queue) = world.get_resource_mut::<MsgRequestQueue>() {
        stale.extend(queue.take_stale_series());
    }
    if stale.is_empty() {
        return;
    }
    debug!(count = stale.len(), "seek canceled queued series reads");
    for (_, handler) in stale {
        world.commands().queue(move |world: &mut World| {
            fail_request(world, handler, "queued series request canceled by seek");
        });
    }
}

pub fn cancel_queued_requests(world: &mut World) {
    let mut handlers = VecDeque::new();
    if let Some(mut queue) = world.get_resource_mut::<RequestQueue>() {
        handlers.extend(queue.take_all());
    }
    if let Some(mut queue) = world.get_resource_mut::<MsgRequestQueue>() {
        handlers.extend(queue.take_all());
    }
    for (_, handler) in handlers {
        if let Err(err) = world.unregister_system(handler) {
            bevy::log::error!(?err, "failed to unregister queued request handler");
        }
    }
}

#[derive(Resource)]
pub struct MsgRequestIdAlloc(RequestId);

impl Default for MsgRequestIdAlloc {
    fn default() -> Self {
        Self(1)
    }
}

impl MsgRequestIdAlloc {
    pub fn alloc_next_id_avoiding(
        &mut self,
        occupied: &std::collections::HashSet<RequestId>,
    ) -> Option<RequestId> {
        for _ in 0..255 {
            self.0 = self.0.wrapping_add(1);
            if self.0 == 0 {
                self.0 = 1;
            }
            if !occupied.contains(&self.0) {
                return Some(self.0);
            }
        }
        None
    }
}

#[derive(Component, Default, DerefMut, Deref)]
pub struct ComponentValueMap(pub BTreeMap<ComponentId, ComponentValue>);

#[derive(Resource, Default, Deref, DerefMut)]
pub struct EntityMap(pub HashMap<ComponentId, Entity>);

#[derive(Resource, Default, Deref, DerefMut)]
pub struct ComponentMetadataRegistry(pub HashMap<ComponentId, ComponentMetadata>);

impl ComponentMetadataRegistry {
    #[inline(always)]
    pub fn get_metadata(&self, component_id: &ComponentId) -> Option<&ComponentMetadata> {
        self.get(component_id)
    }
}

#[derive(Resource, Default, Deref, DerefMut)]
pub struct ComponentSchemaRegistry(pub HashMap<ComponentId, Schema<Vec<u64>>>);

#[derive(Resource, Default, Deref, DerefMut)]
pub struct ComponentPathRegistry(pub HashMap<ComponentId, ComponentPath>);

#[derive(Component)]
pub struct DbComponentsRoot;

fn ensure_db_components_root(mut commands: Commands) {
    commands.spawn((DbComponentsRoot, Name::new("db components")));
}

#[derive(SystemParam)]
pub struct WorldSink<'w, 's> {
    commands: Commands<'w, 's>,
    entity_map: ResMut<'w, EntityMap>,
    metadata_reg: ResMut<'w, ComponentMetadataRegistry>,
    max_tick: ResMut<'w, LastUpdated>,
    earliest_timestamp: ResMut<'w, EarliestTimestamp>,
    recording: ResMut<'w, IsRecording>,
    replay_policy: ResMut<'w, ReplayCachePolicy>,
    current_timestamp: ResMut<'w, CurrentTimestamp>,
    schema_reg: ResMut<'w, ComponentSchemaRegistry>,
    path_reg: ResMut<'w, ComponentPathRegistry>,
    db_config: ResMut<'w, DbConfig>,
    // Optional: missing/duplicate root must not invalidate WorldSink.
    db_components_root: Option<Single<'w, 's, Entity, With<DbComponentsRoot>>>,
}

#[allow(clippy::needless_lifetimes)] // removing these lifetimes causes an internal compiler error, so here we are
fn try_insert_entity<'a, 'w, 's>(
    entity_map: &mut EntityMap,
    metadata_reg: &mut ComponentMetadataRegistry,
    commands: &'a mut Commands<'w, 's>,
    component_path: &ComponentPart,
) -> Option<(EntityCommands<'a>, bool)> {
    let component_id = component_path.id;
    if let Some(entity) = entity_map.get(&component_id) {
        let Ok(e) = commands.get_entity(*entity) else {
            return None;
        };
        Some((e, false))
    } else {
        let metadata = metadata_reg
            .entry(component_id)
            .or_insert_with(|| ComponentMetadata {
                component_id,
                name: component_path.name.to_string(),
                metadata: Default::default(),
            })
            .clone();
        let e = commands.spawn((
            component_id,
            ComponentValueMap::default(),
            metadata.clone(),
            Name::new(metadata.name.clone()),
        ));
        entity_map.insert(component_id, e.id());
        Some((e, true))
    }
}

/// Creates every segment of `path` and parents newly created ones under
/// `db_components_root` (or the previous segment).
///
/// Hierarchy is wired only for `newly_created` entities so later value packets
/// do not re-insert `ChildOf` and undo editor reparenting (e.g. GridCell under
/// BigSpaceRoot). Call this from metadata handlers so leaves are not orphaned:
/// metadata often creates the leaf before `apply_value` runs, which would make
/// `newly_created == false` in a value-only path loop.
///
/// When `db_components_root` is `None`, segments are still created but the
/// top-level entity is left parentless.
fn ensure_component_path_hierarchy(
    entity_map: &mut EntityMap,
    metadata_reg: &mut ComponentMetadataRegistry,
    commands: &mut Commands,
    path: &ComponentPath,
    db_components_root: Option<Entity>,
) {
    let mut last_entity: Option<Entity> = None;
    for part in path.path.iter() {
        let Some((mut e, newly_created)) =
            try_insert_entity(entity_map, metadata_reg, commands, part)
        else {
            continue;
        };
        if newly_created {
            if let Some(parent) = last_entity {
                e.insert(ChildOf(parent));
            } else if let Some(root) = db_components_root {
                e.insert(ChildOf(root));
            }
        }
        last_entity = Some(e.id());
    }
}

impl Decomponentize for WorldSink<'_, '_> {
    type Error = core::convert::Infallible;
    fn apply_value(
        &mut self,
        component_id: ComponentId,
        _view: ComponentView<'_>,
        _timestamp: Option<Timestamp>,
    ) -> Result<(), Infallible> {
        let Some(path) = self.path_reg.get(&component_id) else {
            return Ok(());
        };
        // The leaf's entity is created with its parents.
        if path
            .path
            .last()
            .is_some_and(|leaf| self.entity_map.contains_key(&leaf.id))
        {
            return Ok(());
        }
        let path = path.clone();

        ensure_component_path_hierarchy(
            &mut self.entity_map,
            &mut self.metadata_reg,
            &mut self.commands,
            &path,
            self.db_components_root.as_ref().map(|r| **r),
        );

        // ComponentValue and adapter writes (WorldPos, etc.) are handled
        // exclusively by apply_cached_data from the TelemetryCache.
        Ok(())
    }
}

#[derive(Resource, Debug, Deref, DerefMut)]
pub struct CurrentStreamId(pub StreamId);

impl CurrentStreamId {
    pub fn rand() -> CurrentStreamId {
        CurrentStreamId(fastrand::u64(..))
    }

    pub fn packet_id(&self) -> PacketId {
        self.0.to_le_bytes()[..2].try_into().unwrap()
    }
}

pub trait ComponentAdapter: Send + Sync {
    fn insert(
        &self,
        commands: &mut Commands,
        map: &mut EntityMap,
        component_id: ComponentId,
        value: ComponentView<'_>,
    );
}

#[derive(Resource, Deref, DerefMut, Default)]
pub struct ComponentAdapters(HashMap<ComponentId, Box<dyn ComponentAdapter>>);

pub struct StaticComponentAdapter<C>(PhantomData<C>);
impl<C> Default for StaticComponentAdapter<C> {
    fn default() -> Self {
        Self(Default::default())
    }
}

impl<C> ComponentAdapter for StaticComponentAdapter<C>
where
    C: impeller::component::Component + Decomponentize + Default + Component,
{
    fn insert(
        &self,
        commands: &mut Commands,
        entity_map: &mut EntityMap,
        component_id: ComponentId,
        value: ComponentView<'_>,
    ) {
        let mut val = C::default();
        let _ = val.apply_value(C::COMPONENT_ID, value, None);
        let mut e = if let Some(entity) = entity_map.0.get(&component_id) {
            let Ok(e) = commands.get_entity(*entity) else {
                return;
            };
            e
        } else {
            return;
        };
        e.insert(val);
    }
}

/// Adapter for DB components that mirror into a Bevy [`Resource`] instead of
/// an entity component (e.g. `SimulationTimeStep`). Since Bevy 0.19 resources
/// are unique components on dedicated entities, inserting a resource type onto
/// a regular entity would despawn the resource; write the resource directly.
pub struct ResourceComponentAdapter<R>(PhantomData<R>);
impl<R> Default for ResourceComponentAdapter<R> {
    fn default() -> Self {
        Self(Default::default())
    }
}

impl<R> ComponentAdapter for ResourceComponentAdapter<R>
where
    R: impeller::component::Component + Decomponentize + Default + Resource,
{
    fn insert(
        &self,
        commands: &mut Commands,
        _entity_map: &mut EntityMap,
        _component_id: ComponentId,
        value: ComponentView<'_>,
    ) {
        let mut val = R::default();
        let _ = val.apply_value(R::COMPONENT_ID, value, None);
        commands.insert_resource(val);
    }
}

pub trait AppExt {
    fn add_impeller_component<C>(&mut self) -> &mut Self
    where
        C: impeller::component::Component + Decomponentize + Default + Component;

    fn add_impeller_component_with_adapter<C>(
        &mut self,
        adapter: Box<dyn ComponentAdapter>,
    ) -> &mut Self
    where
        C: impeller::component::Component + Decomponentize + Default + Component;
}

impl AppExt for bevy::app::App {
    fn add_impeller_component<C>(&mut self) -> &mut Self
    where
        C: impeller::component::Component + Decomponentize + Default + Component,
    {
        self.add_impeller_component_with_adapter::<C>(Box::<StaticComponentAdapter<C>>::default())
    }

    fn add_impeller_component_with_adapter<C>(
        &mut self,
        adapter: Box<dyn ComponentAdapter>,
    ) -> &mut Self
    where
        C: impeller::component::Component + Decomponentize + Default + Component,
    {
        let mut map = self
            .world_mut()
            .get_resource_or_insert_with(ComponentAdapters::default);

        map.0.insert(C::COMPONENT_ID, adapter);
        self
    }
}

#[derive(Resource)]
pub struct RequestIdAlloc(RequestId);

impl Default for RequestIdAlloc {
    fn default() -> Self {
        // Start at 1 to avoid request ID 0, which is reserved for streaming
        RequestIdAlloc(1)
    }
}

impl RequestIdAlloc {
    pub fn alloc_next_id(&mut self) -> RequestId {
        self.0 = self.0.wrapping_add(1);
        if self.0 == 0 {
            self.0 = 1;
        }
        self.0
    }

    pub fn alloc_next_id_avoiding(
        &mut self,
        occupied: &std::collections::HashSet<RequestId>,
    ) -> Option<RequestId> {
        for _ in 0..255 {
            self.0 = self.0.wrapping_add(1);
            if self.0 == 0 {
                self.0 = 1;
            }
            if !occupied.contains(&self.0) {
                return Some(self.0);
            }
        }
        None
    }
}

pub struct DefaultAdaptersPlugin;

impl Plugin for DefaultAdaptersPlugin {
    fn build(&self, app: &mut bevy::prelude::App) {
        app.add_impeller_component::<WorldPos>();
        // `SimulationTimeStep` mirrors into the Bevy resource of the same
        // type rather than an entity component (resources are unique
        // components in Bevy 0.19, so inserting one on a regular entity
        // would despawn the resource entity).
        app.add_impeller_component_with_adapter::<impeller_wkt::SimulationTimeStep>(Box::<
            ResourceComponentAdapter<impeller_wkt::SimulationTimeStep>,
        >::default(
        ));
    }
}

pub struct ImpellerPlugin;

impl Plugin for ImpellerPlugin {
    fn build(&self, app: &mut bevy::prelude::App) {
        app.add_message::<DbMessage>()
            .init_resource::<PlaybackCacheLimits>()
            .init_resource::<ReplayCachePolicy>()
            .init_resource::<VisiblePrefetchState>()
            .add_plugins(DefaultAdaptersPlugin)
            .add_systems(bevy::prelude::Startup, ensure_db_components_root)
            .add_systems(
                bevy::prelude::Update,
                (
                    flush_request_queue,
                    flush_msg_request_queue,
                    fetch_sim_time_step,
                ),
            )
            // 0 means "rate not known yet". A non-zero seed would be
            // indistinguishable from a real rate: the previous 1 ms seed made
            // every unresolved connection report TPS 1000 and step the
            // playhead by 1 ms (#834). Consumers already treat a non-positive
            // step as unknown and degrade to `N/A` / inert step buttons.
            .insert_resource(impeller_wkt::SimulationTimeStep(0.0))
            .insert_resource(impeller_wkt::CurrentTimestamp(Timestamp::EPOCH))
            .insert_resource(impeller_wkt::LastUpdated(Timestamp(i64::MIN)))
            .insert_resource(impeller_wkt::EarliestTimestamp(Timestamp(i64::MAX)))
            .init_resource::<IsRecording>()
            .init_resource::<EntityMap>()
            .init_resource::<ComponentMetadataRegistry>()
            .init_resource::<ComponentSchemaRegistry>()
            .init_resource::<ComponentPathRegistry>()
            .init_resource::<HashMapRegistry>()
            .init_resource::<PacketIdHandlers>()
            .init_resource::<PacketHandlers>()
            .init_resource::<NewConnectionHandlers>()
            .init_resource::<SinkBackpressure>()
            .init_resource::<RequestIdHandlers>()
            .init_resource::<RequestIdAlloc>()
            .init_resource::<RequestQueue>()
            .init_resource::<MsgRequestIdHandlers>()
            .init_resource::<MsgRequestIdAlloc>()
            .init_resource::<MsgRequestQueue>()
            .init_resource::<DbConfig>()
            .init_resource::<TelemetryCache>()
            .init_resource::<BackfillState>()
            .init_resource::<SeriesStoreLoadState>()
            .init_resource::<SeriesFetchPriority>()
            .init_resource::<SimTimeStepFetch>();
        #[cfg(all(not(feature = "tcp"), not(target_family = "wasm")))]
        {
            let (packet_tx, packet_rx, _outgoing, _incoming) = channels::channels();
            let (msg_tx, msg_rx, _msg_outgoing, _msg_incoming) = channels::msg_channels();
            app.insert_resource(packet_tx)
                .insert_resource(packet_rx)
                .insert_resource(msg_tx)
                .insert_resource(msg_rx)
                .insert_resource(CurrentStreamId::rand())
                .insert_resource(ThreadConnectionStatus::new(ConnectionStatus::NoConnection))
                .add_systems(bevy::prelude::PreUpdate, (sink, msg_sink));
        }
    }
}

pub struct ReqHandlerCommand<S: System<In = InRef<'static, OwnedPacket<PacketGrantR>>, Out = ()>> {
    request: LenPacket,
    packet_id: PacketId,
    system: S,
}

impl<S> Command for ReqHandlerCommand<S>
where
    S: System<In = InRef<'static, OwnedPacket<PacketGrantR>>, Out = ()>,
{
    type Out = ();

    fn apply(self, world: &mut World) {
        let system_id = world.register_system(self.system);
        debug!("registered req handler {system_id:?}");
        let mut handlers = world
            .get_resource_mut::<PacketIdHandlers>()
            .expect("missing packet handlers");
        handlers.insert(self.packet_id, system_id);
        let tx = world
            .get_resource_mut::<PacketTx>()
            .expect("missing packet handlers");
        if let Err(err) = tx.0.try_send(Some(self.request)) {
            let mut handlers = world
                .get_resource_mut::<PacketIdHandlers>()
                .expect("missing packet handlers");
            handlers.remove(&self.packet_id);
            if let Err(unreg) = world.unregister_system(system_id) {
                bevy::log::error!(?unreg, "failed to unregister system after send failure");
            }
            bevy::log::warn!(?err, "failed to send msg");
        }
    }
}

pub struct ReplyHandlerCommand<
    S: System<In = InRef<'static, OwnedPacket<PacketGrantR>>, Out = bool>,
> {
    request: LenPacket,
    system: S,
}

impl<S> Command for ReplyHandlerCommand<S>
where
    S: System<In = InRef<'static, OwnedPacket<PacketGrantR>>, Out = bool>,
{
    type Out = ();

    fn apply(self, world: &mut World) {
        let system_id = world.register_system(self.system);

        debug!("registered reply handler {system_id:?}");
        let mut queue = world.resource_mut::<RequestQueue>();
        if !queue.enqueue(self.request, system_id) {
            bevy::log::warn!("main request queue is full; failing the request");
            fail_request(world, system_id, "main request queue capacity exceeded");
            return;
        }
        flush_request_queue(world);
    }
}

/// Answers a request that was never sent with a local [`ErrorResponse`], so its
/// caller takes the same path as for a refused request.
fn fail_request(world: &mut World, handler: MsgReplySystemId, description: &str) {
    use bbqueue::BBQueue;
    use bbqueue::traits::bbqhdl::BbqHandle;
    use bbqueue::traits::storage::BoxedSlice;
    use impeller_bbq::{AsyncArcQueueInner, PacketGrantW, RxExt};
    use std::sync::Arc;

    let error = (&ErrorResponse {
        description: description.into(),
    })
        .into_len_packet();
    let queue: AsyncArcQueueInner = Arc::new(BBQueue::new_with_storage(BoxedSlice::new(
        error.inner.len() + 64,
    )));
    let tx = queue.framed_producer::<usize>();
    let mut rx = queue.framed_consumer::<usize>();
    let grant = tx
        .grant(error.inner.len() + 8)
        .expect("local error packet fits");
    PacketGrantW::new(grant).commit_len_pkt(error);
    let packet = rx.try_recv_pkt().expect("valid local error packet");
    if let Err(err) = world.run_system_with(handler, &packet) {
        bevy::log::error!(?err, "local request error handler failed");
    }
    if let Err(err) = world.unregister_system(handler) {
        bevy::log::error!(?err, "failed to unregister request handler");
    }
}

pub fn flush_request_queue(world: &mut World) {
    loop {
        if world.resource::<RequestQueue>().pending.is_empty() {
            break;
        }
        let req_id = {
            let occupied = world
                .resource::<RequestIdHandlers>()
                .keys()
                .copied()
                .collect();
            world
                .resource_mut::<RequestIdAlloc>()
                .alloc_next_id_avoiding(&occupied)
        };
        let Some(req_id) = req_id else { break };
        let (request, handler) = world
            .resource_mut::<RequestQueue>()
            .pending
            .pop_front()
            .expect("nonempty queue");
        let bytes = request.inner.len();
        let packet = request.with_request_id(req_id);
        let sent = world
            .get_resource::<PacketTx>()
            .map(|tx| tx.0.try_send(Some(packet)));
        match sent {
            Some(Ok(())) => {
                world
                    .resource_mut::<RequestIdHandlers>()
                    .insert(req_id, handler);
            }
            Some(Err(err)) if err.is_full() => {
                let mut packet = err.into_inner().expect("queued request");
                packet.inner[7] = 0;
                world
                    .resource_mut::<RequestQueue>()
                    .pending
                    .push_front((packet, handler));
                break;
            }
            _ => {
                bevy::log::warn!("main connection is unavailable; failing a queued request");
                fail_request(world, handler, "main connection is unavailable");
            }
        }
        world.resource_mut::<RequestQueue>().bytes -= bytes;
    }
}

pub struct MsgReplyHandlerCommand<
    S: System<In = InRef<'static, OwnedPacket<PacketGrantR>>, Out = bool>,
> {
    request: LenPacket,
    system: S,
}

impl<S> Command for MsgReplyHandlerCommand<S>
where
    S: System<In = InRef<'static, OwnedPacket<PacketGrantR>>, Out = bool>,
{
    type Out = ();

    fn apply(self, world: &mut World) {
        let system_id = world.register_system(self.system);

        // TODO: This runs fairly often, and it registers a system each time. We
        // should look for a different way to do this.
        debug!("registered msg reply handler {system_id:?}");
        let mut queue = world.resource_mut::<MsgRequestQueue>();
        if !queue.enqueue(self.request, system_id) {
            bevy::log::warn!("msg request queue is full; failing the request");
            fail_request(world, system_id, "msg request queue capacity exceeded");
            return;
        }
        flush_msg_request_queue(world);
    }
}

pub fn flush_msg_request_queue(world: &mut World) {
    loop {
        if world.resource::<MsgRequestQueue>().pending.is_empty() {
            break;
        }
        let req_id = {
            let occupied = world
                .resource::<MsgRequestIdHandlers>()
                .keys()
                .copied()
                .collect();
            world
                .resource_mut::<MsgRequestIdAlloc>()
                .alloc_next_id_avoiding(&occupied)
        };
        let Some(req_id) = req_id else { break };
        let (request, handler) = world
            .resource_mut::<MsgRequestQueue>()
            .pending
            .pop_front()
            .expect("nonempty queue");
        let bytes = request.inner.len();
        let packet = request.with_request_id(req_id);
        let sent = world
            .get_resource::<MsgPacketTx>()
            .map(|tx| tx.0.try_send(Some(packet)));
        match sent {
            Some(Ok(())) => {
                world
                    .resource_mut::<MsgRequestIdHandlers>()
                    .insert(req_id, handler);
            }
            Some(Err(err)) if err.is_full() => {
                let mut packet = err.into_inner().expect("queued request");
                packet.inner[7] = 0;
                world
                    .resource_mut::<MsgRequestQueue>()
                    .pending
                    .push_front((packet, handler));
                break;
            }
            _ => {
                bevy::log::warn!("msg connection is unavailable; failing a queued request");
                fail_request(world, handler, "msg connection is unavailable");
            }
        }
        world.resource_mut::<MsgRequestQueue>().bytes -= bytes;
    }
}

pub trait CommandsExt {
    fn send_req_with_handler<S, M>(&mut self, msg: impl Msg, packet_id: PacketId, handler: S)
    where
        S: IntoSystem<InRef<'static, OwnedPacket<PacketGrantR>>, (), M>;

    fn send_req_reply<S, M: Msg + Request, Marker>(&mut self, msg: M, handler: S)
    where
        M::Reply<Slice<Vec<u8>>>: Msg + DeserializeOwned + 'static,
        S: IntoSystem<In<Result<M::Reply<Slice<Vec<u8>>>, ErrorResponse>>, bool, Marker>;

    fn send_req_reply_raw<S, M: Msg + Request, Marker>(&mut self, msg: M, handler: S)
    where
        S: IntoSystem<InRef<'static, OwnedPacket<PacketGrantR>>, bool, Marker>;

    fn send_msg_req_reply_raw<S, M: Msg + Request, Marker>(&mut self, msg: M, handler: S)
    where
        S: IntoSystem<InRef<'static, OwnedPacket<PacketGrantR>>, bool, Marker>;

    fn send_msg_req_reply<S, M: Msg + Request, Marker>(&mut self, msg: M, handler: S)
    where
        M::Reply<Slice<Vec<u8>>>: Msg + DeserializeOwned + 'static,
        S: IntoSystem<In<Result<M::Reply<Slice<Vec<u8>>>, ErrorResponse>>, bool, Marker>;
}

impl CommandsExt for Commands<'_, '_> {
    fn send_req_with_handler<S, M>(&mut self, msg: impl Msg, packet_id: PacketId, handler: S)
    where
        S: IntoSystem<InRef<'static, OwnedPacket<PacketGrantR>>, (), M>,
    {
        let system = S::into_system(handler);
        let cmd = ReqHandlerCommand {
            request: msg.into_len_packet(),
            packet_id,
            system,
        };
        self.queue(cmd);
    }

    fn send_req_reply<S, M: Msg + Request, Marker>(&mut self, msg: M, handler: S)
    where
        M::Reply<Slice<Vec<u8>>>: DeserializeOwned + Msg + 'static,
        S: IntoSystem<In<Result<M::Reply<Slice<Vec<u8>>>, ErrorResponse>>, bool, Marker>,
    {
        fn adapter<R: Msg + DeserializeOwned>(
            msg: InRef<OwnedPacket<PacketGrantR>>,
        ) -> Result<R, ErrorResponse> {
            match &*msg {
                OwnedPacket::Msg(m) if m.id == ErrorResponse::ID => {
                    let Ok(m) = m.parse::<ErrorResponse>() else {
                        return Err(ErrorResponse {
                            description: "parse failed".to_string(),
                        });
                    };
                    Err(m)
                }
                OwnedPacket::Msg(m) if m.id == R::ID => {
                    let Ok(m) = m.parse::<R>() else {
                        return Err(ErrorResponse {
                            description: "parse failed".to_string(),
                        });
                    };
                    Ok(m)
                }
                other => {
                    let desc = match other {
                        OwnedPacket::Msg(m) => {
                            format!("wrong msg type: got id={:?}, expected id={:?}", m.id, R::ID)
                        }
                        OwnedPacket::Table(_) => "wrong msg type: got Table".to_string(),
                        OwnedPacket::TimeSeries(_) => "wrong msg type: got TimeSeries".to_string(),
                    };
                    Err(ErrorResponse { description: desc })
                }
            }
        }
        let system = adapter::<M::Reply<Slice<Vec<u8>>>>.pipe(handler);
        let system = IntoSystem::into_system(system);

        let cmd = ReplyHandlerCommand {
            request: msg.into_len_packet(),
            system,
        };
        self.queue(cmd);
    }

    fn send_req_reply_raw<S, M: Msg + Request, Marker>(&mut self, msg: M, handler: S)
    where
        S: IntoSystem<InRef<'static, OwnedPacket<PacketGrantR>>, bool, Marker>,
    {
        let system = IntoSystem::into_system(handler);

        let cmd = ReplyHandlerCommand {
            request: msg.into_len_packet(),
            system,
        };
        self.queue(cmd);
    }

    fn send_msg_req_reply_raw<S, M: Msg + Request, Marker>(&mut self, msg: M, handler: S)
    where
        S: IntoSystem<InRef<'static, OwnedPacket<PacketGrantR>>, bool, Marker>,
    {
        let system = IntoSystem::into_system(handler);
        let cmd = MsgReplyHandlerCommand {
            request: msg.into_len_packet(),
            system,
        };
        self.queue(cmd);
    }

    fn send_msg_req_reply<S, M: Msg + Request, Marker>(&mut self, msg: M, handler: S)
    where
        M::Reply<Slice<Vec<u8>>>: DeserializeOwned + Msg + 'static,
        S: IntoSystem<In<Result<M::Reply<Slice<Vec<u8>>>, ErrorResponse>>, bool, Marker>,
    {
        fn adapter<R: Msg + DeserializeOwned>(
            msg: InRef<OwnedPacket<PacketGrantR>>,
        ) -> Result<R, ErrorResponse> {
            match &*msg {
                OwnedPacket::Msg(m) if m.id == ErrorResponse::ID => {
                    let Ok(m) = m.parse::<ErrorResponse>() else {
                        return Err(ErrorResponse {
                            description: "parse failed".to_string(),
                        });
                    };
                    Err(m)
                }
                OwnedPacket::Msg(m) if m.id == R::ID => {
                    let Ok(m) = m.parse::<R>() else {
                        return Err(ErrorResponse {
                            description: "parse failed".to_string(),
                        });
                    };
                    Ok(m)
                }
                other => {
                    let desc = match other {
                        OwnedPacket::Msg(m) => {
                            format!("wrong msg type: got id={:?}, expected id={:?}", m.id, R::ID)
                        }
                        OwnedPacket::Table(_) => "wrong msg type: got Table".to_string(),
                        OwnedPacket::TimeSeries(_) => "wrong msg type: got TimeSeries".to_string(),
                    };
                    Err(ErrorResponse { description: desc })
                }
            }
        }
        let system = adapter::<M::Reply<Slice<Vec<u8>>>>.pipe(handler);
        let system = IntoSystem::into_system(system);
        let cmd = MsgReplyHandlerCommand {
            request: msg.into_len_packet(),
            system,
        };
        self.queue(cmd);
    }
}

/// Component-filtered clients defer `Stream` to the per-connection handshake.
pub(crate) fn connection_packets(
    stream_id: StreamId,
    component_filtered: bool,
) -> impl Iterator<Item = LenPacket> {
    new_connection_packets(stream_id)
        .filter(move |packet| !component_filtered || packet.as_packet().header.id != Stream::ID)
}

/// Packets that open a component-filtered client's live stream. A supporting
/// DB gets an empty allowlist first so the stream starts with no components;
/// older DBs get a plain unfiltered stream, since they either ignore an empty
/// filter or persist the filter message as telemetry.
pub(crate) fn component_filtered_stream_handshake(
    stream_id: StreamId,
    config: &DbConfig,
) -> Vec<LenPacket> {
    let mut packets = Vec::with_capacity(2);
    if config.supports_exact_stream_filter() {
        packets.push(
            SetStreamFilter {
                id: stream_id,
                component_ids: Vec::new(),
                frequency: None,
            }
            .into_len_packet(),
        );
    }
    packets.push(
        Stream {
            behavior: StreamBehavior::RealTimeBatched,
            id: stream_id,
        }
        .into_len_packet(),
    );
    packets
}

pub fn new_connection_packets(stream_id: StreamId) -> impl Iterator<Item = LenPacket> {
    [
        // RealTimeBatched delivers all component data whenever new data
        // arrives (batched per last_updated change).  For recorded DBs this
        // sends one table then blocks — historical data is loaded via
        // GetTimeSeries backfill (triggered after DumpMetadata).
        Stream {
            behavior: StreamBehavior::RealTimeBatched,
            id: stream_id,
        }
        .into_len_packet(),
        GetEarliestTimestamp.into_len_packet(),
        DumpMetadata.into_len_packet(),
        GetDbSettings.into_len_packet(),
        SubscribeLastUpdated.into_len_packet(),
        DumpSchema.into_len_packet(),
    ]
    .into_iter()
}

/// Per-connection `SetStreamFilter` support for component-filtered clients.
/// Present only when the client opts into component filtering.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComponentFilteredStream {
    /// Bumped on every `NewConnection`.
    pub connection: u64,
    /// `None` until this connection's `DbConfig` arrives.
    pub supported: Option<bool>,
}

fn track_component_filter_support(
    world: &mut World,
    pkt: &OwnedPacket<PacketGrantR>,
) -> Result<(), impeller::error::Error> {
    let OwnedPacket::Msg(m) = pkt else {
        return Ok(());
    };
    let Some(mut state) = world.get_resource_mut::<ComponentFilteredStream>() else {
        return Ok(());
    };
    if m.id == NewConnection::ID {
        state.connection += 1;
        state.supported = None;
        return Ok(());
    }
    if m.id != DbConfig::ID || state.supported.is_some() {
        return Ok(());
    }
    let supported = m.parse::<DbConfig>()?.supports_exact_stream_filter();
    state.supported = Some(supported);
    if !supported {
        bevy::log::warn!(
            "DB does not support component-filtered streams; streaming all components"
        );
    }
    Ok(())
}

/// Initial packets for the msg TCP connection. Returns empty; main connection
/// handles DumpMetadata, Stream, and subscriptions.
pub fn msg_connection_packets(_stream_id: StreamId) -> impl Iterator<Item = LenPacket> {
    std::iter::empty()
}

pub trait ComponentValueExt {
    fn indexed_iter_mut<'i>(
        &'i mut self,
    ) -> Box<dyn Iterator<Item = (&'i smallvec::SmallVec<[usize; 4]>, ElementValueMut<'i>)> + 'i>;
}
impl ComponentValueExt for ComponentValue {
    fn indexed_iter_mut<'i>(
        &'i mut self,
    ) -> Box<dyn Iterator<Item = (&'i smallvec::SmallVec<[usize; 4]>, ElementValueMut<'i>)> + 'i>
    {
        match self {
            ComponentValue::U8(array) => Box::new(
                array
                    .indexed_iter_mut()
                    .map(|(i, x)| (i, ElementValueMut::U8(x))),
            ),
            ComponentValue::U16(array) => Box::new(
                array
                    .indexed_iter_mut()
                    .map(|(i, x)| (i, ElementValueMut::U16(x))),
            ),
            ComponentValue::U32(array) => Box::new(
                array
                    .indexed_iter_mut()
                    .map(|(i, x)| (i, ElementValueMut::U32(x))),
            ),
            ComponentValue::U64(array) => Box::new(
                array
                    .indexed_iter_mut()
                    .map(|(i, x)| (i, ElementValueMut::U64(x))),
            ),
            ComponentValue::I8(array) => Box::new(
                array
                    .indexed_iter_mut()
                    .map(|(i, x)| (i, ElementValueMut::I8(x))),
            ),
            ComponentValue::I16(array) => Box::new(
                array
                    .indexed_iter_mut()
                    .map(|(i, x)| (i, ElementValueMut::I16(x))),
            ),
            ComponentValue::I32(array) => Box::new(
                array
                    .indexed_iter_mut()
                    .map(|(i, x)| (i, ElementValueMut::I32(x))),
            ),
            ComponentValue::I64(array) => Box::new(
                array
                    .indexed_iter_mut()
                    .map(|(i, x)| (i, ElementValueMut::I64(x))),
            ),
            ComponentValue::Bool(array) => Box::new(
                array
                    .indexed_iter_mut()
                    .map(|(i, x)| (i, ElementValueMut::Bool(x))),
            ),
            ComponentValue::F32(array) => Box::new(
                array
                    .indexed_iter_mut()
                    .map(|(i, x)| (i, ElementValueMut::F32(x))),
            ),
            ComponentValue::F64(array) => Box::new(
                array
                    .indexed_iter_mut()
                    .map(|(i, x)| (i, ElementValueMut::F64(x))),
            ),
        }
    }
}

#[cfg(test)]
mod earliest_timestamp_tests {
    use super::*;

    #[test]
    fn first_earliest_snaps_epoch_playhead() {
        let mut earliest = EarliestTimestamp(Timestamp(i64::MAX));
        let mut current = CurrentTimestamp(Timestamp::EPOCH);
        apply_earliest_timestamp(
            &mut earliest,
            &mut current,
            EarliestTimestamp(Timestamp(1_000)),
        );
        assert_eq!(earliest.0, Timestamp(1_000));
        assert_eq!(current.0, Timestamp(1_000));
    }

    #[test]
    fn first_earliest_preserves_non_epoch_playhead() {
        let mut earliest = EarliestTimestamp(Timestamp(i64::MAX));
        let mut current = CurrentTimestamp(Timestamp(5_000));
        apply_earliest_timestamp(
            &mut earliest,
            &mut current,
            EarliestTimestamp(Timestamp(1_000)),
        );
        assert_eq!(earliest.0, Timestamp(1_000));
        assert_eq!(current.0, Timestamp(5_000));
    }

    #[test]
    fn later_earliest_is_monotonic_min_without_moving_playhead() {
        let mut earliest = EarliestTimestamp(Timestamp(2_000));
        let mut current = CurrentTimestamp(Timestamp(5_000));
        apply_earliest_timestamp(
            &mut earliest,
            &mut current,
            EarliestTimestamp(Timestamp(1_500)),
        );
        assert_eq!(earliest.0, Timestamp(1_500));
        assert_eq!(current.0, Timestamp(5_000));
        apply_earliest_timestamp(
            &mut earliest,
            &mut current,
            EarliestTimestamp(Timestamp(3_000)),
        );
        assert_eq!(earliest.0, Timestamp(1_500));
        assert_eq!(current.0, Timestamp(5_000));
    }
}

#[cfg(test)]
mod sim_time_step_tests {
    use super::*;
    use impeller::types::PrimType;

    fn scalar_schema() -> Schema<Vec<u64>> {
        Schema::new(PrimType::F64, [0usize; 0]).expect("schema")
    }

    #[test]
    fn resolves_pair_id_from_path_registry() {
        let pair = ComponentPath::from_name("Globals.simulation_time_step");
        let pair_id = pair.id;
        let mut path_reg = ComponentPathRegistry::default();
        path_reg.0.insert(pair_id, pair);
        let mut schema_reg = ComponentSchemaRegistry::default();
        schema_reg.0.insert(pair_id, scalar_schema());

        assert_eq!(
            sim_time_step_component_ids(&path_reg, &schema_reg),
            vec![pair_id]
        );
    }

    #[test]
    fn a_leftover_leaf_entry_does_not_shadow_the_pair_id() {
        // The leaf is what a previous connection left behind; the pair id is
        // what this recording uses. Asking only the leaf would draw empty
        // replies until the retry budget ran out, and the declared rate would
        // never land.
        let pair = ComponentPath::from_name("Globals.simulation_time_step");
        let pair_id = pair.id;
        let leaf =
            <impeller_wkt::SimulationTimeStep as impeller::component::Component>::COMPONENT_ID;
        let mut path_reg = ComponentPathRegistry::default();
        path_reg.0.insert(pair_id, pair);
        let mut schema_reg = ComponentSchemaRegistry::default();
        schema_reg.0.insert(pair_id, scalar_schema());
        schema_reg.0.insert(leaf, scalar_schema());

        let ids = sim_time_step_component_ids(&path_reg, &schema_reg);

        assert!(ids.contains(&pair_id));
        assert!(ids.contains(&leaf));
        assert_eq!(ids.len(), 2, "each id must be asked exactly once");
    }

    #[test]
    fn retry_is_paced_then_exhausted() {
        let mut attempts = Attempts::default();
        assert!(attempts.is_due());

        attempts.record();
        assert!(!attempts.is_due(), "retry must wait out the interval");

        attempts.last = Some(Instant::now() - SIM_TIME_STEP_RETRY_INTERVAL * 2);
        assert!(
            attempts.is_due(),
            "a dropped reply handler must not latch the fetch"
        );

        attempts.count = SIM_TIME_STEP_MAX_ATTEMPTS;
        assert!(!attempts.is_due());
        assert!(attempts.exhausted());
    }

    #[test]
    fn rearm_reopens_a_resolved_fetch() {
        let mut fetch = SimTimeStepFetch {
            source: SimTimeStepSource::Declared,
            best_estimate_micros: Some(8_333),
            ..Default::default()
        };
        assert_eq!(fetch.source(), SimTimeStepSource::Declared);

        let mut time_step = impeller_wkt::SimulationTimeStep(0.008333);
        rearm_sim_time_step(&mut fetch, &mut time_step);

        assert_eq!(fetch.source(), SimTimeStepSource::Unknown);
        assert_eq!(fetch.best_estimate_micros, None);
        assert_eq!(
            time_step.0, 0.0,
            "the previous recording's rate must not outlive its resolution state"
        );
    }

    #[test]
    fn a_rearm_disowns_a_fetch_in_flight() {
        let mut fetch = SimTimeStepFetch::default();
        let in_flight = fetch.generation;
        assert!(fetch.accepts(in_flight));

        let mut time_step = impeller_wkt::SimulationTimeStep(0.008333);
        rearm_sim_time_step(&mut fetch, &mut time_step);

        assert!(
            !fetch.accepts(in_flight),
            "cancelling handlers cannot reach a request still in the command queue"
        );
        assert!(fetch.accepts(fetch.generation));
    }

    #[test]
    fn estimate_keeps_the_finest_spacing() {
        let mut fetch = SimTimeStepFetch::default();
        assert_eq!(fetch.record_estimate(8_333), Some(0.008333));
        assert_eq!(
            fetch.record_estimate(5_000_000),
            None,
            "a slow component must not coarsen the step"
        );
        assert_eq!(fetch.record_estimate(125), Some(0.000125));
        assert_eq!(fetch.record_estimate(125), None, "equal is no improvement");
        assert_eq!(fetch.record_estimate(0), None);
        assert_eq!(fetch.source(), SimTimeStepSource::Estimated);
    }

    #[test]
    fn no_id_until_a_schema_is_known() {
        let pair = ComponentPath::from_name("Globals.simulation_time_step");
        let pair_id = pair.id;
        let mut path_reg = ComponentPathRegistry::default();
        path_reg.0.insert(pair_id, pair);

        assert!(
            sim_time_step_component_ids(&path_reg, &ComponentSchemaRegistry::default()).is_empty()
        );
    }
}

#[cfg(test)]
mod series_store_allowlist_tests {
    use super::*;
    use impeller::types::PrimType;
    use std::collections::HashSet;

    #[test]
    #[should_panic(expected = "live stream filter update failed: outgoing packet queue is full")]
    fn required_send_panics_when_queue_is_full() {
        let (tx, _rx) = thingbuf::mpsc::channel::<Option<LenPacket>>(1);
        let tx = PacketTx(tx);
        tx.send_required(GetDbSettings.into_len_packet(), "live stream filter update");
        tx.send_required(GetDbSettings.into_len_packet(), "live stream filter update");
    }

    #[test]
    #[should_panic(expected = "live stream filter update failed: outgoing packet queue is closed")]
    fn required_send_panics_when_queue_is_closed() {
        let (tx, rx) = thingbuf::mpsc::channel::<Option<LenPacket>>(1);
        drop(rx);
        PacketTx(tx).send_required(GetDbSettings.into_len_packet(), "live stream filter update");
    }

    #[test]
    fn default_connection_opens_stream_without_a_filter() {
        let packets: Vec<_> = new_connection_packets(42).collect();
        assert_eq!(packets[0].as_packet().header.id, Stream::ID);
    }

    #[test]
    fn backfill_candidates_only_allowlisted_with_schema() {
        let allow: HashSet<ComponentId> = [ComponentId(1), ComponentId(2)].into_iter().collect();
        let mut schema_reg = ComponentSchemaRegistry::default();
        schema_reg.0.insert(
            ComponentId(1),
            Schema::new(PrimType::F64, [1usize]).expect("schema"),
        );
        // ComponentId(2) allowlisted but no schema — excluded.
        // ComponentId(3) has schema but not allowlisted — excluded.
        schema_reg.0.insert(
            ComponentId(3),
            Schema::new(PrimType::F64, [1usize]).expect("schema"),
        );

        let candidates = series_store_backfill_candidates(&allow, &schema_reg);
        assert_eq!(candidates, vec![ComponentId(1)]);
    }

    #[test]
    fn empty_allowlist_yields_no_backfill_candidates() {
        let allow = HashSet::new();
        let mut schema_reg = ComponentSchemaRegistry::default();
        schema_reg.0.insert(
            ComponentId(1),
            Schema::new(PrimType::F64, [1usize]).expect("schema"),
        );
        assert!(series_store_backfill_candidates(&allow, &schema_reg).is_empty());
    }

    fn sample(cache: &mut TelemetryCache, id: ComponentId, micros: i64) {
        cache.insert(
            id,
            Timestamp(micros),
            ComponentValue::F64(nox::array![1.0f64].to_dyn()),
        );
    }

    #[test]
    fn drop_before_keeps_the_held_sample_of_every_series() {
        let moving = ComponentId(1);
        let still = ComponentId(2);
        let mut cache = TelemetryCache::default();
        sample(&mut cache, still, 0);
        for second in 0..5 {
            sample(&mut cache, moving, second * 1_000_000);
        }

        cache.drop_before(Timestamp(3_500_000));

        let times = |id| -> Vec<i64> {
            let series = cache.series(&id).expect("series kept");
            series.keys().map(|ts| ts.0).collect()
        };
        assert_eq!(times(moving), [3_000_000, 4_000_000]);
        assert_eq!(times(still), [0]);
    }

    #[test]
    fn sample_neighbours_need_coverage_to_vouch_for_the_gap() {
        let id = ComponentId(7);
        let mut cache = TelemetryCache::default();
        for micros in [100i64, 200, 300] {
            sample(&mut cache, id, micros);
        }

        // Samples present but nothing declared covered: the DB may hold more.
        assert_eq!(cache.next_sample_after(&id, Timestamp(100)), None);
        assert_eq!(cache.prev_sample_before(&id, Timestamp(300)), None);

        cache.mark_covered(id, Timestamp(100), Timestamp(301));
        assert_eq!(
            cache.next_sample_after(&id, Timestamp(100)),
            Some(Timestamp(200))
        );
        assert_eq!(
            cache.prev_sample_before(&id, Timestamp(300)),
            Some(Timestamp(200))
        );
        // Strictly after / strictly before, and the ends have no neighbour.
        assert_eq!(cache.next_sample_after(&id, Timestamp(300)), None);
        assert_eq!(cache.prev_sample_before(&id, Timestamp(100)), None);
    }

    #[test]
    fn subscribed_sample_takes_the_nearest_boundary() {
        let fast = ComponentId(1);
        let slow = ComponentId(2);
        let unsubscribed = ComponentId(3);
        let mut cache = TelemetryCache::default();
        for micros in [0i64, 10, 20, 30] {
            sample(&mut cache, fast, micros);
        }
        for micros in [0i64, 30] {
            sample(&mut cache, slow, micros);
        }
        for micros in [0i64, 5] {
            sample(&mut cache, unsubscribed, micros);
        }
        for id in [fast, slow, unsubscribed] {
            cache.mark_covered(id, Timestamp(0), Timestamp(31));
        }

        let priority = SeriesFetchPriority {
            high: [fast, slow].into_iter().collect(),
        };

        // The fast series decides, and the unsubscribed one is ignored even
        // though its sample at 5 is nearer.
        assert_eq!(
            next_subscribed_sample(&cache, &priority, Timestamp(0)),
            Some(Timestamp(10))
        );
        assert_eq!(
            prev_subscribed_sample(&cache, &priority, Timestamp(30)),
            Some(Timestamp(20))
        );
        assert_eq!(
            next_subscribed_sample(&cache, &SeriesFetchPriority::default(), Timestamp(0)),
            None,
            "nothing subscribed leaves the caller to fall back"
        );
    }

    // Anders' scenario (PR #861): under partial backfill, mixed coverage can make
    // a frame step jump farther than a nearer known sample. With the playhead at
    // 0, a 1 kHz series holds a sample at 999 µs but only [0, 1) is covered, and
    // a slow series is covered out to its sample at 5000 µs. The uncovered 999
    // is not trusted as adjacent — the DB may hold something before it — so the
    // step lands on 5000. The nominal step is only the fallback when no series
    // can answer; it does not cap the jump. Once the fast gap is covered, 999
    // wins again.
    #[test]
    fn mixed_coverage_prefers_the_vouched_boundary_over_a_nearer_uncovered_sample() {
        let fast = ComponentId(1);
        let slow = ComponentId(2);
        let mut cache = TelemetryCache::default();

        // Fast series: a sample sits at 999 µs but only [0, 1) is covered, so
        // the span up to it is not vouched.
        sample(&mut cache, fast, 0);
        sample(&mut cache, fast, 999);
        cache.mark_covered(fast, Timestamp(0), Timestamp(1));

        // Slow series: covered out to a boundary at 5000 µs.
        sample(&mut cache, slow, 0);
        sample(&mut cache, slow, 5000);
        cache.mark_covered(slow, Timestamp(0), Timestamp(5001));

        let priority = SeriesFetchPriority {
            high: [fast, slow].into_iter().collect(),
        };

        // The uncovered fast sample at 999 is skipped; the vouched slow
        // boundary at 5000 is chosen even though it is farther away.
        assert_eq!(
            next_subscribed_sample(&cache, &priority, Timestamp(0)),
            Some(Timestamp(5000))
        );

        // Once the fast gap is covered, its nearer sample wins.
        cache.mark_covered(fast, Timestamp(1), Timestamp(1000));
        assert_eq!(
            next_subscribed_sample(&cache, &priority, Timestamp(0)),
            Some(Timestamp(999))
        );
    }

    // Coverage seam regression (PR #861): backfill pages are requested
    // sequentially from the previous page's `last_ts + 1`. Recording each
    // page's coverage from its requested `page_start` (via
    // `backfill_page_coverage`) rather than its first returned sample keeps the
    // spans contiguous, so frame stepping crosses the boundary between pages of
    // a sparse series instead of stalling at every chunk.
    #[test]
    fn sequential_backfill_pages_leave_no_coverage_seam() {
        let id = ComponentId(1);
        let mut cache = TelemetryCache::default();

        // Page 1: requested from series start, samples 1 ms apart.
        for micros in [0i64, 1000, 2000] {
            sample(&mut cache, id, micros);
        }
        let (start, end) = backfill_page_coverage(Timestamp(i64::MIN), Timestamp(2000));
        cache.mark_covered(id, start, end);

        // Page 2: requested from the previous page's last_ts + 1 (2001), even
        // though its first sample lands later at 3000 µs.
        for micros in [3000i64, 4000] {
            sample(&mut cache, id, micros);
        }
        let (start, end) = backfill_page_coverage(Timestamp(2001), Timestamp(4000));
        cache.mark_covered(id, start, end);

        // Stepping crosses the page boundary: 2000 (end of page 1) -> 3000
        // (start of page 2). With per-sample cover starts the seam
        // [2001, 3000) would be unvouched and this would be `None`.
        assert_eq!(
            cache.next_sample_after(&id, Timestamp(2000)),
            Some(Timestamp(3000))
        );
        assert_eq!(
            cache.prev_sample_before(&id, Timestamp(3000)),
            Some(Timestamp(2000))
        );
        assert_eq!(
            cache.next_sample_after(&id, Timestamp(3000)),
            Some(Timestamp(4000))
        );
    }

    #[test]
    fn remove_series_drops_samples_and_coverage() {
        let mut cache = TelemetryCache::default();
        let id = ComponentId(42);
        cache.insert(
            id,
            Timestamp(1),
            ComponentValue::F64(nox::array![1.0f64].to_dyn()),
        );
        cache.mark_covered(id, Timestamp(1), Timestamp(2));
        assert!(cache.has_series(&id));
        cache.remove_series(&id);
        assert!(!cache.has_series(&id));
        assert!(!cache.is_covered(&id, &(Timestamp(1)..Timestamp(2))));
    }

    #[test]
    fn a_live_rewrite_of_the_newest_sample_wins() {
        use nox::ArrayBuf;
        let id = ComponentId(7);
        let value = |v: f64| ComponentValue::F64(nox::array![v].to_dyn());
        let at = |cache: &TelemetryCache, ts: i64| match cache.get_at_or_before(&id, Timestamp(ts))
        {
            Some(ComponentValue::F64(array)) => array.buf.as_buf()[0],
            other => panic!("{other:?}"),
        };
        let mut cache = TelemetryCache::default();
        // Initial state, then the first tick at the same timestamp, then nothing.
        cache.insert_live(id, Timestamp(0), value(0.0));
        let seen = cache.revision(&id);
        cache.insert_live(id, Timestamp(0), value(1.0));
        assert_eq!(at(&cache, 500), 1.0);
        assert_eq!(cache.changed_since(&id, seen), Some(Timestamp(0)));

        // The stream resends the newest sample with every table.
        let (seen, generation) = (cache.revision(&id), cache.generation());
        cache.insert_live(id, Timestamp(0), value(1.0));
        cache.insert_live(id, Timestamp(0), value(f64::NAN));
        let (nan, nan_generation) = (cache.revision(&id), cache.generation());
        cache.insert_live(id, Timestamp(0), value(f64::NAN));
        assert_eq!(
            (cache.revision(&id), cache.generation()),
            (nan, nan_generation)
        );
        assert_ne!((nan, nan_generation), (seen, generation));

        // Backfill still never replaces, and neither does live behind the tip.
        cache.insert(id, Timestamp(0), value(5.0));
        assert!(at(&cache, 0).is_nan());
        cache.insert_live(id, Timestamp(100), value(2.0));
        cache.insert_live(id, Timestamp(0), value(6.0));
        assert!(at(&cache, 0).is_nan());
        assert_eq!(at(&cache, 100), 2.0);
    }

    #[test]
    fn live_tips_pass_new_values_but_not_resends() {
        let id = ComponentId(7);
        let mut tips = LiveTips::default();
        assert!(tips.advance(id, Timestamp(0), &[0]));
        assert!(!tips.advance(id, Timestamp(0), &[0]), "resend");
        assert!(tips.advance(id, Timestamp(0), &[1]), "same time, new value");
        assert!(!tips.advance(id, Timestamp(0), &[1]), "resend");
        assert!(tips.advance(id, Timestamp(5), &[1]), "new time");
    }

    #[test]
    fn insert_batch_records_single_revision_at_oldest_new_sample() {
        let id = ComponentId(77);
        let value = |v: f64| ComponentValue::F64(nox::array![v].to_dyn());
        let mut cache = TelemetryCache::default();

        // Seed initial samples including a couple at the start of the upcoming page.
        cache.insert(id, Timestamp(100), value(1.0));
        cache.insert(id, Timestamp(101), value(2.0));
        let seen = cache.revision(&id);

        // Large batch exceeding SERIES_REVISION_LOG_LEN (256) with leading duplicates.
        let total = SERIES_REVISION_LOG_LEN * 4;
        let inserted = cache.insert_batch(
            id,
            (100..(100 + total as i64)).map(|t| (Timestamp(t), value(t as f64))),
        );
        assert_eq!(inserted, total - 2);
        // Single revision bump at the oldest *newly inserted* timestamp (102, not 100 or i64::MIN).
        assert_eq!(cache.changed_since(&id, seen), Some(Timestamp(102)));

        // Re-inserting an all-duplicate batch must leave revision unchanged.
        let after = cache.revision(&id);
        let dup_inserted = cache.insert_batch(
            id,
            (100..(100 + total as i64)).map(|t| (Timestamp(t), value(t as f64))),
        );
        assert_eq!(dup_inserted, 0);
        assert_eq!(cache.revision(&id), after);
        assert_eq!(cache.changed_since(&id, after), None);

        // Out-of-order batch records the minimum newly-inserted timestamp.
        let before_ooo = cache.revision(&id);
        let ooo_inserted = cache.insert_batch(
            id,
            [
                (Timestamp(5000), value(5.0)),
                (Timestamp(50), value(0.5)),
                (Timestamp(2000), value(2.0)),
            ],
        );
        assert_eq!(ooo_inserted, 3);
        assert_eq!(cache.changed_since(&id, before_ooo), Some(Timestamp(50)));
    }

    #[test]
    fn try_insert_batch_bumps_revision_for_partial_inserts_before_error() {
        let id = ComponentId(78);
        let value = |v: f64| ComponentValue::F64(nox::array![v].to_dyn());
        let mut cache = TelemetryCache::default();
        let seen = cache.revision(&id);

        let res: Result<usize, &str> = cache.try_insert_batch(
            id,
            [
                Ok((Timestamp(20), value(2.0))),
                Ok((Timestamp(10), value(1.0))),
                Err("bad sample"),
                Ok((Timestamp(5), value(0.5))),
            ],
        );
        assert_eq!(res, Err("bad sample"));
        assert_eq!(cache.changed_since(&id, seen), Some(Timestamp(10)));
        assert!(cache.get_at_or_before(&id, Timestamp(5)).is_none());
    }

    #[test]
    fn live_insert_allowed_only_when_in_allowlist() {
        let allow: HashSet<ComponentId> = [ComponentId(1)].into_iter().collect();
        let mut pending = Vec::new();
        for (cid, ts) in [
            (ComponentId(1), Timestamp(10)),
            (ComponentId(2), Timestamp(11)),
        ] {
            if allow.contains(&cid) {
                pending.push((cid, ts, ComponentValue::F64(nox::array![0.0f64].to_dyn())));
            }
        }
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].0, ComponentId(1));
    }
}

#[cfg(test)]
mod db_components_hierarchy_tests {
    use super::*;
    use bevy::ecs::system::RunSystemOnce;
    use bevy::prelude::App;

    fn parent_of(world: &World, entity: Entity) -> Option<Entity> {
        world.get::<ChildOf>(entity).map(|c| c.0)
    }

    #[test]
    fn single_segment_path_parents_under_db_root() {
        let mut app = App::new();
        let root = app
            .world_mut()
            .spawn((DbComponentsRoot, Name::new("db components")))
            .id();
        app.world_mut().insert_resource(EntityMap::default());
        app.world_mut()
            .insert_resource(ComponentMetadataRegistry::default());

        let path = ComponentPath::from_name("position");
        app.world_mut()
            .run_system_once(
                move |mut commands: Commands,
                      mut entity_map: ResMut<EntityMap>,
                      mut metadata_reg: ResMut<ComponentMetadataRegistry>| {
                    ensure_component_path_hierarchy(
                        &mut entity_map,
                        &mut metadata_reg,
                        &mut commands,
                        &path,
                        Some(root),
                    );
                },
            )
            .unwrap();

        let leaf_id = ComponentPath::from_name("position").id;
        let leaf = *app.world().resource::<EntityMap>().get(&leaf_id).unwrap();
        assert_eq!(parent_of(app.world(), leaf), Some(root));
    }

    #[test]
    fn nested_path_wires_full_chain_under_db_root() {
        let mut app = App::new();
        let root = app
            .world_mut()
            .spawn((DbComponentsRoot, Name::new("db components")))
            .id();
        app.world_mut().insert_resource(EntityMap::default());
        app.world_mut()
            .insert_resource(ComponentMetadataRegistry::default());

        let path = ComponentPath::from_name("a.b.c");
        app.world_mut()
            .run_system_once(
                move |mut commands: Commands,
                      mut entity_map: ResMut<EntityMap>,
                      mut metadata_reg: ResMut<ComponentMetadataRegistry>| {
                    ensure_component_path_hierarchy(
                        &mut entity_map,
                        &mut metadata_reg,
                        &mut commands,
                        &path,
                        Some(root),
                    );
                },
            )
            .unwrap();

        let a = *app
            .world()
            .resource::<EntityMap>()
            .get(&ComponentPart::new("a").id)
            .unwrap();
        let ab = *app
            .world()
            .resource::<EntityMap>()
            .get(&ComponentPart::new("a.b").id)
            .unwrap();
        let abc = *app
            .world()
            .resource::<EntityMap>()
            .get(&ComponentPart::new("a.b.c").id)
            .unwrap();

        assert_eq!(parent_of(app.world(), a), Some(root));
        assert_eq!(parent_of(app.world(), ab), Some(a));
        assert_eq!(parent_of(app.world(), abc), Some(ab));
    }

    #[test]
    fn second_call_does_not_reparent_existing_entities() {
        let mut app = App::new();
        let root = app
            .world_mut()
            .spawn((DbComponentsRoot, Name::new("db components")))
            .id();
        let other_parent = app.world_mut().spawn_empty().id();
        app.world_mut().insert_resource(EntityMap::default());
        app.world_mut()
            .insert_resource(ComponentMetadataRegistry::default());

        let path = ComponentPath::from_name("solo");
        app.world_mut()
            .run_system_once(
                move |mut commands: Commands,
                      mut entity_map: ResMut<EntityMap>,
                      mut metadata_reg: ResMut<ComponentMetadataRegistry>| {
                    ensure_component_path_hierarchy(
                        &mut entity_map,
                        &mut metadata_reg,
                        &mut commands,
                        &path,
                        Some(root),
                    );
                },
            )
            .unwrap();

        let leaf_id = ComponentPath::from_name("solo").id;
        let leaf = *app.world().resource::<EntityMap>().get(&leaf_id).unwrap();
        app.world_mut()
            .entity_mut(leaf)
            .insert(ChildOf(other_parent));

        let path = ComponentPath::from_name("solo");
        app.world_mut()
            .run_system_once(
                move |mut commands: Commands,
                      mut entity_map: ResMut<EntityMap>,
                      mut metadata_reg: ResMut<ComponentMetadataRegistry>| {
                    ensure_component_path_hierarchy(
                        &mut entity_map,
                        &mut metadata_reg,
                        &mut commands,
                        &path,
                        Some(root),
                    );
                },
            )
            .unwrap();

        assert_eq!(parent_of(app.world(), leaf), Some(other_parent));
    }

    #[test]
    fn leaf_created_before_hierarchy_stays_orphaned_without_metadata_helper() {
        // Documents the bug: creating only the leaf first, then running the
        // hierarchy helper, leaves the leaf without ChildOf because it is not
        // newly_created. Metadata handlers must call ensure_component_path_hierarchy
        // (full path) instead of try_insert_entity(leaf) alone.
        let mut app = App::new();
        let root = app
            .world_mut()
            .spawn((DbComponentsRoot, Name::new("db components")))
            .id();
        app.world_mut().insert_resource(EntityMap::default());
        app.world_mut()
            .insert_resource(ComponentMetadataRegistry::default());

        let path = ComponentPath::from_name("x.y");
        let leaf_part = path.path.last().unwrap().clone();
        app.world_mut()
            .run_system_once(
                move |mut commands: Commands,
                      mut entity_map: ResMut<EntityMap>,
                      mut metadata_reg: ResMut<ComponentMetadataRegistry>| {
                    let _ = try_insert_entity(
                        &mut entity_map,
                        &mut metadata_reg,
                        &mut commands,
                        &leaf_part,
                    );
                },
            )
            .unwrap();

        let path = ComponentPath::from_name("x.y");
        app.world_mut()
            .run_system_once(
                move |mut commands: Commands,
                      mut entity_map: ResMut<EntityMap>,
                      mut metadata_reg: ResMut<ComponentMetadataRegistry>| {
                    ensure_component_path_hierarchy(
                        &mut entity_map,
                        &mut metadata_reg,
                        &mut commands,
                        &path,
                        Some(root),
                    );
                },
            )
            .unwrap();

        let y = *app
            .world()
            .resource::<EntityMap>()
            .get(&ComponentPart::new("x.y").id)
            .unwrap();
        let x = *app
            .world()
            .resource::<EntityMap>()
            .get(&ComponentPart::new("x").id)
            .unwrap();
        assert_eq!(parent_of(app.world(), x), Some(root));
        // Leaf was pre-created, so hierarchy helper must not invent a parent.
        assert_eq!(parent_of(app.world(), y), None);
    }
}

#[cfg(test)]
mod request_queue_tests {
    use super::*;

    #[derive(Resource, Default)]
    struct Replies(Vec<(usize, bool)>);

    fn world(capacity: usize) -> (World, thingbuf::mpsc::Receiver<Option<LenPacket>>) {
        let mut world = World::new();
        let (tx, rx) = thingbuf::mpsc::channel(capacity);
        world.insert_resource(PacketTx(tx));
        world.init_resource::<RequestQueue>();
        world.init_resource::<RequestIdHandlers>();
        world.init_resource::<RequestIdAlloc>();
        world.init_resource::<VisiblePrefetchState>();
        world.init_resource::<Replies>();
        (world, rx)
    }

    fn submit(world: &mut World, request: LenPacket, tag: usize) {
        ReplyHandlerCommand {
            request,
            system: IntoSystem::into_system(
                move |pkt: InRef<OwnedPacket<PacketGrantR>>, mut replies: ResMut<Replies>| {
                    replies.0.push((
                        tag,
                        matches!(&*pkt, OwnedPacket::Msg(m) if m.id == ErrorResponse::ID),
                    ));
                    true
                },
            ),
        }
        .apply(world);
    }

    fn schema() -> LenPacket {
        (&DumpSchema).into_len_packet()
    }

    #[test]
    fn request_queue_retains_burst_and_drains_as_replies_release_ids() {
        let (mut world, rx) = world(4096);
        for tag in 0..260 {
            submit(&mut world, schema(), tag);
        }
        assert_eq!(world.resource::<RequestIdHandlers>().len(), 255);
        assert_eq!(world.resource::<RequestQueue>().pending.len(), 5);
        let mut ids = std::collections::HashSet::new();
        let mut received = 0;
        while received < 260 {
            while let Ok(Some(packet)) = rx.try_recv() {
                let id = packet.inner[7];
                assert_ne!(id, 0);
                assert!(ids.insert(id), "reused an ID before its reply");
                received += 1;
            }
            for id in ids.drain() {
                let handler = world
                    .resource_mut::<RequestIdHandlers>()
                    .remove(&id)
                    .unwrap();
                // An error reply also completes a request (as refused SQL does).
                fail_request(&mut world, handler, "server refused query");
            }
            flush_request_queue(&mut world);
        }
        assert!(world.resource::<RequestQueue>().pending.is_empty());
        assert_eq!(world.resource::<RequestQueue>().bytes, 0);
        assert!(world.resource::<RequestIdHandlers>().is_empty());
        assert_eq!(world.resource::<Replies>().0.len(), 260);
        assert_eq!(
            world
                .resource::<Replies>()
                .0
                .iter()
                .map(|(tag, _)| *tag)
                .collect::<std::collections::HashSet<_>>()
                .len(),
            260
        );
    }

    #[test]
    fn request_queue_retries_a_full_outgoing_channel_without_losing_handler() {
        let (mut world, rx) = world(1);
        submit(&mut world, schema(), 0);
        submit(&mut world, schema(), 1);
        assert_eq!(world.resource::<RequestQueue>().pending.len(), 1);
        assert_eq!(world.resource::<RequestIdHandlers>().len(), 1);
        rx.try_recv().unwrap();
        flush_request_queue(&mut world);
        assert!(rx.try_recv().is_ok());
        assert!(world.resource::<RequestQueue>().pending.is_empty());
        assert_eq!(world.resource::<RequestIdHandlers>().len(), 2);
        assert!(world.resource::<Replies>().0.is_empty());
    }

    #[test]
    fn request_queue_failure_rearms_real_anchor_prefetch() {
        use bevy::ecs::system::RunSystemOnce;

        let (mut world, _rx) = world(1);
        let (msg_tx, msg_rx) = thingbuf::mpsc::channel(1);
        drop(msg_rx);
        world.insert_resource(MsgPacketTx(msg_tx));
        world.init_resource::<MsgRequestQueue>();
        world.init_resource::<MsgRequestIdHandlers>();
        world.init_resource::<MsgRequestIdAlloc>();
        world.init_resource::<TelemetryCache>();
        world.init_resource::<ComponentSchemaRegistry>();
        world.init_resource::<SeriesFetchPriority>();
        let id = ComponentId(42);
        world.resource_mut::<SeriesFetchPriority>().high.insert(id);
        world
            .run_system_once(
                move |cache: Res<TelemetryCache>,
                      mut prefetch: ResMut<VisiblePrefetchState>,
                      mut commands: Commands| {
                    assert!(prefetch::prefetch_hold_anchor(
                        id,
                        Timestamp(20),
                        &cache,
                        &mut prefetch,
                        &mut commands
                    ));
                },
            )
            .unwrap();
        let key = PrefetchKey::Anchor {
            component_id: id,
            start: 20,
        };
        assert!(matches!(
            world.resource::<VisiblePrefetchState>().requests.get(&key),
            Some(PrefetchRequestState::RetryAt(_))
        ));
        assert!(world.resource::<MsgRequestIdHandlers>().is_empty());
        assert!(world.resource::<MsgRequestQueue>().pending.is_empty());
    }

    #[test]
    fn msg_request_queue_seek_cancels_series_reads_and_keeps_other_requests() {
        let (mut world, _rx) = world(4096);
        let (msg_tx, _msg_rx) = thingbuf::mpsc::channel(4096);
        world.insert_resource(MsgPacketTx(msg_tx));
        world.init_resource::<MsgRequestQueue>();
        world.init_resource::<MsgRequestIdHandlers>();
        world.init_resource::<MsgRequestIdAlloc>();

        let submit_msg = |world: &mut World, request: LenPacket, tag: usize| {
            MsgReplyHandlerCommand {
                request,
                system: IntoSystem::into_system(
                    move |pkt: InRef<OwnedPacket<PacketGrantR>>, mut replies: ResMut<Replies>| {
                        replies.0.push((
                            tag,
                            matches!(&*pkt, OwnedPacket::Msg(m) if m.id == ErrorResponse::ID),
                        ));
                        true
                    },
                ),
            }
            .apply(world);
        };

        for tag in 0..255 {
            submit_msg(&mut world, schema(), tag);
        }
        let series = (&GetTimeSeries {
            id: [0, 0],
            range: Timestamp(0)..Timestamp(10),
            component_id: ComponentId(1),
            limit: Some(16),
        })
            .into_len_packet();
        submit_msg(&mut world, series, 255);
        submit_msg(&mut world, schema(), 256);

        cancel_queued_series_requests(&mut world);
        world.flush();

        assert_eq!(world.resource::<MsgRequestQueue>().pending.len(), 1);
        assert_eq!(world.resource::<Replies>().0, vec![(255, true)]);
    }

    #[test]
    fn request_queue_bounds_packet_bytes() {
        let (mut world, _rx) = world(1);
        let mut oversized = schema();
        oversized.inner.resize(MAX_QUEUED_REQUEST_BYTES + 1, 0);
        submit(&mut world, oversized, 0);
        assert_eq!(world.resource::<Replies>().0, vec![(0, true)]);
        assert_eq!(world.resource::<RequestQueue>().bytes, 0);
        assert!(world.resource::<RequestIdHandlers>().is_empty());
    }

    #[test]
    fn request_queue_reports_closed_channel_and_capacity_errors_to_callers() {
        let (mut world, rx) = world(4096);
        for tag in 0..255 + MAX_QUEUED_REQUESTS + 1 {
            submit(&mut world, schema(), tag);
        }
        assert_eq!(
            world.resource::<RequestQueue>().pending.len(),
            MAX_QUEUED_REQUESTS
        );
        assert_eq!(
            world.resource::<Replies>().0,
            vec![(255 + MAX_QUEUED_REQUESTS, true)]
        );
        drop(rx);
        // Release a wire ID, then the disconnected transport must fail every queued callback.
        let id = *world.resource::<RequestIdHandlers>().keys().next().unwrap();
        let handler = world
            .resource_mut::<RequestIdHandlers>()
            .remove(&id)
            .unwrap();
        world.unregister_system(handler).unwrap();
        flush_request_queue(&mut world);
        assert!(world.resource::<RequestQueue>().pending.is_empty());
        assert_eq!(world.resource::<RequestQueue>().bytes, 0);
        assert_eq!(world.resource::<Replies>().0.len(), MAX_QUEUED_REQUESTS + 1);
        assert!(
            world
                .resource::<Replies>()
                .0
                .iter()
                .all(|(_, error)| *error)
        );
    }

    #[test]
    fn request_queue_seek_fails_series_reads_and_keeps_other_requests_in_order() {
        let (mut world, _rx) = world(4096);
        for tag in 0..255 {
            submit(&mut world, schema(), tag);
        }
        let anchor = |timestamp| {
            (&impeller_wkt::GetTimeSeriesPredecessor {
                id: [0, 0],
                timestamp: Timestamp(timestamp),
                component_id: ComponentId(1),
            })
                .into_len_packet()
        };
        submit(&mut world, anchor(20), 255);
        submit(&mut world, schema(), 256);
        submit(&mut world, anchor(30), 257);
        submit(&mut world, schema(), 258);
        let kept_bytes = 2 * schema().inner.len();
        cancel_queued_series_requests(&mut world);
        world.flush();
        let queue = world.resource::<RequestQueue>();
        assert_eq!(queue.pending.len(), 2);
        assert_eq!(queue.bytes, kept_bytes);
        assert_eq!(
            world.resource::<Replies>().0,
            vec![(255, true), (257, true)]
        );

        let newest = queue.pending[1].1;
        let id = *world.resource::<RequestIdHandlers>().keys().next().unwrap();
        let handler = world
            .resource_mut::<RequestIdHandlers>()
            .remove(&id)
            .unwrap();
        world.unregister_system(handler).unwrap();
        flush_request_queue(&mut world);
        let queue = world.resource::<RequestQueue>();
        assert_eq!(queue.pending.len(), 1);
        assert_eq!(
            queue.pending[0].1, newest,
            "the oldest kept request goes first"
        );
    }

    #[test]
    fn request_queue_reconnect_drops_queued_requests_without_replies() {
        let (mut world, _rx) = world(4096);
        for tag in 0..257 {
            submit(&mut world, schema(), tag);
        }
        let handlers: Vec<_> = world
            .resource::<RequestQueue>()
            .pending
            .iter()
            .map(|(_, handler)| *handler)
            .collect();
        assert_eq!(handlers.len(), 2);
        cancel_queued_requests(&mut world);
        assert!(world.resource::<RequestQueue>().pending.is_empty());
        assert_eq!(world.resource::<RequestQueue>().bytes, 0);
        assert!(
            handlers
                .iter()
                .all(|h| world.unregister_system(*h).is_err())
        );
        assert!(world.resource::<Replies>().0.is_empty());
        assert_eq!(world.resource::<RequestIdHandlers>().len(), 255);
    }
}
