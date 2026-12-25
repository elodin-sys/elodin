//! EQL expressions evaluated at a chosen database time.
//!
//! Overlays follow the picture on screen and readouts can hold a filter's last
//! match, so both sample `TelemetryCache` instead of the playhead's live values.

use bevy::prelude::Query;
use bevy_geo_frames::GeoContext;
use impeller::types::{ComponentId, Timestamp};
use impeller_bevy::{EntityMap, SeriesRevision, TelemetryCache};
use impeller_wkt::ComponentValue;

use super::gauges::collect_component_ids;
use crate::EqlContext;
use crate::object_3d::{CompiledExpr, compile_eql_expr_with_geo, component_buf_as_f64_vec};

#[derive(Clone, Copy)]
pub struct SampleSource<'a> {
    pub entity_map: &'a EntityMap,
    /// Live values, which stand in only until a component's series is cached.
    pub values: &'a Query<'a, 'a, &'static ComponentValue>,
    pub cache: &'a TelemetryCache,
}

/// Samples a filter search tests per call, under a millisecond's worth.
const MAX_TESTS_PER_CALL: usize = 2_000;

/// A schematic's `max_age_ms` in database microseconds.
pub fn max_age_us(max_age_ms: Option<u64>) -> Option<i64> {
    max_age_ms.map(|ms| i64::try_from(ms.saturating_mul(1_000)).unwrap_or(i64::MAX))
}

#[derive(Default)]
enum SlotExpr {
    /// Retried until the components it names arrive.
    #[default]
    Pending,
    /// `$now`: the evaluation time in seconds.
    Now,
    Compiled(CompiledExpr),
}

#[derive(Default)]
pub struct EqlSlot {
    eql: String,
    expr: SlotExpr,
    /// Components read by the expression, in source order.
    pub ids: Vec<ComponentId>,
    scan: Option<FilterScan>,
}

impl EqlSlot {
    pub fn new(eql: &str) -> Self {
        Self {
            eql: eql.trim().to_string(),
            ..Default::default()
        }
    }

    pub fn compile(&mut self, eql_ctx: &EqlContext, geo_ctx: &GeoContext) {
        if !matches!(self.expr, SlotExpr::Pending) {
            return;
        }
        if self.eql == "$now" {
            self.expr = SlotExpr::Now;
            return;
        }
        let Ok(expr) = eql_ctx.0.parse_str(&self.eql) else {
            return;
        };
        let mut ids = Vec::new();
        collect_component_ids(&expr, &mut ids);
        if let Ok(compiled) = compile_eql_expr_with_geo(expr, geo_ctx) {
            self.expr = SlotExpr::Compiled(compiled);
            self.ids = ids;
        }
    }

    /// Every value of the expression at `time`, flattened. `None` while an input
    /// has no sample at or before `time`, or none within `max_age_us` of it.
    pub fn values(
        &self,
        src: SampleSource,
        time: Timestamp,
        max_age_us: Option<i64>,
    ) -> Option<Vec<f64>> {
        let expr = match &self.expr {
            SlotExpr::Pending => return None,
            SlotExpr::Now => return Some(vec![time.0 as f64 * 1e-6]),
            SlotExpr::Compiled(expr) => expr,
        };
        for id in &self.ids {
            match src.cache.sample_at_or_before(id, time) {
                Some((sampled, _)) if within(sampled, time, max_age_us) => {}
                None if max_age_us.is_none() && !src.cache.has_series(id) => {}
                _ => return None,
            }
        }
        let value = expr
            .execute_at(src.entity_map, src.values, src.cache, time)
            .ok()?;
        component_buf_as_f64_vec(&value).ok()
    }

    /// The first value, when finite.
    pub fn scalar(
        &self,
        src: SampleSource,
        time: Timestamp,
        max_age_us: Option<i64>,
    ) -> Option<f64> {
        self.values(src, time, max_age_us)?
            .first()
            .copied()
            .filter(|v| v.is_finite())
    }

    /// The one rule for every gate (`active`, `filter_eql`, …): first value > 0.
    pub fn is_on(&self, src: SampleSource, time: Timestamp, max_age_us: Option<i64>) -> bool {
        self.scalar(src, time, max_age_us).is_some_and(|v| v > 0.0)
    }

    /// Newest input sample behind the value at `time`.
    pub fn newest_input(
        &self,
        cache: &TelemetryCache,
        time: Timestamp,
        max_age_us: Option<i64>,
    ) -> Option<Timestamp> {
        let mut newest = None;
        for id in &self.ids {
            let (sampled, _) = cache
                .sample_at_or_before(id, time)
                .filter(|(sampled, _)| within(*sampled, time, max_age_us))?;
            newest = newest.max(Some(sampled));
        }
        newest
    }

    /// Last moment at or before `time` that the expression was on. Each sample
    /// holds until the next, because simulations only record changes.
    pub fn last_on(
        &mut self,
        src: SampleSource,
        time: Timestamp,
        max_age_us: Option<i64>,
    ) -> Option<Timestamp> {
        if self.ids.is_empty() {
            return self.is_on(src, time, None).then_some(time);
        }
        let from = max_age_us.map_or(i64::MIN, |max| time.0.saturating_sub(max));
        let inputs: Vec<_> = self
            .ids
            .iter()
            .map(|id| InputState::now(src.cache, id))
            .collect();
        // A filter with no match yet would otherwise re-test the whole recording
        // on every UI frame.
        let seen = self.scan.take();
        let seen = seen.map(|scan| scan.after_changes(src.cache, &self.ids, &inputs));
        let (seen, previous) = match seen {
            Some(scan) if scan.stale && scan.finished(from) => (None, scan.on.then_some(scan.low)),
            Some(scan) => {
                let previous = scan.previous;
                (Some(scan), previous)
            }
            None => (None, None),
        };

        let mut scan = FilterScan {
            low: from,
            through: time.0,
            on: false,
            stale: false,
            previous,
            inputs,
        };
        let mut cursor = time.0;
        let mut tests_left = MAX_TESTS_PER_CALL;
        while let Some(sampled) = self
            .ids
            .iter()
            .filter_map(|id| src.cache.sample_at_or_before(id, Timestamp(cursor)))
            .map(|(sampled, _)| sampled.0)
            .max()
            .filter(|&sampled| sampled >= from)
        {
            if let Some(seen) = &seen
                && (seen.low..=seen.through).contains(&sampled)
            {
                scan.through = scan.through.max(seen.through);
                scan.stale = seen.stale;
                if seen.finished(from) {
                    (scan.low, scan.on) = (seen.low, seen.on);
                    break;
                }
                cursor = seen.low - 1;
                continue;
            }
            if tests_left == 0 {
                scan.low = cursor.saturating_add(1);
                break;
            }
            tests_left -= 1;
            if self.is_on(src, Timestamp(sampled), max_age_us) {
                (scan.low, scan.on) = (sampled, true);
                break;
            }
            let Some(before) = sampled.checked_sub(1) else {
                break;
            };
            cursor = before;
        }
        let on_at = if scan.on {
            Some(scan.low)
        } else if scan.finished(from) {
            None
        } else {
            scan.previous
                .filter(|&at| at <= time.0 && self.is_on(src, Timestamp(at), max_age_us))
        };
        self.scan = Some(scan);
        let on_at = Timestamp(on_at.filter(|&at| at >= from)?);
        let next = self
            .ids
            .iter()
            .filter_map(|id| src.cache.sample_after(id, on_at))
            .map(|(next, _)| next)
            .min();
        Some(match next {
            Some(next) if next <= time => Timestamp(next.0 - 1),
            _ => time,
        })
    }
}

fn within(sampled: Timestamp, time: Timestamp, max_age_us: Option<i64>) -> bool {
    max_age_us.is_none_or(|max| time.0.saturating_sub(sampled.0) <= max)
}

#[derive(Clone)]
struct InputState {
    revision: SeriesRevision,
    /// Live samples append without a new revision. `i64::MIN` without a series.
    newest: i64,
}

impl InputState {
    fn now(cache: &TelemetryCache, id: &ComponentId) -> Self {
        Self {
            revision: cache.revision(id),
            newest: cache
                .series(id)
                .and_then(|series| series.last_key_value())
                .map_or(i64::MIN, |(newest, _)| newest.0),
        }
    }
}

/// An [`EqlSlot::last_on`] search, newest sample first: the filter was off at
/// every input sample in `low..=through`, except at `low` itself when `on`.
#[derive(Clone)]
struct FilterScan {
    low: i64,
    through: i64,
    on: bool,
    /// Older history changed underneath. Finish anyway, then search again:
    /// restarting for every backfill page would never get to the end.
    stale: bool,
    /// Answer of the last finished search, given until this one finishes.
    previous: Option<i64>,
    inputs: Vec<InputState>,
}

impl FilterScan {
    fn finished(&self, from: i64) -> bool {
        self.on || self.low <= from
    }

    /// Drops what cache changes since this scan made untrue, or marks it stale
    /// when they start below it.
    fn after_changes(
        mut self,
        cache: &TelemetryCache,
        ids: &[ComponentId],
        now: &[InputState],
    ) -> Self {
        for ((id, then), now) in ids.iter().zip(&self.inputs).zip(now) {
            let appended = (then.newest != now.newest).then(|| then.newest.min(now.newest));
            let rewritten = cache
                .changed_since(id, then.revision)
                .map(|changed| changed.0.saturating_sub(1));
            for intact in [appended, rewritten].into_iter().flatten() {
                if intact < self.low {
                    self.stale = true;
                } else {
                    self.through = self.through.min(intact);
                }
            }
        }
        self
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use bevy::ecs::system::SystemState;
    use bevy::prelude::World;
    use impeller::schema::Schema;
    use impeller::types::PrimType;

    use super::*;

    pub(crate) fn f64s(values: &[f64]) -> ComponentValue {
        ComponentValue::F64(
            nox::Array::from_shape_vec(smallvec::smallvec![values.len()], values.to_vec()).unwrap(),
        )
    }

    pub(crate) fn context(components: &[(&str, PrimType, usize)]) -> EqlContext {
        EqlContext(eql::Context::from_leaves(
            components.iter().map(|(name, ty, len)| {
                Arc::new(eql::Component::new(
                    name.to_string(),
                    ComponentId::new(name),
                    Schema::new(*ty, [*len]).unwrap(),
                ))
            }),
            Timestamp(0),
            Timestamp(10_000),
        ))
    }

    pub(crate) fn slot(eql: &str, eql_ctx: &EqlContext) -> EqlSlot {
        let mut slot = EqlSlot::new(eql);
        slot.compile(eql_ctx, &GeoContext::default());
        assert!(!matches!(slot.expr, SlotExpr::Pending), "{eql} compiles");
        slot
    }

    /// Runs `test` against `cache` and the given live values.
    pub(crate) fn with_source(
        cache: &TelemetryCache,
        live: &[(&str, ComponentValue)],
        test: impl FnOnce(SampleSource),
    ) {
        with_live(live, |entity_map, values| {
            test(SampleSource {
                entity_map,
                values,
                cache,
            })
        });
    }

    fn with_live(
        live: &[(&str, ComponentValue)],
        test: impl FnOnce(&EntityMap, &Query<&'static ComponentValue>),
    ) {
        let mut world = World::new();
        let entity_map =
            EntityMap(HashMap::from_iter(live.iter().map(|(name, value)| {
                (ComponentId::new(name), world.spawn(value.clone()).id())
            })));
        let mut state: SystemState<Query<&'static ComponentValue>> = SystemState::new(&mut world);
        test(&entity_map, &state.get(&world).unwrap());
    }

    #[test]
    fn every_expression_form_samples_the_requested_time() {
        let ctx = context(&[("d.px", PrimType::F64, 2), ("d.k", PrimType::F64, 1)]);
        let (px, k) = (ComponentId::new("d.px"), ComponentId::new("d.k"));
        let mut cache = TelemetryCache::default();
        cache.insert(px, Timestamp(1_000), f64s(&[100.0, 200.0]));
        cache.insert(px, Timestamp(5_000), f64s(&[900.0, 900.0]));
        cache.insert(k, Timestamp(500), f64s(&[2.0]));

        // The live value is the playhead's, which must not leak into the past.
        with_source(&cache, &[("d.px", f64s(&[900.0, 900.0]))], |src| {
            for (eql, expected) in [
                ("d.px", vec![100.0, 200.0]),
                ("d.px[1]", vec![200.0]),
                ("(d.px[1], d.k)", vec![200.0, 2.0]),
                ("d.px * d.k", vec![200.0, 400.0]),
                ("d.px[0] - 1", vec![99.0]),
                ("d.px.cast(f32)", vec![100.0, 200.0]),
            ] {
                assert_eq!(
                    slot(eql, &ctx).values(src, Timestamp(1_500), None),
                    Some(expected),
                    "{eql}"
                );
            }
            let px = slot("d.px", &ctx);
            assert_eq!(px.values(src, Timestamp(999), None), None, "before data");
            assert_eq!(px.values(src, Timestamp(1_500), Some(499)), None, "stale");
            assert!(px.values(src, Timestamp(1_500), Some(500)).is_some());
        });
    }

    #[test]
    fn live_values_stand_in_only_until_the_series_is_cached() {
        let ctx = context(&[("d.k", PrimType::F64, 1)]);
        let live = [("d.k", f64s(&[7.0]))];
        let k = slot("d.k", &ctx);
        let mut cache = TelemetryCache::default();
        with_source(&cache, &live, |src| {
            assert_eq!(k.values(src, Timestamp(10), None), Some(vec![7.0]));
            assert_eq!(k.values(src, Timestamp(10), Some(100)), None);
        });
        cache.insert(ComponentId::new("d.k"), Timestamp(50), f64s(&[1.0]));
        with_source(&cache, &live, |src| {
            assert_eq!(k.values(src, Timestamp(10), None), None);
        });
    }

    #[test]
    fn filters_read_the_first_value_like_every_other_gate() {
        let ctx = context(&[("d.v", PrimType::F64, 2), ("d.s", PrimType::F64, 1)]);
        let (v, s) = (ComponentId::new("d.v"), ComponentId::new("d.s"));
        let mut cache = TelemetryCache::default();
        // The second element is payload, and zero is a valid payload.
        cache.insert(v, Timestamp(100), f64s(&[1.0, 0.0]));
        cache.insert(v, Timestamp(200), f64s(&[0.0, 5.0]));
        cache.insert(s, Timestamp(100), f64s(&[0.8]));
        cache.insert(s, Timestamp(200), f64s(&[0.2]));
        with_source(&cache, &[], |src| {
            for (eql, expected) in [
                ("d.v", 199),
                ("d.v[1]", 250),
                ("(d.v, d.s)", 199),
                ("d.s - 0.5", 199),
                ("d.s.cast(f32) - 0.5", 199),
                ("d.v[0] * d.s", 199),
            ] {
                let mut filter = slot(eql, &ctx);
                assert_eq!(
                    filter.last_on(src, Timestamp(250), None),
                    Some(Timestamp(expected)),
                    "{eql}"
                );
                assert_eq!(
                    filter.last_on(src, Timestamp(250), Some(20)),
                    None,
                    "{eql} outside max_age"
                );
            }
        });
    }

    #[test]
    fn remembered_scans_match_the_definition_at_every_step() {
        let ctx = context(&[("d.a", PrimType::F64, 1), ("d.b", PrimType::F64, 1)]);
        let ids = [ComponentId::new("d.a"), ComponentId::new("d.b")];
        let mut rng = 0x9e37_79b9_u64;
        let mut next = |bound: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % bound
        };
        with_live(&[], |entity_map, values| {
            let on = |eql| slot(eql, &ctx);
            for (eql, max_age_us) in [
                ("d.a", None),
                ("d.a", Some(20)),
                ("d.a * d.b", None),
                ("d.a * d.b", Some(20)),
            ] {
                let (mut filter, reference) = (on(eql), on(eql));
                let mut cache = TelemetryCache::default();
                for step in 0..1_500 {
                    let id = ids[next(2) as usize];
                    let ts = Timestamp(next(120) as i64);
                    let value = f64s(&[if next(5) == 0 { 1.0 } else { 0.0 }]);
                    match next(20) {
                        // Backfill, live tail, and unsubscribe.
                        0..=5 => cache.insert(id, ts, value),
                        6..=12 => cache.insert_live(id, ts, value),
                        13 => cache.remove_series(&id),
                        _ => {}
                    }
                    let time = next(130) as i64;
                    let src = SampleSource {
                        entity_map,
                        values,
                        cache: &cache,
                    };
                    let oldest = max_age_us.map_or(0, |max| time - max);
                    let was_on = |moment: &i64| {
                        let held = reference
                            .ids
                            .iter()
                            .filter_map(|id| cache.sample_at_or_before(id, Timestamp(*moment)))
                            .map(|(sampled, _)| sampled)
                            .max();
                        held.is_some_and(|sampled| {
                            sampled.0 >= oldest && reference.is_on(src, sampled, max_age_us)
                        })
                    };
                    // A search that history changed underneath runs once more.
                    filter.last_on(src, Timestamp(time), max_age_us);
                    assert_eq!(
                        filter.last_on(src, Timestamp(time), max_age_us),
                        (0..=time).rfind(was_on).map(Timestamp),
                        "{eql} step {step} at {time}"
                    );
                }
            }
        });
    }

    #[test]
    fn a_gate_recorded_only_on_change_holds_between_samples() {
        let ctx = context(&[("d.valid", PrimType::F64, 1)]);
        let id = ComponentId::new("d.valid");
        let mut cache = TelemetryCache::default();
        cache.insert(id, Timestamp(1_000), f64s(&[1.0]));
        cache.insert(id, Timestamp(3_000), f64s(&[0.0]));
        let mut filter = slot("d.valid", &ctx);
        with_source(&cache, &[], |src| {
            for (time, last_on) in [(999, None), (1_000, Some(1_000)), (2_500, Some(2_500))] {
                assert_eq!(
                    filter.last_on(src, Timestamp(time), None),
                    last_on.map(Timestamp)
                );
            }
            for time in [3_000, 9_000] {
                assert_eq!(
                    filter.last_on(src, Timestamp(time), None),
                    Some(Timestamp(2_999))
                );
            }
        });
    }

    #[test]
    fn playback_only_tests_new_samples() {
        let ctx = context(&[("d.a", PrimType::F64, 1)]);
        let id = ComponentId::new("d.a");
        let mut cache = TelemetryCache::default();
        for ts in 0..1_000 {
            cache.insert(id, Timestamp(ts), f64s(&[0.0]));
        }
        let mut filter = slot("d.a", &ctx);
        with_source(&cache, &[], |src| {
            assert_eq!(filter.last_on(src, Timestamp(999), None), None);
        });
        let tested = |cache: &TelemetryCache| {
            let scan = filter.scan.clone().unwrap();
            let scan = scan.after_changes(cache, &[id], &[InputState::now(cache, &id)]);
            (scan.through, scan.stale)
        };
        assert_eq!(tested(&cache), (999, false));
        cache.insert_live(id, Timestamp(1_000), f64s(&[1.0]));
        assert_eq!(tested(&cache), (999, false), "an append keeps all of it");
        cache.insert(id, Timestamp(-5), f64s(&[1.0]));
        assert_eq!(
            tested(&cache),
            (-6, false),
            "backfill keeps what precedes it"
        );
    }

    #[test]
    fn a_distant_match_shows_while_older_history_is_still_loading() {
        let ctx = context(&[("d.a", PrimType::F64, 1)]);
        let id = ComponentId::new("d.a");
        let mut cache = TelemetryCache::default();
        let newest = 3 * MAX_TESTS_PER_CALL as i64;
        for ts in 0..=newest {
            cache.insert(id, Timestamp(ts), f64s(&[if ts == 0 { 1.0 } else { 0.0 }]));
        }
        let mut filter = slot("d.a", &ctx);
        let mut first_shown = None;
        for call in 0..40 {
            // A page big enough that the cache only reports "something changed".
            for ts in 0..300 {
                cache.insert(id, Timestamp(-(call * 300 + ts + 1)), f64s(&[0.0]));
            }
            with_source(&cache, &[], |src| {
                let shown = filter.last_on(src, Timestamp(newest), None);
                match first_shown {
                    None => first_shown = shown.map(|_| call),
                    Some(_) => assert_eq!(shown, Some(Timestamp(0)), "call {call}"),
                }
            });
        }
        assert_eq!(first_shown, Some(3), "found as if nothing were loading");
    }

    #[test]
    fn a_long_first_search_finishes_over_several_calls() {
        let ctx = context(&[("d.a", PrimType::F64, 1)]);
        let id = ComponentId::new("d.a");
        let mut cache = TelemetryCache::default();
        let newest = 3 * MAX_TESTS_PER_CALL as i64;
        for ts in 0..=newest {
            cache.insert(id, Timestamp(ts), f64s(&[if ts == 0 { 1.0 } else { 0.0 }]));
        }
        let mut filter = slot("d.a", &ctx);
        with_source(&cache, &[], |src| {
            let mut search = || filter.last_on(src, Timestamp(newest), None);
            assert_eq!([search(), search(), search()], [None; 3]);
            assert_eq!(search(), Some(Timestamp(0)), "on until the next sample");
        });
    }
}
