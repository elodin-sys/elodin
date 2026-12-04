//! Floating-point cache sampling for animation bindings, never stored telemetry.
use super::{ComponentValue, TelemetryCache};
use impeller::types::{ComponentId, Timestamp};
use nox::ArrayBuf;

pub fn sample_linear(
    cache: &TelemetryCache,
    id: &ComponentId,
    time: Timestamp,
) -> Option<ComponentValue> {
    let series = cache.series(id)?;
    let (&before, a) = series.range(..=time).next_back()?;
    if before == time {
        return None;
    }
    // Do not bridge cache holes: the next cached sample might not be adjacent.
    let after = cache.next_sample_after(id, before)?;
    let b = series.get(&after)?;
    let fraction =
        (time.0 as i128 - before.0 as i128) as f64 / (after.0 as i128 - before.0 as i128) as f64;
    macro_rules! interpolate {
        ($a:expr, $b:expr, $variant:ident, $ty:ty) => {{
            if $a.shape() != $b.shape() {
                return None;
            }
            let values = $a
                .buf
                .as_buf()
                .iter()
                .zip($b.buf.as_buf())
                .map(|(&a, &b)| {
                    // Convex form avoids overflow in b - a for large opposite values.
                    ((1.0 - fraction) * a as f64 + fraction * b as f64) as $ty
                })
                .collect::<Vec<_>>();
            if !values.iter().all(|v| v.is_finite()) {
                return None;
            }
            let array = nox::Array::from_shape_vec($a.shape().into(), values)?;
            Some(ComponentValue::$variant(array))
        }};
    }
    match (a, b) {
        (ComponentValue::F64(a), ComponentValue::F64(b)) => interpolate!(a, b, F64, f64),
        (ComponentValue::F32(a), ComponentValue::F32(b)) => interpolate!(a, b, F32, f32),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cache() -> (TelemetryCache, ComponentId) {
        let mut cache = TelemetryCache::default();
        let id = ComponentId(7);
        cache.insert(
            id,
            Timestamp(0),
            ComponentValue::F64(nox::array![0.0f64, 0.0].to_dyn()),
        );
        cache.insert(
            id,
            Timestamp(10_000),
            ComponentValue::F64(nox::array![936.0f64, -936.0].to_dyn()),
        );
        cache.mark_covered(id, Timestamp(0), Timestamp(10_001));
        (cache, id)
    }
    #[test]
    fn unwrapped_phase_preserves_multiple_turns_and_reverse_scrubbing() {
        let (cache, id) = cache();
        for time in [5_000, 2_500, 7_500, 5_000] {
            let ComponentValue::F64(value) = sample_linear(&cache, &id, Timestamp(time)).unwrap()
            else {
                panic!()
            };
            let expected = 936.0 * time as f64 / 10_000.0;
            assert_eq!(value.buf.as_buf(), &[expected, -expected]);
        }
    }
    #[test]
    fn exact_samples_and_endpoints_use_the_original_value() {
        let (cache, id) = cache();
        for time in [-1, 0, 10_000, 10_001] {
            assert!(sample_linear(&cache, &id, Timestamp(time)).is_none());
        }
        let ComponentValue::F64(held) = cache.get_at_or_before(&id, Timestamp(5_000)).unwrap()
        else {
            panic!()
        };
        assert_eq!(held.buf.as_buf(), &[0.0, 0.0]);
    }
    #[test]
    fn missing_backfill_does_not_invent_motion_across_a_cache_hole() {
        let mut cache = TelemetryCache::default();
        let id = ComponentId(7);
        cache.insert(
            id,
            Timestamp(0),
            ComponentValue::F64(nox::array![0.0f64].to_dyn()),
        );
        cache.insert(
            id,
            Timestamp(10_000),
            ComponentValue::F64(nox::array![936.0f64].to_dyn()),
        );
        assert!(sample_linear(&cache, &id, Timestamp(5_000)).is_none());
    }
    #[test]
    fn floating_point_shape_and_type_checks_preserve_held_fallback() {
        let mut cache = TelemetryCache::default();
        let id = ComponentId(7);
        cache.insert(
            id,
            Timestamp(0),
            ComponentValue::F32(nox::array![1.0f32].to_dyn()),
        );
        cache.insert(
            id,
            Timestamp(10),
            ComponentValue::F32(nox::array![3.0f32].to_dyn()),
        );
        cache.mark_covered(id, Timestamp(0), Timestamp(11));
        let ComponentValue::F32(value) = sample_linear(&cache, &id, Timestamp(5)).unwrap() else {
            panic!()
        };
        assert_eq!(value.buf.as_buf(), &[2.0]);
        // Cache samples are immutable: use a fresh series for each invalid pair.
        for (a, b) in [
            (
                ComponentValue::F32(nox::array![1.0f32].to_dyn()),
                ComponentValue::F32(nox::array![3.0f32, 4.0].to_dyn()),
            ),
            (
                ComponentValue::F32(nox::array![1.0f32].to_dyn()),
                ComponentValue::F64(nox::array![3.0f64].to_dyn()),
            ),
            (
                ComponentValue::F32(nox::array![1.0f32].to_dyn()),
                ComponentValue::F32(nox::array![f32::NAN].to_dyn()),
            ),
            (
                ComponentValue::U64(nox::array![1u64].to_dyn()),
                ComponentValue::U64(nox::array![3u64].to_dyn()),
            ),
        ] {
            let mut cache = TelemetryCache::default();
            cache.insert(id, Timestamp(0), a);
            cache.insert(id, Timestamp(10), b);
            cache.mark_covered(id, Timestamp(0), Timestamp(11));
            assert!(sample_linear(&cache, &id, Timestamp(5)).is_none());
        }
    }
}
