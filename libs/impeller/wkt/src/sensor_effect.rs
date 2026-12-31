//! Typed sensor-camera effect parameters. Sims state every look value in
//! `effect_params`; Elodin supplies none.

use crate::ThrusterThermal;
use serde_json::{Map, Value};
use std::fmt::Write;
use std::ops::RangeInclusive;

const TEMPERATURE_C: RangeInclusive<f32> =
    ThrusterThermal::MIN_TEMPERATURE_C..=ThrusterThermal::MAX_TEMPERATURE_C;
const SPAN_C: RangeInclusive<f32> = 0.001..=3100.0;
const UNIT: RangeInclusive<f32> = 0.0..=1.0;
const GAIN: RangeInclusive<f32> = 0.0..=100.0;
// The shader floors gamma at 0.1.
const GAMMA: RangeInclusive<f32> = 0.1..=10.0;
const MEDIAN: RangeInclusive<f32> = 0.05..=0.95;
const NOISE_DN: RangeInclusive<f32> = 0.0..=64.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SensorPalette {
    WhiteHot,
    BlackHot,
    Ironbow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AgcMode {
    Auto,
    Manual,
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub enum SensorEffect {
    Normal,
    Depth,
    Thermal(ThermalParams),
    NightVision(NightVisionParams),
    Lwir(LwirParams),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalParams {
    pub palette: SensorPalette,
    pub contrast: f32,
    pub noise_sigma: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NightVisionParams {
    pub gain: f32,
    pub noise_sigma: f32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LwirParams {
    pub palette: SensorPalette,
    /// Exposure of the scene pass the pseudo-temperature is derived from.
    pub ev100: f32,
    pub t_air_c: f32,
    pub t_sky_zenith_c: f32,
    pub t_base_c: f32,
    pub sun_gain: f32,
    pub transmission_km: f32,
    pub dde: f32,
    pub mtf_blur_px: f32,
    pub vignette: f32,
    pub sky_offset_dn: f32,
    pub temporal_noise_sigma_dn: f32,
    pub column_fpn_sigma_dn: f32,
    pub dead_pixel_ppm: f32,
    /// RMS of the world-anchored terrain temperature clutter; 0 disables it.
    pub clutter_sigma_c: f32,
    /// Wavelength of the coarsest clutter octave.
    pub clutter_scale_m: f32,
    /// Amplitude ratio between successive octaves.
    pub clutter_gain: f32,
    pub clutter_octaves: u32,
    pub agc: LwirAgc,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LwirAgc {
    pub mode: AgcMode,
    pub min_c: f32,
    pub max_c: f32,
    pub gamma: f32,
    pub low: f32,
    pub high: f32,
    pub target_median: f32,
    /// Median target once the clipped hot tail fills the excluded percentile.
    pub hot_tail_median: f32,
    pub smoothing: f32,
    pub min_span_c: f32,
    pub max_span_c: f32,
    pub gamma_range: [f32; 2],
    /// Below this non-sky fraction the AGC holds its window.
    pub min_ground_fraction: f32,
    /// Temperature range of the 8-bit statistics map.
    pub stats_range_c: [f32; 2],
    pub update_hz: f32,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum SensorEffectError {
    #[error(
        "unsupported sensor camera effect '{0}'; expected normal, depth, thermal, night_vision or lwir"
    )]
    UnknownEffect(String),
    #[error("invalid {effect} effect_params:{}", describe(.missing, .unknown, .invalid))]
    InvalidParams {
        effect: &'static str,
        missing: Vec<&'static str>,
        unknown: Vec<String>,
        invalid: Vec<String>,
    },
}

fn describe(missing: &[&str], unknown: &[String], invalid: &[String]) -> String {
    let mut out = String::new();
    if !missing.is_empty() {
        let _ = write!(out, " missing [{}]", missing.join(", "));
    }
    if !unknown.is_empty() {
        let _ = write!(out, " unknown [{}]", unknown.join(", "));
    }
    if !invalid.is_empty() {
        let _ = write!(out, " out of range [{}]", invalid.join(", "));
    }
    out
}

impl SensorEffect {
    /// Parses `effect` and its complete `effect_params`. `ev100` is the
    /// camera's exposure, required by `lwir`.
    pub fn parse(
        effect: &str,
        params: &Value,
        ev100: Option<f32>,
    ) -> Result<Self, SensorEffectError> {
        let empty = Map::new();
        let map = params.as_object().unwrap_or(&empty);
        let mut reader = Reader::new(map);
        let (name, parsed) = match effect {
            "normal" | "" => ("normal", Self::Normal),
            "depth" => ("depth", Self::Depth),
            "thermal" => ("thermal", Self::Thermal(reader.thermal())),
            "night_vision" => ("night_vision", Self::NightVision(reader.night_vision())),
            "lwir" => ("lwir", Self::Lwir(reader.lwir(ev100))),
            other => return Err(SensorEffectError::UnknownEffect(other.to_owned())),
        };
        if !params.is_object() && !params.is_null() {
            reader
                .invalid
                .push("effect_params must be a dictionary".to_owned());
        }
        reader.finish(name)?;
        Ok(parsed)
    }
}

struct Reader<'a> {
    params: &'a Map<String, Value>,
    read: Vec<&'static str>,
    bad: Vec<&'static str>,
    missing: Vec<&'static str>,
    invalid: Vec<String>,
}

impl<'a> Reader<'a> {
    fn new(params: &'a Map<String, Value>) -> Self {
        Self {
            params,
            read: Vec::new(),
            bad: Vec::new(),
            missing: Vec::new(),
            invalid: Vec::new(),
        }
    }

    fn lookup(&mut self, path: &'static str) -> Option<&'a Value> {
        self.read.push(path);
        let mut parts = path.split('.');
        let found = parts
            .next()
            .and_then(|first| self.params.get(first))
            .and_then(|value| parts.try_fold(value, |value, part| value.get(part)));
        if found.is_none() {
            self.missing.push(path);
            self.bad.push(path);
        }
        found
    }

    fn reject(&mut self, path: &'static str, value: &Value, expected: &str) {
        self.bad.push(path);
        self.invalid
            .push(format!("{path}={value} (expected {expected})"));
    }

    fn number(&mut self, path: &'static str, range: RangeInclusive<f32>) -> f32 {
        let Some(value) = self.lookup(path) else {
            return 0.0;
        };
        match value.as_f64().map(|v| v as f32) {
            Some(v) if range.contains(&v) => v,
            _ => {
                self.reject(path, value, &format!("{}..={}", range.start(), range.end()));
                0.0
            }
        }
    }

    fn count(&mut self, path: &'static str, range: RangeInclusive<u32>) -> u32 {
        let Some(value) = self.lookup(path) else {
            return 0;
        };
        match value.as_u64().and_then(|v| u32::try_from(v).ok()) {
            Some(v) if range.contains(&v) => v,
            _ => {
                let expected = format!("integer {}..={}", range.start(), range.end());
                self.reject(path, value, &expected);
                0
            }
        }
    }

    /// An ascending `[low, high]` pair.
    fn pair(&mut self, path: &'static str, range: RangeInclusive<f32>) -> [f32; 2] {
        let Some(value) = self.lookup(path) else {
            return [0.0; 2];
        };
        let pair = value.as_array().and_then(|items| match items.as_slice() {
            [low, high] => Some([low.as_f64()? as f32, high.as_f64()? as f32]),
            _ => None,
        });
        match pair {
            Some([low, high]) if range.contains(&low) && range.contains(&high) && low < high => {
                [low, high]
            }
            _ => {
                let expected = format!("[low, high] within {}..={}", range.start(), range.end());
                self.reject(path, value, &expected);
                [0.0; 2]
            }
        }
    }

    fn choice<T: Copy>(&mut self, path: &'static str, options: &[(&str, T)]) -> T {
        let fallback = options[0].1;
        let Some(value) = self.lookup(path) else {
            return fallback;
        };
        if let Some(&(_, choice)) = options
            .iter()
            .find(|(name, _)| value.as_str() == Some(*name))
        {
            return choice;
        }
        let names: Vec<_> = options.iter().map(|(name, _)| *name).collect();
        self.reject(path, value, &names.join(" | "));
        fallback
    }

    fn ordered(&mut self, low: (&'static str, f32), high: (&'static str, f32)) {
        if self.bad.contains(&low.0) || self.bad.contains(&high.0) || low.1 < high.1 {
            return;
        }
        self.invalid.push(format!(
            "{}={} must be below {}={}",
            low.0, low.1, high.0, high.1
        ));
    }

    fn palette(&mut self) -> SensorPalette {
        self.choice(
            "palette",
            &[
                ("white_hot", SensorPalette::WhiteHot),
                ("black_hot", SensorPalette::BlackHot),
                ("ironbow", SensorPalette::Ironbow),
            ],
        )
    }

    fn thermal(&mut self) -> ThermalParams {
        ThermalParams {
            palette: self.palette(),
            contrast: self.number("contrast", GAIN),
            noise_sigma: self.number("noise_sigma", UNIT),
        }
    }

    fn night_vision(&mut self) -> NightVisionParams {
        NightVisionParams {
            gain: self.number("gain", GAIN),
            noise_sigma: self.number("noise_sigma", UNIT),
        }
    }

    fn lwir(&mut self, ev100: Option<f32>) -> LwirParams {
        let ev100 = match ev100 {
            Some(ev100) if (-10.0..=30.0).contains(&ev100) => ev100,
            Some(ev100) => {
                self.invalid
                    .push(format!("ev100={ev100} (expected -10..=30)"));
                0.0
            }
            None => {
                self.missing.push("ev100");
                0.0
            }
        };
        let params = LwirParams {
            palette: self.palette(),
            ev100,
            t_air_c: self.number("t_air_c", TEMPERATURE_C),
            t_sky_zenith_c: self.number("t_sky_zenith_c", TEMPERATURE_C),
            t_base_c: self.number("t_base_c", TEMPERATURE_C),
            sun_gain: self.number("sun_gain", -1000.0..=1000.0),
            transmission_km: self.number("transmission_km", 0.001..=1000.0),
            dde: self.number("dde", 0.0..=8.0),
            // The shader mixes toward the 4-neighbour mean by this weight.
            mtf_blur_px: self.number("mtf_blur_px", UNIT),
            vignette: self.number("vignette", UNIT),
            sky_offset_dn: self.number("sky_offset_dn", 0.0..=32.0),
            temporal_noise_sigma_dn: self.number("temporal_noise_sigma_dn", NOISE_DN),
            column_fpn_sigma_dn: self.number("column_fpn_sigma_dn", NOISE_DN),
            dead_pixel_ppm: self.number("dead_pixel_ppm", 0.0..=1.0e6),
            clutter_sigma_c: self.number("clutter_sigma_c", 0.0..=50.0),
            clutter_scale_m: self.number("clutter_scale_m", 0.01..=10_000.0),
            clutter_gain: self.number("clutter_gain", UNIT),
            clutter_octaves: self.count("clutter_octaves", 1..=8),
            agc: LwirAgc {
                mode: self.choice(
                    "agc.mode",
                    &[("auto", AgcMode::Auto), ("manual", AgcMode::Manual)],
                ),
                min_c: self.number("agc.min_c", TEMPERATURE_C),
                max_c: self.number("agc.max_c", TEMPERATURE_C),
                gamma: self.number("agc.gamma", GAMMA),
                low: self.number("agc.low", UNIT),
                high: self.number("agc.high", UNIT),
                target_median: self.number("agc.target_median", MEDIAN),
                hot_tail_median: self.number("agc.hot_tail_median", MEDIAN),
                smoothing: self.number("agc.smoothing", 0.0..=0.999),
                min_span_c: self.number("agc.min_span_c", SPAN_C),
                max_span_c: self.number("agc.max_span_c", SPAN_C),
                gamma_range: self.pair("agc.gamma_range", GAMMA),
                min_ground_fraction: self.number("agc.min_ground_fraction", UNIT),
                stats_range_c: self.pair("agc.stats_range_c", TEMPERATURE_C),
                update_hz: self.number("agc.update_hz", 0.01..=1000.0),
            },
        };
        let agc = params.agc;
        self.ordered(("agc.min_c", agc.min_c), ("agc.max_c", agc.max_c));
        self.ordered(("agc.low", agc.low), ("agc.high", agc.high));
        if !self.bad.contains(&"agc.min_span_c")
            && !self.bad.contains(&"agc.max_span_c")
            && agc.min_span_c > agc.max_span_c
        {
            self.invalid.push(format!(
                "agc.min_span_c={} must not exceed agc.max_span_c={}",
                agc.min_span_c, agc.max_span_c
            ));
        }
        params
    }

    fn finish(self, effect: &'static str) -> Result<(), SensorEffectError> {
        let mut unknown = Vec::new();
        unknown_keys(self.params, "", &self.read, &mut unknown);
        if self.missing.is_empty() && unknown.is_empty() && self.invalid.is_empty() {
            return Ok(());
        }
        Err(SensorEffectError::InvalidParams {
            effect,
            missing: self.missing,
            unknown,
            invalid: self.invalid,
        })
    }
}

fn unknown_keys(map: &Map<String, Value>, prefix: &str, read: &[&str], out: &mut Vec<String>) {
    for (key, value) in map {
        let path = if prefix.is_empty() {
            key.clone()
        } else {
            format!("{prefix}.{key}")
        };
        let is_group = read.iter().any(|known| {
            known
                .strip_prefix(path.as_str())
                .is_some_and(|rest| rest.starts_with('.'))
        });
        if is_group {
            if let Value::Object(children) = value {
                unknown_keys(children, &path, read, out);
            }
        } else if !read.contains(&path.as_str()) {
            out.push(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn lwir_params() -> Value {
        json!({
            "palette": "white_hot",
            "t_air_c": 30.0, "t_sky_zenith_c": -50.0, "t_base_c": 45.0,
            "sun_gain": 10.0, "transmission_km": 8.0,
            "dde": 0.6, "mtf_blur_px": 0.65, "vignette": 0.1, "sky_offset_dn": 2.0,
            "temporal_noise_sigma_dn": 2.526, "column_fpn_sigma_dn": 0.25,
            "dead_pixel_ppm": 0.0,
            "clutter_sigma_c": 1.5, "clutter_scale_m": 40.0, "clutter_gain": 0.6,
            "clutter_octaves": 5,
            "agc": {
                "mode": "auto", "min_c": 20.0, "max_c": 60.0, "gamma": 1.0,
                "low": 0.01, "high": 0.99, "target_median": 0.35,
                "hot_tail_median": 0.5, "smoothing": 0.9,
                "min_span_c": 2.0, "max_span_c": 120.0, "gamma_range": [0.25, 4.0],
                "min_ground_fraction": 0.02, "stats_range_c": [-60.0, 140.0],
                "update_hz": 10.0
            }
        })
    }

    fn invalid(err: SensorEffectError) -> (Vec<&'static str>, Vec<String>, Vec<String>) {
        match err {
            SensorEffectError::InvalidParams {
                missing,
                unknown,
                invalid,
                ..
            } => (missing, unknown, invalid),
            other => panic!("unexpected {other}"),
        }
    }

    #[test]
    fn complete_lwir_profile_parses() {
        let SensorEffect::Lwir(lwir) =
            SensorEffect::parse("lwir", &lwir_params(), Some(13.5)).unwrap()
        else {
            panic!("expected lwir");
        };
        assert_eq!(lwir.palette, SensorPalette::WhiteHot);
        assert_eq!(lwir.ev100, 13.5);
        assert_eq!(lwir.agc.mode, AgcMode::Auto);
        assert_eq!(lwir.agc.gamma_range, [0.25, 4.0]);
        assert_eq!(lwir.agc.stats_range_c, [-60.0, 140.0]);
        assert_eq!(lwir.temporal_noise_sigma_dn, 2.526);
        assert_eq!(lwir.clutter_octaves, 5);
    }

    #[test]
    fn signed_sun_gain_accepts_negative_and_rejects_out_of_range() {
        let mut params = lwir_params();
        params["sun_gain"] = json!(-12.5);
        let SensorEffect::Lwir(lwir) = SensorEffect::parse("lwir", &params, Some(13.5)).unwrap()
        else {
            panic!("expected lwir");
        };
        assert_eq!(lwir.sun_gain, -12.5);

        for bad_gain in [-1001.0, 1001.0] {
            params["sun_gain"] = json!(bad_gain);
            let (_, _, bad) =
                invalid(SensorEffect::parse("lwir", &params, Some(13.5)).unwrap_err());
            assert!(
                bad.iter().any(|msg| msg.contains("sun_gain")),
                "expected sun_gain error for {bad_gain}, got {bad:?}"
            );
        }
    }

    #[test]
    fn every_missing_key_is_reported() {
        let mut params = lwir_params();
        params.as_object_mut().unwrap().remove("dde");
        params["agc"].as_object_mut().unwrap().remove("update_hz");
        let (missing, unknown, bad) =
            invalid(SensorEffect::parse("lwir", &params, None).unwrap_err());
        assert_eq!(missing, ["ev100", "dde", "agc.update_hz"]);
        assert!(unknown.is_empty() && bad.is_empty());
    }

    #[test]
    fn unknown_keys_are_reported_with_paths() {
        let mut params = lwir_params();
        params["camera_model"] = json!("boson640p");
        params["agc"]["percentile"] = json!(0.5);
        let err = SensorEffect::parse("lwir", &params, Some(13.5)).unwrap_err();
        let message = err.to_string();
        let (missing, unknown, _) = invalid(err);
        assert!(missing.is_empty());
        assert_eq!(unknown, ["agc.percentile", "camera_model"]);
        assert!(
            message.contains("unknown [agc.percentile, camera_model]"),
            "{message}"
        );
    }

    #[test]
    fn out_of_range_and_misordered_values_are_reported() {
        let mut params = lwir_params();
        params["mtf_blur_px"] = json!(1.5);
        params["clutter_octaves"] = json!(2.5);
        params["palette"] = json!("rainbow");
        params["agc"]["low"] = json!(0.995);
        params["agc"]["stats_range_c"] = json!([140.0, -60.0]);
        let (_, _, bad) = invalid(SensorEffect::parse("lwir", &params, Some(99.0)).unwrap_err());
        let joined = bad.join("; ");
        for needle in [
            "ev100=99",
            "mtf_blur_px=1.5",
            "clutter_octaves=2.5 (expected integer 1..=8)",
            "palette=\"rainbow\"",
            "agc.stats_range_c=[140.0,-60.0]",
            "agc.low=0.995 must be below agc.high=0.99",
        ] {
            assert!(joined.contains(needle), "{needle} not in {joined}");
        }
    }

    #[test]
    fn thermal_and_night_vision_have_no_defaults() {
        let (missing, _, _) =
            invalid(SensorEffect::parse("thermal", &json!({}), None).unwrap_err());
        assert_eq!(missing, ["palette", "contrast", "noise_sigma"]);
        let night = SensorEffect::parse(
            "night_vision",
            &json!({"gain": 2.0, "noise_sigma": 0.04}),
            None,
        )
        .unwrap();
        assert_eq!(
            night,
            SensorEffect::NightVision(NightVisionParams {
                gain: 2.0,
                noise_sigma: 0.04
            })
        );
    }

    #[test]
    fn plain_effects_reject_params() {
        assert_eq!(
            SensorEffect::parse("normal", &json!({}), None).unwrap(),
            SensorEffect::Normal
        );
        let (_, unknown, _) =
            invalid(SensorEffect::parse("depth", &json!({"contrast": 1.0}), None).unwrap_err());
        assert_eq!(unknown, ["contrast"]);
        assert!(matches!(
            SensorEffect::parse("sonar", &json!({}), None),
            Err(SensorEffectError::UnknownEffect(_))
        ));
    }
}
