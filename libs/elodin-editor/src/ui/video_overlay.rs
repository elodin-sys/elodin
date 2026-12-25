//! Declarative 2D telemetry overlays rendered in source-image pixel space over `video_stream`.

use bevy::prelude::*;
use bevy_egui::egui::{self, Align2, Color32, FontId, Pos2, Rect, Stroke, Vec2};
use bevy_geo_frames::GeoContext;
use impeller::types::{ComponentId, Timestamp};
use impeller_bevy::{EntityMap, TelemetryCache};
use impeller_wkt::{ComponentValue, OverlayShape, VideoOverlay};
use nox::ArrayBuf;

use crate::EqlContext;
use crate::object_3d::{CompiledExpr, compile_eql_expr_with_geo};
use crate::ui::colors::EColor;

#[derive(Default)]
pub(crate) struct CompiledSlot {
    pub(crate) eql: String,
    compiled: Option<CompiledExpr>,
    /// Fast path for plain components or flat tuples of plain components,
    /// resolved directly from `TelemetryCache` at exact `db_time`.
    pub(crate) direct_ids: Vec<ComponentId>,
    /// AST evaluated directly against `TelemetryCache` when composed of components,
    /// literals, tuples, array indices, and arithmetic binary ops.
    cached_expr: Option<eql::Expr>,
    pub(crate) all_ids: Vec<ComponentId>,
    pub(crate) ready: bool,
}

impl CompiledSlot {
    pub(crate) fn new(eql: String) -> Self {
        Self {
            eql,
            ..Default::default()
        }
    }

    pub(crate) fn compile(&mut self, eql_ctx: &EqlContext, geo_ctx: &GeoContext) {
        if self.ready {
            return;
        }
        let text = self.eql.trim();
        if text.is_empty() || text == "$now" {
            self.ready = true;
            return;
        }
        let Ok(expr) = eql_ctx.0.parse_str(text) else {
            return;
        };
        let mut all_ids = Vec::new();
        collect_ids(&expr, &mut all_ids);

        let mut direct_ids = Vec::new();
        match &expr {
            eql::Expr::ComponentPart(part) => {
                direct_ids.push(part.id);
            }
            eql::Expr::Tuple(items) => {
                let mut ok = !items.is_empty();
                for item in items {
                    if let eql::Expr::ComponentPart(part) = item {
                        direct_ids.push(part.id);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if !ok {
                    direct_ids.clear();
                }
            }
            _ => {}
        }

        let cached_expr = if direct_ids.is_empty() && is_cache_evaluable(&expr) {
            Some(expr.clone())
        } else {
            None
        };
        let compiled = if direct_ids.is_empty() && cached_expr.is_none() {
            compile_eql_expr_with_geo(expr, geo_ctx).ok()
        } else {
            None
        };
        if !direct_ids.is_empty() || cached_expr.is_some() || compiled.is_some() {
            self.all_ids = all_ids;
            self.direct_ids = direct_ids;
            self.cached_expr = cached_expr;
            self.compiled = compiled;
            self.ready = true;
        }
    }

    pub(crate) fn resolve_f64s(
        &self,
        entity_map: &EntityMap,
        values: &Query<&'static ComponentValue>,
        cache: &TelemetryCache,
        db_time: Timestamp,
        max_age_us: Option<i64>,
    ) -> Option<Vec<f64>> {
        if !self.ready || self.eql.trim().is_empty() {
            return None;
        }
        if self.eql.trim() == "$now" {
            return Some(vec![(db_time.0 as f64) * 1e-6]);
        }
        for id in &self.all_ids {
            if let Some((sample_ts, _)) = cache.sample_at_or_before(id, db_time) {
                if let Some(limit) = max_age_us {
                    let age = db_time.0.saturating_sub(sample_ts.0);
                    if age < 0 || age > limit {
                        return None;
                    }
                }
            } else if max_age_us.is_some() || cache.has_series(id) {
                return None;
            }
        }
        if !self.direct_ids.is_empty() {
            let mut out = Vec::with_capacity(self.direct_ids.len() * 2);
            for id in &self.direct_ids {
                if let Some((_, val)) = cache.sample_at_or_before(id, db_time) {
                    push_component_f64s(val, &mut out)?;
                } else if max_age_us.is_none() && !cache.has_series(id) {
                    let entity = entity_map.get(id)?;
                    let val = values.get(*entity).ok()?;
                    push_component_f64s(val, &mut out)?;
                } else {
                    return None;
                }
            }
            return Some(out);
        }
        if let Some(expr) = &self.cached_expr {
            let mut out = Vec::new();
            eval_cached_expr(
                expr, entity_map, values, cache, db_time, max_age_us, &mut out,
            )?;
            return Some(out);
        }
        let val = self
            .compiled
            .as_ref()?
            .execute_at(entity_map, values, cache, db_time)
            .ok()?;
        let mut out = Vec::new();
        push_component_f64s(&val, &mut out)?;
        Some(out)
    }

    pub(crate) fn latest_sample_time(
        &self,
        cache: &TelemetryCache,
        db_time: Timestamp,
        max_age_us: Option<i64>,
    ) -> Option<Timestamp> {
        if !self.ready || self.all_ids.is_empty() {
            return None;
        }
        let mut latest: Option<Timestamp> = None;
        for id in &self.all_ids {
            let (ts, _) = cache.sample_at_or_before(id, db_time)?;
            if let Some(limit) = max_age_us {
                let age = db_time.0.saturating_sub(ts.0);
                if age < 0 || age > limit {
                    return None;
                }
            }
            latest = Some(match latest {
                Some(prev) => Timestamp(prev.0.max(ts.0)),
                None => ts,
            });
        }
        latest
    }

    pub(crate) fn resolve_scalar(
        &self,
        entity_map: &EntityMap,
        values: &Query<&'static ComponentValue>,
        cache: &TelemetryCache,
        db_time: Timestamp,
        max_age_us: Option<i64>,
    ) -> Option<f64> {
        self.resolve_f64s(entity_map, values, cache, db_time, max_age_us)?
            .first()
            .copied()
            .filter(|v| v.is_finite())
    }

    pub(crate) fn latest_positive_timestamp(
        &self,
        entity_map: &EntityMap,
        values: &Query<&'static ComponentValue>,
        cache: &TelemetryCache,
        db_time: Timestamp,
        max_age_us: Option<i64>,
    ) -> Option<Timestamp> {
        if !self.ready || self.eql.trim().is_empty() {
            return None;
        }
        let min_ts = max_age_us.map(|limit| Timestamp(db_time.0.saturating_sub(limit)));
        if self.direct_ids.len() == 1 {
            let id = &self.direct_ids[0];
            let series = cache.series(id)?;
            let mut vals = Vec::with_capacity(1);
            for (&ts, val) in series.range(..=db_time).rev() {
                if let Some(lo) = min_ts
                    && ts < lo
                {
                    return None;
                }
                vals.clear();
                if push_component_f64s(val, &mut vals).is_some()
                    && !vals.is_empty()
                    && vals.iter().all(|v| v.is_finite() && *v > 0.0)
                {
                    return Some(ts);
                }
            }
            return None;
        }

        let mut unique_ids = Vec::with_capacity(self.all_ids.len());
        for &id in &self.all_ids {
            if !unique_ids.contains(&id) {
                unique_ids.push(id);
            }
        }
        let mut iters: Vec<_> = unique_ids
            .iter()
            .filter_map(|id| {
                cache
                    .series(id)
                    .map(|s| s.range(..=db_time).rev().peekable())
            })
            .collect();
        if iters.is_empty() {
            if !unique_ids.is_empty() {
                return None;
            }
            let vals = self.resolve_f64s(entity_map, values, cache, db_time, max_age_us)?;
            return (!vals.is_empty() && vals.iter().all(|v| v.is_finite() && *v > 0.0))
                .then_some(db_time);
        }

        loop {
            let next_ts = iters
                .iter_mut()
                .filter_map(|it| it.peek().map(|&(&ts, _)| ts))
                .max()?;
            if let Some(lo) = min_ts
                && next_ts < lo
            {
                return None;
            }
            for it in &mut iters {
                if it.peek().is_some_and(|&(&ts, _)| ts == next_ts) {
                    it.next();
                }
            }
            let remaining_age =
                max_age_us.map(|limit| limit.saturating_sub(db_time.0.saturating_sub(next_ts.0)));
            if let Some(vals) = self.resolve_f64s(entity_map, values, cache, next_ts, remaining_age)
                && !vals.is_empty()
                && vals.iter().all(|v| v.is_finite() && *v > 0.0)
            {
                return Some(next_ts);
            }
        }
    }
}

fn is_cache_evaluable(expr: &eql::Expr) -> bool {
    match expr {
        eql::Expr::ComponentPart(_) | eql::Expr::FloatLiteral(_) => true,
        eql::Expr::ArrayAccess(inner, _) => is_cache_evaluable(inner),
        eql::Expr::Tuple(items) => !items.is_empty() && items.iter().all(is_cache_evaluable),
        eql::Expr::BinaryOp(l, r, _) => is_cache_evaluable(l) && is_cache_evaluable(r),
        _ => false,
    }
}

fn eval_cached_expr(
    expr: &eql::Expr,
    entity_map: &EntityMap,
    values: &Query<&'static ComponentValue>,
    cache: &TelemetryCache,
    db_time: Timestamp,
    max_age_us: Option<i64>,
    out: &mut Vec<f64>,
) -> Option<()> {
    match expr {
        eql::Expr::ComponentPart(part) => {
            if let Some((_, val)) = cache.sample_at_or_before(&part.id, db_time) {
                push_component_f64s(val, out)
            } else if max_age_us.is_none() && !cache.has_series(&part.id) {
                let entity = entity_map.get(&part.id)?;
                let val = values.get(*entity).ok()?;
                push_component_f64s(val, out)
            } else {
                None
            }
        }
        eql::Expr::FloatLiteral(v) => {
            out.push(*v);
            Some(())
        }
        eql::Expr::ArrayAccess(inner, idx) => {
            let mut tmp = Vec::new();
            eval_cached_expr(
                inner, entity_map, values, cache, db_time, max_age_us, &mut tmp,
            )?;
            out.push(*tmp.get(*idx)?);
            Some(())
        }
        eql::Expr::Tuple(items) => {
            for item in items {
                eval_cached_expr(item, entity_map, values, cache, db_time, max_age_us, out)?;
            }
            Some(())
        }
        eql::Expr::BinaryOp(l, r, op) => {
            let mut lv = Vec::new();
            let mut rv = Vec::new();
            eval_cached_expr(l, entity_map, values, cache, db_time, max_age_us, &mut lv)?;
            eval_cached_expr(r, entity_map, values, cache, db_time, max_age_us, &mut rv)?;
            let n = lv.len().max(rv.len());
            if lv.is_empty() || rv.is_empty() {
                return None;
            }
            for i in 0..n {
                let a = lv[i.min(lv.len() - 1)];
                let b = rv[i.min(rv.len() - 1)];
                let v = match op {
                    eql::BinaryOp::Add => a + b,
                    eql::BinaryOp::Sub => a - b,
                    eql::BinaryOp::Mul => a * b,
                    eql::BinaryOp::Div => a / b,
                };
                out.push(v);
            }
            Some(())
        }
        _ => None,
    }
}

/// 2x2 symmetric covariance semi-axes `(major, minor, theta_rad)` at `confidence_pct` (0..100).
pub(crate) fn cov2d_semi_axes(
    puu: f64,
    puv: f64,
    pvv: f64,
    confidence_pct: f64,
) -> Option<(f64, f64, f64)> {
    if !puu.is_finite() || !puv.is_finite() || !pvv.is_finite() {
        return None;
    }
    let tr = puu + pvv;
    let diff = puu - pvv;
    let disc = (0.25 * diff * diff + puv * puv).sqrt();
    let lam1 = (0.5 * tr + disc).max(0.0);
    let lam2 = (0.5 * tr - disc).max(0.0);
    if lam1 <= 1e-9 && lam2 <= 1e-9 {
        return None;
    }
    let p = (confidence_pct / 100.0).clamp(0.01, 0.9999);
    let k = (-2.0 * (1.0 - p).ln()).sqrt();
    let theta = 0.5 * (2.0 * puv).atan2(diff);
    Some((k * lam1.sqrt(), k * lam2.sqrt(), theta))
}

fn push_component_f64s(value: &ComponentValue, out: &mut Vec<f64>) -> Option<()> {
    match value {
        ComponentValue::F64(a) => out.extend(a.buf.as_buf().iter().copied()),
        ComponentValue::F32(a) => out.extend(a.buf.as_buf().iter().map(|&x| f64::from(x))),
        ComponentValue::I64(a) => out.extend(a.buf.as_buf().iter().map(|&x| x as f64)),
        ComponentValue::I32(a) => out.extend(a.buf.as_buf().iter().map(|&x| f64::from(x))),
        ComponentValue::I16(a) => out.extend(a.buf.as_buf().iter().map(|&x| f64::from(x))),
        ComponentValue::I8(a) => out.extend(a.buf.as_buf().iter().map(|&x| f64::from(x))),
        ComponentValue::U64(a) => out.extend(a.buf.as_buf().iter().map(|&x| x as f64)),
        ComponentValue::U32(a) => out.extend(a.buf.as_buf().iter().map(|&x| f64::from(x))),
        ComponentValue::U16(a) => out.extend(a.buf.as_buf().iter().map(|&x| f64::from(x))),
        ComponentValue::U8(a) => out.extend(a.buf.as_buf().iter().map(|&x| f64::from(x))),
        ComponentValue::Bool(a) => {
            out.extend(a.buf.as_buf().iter().map(|&b| if b { 1.0 } else { 0.0 }))
        }
    }
    Some(())
}

fn collect_ids(expr: &eql::Expr, out: &mut Vec<ComponentId>) {
    match expr {
        eql::Expr::ComponentPart(part) => out.push(part.id),
        eql::Expr::Time(comp) => out.push(comp.id),
        eql::Expr::ArrayAccess(inner, _)
        | eql::Expr::Formula(_, inner)
        | eql::Expr::Last(inner, _)
        | eql::Expr::First(inner, _) => collect_ids(inner, out),
        eql::Expr::Tuple(items) => {
            for item in items {
                collect_ids(item, out);
            }
        }
        eql::Expr::BinaryOp(l, r, _) => {
            collect_ids(l, out);
            collect_ids(r, out);
        }
        eql::Expr::FloatLiteral(_) | eql::Expr::StringLiteral(_) => {}
    }
}

struct CompiledMarker {
    pos: CompiledSlot,
    active: Option<CompiledSlot>,
    size: Option<CompiledSlot>,
    label_eql: Option<CompiledSlot>,
    highlight_eql: Option<CompiledSlot>,
    filter: Option<CompiledSlot>,
}

struct CompiledEllipse {
    center: CompiledSlot,
    covariance: CompiledSlot,
    active: Option<CompiledSlot>,
}

enum CompiledOverlay {
    Marker(Box<CompiledMarker>),
    Ellipse(Box<CompiledEllipse>),
}

#[derive(Component, Default)]
pub struct VideoOverlays {
    pub specs: Vec<VideoOverlay>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub frame_time_eql: Option<String>,
    frame_time: Option<CompiledSlot>,
    compiled: Vec<CompiledOverlay>,
}

impl VideoOverlays {
    pub fn new(
        specs: Vec<VideoOverlay>,
        width: Option<u32>,
        height: Option<u32>,
        frame_time_eql: Option<String>,
    ) -> Self {
        let compiled = specs
            .iter()
            .map(|spec| match spec {
                VideoOverlay::Marker {
                    pos,
                    active,
                    size,
                    label_eql,
                    highlight_eql,
                    filter_eql,
                    ..
                } => CompiledOverlay::Marker(Box::new(CompiledMarker {
                    pos: CompiledSlot::new(pos.clone()),
                    active: active.clone().map(CompiledSlot::new),
                    size: size.clone().map(CompiledSlot::new),
                    label_eql: label_eql.clone().map(CompiledSlot::new),
                    highlight_eql: highlight_eql.clone().map(CompiledSlot::new),
                    filter: filter_eql.clone().map(CompiledSlot::new),
                })),
                VideoOverlay::Ellipse {
                    center,
                    covariance,
                    active,
                    ..
                } => CompiledOverlay::Ellipse(Box::new(CompiledEllipse {
                    center: CompiledSlot::new(center.clone()),
                    covariance: CompiledSlot::new(covariance.clone()),
                    active: active.clone().map(CompiledSlot::new),
                })),
            })
            .collect();
        let frame_time = frame_time_eql.clone().map(CompiledSlot::new);
        Self {
            specs,
            width,
            height,
            frame_time_eql,
            frame_time,
            compiled,
        }
    }

    pub fn nominal_size(&self) -> Option<(u32, u32)> {
        match (self.width, self.height) {
            (Some(w), Some(h)) if w > 0 && h > 0 => Some((w, h)),
            _ => None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    /// Resolve optional physical capture timestamp in microseconds for raw sensor cameras.
    pub fn resolve_frame_time(
        &self,
        entity_map: &EntityMap,
        values: &Query<&'static ComponentValue>,
        cache: &TelemetryCache,
        db_time: Timestamp,
    ) -> Option<Timestamp> {
        let slot = self.frame_time.as_ref()?;
        if !slot.ready {
            return None;
        }
        const MAX_AGE_US: i64 = 150_000;
        let ns_vals = if !slot.direct_ids.is_empty() {
            let mut out = Vec::with_capacity(slot.direct_ids.len());
            for id in &slot.direct_ids {
                let (sample_ts, val) = cache.sample_at_or_before(id, db_time)?;
                let age = db_time.0.saturating_sub(sample_ts.0);
                if !(0..=MAX_AGE_US).contains(&age) {
                    return None;
                }
                push_component_i128s(val, &mut out)?;
            }
            out
        } else if let Some(expr) = &slot.cached_expr {
            let mut exact = Vec::new();
            if eval_cached_i128(expr, cache, db_time, MAX_AGE_US, &mut exact).is_some() {
                exact
            } else {
                let vals =
                    slot.resolve_f64s(entity_map, values, cache, db_time, Some(MAX_AGE_US))?;
                f64s_to_i128s(&vals)?
            }
        } else {
            let vals = slot.resolve_f64s(entity_map, values, cache, db_time, Some(MAX_AGE_US))?;
            f64s_to_i128s(&vals)?
        };
        let cap_ns = match ns_vals.as_slice() {
            [ent, lat] if *ent > *lat && *ent > 0 => ent - lat,
            [cap] if *cap > 0 => *cap,
            _ => return None,
        };
        i64::try_from(cap_ns / 1_000).ok().map(Timestamp)
    }

    pub fn eql_strings(&self) -> impl Iterator<Item = &str> {
        self.frame_time_eql
            .as_deref()
            .into_iter()
            .chain(self.specs.iter().flat_map(|spec| {
                match spec {
                    VideoOverlay::Marker {
                        pos,
                        active,
                        size,
                        label_eql,
                        highlight_eql,
                        filter_eql,
                        ..
                    } => [
                        Some(pos.as_str()),
                        active.as_deref(),
                        size.as_deref(),
                        label_eql.as_deref(),
                        highlight_eql.as_deref(),
                        filter_eql.as_deref(),
                    ]
                    .into_iter()
                    .flatten(),
                    VideoOverlay::Ellipse {
                        center,
                        covariance,
                        active,
                        ..
                    } => [
                        Some(center.as_str()),
                        Some(covariance.as_str()),
                        active.as_deref(),
                        None,
                        None,
                        None,
                    ]
                    .into_iter()
                    .flatten(),
                }
            }))
    }
}

fn f64s_to_i128s(vals: &[f64]) -> Option<Vec<i128>> {
    let mut out = Vec::with_capacity(vals.len());
    for &v in vals {
        if !v.is_finite() || v.abs() > 1e25 {
            return None;
        }
        out.push(v.round() as i128);
    }
    (!out.is_empty()).then_some(out)
}

fn push_component_i128s(value: &ComponentValue, out: &mut Vec<i128>) -> Option<()> {
    let start = out.len();
    match value {
        ComponentValue::U64(a) => out.extend(a.buf.as_buf().iter().map(|&v| i128::from(v))),
        ComponentValue::I64(a) => out.extend(a.buf.as_buf().iter().map(|&v| i128::from(v))),
        ComponentValue::U32(a) => out.extend(a.buf.as_buf().iter().map(|&v| i128::from(v))),
        ComponentValue::I32(a) => out.extend(a.buf.as_buf().iter().map(|&v| i128::from(v))),
        ComponentValue::U16(a) => out.extend(a.buf.as_buf().iter().map(|&v| i128::from(v))),
        ComponentValue::I16(a) => out.extend(a.buf.as_buf().iter().map(|&v| i128::from(v))),
        ComponentValue::U8(a) => out.extend(a.buf.as_buf().iter().map(|&v| i128::from(v))),
        ComponentValue::I8(a) => out.extend(a.buf.as_buf().iter().map(|&v| i128::from(v))),
        ComponentValue::F64(a) => {
            for &v in a.buf.as_buf() {
                if !v.is_finite() || v.abs() > 1e25 {
                    return None;
                }
                out.push(v.round() as i128);
            }
        }
        ComponentValue::F32(a) => {
            for &v in a.buf.as_buf() {
                if !v.is_finite() || v.abs() > 1e25 {
                    return None;
                }
                out.push(v.round() as i128);
            }
        }
        ComponentValue::Bool(_) => return None,
    }
    (out.len() > start).then_some(())
}

fn eval_cached_i128(
    expr: &eql::Expr,
    cache: &TelemetryCache,
    db_time: Timestamp,
    max_age_us: i64,
    out: &mut Vec<i128>,
) -> Option<()> {
    match expr {
        eql::Expr::ComponentPart(part) => {
            let (sample_ts, val) = cache.sample_at_or_before(&part.id, db_time)?;
            let age = db_time.0.saturating_sub(sample_ts.0);
            if !(0..=max_age_us).contains(&age) {
                return None;
            }
            push_component_i128s(val, out)
        }
        eql::Expr::ArrayAccess(inner, idx) => {
            let mut tmp = Vec::new();
            eval_cached_i128(inner, cache, db_time, max_age_us, &mut tmp)?;
            out.push(*tmp.get(*idx)?);
            Some(())
        }
        eql::Expr::Tuple(items) => {
            for item in items {
                eval_cached_i128(item, cache, db_time, max_age_us, out)?;
            }
            Some(())
        }
        eql::Expr::BinaryOp(l, r, op @ (eql::BinaryOp::Add | eql::BinaryOp::Sub)) => {
            let mut lv = Vec::new();
            let mut rv = Vec::new();
            eval_cached_i128(l, cache, db_time, max_age_us, &mut lv)?;
            eval_cached_i128(r, cache, db_time, max_age_us, &mut rv)?;
            if lv.is_empty() || rv.is_empty() {
                return None;
            }
            let n = lv.len().max(rv.len());
            for i in 0..n {
                let a = lv[i.min(lv.len() - 1)];
                let b = rv[i.min(rv.len() - 1)];
                let v = match op {
                    eql::BinaryOp::Add => a.checked_add(b)?,
                    eql::BinaryOp::Sub => a.checked_sub(b)?,
                    _ => unreachable!(),
                };
                out.push(v);
            }
            Some(())
        }
        _ => None,
    }
}

pub fn compile_video_overlays(
    mut overlays: Query<&mut VideoOverlays>,
    eql_ctx: Res<EqlContext>,
    geo_ctx: Res<GeoContext>,
) {
    for mut vo in overlays.iter_mut() {
        if let Some(ft) = &mut vo.frame_time {
            ft.compile(&eql_ctx, &geo_ctx);
        }
        for item in &mut vo.compiled {
            match item {
                CompiledOverlay::Marker(marker) => {
                    let CompiledMarker {
                        pos,
                        active,
                        size,
                        label_eql,
                        highlight_eql,
                        filter,
                    } = marker.as_mut();
                    pos.compile(&eql_ctx, &geo_ctx);
                    if let Some(s) = active {
                        s.compile(&eql_ctx, &geo_ctx);
                    }
                    if let Some(s) = size {
                        s.compile(&eql_ctx, &geo_ctx);
                    }
                    if let Some(s) = label_eql {
                        s.compile(&eql_ctx, &geo_ctx);
                    }
                    if let Some(s) = highlight_eql {
                        s.compile(&eql_ctx, &geo_ctx);
                    }
                    if let Some(s) = filter {
                        s.compile(&eql_ctx, &geo_ctx);
                    }
                }
                CompiledOverlay::Ellipse(ellipse) => {
                    let CompiledEllipse {
                        center,
                        covariance,
                        active,
                    } = ellipse.as_mut();
                    center.compile(&eql_ctx, &geo_ctx);
                    covariance.compile(&eql_ctx, &geo_ctx);
                    if let Some(s) = active {
                        s.compile(&eql_ctx, &geo_ctx);
                    }
                }
            }
        }
    }
}

fn draw_halo_text(
    painter: &egui::Painter,
    pos: Pos2,
    align: Align2,
    text: &str,
    font: FontId,
    color: Color32,
) {
    let halo = Color32::from_rgba_unmultiplied(0, 0, 0, 210);
    for (dx, dy) in [(-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)] {
        painter.text(pos + Vec2::new(dx, dy), align, text, font.clone(), halo);
    }
    painter.text(pos, align, text, font, color);
}

#[allow(clippy::too_many_arguments)]
pub fn paint_video_overlays(
    painter: &egui::Painter,
    image_rect: Rect,
    src_size: Vec2,
    overlays: &VideoOverlays,
    entity_map: &EntityMap,
    values: &Query<&'static ComponentValue>,
    cache: &TelemetryCache,
    db_time: Timestamp,
    has_video: bool,
) {
    if overlays.is_empty() || src_size.x <= 0.0 || src_size.y <= 0.0 {
        return;
    }
    let clipped = painter.with_clip_rect(image_rect);
    let sx = image_rect.width() / src_size.x;
    let sy = image_rect.height() / src_size.y;
    let to_screen = |u: f64, v: f64| -> Pos2 {
        Pos2::new(
            image_rect.min.x + (u as f32) * sx,
            image_rect.min.y + (v as f32) * sy,
        )
    };

    if !has_video {
        // Subtle U (red) / V (green) image-plane border when displaying telemetry-only frames.
        clipped.line_segment(
            [image_rect.left_top(), image_rect.right_top()],
            Stroke::new(1.5_f32, Color32::from_rgb(200, 60, 60)),
        );
        clipped.line_segment(
            [image_rect.left_top(), image_rect.left_bottom()],
            Stroke::new(1.5_f32, Color32::from_rgb(60, 190, 90)),
        );
    }

    let mut det_count = 0usize;
    let mut track_count = 0usize;
    let mut locked_label: Option<String> = None;

    // Pass 1: Covariance ellipses underneath markers.
    for (spec, comp) in overlays.specs.iter().zip(overlays.compiled.iter()) {
        let (
            VideoOverlay::Ellipse {
                confidence,
                color,
                line_width,
                dashed,
                label,
                max_age_ms,
                ..
            },
            CompiledOverlay::Ellipse(ellipse),
        ) = (spec, comp)
        else {
            continue;
        };
        let CompiledEllipse {
            center,
            covariance,
            active,
        } = ellipse.as_ref();
        let max_age_us = max_age_ms.map(|ms| (ms as i64) * 1_000);
        if let Some(act) = active {
            let Some(v) = act.resolve_scalar(entity_map, values, cache, db_time, max_age_us) else {
                continue;
            };
            if v <= 0.0 {
                continue;
            }
        }
        let Some(uv) = center.resolve_f64s(entity_map, values, cache, db_time, max_age_us) else {
            continue;
        };
        let Some(cov) = covariance.resolve_f64s(entity_map, values, cache, db_time, max_age_us)
        else {
            continue;
        };
        if uv.len() < 2 || cov.len() < 3 {
            continue;
        }
        let (u, v) = (uv[0], uv[1]);
        let (puu, puv, pvv) = (cov[0], cov[1], cov[2]);
        if !u.is_finite()
            || !v.is_finite()
            || !puu.is_finite()
            || !puv.is_finite()
            || !pvv.is_finite()
            || (u == 0.0 && v == 0.0 && puu <= 0.0 && pvv <= 0.0)
        {
            continue;
        }
        let Some((a, b, theta)) = cov2d_semi_axes(puu, puv, pvv, confidence.unwrap_or(70.0)) else {
            continue;
        };
        let (st, ct) = theta.sin_cos();

        let c32 = color.into_color32();
        let stroke = Stroke::new(line_width.unwrap_or(1.5), c32);
        const N: usize = 48;
        let mut pts = Vec::with_capacity(N + 1);
        for i in 0..=N {
            let phi = (i as f64) * std::f64::consts::TAU / (N as f64);
            let (sp, cp) = phi.sin_cos();
            let du = a * cp * ct - b * sp * st;
            let dv = a * cp * st + b * sp * ct;
            pts.push(to_screen(u + du, v + dv));
        }
        if *dashed {
            for seg in (0..N).step_by(2) {
                clipped.line_segment([pts[seg], pts[seg + 1]], stroke);
            }
        } else {
            clipped.add(egui::Shape::line(pts, stroke));
        }

        let center_px = to_screen(u, v);
        let ch = 5.0;
        clipped.line_segment(
            [
                center_px - Vec2::new(ch, 0.0),
                center_px + Vec2::new(ch, 0.0),
            ],
            Stroke::new(1.5_f32, c32),
        );
        clipped.line_segment(
            [
                center_px - Vec2::new(0.0, ch),
                center_px + Vec2::new(0.0, ch),
            ],
            Stroke::new(1.5_f32, c32),
        );
        if let Some(lbl) = label {
            draw_halo_text(
                &clipped,
                center_px + Vec2::new(6.0, -6.0),
                Align2::LEFT_BOTTOM,
                lbl,
                FontId::monospace(10.0),
                c32,
            );
        }
    }

    // Pass 2 (regular markers) then Pass 3 (highlighted/locked reticles on top).
    for draw_highlighted in [false, true] {
        for (spec, comp) in overlays.specs.iter().zip(overlays.compiled.iter()) {
            let (
                VideoOverlay::Marker {
                    shape,
                    radius,
                    color,
                    line_width,
                    label,
                    highlight_mask,
                    highlight_color,
                    group,
                    max_age_ms,
                    ..
                },
                CompiledOverlay::Marker(marker),
            ) = (spec, comp)
            else {
                continue;
            };
            let CompiledMarker {
                pos,
                active,
                size,
                label_eql,
                highlight_eql,
                filter,
            } = marker.as_ref();
            let max_age_us = max_age_ms.map(|ms| (ms as i64) * 1_000);
            let sample_time = if let Some(flt) = filter {
                let Some(ts) =
                    flt.latest_positive_timestamp(entity_map, values, cache, db_time, max_age_us)
                else {
                    continue;
                };
                ts
            } else {
                db_time
            };
            if let Some(act) = active {
                let Some(v) =
                    act.resolve_scalar(entity_map, values, cache, sample_time, max_age_us)
                else {
                    continue;
                };
                if v <= 0.0 {
                    continue;
                }
            }
            let Some(uv) = pos.resolve_f64s(entity_map, values, cache, sample_time, max_age_us)
            else {
                continue;
            };
            if uv.len() < 2 {
                continue;
            }
            let (u, v) = (uv[0], uv[1]);
            if !u.is_finite()
                || !v.is_finite()
                || (active.is_none() && u == 0.0 && v == 0.0)
                || u < -src_size.x as f64
                || u > 2.0 * src_size.x as f64
                || v < -src_size.y as f64
                || v > 2.0 * src_size.y as f64
            {
                continue;
            }

            let highlighted = if let Some(hl) = highlight_eql {
                hl.resolve_scalar(entity_map, values, cache, sample_time, max_age_us)
                    .map(|val| match highlight_mask {
                        Some(mask) => ((val.max(0.0) as u64) & mask) != 0,
                        None => val > 0.0,
                    })
                    .unwrap_or(false)
            } else {
                false
            };
            if highlighted != draw_highlighted {
                continue;
            }

            let dyn_label = label_eql
                .as_ref()
                .and_then(|s| s.resolve_scalar(entity_map, values, cache, sample_time, max_age_us))
                .map(|val| format!("{}", val.round() as i64));

            match group.as_deref() {
                Some("det") => det_count += 1,
                Some("track") => track_count += 1,
                _ => {}
            }
            if highlighted {
                locked_label = Some(match &dyn_label {
                    Some(id) => format!("LOCKED #{id}"),
                    None => "LOCKED".to_string(),
                });
            }

            let p = to_screen(u, v);
            let c32 = if highlighted {
                highlight_color
                    .unwrap_or(impeller_wkt::Color::rgb(1.0, 0.85, 0.0))
                    .into_color32()
            } else {
                color.into_color32()
            };
            let lw = if highlighted {
                line_width.unwrap_or(1.8).max(2.6)
            } else {
                line_width.unwrap_or(1.5)
            };
            let r = radius.unwrap_or(5.5) * sx.min(sy).clamp(0.6, 2.0);

            if let Some(sz_slot) = size
                && let Some(wh) =
                    sz_slot.resolve_f64s(entity_map, values, cache, sample_time, max_age_us)
                && wh.len() >= 2
                && wh[0].is_finite()
                && wh[1].is_finite()
                && wh[0] > 1.0
                && wh[1] > 1.0
            {
                let bw = (wh[0] as f32) * sx;
                let bh = (wh[1] as f32) * sy;
                let box_rect = Rect::from_center_size(p, Vec2::new(bw, bh));
                clipped.rect_stroke(
                    box_rect,
                    0.0,
                    Stroke::new(1.0_f32, c32.gamma_multiply(0.65)),
                    egui::StrokeKind::Middle,
                );
            }

            if highlighted {
                // High-contrast lock reticle: dark shadow underneath bold gold corner brackets + ring.
                let b = (r * 2.7).max(15.0);
                let arm = b * 0.45;
                let shadow = Stroke::new(lw + 2.2, Color32::from_rgba_unmultiplied(0, 0, 0, 220));
                let bracket = Stroke::new(lw, c32);
                for stroke in [shadow, bracket] {
                    for (dx, dy) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
                        let corner = p + Vec2::new(dx * b, dy * b);
                        clipped.line_segment([corner, corner - Vec2::new(dx * arm, 0.0)], stroke);
                        clipped.line_segment([corner, corner - Vec2::new(0.0, dy * arm)], stroke);
                    }
                    clipped.circle_stroke(p, r.max(7.0), stroke);
                }
                clipped.line_segment(
                    [p - Vec2::new(5.5, 0.0), p + Vec2::new(5.5, 0.0)],
                    Stroke::new(1.8_f32, c32),
                );
                clipped.line_segment(
                    [p - Vec2::new(0.0, 5.5), p + Vec2::new(0.0, 5.5)],
                    Stroke::new(1.8_f32, c32),
                );
            } else {
                match shape {
                    OverlayShape::Ring => {
                        clipped.circle_stroke(p, r, Stroke::new(lw, c32));
                    }
                    OverlayShape::Circle => {
                        clipped.circle_filled(p, r, c32);
                    }
                    OverlayShape::Cross => {
                        clipped.line_segment(
                            [p + Vec2::new(-r, -r), p + Vec2::new(r, r)],
                            Stroke::new(lw, c32),
                        );
                        clipped.line_segment(
                            [p + Vec2::new(-r, r), p + Vec2::new(r, -r)],
                            Stroke::new(lw, c32),
                        );
                    }
                    OverlayShape::Plus => {
                        clipped.line_segment(
                            [p - Vec2::new(r, 0.0), p + Vec2::new(r, 0.0)],
                            Stroke::new(lw, c32),
                        );
                        clipped.line_segment(
                            [p - Vec2::new(0.0, r), p + Vec2::new(0.0, r)],
                            Stroke::new(lw, c32),
                        );
                    }
                    OverlayShape::Diamond => {
                        let pts = vec![
                            p + Vec2::new(0.0, -r),
                            p + Vec2::new(r, 0.0),
                            p + Vec2::new(0.0, r),
                            p + Vec2::new(-r, 0.0),
                            p + Vec2::new(0.0, -r),
                        ];
                        clipped.add(egui::Shape::line(pts, Stroke::new(lw, c32)));
                    }
                    OverlayShape::Box => {
                        clipped.rect_stroke(
                            Rect::from_center_size(p, Vec2::splat(r * 2.0)),
                            0.0,
                            Stroke::new(lw, c32),
                            egui::StrokeKind::Middle,
                        );
                    }
                }
            }

            let text = if highlighted {
                match &dyn_label {
                    Some(id) => Some(format!("LOCK #{id}")),
                    None => label.clone().or_else(|| Some("LOCK".to_string())),
                }
            } else {
                match (label.as_deref(), dyn_label.as_deref()) {
                    (Some(a), Some(b)) => Some(format!("{a}{b}")),
                    (Some(a), None) => Some(a.to_string()),
                    (None, Some(b)) => Some(b.to_string()),
                    (None, None) => None,
                }
            };
            if let Some(txt) = text {
                let offset = if highlighted {
                    Vec2::new((r * 2.7).max(15.0) + 4.0, -(r * 1.4).max(9.0))
                } else {
                    Vec2::new(r + 2.0, -r * 0.5)
                };
                draw_halo_text(
                    &clipped,
                    p + offset,
                    Align2::LEFT_CENTER,
                    &txt,
                    FontId::monospace(if highlighted { 11.5 } else { 9.5 }),
                    c32,
                );
            }
        }
    }

    // Compact status badge + bottom-left actor legend when detection/track overlays are active.
    if det_count > 0 || track_count > 0 || locked_label.is_some() {
        let (status, badge_color) = match locked_label {
            Some(ref lock) => (
                format!("{lock} · DETS {det_count}"),
                Color32::from_rgb(255, 220, 40),
            ),
            None => (
                format!("PRELOCK · DETS {det_count} · TRACKS {track_count}"),
                Color32::from_rgb(210, 175, 255),
            ),
        };
        let font = FontId::monospace(10.5);
        let galley = clipped.layout_no_wrap(status.clone(), font.clone(), badge_color);
        let pill = Rect::from_min_size(
            image_rect.left_top() + Vec2::new(6.0, 6.0),
            galley.size() + Vec2::new(10.0, 5.0),
        );
        clipped.rect_filled(pill, 3.0, Color32::from_rgba_unmultiplied(12, 16, 22, 210));
        clipped.rect_stroke(
            pill,
            3.0,
            Stroke::new(1.0_f32, badge_color.gamma_multiply(0.85)),
            egui::StrokeKind::Middle,
        );
        clipped.galley(pill.min + Vec2::new(5.0, 2.5), galley, badge_color);

        if image_rect.width() >= 260.0 {
            let items: [(&str, Color32); 4] = [
                ("O DET", Color32::from_rgb(255, 85, 85)),
                ("* TRK", Color32::from_rgb(185, 145, 255)),
                ("[+] LOCK", Color32::from_rgb(255, 220, 40)),
                ("() PRIOR", Color32::from_rgb(80, 165, 255)),
            ];
            let lfont = FontId::monospace(9.5);
            let galleys: Vec<_> = items
                .iter()
                .map(|(txt, col)| {
                    (
                        clipped.layout_no_wrap((*txt).to_string(), lfont.clone(), *col),
                        *col,
                    )
                })
                .collect();
            let gap = 10.0_f32;
            let total_w: f32 = galleys.iter().map(|(g, _)| g.size().x).sum::<f32>()
                + gap * (galleys.len() as f32 - 1.0);
            let max_h = galleys
                .iter()
                .map(|(g, _)| g.size().y)
                .fold(0.0_f32, f32::max);
            let lpill = Rect::from_min_size(
                Pos2::new(image_rect.min.x + 6.0, image_rect.max.y - max_h - 11.0),
                Vec2::new(total_w + 12.0, max_h + 5.0),
            );
            clipped.rect_filled(lpill, 3.0, Color32::from_rgba_unmultiplied(12, 16, 22, 195));
            let mut x = lpill.min.x + 6.0;
            for (g, col) in galleys {
                let w = g.size().x;
                clipped.galley(Pos2::new(x, lpill.min.y + 2.5), g, col);
                x += w + gap;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use bevy::ecs::system::SystemState;
    use impeller::schema::Schema;
    use impeller::types::PrimType;

    use super::*;

    fn test_component(name: &str, ty: PrimType, shape: &[usize]) -> Arc<eql::Component> {
        Arc::new(eql::Component::new(
            name.into(),
            ComponentId::new(name),
            Schema::new(ty, shape).unwrap(),
        ))
    }

    fn u64_vec(vals: &[u64]) -> ComponentValue {
        ComponentValue::U64(
            nox::Array::from_shape_vec(smallvec::smallvec![vals.len()], vals.to_vec()).unwrap(),
        )
    }

    fn f64_vec(vals: &[f64]) -> ComponentValue {
        ComponentValue::F64(
            nox::Array::from_shape_vec(smallvec::smallvec![vals.len()], vals.to_vec()).unwrap(),
        )
    }

    fn f32_vec(vals: &[f32]) -> ComponentValue {
        ComponentValue::F32(
            nox::Array::from_shape_vec(smallvec::smallvec![vals.len()], vals.to_vec()).unwrap(),
        )
    }

    #[test]
    fn compiled_slot_formula_samples_at_requested_time() {
        let pixels_id = ComponentId::new("d.pixels");
        let eql_ctx = EqlContext(eql::Context::from_leaves(
            [test_component("d.pixels", PrimType::F32, &[2])],
            Timestamp(0),
            Timestamp(10_000),
        ));
        let geo_ctx = GeoContext::default();

        let mut world = World::new();
        // ECS holds the newer playhead value (900, 900).
        let ent = world.spawn(f32_vec(&[900.0, 900.0])).id();
        let entity_map = EntityMap(HashMap::from([(pixels_id, ent)]));

        let mut cache = TelemetryCache::default();
        cache.insert(pixels_id, Timestamp(1_000), f32_vec(&[100.0, 200.0]));
        cache.insert(pixels_id, Timestamp(5_000), f32_vec(&[900.0, 900.0]));

        let mut slot = CompiledSlot::new("d.pixels.cast(f64)".into());
        slot.compile(&eql_ctx, &geo_ctx);
        assert!(slot.ready);
        assert!(slot.compiled.is_some());

        let mut state: SystemState<Query<&'static ComponentValue>> = SystemState::new(&mut world);
        let values = state.get(&world).unwrap();

        let at_1000 = slot
            .resolve_f64s(&entity_map, &values, &cache, Timestamp(1_000), None)
            .expect("samples cached value at db_time");
        assert_eq!(at_1000, vec![100.0, 200.0]);
    }

    #[test]
    fn latest_positive_timestamp_handles_indexed_arithmetic_tuple_and_formula() {
        let valid_id = ComponentId::new("d.valid");
        let score_id = ComponentId::new("d.score");
        let a_id = ComponentId::new("d.a");
        let b_id = ComponentId::new("d.b");
        let eql_ctx = EqlContext(eql::Context::from_leaves(
            [
                test_component("d.valid", PrimType::F64, &[2]),
                test_component("d.score", PrimType::F64, &[1]),
                test_component("d.a", PrimType::F64, &[1]),
                test_component("d.b", PrimType::F64, &[1]),
            ],
            Timestamp(0),
            Timestamp(10_000),
        ));
        let geo_ctx = GeoContext::default();
        let mut world = World::new();
        let entity_map = EntityMap::default();

        let mut cache = TelemetryCache::default();
        cache.insert(valid_id, Timestamp(100), f64_vec(&[0.0, 1.0]));
        cache.insert(valid_id, Timestamp(200), f64_vec(&[1.0, 0.0]));

        cache.insert(score_id, Timestamp(100), f64_vec(&[0.8]));
        cache.insert(score_id, Timestamp(200), f64_vec(&[0.2]));

        cache.insert(a_id, Timestamp(100), f64_vec(&[1.0]));
        cache.insert(b_id, Timestamp(100), f64_vec(&[1.0]));
        cache.insert(a_id, Timestamp(200), f64_vec(&[1.0]));
        cache.insert(b_id, Timestamp(200), f64_vec(&[0.0]));

        let mut state: SystemState<Query<&'static ComponentValue>> = SystemState::new(&mut world);
        let values = state.get(&world).unwrap();

        // Indexed filter d.valid[1]: positive at 100, zero at 200.
        let mut idx_slot = CompiledSlot::new("d.valid[1]".into());
        idx_slot.compile(&eql_ctx, &geo_ctx);
        assert_eq!(
            idx_slot.latest_positive_timestamp(&entity_map, &values, &cache, Timestamp(250), None),
            Some(Timestamp(100))
        );

        // Arithmetic filter d.score - 0.5: positive at 100 (0.3), negative at 200 (-0.3).
        let mut arith_slot = CompiledSlot::new("d.score - 0.5".into());
        arith_slot.compile(&eql_ctx, &geo_ctx);
        assert_eq!(
            arith_slot.latest_positive_timestamp(
                &entity_map,
                &values,
                &cache,
                Timestamp(250),
                None
            ),
            Some(Timestamp(100))
        );
        // Respects max_age_us window.
        assert_eq!(
            arith_slot.latest_positive_timestamp(
                &entity_map,
                &values,
                &cache,
                Timestamp(250),
                Some(100)
            ),
            None
        );

        // Tuple filter (d.a, d.b): both positive only at 100 (at 200, b is 0).
        let mut tuple_slot = CompiledSlot::new("(d.a, d.b)".into());
        tuple_slot.compile(&eql_ctx, &geo_ctx);
        assert_eq!(
            tuple_slot.latest_positive_timestamp(
                &entity_map,
                &values,
                &cache,
                Timestamp(250),
                None
            ),
            Some(Timestamp(100))
        );

        // Compiled formula filter: cast(f64) with arithmetic.
        let mut cast_slot = CompiledSlot::new("d.score.cast(f64) - 0.5".into());
        cast_slot.compile(&eql_ctx, &geo_ctx);
        assert_eq!(
            cast_slot.latest_positive_timestamp(&entity_map, &values, &cache, Timestamp(250), None),
            Some(Timestamp(100))
        );
    }

    #[test]
    fn resolve_frame_time_handles_two_element_component_and_expressions() {
        let timing_id = ComponentId::new("cam.timing");
        let ent_id = ComponentId::new("cam.ent");
        let lat_id = ComponentId::new("cam.lat");
        let cap_id = ComponentId::new("cam.cap");
        let eql_ctx = EqlContext(eql::Context::from_leaves(
            [
                test_component("cam.timing", PrimType::U64, &[2]),
                test_component("cam.ent", PrimType::U64, &[1]),
                test_component("cam.lat", PrimType::U64, &[1]),
                test_component("cam.cap", PrimType::F64, &[1]),
            ],
            Timestamp(0),
            Timestamp(2_000_000_000_000_000),
        ));
        let geo_ctx = GeoContext::default();
        let mut world = World::new();
        let entity_map = EntityMap::default();

        // Realistic epoch timestamps in nanoseconds (~2026) to verify exact integer math.
        let db_time = Timestamp(1_798_166_400_123_456);
        let ent_ns: u64 = 1_798_166_400_123_456_000;
        let lat_ns: u64 = 33_000_000;
        let expected_us = Timestamp(1_798_166_400_090_456);

        let mut cache = TelemetryCache::default();
        cache.insert(timing_id, db_time, u64_vec(&[ent_ns, lat_ns]));
        cache.insert(ent_id, db_time, u64_vec(&[ent_ns]));
        cache.insert(lat_id, db_time, u64_vec(&[lat_ns]));
        cache.insert(cap_id, db_time, f64_vec(&[5_000_000_000.0]));

        let mut state: SystemState<Query<&'static ComponentValue>> = SystemState::new(&mut world);
        let values = state.get(&world).unwrap();

        for (expr, expected) in [
            ("cam.timing", expected_us),
            ("(cam.ent, cam.lat)", expected_us),
            ("(cam.timing[0], cam.timing[1])", expected_us),
            ("cam.ent - cam.lat", expected_us),
            ("cam.cap.cast(f64)", Timestamp(5_000_000)),
        ] {
            let mut vo = VideoOverlays::new(vec![], None, None, Some(expr.into()));
            vo.frame_time.as_mut().unwrap().compile(&eql_ctx, &geo_ctx);
            assert_eq!(
                vo.resolve_frame_time(&entity_map, &values, &cache, db_time),
                Some(expected),
                "frame_time_eql={expr}"
            );
        }
    }

    #[test]
    fn video_overlays_preserves_partial_dimensions() {
        let partial = VideoOverlays::new(vec![], Some(640), None, None);
        assert_eq!(partial.width, Some(640));
        assert_eq!(partial.height, None);
        assert_eq!(partial.nominal_size(), None);

        let full = VideoOverlays::new(vec![], Some(640), Some(480), None);
        assert_eq!(full.width, Some(640));
        assert_eq!(full.height, Some(480));
        assert_eq!(full.nominal_size(), Some((640, 480)));
    }
}
