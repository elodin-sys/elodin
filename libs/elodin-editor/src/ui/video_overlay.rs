//! Declarative 2D telemetry overlays rendered in source-image pixel space over `video_stream`.

use bevy::prelude::*;
use bevy_egui::egui::{self, Align2, Color32, FontId, Pos2, Rect, Stroke, Vec2};
use bevy_geo_frames::GeoContext;
use impeller::types::Timestamp;
use impeller_wkt::{OverlayShape, VideoOverlay};

use super::colors::EColor;
use super::eql_slot::{EqlSlot, SampleSource, max_age_us};
use crate::EqlContext;

const LOCK_COLOR: Color32 = Color32::from_rgb(255, 216, 0);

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

struct CompiledMarker {
    pos: EqlSlot,
    active: Option<EqlSlot>,
    size: Option<EqlSlot>,
    label: Option<EqlSlot>,
    highlight: Option<EqlSlot>,
    filter: Option<EqlSlot>,
}

struct CompiledEllipse {
    center: EqlSlot,
    covariance: EqlSlot,
    active: Option<EqlSlot>,
}

enum CompiledOverlay {
    Marker(Box<CompiledMarker>),
    Ellipse(Box<CompiledEllipse>),
}

impl CompiledOverlay {
    fn new(spec: &VideoOverlay) -> Self {
        let optional = |eql: &Option<String>| eql.as_deref().map(EqlSlot::new);
        match spec {
            VideoOverlay::Marker {
                pos,
                active,
                size,
                label_eql,
                highlight_eql,
                filter_eql,
                ..
            } => Self::Marker(Box::new(CompiledMarker {
                pos: EqlSlot::new(pos),
                active: optional(active),
                size: optional(size),
                label: optional(label_eql),
                highlight: optional(highlight_eql),
                filter: optional(filter_eql),
            })),
            VideoOverlay::Ellipse {
                center,
                covariance,
                active,
                ..
            } => Self::Ellipse(Box::new(CompiledEllipse {
                center: EqlSlot::new(center),
                covariance: EqlSlot::new(covariance),
                active: optional(active),
            })),
        }
    }

    fn slots_mut(&mut self) -> impl Iterator<Item = &mut EqlSlot> {
        match self {
            Self::Marker(marker) => [
                Some(&mut marker.pos),
                marker.active.as_mut(),
                marker.size.as_mut(),
                marker.label.as_mut(),
                marker.highlight.as_mut(),
                marker.filter.as_mut(),
            ],
            Self::Ellipse(ellipse) => [
                Some(&mut ellipse.center),
                Some(&mut ellipse.covariance),
                ellipse.active.as_mut(),
                None,
                None,
                None,
            ],
        }
        .into_iter()
        .flatten()
    }
}

#[derive(Component, Default)]
pub struct VideoOverlays {
    pub specs: Vec<VideoOverlay>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub frame_time_eql: Option<String>,
    frame_time: Option<EqlSlot>,
    compiled: Vec<CompiledOverlay>,
}

impl VideoOverlays {
    pub fn new(
        specs: Vec<VideoOverlay>,
        width: Option<u32>,
        height: Option<u32>,
        frame_time_eql: Option<String>,
    ) -> Self {
        Self {
            compiled: specs.iter().map(CompiledOverlay::new).collect(),
            frame_time: frame_time_eql.as_deref().map(EqlSlot::new),
            specs,
            width,
            height,
            frame_time_eql,
        }
    }

    /// Declared pixel space of the overlay coordinates.
    pub fn nominal_size(&self) -> Option<Vec2> {
        match (self.width, self.height) {
            (Some(w), Some(h)) if w > 0 && h > 0 => Some(Vec2::new(w as f32, h as f32)),
            _ => None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.specs.is_empty()
    }

    /// When the frame that belongs at `time` was captured. Epoch nanoseconds are
    /// only good to a microsecond in `f64`, so match it to the nearest frame.
    pub fn capture_time(&self, src: SampleSource, time: Timestamp) -> Option<Timestamp> {
        const MAX_AGE_US: i64 = 150_000;
        let ns = self
            .frame_time
            .as_ref()?
            .values(src, time, Some(MAX_AGE_US))?;
        let captured_ns = match ns.as_slice() {
            [entrance, latency] => entrance - latency,
            [captured] => *captured,
            _ => return None,
        };
        (captured_ns > 0.0).then(|| Timestamp((captured_ns / 1_000.0).round() as i64))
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

pub fn compile_video_overlays(
    mut overlays: Query<&mut VideoOverlays>,
    eql_ctx: Res<EqlContext>,
    geo_ctx: Res<GeoContext>,
) {
    for mut overlays in &mut overlays {
        let overlays = &mut *overlays;
        let slots = overlays.compiled.iter_mut().flat_map(|o| o.slots_mut());
        for slot in slots.chain(&mut overlays.frame_time) {
            slot.compile(&eql_ctx, &geo_ctx);
        }
    }
}

/// Entries for the overlay kinds this pane declares, in the colors it draws them.
fn legend(specs: &[VideoOverlay]) -> Vec<(String, Color32)> {
    let grouped = |name: &str| {
        specs.iter().find_map(|spec| match spec {
            VideoOverlay::Marker { group, color, .. } if group.as_deref() == Some(name) => {
                Some(color.into_color32())
            }
            _ => None,
        })
    };
    let lock = specs.iter().find_map(|spec| match spec {
        VideoOverlay::Marker {
            highlight_eql: Some(_),
            highlight_color,
            ..
        } => Some(highlight_color.map_or(LOCK_COLOR, |color| color.into_color32())),
        _ => None,
    });
    let ellipse = specs.iter().find_map(|spec| match spec {
        VideoOverlay::Ellipse {
            label: Some(label),
            color,
            ..
        } => Some((format!("() {label}"), color.into_color32())),
        _ => None,
    });
    [
        ("O DET", grouped("det")),
        ("* TRK", grouped("track")),
        ("[+] LOCK", lock),
    ]
    .into_iter()
    .filter_map(|(text, color)| Some((text.to_string(), color?)))
    .chain(ellipse)
    .collect()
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

pub fn paint_video_overlays(
    painter: &egui::Painter,
    image_rect: Rect,
    src_size: Vec2,
    overlays: &mut VideoOverlays,
    src: SampleSource,
    time: Timestamp,
    has_video: bool,
) {
    if overlays.is_empty() || src_size.x <= 0.0 || src_size.y <= 0.0 {
        return;
    }
    let VideoOverlays {
        specs, compiled, ..
    } = overlays;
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
    let mut locked: Option<(String, Color32)> = None;

    // Pass 1: Covariance ellipses underneath markers.
    for (spec, slots) in specs.iter().zip(compiled.iter()) {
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
            CompiledOverlay::Ellipse(slots),
        ) = (spec, slots)
        else {
            continue;
        };
        let max_age = max_age_us(*max_age_ms);
        if let Some(active) = &slots.active
            && !active.is_on(src, time, max_age)
        {
            continue;
        }
        let Some(&[u, v, ..]) = slots.center.values(src, time, max_age).as_deref() else {
            continue;
        };
        let Some(&[puu, puv, pvv, ..]) = slots.covariance.values(src, time, max_age).as_deref()
        else {
            continue;
        };
        if !u.is_finite() || !v.is_finite() {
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
        for (spec, slots) in specs.iter().zip(compiled.iter_mut()) {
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
                CompiledOverlay::Marker(slots),
            ) = (spec, slots)
            else {
                continue;
            };
            let max_age = max_age_us(*max_age_ms);
            let time = match &mut slots.filter {
                Some(filter) => match filter.last_on(src, time, max_age) {
                    Some(last_on) => last_on,
                    None => continue,
                },
                None => time,
            };
            if let Some(active) = &slots.active
                && !active.is_on(src, time, max_age)
            {
                continue;
            }
            let Some(&[u, v, ..]) = slots.pos.values(src, time, max_age).as_deref() else {
                continue;
            };
            // Components start at zero, so without a gate (0, 0) means unset.
            if !u.is_finite()
                || !v.is_finite()
                || (slots.active.is_none() && u == 0.0 && v == 0.0)
                || u < -src_size.x as f64
                || u > 2.0 * src_size.x as f64
                || v < -src_size.y as f64
                || v > 2.0 * src_size.y as f64
            {
                continue;
            }

            let highlighted = slots
                .highlight
                .as_ref()
                .and_then(|highlight| highlight.scalar(src, time, max_age))
                .is_some_and(|value| match highlight_mask {
                    Some(mask) => (value.max(0.0) as u64) & mask != 0,
                    None => value > 0.0,
                });
            if highlighted != draw_highlighted {
                continue;
            }

            let dyn_label = slots
                .label
                .as_ref()
                .and_then(|label| label.scalar(src, time, max_age))
                .map(|value| (value.round() as i64).to_string());

            match group.as_deref() {
                Some("det") => det_count += 1,
                Some("track") => track_count += 1,
                _ => {}
            }

            let p = to_screen(u, v);
            let c32 = if highlighted {
                highlight_color.map_or(LOCK_COLOR, |color| color.into_color32())
            } else {
                color.into_color32()
            };
            if highlighted {
                let text = match &dyn_label {
                    Some(id) => format!("LOCKED #{id}"),
                    None => "LOCKED".to_string(),
                };
                locked = Some((text, c32));
            }
            let lw = if highlighted {
                line_width.unwrap_or(1.8).max(2.6)
            } else {
                line_width.unwrap_or(1.5)
            };
            let r = radius.unwrap_or(5.5) * sx.min(sy).clamp(0.6, 2.0);

            if let Some(&[w, h, ..]) = slots
                .size
                .as_ref()
                .and_then(|size| size.values(src, time, max_age))
                .as_deref()
                && w.is_finite()
                && h.is_finite()
                && w > 1.0
                && h > 1.0
            {
                let box_rect = Rect::from_center_size(p, Vec2::new(w as f32 * sx, h as f32 * sy));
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
    if det_count > 0 || track_count > 0 || locked.is_some() {
        let legend = legend(specs);
        let (status, badge_color) = match locked {
            Some((lock, color)) => (format!("{lock} · DETS {det_count}"), color),
            None => {
                let lockable = legend.iter().any(|(text, _)| text == "[+] LOCK");
                let state = if lockable { "PRELOCK · " } else { "" };
                (
                    format!("{state}DETS {det_count} · TRACKS {track_count}"),
                    Color32::from_rgb(210, 175, 255),
                )
            }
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
            let lfont = FontId::monospace(9.5);
            let galleys: Vec<_> = legend
                .into_iter()
                .map(|(text, color)| (clipped.layout_no_wrap(text, lfont.clone(), color), color))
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
    use impeller::types::{ComponentId, PrimType};
    use impeller_bevy::TelemetryCache;
    use impeller_wkt::{Color, ComponentValue};

    use super::super::eql_slot::tests::{context, f64s, with_source};
    use super::*;

    fn marker(group: Option<&str>, color: Color, highlight: Option<Color>) -> VideoOverlay {
        VideoOverlay::Marker {
            pos: "d.px".into(),
            active: None,
            size: None,
            shape: OverlayShape::Ring,
            radius: None,
            color,
            line_width: None,
            label: None,
            label_eql: None,
            highlight_eql: highlight.map(|_| "d.flags".into()),
            highlight_mask: None,
            highlight_color: highlight,
            group: group.map(Into::into),
            filter_eql: None,
            max_age_ms: None,
        }
    }

    #[test]
    fn capture_time_reads_every_documented_form() {
        let ctx = context(&[
            ("cam.timing", PrimType::U64, 2),
            ("cam.entrance", PrimType::U64, 1),
            ("cam.latency", PrimType::U64, 1),
            ("cam.captured", PrimType::F64, 1),
        ]);
        let u64s = |values: &[u64]| {
            ComponentValue::U64(
                nox::Array::from_shape_vec(smallvec::smallvec![values.len()], values.to_vec())
                    .unwrap(),
            )
        };
        let time = Timestamp(1_798_166_400_123_456);
        let (entrance, latency) = (time.0 as u64 * 1_000, 33_000_000);
        let captured = time.0 - 33_000;
        let mut cache = TelemetryCache::default();
        for (name, value) in [
            ("cam.timing", u64s(&[entrance, latency])),
            ("cam.entrance", u64s(&[entrance])),
            ("cam.latency", u64s(&[latency])),
            ("cam.captured", f64s(&[captured as f64 * 1_000.0])),
        ] {
            cache.insert(ComponentId::new(name), time, value);
        }
        with_source(&cache, &[], |src| {
            for eql in [
                "cam.timing",
                "(cam.entrance, cam.latency)",
                "(cam.timing[0], cam.timing[1])",
                "cam.entrance - cam.latency",
                "cam.captured",
                "cam.captured.cast(f64)",
            ] {
                let mut overlays = VideoOverlays::new(vec![], None, None, Some(eql.into()));
                let slot = overlays.frame_time.as_mut().unwrap();
                slot.compile(&ctx, &GeoContext::default());
                let resolved = overlays.capture_time(src, time).expect(eql);
                assert!(resolved.0.abs_diff(captured) <= 1, "{eql}: {resolved:?}");
                let stale = Timestamp(time.0 + 150_001);
                assert_eq!(overlays.capture_time(src, stale), None, "{eql}");
            }
        });
    }

    #[test]
    fn legend_uses_the_colors_the_overlays_draw() {
        let (red, green, blue) = (
            Color::rgb(1.0, 0.0, 0.0),
            Color::rgb(0.0, 1.0, 0.0),
            Color::rgb(0.0, 0.0, 1.0),
        );
        let ellipse = VideoOverlay::Ellipse {
            center: "d.px".into(),
            covariance: "d.cov".into(),
            active: None,
            confidence: None,
            color: blue,
            line_width: None,
            dashed: false,
            label: Some("MEAS".into()),
            max_age_ms: None,
        };
        let entry = |text: &str, color: Color| (text.to_string(), color.into_color32());
        assert_eq!(
            legend(&[marker(Some("track"), green, Some(red)), ellipse]),
            [
                entry("* TRK", green),
                entry("[+] LOCK", red),
                entry("() MEAS", blue)
            ]
        );
        assert_eq!(
            legend(&[marker(Some("det"), green, None)]),
            [entry("O DET", green)]
        );
        assert_eq!(legend(&[marker(None, green, None)]), []);
    }

    #[test]
    fn a_partial_declared_size_is_kept_but_not_used() {
        let partial = VideoOverlays::new(vec![], Some(640), None, None);
        assert_eq!((partial.width, partial.height), (Some(640), None));
        assert_eq!(partial.nominal_size(), None);
        let full = VideoOverlays::new(vec![], Some(640), Some(480), None);
        assert_eq!(full.nominal_size(), Some(Vec2::new(640.0, 480.0)));
    }
}
