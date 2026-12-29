//! Dense, boxed, auto-fitting monospace telemetry readout panel (`telemetry_panel`).

use bevy::{ecs::system::SystemParam, math::DVec3, prelude::*};
use bevy_egui::egui::{self, Align2, Color32, FontId, Pos2, Rect, Stroke, Vec2};
use bevy_geo_frames::{GeoContext, ecef_to_lla_deg};
use impeller::types::Timestamp;
use impeller_bevy::{EntityMap, TelemetryCache};
use impeller_wkt::{
    ComponentValue, CurrentTimestamp, TelemetryField, TelemetryFormat, TelemetryPanel,
};

use super::{
    PaneName,
    colors::{EColor, get_scheme},
    eql_slot::{EqlSlot, SampleSource, max_age_us},
    video_overlay::cov2d_semi_axes,
    widgets::{SystemStateExt, WidgetSystem},
};
use crate::EqlContext;

#[derive(Clone)]
pub struct TelemetryPanelPane {
    pub entity: Entity,
    pub name: PaneName,
}

struct CompiledField {
    spec: TelemetryField,
    slot: EqlSlot,
    filter: Option<EqlSlot>,
    index: Option<EqlSlot>,
    enum_pairs: Vec<(i64, String)>,
}

struct CompiledSection {
    title: String,
    columns: usize,
    col_titles: Vec<String>,
    fields: Vec<CompiledField>,
}

#[derive(Component)]
pub struct TelemetryPanelData {
    pub spec: TelemetryPanel,
    sections: Vec<CompiledSection>,
}

impl TelemetryPanelData {
    pub fn new(spec: TelemetryPanel) -> Self {
        let sections = spec
            .sections
            .iter()
            .map(|sec| CompiledSection {
                title: sec.title.clone(),
                columns: sec.columns.clamp(1, 3) as usize,
                col_titles: sec.col_titles.clone(),
                fields: sec
                    .fields
                    .iter()
                    .map(|f| CompiledField {
                        spec: f.clone(),
                        slot: EqlSlot::new(&f.eql),
                        filter: f.filter_eql.as_deref().map(EqlSlot::new),
                        index: f.index_eql.as_deref().map(EqlSlot::new),
                        enum_pairs: f
                            .enum_map
                            .as_deref()
                            .map(parse_enum_map)
                            .unwrap_or_default(),
                    })
                    .collect(),
            })
            .collect();
        Self { spec, sections }
    }

    pub fn eql_strings(&self) -> impl Iterator<Item = &str> {
        self.spec.sections.iter().flat_map(|sec| {
            sec.fields.iter().flat_map(|f| {
                [
                    (f.eql.trim() != "$now").then_some(f.eql.as_str()),
                    f.filter_eql.as_deref(),
                    f.index_eql.as_deref(),
                ]
                .into_iter()
                .flatten()
            })
        })
    }
}

pub fn compile_telemetry_panels(
    mut panels: Query<&mut TelemetryPanelData>,
    eql_ctx: Res<EqlContext>,
    geo_ctx: Res<GeoContext>,
) {
    for mut panel in panels.iter_mut() {
        for sec in &mut panel.sections {
            for field in &mut sec.fields {
                let slots = [&mut field.slot].into_iter();
                for slot in slots.chain(&mut field.filter).chain(&mut field.index) {
                    slot.compile(&eql_ctx, &geo_ctx);
                }
            }
        }
    }
}

fn parse_enum_map(s: &str) -> Vec<(i64, String)> {
    s.split(',')
        .filter_map(|entry| {
            let (k, v) = entry.split_once('=')?;
            Some((k.trim().parse::<i64>().ok()?, v.trim().to_string()))
        })
        .collect()
}

struct RenderedRow {
    label: String,
    value: String,
    color: Option<Color32>,
}

struct RenderedColumn {
    title: String,
    rows: Vec<RenderedRow>,
}

struct RenderedSection {
    title: String,
    cols: Vec<RenderedColumn>,
}

impl RenderedSection {
    /// A column's own title, else the section title over the first column.
    fn header(&self, column: usize) -> &str {
        match self.cols[column].title.as_str() {
            "" if column == 0 => &self.title,
            title => title,
        }
    }
}

#[derive(SystemParam)]
pub struct TelemetryPanelWidget<'w, 's> {
    panels: Query<'w, 's, &'static mut TelemetryPanelData>,
    entity_map: Res<'w, EntityMap>,
    values: Query<'w, 's, &'static ComponentValue>,
    cache: Res<'w, TelemetryCache>,
    current_timestamp: Res<'w, CurrentTimestamp>,
    geo_ctx: Res<'w, GeoContext>,
}

impl WidgetSystem for TelemetryPanelWidget<'_, '_> {
    type Args = TelemetryPanelPane;
    type Output = ();

    fn ui_system(
        world: &mut World,
        state: &mut bevy::ecs::system::SystemState<Self>,
        ui: &mut egui::Ui,
        pane: Self::Args,
    ) -> Self::Output {
        let TelemetryPanelWidget {
            mut panels,
            entity_map,
            values,
            cache,
            current_timestamp,
            geo_ctx,
        } = state.params_mut(world);
        let Ok(mut panel) = panels.get_mut(pane.entity) else {
            return;
        };

        let src = SampleSource {
            entity_map: &entity_map,
            values: &values,
            cache: &cache,
        };
        let rendered = evaluate_panel(&mut panel, src, current_timestamp.0, &geo_ctx);

        let scheme = get_scheme();
        let avail = ui.available_size();
        if avail.x < 24.0 || avail.y < 24.0 {
            return;
        }
        if rendered.is_empty() {
            ui.centered_and_justified(|ui| {
                ui.label(
                    egui::RichText::new("No telemetry at playhead")
                        .monospace()
                        .size(11.0)
                        .color(scheme.text_secondary),
                );
            });
            return;
        }

        let outer_pad = 6.0_f32;
        let inner_avail = Vec2::new(
            (avail.x - 2.0 * outer_pad).max(40.0),
            (avail.y - 2.0 * outer_pad).max(40.0),
        );

        // Measure reference width of one monospace character at 10 pt to solve optimal font size cleanly.
        let char_w_10 = ui
            .painter()
            .layout_no_wrap("0".to_string(), FontId::monospace(10.0), Color32::WHITE)
            .size()
            .x
            .max(5.0);
        let (font_pt, needs_scroll) = match panel.spec.font_size {
            Some(fixed) => (fixed.clamp(6.5, 18.0), true),
            None => solve_auto_font_size(&rendered, inner_avail, char_w_10),
        };

        let draw = |ui: &mut egui::Ui, width: f32| {
            paint_sections(ui, &rendered, width, font_pt);
        };

        egui::Frame::NONE
            .inner_margin(egui::Margin::same(outer_pad as i8))
            .show(ui, |ui| {
                if needs_scroll {
                    egui::ScrollArea::vertical()
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            draw(ui, ui.available_width().max(40.0));
                        });
                } else {
                    draw(ui, inner_avail.x);
                }
            });
    }
}

fn layout_metrics(font_pt: f32) -> (f32, f32, f32, f32, f32) {
    let header_pt = (font_pt * 0.94).max(7.0);
    let line_h = (font_pt * 1.32).ceil();
    let header_h = (header_pt * 1.45).ceil();
    let pad_y = (font_pt * 0.42).clamp(2.5, 5.0);
    let sec_gap = (font_pt * 0.50).clamp(3.0, 6.0);
    (header_pt, line_h, header_h, pad_y, sec_gap)
}

fn section_height(sec: &RenderedSection, font_pt: f32) -> f32 {
    let (_, line_h, header_h, pad_y, _) = layout_metrics(font_pt);
    let max_rows = sec.cols.iter().map(|c| c.rows.len()).max().unwrap_or(0) as f32;
    let has_header = !sec.title.is_empty() || sec.cols.iter().any(|c| !c.title.is_empty());
    let hdr = if has_header { header_h + 3.0 } else { 0.0 };
    2.0 * pad_y + hdr + max_rows * line_h
}

/// Choose the largest monospace font size in `[7.5, 12.5]` that fits both width and height.
fn solve_auto_font_size(
    sections: &[RenderedSection],
    avail: Vec2,
    char_w_at_10pt: f32,
) -> (f32, bool) {
    const MIN_PT: f32 = 7.5;
    const MAX_PT: f32 = 12.5;
    let fits = |pt: f32| -> bool {
        let char_w = char_w_at_10pt * (pt / 10.0);
        let (header_pt, _, _, _, sec_gap) = layout_metrics(pt);
        let hdr_char_w = char_w_at_10pt * (header_pt / 10.0);
        let pad_x = (pt * 0.65).clamp(4.0, 8.0);
        let total_h: f32 = sections.iter().map(|s| section_height(s, pt)).sum::<f32>()
            + sec_gap * sections.len().saturating_sub(1) as f32;
        if total_h > avail.y + 0.5 {
            return false;
        }
        for sec in sections {
            let ncols = sec.cols.len().max(1) as f32;
            let col_w = (avail.x / ncols) - 2.0 * pad_x;
            if col_w <= 16.0 {
                return false;
            }
            for (ci, col) in sec.cols.iter().enumerate() {
                if sec.header(ci).chars().count() as f32 * hdr_char_w > col_w {
                    return false;
                }
                for row in &col.rows {
                    let chars = row.label.chars().count() + row.value.chars().count() + 2;
                    if chars as f32 * char_w > col_w {
                        return false;
                    }
                }
            }
        }
        true
    };

    let mut pt = MAX_PT;
    while pt >= MIN_PT - 0.01 {
        let clamped = pt.max(MIN_PT);
        if fits(clamped) {
            return (clamped, false);
        }
        pt -= 0.25;
    }
    (MIN_PT, true)
}

fn paint_sections(ui: &mut egui::Ui, sections: &[RenderedSection], width: f32, font_pt: f32) {
    let scheme = get_scheme();
    let (header_pt, line_h, header_h, pad_y, sec_gap) = layout_metrics(font_pt);
    let pad_x = (font_pt * 0.65).clamp(4.0, 8.0);
    let header_color = Color32::from_rgb(110, 185, 255);
    let divider_color = scheme.border_primary.gamma_multiply(0.75);
    let bg_fill = scheme.bg_secondary.gamma_multiply(0.65);

    let body_font = FontId::monospace(font_pt);
    let hdr_font = FontId::monospace(header_pt);

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing.y = sec_gap;
        for sec in sections {
            let h = section_height(sec, font_pt);
            let (rect, _) = ui.allocate_exact_size(Vec2::new(width, h), egui::Sense::hover());
            let painter = ui.painter().with_clip_rect(rect);
            painter.rect_filled(rect, 2.0, bg_fill);
            painter.rect_stroke(
                rect,
                2.0,
                Stroke::new(1.0_f32, scheme.border_primary),
                egui::StrokeKind::Inside,
            );

            let ncols = sec.cols.len().max(1);
            let col_w = rect.width() / ncols as f32;
            let has_header = !sec.title.is_empty() || sec.cols.iter().any(|c| !c.title.is_empty());
            let rows_top = if has_header {
                let hdr_y = rect.min.y + pad_y;
                let rule_y = hdr_y + header_h + 1.0;
                painter.line_segment(
                    [
                        Pos2::new(rect.min.x + 1.0, rule_y),
                        Pos2::new(rect.max.x - 1.0, rule_y),
                    ],
                    Stroke::new(1.0_f32, divider_color),
                );
                for ci in 0..ncols {
                    painter.text(
                        Pos2::new(
                            rect.min.x + ci as f32 * col_w + pad_x,
                            hdr_y + header_h * 0.5,
                        ),
                        Align2::LEFT_CENTER,
                        sec.header(ci),
                        hdr_font.clone(),
                        header_color,
                    );
                }
                rule_y + 2.0
            } else {
                rect.min.y + pad_y
            };

            for ci in 1..ncols {
                let x = rect.min.x + ci as f32 * col_w;
                painter.line_segment(
                    [
                        Pos2::new(x, rect.min.y + 1.0),
                        Pos2::new(x, rect.max.y - 1.0),
                    ],
                    Stroke::new(1.0_f32, divider_color),
                );
            }

            for (ci, col) in sec.cols.iter().enumerate() {
                let col_min_x = rect.min.x + ci as f32 * col_w;
                let col_max_x = col_min_x + col_w;
                let col_clip = painter.with_clip_rect(Rect::from_min_max(
                    Pos2::new(col_min_x + 1.0, rect.min.y),
                    Pos2::new(col_max_x - 1.0, rect.max.y),
                ));
                for (ri, row) in col.rows.iter().enumerate() {
                    let cy = rows_top + (ri as f32 + 0.5) * line_h;
                    let val_color = row.color.unwrap_or(scheme.text_primary);
                    if !row.label.is_empty() {
                        col_clip.text(
                            Pos2::new(col_min_x + pad_x, cy),
                            Align2::LEFT_CENTER,
                            &row.label,
                            body_font.clone(),
                            scheme.text_secondary,
                        );
                    }
                    col_clip.text(
                        Pos2::new(col_max_x - pad_x, cy),
                        Align2::RIGHT_CENTER,
                        &row.value,
                        body_font.clone(),
                        val_color,
                    );
                }
            }
        }
    });
}

fn evaluate_panel(
    panel: &mut TelemetryPanelData,
    src: SampleSource,
    time: Timestamp,
    geo_ctx: &GeoContext,
) -> Vec<RenderedSection> {
    let hide_empty = panel.spec.hide_empty;
    let mut out = Vec::with_capacity(panel.sections.len());
    for sec in &mut panel.sections {
        let mut cols: Vec<RenderedColumn> = (0..sec.columns)
            .map(|ci| RenderedColumn {
                title: sec.col_titles.get(ci).cloned().unwrap_or_default(),
                rows: Vec::new(),
            })
            .collect();
        for field in &mut sec.fields {
            let ci = (field.spec.column as usize).min(cols.len() - 1);
            match evaluate_field(field, src, time, geo_ctx) {
                Some(rows) => cols[ci].rows.extend(rows),
                None if hide_empty => {}
                None => cols[ci].rows.push(RenderedRow {
                    label: field.spec.label.clone(),
                    value: "—".to_string(),
                    color: None,
                }),
            }
        }
        if hide_empty {
            cols.retain(|c| !c.rows.is_empty());
        }
        if cols.iter().any(|c| !c.rows.is_empty()) {
            out.push(RenderedSection {
                title: sec.title.clone(),
                cols,
            });
        }
    }
    out
}

/// A field's rows, or `None` without fresh, finite data to show.
fn evaluate_field(
    field: &mut CompiledField,
    src: SampleSource,
    time: Timestamp,
    geo_ctx: &GeoContext,
) -> Option<Vec<RenderedRow>> {
    let spec = &field.spec;
    let color = spec.color.map(|c| c.into_color32());
    let max_age = max_age_us(spec.max_age_ms);
    let sample_time = match &mut field.filter {
        Some(filter) => filter.last_on(src, time, max_age)?,
        None => time,
    };
    let index = match &field.index {
        // A bad index hides the field instead of showing another slot's value.
        Some(index) => {
            let index = index.scalar(src, sample_time, max_age)?.round();
            (index >= 0.0).then_some(index as usize)?
        }
        None => 0,
    };
    let values = || field.slot.values(src, sample_time, max_age);
    let row = |label: &str, value: String| RenderedRow {
        label: label.to_string(),
        value,
        color,
    };
    let with_unit = |text: String| match spec.unit.as_deref() {
        Some(unit) if !unit.is_empty() => format!("{text} {unit}"),
        _ => text,
    };

    Some(match spec.format {
        TelemetryFormat::Age => {
            let sampled = field.slot.newest_input(src.cache, sample_time, max_age)?;
            let age_ms = time.0.saturating_sub(sampled.0) as f64 * 1e-3;
            vec![row(&spec.label, format_age_ms(age_ms))]
        }
        TelemetryFormat::LatencyAge => {
            let captured_ns = match values()?.as_slice() {
                [entrance, latency] if entrance > latency => entrance - latency,
                [captured] if *captured > 0.0 => *captured,
                _ => return None,
            };
            let age_ms = (time.0 as f64 * 1e3 - captured_ns) * 1e-6;
            // Outside this the capture clock is not the database clock.
            if !(-5_000.0..=600_000.0).contains(&age_ms) {
                return None;
            }
            vec![row(&spec.label, format_age_ms(age_ms))]
        }
        TelemetryFormat::Scalar => {
            let raw = *values()?.get(index)?;
            let v = raw * spec.scale.unwrap_or(1.0) + spec.offset.unwrap_or(0.0);
            if !v.is_finite() {
                return None;
            }
            let prec = spec.precision.unwrap_or(1) as usize;
            let text = if spec.signed {
                format!("{v:+.prec$}")
            } else {
                format!("{v:.prec$}")
            };
            vec![row(&spec.label, with_unit(text))]
        }
        TelemetryFormat::Enum => {
            let mut key = field.slot.scalar(src, sample_time, max_age)?.round() as i64;
            if let Some(mask) = spec.bitmask {
                key = ((key as u64) & mask) as i64;
            }
            let text = field
                .enum_pairs
                .iter()
                .find(|(k, _)| *k == key)
                .map_or_else(|| key.to_string(), |(_, name)| name.clone());
            vec![row(&spec.label, text)]
        }
        TelemetryFormat::Uv => {
            let (u, v) = nth_pair(&values()?, index)?;
            if u == 0.0 && v == 0.0 {
                return None;
            }
            let value = format!("({u:.1}, {v:.1}) px");
            match &field.index {
                Some(_) => vec![row(&format!("{} #{index}", spec.label), value)],
                None => vec![row(&spec.label, value)],
            }
        }
        TelemetryFormat::Size2d => {
            let (w, h) = nth_pair(&values()?, index)?;
            if w <= 0.0 || h <= 0.0 {
                return None;
            }
            vec![row(&spec.label, format!("{w:.1} × {h:.1} px"))]
        }
        TelemetryFormat::Vec3 => {
            let sc = spec.scale.unwrap_or(1.0);
            let prec = spec.precision.unwrap_or(2) as usize;
            let &[x, y, z, ..] = values()?.as_slice() else {
                return None;
            };
            if ![x, y, z].iter().all(|v| v.is_finite()) {
                return None;
            }
            let text = format!("{:.prec$}/{:.prec$}/{:.prec$}", x * sc, y * sc, z * sc);
            vec![row(&spec.label, with_unit(text))]
        }
        TelemetryFormat::CountPositive => {
            let count = values()?
                .iter()
                .filter(|v| v.is_finite() && **v > 0.0)
                .count();
            vec![row(&spec.label, count.to_string())]
        }
        TelemetryFormat::Cov2dAxes => {
            let &[puu, puv, pvv, ..] = values()?.as_slice() else {
                return None;
            };
            let (a, b, _) = cov2d_semi_axes(puu, puv, pvv, 70.0)?;
            let text = format!("{:.1} × {:.1} px", 2.0 * a, 2.0 * b);
            vec![row(&spec.label, text)]
        }
        TelemetryFormat::AltEcef => {
            // A position, or a pose whose position follows its quaternion.
            let p = match values()?.as_slice() {
                &[_, _, _, _, x, y, z, ..] | &[x, y, z, ..] => DVec3::new(x, y, z),
                _ => return None,
            };
            // Nothing nearer the Earth's center than this is an ECEF position.
            if !p.is_finite() || p.length() < 6.0e6 {
                return None;
            }
            let (_, _, alt_ellipsoid) = ecef_to_lla_deg(p, &geo_ctx.origin.ellipsoid);
            let agl = alt_ellipsoid - geo_ctx.origin.altitude;
            let text = match spec.geoid_undulation_m {
                Some(u) => format!("{alt_ellipsoid:.1}/{:.1}/{agl:.1} m", alt_ellipsoid - u),
                None => format!("{alt_ellipsoid:.1}/{agl:.1} m"),
            };
            vec![row(&spec.label, text)]
        }
        TelemetryFormat::AttCovNed => {
            let ([n, e, d], max_deg, [an, ae, ad]) = compute_att_cov_ned(&values()?)?;
            vec![
                row("Att 1σ N/E/D", format!("{n:.2}/{e:.2}/{d:.2}°")),
                row("Max 1σ", format!("{max_deg:.2}°")),
                row("Dir NED", format!("[{an:.2},{ae:.2},{ad:.2}]")),
            ]
        }
        TelemetryFormat::AttErrNed => {
            let ([n, e, d], mag_deg) = compute_att_err_ned(&values()?, &geo_ctx.origin.ellipsoid)?;
            vec![
                row("Truth Err N/E/D", format!("{n:.2}/{e:.2}/{d:.2}°")),
                row("Truth Err |·|", format!("{mag_deg:.2}°")),
            ]
        }
        TelemetryFormat::CamGeom | TelemetryFormat::CamProjUv => {
            let dt_s = target_forward_dt_s(&field.slot, src.cache, sample_time);
            let g = compute_cam_geometry(&values()?, spec.cam_params?, dt_s)?;
            if spec.format == TelemetryFormat::CamProjUv {
                let (u, v) = g.uv?;
                return Some(vec![row(&spec.label, format!("({u:.1}, {v:.1}) px"))]);
            }
            let mut rows = vec![
                row("R2G", format!("{:.1} m", g.slant_m)),
                row("Depth", format!("{:.1} m", g.depth_m)),
                row("Cross-axis", format!("{:.1} m", g.cross_m)),
                row("Off-axis", format!("{:.2}°", g.off_axis_deg)),
            ];
            if let Some((center_px, margin_px)) = g.image_metrics {
                rows.push(row("Center offset", format!("{center_px:.1} px")));
                rows.push(row("Frustum margin", format!("{margin_px:.1} px")));
            }
            rows
        }
    })
}

/// The `index`th `(a, b)` pair of a flat list, when finite.
fn nth_pair(values: &[f64], index: usize) -> Option<(f64, f64)> {
    let &[a, b] = values.as_chunks::<2>().0.get(index)?;
    (a.is_finite() && b.is_finite()).then_some((a, b))
}

fn format_age_ms(age_ms: f64) -> String {
    if age_ms.abs() >= 1000.0 {
        format!("{:.1} s", age_ms / 1000.0)
    } else {
        format!("{age_ms:.1} ms")
    }
}

// ---------- Aerospace passive frame math ----------

type Mat3 = [[f64; 3]; 3];

fn quat_to_rot_passive(q_wxyz: [f64; 4]) -> Option<Mat3> {
    let n = (q_wxyz[0] * q_wxyz[0]
        + q_wxyz[1] * q_wxyz[1]
        + q_wxyz[2] * q_wxyz[2]
        + q_wxyz[3] * q_wxyz[3])
        .sqrt();
    if !n.is_finite() || n < 1e-9 {
        return None;
    }
    let (e0, ex, ey, ez) = (q_wxyz[0] / n, q_wxyz[1] / n, q_wxyz[2] / n, q_wxyz[3] / n);
    Some([
        [
            ex * ex + e0 * e0 - ey * ey - ez * ez,
            2.0 * (ex * ey + ez * e0),
            2.0 * (ex * ez - ey * e0),
        ],
        [
            2.0 * (ex * ey - ez * e0),
            ey * ey + e0 * e0 - ex * ex - ez * ez,
            2.0 * (ey * ez + ex * e0),
        ],
        [
            2.0 * (ex * ez + ey * e0),
            2.0 * (ey * ez - ex * e0),
            ez * ez + e0 * e0 - ex * ex - ey * ey,
        ],
    ])
}

fn euler_to_rot_passive(yaw_deg: f64, pitch_deg: f64, roll_deg: f64) -> Mat3 {
    let (sy, cy) = yaw_deg.to_radians().sin_cos();
    let (sp, cp) = pitch_deg.to_radians().sin_cos();
    let (sr, cr) = roll_deg.to_radians().sin_cos();
    [
        [cp * cy, cp * sy, -sp],
        [-cr * sy + cy * sp * sr, cr * cy + sp * sr * sy, cp * sr],
        [cr * cy * sp + sr * sy, cr * sp * sy - cy * sr, cp * cr],
    ]
}

fn m3_trans(a: Mat3) -> Mat3 {
    [
        [a[0][0], a[1][0], a[2][0]],
        [a[0][1], a[1][1], a[2][1]],
        [a[0][2], a[1][2], a[2][2]],
    ]
}

fn m3_mul(a: Mat3, b: Mat3) -> Mat3 {
    let mut o = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            o[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    o
}

fn m3_mul_v3(a: Mat3, v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

fn m3_rot_cov(r: Mat3, p: Mat3) -> Mat3 {
    let m = m3_mul(m3_mul(r, p), m3_trans(r));
    [
        [
            m[0][0],
            0.5 * (m[0][1] + m[1][0]),
            0.5 * (m[0][2] + m[2][0]),
        ],
        [
            0.5 * (m[0][1] + m[1][0]),
            m[1][1],
            0.5 * (m[1][2] + m[2][1]),
        ],
        [
            0.5 * (m[0][2] + m[2][0]),
            0.5 * (m[1][2] + m[2][1]),
            m[2][2],
        ],
    ]
}

/// Jacobi eigensolver for a 3x3 symmetric matrix -> `(eigenvalues, eigenvectors_as_columns)`.
fn sym3_eigen(mut a: Mat3) -> ([f64; 3], Mat3) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..24 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = a[0][1].abs();
        for &(i, j) in &[(0, 2), (1, 2)] {
            if a[i][j].abs() > max_off {
                max_off = a[i][j].abs();
                p = i;
                q = j;
            }
        }
        if max_off < 1e-15 {
            break;
        }
        let theta = 0.5 * (2.0 * a[p][q]).atan2(a[q][q] - a[p][p]);
        let (s, c) = theta.sin_cos();
        let app = c * c * a[p][p] - 2.0 * s * c * a[p][q] + s * s * a[q][q];
        let aqq = s * s * a[p][p] + 2.0 * s * c * a[p][q] + c * c * a[q][q];
        a[p][p] = app;
        a[q][q] = aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = c * a[r][p] - s * a[r][q];
                let arq = s * a[r][p] + c * a[r][q];
                a[r][p] = arp;
                a[p][r] = arp;
                a[r][q] = arq;
                a[q][r] = arq;
            }
            let vrp = c * v[r][p] - s * v[r][q];
            let vrq = s * v[r][p] + c * v[r][q];
            v[r][p] = vrp;
            v[r][q] = vrq;
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

pub(crate) fn compute_att_cov_ned(vals: &[f64]) -> Option<([f64; 3], f64, [f64; 3])> {
    if vals.len() < 10 || !vals[..10].iter().all(|v| v.is_finite()) {
        return None;
    }
    let p_imu: Mat3 = [
        [vals[0], vals[1], vals[3]],
        [vals[1], vals[2], vals[4]],
        [vals[3], vals[4], vals[5]],
    ];
    let r_n2i = quat_to_rot_passive([vals[6], vals[7], vals[8], vals[9]])?;
    let p_ned = m3_rot_cov(m3_trans(r_n2i), p_imu);
    let (eigvals, eigvecs) = sym3_eigen(p_ned);
    if eigvals.iter().any(|&v| !v.is_finite() || v < -1e-9) {
        return None;
    }
    let mut best = 0usize;
    if eigvals[1] > eigvals[best] {
        best = 1;
    }
    if eigvals[2] > eigvals[best] {
        best = 2;
    }
    let diag_deg = [
        p_ned[0][0].max(0.0).sqrt().to_degrees(),
        p_ned[1][1].max(0.0).sqrt().to_degrees(),
        p_ned[2][2].max(0.0).sqrt().to_degrees(),
    ];
    let max_deg = eigvals[best].max(0.0).sqrt().to_degrees();
    let axis = [eigvecs[0][best], eigvecs[1][best], eigvecs[2][best]];
    Some((diag_deg, max_deg, axis))
}

fn rotation_ecef_to_ned(lat_deg: f64, lon_deg: f64) -> Mat3 {
    let (slat, clat) = lat_deg.to_radians().sin_cos();
    let (slon, clon) = lon_deg.to_radians().sin_cos();
    [
        [-slat * clon, -slat * slon, clat],
        [-slon, clon, 0.0],
        [-clat * clon, -clat * slon, -slat],
    ]
}

pub(crate) fn compute_att_err_ned(
    vals: &[f64],
    ellipsoid: &bevy_geo_frames::Ellipsoid,
) -> Option<([f64; 3], f64)> {
    // Expects `(quat_ecef2body_wxyz[4], truth_pose_ecef[7], pos_ecef[3])`.
    if vals.len() < 14 || !vals[..14].iter().all(|v| v.is_finite()) {
        return None;
    }
    let r_est = quat_to_rot_passive([vals[0], vals[1], vals[2], vals[3]])?;
    let r_truth = quat_to_rot_passive([vals[7], vals[4], vals[5], vals[6]])?;
    let pos = DVec3::new(vals[11], vals[12], vals[13]);
    let (lat_deg, lon_deg, _) = ecef_to_lla_deg(pos, ellipsoid);
    let r_e2n = rotation_ecef_to_ned(lat_deg, lon_deg);
    let r_err_ecef = m3_mul(m3_trans(r_truth), r_est);
    let r_err_ned = m3_mul(m3_mul(r_e2n, r_err_ecef), m3_trans(r_e2n));
    let tr = (r_err_ned[0][0] + r_err_ned[1][1] + r_err_ned[2][2]).clamp(-1.0, 3.0);
    let angle = ((tr - 1.0) * 0.5).clamp(-1.0, 1.0).acos();
    let v = [
        r_err_ned[2][1] - r_err_ned[1][2],
        r_err_ned[0][2] - r_err_ned[2][0],
        r_err_ned[1][0] - r_err_ned[0][1],
    ];
    let vnorm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    let rot_rad = if vnorm > 1e-12 {
        let s = angle / vnorm;
        [v[0] * s, v[1] * s, v[2] * s]
    } else {
        [0.5 * v[0], 0.5 * v[1], 0.5 * v[2]]
    };
    let err_deg = [
        rot_rad[0].to_degrees(),
        rot_rad[1].to_degrees(),
        rot_rad[2].to_degrees(),
    ];
    Some((err_deg, angle.to_degrees()))
}

pub(crate) struct CamGeometry {
    pub slant_m: f64,
    pub depth_m: f64,
    pub cross_m: f64,
    pub off_axis_deg: f64,
    pub uv: Option<(f64, f64)>,
    pub image_metrics: Option<(f64, f64)>,
}

/// Elapsed time since the target position sample (3rd tuple item) for constant-velocity forwarding.
fn target_forward_dt_s(slot: &EqlSlot, cache: &TelemetryCache, db_time: Timestamp) -> f64 {
    let Some(tgt_id) = slot.ids.get(2) else {
        return 0.0;
    };
    let Some((tgt_ts, _)) = cache.sample_at_or_before(tgt_id, db_time) else {
        return 0.0;
    };
    let dt = (db_time.0.saturating_sub(tgt_ts.0) as f64) * 1e-6;
    dt.clamp(0.0, 2.0)
}

pub(crate) fn compute_cam_geometry(
    vals: &[f64],
    params: [f64; 9],
    tgt_fwd_dt_s: f64,
) -> Option<CamGeometry> {
    let (p_msl, q_e2b_wxyz, p_tgt) = if vals.len() >= 14 {
        // `(rocket.world_pos_ecef[7], target.world_pos_ecef[7])`
        (
            [vals[4], vals[5], vals[6]],
            [vals[3], vals[0], vals[1], vals[2]],
            [vals[11], vals[12], vals[13]],
        )
    } else if vals.len() >= 10 {
        // `(pos_ecef[3], quat_ecef2body_wxyz[4], tgt_pos[3], [tgt_vel[3]])`
        let mut pt = [vals[7], vals[8], vals[9]];
        if vals.len() >= 13 && tgt_fwd_dt_s > 0.0 && vals[10..13].iter().all(|v| v.is_finite()) {
            pt[0] += vals[10] * tgt_fwd_dt_s;
            pt[1] += vals[11] * tgt_fwd_dt_s;
            pt[2] += vals[12] * tgt_fwd_dt_s;
        }
        (
            [vals[0], vals[1], vals[2]],
            [vals[3], vals[4], vals[5], vals[6]],
            pt,
        )
    } else {
        return None;
    };
    if !(p_msl
        .iter()
        .chain(q_e2b_wxyz.iter())
        .chain(p_tgt.iter())
        .all(|v| v.is_finite()))
    {
        return None;
    }
    let r_e2b = quat_to_rot_passive(q_e2b_wxyz)?;
    let r_c2b = euler_to_rot_passive(params[6], params[7], params[8]);
    let diff_e = [
        p_tgt[0] - p_msl[0],
        p_tgt[1] - p_msl[1],
        p_tgt[2] - p_msl[2],
    ];
    let diff_b = m3_mul_v3(r_e2b, diff_e);
    let rel_cam = m3_mul_v3(m3_trans(r_c2b), diff_b);
    let cross_m = rel_cam[0].hypot(rel_cam[1]);
    let depth_m = rel_cam[2];
    let slant_m = (rel_cam[0] * rel_cam[0] + rel_cam[1] * rel_cam[1] + depth_m * depth_m).sqrt();
    let off_axis_deg = cross_m.atan2(depth_m).to_degrees();
    let (uv, image_metrics) = if depth_m > 1e-3 {
        let (fx, fy, cx, cy, w, h) = (
            params[0], params[1], params[2], params[3], params[4], params[5],
        );
        let u = fx * (rel_cam[0] / depth_m) + cx;
        let v = fy * (rel_cam[1] / depth_m) + cy;
        let center_px = (u - cx).hypot(v - cy);
        let margin_px = u.min(w - u).min(v).min(h - v);
        (Some((u, v)), Some((center_px, margin_px)))
    } else {
        (None, None)
    };
    Some(CamGeometry {
        slant_m,
        depth_m,
        cross_m,
        off_axis_deg,
        uv,
        image_metrics,
    })
}

#[cfg(test)]
mod tests {
    use impeller::types::{ComponentId, PrimType};

    use super::super::eql_slot::tests::{context, f64s, slot, with_source};
    use super::*;

    const CAMERA: [f64; 9] = [
        2000.0, 2000.0, 320.0, 256.0, 640.0, 512.0, 180.0, -97.0, 0.0,
    ];
    /// `(pos_ecef[3], quat_ecef2body_wxyz[4], target_pos_ecef[3])` in front of [`CAMERA`].
    const IN_VIEW: [f64; 10] = [
        -2433665.319161,
        -4606535.981397,
        3669444.468172,
        -0.572926,
        -0.390878,
        -0.345388,
        -0.632201,
        -2433684.428343,
        -4606445.752423,
        3669443.670587,
    ];

    #[test]
    fn cam_geometry_projects_in_view_target() {
        let g = compute_cam_geometry(&IN_VIEW, CAMERA, 0.0).expect("valid geometry");
        assert!((g.slant_m - 92.2).abs() < 2.0, "slant={}", g.slant_m);
        assert!(g.depth_m > 85.0 && g.depth_m <= g.slant_m);
        assert!(g.off_axis_deg < 10.0);
        let (u, v) = g.uv.expect("target in front of camera");
        assert!(
            u > 100.0 && u < 250.0 && v > 200.0 && v < 360.0,
            "uv=({u},{v})"
        );

        let mut with_vel = IN_VIEW.to_vec();
        with_vel.extend_from_slice(&[10.0, -20.0, 5.0]);
        let g_fwd = compute_cam_geometry(&with_vel, CAMERA, 0.5).expect("fwd geometry");
        assert!((g_fwd.slant_m - g.slant_m).abs() > 1.0);
    }

    #[test]
    fn att_cov_ned_computes_principal_sigma_and_unit_axis() {
        let vals = [
            0.000173, -0.000049, 0.000053, -0.000037, 0.000017, 0.000184, 1.0, 0.0, 0.0, 0.0,
        ];
        let (diag, max_deg, axis) = compute_att_cov_ned(&vals).expect("valid att cov");
        assert!(max_deg >= diag[0] && max_deg >= diag[1] && max_deg >= diag[2]);
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
    }

    #[test]
    fn auto_font_scales_down_without_clipping_and_falls_back_to_scroll_when_tiny() {
        let sec = RenderedSection {
            title: "PIXEL COVARIANCE".into(),
            cols: vec![
                RenderedColumn {
                    title: "COVARIANCE · 70%".into(),
                    rows: (0..6)
                        .map(|i| RenderedRow {
                            label: format!("Row{i}"),
                            value: "123.4 × 56.7 px".into(),
                            color: None,
                        })
                        .collect(),
                },
                RenderedColumn {
                    title: "LAT RINGS".into(),
                    rows: (0..4)
                        .map(|i| RenderedRow {
                            label: format!("Ring{i}"),
                            value: "98.7 × 43.2 px".into(),
                            color: None,
                        })
                        .collect(),
                },
            ],
        };
        let (big_pt, big_scroll) =
            solve_auto_font_size(std::slice::from_ref(&sec), Vec2::new(620.0, 400.0), 6.0);
        assert!(!big_scroll && big_pt >= 11.0, "pt={big_pt}");

        let (narrow_pt, narrow_scroll) =
            solve_auto_font_size(std::slice::from_ref(&sec), Vec2::new(340.0, 400.0), 6.0);
        assert!(!narrow_scroll && narrow_pt < big_pt && narrow_pt >= 7.5);

        let (tiny_pt, tiny_scroll) = solve_auto_font_size(&[sec], Vec2::new(300.0, 40.0), 6.0);
        assert!(tiny_scroll && (tiny_pt - 7.5).abs() < 1e-3);
    }

    #[test]
    fn headers_fall_back_to_the_section_title_over_the_first_column() {
        let column = |title: &str| RenderedColumn {
            title: title.into(),
            rows: Vec::new(),
        };
        let mut sec = RenderedSection {
            title: "STATUS".into(),
            cols: vec![column(""), column("")],
        };
        assert_eq!((sec.header(0), sec.header(1)), ("STATUS", ""));
        sec.cols[0].title = "TIMING".into();
        assert_eq!(sec.header(0), "TIMING");
    }

    fn compiled_field(spec: TelemetryField, ctx: &EqlContext) -> CompiledField {
        let compile = |eql: &String| slot(eql, ctx);
        CompiledField {
            slot: compile(&spec.eql),
            filter: spec.filter_eql.as_ref().map(compile),
            index: spec.index_eql.as_ref().map(compile),
            enum_pairs: Vec::new(),
            spec,
        }
    }

    /// The values a field renders at `time`; empty when it is hidden.
    fn rendered(
        spec: TelemetryField,
        ctx: &EqlContext,
        cache: &TelemetryCache,
        time: i64,
    ) -> Vec<String> {
        let mut field = compiled_field(spec, ctx);
        let mut values = Vec::new();
        with_source(cache, &[], |src| {
            let rows = evaluate_field(&mut field, src, Timestamp(time), &GeoContext::default());
            values.extend(rows.into_iter().flatten().map(|row| row.value));
        });
        values
    }

    #[test]
    fn index_follows_the_filtered_sample_and_a_bad_one_hides_the_field() {
        let ctx = context(&[
            ("d.valid", PrimType::F64, 1),
            ("d.index", PrimType::F64, 1),
            ("d.scalars", PrimType::F64, 2),
            ("d.pairs", PrimType::F64, 4),
        ]);
        let mut cache = TelemetryCache::default();
        for (name, time, values) in [
            ("d.valid", 100, &[1.0][..]),
            ("d.index", 100, &[1.0]),
            ("d.scalars", 100, &[10.0, 20.0]),
            ("d.pairs", 100, &[1.0, 2.0, 30.0, 40.0]),
            // The filter rejects this sample, so its index and values must not show.
            ("d.valid", 200, &[0.0]),
            ("d.index", 200, &[0.0]),
            ("d.scalars", 200, &[99.0, 88.0]),
            ("d.index", 300, &[-1.0]),
            ("d.index", 400, &[5.0]),
        ] {
            cache.insert(ComponentId::new(name), Timestamp(time), f64s(values));
        }
        for (eql, format, expected) in [
            ("d.scalars", TelemetryFormat::Scalar, "20"),
            ("d.pairs", TelemetryFormat::Uv, "(30.0, 40.0) px"),
            ("d.pairs", TelemetryFormat::Size2d, "30.0 × 40.0 px"),
        ] {
            let spec = TelemetryField {
                eql: eql.into(),
                format,
                precision: Some(0),
                index_eql: Some("d.index".into()),
                ..Default::default()
            };
            let filtered = TelemetryField {
                filter_eql: Some("d.valid".into()),
                ..spec.clone()
            };
            assert_eq!(rendered(filtered, &ctx, &cache, 250), [expected]);
            for (time, why) in [(50, "missing"), (300, "negative"), (400, "out of range")] {
                assert!(
                    rendered(spec.clone(), &ctx, &cache, time).is_empty(),
                    "{format:?} with a {why} index"
                );
            }
        }
    }

    #[test]
    fn camera_formats_need_a_camera() {
        let ctx = context(&[("d.geometry", PrimType::F64, 10)]);
        let mut cache = TelemetryCache::default();
        cache.insert(ComponentId::new("d.geometry"), Timestamp(0), f64s(&IN_VIEW));
        let spec = TelemetryField {
            eql: "d.geometry".into(),
            format: TelemetryFormat::CamGeom,
            ..Default::default()
        };
        assert!(rendered(spec.clone(), &ctx, &cache, 0).is_empty());
        let with_camera = TelemetryField {
            cam_params: Some(CAMERA),
            ..spec
        };
        assert_eq!(rendered(with_camera, &ctx, &cache, 0).len(), 6);
    }

    #[test]
    fn altitude_covers_orbits_but_not_local_positions() {
        let ctx = context(&[("d.pos", PrimType::F64, 3)]);
        let at = |radius: f64| {
            let mut cache = TelemetryCache::default();
            let pos = f64s(&[radius, 0.0, 0.0]);
            cache.insert(ComponentId::new("d.pos"), Timestamp(0), pos);
            let spec = TelemetryField {
                eql: "d.pos".into(),
                format: TelemetryFormat::AltEcef,
                ..Default::default()
            };
            rendered(spec, &ctx, &cache, 0)
        };
        assert_eq!(at(6_378_137.0 + 35_786_000.0).len(), 1, "geostationary");
        assert!(at(350.0).is_empty(), "a local position");
    }
}
