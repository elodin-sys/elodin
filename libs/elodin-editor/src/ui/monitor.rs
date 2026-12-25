use bevy::{ecs::system::SystemParam, prelude::*};
use bevy_egui::egui::{self, Frame, RichText, Stroke};
use impeller::types::ComponentId;
use impeller_bevy::ComponentValue;
use impeller_bevy::ComponentValueExt;
use impeller_bevy::{ComponentMetadataRegistry, EntityMap, TelemetryCache};
use impeller_wkt::{ComponentMetadata, CurrentTimestamp};

use super::{PaneName, colors::get_scheme, widgets::WidgetSystem};
use crate::ui::widgets::SystemStateExt;

#[derive(Clone)]
pub struct MonitorPane {
    pub entity: Entity,
    pub name: PaneName,
}

impl MonitorPane {
    pub fn new(entity: Entity, name: PaneName) -> Self {
        Self { entity, name }
    }
}

#[derive(Component, Clone)]
pub struct MonitorData {
    pub component_name: String,
}

#[derive(SystemParam)]
pub struct MonitorWidget<'w, 's> {
    metadata_store: Res<'w, ComponentMetadataRegistry>,
    monitors: Query<'w, 's, &'static MonitorData>,
    component_value_query: Query<'w, 's, &'static ComponentValue>,
    entity_map: Res<'w, EntityMap>,
    telemetry_cache: Res<'w, TelemetryCache>,
    current_timestamp: Res<'w, CurrentTimestamp>,
}

impl WidgetSystem for MonitorWidget<'_, '_> {
    type Args = MonitorPane;

    type Output = ();

    fn ui_system(
        world: &mut bevy::prelude::World,
        state: &mut bevy::ecs::system::SystemState<Self>,
        ui: &mut egui::Ui,
        pane: Self::Args,
    ) -> Self::Output {
        let MonitorWidget {
            metadata_store,
            monitors,
            component_value_query,
            entity_map,
            telemetry_cache,
            current_timestamp,
        } = state.params_mut(world);
        let Ok(monitor) = monitors.get(pane.entity) else {
            return;
        };
        let component_id = ComponentId::new(&monitor.component_name);
        let Some(entity) = entity_map.get(&component_id) else {
            return;
        };
        let Some(metadata) = metadata_store.get_metadata(&component_id) else {
            return;
        };

        let scalar_label = (!pane.name.is_empty() && pane.name != monitor.component_name)
            .then_some(pane.name.as_str());

        let ts = current_timestamp.0;
        let mut from_cache = telemetry_cache.get_at_or_before(&component_id, ts).cloned();
        if from_cache.is_none() && !telemetry_cache.has_series(&component_id) {
            from_cache = component_value_query.get(*entity).ok().cloned();
        }
        let Some(mut value) = from_cache else {
            if telemetry_cache.has_series(&component_id) {
                egui::Frame::NONE
                    .inner_margin(egui::Margin::same(6))
                    .show(ui, |ui| {
                        render_no_sample_at_playhead(ui, metadata, scalar_label);
                    });
            }
            return;
        };

        egui::Frame::NONE
            .inner_margin(egui::Margin::same(6))
            .show(ui, |ui| {
                render_component_value_cards(ui, metadata, &mut value, scalar_label);
            });
    }
}

fn render_no_sample_at_playhead(
    ui: &mut egui::Ui,
    metadata: &ComponentMetadata,
    scalar_label: Option<&str>,
) {
    let names: Vec<&str> = metadata
        .element_names()
        .split(',')
        .filter(|s| !s.is_empty())
        .collect();
    let cards: Vec<(String, String)> = if names.len() <= 1 {
        let lbl = scalar_label
            .or_else(|| names.first().copied())
            .unwrap_or("")
            .to_string();
        vec![(lbl, "—".to_string())]
    } else {
        names
            .into_iter()
            .map(|n| (n.to_string(), "—".to_string()))
            .collect()
    };
    render_value_cards(ui, &cards);
}

/// A card's label: the element's name, else its index (none for a scalar).
fn element_label(element_name: Option<&str>, dim_i: &[usize]) -> String {
    match element_name {
        Some(name) => name.to_string(),
        None if dim_i.is_empty() => String::new(),
        None => format!("{dim_i:?}"),
    }
}

fn render_component_value_cards(
    ui: &mut egui::Ui,
    metadata: &ComponentMetadata,
    value: &mut ComponentValue,
    scalar_label: Option<&str>,
) {
    let element_names = metadata
        .element_names()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(Option::Some)
        .chain(std::iter::repeat(None));

    let mut cards: Vec<(String, String)> = value
        .indexed_iter_mut()
        .zip(element_names)
        .map(|((dim_i, value), element_name)| {
            let label = element_label(element_name, dim_i);

            let value = match value {
                impeller_bevy::ElementValueMut::U8(v) => v.to_string(),
                impeller_bevy::ElementValueMut::U16(v) => v.to_string(),
                impeller_bevy::ElementValueMut::U32(v) => v.to_string(),
                impeller_bevy::ElementValueMut::U64(v) => v.to_string(),
                impeller_bevy::ElementValueMut::I8(v) => v.to_string(),
                impeller_bevy::ElementValueMut::I16(v) => v.to_string(),
                impeller_bevy::ElementValueMut::I32(v) => v.to_string(),
                impeller_bevy::ElementValueMut::I64(v) => v.to_string(),
                impeller_bevy::ElementValueMut::F64(v) => {
                    let mut str = format!("{v:.8}");
                    str.truncate(10);
                    str
                }
                impeller_bevy::ElementValueMut::F32(v) => {
                    let mut str = format!("{v:.8}");
                    str.truncate(10);
                    str
                }
                impeller_bevy::ElementValueMut::Bool(v) => v.to_string(),
            };
            (label, value)
        })
        .collect();

    if cards.len() == 1
        && let Some(lbl) = scalar_label
    {
        cards[0].0 = lbl.to_string();
    }

    render_value_cards(ui, &cards);
}

/// Choose the largest font size in `[min_pt, max_pt]` that keeps `measured_at_max` within `max_width`.
pub(crate) fn scale_font_to_width(
    measured_at_max: f32,
    max_width: f32,
    min_pt: f32,
    max_pt: f32,
) -> f32 {
    if measured_at_max <= 0.0 || max_width <= 0.0 || measured_at_max <= max_width {
        return max_pt;
    }
    (max_pt * (max_width / measured_at_max) * 0.96).clamp(min_pt, max_pt)
}

fn fit_monospace_size(ui: &egui::Ui, text: &str, max_width: f32, min_pt: f32, max_pt: f32) -> f32 {
    if text.is_empty() || max_width <= 0.0 {
        return max_pt;
    }
    let measured = ui
        .painter()
        .layout_no_wrap(
            text.to_string(),
            egui::FontId::monospace(max_pt),
            egui::Color32::WHITE,
        )
        .size()
        .x;
    scale_font_to_width(measured, max_width, min_pt, max_pt)
}

/// Render a responsive grid of auto-fitting labelled value cards (shared by
/// the component monitor and the geo-position gauge).
pub fn render_value_cards(ui: &mut egui::Ui, cards: &[(String, String)]) {
    if cards.is_empty() {
        return;
    }
    let scheme = get_scheme();
    let avail_w = ui.available_width().max(64.0);
    let avail_h = ui.available_height().max(36.0);
    let gap = 6.0_f32;
    let cols = if cards.len() == 1 {
        1
    } else {
        ((avail_w / 108.0).floor() as usize).clamp(1, cards.len())
    };
    let rows = cards.len().div_ceil(cols).max(1);
    let card_w = ((avail_w - gap * (cols.saturating_sub(1) as f32)) / cols as f32).max(56.0);
    let row_h = ((avail_h - gap * (rows.saturating_sub(1) as f32)) / rows as f32).clamp(36.0, 56.0);
    let pad_x = 7.0_f32;
    let pad_y = if row_h < 44.0 { 3.0 } else { 5.0 };
    let inner_w = (card_w - 2.0 * pad_x).max(24.0);
    let max_label_pt = if row_h < 44.0 { 10.5 } else { 12.0 };
    let max_val_pt = if row_h < 44.0 { 14.0 } else { 17.0 };

    ui.vertical(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(gap, gap);
        for chunk in cards.chunks(cols) {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = egui::vec2(gap, gap);
                for (label, value) in chunk {
                    let label_pt = fit_monospace_size(ui, label, inner_w, 8.0, max_label_pt);
                    let value_pt = fit_monospace_size(ui, value, inner_w, 9.5, max_val_pt);
                    Frame::NONE
                        .stroke(Stroke::new(1.0_f32, scheme.border_primary))
                        .inner_margin(egui::Margin::symmetric(pad_x as i8, pad_y as i8))
                        .show(ui, |ui| {
                            ui.vertical(|ui| {
                                ui.set_min_width(inner_w);
                                ui.set_max_width(inner_w);
                                ui.spacing_mut().item_spacing.y = 2.0;
                                if !label.is_empty() {
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(label)
                                                .size(label_pt)
                                                .monospace()
                                                .color(scheme.text_secondary),
                                        )
                                        .truncate(),
                                    );
                                }
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(value)
                                            .size(value_pt)
                                            .monospace()
                                            .color(scheme.text_primary),
                                    )
                                    .truncate(),
                                );
                            });
                        });
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{element_label, scale_font_to_width};

    #[test]
    fn a_scalar_has_no_index_label() {
        assert_eq!(element_label(None, &[]), "");
        assert_eq!(element_label(None, &[2]), "[2]");
        assert_eq!(element_label(Some("x"), &[0]), "x");
    }

    #[test]
    fn font_scales_down_only_when_text_exceeds_card_width() {
        assert_eq!(scale_font_to_width(60.0, 100.0, 8.0, 12.0), 12.0);
        let shrunk = scale_font_to_width(180.0, 100.0, 8.0, 12.0);
        assert!(shrunk >= 8.0 && shrunk < 12.0);
        assert_eq!(scale_font_to_width(500.0, 100.0, 8.0, 12.0), 8.0);
    }
}
