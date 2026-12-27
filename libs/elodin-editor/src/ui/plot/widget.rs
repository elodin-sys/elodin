use bevy::log::warn_once;
use bevy::prelude::*;
use egui_material_icons::{icon_button, icons::*};
use std::collections::HashMap;

use crate::{
    editor_cam_touch::*,
    ui::{theme::corner_radius_sm, utils::Shrink4},
};
use bevy::{
    asset::Assets,
    camera::{Camera, OrthographicProjection, Projection, RenderTarget, ScalingMode},
    ecs::{
        entity::Entity,
        prelude::Resource,
        query::With,
        system::{Commands, Local, Query, Res, SystemParam},
    },
    input::{
        ButtonInput,
        keyboard::Key,
        mouse::{MouseButton, MouseScrollUnit, MouseWheel},
    },
    math::{DVec2, Rect, Vec2},
    prelude::{Component, ResMut},
    window::{PrimaryWindow, Window},
};
use bevy_egui::egui::{self, Align, CornerRadius, Frame, Layout, Margin, RichText, Stroke};
use impeller::types::{ComponentId, Timestamp};
use impeller_bevy::{
    ComponentMetadataRegistry, ComponentPath, ComponentSchemaRegistry, SeriesRevision,
    TelemetryCache,
};
use impeller_wkt::{CurrentTimestamp, EarliestTimestamp, IsRecording};
use std::time::Duration;
use std::{
    fmt::Debug,
    ops::{Range, RangeInclusive},
};
use web_time::Instant;

use crate::{
    Offset, SelectedTimeRange, TimeRangeBehavior,
    plugins::LogicalKeyState,
    ui::{
        SelectedObject,
        colors::{ColorExt, get_scheme, with_opacity},
        input_owner::UiInputOwners,
        plot::{
            CollectedGraphData, GraphState, GraphStateComponent, Line, OVERVIEW_MAX_POINTS,
            data::{EvaluatedSeries, evaluate_series},
            element_names_for_graph,
            gpu::{LineBundle, LineConfig, LineUniform},
        },
        tiles::WindowState,
        time_label::{PrettyDuration, time_label},
        timeline::{DurationExt, TelemetryMode},
        utils::format_num,
        widgets::WidgetSystem,
        window::window_entity_from_target,
    },
};

use super::{
    PlotDataComponent, XYLine,
    gpu::{self, LineHandle, LineVisibleRange, LineWidgetWidth},
};
use crate::ui::widgets::SystemStateExt;

/// Tracks locked state transitions
#[derive(Resource, Default)]
pub struct LockTracker(pub HashMap<Entity, bool>);

/// Monotonic revision for X-sync (last-writer-wins)
#[derive(Resource, Default, Debug, Clone, Copy)]
pub struct XSyncClock(pub u64);

#[derive(SystemParam)]
pub struct PlotWidget<'w, 's> {
    collected_graph_data: ResMut<'w, CollectedGraphData>,
    graphs_state: Query<'w, 's, &'static mut GraphState>,
    lines: ResMut<'w, Assets<Line>>,
    commands: Commands<'w, 's>,
    selected_time_range: Res<'w, SelectedTimeRange>,
    earliest_timestamp: Res<'w, EarliestTimestamp>,
    current_timestamp: Res<'w, CurrentTimestamp>,
    time_range_behavior: ResMut<'w, TimeRangeBehavior>,
    telemetry_mode: Res<'w, TelemetryMode>,
    line_query: Query<'w, 's, &'static LineHandle>,
    window_states: Query<'w, 's, &'static mut WindowState>,
}

impl WidgetSystem for PlotWidget<'_, '_> {
    type Args = (Entity, egui::TextureId, Entity);
    type Output = ();

    fn ui_system(
        world: &mut bevy::prelude::World,
        state: &mut bevy::ecs::system::SystemState<Self>,
        ui: &mut egui::Ui,
        (id, scrub_icon, target_window): Self::Args,
    ) -> Self::Output {
        let PlotWidget {
            collected_graph_data,
            mut graphs_state,
            lines,
            mut commands,
            selected_time_range,
            earliest_timestamp,
            current_timestamp,
            mut time_range_behavior,
            telemetry_mode,
            line_query,
            mut window_states,
        } = state.params_mut(world);

        let Ok(mut graph_state) = graphs_state.get_mut(id) else {
            return;
        };

        let telemetry = telemetry_mode.0;
        let bounds = sync_bounds(
            &mut graph_state,
            selected_time_range.0.clone(),
            earliest_timestamp.0,
            ui.max_rect(),
            get_inner_rect(ui.max_rect(), telemetry),
        );
        let line_visible_range = bounds.timestamp_range(earliest_timestamp.0);
        graph_state.visible_range = LineVisibleRange(line_visible_range.clone());
        graph_state.widget_width = ui.max_rect().width() as f64;

        // Wasm uploads timeseries x in seconds (`WASM_TIMESERIES_X_SCALE`).
        // The camera has to match or the stroke sits far outside the clip rect.
        #[cfg(target_family = "wasm")]
        let projection = bounds.as_projection_x_scaled(super::gpu::WASM_TIMESERIES_X_SCALE);
        #[cfg(not(target_family = "wasm"))]
        let projection = bounds.as_projection();
        commands
            .entity(id)
            .try_insert(Projection::Orthographic(projection));

        let plot = TimeseriesPlot::from_bounds(
            ui.max_rect(),
            bounds,
            selected_time_range.0.clone(),
            earliest_timestamp.0,
            current_timestamp.0,
            telemetry,
        );
        let data_source = PlotDataSource::Timeseries {
            lines: &lines,
            line_handles: &line_query,
            collected_graph_data: &collected_graph_data,
        };
        let Ok(mut window_state) = window_states.get_mut(target_window) else {
            return;
        };
        plot.render(
            ui,
            data_source,
            &mut graph_state,
            &scrub_icon,
            id,
            &mut window_state.ui_state.selected_object,
            &mut time_range_behavior,
            telemetry,
        );
    }
}

/// Defines how the X-axis is interpreted and displayed
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum XAxisMode {
    /// X values are absolute timestamps in microseconds
    #[default]
    TimestampAbsolute,
    /// X values are relative time in seconds from earliest_timestamp
    TimestampRelative,
    /// X values are arbitrary numeric values (not time-based)
    Numeric,
}

impl XAxisMode {
    /// Returns true if this mode represents time-based data
    pub fn is_time_based(&self) -> bool {
        matches!(
            self,
            XAxisMode::TimestampAbsolute | XAxisMode::TimestampRelative
        )
    }

    /// Returns true if X values are relative (seconds) rather than absolute (microseconds)
    pub fn is_relative(&self) -> bool {
        matches!(self, XAxisMode::TimestampRelative | XAxisMode::Numeric)
    }
}

/// One XY series for query-plot rendering / hover modal.
pub struct XYPlotSeries {
    pub handle: Handle<XYLine>,
    pub label: String,
    pub color: egui::Color32,
}

/// Data source for plot rendering - either timeseries (Line) or XY (XYLine) data
pub enum PlotDataSource<'a> {
    Timeseries {
        lines: &'a Assets<Line>,
        line_handles: &'a Query<'a, 'a, &'static LineHandle>,
        collected_graph_data: &'a CollectedGraphData,
    },
    XY {
        xy_lines: &'a Assets<XYLine>,
        /// Plot title shown at the top of the hover modal.
        query_label: String,
        series: Vec<XYPlotSeries>,
    },
}

fn retain_enabled_line(
    kernel: Option<(&impeller_bevy::ComponentPath, usize)>,
    derived: Option<(&impeller_bevy::ComponentPath, usize)>,
    components: &std::collections::BTreeMap<impeller_bevy::ComponentPath, GraphStateComponent>,
    component_path: &impeller_bevy::ComponentPath,
    index: usize,
) -> bool {
    if let Some((path, len)) = kernel
        && component_path == path
    {
        return index < len;
    }
    if let Some((path, len)) = derived
        && component_path == path
    {
        return index < len;
    }
    components
        .get(component_path)
        .and_then(|component| component.get(index))
        .is_some()
}

fn despawn_stale_enabled_lines(graph_state: &mut GraphState, commands: &mut Commands) {
    let kernel = graph_state
        .kernel
        .as_ref()
        .map(|kernel| (&kernel.path, kernel.lines.len()));
    let derived = graph_state
        .derived
        .as_ref()
        .map(|derived| (&derived.path, derived.lines.len()));
    let stale = graph_state
        .enabled_lines
        .keys()
        .filter(|(component_path, index)| {
            !retain_enabled_line(
                kernel,
                derived,
                &graph_state.components,
                component_path,
                *index,
            )
        })
        .cloned()
        .collect::<Vec<_>>();
    for key in stale {
        if let Some((entity, _)) = graph_state.enabled_lines.remove(&key) {
            commands.entity(entity).despawn();
        }
    }
}

fn has_timeseries_selection(graph_state: &GraphState) -> bool {
    !graph_state.components.is_empty()
        || graph_state.derived.is_some()
        || graph_state.kernel.is_some()
}

#[derive(Debug)]
pub struct TimeseriesPlot {
    selected_range: Range<Timestamp>,
    current_timestamp: Timestamp,
    earliest_timestamp: Timestamp,
    bounds: PlotBounds,
    rect: egui::Rect,
    inner_rect: egui::Rect,
    steps_x: usize,
    steps_y: usize,
    /// How the X-axis is interpreted and displayed
    x_axis_mode: XAxisMode,
    /// Optional label for X-axis (displayed below the axis)
    x_label: Option<String>,
    /// Optional label for Y-axis (displayed to the left of the axis, rotated)
    y_label: Option<String>,
    /// Dense telemetry presentation (tight margins / short notches).
    telemetry_mode: bool,
}

pub const MARGIN: egui::Margin = egui::Margin {
    left: 100,
    right: 0,
    top: 35,
    bottom: 45,
};

/// Compact chrome for telemetry dashboards: tight Y gutter, almost no top band,
/// bottom reserve for short X notches only (labels are hidden when locked).
pub const TELEMETRY_MARGIN: egui::Margin = egui::Margin {
    left: 56,
    right: 0,
    top: 0,
    bottom: 5,
};

pub const TICK_MARK_LINE_WIDTH: f32 = 1.0;
pub const TICK_MARK_ASPECT_RATIO: f32 = 12.0 / 30.0;
pub const NOTCH_LENGTH: f32 = 10.0;
pub const TELEMETRY_NOTCH_LENGTH: f32 = 3.0;
pub const AXIS_LABEL_MARGIN: f32 = 5.0;
pub const Y_AXIS_LABEL_MARGIN: f32 = 10.0;
pub const TELEMETRY_Y_AXIS_LABEL_MARGIN: f32 = 2.0;
pub const Y_AXIS_FLAG_WIDTH: f32 = 70.0;
pub const Y_AXIS_FLAG_HEIGHT: f32 = 20.0;
pub const Y_AXIS_FLAG_MARGIN: f32 = 4.0;
pub const STEPS_Y_HEIGHT_DIVISOR: f32 = 50.0;
pub const STEPS_X_WIDTH_DIVISOR: f32 = 75.0;

pub const MODAL_WIDTH: f32 = 250.0;
pub const MODAL_MARGIN: f32 = 20.0;

pub const ZOOM_SENSITIVITY: f32 = 0.001;
pub const SCROLL_PIXELS_PER_LINE: f32 = 100.0;

/// Percentage of the Y range to add as padding on each side (5% = 0.05)
pub const Y_AXIS_PADDING_PERCENT: f64 = 0.05;

pub fn plot_margin(telemetry_mode: bool) -> egui::Margin {
    if telemetry_mode {
        TELEMETRY_MARGIN
    } else {
        MARGIN
    }
}

pub fn notch_length(telemetry_mode: bool) -> f32 {
    if telemetry_mode {
        TELEMETRY_NOTCH_LENGTH
    } else {
        NOTCH_LENGTH
    }
}

pub fn y_axis_label_margin(telemetry_mode: bool) -> f32 {
    if telemetry_mode {
        TELEMETRY_Y_AXIS_LABEL_MARGIN
    } else {
        Y_AXIS_LABEL_MARGIN
    }
}

/// Calculate padded Y bounds with appropriate buffer based on magnitude.
/// - For a range of values, adds a percentage-based padding on each side.
/// - When min == max (flat line), uses magnitude-relative padding.
pub fn calculate_padded_y_bounds(min_y: f64, max_y: f64) -> (f64, f64) {
    let range = max_y - min_y;

    if range.abs() < f64::EPSILON {
        // min == max (flat line): use magnitude-relative padding
        let magnitude = min_y.abs();
        let padding = if magnitude < f64::EPSILON {
            // Value is zero: use a small default range
            1.0
        } else {
            // Use 10% of the magnitude as padding on each side
            magnitude * 0.1
        };
        (min_y - padding, max_y + padding)
    } else {
        // Normal range: add percentage-based padding on each side
        let padding = range * Y_AXIS_PADDING_PERCENT;
        (min_y - padding, max_y + padding)
    }
}

/// Whether a new auto-Y range should replace the current one for short trailing windows.
/// Expands when data exceeds the current pad by >5% of span; shrinks only when the
/// new span is &lt;75% of the old (avoids chatter as the window slides).
pub(crate) fn should_update_short_window_y(
    current: &std::ops::Range<f64>,
    new_min: f64,
    new_max: f64,
) -> bool {
    let old_span = (current.end - current.start).abs().max(1e-12);
    let expand_thresh = old_span * 0.05;
    if new_min < current.start - expand_thresh || new_max > current.end + expand_thresh {
        return true;
    }
    let new_span = (new_max - new_min).abs();
    new_span < old_span * 0.75
}

pub fn get_inner_rect(rect: egui::Rect, telemetry_mode: bool) -> egui::Rect {
    rect.shrink4(plot_margin(telemetry_mode))
}

const MODAL_SWATCH: f32 = 8.0;
const MODAL_SWATCH_GAP: f32 = 6.0;
const MODAL_ROW_FONT_SIZE: f32 = 11.0;

fn modal_swatch(ui: &mut egui::Ui, color: egui::Color32) {
    let (rect, _) =
        ui.allocate_exact_size(egui::vec2(MODAL_SWATCH, MODAL_SWATCH), egui::Sense::click());
    ui.painter().rect(
        rect,
        egui::CornerRadius::same(2),
        color,
        egui::Stroke::NONE,
        egui::StrokeKind::Middle,
    );
}

/// Color swatch + series label + value. If they do not fit on one line, the
/// value wraps as a whole (never mid-digit).
fn modal_series_row(ui: &mut egui::Ui, color: egui::Color32, label: &str, value: &str) {
    ui.scope(|ui| {
        ui.style_mut().override_font_id = Some(egui::TextStyle::Monospace.resolve(ui.style()));
        let font_id = egui::FontId::monospace(MODAL_ROW_FONT_SIZE);
        let measure = |text: &str| {
            ui.painter()
                .layout_no_wrap(text.to_string(), font_id.clone(), egui::Color32::WHITE)
                .size()
                .x
        };
        let needed = MODAL_SWATCH + MODAL_SWATCH_GAP + measure(label) + measure(value);
        let label_text = RichText::new(label).size(MODAL_ROW_FONT_SIZE);
        let value_text = RichText::new(value).size(MODAL_ROW_FONT_SIZE);

        if needed <= ui.available_width() {
            ui.horizontal(|ui| {
                modal_swatch(ui, color);
                ui.add_space(MODAL_SWATCH_GAP);
                ui.label(label_text);
                ui.with_layout(Layout::top_down_justified(Align::RIGHT), |ui| {
                    ui.add_space(3.0);
                    ui.add(egui::Label::new(value_text).wrap_mode(egui::TextWrapMode::Extend));
                    ui.add_space(3.0);
                });
            });
        } else {
            ui.horizontal(|ui| {
                modal_swatch(ui, color);
                ui.add_space(MODAL_SWATCH_GAP);
                ui.vertical(|ui| {
                    ui.add(egui::Label::new(label_text).wrap());
                    ui.add(egui::Label::new(value_text).wrap_mode(egui::TextWrapMode::Extend));
                });
            });
        }
    });
}

const PLOT_MODAL_ID: &str = "plot_modal";
const PLOT_MODAL_FALLBACK_HEIGHT: f32 = 120.0;

fn clamp_rect_to(rect: egui::Rect, screen: egui::Rect) -> egui::Rect {
    let size = rect.size();
    let mut min = rect.min;
    if min.x + size.x > screen.max.x {
        min.x = screen.max.x - size.x;
    }
    if min.y + size.y > screen.max.y {
        min.y = screen.max.y - size.y;
    }
    min.x = min.x.max(screen.min.x);
    min.y = min.y.max(screen.min.y);
    egui::Rect::from_min_size(min, size)
}

fn pointer_gap(rect: egui::Rect, pointer: egui::Pos2) -> f32 {
    if rect.contains(pointer) {
        let dx = (pointer.x - rect.min.x).min(rect.max.x - pointer.x);
        let dy = (pointer.y - rect.min.y).min(rect.max.y - pointer.y);
        -dx.min(dy)
    } else {
        let dx = if pointer.x < rect.min.x {
            rect.min.x - pointer.x
        } else if pointer.x > rect.max.x {
            pointer.x - rect.max.x
        } else {
            0.0
        };
        let dy = if pointer.y < rect.min.y {
            rect.min.y - pointer.y
        } else if pointer.y > rect.max.y {
            pointer.y - rect.max.y
        } else {
            0.0
        };
        dx.hypot(dy)
    }
}

/// Place the hover modal in a pointer-relative quadrant, clamped to `screen`,
/// preferring a rect that does not contain the pointer.
fn modal_pos(pointer: egui::Pos2, size: egui::Vec2, screen: egui::Rect) -> egui::Pos2 {
    let m = MODAL_MARGIN;
    let candidates = [
        (
            egui::Align2::LEFT_TOP,
            egui::pos2(pointer.x + m, pointer.y + m),
        ),
        (
            egui::Align2::RIGHT_TOP,
            egui::pos2(pointer.x - m, pointer.y + m),
        ),
        (
            egui::Align2::LEFT_BOTTOM,
            egui::pos2(pointer.x + m, pointer.y - m),
        ),
        (
            egui::Align2::RIGHT_BOTTOM,
            egui::pos2(pointer.x - m, pointer.y - m),
        ),
    ];
    let mut best_min = candidates[0].0.anchor_size(candidates[0].1, size).min;
    let mut best_gap = f32::NEG_INFINITY;
    for (pivot, pos) in candidates {
        let clamped = clamp_rect_to(pivot.anchor_size(pos, size), screen);
        if !clamped.contains(pointer) {
            return clamped.min;
        }
        let gap = pointer_gap(clamped, pointer);
        if gap > best_gap {
            best_gap = gap;
            best_min = clamped.min;
        }
    }
    best_min
}

impl TimeseriesPlot {
    /// Create a plot with absolute timestamp X-axis (default for standard graph panels)
    pub fn from_bounds(
        rect: egui::Rect,
        bounds: PlotBounds,
        selected_range: Range<Timestamp>,
        earliest_timestamp: Timestamp,
        current_timestamp: Timestamp,
        telemetry_mode: bool,
    ) -> Self {
        Self::from_bounds_with_mode(
            rect,
            bounds,
            selected_range,
            earliest_timestamp,
            current_timestamp,
            XAxisMode::TimestampAbsolute,
            telemetry_mode,
        )
    }

    /// Create a plot with relative time X-axis (for query_plot TimeSeries mode)
    pub fn from_bounds_with_relative_time(
        rect: egui::Rect,
        bounds: PlotBounds,
        selected_range: Range<Timestamp>,
        earliest_timestamp: Timestamp,
        current_timestamp: Timestamp,
        is_relative_time: bool,
        telemetry_mode: bool,
    ) -> Self {
        Self::from_bounds_with_mode(
            rect,
            bounds,
            selected_range,
            earliest_timestamp,
            current_timestamp,
            if is_relative_time {
                XAxisMode::TimestampRelative
            } else {
                XAxisMode::TimestampAbsolute
            },
            telemetry_mode,
        )
    }

    /// Create a plot with numeric X-axis (for XY plots where X is not time)
    pub fn from_bounds_xy_mode(
        rect: egui::Rect,
        bounds: PlotBounds,
        selected_range: Range<Timestamp>,
        earliest_timestamp: Timestamp,
        current_timestamp: Timestamp,
        telemetry_mode: bool,
    ) -> Self {
        Self::from_bounds_with_mode(
            rect,
            bounds,
            selected_range,
            earliest_timestamp,
            current_timestamp,
            XAxisMode::Numeric,
            telemetry_mode,
        )
    }

    /// Create a plot with explicit X-axis mode
    pub fn from_bounds_with_mode(
        rect: egui::Rect,
        bounds: PlotBounds,
        selected_range: Range<Timestamp>,
        earliest_timestamp: Timestamp,
        current_timestamp: Timestamp,
        x_axis_mode: XAxisMode,
        telemetry_mode: bool,
    ) -> Self {
        let mut selected_range = selected_range;
        let inner_rect = get_inner_rect(rect, telemetry_mode);

        if selected_range.start == selected_range.end {
            selected_range.end += Duration::from_secs(10);
        }

        let mut steps_y = ((inner_rect.height() / STEPS_Y_HEIGHT_DIVISOR) as usize).max(1);
        if !steps_y.is_multiple_of(2) {
            steps_y += 1;
        }
        let steps_x = ((inner_rect.width() / STEPS_X_WIDTH_DIVISOR) as usize).max(1);

        Self {
            selected_range,
            current_timestamp,
            earliest_timestamp,
            bounds,
            rect,
            inner_rect,
            steps_x,
            steps_y,
            x_axis_mode,
            x_label: None,
            y_label: None,
            telemetry_mode,
        }
    }

    /// Set optional axis labels for the plot
    pub fn with_labels(mut self, x_label: Option<String>, y_label: Option<String>) -> Self {
        self.x_label = x_label;
        self.y_label = y_label;
        self
    }

    fn draw_x_axis(&self, ui: &mut egui::Ui, font_id: &egui::FontId, hide_labels: bool) {
        let notch = notch_length(self.telemetry_mode);
        match self.x_axis_mode {
            XAxisMode::Numeric => {
                // Numeric mode: Display arbitrary numeric values on X-axis (not time)
                let range = self.bounds.width();
                if range <= 0.0 || !range.is_finite() {
                    return;
                }

                // Calculate nice step size for numeric values
                let raw_step = range / self.steps_x as f64;
                // Round to a nice number (1, 2, 5 multiples of power of 10)
                let magnitude = 10_f64.powf(raw_step.log10().floor());
                let normalized = raw_step / magnitude;
                let nice_step = if normalized <= 1.5 {
                    magnitude
                } else if normalized <= 3.5 {
                    2.0 * magnitude
                } else if normalized <= 7.5 {
                    5.0 * magnitude
                } else {
                    10.0 * magnitude
                };

                if nice_step <= 0.0 || !nice_step.is_finite() {
                    return;
                }

                // Calculate start and end positions aligned to step boundaries
                let start_offset = (self.bounds.min_x / nice_step).floor() * nice_step;
                let end_offset = (self.bounds.max_x / nice_step).ceil() * nice_step;

                let mut i = start_offset;
                while i <= end_offset {
                    // Skip if outside visible bounds
                    if i < self.bounds.min_x || i > self.bounds.max_x {
                        i += nice_step;
                        continue;
                    }

                    let x_pos = self
                        .bounds
                        .value_to_screen_pos(self.rect, DVec2::new(i, 0.0))
                        .x;

                    ui.painter().line_segment(
                        [
                            egui::pos2(x_pos, self.inner_rect.max.y),
                            egui::pos2(x_pos, self.inner_rect.max.y + notch),
                        ],
                        egui::Stroke::new(1.0_f32, get_scheme().border_primary),
                    );

                    if !hide_labels {
                        // Use numeric formatting for non-time X values
                        ui.painter().text(
                            egui::pos2(x_pos, self.inner_rect.max.y + (notch + AXIS_LABEL_MARGIN)),
                            egui::Align2::CENTER_TOP,
                            format_num(i),
                            font_id.clone(),
                            get_scheme().text_primary,
                        );
                    }

                    i += nice_step;
                }
            }
            XAxisMode::TimestampRelative => {
                // Relative time mode: X values are in seconds from earliest_timestamp
                // Use segment_round() to round to nice time intervals like standard graphs
                let step_size_seconds = self.bounds.width() / self.steps_x as f64;
                let step_size = hifitime::Duration::from_seconds(step_size_seconds).segment_round();
                let step_size_seconds = step_size.total_nanoseconds() as f64 / 1_000_000_000.0;

                if step_size_seconds <= 0.0 || !step_size_seconds.is_normal() {
                    return;
                }

                // Calculate start and end positions aligned to step boundaries
                let start_offset =
                    (self.bounds.min_x / step_size_seconds).floor() * step_size_seconds;
                let end_offset = (self.bounds.max_x / step_size_seconds).ceil() * step_size_seconds;

                let mut i = start_offset;
                while i <= end_offset {
                    // Skip if outside visible bounds
                    if i < self.bounds.min_x || i > self.bounds.max_x {
                        i += step_size_seconds;
                        continue;
                    }

                    let x_pos = self
                        .bounds
                        .value_to_screen_pos(self.rect, DVec2::new(i, 0.0))
                        .x;

                    ui.painter().line_segment(
                        [
                            egui::pos2(x_pos, self.inner_rect.max.y),
                            egui::pos2(x_pos, self.inner_rect.max.y + notch),
                        ],
                        egui::Stroke::new(1.0_f32, get_scheme().border_primary),
                    );

                    if !hide_labels {
                        // Convert seconds to Duration for PrettyDuration formatting
                        let duration = hifitime::Duration::from_seconds(i);
                        ui.painter().text(
                            egui::pos2(x_pos, self.inner_rect.max.y + (notch + AXIS_LABEL_MARGIN)),
                            egui::Align2::CENTER_TOP,
                            PrettyDuration(duration).to_string(),
                            font_id.clone(),
                            get_scheme().text_primary,
                        );
                    }

                    i += step_size_seconds;
                }
            }
            XAxisMode::TimestampAbsolute => {
                // Absolute timestamp mode: X values are in microseconds
                let step_size = hifitime::Duration::from_microseconds(
                    self.bounds.width() / self.steps_x as f64,
                )
                .segment_round();
                let step_size_micro = step_size.total_nanoseconds() / 1000;
                let step_size_float = step_size_micro as f64;
                if step_size_micro <= 0 {
                    return;
                }
                let visible_time_range = self.visible_time_range();
                let start = self.selected_range.start;
                let end = visible_time_range.end;
                let start_count =
                    visible_time_range.start.0.saturating_sub(start.0) / step_size_micro as i64 - 1;
                let end_count = end.0.saturating_sub(start.0) / step_size_micro as i64 + 1;

                for i in start_count..=end_count {
                    let offset_float = step_size_float * i as f64;
                    let offset = hifitime::Duration::from_microseconds(offset_float);

                    let x_pos = self
                        .bounds
                        .value_to_screen_pos(
                            self.rect,
                            (
                                self.timestamp_to_x(Timestamp(
                                    start.0.saturating_add(offset_float as i64),
                                )),
                                0.0,
                            )
                                .into(),
                        )
                        .x;

                    ui.painter().line_segment(
                        [
                            egui::pos2(x_pos, self.inner_rect.max.y),
                            egui::pos2(x_pos, self.inner_rect.max.y + notch),
                        ],
                        egui::Stroke::new(1.0_f32, get_scheme().border_primary),
                    );

                    if !hide_labels {
                        ui.painter().text(
                            egui::pos2(x_pos, self.inner_rect.max.y + (notch + AXIS_LABEL_MARGIN)),
                            egui::Align2::CENTER_TOP,
                            PrettyDuration(offset).to_string(),
                            font_id.clone(),
                            get_scheme().text_primary,
                        );
                    }
                }
            }
        }
    }

    /// Draw axis title labels (X-axis label below, Y-axis label on the left rotated)
    fn draw_axis_labels(&self, ui: &mut egui::Ui) {
        let scheme = get_scheme();
        let mut font_id = egui::TextStyle::Monospace.resolve(ui.style());
        font_id.size = 12.0;

        // Draw X-axis label centered below the X-axis tick labels
        if let Some(x_label) = &self.x_label {
            // Position at the very bottom of the plot rect to maximize separation from tick labels
            // The tick labels end approximately at inner_rect.max.y + NOTCH_LENGTH + AXIS_LABEL_MARGIN + font_height
            // (~27px below inner_rect.max.y). With bottom margin of 35px, we position at the bottom edge.
            let x_label_y = self.rect.max.y;
            let x_label_pos = egui::pos2(self.inner_rect.center().x, x_label_y);

            ui.painter().text(
                x_label_pos,
                egui::Align2::CENTER_BOTTOM,
                x_label,
                font_id.clone(),
                scheme.text_secondary,
            );
        }

        // Draw Y-axis label rotated 90 degrees, centered on the left side
        if let Some(y_label) = &self.y_label {
            // Position to the left of the Y-axis tick labels
            let y_label_x = self.rect.min.x + 12.0; // Near the left edge
            let y_label_pos = egui::pos2(y_label_x, self.inner_rect.center().y);

            // Draw rotated text using galley rotation
            let galley = ui.painter().layout_no_wrap(
                y_label.clone(),
                font_id.clone(),
                scheme.text_secondary,
            );

            // Calculate rotation angle (90 degrees counter-clockwise = -PI/2)
            let angle = -std::f32::consts::FRAC_PI_2;

            ui.painter().add(egui::Shape::Text(egui::epaint::TextShape {
                pos: y_label_pos,
                galley,
                underline: egui::Stroke::NONE,
                fallback_color: scheme.text_secondary,
                override_text_color: Some(scheme.text_secondary),
                opacity_factor: 1.0,
                angle,
            }));
        }
    }

    fn draw_modal(
        &self,
        ui: &mut egui::Ui,
        data_source: &PlotDataSource<'_>,
        graph_state: &GraphState,
        pointer_pos: egui::Pos2,
        timestamp: Timestamp,
        relative_seconds: Option<f64>,
    ) {
        let size = ui
            .ctx()
            .memory(|m| m.area_rect(PLOT_MODAL_ID).map(|r| r.size()))
            .unwrap_or(egui::vec2(MODAL_WIDTH, PLOT_MODAL_FALLBACK_HEIGHT));
        let size = egui::vec2(MODAL_WIDTH, size.y);
        let fixed_pos = modal_pos(pointer_pos, size, ui.ctx().content_rect());

        egui::Window::new(PLOT_MODAL_ID)
            .pivot(egui::Align2::LEFT_TOP)
            .title_bar(false)
            .resizable(false)
            .interactable(false)
            .order(egui::Order::Tooltip)
            .constrain(false)
            .fixed_pos(fixed_pos)
            .default_width(MODAL_WIDTH)
            .min_width(MODAL_WIDTH)
            .max_width(MODAL_WIDTH)
            .frame(
                Frame::default()
                    .inner_margin(Margin::same(8))
                    .stroke(Stroke::new(1.0_f32, get_scheme().border_primary))
                    .corner_radius(corner_radius_sm())
                    .fill(get_scheme().bg_secondary)
                    .shadow(egui::epaint::Shadow {
                        offset: [0, 0],
                        blur: 8,
                        spread: 4,
                        color: get_scheme().shadow.opacity(0.2),
                    }),
            )
            .show(ui.ctx(), |ui| {
                ui.visuals_mut().override_text_color = Some(get_scheme().text_primary);
                match data_source {
                    PlotDataSource::Timeseries {
                        lines,
                        line_handles,
                        collected_graph_data,
                    } => {
                        let time: hifitime::Epoch = timestamp.into();
                        ui.add(time_label(time));
                        // Convert microseconds to nanoseconds for consistent precision
                        let offset = hifitime::Duration::from_nanoseconds(
                            (timestamp.0.saturating_sub(self.selected_range.start.0) as f64)
                                * 1_000.0,
                        );
                        ui.label(PrettyDuration(offset).to_string());
                        let mut current_component_path: Option<&ComponentPath> = None;
                        for ((component_path, _line_index), (entity, color)) in
                            graph_state.enabled_lines.iter()
                        {
                            let Ok(line_handle) = line_handles.get(*entity) else {
                                continue;
                            };
                            let Some(line_handle) = line_handle.as_timeseries() else {
                                continue;
                            };
                            let Some(line) = lines.get(line_handle) else {
                                continue;
                            };
                            if current_component_path != Some(component_path) {
                                ui.add_space(8.0);
                                ui.add(egui::Separator::default().grow(16.0 * 2.0));
                                ui.add_space(8.0);
                                current_component_path = Some(component_path);
                                if let Some(component_data) =
                                    collected_graph_data.get_component(&component_path.id)
                                {
                                    ui.add_space(8.0);
                                    ui.label(
                                        egui::RichText::new(component_data.label.to_owned())
                                            .size(11.0)
                                            .color(with_opacity(get_scheme().text_primary, 0.6)),
                                    );
                                    ui.add_space(8.0);
                                } else if graph_state
                                    .derived
                                    .as_ref()
                                    .is_some_and(|derived| derived.path == *component_path)
                                    || graph_state
                                        .kernel
                                        .as_ref()
                                        .is_some_and(|kernel| kernel.path == *component_path)
                                {
                                    ui.add_space(8.0);
                                    ui.label(
                                        egui::RichText::new(graph_state.label.clone())
                                            .size(11.0)
                                            .color(with_opacity(get_scheme().text_primary, 0.6)),
                                    );
                                    ui.add_space(8.0);
                                }
                            }

                            let value = line
                                .data
                                .get_nearest(timestamp)
                                .map(|(_time, x)| format_num(*x as f64))
                                .unwrap_or_else(|| "N/A".to_string());
                            modal_series_row(ui, *color, &line.label, &value);
                        }
                    }
                    PlotDataSource::XY {
                        xy_lines,
                        query_label,
                        series,
                    } => {
                        // Show query label
                        ui.label(
                            egui::RichText::new(query_label.clone())
                                .size(11.0)
                                .color(with_opacity(get_scheme().text_primary, 0.6)),
                        );
                        ui.add_space(8.0);
                        ui.add(egui::Separator::default().grow(16.0 * 2.0));
                        ui.add_space(8.0);

                        // Show X-axis value based on mode
                        match self.x_axis_mode {
                            XAxisMode::Numeric => {
                                if let Some(x_value) = relative_seconds {
                                    ui.label(format!("X: {}", format_num(x_value)));
                                }
                            }
                            XAxisMode::TimestampRelative => {
                                if let Some(relative_seconds) = relative_seconds {
                                    let duration = hifitime::Duration::from_nanoseconds(
                                        relative_seconds * 1_000_000_000.0,
                                    );
                                    ui.label(PrettyDuration(duration).to_string());
                                }
                            }
                            XAxisMode::TimestampAbsolute => {
                                let time: hifitime::Epoch = timestamp.into();
                                ui.add(time_label(time));
                            }
                        }

                        let Some(relative_seconds) = relative_seconds else {
                            return;
                        };

                        ui.add_space(8.0);
                        for series in series {
                            let Some(xy_line) = xy_lines.get(&series.handle) else {
                                continue;
                            };
                            let nearest_value =
                                nearest_xy_value(xy_line, relative_seconds).map(|(_, y)| y);

                            let value = nearest_value
                                .map(format_num)
                                .unwrap_or_else(|| "N/A".to_string());
                            modal_series_row(ui, series.color, &series.label, &value);
                        }
                    }
                }
            });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &self,
        ui: &mut egui::Ui,
        data_source: PlotDataSource<'_>,
        graph_state: &mut GraphState,
        scrub_icon: &egui::TextureId,
        graph_entity: Entity,
        selected_object: &mut SelectedObject,
        time_range_behavior: &mut TimeRangeBehavior,
        telemetry_mode: bool,
    ) {
        egui_material_icons::initialize(ui.ctx());

        let response = ui.allocate_rect(self.rect, egui::Sense::click_and_drag());
        let pointer_pos = ui.input(|i| i.pointer.latest_pos());

        if response.clicked() {
            *selected_object = SelectedObject::Graph {
                graph_id: graph_entity,
            };
        }

        if !telemetry_mode {
            // Lock toggle (icons) — lives in the top chrome band reserved by normal margins.
            let lock_pos = egui::pos2(self.inner_rect.max.x - 26.0, self.rect.min.y + 6.0);
            egui::Area::new(egui::Id::new(("plot_lock_btn", graph_entity)))
                .order(egui::Order::Foreground)
                .fixed_pos(lock_pos)
                .show(ui.ctx(), |ui| {
                    let old_pad = ui.spacing().button_padding;
                    ui.style_mut().spacing.button_padding = egui::vec2(2.0, 2.0);
                    let icon = if graph_state.locked {
                        ICON_LOCK
                    } else {
                        ICON_LOCK_OPEN_RIGHT
                    };
                    let resp = icon_button(ui, icon);
                    if resp.clicked() {
                        graph_state.locked = !graph_state.locked;
                    }
                    resp.on_hover_text(if graph_state.locked { "Unlock" } else { "Lock" });
                    ui.style_mut().spacing.button_padding = old_pad;
                });
        }

        // Only show time-related context menu for time-based plots
        if self.x_axis_mode.is_time_based() {
            let context_menu = response.context_menu(|ui| {
                // Viewport offsets are relative to earliest, so an unset origin would store a sentinel range.
                let known = self.earliest_timestamp != Timestamp(i64::MAX);
                let button = egui::Button::new("Set Time Range to Viewport Bounds");
                if ui.add_enabled(known, button).clicked() {
                    let (start, end) = if self.x_axis_mode.is_relative() {
                        // For relative time plots, bounds.min_x/max_x are in seconds
                        // Convert to microseconds before adding to earliest_timestamp
                        let start_micros = ((self.bounds.min_x * 1_000_000.0) as i64)
                            .saturating_add(self.earliest_timestamp.0);
                        let end_micros = ((self.bounds.max_x * 1_000_000.0) as i64)
                            .saturating_add(self.earliest_timestamp.0);
                        (Timestamp(start_micros), Timestamp(end_micros))
                    } else {
                        // For absolute time plots, bounds.min_x/max_x are already in microseconds
                        (
                            Timestamp(
                                (self.bounds.min_x as i64)
                                    .saturating_add(self.earliest_timestamp.0),
                            ),
                            Timestamp(
                                (self.bounds.max_x as i64)
                                    .saturating_add(self.earliest_timestamp.0),
                            ),
                        )
                    };
                    graph_state.zoom_factor = Vec2::new(1.0, 1.0);
                    graph_state.pan_offset = Vec2::ZERO;
                    *time_range_behavior = TimeRangeBehavior {
                        start: Offset::Fixed(start),
                        end: Offset::Fixed(end),
                    };
                }
            });
            if context_menu
                .as_ref()
                .is_some_and(|inner| inner.response.contains_pointer())
            {
                crate::ui::mark_egui_popup_hovered(ui.ctx());
            }
        }

        let mut font_id = egui::TextStyle::Monospace.resolve(ui.style());

        // Check if we have data
        let (has_data, xy_point_count) = match &data_source {
            PlotDataSource::Timeseries { .. } => (has_timeseries_selection(graph_state), 0),
            PlotDataSource::XY {
                xy_lines, series, ..
            } => {
                let count = series
                    .iter()
                    .filter_map(|s| xy_lines.get(&s.handle))
                    .map(|line| line.point_count())
                    .max()
                    .unwrap_or(0);
                (count > 1, count)
            }
        };

        if !has_data {
            ui.painter().text(
                self.rect.center(),
                egui::Align2::CENTER_CENTER,
                match &data_source {
                    PlotDataSource::Timeseries { .. } => "NO DATA POINTS SELECTED",
                    PlotDataSource::XY { .. } => {
                        if xy_point_count > 0 {
                            "NOT ENOUGH POINTS"
                        } else {
                            "NO DATA"
                        }
                    }
                },
                font_id.clone(),
                get_scheme().text_primary,
            );
            return;
        }

        font_id.size = 11.0;

        draw_borders(ui, self.rect, self.inner_rect);
        self.draw_x_axis(ui, &font_id, telemetry_mode);
        draw_y_axis(
            ui,
            self.bounds,
            self.steps_y,
            self.rect,
            self.inner_rect,
            self.telemetry_mode,
        );
        self.draw_axis_labels(ui);

        if telemetry_mode {
            // Float title over plot ink (not in a reserved header band).
            let mut title_font = egui::TextStyle::Small.resolve(ui.style());
            title_font.size = 11.0;
            ui.painter().text(
                egui::pos2(self.inner_rect.center().x, self.inner_rect.min.y + 4.0),
                egui::Align2::CENTER_TOP,
                &graph_state.label,
                title_font,
                with_opacity(get_scheme().text_secondary, 0.85),
            );
        }

        if let Some(pointer_pos) = pointer_pos
            && self.inner_rect.contains(pointer_pos)
        {
            let plot_point = self.bounds.screen_pos_to_value(self.rect, pointer_pos);
            draw_y_axis_flag(ui, pointer_pos, plot_point.y, self.inner_rect, font_id);

            // Calculate timestamp or X value based on x_axis_mode
            let (timestamp, relative_seconds) = if self.x_axis_mode.is_relative() {
                // For relative time or numeric XY, x values are in seconds/numeric units
                let relative_seconds = plot_point.x;
                // Convert to timestamp for internal use
                let timestamp = Timestamp(
                    ((relative_seconds * 1_000_000.0) as i64)
                        .saturating_add(self.earliest_timestamp.0),
                );
                (timestamp, Some(relative_seconds))
            } else {
                // For absolute timestamp mode
                let inner_point_pos = pointer_pos - self.rect.min;
                let timestamp = Timestamp(
                    (((inner_point_pos.x / self.rect.width()) as f64 * self.bounds.width()
                        + self.bounds.min_x) as i64)
                        .saturating_add(self.earliest_timestamp.0),
                );
                (timestamp, None)
            };

            draw_cursor(
                ui,
                pointer_pos,
                (pointer_pos - self.rect.min).x,
                self.rect,
                self.inner_rect,
            );

            // Draw data point circles and modal based on data source
            match &data_source {
                PlotDataSource::Timeseries {
                    lines,
                    line_handles,
                    ..
                } => {
                    for ((_, _), (entity, color)) in graph_state.enabled_lines.iter() {
                        let Ok(line_handle) = line_handles.get(*entity) else {
                            continue;
                        };
                        let Some(line_handle) = line_handle.as_timeseries() else {
                            continue;
                        };
                        let Some(line) = lines.get(line_handle) else {
                            continue;
                        };
                        let Some((timestamp, y)) = line.data.get_nearest(timestamp) else {
                            continue;
                        };
                        let value = DVec2::new(self.timestamp_to_x(timestamp), *y as f64);
                        let pos = self.bounds.value_to_screen_pos(self.rect, value);
                        ui.painter().circle(
                            pos,
                            4.5,
                            get_scheme().bg_secondary,
                            egui::Stroke::new(2.0_f32, *color),
                        );
                    }
                }
                PlotDataSource::XY {
                    xy_lines, series, ..
                } => {
                    if let Some(relative_seconds) = relative_seconds {
                        for series in series {
                            let Some(xy_line) = xy_lines.get(&series.handle) else {
                                continue;
                            };
                            let Some((nearest_x, nearest_y)) =
                                nearest_xy_value(xy_line, relative_seconds)
                            else {
                                continue;
                            };
                            let value = DVec2::new(nearest_x, nearest_y);
                            let pos = self.bounds.value_to_screen_pos(self.rect, value);
                            ui.painter().circle(
                                pos,
                                4.5,
                                get_scheme().bg_secondary,
                                egui::Stroke::new(2.0_f32, series.color),
                            );
                        }
                    }
                }
            }

            self.draw_modal(
                ui,
                &data_source,
                graph_state,
                pointer_pos,
                timestamp,
                relative_seconds,
            );
        }

        // Draw current timestamp indicator (only for time-based plots)
        if self.x_axis_mode.is_time_based() {
            let tick_pos = match self.x_axis_mode {
                XAxisMode::TimestampRelative => {
                    // For relative time, convert current_timestamp to relative seconds
                    let relative_seconds = self
                        .current_timestamp
                        .0
                        .saturating_sub(self.earliest_timestamp.0)
                        as f64
                        / 1_000_000.0;
                    if relative_seconds >= self.bounds.min_x
                        && relative_seconds <= self.bounds.max_x
                    {
                        Some(
                            self.bounds
                                .value_to_screen_pos(self.rect, DVec2::new(relative_seconds, 0.0))
                                .x,
                        )
                    } else {
                        None
                    }
                }
                XAxisMode::TimestampAbsolute => {
                    // For absolute time, use timestamp directly
                    if self.selected_range.contains(&self.current_timestamp) {
                        Some(
                            self.bounds
                                .value_to_screen_pos(
                                    self.rect,
                                    (self.timestamp_to_x(self.current_timestamp), 0.0).into(),
                                )
                                .x,
                        )
                    } else {
                        None
                    }
                }
                XAxisMode::Numeric => None, // No timestamp tick for numeric X-axis
            };
            if let Some(tick_pos) = tick_pos {
                draw_tick_mark(ui, self.rect, self.inner_rect, tick_pos, *scrub_icon);
            }
        }
    }

    fn timestamp_to_x(&self, timestamp: Timestamp) -> f64 {
        timestamp.0.saturating_sub(self.earliest_timestamp.0) as f64
    }

    fn visible_time_range(&self) -> Range<Timestamp> {
        if self.x_axis_mode.is_relative() {
            // For relative time/numeric plots, bounds.min_x/max_x are in seconds
            // Convert to microseconds before adding to earliest_timestamp
            Timestamp(
                ((self.bounds.min_x * 1_000_000.0) as i64)
                    .saturating_add(self.earliest_timestamp.0),
            )
                ..Timestamp(
                    ((self.bounds.max_x * 1_000_000.0) as i64)
                        .saturating_add(self.earliest_timestamp.0),
                )
        } else {
            // For absolute time plots, bounds.min_x/max_x are already in microseconds
            Timestamp((self.bounds.min_x as i64).saturating_add(self.earliest_timestamp.0))
                ..Timestamp((self.bounds.max_x as i64).saturating_add(self.earliest_timestamp.0))
        }
    }
}

/// Nearest `(x, y)` sample on an XY line to the scrub X value.
fn nearest_xy_value(xy_line: &XYLine, x: f64) -> Option<(f64, f64)> {
    let mut nearest = None;
    let mut min_dist = f64::INFINITY;
    for (x_chunk, y_chunk) in xy_line.x_values.iter().zip(xy_line.y_values.iter()) {
        for (x_val, y_val) in x_chunk.cpu().iter().zip(y_chunk.cpu().iter()) {
            let dist = (*x_val as f64 - x).abs();
            if dist < min_dist {
                min_dist = dist;
                nearest = Some((*x_val as f64, *y_val as f64));
            }
        }
    }
    nearest
}

pub fn draw_y_axis(
    ui: &mut egui::Ui,
    bounds: PlotBounds,
    steps_y: usize,
    rect: egui::Rect,
    inner_rect: egui::Rect,
    telemetry_mode: bool,
) {
    let border_stroke = egui::Stroke::new(1.0_f32, get_scheme().border_primary);
    let scheme = get_scheme();
    let mut font_id = egui::TextStyle::Monospace.resolve(ui.style());
    font_id.size = 11.0;
    let notch = notch_length(telemetry_mode);
    let label_gap = y_axis_label_margin(telemetry_mode);

    let draw_tick = |tick| {
        let value = DVec2::new(bounds.min_x, tick);
        let screen_pos = bounds.value_to_screen_pos(rect, value);
        let screen_pos = egui::pos2(inner_rect.min.x, screen_pos.y);
        ui.painter().line_segment(
            [screen_pos, screen_pos - egui::vec2(notch, 0.0)],
            border_stroke,
        );

        ui.painter().text(
            screen_pos - egui::vec2(notch + label_gap, 0.0),
            egui::Align2::RIGHT_CENTER,
            format_num(tick),
            font_id.clone(),
            scheme.text_primary,
        );
    };

    if !bounds.min_y.is_finite() || !bounds.max_y.is_finite() {
        return;
    }
    if bounds.min_y <= 0.0 {
        let step_size = pretty_round((bounds.max_y - bounds.min_y) / steps_y as f64);
        if !step_size.is_normal() {
            return;
        }
        let mut i = 0.0;

        while i < bounds.max_y {
            draw_tick(i);
            i += step_size;
        }
        draw_tick(i);

        let mut i = 0.0;
        while i > bounds.min_y {
            draw_tick(i);
            i -= step_size;
        }
        draw_tick(i);
    } else {
        let step_size = pretty_round(bounds.height() / steps_y as f64);
        let steps_y = (0..=steps_y).map(|i| bounds.min_y + (i as f64) * step_size);
        for y_step in steps_y {
            draw_tick(y_step);
        }
    }
}

pub fn draw_y_axis_flag(
    ui: &mut egui::Ui,
    pointer_pos: egui::Pos2,
    value: f64,
    border_rect: egui::Rect,
    font_id: egui::FontId,
) {
    let label_size = egui::vec2(Y_AXIS_FLAG_WIDTH, Y_AXIS_FLAG_HEIGHT);
    let label_margin = Y_AXIS_FLAG_MARGIN;

    let pointer_rect = egui::Rect::from_center_size(
        egui::pos2(
            border_rect.min.x - ((label_size.x / 2.0) + label_margin),
            pointer_pos.y,
        ),
        label_size,
    );

    ui.painter().rect(
        pointer_rect,
        egui::CornerRadius::same(2),
        get_scheme().text_primary,
        egui::Stroke::NONE,
        egui::StrokeKind::Middle,
    );

    ui.painter().text(
        pointer_rect.center(),
        egui::Align2::CENTER_CENTER,
        format_num(value),
        font_id,
        get_scheme().bg_secondary,
    );
}

pub fn draw_cursor(
    ui: &mut egui::Ui,
    pointer_pos: egui::Pos2,
    x_offset: f32,
    rect: egui::Rect,
    inner_rect: egui::Rect,
) {
    ui.painter().vline(
        x_offset + rect.min.x,
        0.0..=inner_rect.max.y,
        egui::Stroke::new(1.0_f32, get_scheme().border_primary),
    );

    ui.painter().hline(
        inner_rect.min.x..=inner_rect.max.x,
        pointer_pos.y,
        egui::Stroke::new(1.0_f32, get_scheme().border_primary),
    );
}

pub fn draw_borders(ui: &mut egui::Ui, rect: egui::Rect, inner_rect: egui::Rect) {
    let border_bg_color = get_scheme().bg_secondary.opacity(0.9);
    let y_bg_rect = egui::Rect::from_min_max(rect.min, inner_rect.min).with_max_y(rect.max.y);
    ui.painter()
        .rect_filled(y_bg_rect, CornerRadius::ZERO, border_bg_color);
    let x_bg_rect = egui::Rect::from_min_max(inner_rect.max, rect.max).with_min_x(inner_rect.min.x);
    ui.painter()
        .rect_filled(x_bg_rect, CornerRadius::ZERO, border_bg_color);

    let border_stroke = egui::Stroke::new(1.0_f32, get_scheme().border_primary);
    let left_border = [inner_rect.left_top(), inner_rect.left_bottom()];
    ui.painter().line_segment(left_border, border_stroke);

    let bottom_border = [inner_rect.left_bottom(), inner_rect.right_bottom()];
    ui.painter().line_segment(bottom_border, border_stroke);
}

pub fn draw_tick_mark(
    ui: &mut egui::Ui,
    rect: egui::Rect,
    inner_rect: egui::Rect,
    tick_pos: f32,
    scrub_icon: egui::TextureId,
) {
    let scrub_height = 12.0 * TICK_MARK_LINE_WIDTH;
    let scrub_width = scrub_height * TICK_MARK_ASPECT_RATIO;

    ui.painter().vline(
        tick_pos,
        rect.min.y..=inner_rect.max.y,
        egui::Stroke::new(TICK_MARK_LINE_WIDTH, get_scheme().text_primary),
    );

    let scrub_center = egui::pos2(tick_pos, rect.min.y + (scrub_height * 0.5));
    let scrub_rect =
        egui::Rect::from_center_size(scrub_center, egui::vec2(scrub_width, scrub_height));

    ui.painter().image(
        scrub_icon,
        scrub_rect,
        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
        get_scheme().text_primary,
    );
}

pub fn sync_bounds(
    graph_state: &mut GraphState,
    selected_range: Range<Timestamp>,
    earliest_timestamp: Timestamp,
    rect: egui::Rect,
    inner_rect: egui::Rect,
) -> PlotBounds {
    let (y_min, y_max) = (graph_state.y_range.start, graph_state.y_range.end);
    let outer_ratio = (rect.size() / inner_rect.size()).as_dvec2();
    let pan_offset = graph_state.pan_offset.as_dvec2() * DVec2::new(-1.0, 1.0);
    PlotBounds::from_lines(&selected_range, earliest_timestamp, y_min, y_max)
        .zoom_at(outer_ratio, DVec2::new(1.0, 0.5)) // Zoom the bounds out so the graph takes up the entire screen.
        .offset_by_norm(pan_offset) // Pan the bounds by the amount the cursor has moved.
        .zoom(graph_state.zoom_factor.as_dvec2()) // Zoom the bounds based on the current zoom factor.
        .normalize() // Clamp the bounds so max > min.
}

fn auto_y_bounds_needs_immediate_refresh(
    prev: Option<&(Range<Timestamp>, TimeRangeBehavior)>,
    range: &Range<Timestamp>,
    behavior: TimeRangeBehavior,
    is_recording: bool,
    paused: bool,
) -> bool {
    let Some((prev_range, prev_behavior)) = prev else {
        return true;
    };
    if *prev_behavior != behavior {
        return true;
    }
    if prev_range == range {
        return false;
    }
    if crate::is_short_accuracy_window(range) {
        return false;
    }
    // Live FULL RANGE (or any anchored-start window tracking the live edge) grows
    // at its right edge every frame; keep it on the 50 ms throttle cadence.
    let live_tip_growth = is_recording
        && !behavior.is_trailing_window()
        && behavior.tracks_live_edge(true)
        && range.start == prev_range.start
        && range.end > prev_range.end;
    // Smooth forward playback in a long trailing window (e.g. LAST_1M) also slides
    // every frame; pausing/scrubbing, seeking backward, or jumping >1 s refreshes immediately.
    let smooth_trailing_slide = !paused
        && behavior.is_trailing_window()
        && range.start >= prev_range.start
        && range.end >= prev_range.end
        && range.end.0.saturating_sub(prev_range.end.0) <= 1_000_000;
    !(live_tip_growth || smooth_trailing_slide)
}

#[allow(clippy::too_many_arguments)]
pub fn auto_y_bounds(
    mut graph_states: Query<&mut GraphState>,
    selected_range: Res<SelectedTimeRange>,
    behavior: Res<TimeRangeBehavior>,
    recording: Res<IsRecording>,
    paused: Res<crate::ui::Paused>,
    line_handles: Query<&LineHandle>,
    mut lines: ResMut<Assets<Line>>,
    mut xy_lines: ResMut<Assets<XYLine>>,
    mut last_run: Local<Option<Instant>>,
    mut last_state: Local<Option<(Range<Timestamp>, TimeRangeBehavior)>>,
) {
    let short = crate::is_short_accuracy_window(&selected_range.0);
    let immediate = auto_y_bounds_needs_immediate_refresh(
        last_state.as_ref(),
        &selected_range.0,
        *behavior,
        recording.0,
        paused.0,
    );
    let due = last_run
        .map(|t| t.elapsed() >= std::time::Duration::from_millis(50))
        .unwrap_or(true);

    // Drop the cache while auto-Y is off, even between 50ms ticks, so turning
    // Auto Bounds back on after a manual min/max does not reuse the old pass.
    for mut graph_state in graph_states.iter_mut() {
        if !graph_state.auto_y_range {
            graph_state.auto_y_cache = None;
        }
    }

    if !immediate && !due {
        return;
    }
    *last_run = Some(Instant::now());
    *last_state = Some((selected_range.0.clone(), *behavior));

    for mut graph_state in graph_states.iter_mut() {
        if !graph_state.auto_y_range {
            continue;
        }

        let mut content_sig = graph_state.enabled_lines.len() as u64;
        for (entity, _) in graph_state.enabled_lines.values() {
            let Ok(handle) = line_handles.get(*entity) else {
                continue;
            };
            let Some(line) = handle.get(&mut lines, &mut xy_lines) else {
                continue;
            };
            content_sig = content_sig
                .rotate_left(7)
                .wrapping_add(line.content_gen())
                .wrapping_add(entity.to_bits());
        }
        let cache_key = (
            selected_range.0.start.0,
            selected_range.0.end.0,
            content_sig,
            graph_state.graph_type,
        );
        if graph_state.auto_y_cache == Some(cache_key) {
            continue;
        }

        let mut y_min: Option<f32> = None;
        let mut y_max: Option<f32> = None;
        for (entity, _) in graph_state.enabled_lines.values() {
            let Ok(handle) = line_handles.get(*entity) else {
                continue;
            };
            let Some(line) = handle.get(&mut lines, &mut xy_lines) else {
                continue;
            };
            let gpu::LineMut::Timeseries(line) = line else {
                continue;
            };
            let data_range =
                gpu::timeseries_data_range(line, selected_range.0.clone(), graph_state.graph_type);
            let summary = line.data.range_summary(data_range.clone());
            let (Some(min), Some(max)) = (summary.min, summary.max) else {
                continue;
            };
            // WASM renders the sampled strips directly, including extrema.
            let (line_min, line_max) =
                if !cfg!(target_family = "wasm") && summary.len > OVERVIEW_MAX_POINTS {
                    line.data
                        .percentile_bounds(data_range, 1.0, 99.0)
                        .unwrap_or((min, max))
                } else {
                    (min, max)
                };

            if line_min.is_finite() {
                y_min = Some(y_min.map_or(line_min, |v| v.min(line_min)));
            }
            if line_max.is_finite() {
                y_max = Some(y_max.map_or(line_max, |v| v.max(line_max)));
            }
        }

        // Skip if no lines found — do not overwrite y_range set by other systems
        // (e.g., query_plot's auto_bounds which uses line_entity, not enabled_lines).
        if let (Some(min), Some(max)) = (y_min, y_max) {
            let (padded_min, padded_max) = calculate_padded_y_bounds(min as f64, max as f64);
            if short && !should_update_short_window_y(&graph_state.y_range, padded_min, padded_max)
            {
                graph_state.auto_y_cache = Some(cache_key);
                continue;
            }
            graph_state.y_range = padded_min..padded_max;
            graph_state.auto_y_cache = Some(cache_key);
        }
    }
}

#[allow(clippy::type_complexity)]
pub fn sync_graphs(
    mut graph_states: Query<
        (Entity, &mut GraphState),
        Without<crate::ui::query_plot::QueryPlotData>,
    >,
    metadata_store: Res<ComponentMetadataRegistry>,
    schema_store: Res<ComponentSchemaRegistry>,
    mut collected_graph_data: ResMut<CollectedGraphData>,
    mut lines: ResMut<Assets<Line>>,
    mut commands: Commands,
) {
    for (graph_entity, mut graph_state) in graph_states.iter_mut() {
        let graph_state = &mut *graph_state;

        for (component_path, component_values) in &graph_state.components {
            let component_id = &component_path.id;
            let Some(component_metadata) = metadata_store.get_metadata(component_id) else {
                continue;
            };
            collected_graph_data
                .components
                .entry(*component_id)
                .or_insert_with(|| {
                    let label = component_metadata.name.clone();
                    let element_names = schema_store
                        .0
                        .get(component_id)
                        .map(|schema| element_names_for_graph(schema, component_metadata))
                        .unwrap_or_else(|| {
                            component_metadata
                                .element_names()
                                .split(',')
                                .filter(|s| !s.is_empty())
                                .map(str::to_string)
                                .collect()
                        });
                    PlotDataComponent::new(label, element_names)
                });

            for (value_index, (enabled, color)) in component_values.iter().enumerate() {
                // Ensure a Line asset exists so we can spawn GPU entities before
                // SeriesStore has projected samples into the tree.
                let line = collected_graph_data
                    .ensure_line_handle(*component_id, value_index, &mut lines)
                    .expect("component was inserted above");

                let entity = graph_state
                    .enabled_lines
                    .get_mut(&(component_path.clone(), value_index));

                match (entity, enabled) {
                    (None, true) => {
                        let entity = commands
                            .spawn(LineBundle {
                                line: LineHandle::Timeseries(line),
                                uniform: LineUniform::new(
                                    graph_state.line_width,
                                    color.into_bevy(),
                                ),
                                config: LineConfig {
                                    render_layers: graph_state.render_layers.clone(),
                                },
                                line_visible_range: graph_state.visible_range.clone(),
                                graph_type: graph_state.graph_type,
                            })
                            .insert(Name::new("line"))
                            .insert(LineWidgetWidth(graph_state.widget_width as usize))
                            .insert(ChildOf(graph_entity))
                            .id();
                        graph_state
                            .enabled_lines
                            .insert((component_path.clone(), value_index), (entity, *color));
                    }
                    (Some((entity, _)), false) => {
                        commands.entity(*entity).despawn();
                        graph_state
                            .enabled_lines
                            .remove(&(component_path.clone(), value_index));
                    }
                    (Some((entity, graph_state_color)), true) => {
                        *graph_state_color = *color;
                        commands
                            .entity(*entity)
                            .try_insert(LineUniform::new(graph_state.line_width, color.into_bevy()))
                            .try_insert(graph_state.graph_type)
                            .try_insert(LineWidgetWidth(graph_state.widget_width as usize))
                            .try_insert(graph_state.visible_range.clone())
                            .try_insert(LineHandle::Timeseries(line))
                            .try_insert(ChildOf(graph_entity));
                    }
                    (None, false) => {}
                }
            }
        }

        despawn_stale_enabled_lines(graph_state, &mut commands);
    }
}

/// How far a derived or kernel graph's lines hold its evaluated series, so a
/// recording's live growth appends instead of re-evaluating the whole range.
pub struct SeriesEvalCursor {
    range_key: (i64, i64),
    start: Timestamp,
    end: Timestamp,
    inputs: Vec<(SeriesRevision, Option<Timestamp>)>,
}

/// An input idle this long counts as held, so it cannot stall the line.
const HELD_INPUT_AFTER_MICROS: i64 = 1_000_000;

/// Each input's store revision and newest sample.
fn series_inputs(
    cache: &TelemetryCache,
    inputs: &[ComponentId],
) -> Vec<(SeriesRevision, Option<Timestamp>)> {
    inputs
        .iter()
        .map(|id| {
            let newest = cache
                .series(id)
                .and_then(|series| series.last_key_value())
                .map(|(&ts, _)| ts);
            (cache.revision(id), newest)
        })
        .collect()
}

/// The exclusive end before which no input can still change a value: each
/// input's newest sample, or the held horizon for one idle past it.
fn settled_end(
    inputs: &[(SeriesRevision, Option<Timestamp>)],
    range: &Range<Timestamp>,
) -> Timestamp {
    let held = range.end.0.saturating_sub(HELD_INPUT_AFTER_MICROS);
    let end = inputs
        .iter()
        .map(|(_, newest)| match newest {
            Some(ts) if ts.0 >= held => ts.0.saturating_add(1),
            _ => held,
        })
        .min()
        .unwrap_or(range.end.0);
    Timestamp(end.clamp(range.start.0, range.end.0))
}

/// The span to evaluate and append after trimming the lines back to the
/// oldest value an input changed since the cursor; `None` re-evaluates the
/// whole range.
fn series_append_span(
    cache: &TelemetryCache,
    dependencies: &[ComponentId],
    cursor: &SeriesEvalCursor,
    inputs: &[(SeriesRevision, Option<Timestamp>)],
    range: &Range<Timestamp>,
    line_handles: &[Handle<Line>],
    lines: &mut Assets<Line>,
) -> Option<Range<Timestamp>> {
    if range.start < cursor.start
        || range.end < cursor.end
        || inputs.len() != cursor.inputs.len()
        || line_handles.is_empty()
    {
        return None;
    }
    let mut resume = cursor.end;
    for (id, (before_revision, before_newest)) in dependencies.iter().zip(&cursor.inputs) {
        if let Some(from) = cache.changed_since(id, *before_revision) {
            resume = resume.min(from);
        }
        // A sample that arrived late, before the cursor, changes values already drawn.
        let first_new = cache.series(id).and_then(|series| match before_newest {
            Some(newest) => series
                .range((
                    std::ops::Bound::Excluded(*newest),
                    std::ops::Bound::Unbounded,
                ))
                .next(),
            None => series.first_key_value(),
        });
        if let Some((&ts, _)) = first_new {
            resume = resume.min(ts);
        }
    }
    let mut start = cursor.end;
    if resume < cursor.end {
        for handle in line_handles {
            let mut line = lines.get_mut(handle)?;
            if !line.data.truncate_from(resume) {
                return None;
            }
            let kept_end = line.data.latest_sample_timestamp()?;
            start = start.min(Timestamp(kept_end.0.saturating_add(1)));
        }
    }
    Some(start..settled_end(inputs, range).max(start))
}

/// Append an evaluated span to the graph's lines; false when its series no
/// longer match them, so the caller re-evaluates in full.
fn append_evaluated(
    line_handles: &[Handle<Line>],
    evaluated: &EvaluatedSeries,
    range: &Range<Timestamp>,
    earliest: Timestamp,
    lines: &mut Assets<Line>,
) -> bool {
    if evaluated.values.is_empty() {
        return true;
    }
    if evaluated.values.len() != line_handles.len() {
        return false;
    }
    for (handle, values) in line_handles.iter().zip(&evaluated.values) {
        if let Some(mut line) = lines.get_mut(handle) {
            line.data.append_samples(
                earliest,
                evaluated
                    .timestamps
                    .iter()
                    .copied()
                    .zip(values.iter().copied()),
            );
            line.data
                .evict_chunks_outside(crate::ui::plot::data::padded_sync_keep_range(range));
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub fn sync_derived_graphs(
    mut graph_states: Query<(Entity, &mut GraphState)>,
    cache: Res<TelemetryCache>,
    selected_range: Res<SelectedTimeRange>,
    earliest: Res<EarliestTimestamp>,
    recording: Res<IsRecording>,
    mut lines: ResMut<Assets<Line>>,
    mut commands: Commands,
    mut cursors: Local<HashMap<Entity, SeriesEvalCursor>>,
) {
    let range = selected_range.0.clone();
    if range.start >= range.end {
        return;
    }
    let range_key = (range.start.0, range.end.0);
    let generation = cache.generation();
    let max_points =
        (range.end.0.saturating_sub(range.start.0) > 600_000_000).then_some(OVERVIEW_MAX_POINTS);
    cursors.retain(|entity, _| graph_states.contains(*entity));

    for (graph_entity, mut graph_state) in &mut graph_states {
        let Some(derived) = graph_state.derived.as_ref() else {
            cursors.remove(&graph_entity);
            continue;
        };
        if derived.last_generation == generation && derived.last_range == Some(range_key) {
            continue;
        }
        let expr = derived.expr.clone();
        let dependencies = derived.dependencies.clone();
        let path = derived.path.clone();
        let colors = derived.colors.clone();
        let inputs = series_inputs(&cache, &dependencies);
        let append = cursors
            .get(&graph_entity)
            .filter(|cursor| {
                recording.0 && max_points.is_none() && derived.last_range == Some(cursor.range_key)
            })
            .and_then(|cursor| {
                series_append_span(
                    &cache,
                    &dependencies,
                    cursor,
                    &inputs,
                    &range,
                    &derived.lines,
                    &mut lines,
                )
            });
        let eval_range = match &append {
            Some(span) => span.clone(),
            None if recording.0 && max_points.is_none() => {
                range.start..settled_end(&inputs, &range)
            }
            None => range.clone(),
        };
        let evaluated =
            match evaluate_series(&cache, &expr, &dependencies, eval_range.clone(), max_points) {
                Ok(evaluated) => evaluated,
                Err(err) => {
                    warn_once!(?err, "derived graph evaluation failed");
                    let derived = graph_state.derived.as_mut().expect("checked above");
                    derived.last_generation = generation;
                    derived.last_range = Some(range_key);
                    cursors.remove(&graph_entity);
                    continue;
                }
            };
        let cursor = (recording.0 && max_points.is_none()).then_some(SeriesEvalCursor {
            range_key,
            start: range.start,
            end: eval_range.end,
            inputs,
        });
        if append.is_some() {
            let derived = graph_state.derived.as_mut().expect("checked above");
            if append_evaluated(&derived.lines, &evaluated, &range, earliest.0, &mut lines) {
                derived.last_generation = generation;
                derived.last_range = Some(range_key);
                if let Some(cursor) = cursor {
                    cursors.insert(graph_entity, cursor);
                }
            } else {
                cursors.remove(&graph_entity);
            }
            continue;
        }
        match cursor {
            Some(cursor) => cursors.insert(graph_entity, cursor),
            None => cursors.remove(&graph_entity),
        };

        {
            let label = graph_state.label.clone();
            let derived = graph_state.derived.as_mut().expect("checked above");
            while derived.lines.len() < evaluated.values.len() {
                let index = derived.lines.len();
                let line_label = if evaluated.values.len() == 1 {
                    label.clone()
                } else {
                    format!("{label}[{index}]")
                };
                derived.lines.push(lines.add(Line {
                    label: line_label,
                    ..Default::default()
                }));
            }
            for (handle, values) in derived.lines.iter().zip(&evaluated.values) {
                if let Some(mut line) = lines.get_mut(handle) {
                    line.data.rebuild_from_time_value_pairs(
                        earliest.0,
                        &evaluated.timestamps,
                        values,
                    );
                }
            }
            derived.last_generation = generation;
            derived.last_range = Some(range_key);
        }

        let handles = graph_state
            .derived
            .as_ref()
            .expect("checked above")
            .lines
            .iter()
            .take(evaluated.values.len())
            .cloned()
            .collect::<Vec<_>>();
        for (index, handle) in handles.into_iter().enumerate() {
            let color = colors
                .get(index)
                .copied()
                .unwrap_or_else(|| crate::ui::colors::get_color_by_index_all(index));
            let key = (path.clone(), index);
            if let Some((entity, existing_color)) = graph_state.enabled_lines.get_mut(&key) {
                *existing_color = color;
                commands
                    .entity(*entity)
                    .try_insert(LineHandle::Timeseries(handle))
                    .try_insert(LineUniform::new(graph_state.line_width, color.into_bevy()))
                    .try_insert(graph_state.graph_type)
                    .try_insert(LineWidgetWidth(graph_state.widget_width as usize));
            } else {
                let entity = commands
                    .spawn(LineBundle {
                        line: LineHandle::Timeseries(handle),
                        uniform: LineUniform::new(graph_state.line_width, color.into_bevy()),
                        config: LineConfig {
                            render_layers: graph_state.render_layers.clone(),
                        },
                        line_visible_range: graph_state.visible_range.clone(),
                        graph_type: graph_state.graph_type,
                    })
                    .insert(Name::new("derived line"))
                    .insert(LineWidgetWidth(graph_state.widget_width as usize))
                    .insert(ChildOf(graph_entity))
                    .id();
                graph_state.enabled_lines.insert(key, (entity, color));
            }
        }
        let stale = graph_state
            .enabled_lines
            .keys()
            .filter(|(component_path, index)| {
                component_path == &path && *index >= evaluated.values.len()
            })
            .cloned()
            .collect::<Vec<_>>();
        for key in stale {
            if let Some((entity, _)) = graph_state.enabled_lines.remove(&key) {
                commands.entity(entity).despawn();
            }
        }
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn sync_kernel_graphs(
    mut graph_states: Query<(Entity, &mut GraphState)>,
    cache: Res<TelemetryCache>,
    selected_range: Res<SelectedTimeRange>,
    earliest: Res<EarliestTimestamp>,
    mut lines: ResMut<Assets<Line>>,
    mut commands: Commands,
    mut kernels: ResMut<crate::plugins::display_kernel::DisplayKernelCache>,
    connection_addr: Option<Res<impeller_bevy::ConnectionAddr>>,
    initial_kdl: Option<Res<crate::plugins::kdl_document::InitialKdlPath>>,
    recording: Res<IsRecording>,
    mut cursors: Local<HashMap<Entity, SeriesEvalCursor>>,
) {
    use crate::plugins::display_kernel::{KernelStatus, evaluate_kernel_series, kernel_fetch_ctx};

    let range = selected_range.0.clone();
    if range.start >= range.end {
        return;
    }
    let range_key = (range.start.0, range.end.0);
    let generation = cache.generation();
    let max_points =
        (range.end.0.saturating_sub(range.start.0) > 600_000_000).then_some(OVERVIEW_MAX_POINTS);
    let fetch = kernel_fetch_ctx(connection_addr, initial_kdl);
    cursors.retain(|entity, _| graph_states.contains(*entity));

    for (graph_entity, mut graph_state) in &mut graph_states {
        let Some(kernel) = graph_state.kernel.as_ref() else {
            cursors.remove(&graph_entity);
            continue;
        };
        if kernel.last_generation == generation && kernel.last_range == Some(range_key) {
            continue;
        }
        let binding = kernel.binding.clone();
        let path = kernel.path.clone();
        let colors = kernel.colors.clone();
        let compiled = match kernels.poll(&binding, &fetch) {
            KernelStatus::Ready(compiled) => compiled,
            KernelStatus::Loading => continue,
            // Do not stamp last_generation. `poll` retries a fetch miss on
            // its own backoff; stamping skips that until telemetry or the
            // visible range changes.
            KernelStatus::Failed(err) => {
                warn_once!(?err, "display kernel graph failed to load");
                continue;
            }
        };
        let inputs = series_inputs(&cache, &kernel.dependencies);
        let append = cursors
            .get(&graph_entity)
            .filter(|cursor| {
                recording.0 && max_points.is_none() && kernel.last_range == Some(cursor.range_key)
            })
            .and_then(|cursor| {
                series_append_span(
                    &cache,
                    &kernel.dependencies,
                    cursor,
                    &inputs,
                    &range,
                    &kernel.lines,
                    &mut lines,
                )
            });
        let eval_range = match &append {
            Some(span) => span.clone(),
            None if recording.0 && max_points.is_none() => {
                range.start..settled_end(&inputs, &range)
            }
            None => range.clone(),
        };
        let evaluated = match evaluate_kernel_series(
            &cache,
            compiled,
            &binding,
            eval_range.clone(),
            max_points,
        ) {
            Ok(evaluated) => evaluated,
            Err(err) => {
                warn_once!(?err, "display kernel graph evaluation failed");
                // Leave the cursor unset so a later sample can succeed
                // without waiting for a telemetry generation bump.
                cursors.remove(&graph_entity);
                continue;
            }
        };
        let cursor = (recording.0 && max_points.is_none()).then_some(SeriesEvalCursor {
            range_key,
            start: range.start,
            end: eval_range.end,
            inputs,
        });
        if append.is_some() {
            let kernel = graph_state.kernel.as_mut().expect("checked above");
            if append_evaluated(&kernel.lines, &evaluated, &range, earliest.0, &mut lines) {
                kernel.last_generation = generation;
                kernel.last_range = Some(range_key);
                if let Some(cursor) = cursor {
                    cursors.insert(graph_entity, cursor);
                }
            } else {
                cursors.remove(&graph_entity);
            }
            continue;
        }
        match cursor {
            Some(cursor) => cursors.insert(graph_entity, cursor),
            None => cursors.remove(&graph_entity),
        };

        {
            let label = graph_state.label.clone();
            let kernel = graph_state.kernel.as_mut().expect("checked above");
            while kernel.lines.len() < evaluated.values.len() {
                let index = kernel.lines.len();
                let line_label = if evaluated.values.len() == 1 {
                    label.clone()
                } else {
                    format!("{label}[{index}]")
                };
                kernel.lines.push(lines.add(Line {
                    label: line_label,
                    ..Default::default()
                }));
            }
            for (handle, values) in kernel.lines.iter().zip(&evaluated.values) {
                if let Some(mut line) = lines.get_mut(handle) {
                    line.data.rebuild_from_time_value_pairs(
                        earliest.0,
                        &evaluated.timestamps,
                        values,
                    );
                }
            }
            kernel.last_generation = generation;
            kernel.last_range = Some(range_key);
        }

        let handles = graph_state
            .kernel
            .as_ref()
            .expect("checked above")
            .lines
            .iter()
            .take(evaluated.values.len())
            .cloned()
            .collect::<Vec<_>>();
        for (index, handle) in handles.into_iter().enumerate() {
            let color = colors
                .get(index)
                .copied()
                .unwrap_or_else(|| crate::ui::colors::get_color_by_index_all(index));
            let key = (path.clone(), index);
            if let Some((entity, existing_color)) = graph_state.enabled_lines.get_mut(&key) {
                *existing_color = color;
                commands
                    .entity(*entity)
                    .try_insert(LineHandle::Timeseries(handle))
                    .try_insert(LineUniform::new(graph_state.line_width, color.into_bevy()))
                    .try_insert(graph_state.graph_type)
                    .try_insert(LineWidgetWidth(graph_state.widget_width as usize));
            } else {
                let entity = commands
                    .spawn(LineBundle {
                        line: LineHandle::Timeseries(handle),
                        uniform: LineUniform::new(graph_state.line_width, color.into_bevy()),
                        config: LineConfig {
                            render_layers: graph_state.render_layers.clone(),
                        },
                        line_visible_range: graph_state.visible_range.clone(),
                        graph_type: graph_state.graph_type,
                    })
                    .insert(Name::new("kernel line"))
                    .insert(LineWidgetWidth(graph_state.widget_width as usize))
                    .insert(ChildOf(graph_entity))
                    .id();
                graph_state.enabled_lines.insert(key, (entity, color));
            }
        }
        let stale = graph_state
            .enabled_lines
            .keys()
            .filter(|(component_path, index)| {
                component_path == &path && *index >= evaluated.values.len()
            })
            .cloned()
            .collect::<Vec<_>>();
        for key in stale {
            if let Some((entity, _)) = graph_state.enabled_lines.remove(&key) {
                commands.entity(entity).despawn();
            }
        }
    }
}

/// Appending to a derived or kernel line leaves its entity alone, so without this its
/// clip range stays where the last full evaluation left it and new samples are hidden.
pub fn sync_evaluated_line_ranges(
    graph_states: Query<&GraphState>,
    mut line_ranges: Query<&mut LineVisibleRange>,
) {
    for graph_state in &graph_states {
        if graph_state.derived.is_none() && graph_state.kernel.is_none() {
            continue;
        }
        for (line, _) in graph_state.enabled_lines.values() {
            if let Ok(mut range) = line_ranges.get_mut(*line) {
                range.set_if_neq(graph_state.visible_range.clone());
            }
        }
    }
}

/// New locks adopt X from current leader but don't become leader yet.
#[allow(clippy::type_complexity)]
pub fn track_lock_toggles(
    mut sets: ParamSet<(Query<(Entity, &GraphState)>, Query<&mut GraphState>)>,
    mut tracker: ResMut<LockTracker>,
) {
    let mut newly_locked: Vec<Entity> = Vec::new();
    let mut source: Option<(f32, f32, u64)> = None;

    for (e, gs) in sets.p0().iter() {
        let prev = tracker.0.insert(e, gs.locked).unwrap_or(false);
        if gs.locked {
            match source {
                Some((_, _, rev)) if gs.x_rev <= rev => {}
                _ => source = Some((gs.zoom_factor.x, gs.pan_offset.x, gs.x_rev)),
            }
        }
        if !prev && gs.locked {
            newly_locked.push(e);
        }
    }

    let Some((zx, px, rev)) = source else {
        return;
    };

    if newly_locked.is_empty() {
        return;
    }

    let mut p1 = sets.p1();
    for e in newly_locked {
        if let Ok(mut me) = p1.get_mut(e) {
            me.zoom_factor.x = zx;
            me.pan_offset.x = px;
            me.x_rev = rev.saturating_sub(1);
        }
    }
}

/// Propagate X from latest locked graph (last-writer-wins).
#[allow(clippy::type_complexity)]
pub fn sync_locked_graphs(
    mut sets: ParamSet<(
        Query<(Entity, &GraphState)>,
        Query<(Entity, &mut GraphState)>,
    )>,
) {
    let mut source: Option<(Entity, f32, f32, u64)> = None;
    for (e, gs) in sets.p0().iter() {
        if gs.locked {
            match source {
                Some((_, _, _, rev)) if gs.x_rev <= rev => {}
                _ => source = Some((e, gs.zoom_factor.x, gs.pan_offset.x, gs.x_rev)),
            }
        }
    }

    let Some((src_e, zx, px, _)) = source else {
        return;
    };

    for (e, mut gs) in sets.p1().iter_mut() {
        if !gs.locked {
            continue;
        }
        if e == src_e {
            continue;
        }
        gs.zoom_factor.x = zx;
        gs.pan_offset.x = px;
    }
}

pub fn zoom_graph(
    mut query: Query<(Entity, &mut GraphState, &Camera, &RenderTarget)>,
    mut scroll_events: MessageReader<MouseWheel>,
    windows: Query<(Entity, &Window)>,
    primary_window: Query<Entity, With<PrimaryWindow>>,
    key_state: Res<LogicalKeyState>,
    input_owners: Res<UiInputOwners>,
    mut xclock: ResMut<XSyncClock>,
) {
    let scroll_offsets = scroll_offsets_from_events(&mut scroll_events);
    if scroll_offsets.is_empty() {
        return;
    }

    let Ok(primary_entity) = primary_window.single() else {
        return;
    };

    for (entity, mut graph_state, camera, render_target) in query.iter_mut() {
        let Some(window_entity) = window_entity_from_target(render_target, primary_entity) else {
            continue;
        };
        let Some(scroll_offset) = scroll_offsets.get(&window_entity) else {
            continue;
        };
        if !input_owners.permits_graph(window_entity, entity) {
            continue;
        }
        let Ok((_, window)) = windows.get(window_entity) else {
            continue;
        };
        let Some(cursor_pos) = window.physical_cursor_position() else {
            continue;
        };
        let Some(viewport) = &camera.viewport else {
            continue;
        };

        let physical_size = viewport.physical_size.as_vec2();
        let physical_pos = viewport.physical_position.as_vec2();
        let viewport_rect = Rect::from_corners(physical_pos, physical_pos + physical_size);

        if !viewport_rect.contains(cursor_pos) {
            continue;
        }

        let offset_mask = if key_state.pressed(&Key::Control) {
            Vec2::new(1.0, 0.0)
        } else if key_state.pressed(&Key::Shift) {
            Vec2::new(0.0, 1.0)
        } else {
            Vec2::new(1.0, 1.0)
        };

        let old_scale = graph_state.zoom_factor;
        graph_state.zoom_factor *= 1. - *scroll_offset * ZOOM_SENSITIVITY * offset_mask;
        graph_state.zoom_factor = graph_state.zoom_factor.clamp(Vec2::ZERO, Vec2::ONE);

        let cursor_pos = (cursor_pos - viewport.physical_position.as_vec2())
            - viewport.physical_size.as_vec2() / 2.;
        let cursor_normalized_screen_pos = cursor_pos / viewport.physical_size.as_vec2();
        let cursor_normalized_screen_pos = Vec2::new(
            cursor_normalized_screen_pos.x,
            cursor_normalized_screen_pos.y,
        );

        let delta = (old_scale - graph_state.zoom_factor) * cursor_normalized_screen_pos;

        let old_pan = graph_state.pan_offset;
        graph_state.pan_offset -= delta * offset_mask;

        // bump only if locked and X changed
        let x_changed = graph_state.locked
            && (offset_mask.x != 0.0)
            && ((graph_state.zoom_factor.x != old_scale.x)
                || (graph_state.pan_offset.x != old_pan.x));
        if x_changed {
            xclock.0 += 1;
            graph_state.x_rev = xclock.0;
        }
    }
}

#[derive(Component)]
pub struct LastPos(Option<Vec2>);

#[allow(clippy::too_many_arguments)]
pub fn pan_graph(
    mut query: Query<(
        Entity,
        &mut GraphState,
        &Camera,
        &RenderTarget,
        Option<&LastPos>,
    )>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    windows: Query<(Entity, &Window)>,
    primary_window: Query<Entity, With<PrimaryWindow>>,
    key_state: Res<LogicalKeyState>,
    input_owners: Res<UiInputOwners>,
    mut commands: Commands,
    mut xclock: ResMut<XSyncClock>,
) {
    let Ok(primary_entity) = primary_window.single() else {
        return;
    };

    for (entity, mut graph_state, camera, render_target, last_pos) in query.iter_mut() {
        let Some(window_entity) = window_entity_from_target(render_target, primary_entity) else {
            if let Ok(mut e) = commands.get_entity(entity) {
                e.try_insert(LastPos(None));
            }
            continue;
        };
        if !input_owners.permits_graph(window_entity, entity) {
            if let Ok(mut e) = commands.get_entity(entity) {
                e.try_insert(LastPos(None));
            }
            continue;
        }
        let Ok((_, window)) = windows.get(window_entity) else {
            if let Ok(mut e) = commands.get_entity(entity) {
                e.try_insert(LastPos(None));
            }
            continue;
        };
        let Some(cursor_pos) = window.physical_cursor_position() else {
            if let Ok(mut e) = commands.get_entity(entity) {
                e.try_insert(LastPos(None));
            }
            continue;
        };
        let last_pos = last_pos.and_then(|p| p.0);
        let Some(viewport) = &camera.viewport else {
            continue;
        };

        let physical_size = viewport.physical_size.as_vec2();
        let physical_pos = viewport.physical_position.as_vec2();
        let viewport_rect = Rect::from_corners(physical_pos, physical_pos + physical_size);

        if !viewport_rect.contains(cursor_pos) {
            if let Ok(mut e) = commands.get_entity(entity) {
                e.try_insert(LastPos(None));
            }
            continue;
        }

        if mouse_buttons.just_pressed(MouseButton::Left) {
            if let Ok(mut e) = commands.get_entity(entity) {
                e.try_insert(LastPos(Some(cursor_pos)));
            }
            continue;
        }

        if !mouse_buttons.pressed(MouseButton::Left) {
            if let Ok(mut e) = commands.get_entity(entity) {
                e.try_insert(LastPos(None));
            }
            continue;
        }

        let Some(last_pos) = last_pos else {
            continue;
        };

        let delta_device_pixels = cursor_pos - last_pos;

        let offset_mask = if key_state.pressed(&Key::Control) {
            Vec2::new(1.0, 0.0)
        } else if key_state.pressed(&Key::Shift) {
            Vec2::new(0.0, 1.0)
        } else {
            Vec2::new(1.0, 1.0)
        };

        let delta =
            delta_device_pixels / viewport_rect.size() * graph_state.zoom_factor * offset_mask;

        let old_pan = graph_state.pan_offset;
        graph_state.pan_offset += delta;

        // bump only if locked and X changed
        let x_changed =
            graph_state.locked && (offset_mask.x != 0.0) && (graph_state.pan_offset.x != old_pan.x);
        if x_changed {
            xclock.0 += 1;
            graph_state.x_rev = xclock.0;
        }

        if let Ok(mut e) = commands.get_entity(entity) {
            e.try_insert(LastPos(Some(cursor_pos)));
        }
    }
}

pub fn reset_graph(
    mut last_click: Local<Option<Instant>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mut query: Query<(Entity, &mut GraphState, &Camera, &RenderTarget)>,
    windows: Query<(Entity, &Window)>,
    primary_window: Query<Entity, With<PrimaryWindow>>,
    input_owners: Res<UiInputOwners>,
    mut xclock: ResMut<XSyncClock>,
) {
    if mouse_buttons.just_released(MouseButton::Left) {
        *last_click = Some(Instant::now());
    }

    if mouse_buttons.just_pressed(MouseButton::Left)
        && last_click
            .map(|t| t.elapsed() < Duration::from_millis(250))
            .unwrap_or_default()
    {
        let Ok(primary_entity) = primary_window.single() else {
            return;
        };

        for (entity, mut graph_state, camera, render_target) in query.iter_mut() {
            let Some(window_entity) = window_entity_from_target(render_target, primary_entity)
            else {
                continue;
            };
            if !input_owners.permits_graph(window_entity, entity) {
                continue;
            }
            let Ok((_, window)) = windows.get(window_entity) else {
                continue;
            };
            let Some(cursor_pos) = window.physical_cursor_position() else {
                continue;
            };
            let Some(viewport) = &camera.viewport else {
                continue;
            };

            let physical_size = viewport.physical_size.as_vec2();
            let physical_pos = viewport.physical_position.as_vec2();
            let viewport_rect = Rect::from_corners(physical_pos, physical_pos + physical_size);
            if !viewport_rect.contains(cursor_pos) {
                continue;
            }

            let prev_zoom = graph_state.zoom_factor;
            let prev_pan = graph_state.pan_offset;

            graph_state.pan_offset = Vec2::ZERO;
            graph_state.zoom_factor = Vec2::ONE;

            // bump only if locked and X changed
            let x_changed = graph_state.locked
                && ((graph_state.zoom_factor.x != prev_zoom.x)
                    || (graph_state.pan_offset.x != prev_pan.x));
            if x_changed {
                xclock.0 += 1;
                graph_state.x_rev = xclock.0;
            }
        }
    }
}

fn scroll_offsets_from_events(
    scroll_events: &mut MessageReader<MouseWheel>,
) -> HashMap<Entity, f32> {
    let pixels_per_line = SCROLL_PIXELS_PER_LINE;
    let mut offsets: HashMap<Entity, f32> = HashMap::new();
    for ev in scroll_events.read() {
        let delta = match ev.unit {
            MouseScrollUnit::Pixel => ev.y,
            MouseScrollUnit::Line => ev.y * pixels_per_line,
        };
        offsets
            .entry(ev.window)
            .and_modify(|v| *v += delta)
            .or_insert(delta);
    }
    offsets
}

pub trait Vec2Ext {
    fn as_dvec2(&self) -> DVec2;
}

impl Vec2Ext for egui::Vec2 {
    fn as_dvec2(&self) -> DVec2 {
        DVec2::new(self.x as f64, self.y as f64)
    }
}

#[derive(Debug, Clone, Default, Copy)]
pub struct PlotBounds {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

impl PlotBounds {
    pub fn new(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Self {
        Self {
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }

    pub fn rounded(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Self {
        let min_y = sigfig_round(min_y, 2);
        let max_y = sigfig_round(max_y, 2);
        let min_x = sigfig_round(min_x, 2);
        let max_x = sigfig_round(max_x, 2);
        Self::new(min_x, min_y, max_x, max_y)
    }

    pub fn from_lines(
        baseline: &Range<Timestamp>,
        earliest_timestamp: Timestamp,
        min_y: f64,
        max_y: f64,
    ) -> Self {
        let (min_x, max_x) = (
            baseline.start.0.saturating_sub(earliest_timestamp.0) as f64,
            baseline.end.0.saturating_sub(earliest_timestamp.0) as f64,
        );

        // Don't use sigfig_round here - it can round min and max to the same value
        // when they're close together (e.g., 101.02 and 101.20 both round to 110)
        // Instead, use the raw values and let the rendering handle display formatting
        Self::new(min_x, min_y, max_x, max_y)
    }

    pub fn min(&self) -> DVec2 {
        DVec2::new(self.min_x, self.min_y)
    }
    pub fn max(&self) -> DVec2 {
        DVec2::new(self.max_x, self.max_y)
    }
    pub fn width(&self) -> f64 {
        self.max_x - self.min_x
    }
    pub fn height(&self) -> f64 {
        self.max_y - self.min_y
    }
    pub fn size(&self) -> DVec2 {
        DVec2::new(self.width(), self.height())
    }

    pub fn range_x_f32(&self) -> RangeInclusive<f32> {
        (self.min_x as f32)..=(self.max_x as f32)
    }
    pub fn range_y_f32(&self) -> RangeInclusive<f32> {
        (self.min_y as f32)..=(self.max_y as f32)
    }

    pub fn offset_by_norm(self, norm_coord: DVec2) -> Self {
        self.offset(norm_coord * self.size())
    }

    pub fn offset(mut self, offset: DVec2) -> Self {
        self.min_x += offset.x;
        self.max_x += offset.x;
        self.min_y += offset.y;
        self.max_y += offset.y;
        self
    }

    pub fn timestamp_range(&self, earliest_timestamp: Timestamp) -> Range<Timestamp> {
        let min_x = (self.min_x as i64).saturating_add(earliest_timestamp.0);
        let max_x = (self.max_x as i64).saturating_add(earliest_timestamp.0);
        Timestamp(min_x)..Timestamp(max_x)
    }

    pub fn zoom_at(self, zoom_factor: DVec2, anchor: DVec2) -> Self {
        let offset = self.size() * (zoom_factor - DVec2::ONE);
        Self {
            min_x: self.min_x + -offset.x * anchor.x,
            max_x: self.max_x + offset.x * (1.0 - anchor.x),
            min_y: self.min_y + -offset.y * anchor.y,
            max_y: self.max_y + offset.y * (1.0 - anchor.y),
        }
    }

    pub fn zoom(self, zoom_factor: DVec2) -> Self {
        let offset = self.size() * (zoom_factor - DVec2::ONE);
        Self {
            min_x: self.min_x - offset.x / 2.0,
            max_x: self.max_x + offset.x / 2.0,
            min_y: self.min_y - offset.y / 2.0,
            max_y: self.max_y + offset.y / 2.0,
        }
    }

    pub fn normalize(mut self) -> Self {
        if self.min_x >= self.max_x {
            self.min_x = self.max_x.min(self.min_x);
            self.max_x = self.min_x + 1.0;
        }
        if self.min_y >= self.max_y {
            self.min_y = self.max_y.min(self.min_y);
            self.max_y = self.min_y + 1.0;
        }
        self
    }

    pub fn as_projection(&self) -> OrthographicProjection {
        self.as_projection_x_scaled(1.0)
    }

    /// Orthographic projection with plot-x multiplied by `x_scale`.
    ///
    /// Y is unchanged. Wasm timeseries passes [`super::gpu::WASM_TIMESERIES_X_SCALE`]
    /// so the camera is in seconds, matching the vertex buffer.
    pub fn as_projection_x_scaled(&self, x_scale: f64) -> OrthographicProjection {
        let min_x = self.min_x * x_scale;
        let max_x = self.max_x * x_scale;
        let width = max_x - min_x;
        let height = self.height();
        let viewport_origin = DVec2::new(-min_x / width, -self.min_y / height).as_vec2();
        OrthographicProjection {
            near: 0.0,
            far: 1000.0,
            viewport_origin,
            scaling_mode: ScalingMode::Fixed {
                width: width as f32,
                height: height as f32,
            },
            scale: 1.0,
            area: Rect::new(
                min_x as f32,
                self.min_y as f32,
                max_x as f32,
                self.max_y as f32,
            ),
        }
    }

    pub fn screen_pos_to_value(&self, screen_rect: egui::Rect, pos: egui::Pos2) -> DVec2 {
        let offset = pos - screen_rect.min;
        // Flip y because screen y increases downward but plot y increases upward
        let offset = DVec2::new(offset.x as f64, (screen_rect.height() - offset.y) as f64);
        let screen_to_value = self.size() / screen_rect.size().as_dvec2();
        self.min() + offset * screen_to_value
    }

    pub fn value_to_screen_pos(&self, screen_rect: egui::Rect, value: DVec2) -> egui::Pos2 {
        let offset = value - self.min();
        let offset = egui::vec2(offset.x as f32, offset.y as f32);
        let size = self.size();
        let value_to_screen = screen_rect.size() / egui::vec2(size.x as f32, size.y as f32);
        let screen_offset = offset * value_to_screen;
        egui::pos2(
            screen_rect.min.x + screen_offset.x,
            screen_rect.max.y - screen_offset.y,
        )
    }
}

fn sigfig_round(x: f64, mut digits: i32) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    digits -= x.abs().log10().ceil() as i32;
    let y = (10.0f64).powi(digits);
    if x.is_sign_positive() {
        (y * x).ceil() / y
    } else {
        (y * x).floor() / y
    }
}

pub fn pretty_round(num: f64) -> f64 {
    let mut multiplier = 1.0;
    let mut n = num;
    // Handle negative numbers.
    let is_negative = n < 0.0;
    n = n.abs();
    // Find the appropriate multiplier for the decimal places.
    while n < 1.0 {
        n *= 10.0;
        multiplier *= 10.0;
    }
    // Round to nearest 5.
    let rounded = (n * 2.0).round() / 2.0;
    let result = rounded / multiplier;
    if is_negative { -result } else { result }
}

pub fn graph_touch(
    mut query: Query<(Entity, &mut GraphState, &Camera, &RenderTarget)>,
    primary_window: Query<(Entity, &Window), With<PrimaryWindow>>,
    touch_tracker: Res<TouchTracker>,
    input_owners: Res<UiInputOwners>,
) {
    let Ok((primary_entity, window)) = primary_window.single() else {
        return;
    };
    let touch_gestures = touch_tracker.get_touch_gestures();

    let midpoint = match touch_gestures {
        TouchGestures::OneFinger(one_finger) => one_finger.midpoint,
        TouchGestures::TwoFinger(two_finger) => two_finger.midpoint,
        _ => return,
    };
    let midpoint_pos = egui::pos2(midpoint.x, midpoint.y);

    for (entity, mut graph_state, cam, render_target) in query.iter_mut() {
        let Some(window_entity) = window_entity_from_target(render_target, primary_entity) else {
            continue;
        };
        if !input_owners.permits_graph_at(window_entity, entity, midpoint_pos) {
            continue;
        }
        let Some(viewport_rect) = cam.logical_viewport_rect() else {
            continue;
        };
        let Some(viewport) = &cam.viewport else {
            continue;
        };

        if !viewport_rect.contains(midpoint) {
            continue;
        }
        let area = (viewport_rect.height() * viewport_rect.width()).sqrt();

        match touch_gestures {
            // pan
            TouchGestures::OneFinger(gesture) => {
                let delta_device_pixels = gesture.motion;
                let delta = delta_device_pixels / viewport_rect.size() * graph_state.zoom_factor;
                graph_state.pan_offset += delta;
            }
            // pinch zoom
            TouchGestures::TwoFinger(gesture) => {
                let cursor_pos = midpoint * window.scale_factor();
                let scroll_offset = gesture.pinch / area * window.scale_factor();
                let old_scale = graph_state.zoom_factor;
                graph_state.zoom_factor *= 1. - scroll_offset;
                graph_state.zoom_factor = graph_state.zoom_factor.clamp(Vec2::ZERO, Vec2::ONE);

                let cursor_pos = (cursor_pos - viewport.physical_position.as_vec2())
                    - viewport.physical_size.as_vec2() / 2.;
                let cursor_normalized_screen_pos = cursor_pos / viewport.physical_size.as_vec2();
                let cursor_normalized_screen_pos = Vec2::new(
                    cursor_normalized_screen_pos.x,
                    cursor_normalized_screen_pos.y,
                );

                let delta = (old_scale - graph_state.zoom_factor) * cursor_normalized_screen_pos;
                graph_state.pan_offset -= delta;
            }
            TouchGestures::None => {}
        }
    }
}

#[cfg(test)]
mod short_window_y_tests {
    use super::{
        LineVisibleRange, despawn_stale_enabled_lines, has_timeseries_selection,
        should_update_short_window_y, sync_evaluated_line_ranges,
    };
    use crate::{
        plugins::render_layer_alloc::RenderLayerAllocator,
        ui::plot::{DerivedGraph, GraphBundle, KernelGraph},
    };
    use bevy::{ecs::system::SystemState, prelude::*};
    use impeller::types::Timestamp;
    use impeller_bevy::ComponentPath;
    use impeller_wkt::DisplayKernelBinding;
    use std::collections::BTreeMap;

    #[test]
    fn derived_graph_counts_as_a_timeseries_selection() {
        let mut allocator = RenderLayerAllocator::default();
        let mut graph_state =
            GraphBundle::try_new(&mut allocator, BTreeMap::new(), "sqrt".to_string())
                .expect("render layer")
                .graph_state;
        assert!(!has_timeseries_selection(&graph_state));

        graph_state.derived = Some(DerivedGraph {
            source: "sample.value.sqrt()".to_string(),
            expr: eql::Expr::FloatLiteral(0.0),
            dependencies: Vec::new(),
            lines: Vec::new(),
            colors: Vec::new(),
            path: ComponentPath::from_name("derived.sqrt"),
            last_generation: 0,
            last_range: None,
        });
        assert!(has_timeseries_selection(&graph_state));
    }

    #[test]
    fn derived_line_clip_range_follows_the_graph_between_evaluations() {
        let mut allocator = RenderLayerAllocator::default();
        let mut graph_state =
            GraphBundle::try_new(&mut allocator, BTreeMap::new(), "speed".to_string())
                .expect("render layer")
                .graph_state;
        let path = ComponentPath::from_name("derived.speed");
        graph_state.derived = Some(DerivedGraph {
            source: "drone.world_vel.norm()".to_string(),
            expr: eql::Expr::FloatLiteral(0.0),
            dependencies: Vec::new(),
            lines: Vec::new(),
            colors: Vec::new(),
            path: path.clone(),
            last_generation: 0,
            last_range: None,
        });
        let mut world = World::new();
        let at_connect = LineVisibleRange(Timestamp(0)..Timestamp(10));
        let line = world.spawn(at_connect).id();
        graph_state
            .enabled_lines
            .insert((path, 0), (line, bevy_egui::egui::Color32::WHITE));
        let now = LineVisibleRange(Timestamp(0)..Timestamp(20));
        graph_state.visible_range = now.clone();
        world.spawn(graph_state);

        world
            .run_system_cached(sync_evaluated_line_ranges)
            .expect("system runs");

        assert_eq!(world.get::<LineVisibleRange>(line), Some(&now));
    }

    #[test]
    fn kernel_graph_lines_survive_eql_retain() {
        let mut allocator = RenderLayerAllocator::default();
        let mut graph_state =
            GraphBundle::try_new(&mut allocator, BTreeMap::new(), "chol".to_string())
                .expect("render layer")
                .graph_state;
        let path = ComponentPath::from_name("kernel.chol");
        graph_state.kernel = Some(KernelGraph {
            binding: DisplayKernelBinding {
                hash: "abc".into(),
                asset: "schematics/kernels/abc".into(),
                inputs: Vec::new(),
            },
            dependencies: Vec::new(),
            lines: vec![bevy::asset::Handle::default(); 2],
            colors: Vec::new(),
            path: path.clone(),
            last_generation: 0,
            last_range: None,
        });
        let mut world = World::new();
        let line_0 = world.spawn_empty().id();
        let line_1 = world.spawn_empty().id();
        let stale_line = world.spawn_empty().id();
        graph_state
            .enabled_lines
            .insert((path.clone(), 0), (line_0, bevy_egui::egui::Color32::WHITE));
        graph_state
            .enabled_lines
            .insert((path.clone(), 1), (line_1, bevy_egui::egui::Color32::WHITE));
        graph_state.enabled_lines.insert(
            (path.clone(), 2),
            (stale_line, bevy_egui::egui::Color32::WHITE),
        );

        let mut system_state: SystemState<Commands> = SystemState::new(&mut world);
        let mut commands = system_state.get_mut(&mut world).expect("commands");
        despawn_stale_enabled_lines(&mut graph_state, &mut commands);
        system_state.apply(&mut world);

        assert_eq!(graph_state.enabled_lines.len(), 2);
        assert!(graph_state.enabled_lines.contains_key(&(path.clone(), 0)));
        assert!(graph_state.enabled_lines.contains_key(&(path.clone(), 1)));
        assert!(!graph_state.enabled_lines.contains_key(&(path, 2)));
        assert!(world.get_entity(line_0).is_ok());
        assert!(world.get_entity(line_1).is_ok());
        assert!(world.get_entity(stale_line).is_err());
    }

    #[test]
    fn short_y_hysteresis_ignores_small_drift() {
        let current = 0.0..10.0;
        assert!(!should_update_short_window_y(&current, 0.2, 9.8));
    }

    #[test]
    fn short_y_hysteresis_expands_on_outlier() {
        let current = 0.0..10.0;
        assert!(should_update_short_window_y(&current, -1.0, 10.0));
        assert!(should_update_short_window_y(&current, 0.0, 12.0));
    }

    #[test]
    fn short_y_hysteresis_shrinks_when_much_smaller() {
        let current = 0.0..10.0;
        assert!(should_update_short_window_y(&current, 4.0, 6.0));
    }

    #[test]
    fn auto_y_bounds_throttles_live_full_range_growth_but_refreshes_seeks_and_presets() {
        use super::auto_y_bounds_needs_immediate_refresh;
        use crate::{Offset, TimeRangeBehavior};
        use impeller::types::Timestamp;
        use std::time::Duration;

        let full = TimeRangeBehavior::default();
        let last_1m = TimeRangeBehavior::last(Duration::from_secs(60));
        let fixed = TimeRangeBehavior {
            start: Offset::Fixed(Timestamp(5_000_000)),
            end: Offset::Fixed(Timestamp(45_000_000)),
        };

        let r0 = Timestamp(0)..Timestamp(40_000_000);
        let r1 = Timestamp(0)..Timestamp(40_016_000);
        // First pass always runs immediately.
        assert!(auto_y_bounds_needs_immediate_refresh(
            None, &r0, full, true, false
        ));
        let prev = (r0.clone(), full);

        // Live FULL RANGE growing only at its tip stays throttled.
        assert!(!auto_y_bounds_needs_immediate_refresh(
            Some(&prev),
            &r1,
            full,
            true,
            false
        ));
        // Unchanged range stays throttled.
        assert!(!auto_y_bounds_needs_immediate_refresh(
            Some(&prev),
            &r0,
            full,
            true,
            false
        ));
        // Preset switch (FULL -> LAST_1M) refreshes immediately.
        assert!(auto_y_bounds_needs_immediate_refresh(
            Some(&prev),
            &r0,
            last_1m,
            true,
            false
        ));
        // Manual zoom/fixed range refreshes immediately.
        assert!(auto_y_bounds_needs_immediate_refresh(
            Some(&prev),
            &(Timestamp(5_000_000)..Timestamp(45_000_000)),
            fixed,
            true,
            false
        ));
        // Closed recording change refreshes immediately.
        assert!(auto_y_bounds_needs_immediate_refresh(
            Some(&prev),
            &r1,
            full,
            false,
            false
        ));
        // Long trailing window: smooth forward slide stays throttled while playing,
        // but scrubbing while paused or seeking backward refreshes immediately.
        let prev_1m = (Timestamp(10_000_000)..Timestamp(70_000_000), last_1m);
        let slid_1m = Timestamp(10_016_000)..Timestamp(70_016_000);
        assert!(!auto_y_bounds_needs_immediate_refresh(
            Some(&prev_1m),
            &slid_1m,
            last_1m,
            true,
            false
        ));
        assert!(auto_y_bounds_needs_immediate_refresh(
            Some(&prev_1m),
            &slid_1m,
            last_1m,
            true,
            true
        ));
        let rewound_1m = Timestamp(5_000_000)..Timestamp(65_000_000);
        assert!(auto_y_bounds_needs_immediate_refresh(
            Some(&prev_1m),
            &rewound_1m,
            last_1m,
            true,
            false
        ));
    }
}

#[cfg(test)]
mod series_append_tests {
    use super::{SeriesEvalCursor, series_append_span, series_inputs, settled_end};
    use crate::ui::plot::{CHUNK_LEN, Line, data::LineTree};
    use bevy::asset::Assets;
    use impeller::types::{ComponentId, Timestamp};
    use impeller_bevy::TelemetryCache;
    use impeller_wkt::ComponentValue;

    fn live(cache: &mut TelemetryCache, id: ComponentId, ts: i64) {
        cache.insert_live(
            id,
            Timestamp(ts),
            ComponentValue::F64(nox::array![ts as f64].to_dyn()),
        );
    }

    #[test]
    fn series_append_span_resumes_from_a_late_input_sample() {
        let id = ComponentId::new("test.input");
        let dependencies = [id];
        let n = 2 * CHUNK_LEN as i64;
        let mut cache = TelemetryCache::default();
        let timestamps: Vec<Timestamp> = (0..n).map(|i| Timestamp(i * 10)).collect();
        for ts in &timestamps {
            live(&mut cache, id, ts.0);
        }
        let mut data = LineTree::default();
        let values: Vec<f32> = timestamps.iter().map(|ts| ts.0 as f32).collect();
        data.rebuild_from_time_value_pairs(Timestamp(0), &timestamps, &values);
        let mut lines = Assets::<Line>::default();
        let handles = vec![lines.add(Line {
            data,
            ..Default::default()
        })];
        let range = Timestamp(0)..Timestamp((n + 10) * 10);
        let inputs = series_inputs(&cache, &dependencies);
        let cursor = SeriesEvalCursor {
            range_key: (range.start.0, range.end.0),
            start: range.start,
            end: settled_end(&inputs, &range),
            inputs,
        };

        live(&mut cache, id, n * 10);
        let inputs = series_inputs(&cache, &dependencies);
        let span = series_append_span(
            &cache,
            &dependencies,
            &cursor,
            &inputs,
            &range,
            &handles,
            &mut lines,
        );
        assert_eq!(span, Some(cursor.end..Timestamp(n * 10 + 1)));
        assert_eq!(
            lines.get(&handles[0]).unwrap().data.total_points(),
            n as usize
        );

        let late = (n - 3) * 10 + 5;
        live(&mut cache, id, late);
        let inputs = series_inputs(&cache, &dependencies);
        let span = series_append_span(
            &cache,
            &dependencies,
            &cursor,
            &inputs,
            &range,
            &handles,
            &mut lines,
        );
        let kept_end = (CHUNK_LEN as i64 - 1) * 10 + 1;
        assert_eq!(span, Some(Timestamp(kept_end)..Timestamp(n * 10 + 1)));
        assert_eq!(
            lines.get(&handles[0]).unwrap().data.total_points(),
            CHUNK_LEN
        );
    }
}
