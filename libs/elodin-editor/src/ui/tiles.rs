use bevy::camera::visibility::RenderLayers;
use bevy::camera::{Exposure, Hdr, PhysicalCameraParameters};
use bevy::{
    core_pipeline::tonemapping::Tonemapping,
    ecs::system::{SystemParam, SystemState},
    input::keyboard::Key,
    picking::prelude::MeshPickingCamera,
    post_process::bloom::Bloom,
    prelude::*,
    window::{Monitor, PrimaryWindow, Window, WindowPosition},
};
#[cfg(not(all(feature = "wasm-cut", target_family = "wasm")))]
use bevy_ai_skybox::prelude::PrimarySkybox;
use bevy_editor_cam::{
    controller::{component::Sensitivity, zoom::ZoomLimits},
    prelude::{EditorCam, OrbitConstraint},
};
use bevy_egui::{
    EguiContexts, EguiTextureHandle,
    egui::{self, Color32, CornerRadius, Frame, Id, RichText, Stroke, Ui, Visuals, vec2},
};
use bevy_geo_frames::prelude::*;
use egui::UiBuilder;
use egui::response::Flags;
use egui_material_icons::{icon_button, icons::*};
use egui_tiles::{Container, Tile, TileId, Tiles};
use impeller_wkt::{BloomConfig, BloomPreset, FrustumUpMarker, Graph, Viewport, WindowRect};
use smallvec::{SmallVec, smallvec};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::{
    fmt::Write as _,
    path::PathBuf,
    sync::atomic::{AtomicU32, Ordering},
};
use winit::{
    dpi::{PhysicalPosition, PhysicalSize},
    monitor::MonitorHandle,
    window::Window as WinitWindow,
};

use super::{
    PaneName, SelectedObject, ViewportRect, WindowUiState,
    actions::{ActionTile, ActionTileWidget},
    button::{EImageButton, ETileButton},
    colors::{self, EColor, get_scheme, with_opacity},
    command_palette::{CommandPaletteState, palette_items},
    data_overview::{DataOverviewPane, DataOverviewWidget},
    gauges::{
        EqlBinding, GEO_POSITION_DEFAULT_NAME, GaugePane, GeoPositionGaugeWidget,
        HORIZON_DEFAULT_NAME, HorizonGaugeWidget, ORIENTATION_DEFAULT_NAME, OrientationGaugeWidget,
    },
    hierarchy::{Hierarchy, HierarchyContent},
    images,
    input_owner::{PointerOwner, PointerOwnerPriority, UiBlocker, UiInputOwners},
    inspector::{InspectorContent, InspectorIcons},
    monitor::{MonitorPane, MonitorWidget},
    plot::{GraphBundle, GraphState, PlotWidget},
    query_plot::QueryPlotData,
    query_table::{QueryTableData, QueryTablePane, QueryTableWidget},
    schematic::{MonitorsRoot, graph_label, viewport_label},
    video_stream::{IsTileVisible, VideoDecoderHandle, VideoFrameCache, VideoStreamWidgetArgs},
    widgets::{RootWidgetSystem, WidgetSystem, WidgetSystemExt},
};
use crate::{
    EqlContext, GridHandle, MainCamera,
    object_3d::{ELLIPSOID_RENDER_LAYER, EditableEQL},
    plugins::{
        LogicalKeyState,
        gizmos::GIZMO_RENDER_LAYER,
        render_layer_alloc::{
            CINEMATIC_EARTH_RENDER_LAYER, GRID_RENDER_LAYERS, REGULAR_SKY_RENDER_LAYER,
            RenderLayerAllocator, RenderLayerLease, THRUSTER_PARTICLES_RENDER_LAYER,
            grid_render_layer, view_cube_render_layer,
        },
        scene_environment::CinematicViewport,
        view_cube::{
            CoordinateSystem, NeedsInitialSnap, ViewCubeConfig, ViewCubeTargetCamera,
            spawn::spawn_view_cube_overlay,
        },
    },
    sensor_camera::SensorCameraConfigs,
    ui::colors::ColorExt,
    ui::up_marker::paint_up_marker,
};

pub(crate) mod sidebar;

use crate::plugins::frustum_common::frustum_up_marker_color;
use crate::ui::widgets::SystemStateExt;
use sidebar::tab_add_visible;

pub(crate) const DEFAULT_VIEWPORT_NEAR: f32 = 0.05;
pub(crate) const DEFAULT_VIEWPORT_FAR: f32 = 5.0;
/// Finite only because Bevy's CPU frustum representation cannot use infinity.
pub(crate) const VIEWPORT_PROJECTION_FAR: f32 = 1.0e16;

fn default_viewport_perspective() -> PerspectiveProjection {
    PerspectiveProjection {
        near: DEFAULT_VIEWPORT_NEAR,
        far: VIEWPORT_PROJECTION_FAR,
        near_clip_plane: crate::plugins::frustum_common::near_clip_plane(DEFAULT_VIEWPORT_NEAR),
        ..PerspectiveProjection::default()
    }
}

fn set_perspective_near(perspective: &mut PerspectiveProjection, near: f32) {
    perspective.near = near;
    perspective.near_clip_plane = crate::plugins::frustum_common::near_clip_plane(near);
}

pub(crate) fn cinematic_bloom_config() -> BloomConfig {
    BloomConfig {
        preset: BloomPreset::OldSchool,
        intensity: Some(0.365),
        threshold: Some(0.6),
        threshold_softness: Some(0.2),
    }
}

pub(crate) const CINEMATIC_DEFAULT_EV100: f32 = 13.5;

pub(crate) fn bloom_from_config(config: Option<&BloomConfig>, cinematic: bool) -> Bloom {
    let Some(config) = config else {
        // Cinematic defaults keep faint stars crisp.
        return if cinematic {
            bloom_from_config(Some(&cinematic_bloom_config()), true)
        } else {
            Bloom::default()
        };
    };
    let mut bloom = match config.preset {
        BloomPreset::Natural => Bloom::NATURAL,
        BloomPreset::OldSchool => Bloom::OLD_SCHOOL,
    };
    if let Some(intensity) = config.intensity {
        bloom.intensity = intensity;
    }
    if let Some(threshold) = config.threshold {
        bloom.prefilter.threshold = threshold;
    }
    if let Some(threshold_softness) = config.threshold_softness {
        bloom.prefilter.threshold_softness = threshold_softness;
    }
    bloom
}

pub(crate) fn plugin(app: &mut App) {
    app.register_type::<WindowId>()
        .add_message::<WindowRelayout>()
        .add_systems(Update, sync_viewport_grid_lod)
        .add_systems(Startup, setup_primary_window_state);
    // Must run after the BigSpace root exists; otherwise grids stay parentless
    // and shimmer from float-origin precision loss.
    app.add_systems(
        Startup,
        spawn_viewport_grids.after(crate::spatial::setup_floating_origin),
    );
}

fn spawn_viewport_grids(
    mut commands: Commands,
    // Optional so headless/test apps without the spatial plugin don't panic;
    // grids simply stay parentless there. In the editor the root always exists
    // because this runs after `setup_floating_origin`.
    root: Option<Res<crate::spatial::BigSpaceRootEntity>>,
) {
    for (frame, layer) in GRID_RENDER_LAYERS {
        let mut entity = commands.spawn((
            bevy::dev_tools::infinite_grid::InfiniteGrid,
            viewport_grid_settings(frame, 10.0, DEFAULT_VIEWPORT_FAR),
            Visibility::Visible,
            RenderLayers::layer(layer),
            crate::spatial::GridCell::default(),
            Name::new(format!("infinite grid {frame:?}")),
            bevy_geo_frames::GeoPosition(frame, bevy::math::DVec3::ZERO),
            bevy_geo_frames::GeoRotation::absolute(
                frame,
                bevy::math::DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2),
            ),
        ));
        crate::spatial::parent_under_big_space(&mut entity, root.as_deref());
    }
}

fn viewport_grid_style(
    _frame: bevy_geo_frames::GeoFrame,
) -> bevy::dev_tools::infinite_grid::InfiniteGridSettings {
    bevy::dev_tools::infinite_grid::InfiniteGridSettings {
        minor_line_color: Color::srgba(1.0, 1.0, 1.0, 0.02),
        major_line_color: Color::srgba(1.0, 1.0, 1.0, 0.05),
        x_axis_color: crate::ui::colors::bevy::RED,
        z_axis_color: crate::ui::colors::bevy::GREEN,
        ..Default::default()
    }
}

/// Cell size (~10 cells from camera to subject) quantized to a power of 10 so
/// lines don't crawl while orbiting. Bevy `scale` is inverse spacing.
pub(crate) fn grid_lod(distance: f32, far: f32) -> (f32, f32) {
    let dist = if distance.is_finite() && distance > 0.0 {
        distance
    } else {
        1.0
    }
    .max(1.0e-3);
    let cell = 10f32
        .powf((dist / 10.0).log10().round())
        .clamp(1.0e-12, 1.0e12);
    let scale = 1.0 / cell;
    let fadeout = (dist * 20.0).max(far.max(0.0)).max(cell * 50.0);
    (scale, fadeout)
}

fn viewport_grid_settings(
    frame: bevy_geo_frames::GeoFrame,
    distance: f32,
    far: f32,
) -> bevy::dev_tools::infinite_grid::InfiniteGridSettings {
    let mut settings = viewport_grid_style(frame);
    let (scale, fadeout_distance) = grid_lod(distance, far);
    settings.scale = scale;
    settings.fadeout_distance = fadeout_distance;
    settings
}

type ViewportGridLodQuery<'w> = (
    Entity,
    &'w EditorCam,
    Option<&'w ViewportConfig>,
    Option<&'w crate::ui::inspector::viewport::Viewport>,
    Option<&'w mut bevy::dev_tools::infinite_grid::InfiniteGridSettings>,
);

fn sync_viewport_grid_lod(
    mut cameras: Query<ViewportGridLodQuery<'_>, With<MainCamera>>,
    mut commands: Commands,
) {
    for (entity, editor_cam, config, viewport, settings) in &mut cameras {
        let near = config
            .and_then(|config| config.configured_near)
            .unwrap_or(DEFAULT_VIEWPORT_NEAR);
        let far = crate::plugins::frustum_common::presentation_far(
            near,
            config.and_then(|config| config.configured_far),
        );
        let distance = (editor_cam.last_anchor_depth.abs() as f32).max(DEFAULT_VIEWPORT_NEAR);
        let frame = viewport
            .and_then(|viewport| viewport.frame)
            .unwrap_or(GeoFrame::ENU);
        let next = viewport_grid_settings(frame, distance, far);
        if let Some(mut settings) = settings {
            if (settings.scale - next.scale).abs() > f32::EPSILON
                || (settings.fadeout_distance - next.fadeout_distance).abs() > 1.0e-3
            {
                *settings = next;
            }
        } else {
            commands.entity(entity).insert(next);
        }
    }
}

fn setup_primary_window_state(
    primary_window: Query<Entity, With<PrimaryWindow>>,
    mut commands: Commands,
) {
    let Some(id) = primary_window.iter().next() else {
        warn!("No primary window to setup");
        return;
    };
    // TODO: Set the descriptor path once it is known.
    let descriptor = WindowDescriptor::default();
    let state = WindowState {
        descriptor,
        graph_entities: vec![],
        tile_state: TileState::new(egui::Id::new("main_tab_tree")),
        ui_state: WindowUiState::default(),
    };
    commands.entity(id).insert((state, WindowId(0)));
}

#[derive(Component)]
pub struct ViewportConfig {
    pub aspect: Option<f32>,
    /// Frustum near distance; also pins the runtime camera near clip when set.
    pub configured_near: Option<f32>,
    /// Frustum far distance; never limits rendering or camera zoom.
    pub configured_far: Option<f32>,
    pub show_arrows: bool,
    pub create_frustum: bool,
    pub show_frustums: bool,
    /// Compute frustum∩ellipsoid volume, create FrustumCoverage component, display in viewport (no 3D mesh).
    pub show_coverage_in_viewport: bool,
    /// Display 2D projection of frustum∩ellipsoid on far plane.
    pub show_projection_2d: bool,
    pub frustums_color: impeller_wkt::Color,
    /// Color for this viewport's source frustum 2D projection in target viewports.
    pub projection_color: impeller_wkt::Color,
    pub frustums_thickness: f32,
    /// Marks the image-up direction on this viewport's frustum.
    pub frustums_up_marker: FrustumUpMarker,
    /// Repeats the up marker along the top of this viewport's own pane.
    pub frustums_up_marker_overlay: bool,
    pub cinematic: bool,
    /// Authored bloom; `None` keeps house defaults.
    pub bloom: Option<BloomConfig>,
}

#[derive(Clone)]
pub struct TileIcons {
    pub add: egui::TextureId,
    pub close: egui::TextureId,
    pub scrub: egui::TextureId,
    pub tile_3d_viewer: egui::TextureId,
    pub tile_graph: egui::TextureId,
    pub subtract: egui::TextureId,
    pub setting: egui::TextureId,
    pub search: egui::TextureId,
    pub chart: egui::TextureId,
    pub chevron: egui::TextureId,
    pub plot: egui::TextureId,
    pub viewport: egui::TextureId,
    pub container: egui::TextureId,
    pub entity: egui::TextureId,
}

#[derive(Clone)]
pub struct TileState {
    pub tree: egui_tiles::Tree<Pane>,
    pub tree_actions: SmallVec<[TreeAction; 4]>,
    pub graphs: HashMap<TileId, Entity>,
    pub container_titles: HashMap<TileId, String>,
    tree_id: Id,
}

#[derive(Clone, Debug, Default)]
pub struct WindowDescriptor {
    pub path: Option<PathBuf>,
    pub title: Option<String>,
    pub screen: Option<usize>,
    pub mode: Option<String>,
    pub screen_rect: Option<WindowRect>,
    pub inline_content: Option<impeller_wkt::Schematic>,
}

impl WindowDescriptor {
    pub fn wants_explicit_layout(&self) -> bool {
        self.screen.is_some() || self.screen_rect.is_some()
    }
}

/// Events dealing with window layout
#[derive(Message, Clone, Debug, PartialEq, Eq)]
pub enum WindowRelayout {
    /// Move window to given screen.
    Screen { window: Entity, screen: usize },
    /// Set window to given rect.
    Rect { window: Entity, rect: WindowRect },
    /// Update all window descriptors.
    UpdateDescriptors,
}

/// The primary window is 0; all other windows are secondary windows.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Hash, Reflect)]
pub struct WindowId(pub u32);

impl WindowId {
    /// Returns true if this is the primary window.
    pub fn is_primary(&self) -> bool {
        self.0 == 0
    }
}

impl Default for WindowId {
    /// Return a new `WindowId` that's auto-incremented starting from 1.
    fn default() -> Self {
        static NEXT_ID: AtomicU32 = AtomicU32::new(1);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        WindowId(id)
    }
}

#[derive(Component, Clone)]
pub struct WindowState {
    pub descriptor: WindowDescriptor,
    pub graph_entities: Vec<Entity>,
    pub tile_state: TileState,
    pub ui_state: WindowUiState,
}

impl WindowState {
    pub fn update_descriptor_from_window(
        &mut self,
        window: &Window,
        screens: &Query<(Entity, &Monitor)>,
    ) {
        let position = match window.position {
            WindowPosition::At(pos) => pos,
            WindowPosition::Centered(_) | WindowPosition::Automatic => IVec2::ZERO,
        };
        let size = window.resolution.physical_size();
        let center = IVec2::new(
            position.x + size.x as i32 / 2,
            position.y + size.y as i32 / 2,
        );

        let mut best: Option<(usize, i32)> = None;
        let mut best_bounds: Option<(IVec2, UVec2)> = None;
        for (index, (_, screen)) in screens.iter().enumerate() {
            let min = screen.physical_position;
            let size = screen.physical_size();
            let max = IVec2::new(min.x + size.x as i32, min.y + size.y as i32);
            if center.x >= min.x && center.x < max.x && center.y >= min.y && center.y < max.y {
                let distance = (center.x - min.x).abs() + (center.y - min.y).abs();
                if best.map(|(_, d)| distance < d).unwrap_or(true) {
                    best = Some((index, distance));
                    best_bounds = Some((min, size));
                }
            }
        }

        if let Some((index, _)) = best {
            self.descriptor.screen = Some(index);
            if let Some((screen_pos, screen_size)) = best_bounds
                && position_is_reliable_linux(position, (screen_pos.x, screen_pos.y))
                && let Some(rect) = rect_from_bounds(
                    (position.x, position.y),
                    (size.x, size.y),
                    (screen_pos.x, screen_pos.y),
                    (screen_size.x, screen_size.y),
                )
            {
                self.descriptor.screen_rect = Some(rect);
            }
        }
    }

    pub fn update_descriptor_from_winit_window(
        &mut self,
        window: &WinitWindow,
        screens: &[MonitorHandle],
    ) -> bool {
        let current_monitor = window.current_monitor();
        let outer_position = window.outer_position().ok();
        let outer_size = window.outer_size();
        let mut updated = false;

        let screen_index = current_monitor
            .as_ref()
            .and_then(|current| screens.iter().position(|screen| screen == current))
            .or_else(|| {
                outer_position
                    .as_ref()
                    .and_then(|position| screen_index_from_bounds(*position, outer_size, screens))
            });

        if let Some(index) = screen_index {
            self.descriptor.screen = Some(index);
            updated = true;
        }

        #[cfg(target_os = "macos")]
        {
            if let (Some(position), Some(screen_handle)) = (
                outer_position,
                screen_index
                    .and_then(|idx| screens.get(idx).cloned())
                    .or_else(|| current_monitor.clone()),
            ) {
                let scale = screen_handle.scale_factor().max(0.0001);
                let screen_pos = screen_handle.position();
                let screen_size = screen_handle.size();

                // Convert window bounds to logical space to stay consistent with placement.
                let window_pos_logical = (
                    (position.x as f64 / scale).round() as i32,
                    (position.y as f64 / scale).round() as i32,
                );
                let window_size_logical = (
                    (outer_size.width as f64 / scale).round() as u32,
                    (outer_size.height as f64 / scale).round() as u32,
                );
                let screen_pos_logical = (screen_pos.x, screen_pos.y);
                let screen_size_logical = (
                    (screen_size.width as f64 / scale).round() as u32,
                    (screen_size.height as f64 / scale).round() as u32,
                );

                if let Some(rect) = rect_from_bounds(
                    window_pos_logical,
                    window_size_logical,
                    screen_pos_logical,
                    screen_size_logical,
                ) {
                    self.descriptor.screen_rect = Some(rect);
                    updated = true;
                }
            }
            return updated;
        }

        #[cfg(not(target_os = "macos"))]
        {
            if let (Some(position), Some(screen_handle)) = (
                outer_position,
                screen_index
                    .and_then(|idx| screens.get(idx).cloned())
                    .or_else(|| current_monitor.clone()),
            ) {
                let screen_pos = screen_handle.position();
                if position_is_reliable_linux(
                    IVec2::new(position.x, position.y),
                    (screen_pos.x, screen_pos.y),
                ) && let Some(rect) = rect_from_bounds(
                    (position.x, position.y),
                    (outer_size.width, outer_size.height),
                    (screen_pos.x, screen_pos.y),
                    (screen_handle.size().width, screen_handle.size().height),
                ) {
                    self.descriptor.screen_rect = Some(rect);
                    updated = true;
                }
            }
            return updated;
        }

        #[allow(unreachable_code)]
        {
            updated
        }
    }
}

pub fn set_mode_all(mode: &str, windows_state: &mut Query<&mut WindowState>) {
    for mut state in windows_state.iter_mut() {
        state.descriptor.mode = Some(mode.to_string());
    }
}

pub(crate) fn screen_index_from_bounds(
    position: PhysicalPosition<i32>,
    size: PhysicalSize<u32>,
    screens: &[MonitorHandle],
) -> Option<usize> {
    let center_x = position.x + size.width as i32 / 2;
    let center_y = position.y + size.height as i32 / 2;

    screens
        .iter()
        .enumerate()
        .filter_map(|(index, screen)| {
            let screen_pos = screen.position();
            let screen_size = screen.size();
            let min_x = screen_pos.x;
            let max_x = screen_pos.x + screen_size.width as i32;
            let min_y = screen_pos.y;
            let max_y = screen_pos.y + screen_size.height as i32;

            if center_x >= min_x && center_x < max_x && center_y >= min_y && center_y < max_y {
                let distance = (center_x - screen_pos.x).abs() + (center_y - screen_pos.y).abs();
                Some((index, distance))
            } else {
                None
            }
        })
        .min_by_key(|(_, distance)| *distance)
        .map(|(index, _)| index)
}

pub(crate) fn rect_from_bounds(
    position: (i32, i32),
    size: (u32, u32),
    screen_position: (i32, i32),
    screen_size: (u32, u32),
) -> Option<WindowRect> {
    if screen_size.0 == 0 || screen_size.1 == 0 {
        return None;
    }

    let width_pct = (size.0 as f32 / screen_size.0 as f32) * 100.0;
    let height_pct = (size.1 as f32 / screen_size.1 as f32) * 100.0;

    let offset_x = position.0 - screen_position.0;
    let offset_y = position.1 - screen_position.1;

    let x_pct = (offset_x as f32 / screen_size.0 as f32) * 100.0;
    let y_pct = (offset_y as f32 / screen_size.1 as f32) * 100.0;

    Some(WindowRect {
        x: clamp_percent(x_pct),
        y: clamp_percent(y_pct),
        width: clamp_percent(width_pct),
        height: clamp_percent(height_pct),
    })
}

fn position_is_reliable_linux(position: IVec2, screen_position: (i32, i32)) -> bool {
    if !cfg!(target_os = "linux") {
        return true;
    }
    if position.x == 0 && position.y == 0 {
        screen_position.0 == 0 && screen_position.1 == 0
    } else {
        true
    }
}

pub(crate) fn clamp_percent(value: f32) -> u32 {
    value.round().clamp(0.0, 100.0) as u32
}

/// Creates a `WindowState`. Must be spawned with a `WindowId` to create an
/// actual window.
pub fn create_secondary_window(title: Option<String>) -> (WindowState, WindowId) {
    let id = WindowId::default();
    let cleaned_title = title.and_then(|t| {
        let trimmed = t.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    });
    let path = cleaned_title
        .as_deref()
        .map(|title| {
            let stem = super::schematic::sanitize_to_stem(title);
            if stem.is_empty() {
                format!("secondary-window-{}.kdl", id.0)
            } else {
                format!("{stem}.kdl")
            }
        })
        .unwrap_or_else(|| format!("secondary-window-{}.kdl", id.0));
    let descriptor = WindowDescriptor {
        path: Some(PathBuf::from(path)),
        title: cleaned_title.or_else(|| Some(format!("Window {}", id.0 + 1))),
        screen: None,
        mode: None,
        screen_rect: None,
        inline_content: None,
    };
    let tile_state = TileState::new(Id::new(("secondary_tab_tree", id.0)));
    (
        WindowState {
            descriptor,
            tile_state,
            graph_entities: Vec::new(),
            ui_state: WindowUiState::default(),
        },
        id,
    )
}

#[derive(Clone)]
pub struct ActionTilePane {
    pub entity: Entity,
    pub name: PaneName,
}

#[derive(Clone)]
pub struct TreePane {
    pub entity: Entity,
    pub name: PaneName,
}

impl TileState {
    fn has_content(&self) -> bool {
        fn visit(tree: &egui_tiles::Tree<Pane>, id: TileId) -> bool {
            match tree.tiles.get(id) {
                Some(Tile::Pane(_)) => true,
                Some(Tile::Container(container)) => {
                    container.children().any(|child| visit(tree, *child))
                }
                None => false,
            }
        }

        self.tree
            .root()
            .map(|root| visit(&self.tree, root))
            .unwrap_or(false)
    }

    pub fn insert_tile(
        &mut self,
        tile: Tile<Pane>,
        parent_id: Option<TileId>,
        active: bool,
    ) -> Option<TileId> {
        // Check if we're inserting a pane (need nested tabs handling) or a container
        let is_pane = matches!(tile, Tile::Pane(_));

        let parent_id = if let Some(id) = parent_id {
            id
        } else {
            // If there's no root, create a proper tabs container as root
            let root_id = match self.tree.root() {
                Some(id) => id,
                None => {
                    let tabs_container = Tile::Container(Container::new_tabs(vec![]));
                    let tabs_id = self.tree.tiles.insert_new(tabs_container);
                    self.tree.root = Some(tabs_id);
                    tabs_id
                }
            };

            // Check if the root is a container we can add to
            match self.tree.tiles.get(root_id) {
                Some(Tile::Container(Container::Linear(linear))) => {
                    // For Linear containers, find the center child
                    if let Some(center) = linear.children.get(linear.children.len() / 2) {
                        *center
                    } else {
                        root_id
                    }
                }
                Some(Tile::Container(Container::Tabs(tabs))) if is_pane => {
                    // Root is a Tabs container and we're inserting a PANE.
                    // egui_tiles only shows tab bars for NESTED Tabs containers, not the root.
                    // So we need to find or create a nested Tabs container to add the pane to.
                    //
                    // Look for an existing nested Tabs container among the children.
                    let nested_tabs_id = tabs.children.iter().find(|&&child_id| {
                        matches!(
                            self.tree.tiles.get(child_id),
                            Some(Tile::Container(Container::Tabs(_)))
                        )
                    });

                    if let Some(&nested_id) = nested_tabs_id {
                        // Found a nested Tabs container, use it
                        nested_id
                    } else if tabs.children.is_empty() {
                        // Root tabs is empty, create a nested tabs container
                        let nested_tabs = Tile::Container(Container::new_tabs(vec![]));
                        let nested_id = self.tree.tiles.insert_new(nested_tabs);
                        // Add the nested tabs to the root
                        if let Some(Tile::Container(Container::Tabs(root_tabs))) =
                            self.tree.tiles.get_mut(root_id)
                        {
                            root_tabs.add_child(nested_id);
                        }
                        nested_id
                    } else {
                        // Root tabs has children but none are Tabs containers.
                        // Wrap all existing children in a new nested Tabs container.
                        let existing_children: Vec<_> = tabs.children.clone();
                        let nested_tabs =
                            Tile::Container(Container::new_tabs(existing_children.clone()));
                        let nested_id = self.tree.tiles.insert_new(nested_tabs);
                        // Replace root's children with just the nested container
                        if let Some(Tile::Container(Container::Tabs(root_tabs))) =
                            self.tree.tiles.get_mut(root_id)
                        {
                            root_tabs.children.clear();
                            root_tabs.add_child(nested_id);
                        }
                        nested_id
                    }
                }
                Some(Tile::Container(_)) => {
                    // Root is a container (Tabs with Container being inserted, or Grid), use it directly
                    root_id
                }
                Some(Tile::Pane(_)) => {
                    // Root is a pane, not a container! This can happen if simplification
                    // pruned away the tabs container. We need to wrap it in a new tabs container.
                    let tabs_container = Tile::Container(Container::new_tabs(vec![root_id]));
                    let tabs_id = self.tree.tiles.insert_new(tabs_container);
                    self.tree.root = Some(tabs_id);
                    tabs_id
                }
                None => {
                    // Root tile doesn't exist, create a new tabs container
                    let tabs_container = Tile::Container(Container::new_tabs(vec![]));
                    let tabs_id = self.tree.tiles.insert_new(tabs_container);
                    self.tree.root = Some(tabs_id);
                    tabs_id
                }
            }
        };

        let tile_id = self.tree.tiles.insert_new(tile);
        let parent_tile = self.tree.tiles.get_mut(parent_id)?;

        let Tile::Container(container) = parent_tile else {
            return None;
        };

        container.add_child(tile_id);

        if active {
            // Selects the tile in every Tabs container above it, not only its parent.
            self.tree.make_active(|id, _| id == tile_id);
        }

        Some(tile_id)
    }

    pub fn create_graph_tile(&mut self, parent_id: Option<TileId>, graph_state: GraphBundle) {
        self.tree_actions
            .push(TreeAction::AddGraph(parent_id, Box::new(Some(graph_state))));
    }

    pub fn create_graph_tile_empty(&mut self) {
        self.tree_actions
            .push(TreeAction::AddGraph(None, Box::new(None)));
    }

    pub fn create_viewport_tile(&mut self, tile_id: Option<TileId>) {
        self.tree_actions.push(TreeAction::AddViewport(tile_id));
    }

    pub fn create_viewport_tile_empty(&mut self) {
        self.tree_actions.push(TreeAction::AddViewport(None));
    }

    pub fn create_monitor_tile(&mut self, eql: String, tile_id: Option<TileId>) {
        self.tree_actions.push(TreeAction::AddMonitor(tile_id, eql));
    }

    pub fn create_geo_position_gauge_tile(&mut self, eql: String, tile_id: Option<TileId>) {
        self.tree_actions
            .push(TreeAction::AddGeoPositionGauge(tile_id, eql));
    }

    pub fn create_orientation_gauge_tile(&mut self, eql: String, tile_id: Option<TileId>) {
        self.tree_actions
            .push(TreeAction::AddOrientationGauge(tile_id, eql));
    }

    pub fn create_horizon_gauge_tile(&mut self, eql: String, tile_id: Option<TileId>) {
        self.tree_actions
            .push(TreeAction::AddHorizonGauge(tile_id, eql));
    }

    pub fn create_action_tile(
        &mut self,
        button_name: String,
        lua_code: String,
        tile_id: Option<TileId>,
    ) {
        self.tree_actions
            .push(TreeAction::AddActionTile(tile_id, button_name, lua_code));
    }

    pub fn create_query_table_tile(&mut self, tile_id: Option<TileId>) {
        self.tree_actions.push(TreeAction::AddQueryTable(tile_id));
    }

    pub fn create_query_plot_tile(&mut self, tile_id: Option<TileId>) {
        self.tree_actions.push(TreeAction::AddQueryPlot(tile_id));
    }

    pub fn create_video_stream_tile(
        &mut self,
        msg_name: String,
        name: PaneName,
        tile_id: Option<TileId>,
    ) {
        self.tree_actions
            .push(TreeAction::AddVideoStream(tile_id, msg_name, name));
    }

    pub fn create_log_stream_tile(
        &mut self,
        msg_name: String,
        name: PaneName,
        tile_id: Option<TileId>,
    ) {
        self.tree_actions
            .push(TreeAction::AddLogStream(tile_id, msg_name, name));
    }

    pub fn create_tree_tile(&mut self, tile_id: Option<TileId>) {
        self.tree_actions
            .push(TreeAction::AddSchematicTree(tile_id));
    }

    pub fn create_data_overview_tile(&mut self, tile_id: Option<TileId>) {
        self.tree_actions.push(TreeAction::AddDataOverview(tile_id));
    }

    pub fn debug_dump(&self) -> String {
        fn visit(
            tree: &egui_tiles::Tree<Pane>,
            tile_id: egui_tiles::TileId,
            depth: usize,
            out: &mut String,
        ) {
            let indent = "  ".repeat(depth);
            if let Some(tile) = tree.tiles.get(tile_id) {
                match tile {
                    Tile::Container(container) => {
                        let _ = writeln!(out, "{}Container::{:?}", indent, container.kind());
                        for child in container.children() {
                            visit(tree, *child, depth + 1, out);
                        }
                    }
                    Tile::Pane(pane) => {
                        let (kind, label): (&str, &str) = match pane {
                            Pane::Viewport(viewport) => ("Viewport", viewport.name.as_str()),
                            Pane::Graph(graph) => ("Graph", graph.name.as_str()),
                            Pane::Monitor(monitor) => ("Monitor", monitor.name.as_str()),
                            Pane::GeoPositionGauge(gauge) => (
                                "GeoPositionGauge",
                                gauge.name.as_deref().unwrap_or(GEO_POSITION_DEFAULT_NAME),
                            ),
                            Pane::OrientationGauge(gauge) => (
                                "OrientationGauge",
                                gauge.name.as_deref().unwrap_or(ORIENTATION_DEFAULT_NAME),
                            ),
                            Pane::HorizonGauge(gauge) => (
                                "HorizonGauge",
                                gauge.name.as_deref().unwrap_or(HORIZON_DEFAULT_NAME),
                            ),
                            Pane::QueryTable(table) => ("QueryTable", table.name.as_str()),
                            Pane::QueryPlot(_) => ("QueryPlot", "QueryPlot"),
                            Pane::ActionTile(action) => ("Action", action.name.as_str()),
                            Pane::VideoStream(video) => ("VideoStream", video.name.as_str()),
                            Pane::LogStream(ls) => ("LogStream", ls.name.as_str()),
                            Pane::TelemetryPanel(tp) => ("TelemetryPanel", tp.name.as_str()),
                            Pane::SchematicTree(pane) => ("SchematicTree", pane.name.as_str()),
                            Pane::DataOverview(pane) => ("DataOverview", pane.name.as_str()),
                        };
                        let _ = writeln!(out, "{}Pane::{} ({})", indent, kind, label);
                    }
                }
            }
        }

        let mut out = String::new();
        if let Some(root) = self.tree.root() {
            visit(&self.tree, root, 0, &mut out);
        } else {
            let _ = writeln!(out, "<empty>");
        }
        out
    }

    pub fn collect_graph_entities(&self) -> Vec<Entity> {
        self.collect_render_targets().cameras
    }

    pub fn collect_render_targets(&self) -> PaneRenderTargets {
        fn visit(
            tree: &egui_tiles::Tree<Pane>,
            tile_id: egui_tiles::TileId,
            out: &mut PaneRenderTargets,
        ) {
            let Some(tile) = tree.tiles.get(tile_id) else {
                return;
            };
            match tile {
                Tile::Pane(pane) => pane.collect_render_targets(out),
                Tile::Container(container) => {
                    for child in container.children() {
                        visit(tree, *child, out);
                    }
                }
            }
        }

        let mut targets = PaneRenderTargets::default();
        if let Some(root) = self.tree.root() {
            visit(&self.tree, root, &mut targets);
        }
        targets
    }

    pub fn is_empty(&self) -> bool {
        !self.has_content()
    }

    /// Despawn every pane entity under `tile_id`, including nested containers.
    /// Named schematic tabs are containers; closing them must release graphs,
    /// cameras, and other pane entities, not only the egui tile.
    pub(crate) fn despawn_tile(&mut self, tile_id: TileId, commands: &mut Commands) {
        fn visit(
            tree: &egui_tiles::Tree<Pane>,
            graphs: &mut HashMap<TileId, Entity>,
            tile_id: TileId,
            commands: &mut Commands,
        ) {
            let Some(tile) = tree.tiles.get(tile_id) else {
                return;
            };
            match tile {
                Tile::Pane(pane) => {
                    pane.despawn_entities(commands);
                    if let Some(graph_id) = graphs.remove(&tile_id) {
                        try_despawn(commands, graph_id);
                    }
                }
                Tile::Container(container) => {
                    for child in container.children().copied().collect::<Vec<_>>() {
                        visit(tree, graphs, child, commands);
                    }
                }
            }
        }
        visit(&self.tree, &mut self.graphs, tile_id, commands);
    }

    pub fn clear(&mut self, commands: &mut Commands) {
        if let Some(root_id) = self.tree.root() {
            self.despawn_tile(root_id, commands);
        }
        self.graphs.clear();
        self.container_titles.clear();
        self.reset_tree();
    }

    pub fn get_container_title(&self, id: TileId) -> Option<&str> {
        self.container_titles.get(&id).map(|s| s.as_str())
    }

    pub fn set_container_title(&mut self, id: TileId, title: impl Into<String>) {
        let title = title.into();
        self.container_titles.insert(id, title);
    }

    pub fn clear_container_title(&mut self, id: TileId) {
        self.container_titles.remove(&id);
    }

    pub fn container_title_or_default(
        &self,
        tiles: &egui_tiles::Tiles<Pane>,
        id: TileId,
    ) -> String {
        if let Some(t) = self.get_container_title(id) {
            return t.to_owned();
        }
        if let Some(egui_tiles::Tile::Container(c)) = tiles.get(id) {
            format!("{:?}", c.kind())
        } else {
            "Container".to_owned()
        }
    }
}

#[derive(Default)]
pub struct PaneRenderTargets {
    pub cameras: Vec<Entity>,
    pub ui_nodes: Vec<Entity>,
}

impl PaneRenderTargets {
    fn push_camera(&mut self, entity: Entity) {
        self.cameras.push(entity);
    }

    fn push_ui_node(&mut self, entity: Entity) {
        self.ui_nodes.push(entity);
    }
}

#[derive(Clone)]
pub enum Pane {
    Viewport(ViewportPane),
    Graph(GraphPane),
    Monitor(MonitorPane),
    GeoPositionGauge(GaugePane),
    OrientationGauge(GaugePane),
    HorizonGauge(GaugePane),
    QueryTable(QueryTablePane),
    QueryPlot(super::query_plot::QueryPlotPane),
    ActionTile(ActionTilePane),
    VideoStream(super::video_stream::VideoStreamPane),
    LogStream(super::log_stream::LogStreamPane),
    TelemetryPanel(super::telemetry_panel::TelemetryPanelPane),
    SchematicTree(TreePane),
    DataOverview(DataOverviewPane),
}

fn try_despawn(commands: &mut Commands, entity: Entity) {
    if let Ok(mut e) = commands.get_entity(entity) {
        e.despawn();
    }
}

fn gauge_tab_title(gauge: &GaugePane, bindings: &Query<&EqlBinding>, default_name: &str) -> String {
    if let Some(name) = &gauge.name {
        return name.clone();
    }
    if let Ok(binding) = bindings.get(gauge.entity) {
        let eql = binding.eql.trim();
        if !eql.is_empty() {
            return eql.to_string();
        }
    }
    default_name.to_string()
}

impl Pane {
    fn collect_render_targets(&self, out: &mut PaneRenderTargets) {
        match self {
            Pane::Graph(pane) => out.push_camera(pane.id),
            Pane::QueryPlot(pane) => out.push_camera(pane.entity),
            Pane::Viewport(pane) => {
                if let Some(cam) = pane.camera {
                    out.push_camera(cam);
                }
                if let Some(nav_cam) = pane.nav_gizmo_camera {
                    out.push_camera(nav_cam);
                }
            }
            Pane::VideoStream(pane) => out.push_ui_node(pane.entity),
            Pane::Monitor(_)
            | Pane::GeoPositionGauge(_)
            | Pane::OrientationGauge(_)
            | Pane::HorizonGauge(_)
            | Pane::QueryTable(_)
            | Pane::ActionTile(_)
            | Pane::LogStream(_)
            | Pane::TelemetryPanel(_)
            | Pane::SchematicTree(_)
            | Pane::DataOverview(_) => {}
        }
    }

    fn despawn_entities(&self, commands: &mut Commands) {
        match self {
            Pane::Viewport(viewport) => {
                if let Some(camera) = viewport.camera {
                    try_despawn(commands, camera);
                }
                if let Some(nav_gizmo_camera) = viewport.nav_gizmo_camera {
                    try_despawn(commands, nav_gizmo_camera);
                }
            }
            Pane::Graph(graph) => try_despawn(commands, graph.id),
            Pane::Monitor(pane) => try_despawn(commands, pane.entity),
            Pane::GeoPositionGauge(pane)
            | Pane::OrientationGauge(pane)
            | Pane::HorizonGauge(pane) => try_despawn(commands, pane.entity),
            Pane::QueryTable(pane) => try_despawn(commands, pane.entity),
            Pane::QueryPlot(pane) => try_despawn(commands, pane.entity),
            Pane::ActionTile(pane) => try_despawn(commands, pane.entity),
            Pane::VideoStream(pane) => try_despawn(commands, pane.entity),
            Pane::LogStream(pane) => try_despawn(commands, pane.entity),
            Pane::TelemetryPanel(pane) => try_despawn(commands, pane.entity),
            Pane::SchematicTree(pane) => try_despawn(commands, pane.entity),
            Pane::DataOverview(_) => {}
        }
    }

    fn title(
        &self,
        graph_states: &Query<&GraphState>,
        eql_bindings: &Query<&EqlBinding>,
    ) -> String {
        match self {
            Pane::Graph(pane) => {
                if let Ok(graph_state) = graph_states.get(pane.id) {
                    return graph_state.label.to_string();
                }
                pane.name.to_string()
            }
            Pane::Viewport(viewport) => viewport.name.to_string(),
            Pane::Monitor(monitor) => monitor.name.to_string(),
            Pane::GeoPositionGauge(gauge) => {
                gauge_tab_title(gauge, eql_bindings, GEO_POSITION_DEFAULT_NAME)
            }
            Pane::OrientationGauge(gauge) => {
                gauge_tab_title(gauge, eql_bindings, ORIENTATION_DEFAULT_NAME)
            }
            Pane::HorizonGauge(gauge) => gauge_tab_title(gauge, eql_bindings, HORIZON_DEFAULT_NAME),
            Pane::QueryTable(table) => table.name.to_string(),
            Pane::QueryPlot(query_plot) => {
                if let Ok(graph_state) = graph_states.get(query_plot.entity) {
                    return graph_state.label.to_string();
                }
                "Query Plot".to_string()
            }
            Pane::ActionTile(action) => action.name.to_string(),
            Pane::VideoStream(video_stream) => video_stream.name.to_string(),
            Pane::LogStream(ls) => ls.name.to_string(),
            Pane::TelemetryPanel(tp) => tp.name.to_string(),
            Pane::SchematicTree(pane) => pane.name.to_string(),
            Pane::DataOverview(pane) => pane.name.to_string(),
        }
    }

    fn set_title(&mut self, title: &str) -> PaneTitleTargets {
        let mut targets = PaneTitleTargets::default();
        match self {
            Pane::Viewport(viewport) => {
                viewport.name = title.to_string();
            }
            Pane::Graph(graph) => {
                graph.name = title.to_string();
                targets.graph_id = Some(graph.id);
            }
            Pane::Monitor(monitor) => {
                monitor.name = title.to_string();
            }
            Pane::GeoPositionGauge(gauge)
            | Pane::OrientationGauge(gauge)
            | Pane::HorizonGauge(gauge) => {
                let trimmed = title.trim();
                gauge.name = (!trimmed.is_empty()).then(|| trimmed.to_string());
            }
            Pane::QueryTable(table) => {
                table.name = title.to_string();
                targets.query_table_id = Some(table.entity);
            }
            Pane::QueryPlot(plot) => {
                targets.graph_id = Some(plot.entity);
                targets.query_plot_id = Some(plot.entity);
            }
            Pane::ActionTile(action) => {
                action.name = title.to_string();
                targets.action_tile_id = Some(action.entity);
            }
            Pane::VideoStream(video) => {
                video.name = title.to_string();
            }
            Pane::LogStream(ls) => {
                ls.name = title.to_string();
            }
            Pane::TelemetryPanel(tp) => {
                tp.name = title.to_string();
            }
            Pane::SchematicTree(tree) => {
                tree.name = title.to_string();
            }
            Pane::DataOverview(pane) => {
                pane.name = title.to_string();
            }
        }
        targets
    }

    fn ui(
        &mut self,
        ui: &mut Ui,
        icons: &TileIcons,
        world: &mut World,
        target_window: Entity,
        telemetry_mode: bool,
        tabless: bool,
    ) -> egui_tiles::UiResponse {
        let content_rect = ui.available_rect_before_wrap();
        match self {
            Pane::Graph(pane) => {
                pane.rect = Some(content_rect);
                register_content_owner(
                    world,
                    ui,
                    target_window,
                    content_rect,
                    PointerOwner::Graph { graph: pane.id },
                );

                let has_query = world
                    .get::<super::query_plot::QueryPlotData>(pane.id)
                    .is_some();
                if has_query {
                    ui.add_widget_with::<super::query_plot::QueryPlotWidget>(
                        world,
                        "graph_sql",
                        (
                            super::query_plot::QueryPlotPane {
                                entity: pane.id,
                                rect: pane.rect,
                                scrub_icon: Some(icons.scrub),
                            },
                            target_window,
                        ),
                    );
                } else {
                    ui.add_widget_with::<PlotWidget>(
                        world,
                        "graph",
                        (pane.id, icons.scrub, target_window),
                    );
                }

                egui_tiles::UiResponse::None
            }
            Pane::Viewport(pane) => {
                const MONITOR_HEIGHT: f32 = 36.0;
                const CLICK_DRAG_THRESHOLD: f32 = 5.0;
                const VIEW_CUBE_HIT_PAD: f32 = 120.0;
                let mut show_monitor = false;
                let mut viewport_owner_rect = None;
                let mut monitor_owner_rect = None;

                if let Some(cam) = pane.camera {
                    let mut state = SystemState::<(
                        Query<&ViewportConfig>,
                        Query<(
                            &impeller_wkt::ComponentMetadata,
                            &impeller_bevy::ComponentValue,
                        )>,
                    )>::new(world);
                    let (configs, component_values) = state.params(world);
                    {
                        let monitor_enabled = configs
                            .get(cam)
                            .map(|c| c.show_frustums && c.show_coverage_in_viewport)
                            .unwrap_or(false);
                        let relevant: Vec<_> = component_values
                            .iter()
                            .filter_map(|(metadata, value)| {
                                if !monitor_enabled || !metadata.name.ends_with(".frustum_coverage")
                                {
                                    return None;
                                }
                                let ratio = match value {
                                    impeller_bevy::ComponentValue::F32(array) => {
                                        nox::ArrayBuf::as_buf(&array.buf).first().copied()
                                    }
                                    impeller_bevy::ComponentValue::F64(array) => {
                                        nox::ArrayBuf::as_buf(&array.buf).first().map(|v| *v as f32)
                                    }
                                    _ => None,
                                }?;
                                let label = metadata
                                    .name
                                    .strip_suffix(".frustum_coverage")
                                    .unwrap_or(&metadata.name)
                                    .to_string();
                                Some((label, ratio))
                            })
                            .collect();
                        if monitor_enabled {
                            show_monitor = true;
                            let viewport_rect = egui::Rect::from_min_max(
                                content_rect.min,
                                egui::pos2(content_rect.max.x, content_rect.max.y - MONITOR_HEIGHT),
                            );
                            pane.rect = Some(viewport_rect);
                            viewport_owner_rect = Some(viewport_rect);

                            let monitor_rect = egui::Rect::from_min_max(
                                egui::pos2(content_rect.min.x, content_rect.max.y - MONITOR_HEIGHT),
                                content_rect.max,
                            );
                            monitor_owner_rect = Some(monitor_rect);
                            let scheme = super::colors::get_scheme();
                            ui.painter()
                                .rect_filled(monitor_rect, 0.0, scheme.bg_secondary);
                            ui.painter().line_segment(
                                [monitor_rect.left_top(), monitor_rect.right_top()],
                                egui::Stroke::new(1.0_f32, scheme.border_primary),
                            );

                            if relevant.is_empty() {
                                let text = "Coverage: --".to_string();
                                let galley = ui.painter().layout_no_wrap(
                                    text,
                                    egui::FontId::monospace(14.0),
                                    scheme.text_secondary,
                                );
                                let pos =
                                    egui::pos2(monitor_rect.min.x + 10.0, monitor_rect.min.y + 8.0);
                                ui.painter().galley(pos, galley, scheme.text_secondary);
                            } else {
                                for (i, (label, ratio)) in relevant.iter().enumerate() {
                                    let pct = (*ratio * 100.0).clamp(0.0, 100.0);
                                    let text = format!("{label}: {pct:.1}%");
                                    let galley = ui.painter().layout_no_wrap(
                                        text,
                                        egui::FontId::monospace(14.0),
                                        scheme.text_primary,
                                    );
                                    let pos = egui::pos2(
                                        monitor_rect.min.x + 10.0,
                                        monitor_rect.min.y + 8.0 + i as f32 * 20.0,
                                    );
                                    ui.painter().galley(pos, galley, scheme.text_primary);
                                }
                            }
                        }
                    }
                    state.apply(world);
                }

                if !show_monitor {
                    pane.rect = Some(content_rect);
                    viewport_owner_rect = Some(content_rect);
                }

                if let Some(cam) = pane.camera {
                    if let Some(rect) = viewport_owner_rect {
                        register_content_owner(
                            world,
                            ui,
                            target_window,
                            rect,
                            PointerOwner::Viewport { camera: cam },
                        );

                        // Same marker the sensor camera panes paint, since this
                        // pane is likewise the image of a camera carrying a
                        // frustum — but opt-in, and gated on create_frustum so
                        // deleting the frustum cannot strand it.
                        if let Some(config) = world.get::<ViewportConfig>(cam).filter(|config| {
                            config.create_frustum
                                && config.frustums_up_marker_overlay
                                && config.frustums_up_marker != FrustumUpMarker::None
                        }) {
                            paint_up_marker(
                                ui.painter(),
                                rect,
                                config.frustums_up_marker,
                                config.frustums_color.into_color32(),
                                frustum_up_marker_color(config.frustums_color).into_color32(),
                            );
                        }
                    }
                } else {
                    register_ui_blocker(
                        world,
                        ui,
                        target_window,
                        content_rect,
                        UiBlocker::OtherPanel,
                        PointerOwnerPriority::Panel,
                    );
                }

                if let Some(rect) = monitor_owner_rect {
                    register_ui_blocker(
                        world,
                        ui,
                        target_window,
                        rect,
                        UiBlocker::Monitor,
                        PointerOwnerPriority::Panel,
                    );
                }

                // Telemetry chrome: muted title on tabless viewports + click-to-select.
                if telemetry_mode {
                    let title_rect = viewport_owner_rect.unwrap_or(content_rect);
                    if tabless && !pane.name.is_empty() {
                        let mut title_font = egui::TextStyle::Small.resolve(ui.style());
                        title_font.size = 11.0;
                        // Top-center; also stays clear of a top-right ViewCube when present.
                        ui.painter().text(
                            egui::pos2(title_rect.center().x, title_rect.min.y + 4.0),
                            egui::Align2::CENTER_TOP,
                            &pane.name,
                            title_font,
                            with_opacity(get_scheme().text_secondary, 0.85),
                        );
                    }

                    if let (Some(cam), Some(rect)) = (pane.camera, viewport_owner_rect) {
                        let press_id = egui::Id::new(("viewport_click_press", cam));
                        let pointer = ui.input(|i| {
                            (
                                i.pointer.interact_pos(),
                                i.pointer.primary_pressed(),
                                i.pointer.primary_released(),
                            )
                        });
                        if let Some(pos) = pointer.0
                            && rect.contains(pos)
                        {
                            if pointer.1 {
                                ui.ctx().data_mut(|d| d.insert_temp(press_id, pos));
                            }
                            if pointer.2
                                && let Some(press_pos) =
                                    ui.ctx().data_mut(|d| d.remove_temp::<egui::Pos2>(press_id))
                                && press_pos.distance(pos) <= CLICK_DRAG_THRESHOLD
                            {
                                let over_view_cube = pane.nav_gizmo.is_some() && {
                                    let cube = egui::Rect::from_min_max(
                                        egui::pos2(rect.max.x - VIEW_CUBE_HIT_PAD, rect.min.y),
                                        egui::pos2(rect.max.x, rect.min.y + VIEW_CUBE_HIT_PAD),
                                    );
                                    cube.contains(pos)
                                };
                                // Prefer region lookup: ViewCube Overlay may not be
                                // registered yet during pane_ui, so also exclude the
                                // cube corner when a view cube exists on this pane.
                                let owner_ok =
                                    world.get_resource::<UiInputOwners>().is_some_and(|owners| {
                                        matches!(
                                            owners.resolve_owner_at(target_window, pos),
                                            Some(PointerOwner::Viewport { camera })
                                                if camera == cam
                                        )
                                    });
                                if owner_ok
                                    && !over_view_cube
                                    && let Some(mut window_state) =
                                        world.get_mut::<WindowState>(target_window)
                                {
                                    window_state.ui_state.selected_object =
                                        SelectedObject::Viewport {
                                            camera: cam,
                                            title: pane.name.clone(),
                                        };
                                }
                            }
                        }
                    }
                }

                egui_tiles::UiResponse::None
            }
            Pane::Monitor(pane) => {
                register_ui_blocker(
                    world,
                    ui,
                    target_window,
                    content_rect,
                    UiBlocker::Monitor,
                    PointerOwnerPriority::Panel,
                );
                ui.add_widget_with::<MonitorWidget>(world, "monitor", pane.clone());
                egui_tiles::UiResponse::None
            }
            Pane::GeoPositionGauge(pane) => {
                register_ui_blocker(
                    world,
                    ui,
                    target_window,
                    content_rect,
                    UiBlocker::OtherPanel,
                    PointerOwnerPriority::Panel,
                );
                ui.add_widget_with::<GeoPositionGaugeWidget>(
                    world,
                    "geo_position_gauge",
                    (pane.clone(), target_window),
                );
                egui_tiles::UiResponse::None
            }
            Pane::OrientationGauge(pane) => {
                register_ui_blocker(
                    world,
                    ui,
                    target_window,
                    content_rect,
                    UiBlocker::OtherPanel,
                    PointerOwnerPriority::Panel,
                );
                ui.add_widget_with::<OrientationGaugeWidget>(
                    world,
                    "orientation_gauge",
                    (pane.clone(), target_window),
                );
                egui_tiles::UiResponse::None
            }
            Pane::HorizonGauge(pane) => {
                register_ui_blocker(
                    world,
                    ui,
                    target_window,
                    content_rect,
                    UiBlocker::OtherPanel,
                    PointerOwnerPriority::Panel,
                );
                ui.add_widget_with::<HorizonGaugeWidget>(
                    world,
                    "horizon_gauge",
                    (pane.clone(), target_window),
                );
                egui_tiles::UiResponse::None
            }
            Pane::QueryTable(pane) => {
                register_ui_blocker(
                    world,
                    ui,
                    target_window,
                    content_rect,
                    UiBlocker::OtherPanel,
                    PointerOwnerPriority::Panel,
                );
                ui.add_widget_with::<QueryTableWidget>(world, "sql", pane.clone());
                egui_tiles::UiResponse::None
            }
            Pane::QueryPlot(pane) => {
                pane.rect = Some(content_rect);
                register_content_owner(
                    world,
                    ui,
                    target_window,
                    content_rect,
                    PointerOwner::QueryPlot { graph: pane.entity },
                );
                let mut pane_with_icon = pane.clone();
                pane_with_icon.scrub_icon = Some(icons.scrub);
                ui.add_widget_with::<super::query_plot::QueryPlotWidget>(
                    world,
                    "query_plot",
                    (pane_with_icon, target_window),
                );
                egui_tiles::UiResponse::None
            }
            Pane::ActionTile(pane) => {
                register_ui_blocker(
                    world,
                    ui,
                    target_window,
                    content_rect,
                    UiBlocker::OtherPanel,
                    PointerOwnerPriority::Panel,
                );
                ui.add_widget_with::<ActionTileWidget>(world, "action_tile", pane.entity);
                egui_tiles::UiResponse::None
            }
            Pane::VideoStream(pane) => {
                register_ui_blocker(
                    world,
                    ui,
                    target_window,
                    content_rect,
                    UiBlocker::OtherPanel,
                    PointerOwnerPriority::Panel,
                );
                ui.add_widget_with::<super::video_stream::VideoStreamWidget>(
                    world,
                    "video_stream",
                    VideoStreamWidgetArgs {
                        entity: pane.entity,
                        window: target_window,
                    },
                );
                egui_tiles::UiResponse::None
            }
            Pane::LogStream(pane) => {
                register_ui_blocker(
                    world,
                    ui,
                    target_window,
                    content_rect,
                    UiBlocker::OtherPanel,
                    PointerOwnerPriority::Panel,
                );
                ui.add_widget_with::<super::log_stream::LogStreamWidget>(
                    world,
                    "log_stream",
                    super::log_stream::LogStreamWidgetArgs {
                        entity: pane.entity,
                    },
                );
                egui_tiles::UiResponse::None
            }
            Pane::TelemetryPanel(pane) => {
                register_ui_blocker(
                    world,
                    ui,
                    target_window,
                    content_rect,
                    UiBlocker::OtherPanel,
                    PointerOwnerPriority::Panel,
                );
                ui.add_widget_with::<super::telemetry_panel::TelemetryPanelWidget>(
                    world,
                    "telemetry_panel",
                    pane.clone(),
                );
                egui_tiles::UiResponse::None
            }
            Pane::SchematicTree(tree_pane) => {
                register_ui_blocker(
                    world,
                    ui,
                    target_window,
                    content_rect,
                    UiBlocker::OtherPanel,
                    PointerOwnerPriority::Panel,
                );
                let tree_icons = super::schematic::tree::TreeIcons {
                    chevron: icons.chevron,
                    search: icons.search,
                    container: icons.container,
                    plot: icons.plot,
                    viewport: icons.viewport,
                };
                ui.add_widget_with::<super::schematic::tree::TreeWidget>(
                    world,
                    "tree",
                    (tree_icons, tree_pane.entity, target_window),
                );
                egui_tiles::UiResponse::None
            }
            Pane::DataOverview(pane) => {
                register_ui_blocker(
                    world,
                    ui,
                    target_window,
                    content_rect,
                    UiBlocker::OtherPanel,
                    PointerOwnerPriority::Panel,
                );
                let updated_pane = ui.add_widget_with::<DataOverviewWidget>(
                    world,
                    "data_overview",
                    (pane.clone(), target_window),
                );
                *pane = updated_pane;
                egui_tiles::UiResponse::None
            }
        }
    }
}

#[derive(Default)]
struct PaneTitleTargets {
    graph_id: Option<Entity>,
    query_plot_id: Option<Entity>,
    query_table_id: Option<Entity>,
    action_tile_id: Option<Entity>,
}

fn apply_pane_title_updates(
    title: &str,
    targets: PaneTitleTargets,
    graph_states: &mut Query<'_, '_, &'static mut GraphState>,
    query_plots: &mut Query<'_, '_, &'static mut QueryPlotData>,
    query_tables: &mut Query<'_, '_, &'static mut QueryTableData>,
    action_tiles: &mut Query<'_, '_, &'static mut ActionTile>,
) {
    let title = title.to_string();

    if let Some(graph_id) = targets.graph_id
        && let Ok(mut graph_state) = graph_states.get_mut(graph_id)
    {
        graph_state.label = title.clone();
    }

    if let Some(query_plot_id) = targets.query_plot_id
        && let Ok(mut plot_data) = query_plots.get_mut(query_plot_id)
    {
        plot_data.data.name = title.clone();
    }

    if let Some(query_table_id) = targets.query_table_id
        && let Ok(mut table) = query_tables.get_mut(query_table_id)
    {
        table.data.name = Some(title.clone());
    }

    if let Some(action_tile_id) = targets.action_tile_id
        && let Ok(mut action_tile) = action_tiles.get_mut(action_tile_id)
    {
        action_tile.button_name = title;
    }
}

#[derive(Default, Clone)]
pub struct ViewportPane {
    pub parent: Option<Entity>,
    pub grid: Option<Entity>,
    pub camera: Option<Entity>,
    pub nav_gizmo: Option<Entity>,
    pub nav_gizmo_camera: Option<Entity>,
    pub rect: Option<egui::Rect>,
    pub name: PaneName,
    pub viewport_layer: Option<usize>,
    pub view_cube_layer: Option<usize>,
}

fn initial_viewport_geo_pose(
    frame: GeoFrame,
    has_explicit_pose: bool,
    transform: &Transform,
    context: &bevy_geo_frames::GeoContext,
) -> (
    bevy_geo_frames::GeoPosition,
    bevy_geo_frames::GeoRotation,
    impeller_wkt::WorldPos,
) {
    use bevy_geo_frames::{GeoPosition, GeoRotation, RotationKind};
    let offset = transform.translation.as_dvec3();
    let site_default = frame == GeoFrame::ECEF && !has_explicit_pose;
    let (position, rotation) = if site_default {
        // An unposed geographic viewport starts above the declared site, not
        // a few metres from Earth's centre. Keep the conversion in f64.
        let rotation = frame._R_(&GeoFrame::ENU, context);
        (
            GeoPosition(
                frame,
                frame._M_(&GeoFrame::ENU, context).transform_point3(offset),
            ),
            GeoRotation::look_at(
                frame,
                rotation * -offset,
                Some(rotation * bevy::math::DVec3::Z),
                context,
            ),
        )
    } else {
        (
            GeoPosition(frame, offset),
            GeoRotation::from_bevy_kind(
                frame,
                transform.rotation.as_dquat(),
                context,
                RotationKind::Absolute,
            ),
        )
    };
    // sync_pos consumes newly inserted WorldPos on the first frame. Seed it
    // too, or it would replace the geographic site pose with zero.
    let world_pos = if site_default {
        impeller_wkt::WorldPos {
            pos: position.1.into(),
            att: rotation.1.into(),
        }
    } else {
        impeller_wkt::WorldPos::default()
    };
    (position, rotation, world_pos)
}

impl ViewportPane {
    #[allow(clippy::too_many_arguments)]
    pub fn spawn(
        commands: &mut Commands,
        asset_server: &Res<AssetServer>,
        meshes: &mut ResMut<Assets<Mesh>>,
        materials: &mut ResMut<Assets<StandardMaterial>>,
        render_layer_alloc: &mut ResMut<RenderLayerAllocator>,
        eql_ctx: &eql::Context,
        geo_context: &bevy_geo_frames::GeoContext,
        viewport: &Viewport,
        name: PaneName,
    ) -> Self {
        let mut main_camera_layers = RenderLayers::default()
            .with(GIZMO_RENDER_LAYER)
            .with(crate::plugins::render_layer_alloc::SCENE_LINE_RENDER_LAYER);
        if viewport.effects {
            main_camera_layers = main_camera_layers.with(THRUSTER_PARTICLES_RENDER_LAYER);
        }
        if viewport.cinematic {
            main_camera_layers = main_camera_layers.with(CINEMATIC_EARTH_RENDER_LAYER);
        } else {
            // Uncertainty ellipsoids and the sky dome are regular-viewport
            // overlays; the cinematic view keeps a clean scene.
            main_camera_layers = main_camera_layers
                .with(ELLIPSOID_RENDER_LAYER)
                .with(REGULAR_SKY_RENDER_LAYER);
        }
        let grid_layer = grid_render_layer(viewport.frame);
        if viewport.show_grid {
            main_camera_layers = main_camera_layers.with(grid_layer);
        }

        let viewport_lease: Option<RenderLayerLease> =
            render_layer_alloc.alloc().inspect(|lease| {
                main_camera_layers = main_camera_layers.union(&lease.render_layers());
            });

        let transform =
            Transform::from_translation(Vec3::new(5.0, 5.0, 10.0)).looking_at(Vec3::ZERO, Vec3::Y);
        let has_kdl_pose = viewport
            .pos
            .as_ref()
            .is_some_and(|eql| !eql.trim().is_empty())
            || viewport
                .look_at
                .as_ref()
                .is_some_and(|eql| !eql.trim().is_empty());
        let mut parent_cmd = commands.spawn((
            GlobalTransform::default(),
            transform,
            crate::spatial::GridCell::default(),
            impeller_wkt::WorldPos::default(),
            Name::new("viewport"),
        ));

        // Add GeoPosition and GeoRotation; use ENU if no frame is specified.
        if let Some(frame) = viewport.frame.or_default() {
            parent_cmd.insert(initial_viewport_geo_pose(
                frame,
                has_kdl_pose,
                &transform,
                geo_context,
            ));
        }

        let parent = parent_cmd.id();
        let compile_ctx =
            crate::object_3d::EqlCompileCtx::new(geo_context).with_frame(viewport.frame);
        let compile = |eql: &str, label: &str| match eql_ctx.parse_str(eql) {
            Ok(expr) => crate::object_3d::compile_eql_expr_with_ctx(expr, &compile_ctx).ok(),
            // `retry_viewport_eql_compile` compiles it once the component registers.
            Err(eql::Error::ComponentNotFound(component)) => {
                bevy::log::info!("viewport {label} expression '{eql}' waiting for {component}");
                None
            }
            Err(e) => {
                bevy::log::error!("Failed to parse viewport {label} expression '{eql}': {e}");
                None
            }
        };
        let pos = viewport
            .pos
            .as_ref()
            .map(|eql| EditableEQL {
                eql: eql.to_string(),
                compiled_expr: compile(eql, "pos"),
            })
            .unwrap_or_default();
        let look_at = viewport
            .look_at
            .as_ref()
            .map(|eql| EditableEQL {
                eql: eql.to_string(),
                compiled_expr: compile(eql, "look_at"),
            })
            .unwrap_or_default();
        let up = viewport
            .up
            .as_ref()
            .map(|eql| EditableEQL {
                eql: eql.to_string(),
                compiled_expr: compile(eql, "up"),
            })
            .unwrap_or_default();

        let perspective_defaults = default_viewport_perspective();
        let mut perspective = PerspectiveProjection {
            fov: viewport.fov.to_radians(),
            ..perspective_defaults
        };
        if let Some(near) = viewport.near {
            set_perspective_near(&mut perspective, near);
        }
        if let Some(aspect) = viewport.aspect {
            perspective.aspect_ratio = aspect;
        }
        if !perspective.near.is_finite() || perspective.near <= 0.0 {
            warn!(
                "Invalid viewport near (near={}), restoring default",
                perspective.near
            );
            set_perspective_near(&mut perspective, DEFAULT_VIEWPORT_NEAR);
        }

        let mut editor_cam = EditorCam {
            orbit_constraint: OrbitConstraint::Fixed {
                up: bevy::math::DVec3::Y,
                can_pass_tdc: false,
            },
            zoom_limits: ZoomLimits::default(),
            sensitivity: Sensitivity {
                zoom: 0.2,
                ..default()
            },
            last_anchor_depth: -2.0,
            ..Default::default()
        };
        if let Some(near) = viewport.near {
            // A KDL-configured near plane is authoritative (same as editing near
            // in the inspector). Without this pin, bevy_editor_cam derives near
            // from the anchor depth (look_at distance * 0.05), so a chase cam
            // aimed at a target kilometers away gets a near plane of 100m+ and
            // clips its own near-field subject mesh.
            editor_cam.perspective.near_clip_limits = near..near;
        }

        let viewport_far =
            crate::plugins::frustum_common::presentation_far(perspective.near, viewport.far);
        let grid_frame = viewport.frame.unwrap_or(GeoFrame::ENU);

        let mut camera = commands.spawn((
            Transform::default(),
            Camera3d::default(),
            Camera {
                order: 1,
                ..Default::default()
            },
            Projection::Perspective(perspective),
            Tonemapping::TonyMcMapface,
            // Cinematic viewports default to a daylight exposure.
            match viewport.ev100 {
                Some(ev100) => Exposure { ev100 },
                None if viewport.cinematic => Exposure {
                    ev100: CINEMATIC_DEFAULT_EV100,
                },
                None => Exposure::from_physical_camera(PhysicalCameraParameters {
                    aperture_f_stops: 2.8,
                    shutter_speed_s: 1.0 / 200.0,
                    sensitivity_iso: 400.0,
                    sensor_height: 24.0 / 1000.0,
                }),
            },
            main_camera_layers,
            MainCamera,
            crate::spatial::LowPrecisionRoot,
            editor_cam,
            GridHandle { layer: grid_layer },
            ViewportConfig {
                aspect: viewport.aspect,
                configured_near: viewport.near,
                configured_far: viewport.far,
                show_arrows: viewport.show_arrows,
                create_frustum: viewport.create_frustum,
                show_frustums: viewport.show_frustums,
                show_coverage_in_viewport: false,
                show_projection_2d: false,
                frustums_color: viewport.frustums_color,
                projection_color: viewport.projection_color,
                frustums_thickness: viewport.frustums_thickness,
                frustums_up_marker: viewport.frustums_up_marker,
                frustums_up_marker_overlay: viewport.frustums_up_marker_overlay,
                cinematic: viewport.cinematic,
                bloom: viewport.bloom.clone(),
            },
            crate::ui::inspector::viewport::Viewport::new(
                parent,
                pos,
                look_at,
                up,
                viewport.frame,
                viewport.smoothing,
            ),
            ChildOf(parent),
            Name::new("viewport camera3d"),
        ));

        camera.insert(viewport_grid_settings(grid_frame, 2.0, viewport_far));
        camera.insert(MeshPickingCamera);
        camera.insert(bloom_from_config(
            viewport.bloom.as_ref(),
            viewport.cinematic,
        ));
        #[cfg(not(all(feature = "wasm-cut", target_family = "wasm")))]
        camera.insert(PrimarySkybox);
        camera.insert(EnvironmentMapLight {
            diffuse_map: asset_server.load("embedded://elodin_editor/assets/diffuse.ktx2"),
            specular_map: asset_server.load("embedded://elodin_editor/assets/specular.ktx2"),
            intensity: 2000.0,
            ..Default::default()
        });
        if viewport.cinematic {
            // Disable Bevy's ambient light for the cinematic view.
            camera.insert((
                Hdr,
                CinematicViewport,
                AmbientLight {
                    brightness: 0.0,
                    ..default()
                },
            ));
        }

        let camera = camera.id();

        let viewport_layer = viewport_lease.map(|lease| {
            let layer = lease.layer();
            commands.entity(camera).insert(lease);
            layer
        });

        if !viewport.show_view_cube {
            return Self {
                parent: Some(parent),
                grid: None,
                camera: Some(camera),
                nav_gizmo: None,
                nav_gizmo_camera: None,
                rect: None,
                name,
                viewport_layer,
                view_cube_layer: None,
            };
        }

        // Shared frame cube layer plus a per-viewport layer for overlay UI.
        let cube_frame = viewport
            .view_cube_frame
            .or(viewport.frame)
            .unwrap_or_default();
        let view_cube_layer = view_cube_render_layer(cube_frame);
        let Some(ui_lease) = render_layer_alloc.alloc() else {
            return Self {
                parent: Some(parent),
                grid: None,
                camera: Some(camera),
                nav_gizmo: None,
                nav_gizmo_camera: None,
                rect: None,
                name,
                viewport_layer,
                view_cube_layer: None,
            };
        };

        commands.entity(camera).insert(ViewCubeTargetCamera);
        if !has_kdl_pose {
            commands.entity(camera).insert(NeedsInitialSnap);
        }

        let mut view_cube_config = ViewCubeConfig::editor_mode();
        view_cube_config.system = CoordinateSystem(cube_frame);
        info!("Setting frame to {:?}", &view_cube_config.system);

        let spawned = spawn_view_cube_overlay(
            commands,
            asset_server,
            meshes,
            materials,
            &view_cube_config,
            cube_frame,
            camera,
            ui_lease,
        );

        Self {
            parent: Some(parent),
            grid: None,
            camera: Some(camera),
            nav_gizmo: None,
            nav_gizmo_camera: Some(spawned.camera),
            rect: None,
            name,
            viewport_layer,
            view_cube_layer: Some(view_cube_layer),
        }
    }
}

#[derive(Clone)]
pub struct GraphPane {
    pub id: Entity,
    pub name: PaneName,
    pub rect: Option<egui::Rect>,
}

impl GraphPane {
    pub fn new(graph_id: Entity, name: PaneName) -> Self {
        Self {
            id: graph_id,
            name,
            rect: None,
        }
    }
}

impl TileState {
    pub fn new(tree_id: Id) -> Self {
        Self {
            tree: egui_tiles::Tree::new_tabs(tree_id, vec![]),
            tree_actions: smallvec![],
            graphs: HashMap::new(),
            container_titles: HashMap::new(),
            tree_id,
        }
    }

    fn reset_tree(&mut self) {
        self.tree = egui_tiles::Tree::new_tabs(self.tree_id, vec![]);
        self.tree_actions = smallvec![];
    }
}

impl Default for TileState {
    fn default() -> Self {
        Self::new(Id::new("main_tab_tree"))
    }
}

fn main_content_rect(tree: &egui_tiles::Tree<Pane>) -> Option<egui::Rect> {
    let root = tree.root()?;
    tree.tiles.rect(root)
}

fn register_pointer_owner(
    world: &mut World,
    ui: &Ui,
    target_window: Entity,
    rect: egui::Rect,
    owner: PointerOwner,
    priority: PointerOwnerPriority,
) {
    let rect = rect.intersect(ui.clip_rect());
    if let Some(mut input_owners) = world.get_resource_mut::<UiInputOwners>() {
        input_owners.register_rect(target_window, rect, owner, priority);
    }
}

fn register_content_owner(
    world: &mut World,
    ui: &Ui,
    target_window: Entity,
    rect: egui::Rect,
    owner: PointerOwner,
) {
    register_pointer_owner(
        world,
        ui,
        target_window,
        rect,
        owner,
        PointerOwnerPriority::Content,
    );
}

fn register_ui_blocker(
    world: &mut World,
    ui: &Ui,
    target_window: Entity,
    rect: egui::Rect,
    blocker: UiBlocker,
    priority: PointerOwnerPriority,
) {
    register_pointer_owner(
        world,
        ui,
        target_window,
        rect,
        PointerOwner::BlockedByUi { blocker },
        priority,
    );
}

struct TreeBehavior<'w> {
    icons: TileIcons,
    tree_actions: SmallVec<[TreeAction; 4]>,
    world: &'w mut World,
    container_titles: HashMap<TileId, String>,
    read_only: bool,
    target_window: Entity,
    inspector_visible: bool,
    /// Pane tile IDs that are direct children of a Tabs container (have tab chrome).
    panes_in_tabs: HashSet<TileId>,
    telemetry_mode: bool,
}

/// Collect pane/container tile IDs that sit directly under a Tabs container.
fn tiles_in_tabs(tiles: &Tiles<Pane>) -> HashSet<TileId> {
    let mut out = HashSet::new();
    for (_id, tile) in tiles.iter() {
        let Tile::Container(Container::Tabs(tabs)) = tile else {
            continue;
        };
        out.extend(tabs.children.iter().copied());
    }
    out
}

#[derive(Clone)]
pub enum TreeAction {
    AddViewport(Option<TileId>),
    AddGraph(Option<TileId>, Box<Option<GraphBundle>>),
    AddMonitor(Option<TileId>, PaneName),
    AddGeoPositionGauge(Option<TileId>, PaneName),
    AddOrientationGauge(Option<TileId>, PaneName),
    AddHorizonGauge(Option<TileId>, PaneName),
    AddQueryTable(Option<TileId>),
    AddQueryPlot(Option<TileId>),
    AddActionTile(Option<TileId>, PaneName, String),
    AddVideoStream(Option<TileId>, String, PaneName),
    AddLogStream(Option<TileId>, String, PaneName),
    AddSchematicTree(Option<TileId>),
    AddDataOverview(Option<TileId>),
    DeleteTab(TileId),
    SelectTile(TileId),
    OpenInspector(TileId),
    HideInspector,
    StartRenaming(TileId),
    RenameContainer(TileId, String),
    RenamePane(TileId, String),
}

enum TabState {
    Selected,
    Inactive,
}

impl TreeBehavior<'_> {
    fn frustum_dot_color(&mut self, tiles: &Tiles<Pane>, tile_id: TileId) -> Option<Color32> {
        match tiles.get(tile_id) {
            Some(Tile::Pane(Pane::Viewport(pane))) => {
                let camera_entity = pane.camera?;
                let config = self.world.get::<ViewportConfig>(camera_entity)?;
                if !config.create_frustum {
                    return None;
                }
                Some(config.frustums_color.into_color32())
            }
            Some(Tile::Pane(Pane::VideoStream(pane))) => {
                let stream = self
                    .world
                    .get::<super::video_stream::VideoStream>(pane.entity)?;
                let configs = self.world.get_resource::<SensorCameraConfigs>()?;
                let config = configs
                    .0
                    .iter()
                    .find(|config| config.camera_name == stream.msg_name)?;
                if !config.create_frustum {
                    return None;
                }
                Some(config.frustums_color.into_color32())
            }
            _ => None,
        }
    }

    fn paint_tab_title(
        &self,
        ui: &egui::Ui,
        text_rect: egui::Rect,
        galley: &std::sync::Arc<egui::Galley>,
        text_color: Color32,
        dot_color: Option<Color32>,
    ) {
        let label_rect = egui::Align2::LEFT_CENTER.align_size_within_rect(galley.size(), text_rect);
        ui.painter()
            .galley(label_rect.min, galley.clone(), text_color);

        if let Some(dot_color) = dot_color {
            let dot_radius = 3.5;
            let dot_gap = 7.0;
            let dot_center = egui::pos2(label_rect.max.x + dot_gap, label_rect.center().y);
            ui.painter()
                .circle_filled(dot_center, dot_radius, dot_color);
            ui.painter().circle_stroke(
                dot_center,
                dot_radius,
                egui::Stroke::new(1.0_f32, get_scheme().border_primary),
            );
        }
    }
}

impl egui_tiles::Behavior<Pane> for TreeBehavior<'_> {
    fn on_edit(&mut self, _edit_action: egui_tiles::EditAction) {}

    fn tab_title_for_pane(&mut self, pane: &Pane) -> egui::WidgetText {
        let mut query = SystemState::<(Query<&GraphState>, Query<&EqlBinding>)>::new(self.world);
        let (graphs, bindings) = query.params(self.world);
        pane.title(&graphs, &bindings).into()
    }

    fn pane_ui(
        &mut self,
        ui: &mut egui::Ui,
        tile_id: egui_tiles::TileId,
        pane: &mut Pane,
    ) -> egui_tiles::UiResponse {
        let tabless = !self.panes_in_tabs.contains(&tile_id);
        pane.ui(
            ui,
            &self.icons,
            self.world,
            self.target_window,
            self.telemetry_mode,
            tabless,
        )
    }

    #[allow(clippy::fn_params_excessive_bools)]
    fn tab_ui(
        &mut self,
        tiles: &mut Tiles<Pane>,
        ui: &mut Ui,
        id: egui::Id,
        tile_id: egui_tiles::TileId,
        state: &egui_tiles::TabState,
    ) -> egui::Response {
        let tab_state = if state.active {
            TabState::Selected
        } else {
            TabState::Inactive
        };

        let is_container = matches!(tiles.get(tile_id), Some(egui_tiles::Tile::Container(_)));
        let persist_id = id.with(("rename_title", tile_id));
        let edit_flag_id = id.with(("rename_editing", tile_id));
        let edit_buf_id = id.with(("rename_buffer", tile_id));
        let mut is_editing = ui
            .ctx()
            .data(|d| d.get_temp::<bool>(edit_flag_id))
            .unwrap_or(false);

        // Get title: check for custom/edited title first, then container titles, then pane title
        let title_str: String =
            if let Some(custom) = ui.ctx().data(|d| d.get_temp::<String>(persist_id)) {
                custom
            } else if is_container {
                if let Some(t) = self.container_titles.get(&tile_id) {
                    t.clone()
                } else {
                    match tiles.get(tile_id) {
                        Some(egui_tiles::Tile::Container(c)) => format!("{:?}", c.kind()),
                        _ => "Container".to_owned(),
                    }
                }
            } else {
                self.tab_title_for_tile(tiles, tile_id).text().to_string()
            };

        let mut font_id = egui::TextStyle::Button.resolve(ui.style());
        font_id.size = 11.0;
        let mut galley = egui::WidgetText::from(title_str.clone()).into_galley(
            ui,
            Some(egui::TextWrapMode::Extend),
            f32::INFINITY,
            font_id.clone(),
        );

        let dot_color = if is_container {
            None
        } else {
            self.frustum_dot_color(tiles, tile_id)
        };
        let dot_width = if dot_color.is_some() { 14.0 } else { 0.0 };
        let x_margin = self.tab_title_spacing(ui.visuals());
        let (_, rect) = ui.allocate_space(vec2(
            galley.size().x + x_margin * 4.0 + dot_width,
            ui.available_height(),
        ));
        let text_rect = rect
            .shrink2(vec2(x_margin * 4.0, 0.0))
            .translate(vec2(-3.0 * x_margin, 0.0));
        let response = {
            let mut resp = ui.interact(rect, id, egui::Sense::click_and_drag());
            let drag_distance = ui.input(|i| {
                let press = i.pointer.press_origin();
                let latest = i.pointer.latest_pos();
                press
                    .zip(latest)
                    .map(|(p, l)| p.distance(l))
                    .unwrap_or_default()
            });
            const DRAG_SLOP: f32 = 12.0;
            if drag_distance < DRAG_SLOP {
                resp.flags
                    .remove(Flags::DRAG_STARTED | Flags::DRAGGED | Flags::DRAG_STOPPED);
            }
            resp
        };
        register_ui_blocker(
            self.world,
            ui,
            self.target_window,
            rect,
            UiBlocker::TabBar,
            PointerOwnerPriority::Panel,
        );

        if !self.read_only && state.active && response.double_clicked() && !is_editing {
            ui.ctx()
                .data_mut(|d| d.insert_temp(edit_buf_id, title_str.clone()));
            ui.ctx().data_mut(|d| d.insert_temp(edit_flag_id, true));
            is_editing = true;
        }

        // Check for rename signal from context menu
        let rename_signal_id = egui::Id::new(("start_renaming_signal", tile_id));
        if !self.read_only
            && !is_editing
            && ui
                .ctx()
                .data(|d| d.get_temp::<bool>(rename_signal_id))
                .unwrap_or(false)
        {
            ui.ctx().data_mut(|d| d.remove::<bool>(rename_signal_id));
            ui.ctx()
                .data_mut(|d| d.insert_temp(edit_buf_id, title_str.clone()));
            ui.ctx().data_mut(|d| d.insert_temp(edit_flag_id, true));
            is_editing = true;
        }

        if ui.is_rect_visible(rect) && !state.is_being_dragged {
            let scheme = get_scheme();
            let bg_color = match tab_state {
                TabState::Selected => scheme.bg_secondary,
                TabState::Inactive => scheme.bg_secondary,
            };

            let text_color = match tab_state {
                TabState::Selected => scheme.text_primary,
                TabState::Inactive => with_opacity(scheme.text_primary, 0.5),
            };

            ui.painter().rect_filled(rect, 0.0, bg_color);

            if !self.read_only && is_editing {
                let label_rect =
                    egui::Align2::LEFT_CENTER.align_size_within_rect(galley.size(), text_rect);
                let edit_rect = label_rect.expand(1.0);

                let mut buf = ui.ctx().data_mut(|d| {
                    d.get_temp_mut_or::<String>(edit_buf_id, String::new())
                        .clone()
                });

                let resp = ui
                    .scope(|ui| {
                        ui.visuals_mut().override_text_color = Some(scheme.text_primary);
                        ui.put(
                            edit_rect,
                            egui::TextEdit::singleline(&mut buf)
                                .font(egui::TextStyle::Button)
                                .clip_text(true)
                                .desired_width(edit_rect.width())
                                .frame(egui::Frame::NONE),
                        )
                    })
                    .inner;

                let enter_pressed = ui.input(|i| i.key_pressed(egui::Key::Enter));
                let lost_focus = resp.lost_focus();

                if enter_pressed || lost_focus {
                    let trimmed = buf.trim();
                    let new_title = if trimmed.is_empty() {
                        title_str.clone()
                    } else {
                        trimmed.to_owned()
                    };

                    ui.ctx().data_mut(|d| d.insert_temp(edit_flag_id, false));
                    ui.ctx()
                        .data_mut(|d| d.insert_temp(edit_buf_id, new_title.clone()));
                    ui.memory_mut(|m| m.surrender_focus(resp.id));

                    if !self.read_only && new_title != title_str {
                        if is_container {
                            ui.ctx()
                                .data_mut(|d| d.insert_temp(persist_id, new_title.clone()));
                            self.tree_actions
                                .push(TreeAction::RenameContainer(tile_id, new_title.clone()));
                        } else {
                            self.tree_actions
                                .push(TreeAction::RenamePane(tile_id, new_title.clone()));
                        }
                    }

                    galley = egui::WidgetText::from(new_title).into_galley(
                        ui,
                        Some(egui::TextWrapMode::Extend),
                        f32::INFINITY,
                        font_id.clone(),
                    );

                    self.paint_tab_title(ui, text_rect, &galley, text_color, dot_color);
                } else {
                    ui.ctx().data_mut(|d| d.insert_temp(edit_buf_id, buf));
                    if !resp.has_focus() {
                        resp.request_focus();
                    }
                }
            } else {
                self.paint_tab_title(ui, text_rect, &galley, text_color, dot_color);
            }

            ui.add_space(-3.0 * x_margin);
            let is_hovered = response.hovered() || response.has_focus();
            let close_response = ui.add(
                EImageButton::new(self.icons.close)
                    .scale(1.3, 1.3)
                    .image_tint(if is_hovered {
                        match tab_state {
                            TabState::Inactive => with_opacity(scheme.text_primary, 0.5),
                            TabState::Selected => scheme.text_primary,
                        }
                    } else {
                        colors::TRANSPARENT
                    })
                    .bg_color(colors::TRANSPARENT)
                    .hovered_bg_color(colors::TRANSPARENT),
            );
            if close_response.clicked() {
                self.tree_actions.push(TreeAction::DeleteTab(tile_id));
            }

            ui.painter().hline(
                rect.x_range(),
                rect.top(),
                egui::Stroke::new(1.0_f32, scheme.border_primary),
            );
            ui.painter().hline(
                rect.x_range(),
                rect.bottom(),
                egui::Stroke::new(1.0_f32, scheme.border_primary),
            );

            // Draw separator lines on both sides of each tab
            ui.painter().vline(
                rect.left(),
                rect.y_range(),
                egui::Stroke::new(1.0_f32, scheme.border_primary),
            );
            ui.painter().vline(
                rect.right(),
                rect.y_range(),
                egui::Stroke::new(1.0_f32, scheme.border_primary),
            );
        }

        // Context menu on right-click
        let inspector_visible = self.inspector_visible;
        let context_menu = response.context_menu(|ui| {
            let scheme = get_scheme();
            ui.style_mut().spacing.item_spacing = egui::vec2(0.0, 4.0);
            ui.style_mut().visuals.widgets.hovered.bg_fill = scheme.highlight;
            ui.style_mut().visuals.widgets.hovered.fg_stroke =
                egui::Stroke::new(1.0_f32, scheme.text_primary);
            ui.style_mut().visuals.widgets.inactive.bg_fill = colors::TRANSPARENT;
            ui.style_mut().visuals.widgets.inactive.fg_stroke =
                egui::Stroke::new(1.0_f32, scheme.text_primary.opacity(0.5));

            egui::Frame::NONE
                .inner_margin(egui::Margin::same(10))
                .show(ui, |ui| {
                    ui.set_min_width(140.0);
                    let inspector_label = if inspector_visible {
                        "Hide Inspector"
                    } else {
                        "Show Inspector"
                    };
                    if ui.button(inspector_label).clicked() {
                        if inspector_visible {
                            self.tree_actions.push(TreeAction::HideInspector);
                        } else {
                            self.tree_actions.push(TreeAction::OpenInspector(tile_id));
                        }
                        ui.close();
                    }
                    if ui.button("Rename Tab").clicked() {
                        self.tree_actions.push(TreeAction::StartRenaming(tile_id));
                        ui.close();
                    }
                });
        });
        if context_menu
            .as_ref()
            .is_some_and(|inner| inner.response.contains_pointer())
        {
            super::mark_egui_popup_hovered(ui.ctx());
        }

        self.on_tab_button(tiles, tile_id, response)
    }

    fn on_tab_button(
        &mut self,
        _tiles: &mut Tiles<Pane>,
        tile_id: TileId,
        button_response: egui::Response,
    ) -> egui::Response {
        if button_response.middle_clicked() && !self.read_only {
            self.tree_actions.push(TreeAction::DeleteTab(tile_id));
        } else if button_response.clicked() {
            self.tree_actions.push(TreeAction::SelectTile(tile_id));
        }
        // Note: double-click is handled in tab_ui for renaming.
        button_response
    }

    fn tab_bar_height(&self, _style: &egui::Style) -> f32 {
        32.0
    }

    fn tab_bar_color(&self, _visuals: &egui::Visuals) -> Color32 {
        get_scheme().bg_secondary
    }

    fn simplification_options(&self) -> egui_tiles::SimplificationOptions {
        // Telemetry mode: allow singleton Tabs to collapse so graph panes sit
        // directly in splits (no tab chrome / +). Multi-child Tabs (e.g. Strake
        // cams) stay. Overlay titles replace graph tab labels.
        let telemetry_mode = self
            .world
            .get_resource::<super::timeline::TelemetryMode>()
            .is_some_and(|m| m.0);
        egui_tiles::SimplificationOptions {
            prune_empty_tabs: true,
            all_panes_must_have_tabs: !telemetry_mode,
            join_nested_linear_containers: true,
            prune_single_child_tabs: true,
            ..Default::default()
        }
    }

    fn drag_preview_stroke(&self, _visuals: &Visuals) -> Stroke {
        Stroke::new(1.0_f32, get_scheme().text_primary)
    }

    fn drag_preview_color(&self, _visuals: &Visuals) -> Color32 {
        colors::with_opacity(get_scheme().text_primary, 0.6)
    }

    fn drag_ui(&mut self, tiles: &Tiles<Pane>, ui: &mut Ui, tile_id: TileId) {
        let mut frame = egui::Frame::popup(ui.style());
        frame.fill = get_scheme().text_primary;
        frame.corner_radius = CornerRadius::ZERO;
        frame.stroke = Stroke::NONE;
        frame.shadow = egui::epaint::Shadow::NONE;
        frame.show(ui, |ui| {
            let text = match tiles.get(tile_id) {
                Some(Tile::Container(_)) => {
                    if let Some(t) = self.container_titles.get(&tile_id) {
                        egui::WidgetText::from(t.clone())
                    } else {
                        self.tab_title_for_tile(tiles, tile_id)
                    }
                }
                _ => self.tab_title_for_tile(tiles, tile_id),
            };
            let text = text.text();
            ui.label(
                RichText::new(text)
                    .color(get_scheme().bg_secondary)
                    .size(11.0),
            );
        });
    }

    fn top_bar_right_ui(
        &mut self,
        tiles: &Tiles<Pane>,
        ui: &mut Ui,
        tile_id: TileId,
        tabs: &egui_tiles::Tabs,
        _scroll_offset: &mut f32,
    ) {
        if self.read_only {
            return;
        }
        if !tab_add_visible(tiles, tabs) {
            return;
        }

        let top_bar_rect = ui.available_rect_before_wrap();
        register_ui_blocker(
            self.world,
            ui,
            self.target_window,
            top_bar_rect,
            UiBlocker::TabBar,
            PointerOwnerPriority::Panel,
        );
        ui.painter().hline(
            top_bar_rect.x_range(),
            top_bar_rect.bottom(),
            egui::Stroke::new(1.0_f32, get_scheme().border_primary),
        );

        ui.style_mut().visuals.widgets.hovered.bg_stroke = Stroke::NONE;
        ui.style_mut().visuals.widgets.active.bg_stroke = Stroke::NONE;
        ui.add_space(5.0);
        let resp = ui.add(EImageButton::new(self.icons.add).scale(1.4, 1.4));
        if resp.clicked() {
            let mut layout = SystemState::<TileLayout>::new(self.world);
            let mut layout = layout.params_mut(self.world);
            layout
                .cmd_palette_state
                .open_page_for_window(Some(self.target_window), move || {
                    palette_items::create_tiles(tile_id)
                });
        }
    }
}

#[derive(SystemParam)]
pub struct TileSystem<'w, 's> {
    contexts: EguiContexts<'w, 's>,
    images: Local<'s, images::Images>,
    window_states: Query<'w, 's, (Entity, &'static WindowId, &'static WindowState)>,
    primary_window: Single<'w, 's, Entity, With<PrimaryWindow>>,
}

impl<'w, 's> TileSystem<'w, 's> {
    fn prepare_panel_data(
        world: &mut World,
        state: &mut SystemState<Self>,
        target: Option<Entity>,
    ) -> Option<(TileIcons, bool, bool)> {
        let read_only = false;
        let params = state.params_mut(world);
        let mut contexts = params.contexts;
        let images = params.images;
        let target_id = target.unwrap_or_else(|| *params.primary_window);
        let is_empty_tile_tree = params
            .window_states
            .get(target_id)
            .map(|(_, _, s)| s.tile_state.tree_actions.is_empty() && !s.tile_state.has_content())
            .ok()?;

        let icons = TileIcons {
            add: contexts.add_image(EguiTextureHandle::Weak(images.icon_add.id())),
            close: contexts.add_image(EguiTextureHandle::Weak(images.icon_close.id())),
            scrub: contexts.add_image(EguiTextureHandle::Weak(images.icon_scrub.id())),
            tile_3d_viewer: contexts
                .add_image(EguiTextureHandle::Weak(images.icon_tile_3d_viewer.id())),
            tile_graph: contexts.add_image(EguiTextureHandle::Weak(images.icon_tile_graph.id())),
            subtract: contexts.add_image(EguiTextureHandle::Weak(images.icon_subtract.id())),
            chart: contexts.add_image(EguiTextureHandle::Weak(images.icon_chart.id())),
            setting: contexts.add_image(EguiTextureHandle::Weak(images.icon_setting.id())),
            search: contexts.add_image(EguiTextureHandle::Weak(images.icon_search.id())),
            chevron: contexts.add_image(EguiTextureHandle::Weak(images.icon_chevron_right.id())),
            plot: contexts.add_image(EguiTextureHandle::Weak(images.icon_plot.id())),
            viewport: contexts.add_image(EguiTextureHandle::Weak(images.icon_viewport.id())),
            container: contexts.add_image(EguiTextureHandle::Weak(images.icon_container.id())),
            entity: contexts.add_image(EguiTextureHandle::Weak(images.icon_entity.id())),
        };

        Some((icons, is_empty_tile_tree, read_only))
    }

    fn render_panel_contents(
        world: &mut World,
        ui: &mut egui::Ui,
        target: Option<Entity>,
        icons: TileIcons,
        is_empty_tile_tree: bool,
        read_only: bool,
    ) {
        const SIDEBAR_DEFAULT_WIDTH: f32 = 200.0;
        const SIDEBAR_MIN_WIDTH: f32 = 100.0;
        const SIDEBAR_MAX_WIDTH: f32 = 400.0;

        let target_window = match target {
            Some(t) => t,
            None => {
                let Ok(primary) = world
                    .query_filtered::<Entity, With<PrimaryWindow>>()
                    .single(world)
                else {
                    return;
                };
                primary
            }
        };

        // Get sidebar visibility state
        let (left_sidebar_visible, right_sidebar_visible) = {
            let mut query = world.query::<&WindowState>();
            if let Ok(window_state) = query.get(world, target_window) {
                (
                    window_state.ui_state.left_sidebar_visible,
                    window_state.ui_state.right_sidebar_visible,
                )
            } else {
                (false, false)
            }
        };

        let show_empty_overlay = is_empty_tile_tree && !read_only;

        egui_material_icons::initialize(ui.ctx());

        if let Some(mut input_owners) = world.get_resource_mut::<UiInputOwners>() {
            input_owners.begin_window(target_window);
        }

        let toolbar_rect = egui::Rect::from_min_size(
            ui.available_rect_before_wrap().min,
            vec2(ui.available_width(), 32.0),
        );
        register_ui_blocker(
            world,
            ui,
            target_window,
            toolbar_rect,
            UiBlocker::OtherPanel,
            PointerOwnerPriority::Panel,
        );

        let toolbar_action =
            render_sidebar_toolbar(ui, left_sidebar_visible, right_sidebar_visible);

        if let Some(action) = toolbar_action {
            match action {
                ToolbarAction::LeftSidebar | ToolbarAction::RightSidebar => {
                    let mut query = world.query::<&mut WindowState>();
                    if let Ok(mut window_state) = query.get_mut(world, target_window) {
                        match action {
                            ToolbarAction::LeftSidebar => {
                                window_state.ui_state.left_sidebar_visible =
                                    !window_state.ui_state.left_sidebar_visible;
                            }
                            ToolbarAction::RightSidebar => {
                                window_state.ui_state.right_sidebar_visible =
                                    !window_state.ui_state.right_sidebar_visible;
                            }
                            ToolbarAction::Theme => unreachable!(),
                        }
                    }
                }
                ToolbarAction::Theme => {
                    let current = colors::current_selection();
                    let is_dark = current.mode.eq_ignore_ascii_case("dark");
                    let new_mode = if is_dark { "light" } else { "dark" };
                    if colors::scheme_supports_mode(&current.scheme, new_mode) {
                        colors::apply_scheme_and_mode(&current.scheme, new_mode);
                        super::theme::set_theme(ui.ctx());
                        // Update descriptor.mode on all windows so schematic saving persists the correct theme
                        let mut query = world.query::<&mut WindowState>();
                        for mut state in query.iter_mut(world) {
                            state.descriptor.mode = Some(new_mode.to_string());
                        }
                    }
                }
            }
        }

        // Left sidebar - Hierarchy (only if visible)
        if left_sidebar_visible {
            egui::Panel::left("hierarchy_sidebar")
                .default_size(SIDEBAR_DEFAULT_WIDTH)
                .size_range(SIDEBAR_MIN_WIDTH..=SIDEBAR_MAX_WIDTH)
                .resizable(true)
                .frame(Frame {
                    fill: get_scheme().bg_primary,
                    ..Default::default()
                })
                .show_inside(ui, |ui| {
                    register_ui_blocker(
                        world,
                        ui,
                        target_window,
                        ui.max_rect(),
                        UiBlocker::OtherPanel,
                        PointerOwnerPriority::Panel,
                    );
                    let hierarchy_icons = Hierarchy {
                        search: icons.search,
                        entity: icons.entity,
                        chevron: icons.chevron,
                    };
                    ui.add_widget_with::<HierarchyContent>(
                        world,
                        "hierarchy_sidebar_content",
                        (hierarchy_icons, target_window),
                    );
                });
        }

        // Right sidebar - Inspector (only if visible)
        if right_sidebar_visible {
            egui::Panel::right("inspector_sidebar")
                .default_size(SIDEBAR_DEFAULT_WIDTH)
                .size_range(SIDEBAR_MIN_WIDTH..=SIDEBAR_MAX_WIDTH)
                .resizable(true)
                .frame(Frame {
                    fill: get_scheme().bg_primary,
                    ..Default::default()
                })
                .show_inside(ui, |ui| {
                    register_ui_blocker(
                        world,
                        ui,
                        target_window,
                        ui.max_rect(),
                        UiBlocker::Inspector,
                        PointerOwnerPriority::Panel,
                    );
                    let inspector_icons = InspectorIcons {
                        chart: icons.chart,
                        subtract: icons.subtract,
                        setting: icons.setting,
                        search: icons.search,
                    };
                    ui.add_widget_with::<InspectorContent>(
                        world,
                        "inspector_sidebar_content",
                        (inspector_icons, true, target_window),
                    );
                });
        }

        ui.add_widget_with::<TileLayout>(
            world,
            "tile_layout",
            TileLayoutArgs {
                icons,
                window: target,
                read_only,
                show_empty_overlay,
            },
        );
    }
}

impl WidgetSystem for TileSystem<'_, '_> {
    type Args = Option<Entity>;
    type Output = ();

    fn ui_system(
        world: &mut World,
        state: &mut SystemState<Self>,
        ui: &mut egui::Ui,
        target: Self::Args,
    ) {
        let Some((icons, is_empty_tile_tree, read_only)) =
            Self::prepare_panel_data(world, state, target)
        else {
            return;
        };

        let fill_color = if is_empty_tile_tree {
            get_scheme().bg_secondary
        } else {
            colors::TRANSPARENT
        };

        egui::CentralPanel::default()
            .frame(Frame {
                fill: fill_color,
                ..Default::default()
            })
            .show_inside(ui, |ui| {
                Self::render_panel_contents(
                    world,
                    ui,
                    target,
                    icons.clone(),
                    is_empty_tile_tree,
                    read_only,
                );
            });
    }
}

impl RootWidgetSystem for TileSystem<'_, '_> {
    type Args = Option<Entity>;
    type Output = ();

    fn ctx_system(
        world: &mut World,
        state: &mut SystemState<Self>,
        ctx: &mut egui::Context,
        target: Self::Args,
    ) {
        // Update theme for secondary windows to reflect color scheme changes
        if target.is_some() {
            super::theme::set_theme(ctx);
        }

        let Some((icons, is_empty_tile_tree, read_only)) =
            Self::prepare_panel_data(world, state, target)
        else {
            return;
        };

        let fill_color = if is_empty_tile_tree {
            get_scheme().bg_secondary
        } else {
            colors::TRANSPARENT
        };

        #[cfg(target_os = "macos")]
        let frame = {
            let mut frame = Frame {
                fill: fill_color,
                ..Default::default()
            };
            if target.is_some() {
                // Leave room for the native titlebar controls on secondary windows.
                frame.inner_margin.top = 32;
            }
            frame
        };
        #[cfg(not(target_os = "macos"))]
        let frame = Frame {
            fill: fill_color,
            ..Default::default()
        };

        let central = egui::CentralPanel::default().frame(frame);

        super::utils::show_central_panel(central, ctx, |ui| {
            Self::render_panel_contents(
                world,
                ui,
                target,
                icons.clone(),
                is_empty_tile_tree,
                read_only,
            );
        });
    }
}

#[derive(SystemParam)]
pub struct TileLayoutEmpty<'w, 's> {
    cmd_palette_state: ResMut<'w, CommandPaletteState>,
    primary_window: Query<'w, 's, Entity, With<PrimaryWindow>>,
}

#[derive(Clone)]
pub struct TileLayoutEmptyArgs {
    pub icons: TileIcons,
    pub window: Option<Entity>,
}

impl WidgetSystem for TileLayoutEmpty<'_, '_> {
    type Args = TileLayoutEmptyArgs;
    type Output = ();

    fn ui_system(
        world: &mut World,
        state: &mut SystemState<Self>,
        ui: &mut egui::Ui,
        args: Self::Args,
    ) {
        let TileLayoutEmptyArgs { icons, window } = args;

        let window_size = window
            .and_then(|window_entity| world.get::<Window>(window_entity))
            .map(|window| window.resolution.size());
        let window_rect = window_size.and_then(|size| {
            if size.x > 0.0 && size.y > 0.0 {
                Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(size.x, size.y),
                ))
            } else {
                None
            }
        });
        let max_rect = ui.max_rect();
        let layout_rect = match window_rect {
            Some(rect)
                if max_rect.width() > rect.width() * 1.5
                    || max_rect.height() > rect.height() * 1.5 =>
            {
                rect
            }
            _ => max_rect,
        };

        // Creatable panels shown on the empty layout, laid out as a centred
        // grid (rows of PER_ROW) so the list can grow without overflowing.
        type ItemFactory = fn(Option<TileId>) -> palette_items::PaletteItem;
        const BUTTONS: [(&str, &str, ItemFactory); 6] = [
            ("Viewport", "3D Output", palette_items::create_viewport),
            ("Graph", "Point Graph", palette_items::create_graph),
            ("Monitor", "Component Values", palette_items::create_monitor),
            (
                "Position Gauge",
                "Geo Position",
                palette_items::create_geo_position_gauge,
            ),
            (
                "Orientation Gauge",
                "Attitude Gimbal",
                palette_items::create_orientation_gauge,
            ),
            (
                "Horizon Gauge",
                "Artificial Horizon",
                palette_items::create_horizon_gauge,
            ),
        ];
        const PER_ROW: usize = 3;
        let rows = BUTTONS.len().div_ceil(PER_ROW);

        let button_height = 130.0;
        let base_button_width: f32 = 210.0;
        let base_button_spacing: f32 = 20.0;
        let button_spacing = base_button_spacing.min((layout_rect.width() / 6.0).max(0.0));
        let max_button_width = ((layout_rect.width() - 2.0 * button_spacing) / PER_ROW as f32
            - button_spacing)
            .max(0.0);
        let button_width = max_button_width.min(base_button_width);
        let desired_size = egui::vec2(
            button_width * PER_ROW as f32 + button_spacing * (PER_ROW - 1) as f32,
            button_height * rows as f32 + button_spacing * (rows - 1) as f32,
        );

        let mut state_mut = state.params_mut(world);
        let target_window = window.or_else(|| state_mut.primary_window.iter().next());

        ui.scope_builder(
            UiBuilder::new().max_rect(egui::Rect::from_center_size(
                layout_rect.center(),
                desired_size,
            )),
            |ui| {
                ui.vertical(|ui| {
                    ui.style_mut().spacing.item_spacing =
                        egui::vec2(button_spacing, button_spacing);
                    for row in BUTTONS.chunks(PER_ROW) {
                        ui.horizontal(|ui| {
                            // Centre a shorter last row under the full ones.
                            let row_width = button_width * row.len() as f32
                                + button_spacing * (row.len() - 1) as f32;
                            ui.add_space((desired_size.x - row_width) / 2.0);
                            for (title, description, factory) in row {
                                let btn = ui.add(
                                    ETileButton::new(*title, icons.add)
                                        .description(*description)
                                        .width(button_width)
                                        .height(button_height),
                                );
                                if btn.clicked() {
                                    state_mut
                                        .cmd_palette_state
                                        .open_for_window(target_window, factory(None));
                                }
                            }
                        });
                    }
                });
            },
        );
    }
}

#[derive(SystemParam)]
pub struct TileLayout<'w, 's> {
    commands: Commands<'w, 's>,
    asset_server: Res<'w, AssetServer>,
    meshes: ResMut<'w, Assets<Mesh>>,
    materials: ResMut<'w, Assets<StandardMaterial>>,
    render_layer_alloc: ResMut<'w, RenderLayerAllocator>,
    primary_window: Single<'w, 's, Entity, With<PrimaryWindow>>,
    cmd_palette_state: ResMut<'w, CommandPaletteState>,
    eql_ctx: Res<'w, EqlContext>,
    geo_context: Res<'w, bevy_geo_frames::GeoContext>,
    tile_param: crate::ui::command_palette::palette_items::TileParam<'w, 's>,
    graph_states: Query<'w, 's, &'static mut GraphState>,
    query_plots: Query<'w, 's, &'static mut QueryPlotData>,
    query_tables: Query<'w, 's, &'static mut QueryTableData>,
    action_tiles: Query<'w, 's, &'static mut ActionTile>,
    // Optional: missing/duplicate root must not invalidate tile UI.
    monitor_root: Option<Single<'w, 's, Entity, With<MonitorsRoot>>>,
}

#[derive(Clone)]
pub struct TileLayoutArgs {
    pub icons: TileIcons,
    pub window: Option<Entity>,
    pub read_only: bool,
    pub show_empty_overlay: bool,
}

impl WidgetSystem for TileLayout<'_, '_> {
    type Args = TileLayoutArgs;
    type Output = ();

    fn ui_system(
        world: &mut World,
        state: &mut SystemState<Self>,
        ui: &mut egui::Ui,
        args: Self::Args,
    ) {
        let TileLayoutArgs {
            icons,
            window,
            read_only,
            show_empty_overlay,
        } = args;

        let target_window = {
            let state_mut = state.params_mut(world);
            window.unwrap_or(*state_mut.primary_window)
        };

        let (tree, mut tree_actions, empty_overlay_rect, overlay_icons) = {
            let (tab_diffs, container_titles, mut tree, inspector_visible) = {
                let mut state_mut = state.params_mut(world);
                let Some(mut window_state) = state_mut.tile_param.target_state(Some(target_window))
                else {
                    return;
                };
                let inspector_visible = window_state.ui_state.right_sidebar_visible;
                let tile_state = &mut window_state.tile_state;
                let empty_tree = egui_tiles::Tree::empty(tile_state.tree_id);
                (
                    std::mem::take(&mut tile_state.tree_actions),
                    tile_state.container_titles.clone(),
                    std::mem::replace(&mut tile_state.tree, empty_tree),
                    inspector_visible,
                )
            };
            let overlay_icons = icons.clone();
            let panes_in_tabs = tiles_in_tabs(&tree.tiles);
            let telemetry_mode = world
                .get_resource::<super::timeline::TelemetryMode>()
                .is_some_and(|m| m.0);
            let mut behavior = TreeBehavior {
                icons,
                // This world here makes getting ui_state difficult.
                world,
                tree_actions: tab_diffs,
                container_titles,
                read_only,
                target_window,
                inspector_visible,
                panes_in_tabs,
                telemetry_mode,
            };
            tree.ui(&mut behavior, ui);

            // Ensure all Tabs containers have an active tab after drag/drop operations
            for (_id, tile) in tree.tiles.iter_mut() {
                if let Tile::Container(Container::Tabs(tabs)) = tile
                    && !tabs.children.is_empty()
                {
                    // If no active tab or active tab is not in children, select the first child
                    let needs_active =
                        tabs.active.is_none() || !tabs.children.contains(&tabs.active.unwrap());
                    if needs_active {
                        tabs.active = tabs.children.first().copied();
                    }
                }
            }

            let empty_overlay_rect = if show_empty_overlay {
                main_content_rect(&tree).or_else(|| Some(ui.max_rect()))
            } else {
                None
            };
            let TreeBehavior { tree_actions, .. } = behavior;
            (tree, tree_actions, empty_overlay_rect, overlay_icons)
        };

        {
            let mut state_mut = state.params_mut(world);
            let Some(mut window_state) = state_mut.tile_param.target_state(Some(target_window))
            else {
                return;
            };
            let WindowState {
                tile_state,
                ui_state,
                ..
            } = &mut *window_state;
            let _ = std::mem::replace(&mut tile_state.tree, tree);

            for diff in tree_actions.drain(..) {
                if read_only && !matches!(diff, TreeAction::SelectTile(_)) {
                    continue;
                }
                match diff {
                    TreeAction::DeleteTab(tile_id) => {
                        if read_only {
                            continue;
                        }
                        if tile_state.tree.tiles.get(tile_id).is_none() {
                            continue;
                        }

                        // Find a sibling to select if the deleted tile was active
                        let sibling_to_select =
                            tile_state.tree.tiles.iter().find_map(|(parent_id, tile)| {
                                if let Tile::Container(Container::Tabs(tabs)) = tile
                                    && tabs.active == Some(tile_id)
                                    && tabs.children.contains(&tile_id)
                                {
                                    // Find a sibling that's not the one being deleted
                                    let sibling = tabs
                                        .children
                                        .iter()
                                        .find(|&&child| child != tile_id)
                                        .copied();
                                    sibling.map(|s| (*parent_id, s))
                                } else {
                                    None
                                }
                            });

                        tile_state.despawn_tile(tile_id, &mut state_mut.commands);
                        tile_state.tree.remove_recursively(tile_id);

                        // Select the sibling if we found one
                        if let Some((parent_id, sibling_id)) = sibling_to_select
                            && let Some(Tile::Container(Container::Tabs(tabs))) =
                                tile_state.tree.tiles.get_mut(parent_id)
                        {
                            tabs.set_active(sibling_id);
                        }

                        if tile_state.has_content() {
                            tile_state
                                .tree
                                .simplify(&egui_tiles::SimplificationOptions {
                                    prune_empty_tabs: true,
                                    prune_single_child_tabs: false,
                                    all_panes_must_have_tabs: true,
                                    join_nested_linear_containers: true,
                                    ..Default::default()
                                });
                        }
                    }
                    TreeAction::AddViewport(parent_tile_id) => {
                        if read_only {
                            continue;
                        }
                        let viewport = Viewport::default();
                        let label = viewport_label(&viewport);
                        let viewport_pane = ViewportPane::spawn(
                            &mut state_mut.commands,
                            &state_mut.asset_server,
                            &mut state_mut.meshes,
                            &mut state_mut.materials,
                            &mut state_mut.render_layer_alloc,
                            &state_mut.eql_ctx.0,
                            &state_mut.geo_context,
                            &viewport,
                            label,
                        );

                        if let Some(tile_id) = tile_state.insert_tile(
                            Tile::Pane(Pane::Viewport(viewport_pane)),
                            parent_tile_id,
                            true,
                        ) {
                            tile_state.tree.make_active(|id, _| id == tile_id);
                        }
                    }
                    TreeAction::AddGraph(parent_tile_id, graph_bundle) => {
                        if read_only {
                            continue;
                        }
                        let graph_bundle = if let Some(graph_bundle) = *graph_bundle {
                            graph_bundle
                        } else {
                            let graph_label = graph_label(&Graph::default());
                            GraphBundle::new(
                                &mut state_mut.render_layer_alloc,
                                BTreeMap::default(),
                                graph_label.clone(),
                            )
                        };
                        let tab_label = graph_bundle.graph_state.label.clone();
                        let graph_id = state_mut.commands.spawn(graph_bundle).id();
                        let graph = GraphPane::new(graph_id, tab_label);
                        let pane = Pane::Graph(graph);

                        if let Some(tile_id) =
                            tile_state.insert_tile(Tile::Pane(pane), parent_tile_id, true)
                        {
                            ui_state.selected_object = SelectedObject::Graph { graph_id };
                            tile_state.tree.make_active(|id, _| id == tile_id);
                            tile_state.graphs.insert(tile_id, graph_id);
                        }
                    }
                    TreeAction::AddMonitor(parent_tile_id, eql) => {
                        if read_only {
                            continue;
                        }
                        let mut entity = state_mut.commands.spawn((
                            super::monitor::MonitorData {
                                component_name: eql.clone(),
                            },
                            Name::new(eql.clone()),
                        ));
                        if let Some(root) = state_mut.monitor_root.as_ref() {
                            entity.insert(ChildOf(**root));
                        }
                        let entity = entity.id();
                        let monitor = MonitorPane::new(entity, eql.clone());

                        let pane = Pane::Monitor(monitor);
                        if let Some(tile_id) =
                            tile_state.insert_tile(Tile::Pane(pane), parent_tile_id, true)
                        {
                            ui_state.selected_object =
                                SelectedObject::Monitor { monitor_id: entity };
                            tile_state.tree.make_active(|id, _| id == tile_id);
                        }
                    }
                    TreeAction::AddGeoPositionGauge(parent_tile_id, eql) => {
                        if read_only {
                            continue;
                        }
                        // Inherit schematic `coordinate` (same as omitting KDL `source`).
                        let entity = state_mut
                            .commands
                            .spawn((
                                super::gauges::GeoPositionGaugeData::new(
                                    None,
                                    impeller_wkt::DisplayFrame::default(),
                                ),
                                super::gauges::EqlBinding::new(eql),
                            ))
                            .id();
                        let pane = Pane::GeoPositionGauge(GaugePane::new(entity, None));
                        if let Some(tile_id) =
                            tile_state.insert_tile(Tile::Pane(pane), parent_tile_id, true)
                        {
                            ui_state.selected_object =
                                SelectedObject::GeoPositionGauge { gauge_id: entity };
                            tile_state.tree.make_active(|id, _| id == tile_id);
                        }
                    }
                    TreeAction::AddOrientationGauge(parent_tile_id, eql) => {
                        if read_only {
                            continue;
                        }
                        let entity = state_mut
                            .commands
                            .spawn((
                                super::gauges::OrientationGaugeData::new(None, None),
                                super::gauges::EqlBinding::new(eql),
                            ))
                            .id();
                        let pane = Pane::OrientationGauge(GaugePane::new(entity, None));
                        if let Some(tile_id) =
                            tile_state.insert_tile(Tile::Pane(pane), parent_tile_id, true)
                        {
                            ui_state.selected_object =
                                SelectedObject::OrientationGauge { gauge_id: entity };
                            tile_state.tree.make_active(|id, _| id == tile_id);
                        }
                    }
                    TreeAction::AddHorizonGauge(parent_tile_id, eql) => {
                        if read_only {
                            continue;
                        }
                        let entity = state_mut
                            .commands
                            .spawn((
                                super::gauges::HorizonGaugeData::new(None),
                                super::gauges::EqlBinding::new(eql),
                            ))
                            .id();
                        let pane = Pane::HorizonGauge(GaugePane::new(entity, None));
                        if let Some(tile_id) =
                            tile_state.insert_tile(Tile::Pane(pane), parent_tile_id, true)
                        {
                            ui_state.selected_object =
                                SelectedObject::HorizonGauge { gauge_id: entity };
                            tile_state.tree.make_active(|id, _| id == tile_id);
                        }
                    }
                    TreeAction::AddVideoStream(parent_tile_id, msg_name, name) => {
                        if read_only {
                            continue;
                        }
                        let msg_id = impeller::types::msg_id(&msg_name);
                        let entity = state_mut
                            .commands
                            .spawn((
                                super::video_stream::VideoStream {
                                    msg_id,
                                    msg_name,
                                    ..Default::default()
                                },
                                bevy::ui::Node {
                                    position_type: PositionType::Absolute,
                                    ..Default::default()
                                },
                                bevy::prelude::ImageNode {
                                    image_mode: NodeImageMode::Stretch,
                                    ..Default::default()
                                },
                                VideoDecoderHandle::default(),
                                VideoFrameCache::default(),
                            ))
                            .id();
                        let pane = Pane::VideoStream(super::video_stream::VideoStreamPane {
                            entity,
                            name: name.clone(),
                        });
                        if let Some(tile_id) =
                            tile_state.insert_tile(Tile::Pane(pane), parent_tile_id, true)
                        {
                            tile_state.tree.make_active(|id, _| id == tile_id);
                        }
                    }
                    TreeAction::AddLogStream(parent_tile_id, msg_name, name) => {
                        if read_only {
                            continue;
                        }
                        let msg_id = impeller::types::msg_id(&msg_name);
                        let entity = state_mut
                            .commands
                            .spawn((
                                super::log_stream::LogStreamState {
                                    msg_id,
                                    msg_name,
                                    ..Default::default()
                                },
                                super::log_stream::LogCache::default(),
                            ))
                            .id();
                        let pane = Pane::LogStream(super::log_stream::LogStreamPane {
                            entity,
                            name: name.clone(),
                        });
                        if let Some(tile_id) =
                            tile_state.insert_tile(Tile::Pane(pane), parent_tile_id, true)
                        {
                            tile_state.tree.make_active(|id, _| id == tile_id);
                        }
                    }
                    TreeAction::SelectTile(tile_id) => {
                        tile_state.tree.make_active(|id, _| id == tile_id);

                        if let Some(egui_tiles::Tile::Pane(pane)) =
                            tile_state.tree.tiles.get(tile_id)
                        {
                            match pane {
                                Pane::Graph(graph) => {
                                    ui_state.selected_object =
                                        SelectedObject::Graph { graph_id: graph.id };
                                }
                                Pane::QueryPlot(plot) => {
                                    ui_state.selected_object = SelectedObject::Graph {
                                        graph_id: plot.entity,
                                    };
                                }
                                Pane::Monitor(monitor) => {
                                    ui_state.selected_object = SelectedObject::Monitor {
                                        monitor_id: monitor.entity,
                                    };
                                }
                                Pane::GeoPositionGauge(gauge) => {
                                    ui_state.selected_object = SelectedObject::GeoPositionGauge {
                                        gauge_id: gauge.entity,
                                    };
                                }
                                Pane::OrientationGauge(gauge) => {
                                    ui_state.selected_object = SelectedObject::OrientationGauge {
                                        gauge_id: gauge.entity,
                                    };
                                }
                                Pane::HorizonGauge(gauge) => {
                                    ui_state.selected_object = SelectedObject::HorizonGauge {
                                        gauge_id: gauge.entity,
                                    };
                                }
                                Pane::QueryTable(table) => {
                                    ui_state.selected_object = SelectedObject::QueryTable {
                                        table_id: table.entity,
                                    };
                                }
                                Pane::DataOverview(_) => {
                                    ui_state.selected_object = SelectedObject::DataOverview;
                                }
                                Pane::Viewport(viewport) => {
                                    if let Some(camera) = viewport.camera {
                                        ui_state.selected_object = SelectedObject::Viewport {
                                            camera,
                                            title: viewport.name.clone(),
                                        };
                                    }
                                }
                                Pane::VideoStream(video_stream) => {
                                    ui_state.selected_object = SelectedObject::SensorCamera {
                                        stream: video_stream.entity,
                                        title: video_stream.name.clone(),
                                    };
                                }
                                _ => {}
                            }
                        }
                    }
                    TreeAction::OpenInspector(tile_id) => {
                        tile_state.tree.make_active(|id, _| id == tile_id);

                        if let Some(egui_tiles::Tile::Pane(pane)) =
                            tile_state.tree.tiles.get(tile_id)
                        {
                            match pane {
                                Pane::Graph(graph) => {
                                    ui_state.selected_object =
                                        SelectedObject::Graph { graph_id: graph.id };
                                }
                                Pane::QueryPlot(plot) => {
                                    ui_state.selected_object = SelectedObject::Graph {
                                        graph_id: plot.entity,
                                    };
                                }
                                Pane::Monitor(monitor) => {
                                    ui_state.selected_object = SelectedObject::Monitor {
                                        monitor_id: monitor.entity,
                                    };
                                }
                                Pane::GeoPositionGauge(gauge) => {
                                    ui_state.selected_object = SelectedObject::GeoPositionGauge {
                                        gauge_id: gauge.entity,
                                    };
                                }
                                Pane::OrientationGauge(gauge) => {
                                    ui_state.selected_object = SelectedObject::OrientationGauge {
                                        gauge_id: gauge.entity,
                                    };
                                }
                                Pane::HorizonGauge(gauge) => {
                                    ui_state.selected_object = SelectedObject::HorizonGauge {
                                        gauge_id: gauge.entity,
                                    };
                                }
                                Pane::QueryTable(table) => {
                                    ui_state.selected_object = SelectedObject::QueryTable {
                                        table_id: table.entity,
                                    };
                                }
                                Pane::DataOverview(_) => {
                                    ui_state.selected_object = SelectedObject::DataOverview;
                                }
                                Pane::Viewport(viewport) => {
                                    if let Some(camera) = viewport.camera {
                                        ui_state.selected_object = SelectedObject::Viewport {
                                            camera,
                                            title: viewport.name.clone(),
                                        };
                                    }
                                }
                                Pane::VideoStream(video_stream) => {
                                    ui_state.selected_object = SelectedObject::SensorCamera {
                                        stream: video_stream.entity,
                                        title: video_stream.name.clone(),
                                    };
                                }
                                _ => {}
                            }
                            ui_state.right_sidebar_visible = true;
                        }
                    }
                    TreeAction::HideInspector => {
                        ui_state.right_sidebar_visible = false;
                    }
                    TreeAction::StartRenaming(tile_id) => {
                        // Signal that this tile should start editing next frame
                        ui.ctx().data_mut(|d| {
                            d.insert_temp(egui::Id::new(("start_renaming_signal", tile_id)), true)
                        });
                    }
                    TreeAction::AddActionTile(parent_tile_id, button_name, lua_code) => {
                        let name = button_name.clone();
                        let entity = state_mut
                            .commands
                            .spawn(super::actions::ActionTile {
                                button_name,
                                lua: lua_code,
                                status: Default::default(),
                            })
                            .id();
                        let pane = Pane::ActionTile(ActionTilePane { entity, name });
                        if let Some(tile_id) =
                            tile_state.insert_tile(Tile::Pane(pane), parent_tile_id, true)
                        {
                            tile_state.tree.make_active(|id, _| id == tile_id);
                        }
                    }
                    TreeAction::AddQueryTable(parent_tile_id) => {
                        let entity = state_mut.commands.spawn(QueryTableData::default()).id();
                        let pane = Pane::QueryTable(QueryTablePane {
                            entity,
                            name: "Query Table".to_string(),
                        });
                        if let Some(tile_id) =
                            tile_state.insert_tile(Tile::Pane(pane), parent_tile_id, true)
                        {
                            ui_state.selected_object =
                                SelectedObject::QueryTable { table_id: entity };
                            tile_state.tree.make_active(|id, _| id == tile_id);
                        }
                    }
                    TreeAction::AddQueryPlot(parent_tile_id) => {
                        let graph_bundle = GraphBundle::new(
                            &mut state_mut.render_layer_alloc,
                            BTreeMap::default(),
                            "Query Plot".to_string(),
                        );
                        let entity = state_mut
                            .commands
                            .spawn(QueryPlotData::default())
                            .insert(graph_bundle)
                            .id();
                        let pane = Pane::QueryPlot(super::query_plot::QueryPlotPane {
                            entity,
                            rect: None,
                            scrub_icon: None,
                        });
                        if let Some(tile_id) =
                            tile_state.insert_tile(Tile::Pane(pane), parent_tile_id, true)
                        {
                            ui_state.selected_object = SelectedObject::Graph { graph_id: entity };
                            tile_state.tree.make_active(|id, _| id == tile_id);
                        }
                    }
                    TreeAction::AddSchematicTree(parent_tile_id) => {
                        if read_only {
                            continue;
                        }
                        let entity = state_mut
                            .commands
                            .spawn(super::schematic::tree::TreeWidgetState::default())
                            .id();
                        let pane = Pane::SchematicTree(TreePane {
                            entity,
                            name: "Tree".to_string(),
                        });
                        if let Some(tile_id) =
                            tile_state.insert_tile(Tile::Pane(pane), parent_tile_id, true)
                        {
                            tile_state.tree.make_active(|id, _| id == tile_id);
                        }
                    }
                    TreeAction::AddDataOverview(parent_tile_id) => {
                        if read_only {
                            continue;
                        }
                        let pane = Pane::DataOverview(DataOverviewPane::default());
                        if let Some(tile_id) =
                            tile_state.insert_tile(Tile::Pane(pane), parent_tile_id, true)
                        {
                            ui_state.selected_object = SelectedObject::DataOverview;
                            tile_state.tree.make_active(|id, _| id == tile_id);
                        }
                    }
                    TreeAction::RenameContainer(tile_id, title) => {
                        if read_only {
                            continue;
                        }
                        tile_state.set_container_title(tile_id, title);
                    }
                    TreeAction::RenamePane(tile_id, title) => {
                        if read_only {
                            continue;
                        }
                        let Some(tile) = tile_state.tree.tiles.get_mut(tile_id) else {
                            continue;
                        };
                        if let Tile::Pane(pane) = tile {
                            let targets = pane.set_title(&title);
                            apply_pane_title_updates(
                                &title,
                                targets,
                                &mut state_mut.graph_states,
                                &mut state_mut.query_plots,
                                &mut state_mut.query_tables,
                                &mut state_mut.action_tiles,
                            );
                        }
                    }
                }
            }
            let tiles = tile_state.tree.tiles.iter();
            let active_tiles = tile_state.tree.active_tiles();
            for (tile_id, tile) in tiles {
                let egui_tiles::Tile::Pane(pane) = tile else {
                    continue;
                };
                let visible = read_only || active_tiles.contains(tile_id);
                match pane {
                    Pane::Viewport(viewport) => {
                        let Some(cam) = viewport.camera else { continue };
                        if visible {
                            if let Ok(mut cam) = state_mut.commands.get_entity(cam) {
                                cam.try_insert(ViewportRect(viewport.rect));
                            }
                        } else if let Ok(mut cam) = state_mut.commands.get_entity(cam) {
                            cam.try_insert(ViewportRect(None));
                        }
                    }
                    Pane::SchematicTree(_) => {}
                    Pane::Graph(graph) => {
                        if visible {
                            if let Ok(mut cam) = state_mut.commands.get_entity(graph.id) {
                                cam.try_insert(ViewportRect(graph.rect));
                            }
                        } else if let Ok(mut cam) = state_mut.commands.get_entity(graph.id) {
                            cam.try_insert(ViewportRect(None));
                        }
                    }
                    Pane::Monitor(_) => {}
                    Pane::GeoPositionGauge(_)
                    | Pane::OrientationGauge(_)
                    | Pane::HorizonGauge(_) => {}
                    Pane::QueryTable(_) => {}
                    Pane::QueryPlot(query_plot) => {
                        if visible {
                            if let Ok(mut cam) = state_mut.commands.get_entity(query_plot.entity) {
                                cam.try_insert(ViewportRect(query_plot.rect));
                            }
                        } else if let Ok(mut cam) = state_mut.commands.get_entity(query_plot.entity)
                        {
                            cam.try_insert(ViewportRect(None));
                        }
                    }
                    Pane::ActionTile(_) | Pane::LogStream(_) | Pane::TelemetryPanel(_) => {}
                    Pane::VideoStream(stream) => {
                        if let Ok(mut stream) = state_mut.commands.get_entity(stream.entity) {
                            stream.try_insert(IsTileVisible(visible));
                        }
                    }

                    Pane::DataOverview(_) => {}
                }
            }
        }

        if show_empty_overlay && let Some(rect) = empty_overlay_rect {
            register_ui_blocker(
                world,
                ui,
                target_window,
                rect,
                UiBlocker::OtherPanel,
                PointerOwnerPriority::Panel,
            );
            ui.scope_builder(UiBuilder::new().max_rect(rect), |ui| {
                ui.add_widget_with::<TileLayoutEmpty>(
                    world,
                    "tile_layout_empty",
                    TileLayoutEmptyArgs {
                        icons: overlay_icons,
                        window: Some(target_window),
                    },
                );
            });
        }
    }
}

enum ToolbarAction {
    LeftSidebar,
    RightSidebar,
    Theme,
}

fn render_sidebar_toolbar(
    ui: &mut egui::Ui,
    left_visible: bool,
    right_visible: bool,
) -> Option<ToolbarAction> {
    let mut action = None;

    egui::Panel::top("sidebar_toggle_toolbar")
        .exact_size(32.0)
        .frame(Frame {
            fill: get_scheme().bg_secondary,
            stroke: egui::Stroke::new(1.0_f32, get_scheme().border_primary),
            inner_margin: egui::Margin::symmetric(8, 0),
            ..Default::default()
        })
        .show_inside(ui, |ui| {
            ui.horizontal_centered(|ui| {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let old_pad = ui.spacing().button_padding;
                    ui.style_mut().spacing.button_padding = egui::vec2(2.0, 2.0);

                    let icon_color = get_scheme().text_primary;
                    ui.visuals_mut().widgets.inactive.fg_stroke.color = icon_color;
                    ui.visuals_mut().widgets.hovered.fg_stroke.color = icon_color;
                    ui.visuals_mut().widgets.active.fg_stroke.color = icon_color;

                    let right_icon = if right_visible {
                        ICON_RIGHT_PANEL_CLOSE
                    } else {
                        ICON_RIGHT_PANEL_OPEN
                    };
                    let right_resp = icon_button(ui, right_icon);
                    if right_resp.clicked() {
                        action = Some(ToolbarAction::RightSidebar);
                    }
                    right_resp.on_hover_text(if right_visible {
                        "Hide right sidebar"
                    } else {
                        "Show right sidebar"
                    });

                    ui.add_space(4.0);

                    let left_icon = if left_visible {
                        ICON_LEFT_PANEL_CLOSE
                    } else {
                        ICON_LEFT_PANEL_OPEN
                    };
                    let left_resp = icon_button(ui, left_icon);
                    if left_resp.clicked() {
                        action = Some(ToolbarAction::LeftSidebar);
                    }
                    left_resp.on_hover_text(if left_visible {
                        "Hide left sidebar"
                    } else {
                        "Show left sidebar"
                    });

                    ui.add_space(8.0);

                    let current_mode = colors::current_selection().mode;
                    let is_dark = current_mode.eq_ignore_ascii_case("dark");
                    let theme_icon = if is_dark {
                        ICON_LIGHT_MODE
                    } else {
                        ICON_DARK_MODE
                    };
                    let theme_resp = icon_button(ui, theme_icon);
                    if theme_resp.clicked() {
                        action = Some(ToolbarAction::Theme);
                    }
                    theme_resp.on_hover_text(if is_dark {
                        "Switch to light mode"
                    } else {
                        "Switch to dark mode"
                    });

                    ui.style_mut().spacing.button_padding = old_pad;
                });
            });
        });

    action
}

pub fn shortcuts(
    key_state: Res<LogicalKeyState>,
    primary_window: Single<Entity, With<PrimaryWindow>>,
    mut window_state: Query<&mut WindowState>,
) {
    let Ok(window_state) = &mut window_state.get_mut(*primary_window) else {
        return;
    };
    let ui_state = &mut window_state.tile_state;
    if key_state.pressed(&Key::Control) && key_state.just_pressed(&Key::Tab) {
        let Some(tile_id) = ui_state.tree.root() else {
            return;
        };
        let Some(tile) = ui_state.tree.tiles.get_mut(tile_id) else {
            return;
        };
        let Tile::Container(container) = tile else {
            return;
        };

        let Container::Tabs(tabs) = container else {
            return;
        };
        let Some(active_id) = tabs.active else {
            return;
        };
        let Some(index) = tabs.children.iter().position(|x| *x == active_id) else {
            return;
        };
        let offset = if key_state.pressed(&Key::Shift) {
            -1
        } else {
            1
        };
        let new_index = if let Some(index) = index.checked_add_signed(offset) {
            index % tabs.children.len()
        } else {
            tabs.children.len() - 1
        };
        let Some(new_active_id) = tabs.children.get(new_index) else {
            return;
        };
        tabs.set_active(*new_active_id);
    }
}

#[cfg(test)]
mod initial_viewport_tests {
    use super::*;
    use bevy::math::DVec3;
    use bevy_geo_frames::{GeoContext, GeoOrigin, Present};

    #[test]
    fn unposed_ecef_viewport_starts_above_site_and_looks_at_it() {
        for present in [Present::Plane, Present::Sphere] {
            let context = GeoContext::from(GeoOrigin::new_from_degrees(45.0, 30.0, 100.0))
                .with_present(present);
            let transform = Transform::from_translation(Vec3::new(5.0, 5.0, 10.0))
                .looking_at(Vec3::ZERO, Vec3::Y);
            let mut app = App::new();
            app.add_systems(Update, crate::sync_pos);
            let entity = app
                .world_mut()
                .spawn(initial_viewport_geo_pose(
                    GeoFrame::ECEF,
                    false,
                    &transform,
                    &context,
                ))
                .id();
            app.update();
            let position = app
                .world()
                .get::<bevy_geo_frames::GeoPosition>(entity)
                .unwrap();
            let rotation = app
                .world()
                .get::<bevy_geo_frames::GeoRotation>(entity)
                .unwrap();
            let local = GeoFrame::ENU
                ._M_(&GeoFrame::ECEF, &context)
                .transform_point3(position.1);
            assert!((local - DVec3::new(5.0, 5.0, 10.0)).length() < 1e-8);
            let site = bevy_geo_frames::GeoPosition(GeoFrame::ENU, DVec3::ZERO).to_bevy(&context);
            let direction = (site - position.to_bevy(&context)).normalize();
            assert!((rotation.to_bevy(&context) * DVec3::NEG_Z).dot(direction) > 0.999999);
        }
    }

    #[test]
    fn explicit_ecef_and_local_frames_keep_existing_initial_pose() {
        let context = GeoContext::default();
        let transform = Transform::from_xyz(5.0, 5.0, 10.0);
        for (frame, explicit) in [
            (GeoFrame::ECEF, true),
            (GeoFrame::ENU, false),
            (GeoFrame::NED, false),
        ] {
            let (position, _, _) = initial_viewport_geo_pose(frame, explicit, &transform, &context);
            assert_eq!(position.0, frame);
            assert_eq!(position.1, transform.translation.as_dvec3());
        }
    }
}

#[cfg(test)]
mod grid_lod_tests {
    use super::grid_lod;

    fn cell_size(distance: f32, far: f32) -> f32 {
        1.0 / grid_lod(distance, far).0
    }

    #[test]
    fn n_body_au_camera_gets_unit_cells() {
        let cell = cell_size(10.0, 5.0);
        assert!(
            (cell - 1.0).abs() < 1.0e-5,
            "10 AU framing should LOD to 1 AU cells, got {cell}"
        );
        let (_, fadeout) = grid_lod(10.0, 5.0);
        assert!(
            fadeout >= 200.0,
            "fadeout must cover the framed solar system, got {fadeout}"
        );
    }

    #[test]
    fn metre_chase_uses_sub_ten_metre_cells() {
        let cell = cell_size(8.0, 5.0);
        assert!(
            cell <= 10.0,
            "close chase must not inherit the planetary ECEF cell, got {cell}"
        );
    }

    #[test]
    fn earth_scale_view_keeps_thousand_kilometre_cells() {
        let cell = cell_size(80_000_000.0, 150_000_000.0);
        assert!(
            (cell - 10_000_000.0).abs() / 10_000_000.0 < 1.0e-6,
            "80,000 km ECEF view should stay ~10,000 km cells, got {cell}"
        );
    }
}

#[cfg(test)]
mod close_tests {
    use super::{Container, GraphPane, Pane, Tile, TileId, TileState};
    use crate::plugins::render_layer_alloc::RenderLayerAllocator;
    use crate::ui::plot::{
        CollectedGraphData, GraphBundle, GraphState, Line, LineHandle, PlotDataComponent,
        PlotGpuBufferPool, PlotLineKey, PlotLineUsers,
        gpu::{PendingUnusedPlotLines, apply_pending_unused_plot_lines},
    };
    use bevy::asset::Assets;
    use bevy::ecs::hierarchy::ChildOf;
    use bevy::ecs::system::SystemState;
    use bevy::prelude::{Commands, Entity, World};
    use bevy_egui::egui::Color32;
    use impeller::types::ComponentId;
    use impeller_bevy::ComponentPath;
    use std::collections::BTreeMap;

    fn plot_world() -> World {
        let mut world = World::new();
        world.init_resource::<PlotLineUsers>();
        world.init_resource::<PendingUnusedPlotLines>();
        world.init_resource::<CollectedGraphData>();
        world.init_resource::<PlotGpuBufferPool>();
        world.insert_resource(Assets::<Line>::default());
        world
    }

    fn spawn_graph_with_line(
        world: &mut World,
        handle: bevy::asset::Handle<Line>,
        path: &str,
    ) -> (Entity, Entity) {
        let mut alloc = RenderLayerAllocator::default();
        let bundle = GraphBundle::try_new(&mut alloc, BTreeMap::new(), path.to_string())
            .expect("a free render layer");
        let graph_id = world.spawn(bundle).id();
        let line_id = world
            .spawn((LineHandle::Timeseries(handle), ChildOf(graph_id)))
            .id();
        world
            .get_mut::<GraphState>(graph_id)
            .expect("graph state")
            .enabled_lines
            .insert((ComponentPath::from_name(path), 0), (line_id, Color32::RED));
        (graph_id, line_id)
    }

    fn named_tab_with_graph(tile_state: &mut TileState, graph_id: Entity) -> TileId {
        let pane_id = tile_state
            .tree
            .tiles
            .insert_new(Tile::Pane(Pane::Graph(GraphPane::new(
                graph_id,
                "graph".into(),
            ))));
        let named_id = tile_state
            .tree
            .tiles
            .insert_new(Tile::Container(Container::new_tabs(vec![pane_id])));
        let root = tile_state.tree.root().expect("root tabs");
        if let Some(Tile::Container(Container::Tabs(tabs))) = tile_state.tree.tiles.get_mut(root) {
            tabs.add_child(named_id);
        }
        tile_state.graphs.insert(pane_id, graph_id);
        named_id
    }

    fn close_tile(world: &mut World, tile_state: &mut TileState, tile_id: TileId) {
        let mut system_state: SystemState<Commands> = SystemState::new(world);
        let mut commands = system_state.get_mut(world).expect("commands");
        tile_state.despawn_tile(tile_id, &mut commands);
        tile_state.tree.remove_recursively(tile_id);
        system_state.apply(world);
        world.flush();
        apply_pending_unused_plot_lines(world);
    }

    #[test]
    fn closing_container_tab_despawns_graphs_and_unused_line_assets() {
        let mut world = plot_world();
        let handle = world.resource_mut::<Assets<Line>>().add(Line::default());
        let component_id = ComponentId::new("rocket.mach");
        {
            let mut collected = world.resource_mut::<CollectedGraphData>();
            let mut component = PlotDataComponent::new("rocket.mach", vec!["x".into()]);
            component.lines.insert(0, handle.clone());
            collected.components.insert(component_id, component);
        }
        let (graph_id, line_id) = spawn_graph_with_line(&mut world, handle.clone(), "rocket.mach");
        let key = PlotLineKey::Timeseries(handle.id());
        assert_eq!(world.resource::<PlotLineUsers>().count(key), 1);

        let mut tile_state = TileState::default();
        let tab_id = named_tab_with_graph(&mut tile_state, graph_id);
        close_tile(&mut world, &mut tile_state, tab_id);

        assert!(
            world.get_entity(graph_id).is_err(),
            "graph pane entity must be despawned"
        );
        assert!(
            world.get_entity(line_id).is_err(),
            "line entity must be despawned with the graph"
        );
        assert!(
            world.query::<&GraphState>().iter(&world).next().is_none(),
            "no GraphState remains"
        );
        assert!(
            world.query::<&LineHandle>().iter(&world).next().is_none(),
            "no LineHandle remains"
        );
        assert!(
            world
                .resource::<CollectedGraphData>()
                .get_line(&component_id, 0)
                .is_none(),
            "unused CollectedGraphData line handle must be dropped"
        );
        assert_eq!(world.resource::<PlotLineUsers>().count(key), 0);
        assert!(tile_state.graphs.is_empty());
    }

    #[test]
    fn closing_one_tab_keeps_shared_line_used_by_another_graph() {
        let mut world = plot_world();
        let handle = world.resource_mut::<Assets<Line>>().add(Line::default());
        let component_id = ComponentId::new("rocket.mach");
        {
            let mut collected = world.resource_mut::<CollectedGraphData>();
            let mut component = PlotDataComponent::new("rocket.mach", vec!["x".into()]);
            component.lines.insert(0, handle.clone());
            collected.components.insert(component_id, component);
        }
        let (graph_a, line_a) = spawn_graph_with_line(&mut world, handle.clone(), "rocket.mach");
        let (graph_b, line_b) = spawn_graph_with_line(&mut world, handle.clone(), "rocket.mach");
        let key = PlotLineKey::Timeseries(handle.id());
        assert_eq!(world.resource::<PlotLineUsers>().count(key), 2);

        let mut tile_state = TileState::default();
        let tab_a = named_tab_with_graph(&mut tile_state, graph_a);
        let _tab_b = named_tab_with_graph(&mut tile_state, graph_b);
        close_tile(&mut world, &mut tile_state, tab_a);

        assert!(world.get_entity(graph_a).is_err());
        assert!(world.get_entity(line_a).is_err());
        assert!(world.get_entity(graph_b).is_ok());
        assert!(world.get_entity(line_b).is_ok());
        assert!(
            world
                .resource::<CollectedGraphData>()
                .get_line(&component_id, 0)
                .is_some(),
            "shared line asset must stay while another graph uses it"
        );
        assert_eq!(world.resource::<PlotLineUsers>().count(key), 1);
    }

    #[test]
    fn palette_gauge_title_tracks_eql_edits_until_explicitly_renamed() {
        use crate::ui::gauges::{EqlBinding, GEO_POSITION_DEFAULT_NAME, GaugePane};
        use crate::ui::widgets::SystemStateExt;
        use bevy::prelude::Query;

        let mut world = World::new();
        let entity = world.spawn(EqlBinding::new("a.world_pos".into())).id();
        let mut pane = Pane::GeoPositionGauge(GaugePane::new(entity, None));

        let title_of = |world: &mut World, pane: &Pane| {
            let mut state = SystemState::<(Query<&GraphState>, Query<&EqlBinding>)>::new(world);
            let (graphs, bindings) = state.params(world);
            pane.title(&graphs, &bindings)
        };
        let header_of = |world: &World, pane: &Pane| {
            let Pane::GeoPositionGauge(gauge) = pane else {
                unreachable!()
            };
            let binding = world.get::<EqlBinding>(gauge.entity).unwrap();
            crate::ui::gauges::gauge_title(
                &binding.eql,
                gauge.name.as_deref(),
                GEO_POSITION_DEFAULT_NAME,
            )
        };

        assert_eq!(title_of(&mut world, &pane), "a.world_pos");
        assert_eq!(header_of(&world, &pane), "A.WORLD_POS");

        // Editing EQL in the inspector updates both tab title and panel header.
        world.get_mut::<EqlBinding>(entity).unwrap().eql = "b.world_pos".into();
        assert_eq!(title_of(&mut world, &pane), "b.world_pos");
        assert_eq!(header_of(&world, &pane), "B.WORLD_POS");

        // Empty EQL falls back to the gauge type's default name.
        world.get_mut::<EqlBinding>(entity).unwrap().eql = "   ".into();
        assert_eq!(title_of(&mut world, &pane), GEO_POSITION_DEFAULT_NAME);
        assert_eq!(header_of(&world, &pane), "POSITION GAUGE");

        // Explicit rename pins both titles across further EQL edits.
        world.get_mut::<EqlBinding>(entity).unwrap().eql = "b.world_pos".into();
        pane.set_title("Missile Pos");
        world.get_mut::<EqlBinding>(entity).unwrap().eql = "c.world_pos".into();
        assert_eq!(title_of(&mut world, &pane), "Missile Pos");
        assert_eq!(header_of(&world, &pane), "MISSILE POS");

        // Clearing the explicit name resumes tracking EQL.
        pane.set_title("  ");
        assert_eq!(title_of(&mut world, &pane), "c.world_pos");
        assert_eq!(header_of(&world, &pane), "C.WORLD_POS");
    }
}
