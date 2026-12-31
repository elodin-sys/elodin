use crate::Color;
use impeller::component::Asset;
use impeller::types::EntityId;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use std::collections::HashMap;
use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub struct NodeId(pub u64);

static NODE_ID_COUNTER: AtomicU64 = AtomicU64::new(1);

impl NodeId {
    pub fn next() -> Self {
        Self(NODE_ID_COUNTER.fetch_add(1, Ordering::Relaxed))
    }
}

fn default_true() -> bool {
    true
}

pub fn default_timeline_played_color() -> Color {
    Color::YALK
}

pub fn default_timeline_future_color() -> Color {
    Color::WHITE
}

pub fn default_viewport_frustums_color() -> Color {
    Color::YELLOW
}

pub fn default_viewport_projection_color() -> Color {
    Color::WHITE
}

pub fn default_viewport_frustums_thickness() -> f32 {
    0.006
}

/// Default opacity for the filled faces of a camera frustum.
///
/// This preserves the editor's historical hard-coded alpha of 45/255 while
/// allowing sensor cameras to opt into a different presentation.
pub fn default_frustums_face_alpha() -> f32 {
    45.0 / 255.0
}

/// Marks which frustum edge corresponds to the top of the camera image, so the
/// image orientation can be read off a frustum drawn in another viewport.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum FrustumUpMarker {
    #[default]
    None,
    /// Thickens the far-plane top edge and balls its image-origin corner.
    Highlight,
}

impl FrustumUpMarker {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Highlight => "highlight",
        }
    }
}

impl std::str::FromStr for FrustumUpMarker {
    type Err = ();

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "none" => Ok(Self::None),
            "highlight" => Ok(Self::Highlight),
            _ => Err(()),
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::TypePath,))]
#[cfg_attr(feature = "bevy", type_path = "impeller::wkt::gui::Schematic")]
pub struct Schematic {
    pub elems: Vec<SchematicElem>,
    #[serde(default)]
    pub theme: Option<ThemeConfig>,
    #[serde(default)]
    pub timeline: Option<TimelineConfig>,
    #[serde(default)]
    pub frame: Option<bevy_geo_frames::GeoFrame>,
    /// Geographic origin of the schematic's coordinate system, used to set
    /// the viewer's `GeoContext` origin.
    #[serde(default)]
    pub origin: Option<GeoOriginConfig>,
    /// Celestial body the coordinates sit on, selecting the reference
    /// ellipsoid. `None` = Earth.
    #[serde(default)]
    pub body: Option<CelestialBody>,
    #[serde(default)]
    pub skybox: Option<SkyboxConfig>,
    /// Streamed scenery, independent of the coordinate origin.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub terrain: Option<TerrainConfig>,
    /// Geographic overlays loaded from portable JSON assets.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub map_overlays: Vec<MapOverlayConfig>,
    /// Cinematic scene environment: sun light + shadows, ambient scaling, sky
    /// color. Absent = the editor's default look.
    #[serde(default)]
    pub environment: Option<EnvironmentConfig>,
    /// When true, enable dense telemetry presentation (locked graphs, compact chrome).
    #[serde(default)]
    pub telemetry_mode: bool,
}

/// Geographic data asset; independent of the terrain provider.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct MapOverlayConfig {
    pub path: String,
    #[serde(default = "map_overlay_visible")]
    pub visible: bool,
}

fn map_overlay_visible() -> bool {
    true
}

impl MapOverlayConfig {
    pub fn is_valid(&self) -> bool {
        self.path.ends_with(".json") && portable_asset_path(&self.path)
    }
}

fn portable_asset_path(path: &str) -> bool {
    let key = path.strip_prefix("db:").unwrap_or(path);
    !key.chars().any(|c| c.is_control() || ":\\?#%".contains(c))
        && key.split('/').all(|part| !matches!(part, "" | "." | ".."))
}

/// Streamed scenery from ion or a portable DB asset. Credentials are not stored.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Eq)]
#[serde(untagged, deny_unknown_fields)]
pub enum TerrainConfig {
    Ion { asset_id: i64 },
    Asset { path: String },
}

impl TerrainConfig {
    pub fn is_valid(&self) -> bool {
        match self {
            Self::Ion { asset_id } => *asset_id > 0,
            Self::Asset { path } => portable_asset_path(path),
        }
    }
}

/// Contents of the top-level `environment` schematic node
/// (see docs/design-thruster-effects-port.md §4.2).
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct EnvironmentConfig {
    /// Directional sun light; absent = no sun (editor's IBL-only default).
    #[serde(default)]
    pub sun: Option<SunConfig>,
    /// Multiplier on the editor's baked image-based lighting intensity
    /// (`1.0` = unchanged). Airless-body scenes want near-zero so shadows
    /// stay black.
    #[serde(default = "EnvironmentConfig::default_ambient_scale")]
    pub ambient_scale: f32,
    /// Viewport clear color (e.g. black for space). Absent = theme background.
    #[serde(default)]
    pub sky_color: Option<Color>,
    /// Procedural planetary atmosphere (sky + aerial perspective); absent =
    /// no atmosphere.
    #[serde(default)]
    pub atmosphere: Option<AtmosphereConfig>,
    /// Built-in camera-driven Earth for ECEF scenes.
    ///
    /// JSON/`world.sensor_camera(environment=…)` may pass `true` for the house
    /// look (`EarthConfig::default()`).
    #[serde(default, deserialize_with = "deserialize_earth")]
    pub earth: Option<EarthConfig>,
}

impl Default for EnvironmentConfig {
    fn default() -> Self {
        Self {
            sun: None,
            ambient_scale: Self::default_ambient_scale(),
            sky_color: None,
            atmosphere: None,
            earth: None,
        }
    }
}

/// Built-in cinematic Earth configuration.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Default)]
pub struct EarthConfig {
    #[serde(default)]
    pub stars: EarthStarsConfig,
    #[serde(default)]
    pub city_lights: EarthCityLightsConfig,
    #[serde(default)]
    pub airglow: EarthAirglowConfig,
    #[serde(default)]
    pub night_map: EarthNightMapConfig,
}

/// Star-field tuning.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq)]
pub struct EarthStarsConfig {
    #[serde(default = "EarthStarsConfig::default_density")]
    pub density: f32,
    #[serde(default = "EarthStarsConfig::default_size")]
    pub size: f32,
    #[serde(default = "EarthStarsConfig::default_brightness")]
    pub brightness: f32,
}

/// City-light tuning.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq)]
pub struct EarthCityLightsConfig {
    #[serde(default = "EarthCityLightsConfig::default_density")]
    pub density: f32,
    #[serde(default = "EarthCityLightsConfig::default_size")]
    pub size: f32,
    #[serde(default = "EarthCityLightsConfig::default_height")]
    pub height: f32,
    #[serde(default = "EarthCityLightsConfig::default_brightness")]
    pub brightness: f32,
}

/// Emissive night-map tuning.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq)]
pub struct EarthNightMapConfig {
    #[serde(default = "EarthNightMapConfig::default_brightness")]
    pub brightness: f32,
}

/// Airglow tuning.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq)]
pub struct EarthAirglowConfig {
    #[serde(default = "EarthAirglowConfig::default_density")]
    pub density: f32,
    #[serde(default = "EarthAirglowConfig::default_size")]
    pub size: f32,
    #[serde(default = "EarthAirglowConfig::default_brightness")]
    pub brightness: f32,
}

impl Default for EarthStarsConfig {
    fn default() -> Self {
        Self {
            density: Self::default_density(),
            size: Self::default_size(),
            brightness: Self::default_brightness(),
        }
    }
}

impl EarthStarsConfig {
    pub fn default_density() -> f32 {
        0.05
    }

    pub fn default_size() -> f32 {
        0.40
    }

    pub fn default_brightness() -> f32 {
        1.88
    }
}

impl Default for EarthCityLightsConfig {
    fn default() -> Self {
        Self {
            density: Self::default_density(),
            size: Self::default_size(),
            height: Self::default_height(),
            brightness: Self::default_brightness(),
        }
    }
}

impl EarthCityLightsConfig {
    pub fn default_density() -> f32 {
        0.05
    }

    pub fn default_size() -> f32 {
        1.0
    }

    pub fn default_height() -> f32 {
        0.0
    }

    pub fn default_brightness() -> f32 {
        0.05
    }
}

impl Default for EarthNightMapConfig {
    fn default() -> Self {
        Self {
            brightness: Self::default_brightness(),
        }
    }
}

impl EarthNightMapConfig {
    pub fn default_brightness() -> f32 {
        0.05
    }
}

impl Default for EarthAirglowConfig {
    fn default() -> Self {
        Self {
            density: Self::default_density(),
            size: Self::default_size(),
            brightness: Self::default_brightness(),
        }
    }
}

impl EarthAirglowConfig {
    pub fn default_density() -> f32 {
        0.55
    }

    pub fn default_size() -> f32 {
        1.05
    }

    pub fn default_brightness() -> f32 {
        1.45
    }
}

impl EarthConfig {
    pub const DENSITY_MIN: f32 = 0.05;
    pub const DENSITY_MAX: f32 = 2.0;

    pub fn clamp(&self) -> Self {
        let clamp_density = |d: f32| d.clamp(Self::DENSITY_MIN, Self::DENSITY_MAX);
        let clamp_scale = |s: f32| s.max(0.05);
        Self {
            stars: EarthStarsConfig {
                density: clamp_density(self.stars.density),
                size: clamp_scale(self.stars.size),
                brightness: clamp_scale(self.stars.brightness),
            },
            city_lights: EarthCityLightsConfig {
                density: clamp_density(self.city_lights.density),
                size: self.city_lights.size.max(0.5),
                height: self.city_lights.height.clamp(0.0, 100_000.0),
                brightness: clamp_scale(self.city_lights.brightness),
            },
            airglow: EarthAirglowConfig {
                density: clamp_density(self.airglow.density),
                size: clamp_scale(self.airglow.size),
                brightness: clamp_scale(self.airglow.brightness),
            },
            night_map: EarthNightMapConfig {
                // Zero disables the emissive sheet.
                brightness: self.night_map.brightness.clamp(0.0, 4.0),
            },
        }
    }
}

fn deserialize_earth<'de, D>(deserializer: D) -> Result<Option<EarthConfig>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum EarthField {
        Flag(bool),
        Config(EarthConfig),
    }
    Ok(match Option::<EarthField>::deserialize(deserializer)? {
        None | Some(EarthField::Flag(false)) => None,
        Some(EarthField::Flag(true)) => Some(EarthConfig::default()),
        Some(EarthField::Config(config)) => Some(config),
    })
}

impl EnvironmentConfig {
    pub fn default_ambient_scale() -> f32 {
        1.0
    }
}

/// House look matching `viewport cinematic=#true` + `environment { earth }`.
pub fn cinematic_house_environment() -> EnvironmentConfig {
    EnvironmentConfig {
        sun: Some(SunConfig::default()),
        ambient_scale: 0.05,
        sky_color: None,
        atmosphere: None,
        earth: Some(EarthConfig::default()),
    }
}

/// Cinematic viewport / sensor-camera default EV100 (daylight).
pub const CINEMATIC_DEFAULT_EV100: f32 = 13.5;

/// `atmosphere` child of the `environment` node: Bevy's procedural
/// atmosphere (earth scattering medium) centered on a planet.
///
/// `origin` is the planet center expressed in the schematic's coordinate
/// frame (meters) — `(0, 0, 0)` is the ECEF Earth center in an ECEF scene and
/// the local origin in ENU/NED scenes. For local scenes the default radii
/// place the surface `inner_radius` below the origin, matching Bevy's
/// convention of "ground at y = 0".
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq)]
pub struct AtmosphereConfig {
    /// Planet center in the schematic coordinate frame [m].
    #[serde(default)]
    pub origin: (f64, f64, f64),
    /// Planet surface radius [m]. In an ECEF scene with a real launch site,
    /// set this to the site's geocentric radius so the horizon/haze sit at
    /// the actual surface (the WGS84 radius varies with latitude).
    #[serde(default = "AtmosphereConfig::default_inner_radius")]
    pub inner_radius: f32,
    /// Top of the atmosphere [m from planet center].
    #[serde(default = "AtmosphereConfig::default_outer_radius")]
    pub outer_radius: f32,
    /// Average surface albedo used for multiscattering.
    #[serde(default = "AtmosphereConfig::default_ground_albedo")]
    pub ground_albedo: (f32, f32, f32),
    /// Prefer Bevy `AtmosphereMode::Raymarched` (accurate for space /
    /// long-range views of a distant planet). Default `#false` keeps the
    /// faster LookupTexture path used by ground ECEF scenes (falcon9).
    #[serde(default)]
    pub raymarched: bool,
}

impl Default for AtmosphereConfig {
    fn default() -> Self {
        Self {
            origin: (0.0, 0.0, 0.0),
            inner_radius: Self::default_inner_radius(),
            outer_radius: Self::default_outer_radius(),
            ground_albedo: Self::default_ground_albedo(),
            raymarched: false,
        }
    }
}

impl AtmosphereConfig {
    /// Bevy's `Atmosphere::earth` inner radius.
    pub fn default_inner_radius() -> f32 {
        6_360_000.0
    }

    /// Bevy's `Atmosphere::earth` outer radius (inner + 100 km).
    pub fn default_outer_radius() -> f32 {
        6_460_000.0
    }

    pub fn default_ground_albedo() -> (f32, f32, f32) {
        (0.3, 0.3, 0.3)
    }
}

/// `sun` child of the `environment` node. Angles are degrees in the rendered
/// (Bevy, Y-up) world frame; the same convention pyrotechnique scenes use, so
/// values transcribe directly.
///
/// Placement is optional. With no `direction` and no `azimuth`/`elevation`
/// the editor derives the real sun in ECEF from the playhead timestamp.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq)]
pub struct SunConfig {
    #[serde(default)]
    pub azimuth_deg: Option<f32>,
    #[serde(default)]
    pub elevation_deg: Option<f32>,
    /// Direct sunlight is ~100k lux.
    #[serde(default = "SunConfig::default_illuminance")]
    pub illuminance: f32,
    #[serde(default = "SunConfig::default_shadows")]
    pub shadows: bool,
    /// Direction *toward* the sun in the schematic coordinate frame (e.g.
    /// ECEF). When set it overrides `azimuth_deg`/`elevation_deg`, which are
    /// awkward to author in Earth-centered scenes.
    #[serde(default)]
    pub direction: Option<(f32, f32, f32)>,
}

impl Default for SunConfig {
    fn default() -> Self {
        Self {
            azimuth_deg: None,
            elevation_deg: None,
            illuminance: Self::default_illuminance(),
            shadows: Self::default_shadows(),
            direction: None,
        }
    }
}

impl SunConfig {
    pub fn default_azimuth_deg() -> f32 {
        0.0
    }

    pub fn default_elevation_deg() -> f32 {
        45.0
    }

    pub fn default_illuminance() -> f32 {
        100_000.0
    }

    pub fn default_shadows() -> bool {
        true
    }

    /// No authored placement: the editor tracks the real sun from the playhead.
    pub fn tracks_ephemeris(&self) -> bool {
        self.direction.is_none() && self.azimuth_deg.is_none() && self.elevation_deg.is_none()
    }
}

/// Geographic origin in degrees/meters, as written in the schematic's
/// `coordinate` node (`lat`/`lon`/`alt`).
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq)]
pub struct GeoOriginConfig {
    /// Geodetic latitude [deg]
    pub latitude: f64,
    /// Geodetic longitude [deg]
    pub longitude: f64,
    /// Altitude above mean radius [m]
    pub altitude: f64,
}

/// Celestial body the schematic's coordinates sit on, selecting the reference
/// ellipsoid used for geodetic conversions (LLA readouts, local verticals).
///
/// A body-fixed frame is called "ECEF" whatever the body; only its shape
/// changes here.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CelestialBody {
    /// WGS84 ellipsoid.
    #[default]
    Earth,
    /// IAU mean lunar sphere.
    Moon,
}

impl CelestialBody {
    /// Radius of the IAU mean lunar reference sphere [m].
    pub const MOON_RADIUS_M: f64 = 1_737_400.0;

    /// KDL spelling of the body.
    pub fn as_str(self) -> &'static str {
        match self {
            CelestialBody::Earth => "earth",
            CelestialBody::Moon => "moon",
        }
    }

    /// Parse the KDL spelling, case-insensitively.
    pub fn from_str_ci(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "earth" => Some(CelestialBody::Earth),
            "moon" => Some(CelestialBody::Moon),
            _ => None,
        }
    }
}

/// Contents of the global `coordinate` schematic node.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq)]
pub struct CoordinateConfig {
    pub frame: bevy_geo_frames::GeoFrame,
    #[serde(default)]
    pub origin: Option<GeoOriginConfig>,
    /// Body whose ellipsoid the geodetic conversions use. `None` = Earth.
    #[serde(default)]
    pub body: Option<CelestialBody>,
}

#[cfg(feature = "bevy")]
impl bevy::prelude::Asset for Schematic {}

#[cfg(feature = "bevy")]
impl bevy::asset::VisitAssetDependencies for Schematic {
    fn visit_dependencies(&self, _visit: &mut impl FnMut(bevy::asset::UntypedAssetId)) {}
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum SchematicElem {
    Panel(Panel),
    Object3d(Object3D),
    Line3d(Line3d),
    PointTrails(PointTrails),
    VectorArrow(VectorArrow3d),
    Window(WindowSchematic),
    Theme(ThemeConfig),
    Timeline(TimelineConfig),
    Coordinate(CoordinateConfig),
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::TypePath))]
pub struct WindowRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
pub struct WindowSchematic {
    pub title: Option<String>,
    pub path: Option<String>,
    pub screen: Option<u32>,
    #[serde(default)]
    pub screen_rect: Option<WindowRect>,
    /// Panel layout for this window when not loaded from `path`.
    #[serde(default)]
    pub content: Option<Schematic>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
pub struct ThemeConfig {
    pub mode: Option<String>,
    pub scheme: Option<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Default, PartialEq, Eq)]
pub struct SkyboxConfig {
    pub name: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct TimelineConfig {
    #[serde(default = "default_timeline_played_color")]
    pub played_color: Color,
    #[serde(default = "default_timeline_future_color")]
    pub future_color: Color,
    #[serde(default)]
    pub follow_latest: bool,
    /// Optional visible time window for graphs/timeline on schematic load.
    /// Accepted values: `full`, `last_5s`, `last_15s`, `last_30s`, `last_1m`,
    /// `last_5m`, `last_15m`, `last_30m`, `last_1h`, `last_6h`, `last_12h`,
    /// `last_24h`, or `last_<N>s` / `<N>s` for a custom trailing duration.
    #[serde(default)]
    pub range: Option<String>,
}

impl Default for TimelineConfig {
    fn default() -> Self {
        Self {
            played_color: default_timeline_played_color(),
            future_color: default_timeline_future_color(),
            follow_latest: false,
            range: None,
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub enum Panel {
    Viewport(Viewport),
    VSplit(Split),
    HSplit(Split),
    Graph(Graph),
    ComponentMonitor(ComponentMonitor),
    GeoPositionGauge(GeoPositionGauge),
    OrientationGauge(OrientationGauge),
    HorizonGauge(HorizonGauge),
    ActionPane(ActionPane),
    QueryTable(QueryTable),
    QueryPlot(QueryPlot),
    Tabs(Vec<Panel>),
    Inspector,
    Hierarchy,
    SchematicTree(Option<String>),
    DataOverview(Option<String>),
    VideoStream(VideoStream),
    LogStream(LogStream),
    TelemetryPanel(TelemetryPanel),
}

fn gauge_label<'a>(name: Option<&'a str>, eql: &'a str, default: &'a str) -> &'a str {
    name.map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let eql = eql.trim();
            (!eql.is_empty()).then_some(eql)
        })
        .unwrap_or(default)
}

impl Panel {
    pub fn label(&self) -> &str {
        match self {
            Panel::Viewport(viewport) => viewport.name.as_deref().unwrap_or("Viewport"),
            Panel::VSplit(_) => "Vertical Split",
            Panel::HSplit(_) => "Horizontal Split",
            Panel::Graph(graph) => graph.name.as_deref().unwrap_or("Graph"),
            Panel::ComponentMonitor(monitor) => {
                monitor.name.as_deref().unwrap_or(&monitor.component_name)
            }
            Panel::GeoPositionGauge(gauge) => {
                gauge_label(gauge.name.as_deref(), &gauge.eql, "Position Gauge")
            }
            Panel::OrientationGauge(gauge) => {
                gauge_label(gauge.name.as_deref(), &gauge.eql, "Orientation Gauge")
            }
            Panel::HorizonGauge(gauge) => {
                gauge_label(gauge.name.as_deref(), &gauge.eql, "Horizon Gauge")
            }
            Panel::ActionPane(action_pane) => action_pane.name.as_str(),
            Panel::QueryTable(query_table) => query_table.name.as_deref().unwrap_or("Query Table"),
            Panel::QueryPlot(query_plot) => &query_plot.name,
            Panel::Tabs(_) => "Tabs",
            Panel::Inspector => "Inspector",
            Panel::Hierarchy => "Hierarchy",
            Panel::SchematicTree(name) => name.as_deref().unwrap_or("Tree"),
            Panel::DataOverview(name) => name.as_deref().unwrap_or("Data Overview"),
            Panel::VideoStream(v) => v.name.as_deref().unwrap_or("Video Stream"),
            Panel::LogStream(l) => l.name.as_deref().unwrap_or("Log Stream"),
            Panel::TelemetryPanel(t) => t.name.as_deref().unwrap_or("Telemetry"),
        }
    }

    pub fn collapse(&self) -> &Panel {
        match self {
            Panel::Tabs(panels) if panels.len() == 1 => panels[0].collapse(),
            this => this,
        }
    }

    pub fn children(&self) -> &[Panel] {
        match self {
            Panel::HSplit(split) | Panel::VSplit(split) => &split.panels,
            Panel::Tabs(panels) => panels,
            _ => &[],
        }
    }

    pub fn children_mut(&mut self) -> &mut [Panel] {
        match self {
            Panel::HSplit(split) | Panel::VSplit(split) => &mut split.panels,
            Panel::Tabs(panels) => panels,
            _ => &mut [],
        }
    }

    pub fn node_id(&self) -> Option<NodeId> {
        match self {
            Panel::Graph(graph) => Some(graph.node_id),
            Panel::QueryPlot(query_plot) => Some(query_plot.node_id),
            Panel::Viewport(v) => Some(v.node_id),
            Panel::GeoPositionGauge(gauge) => Some(gauge.node_id),
            Panel::OrientationGauge(gauge) => Some(gauge.node_id),
            Panel::HorizonGauge(gauge) => Some(gauge.node_id),
            _ => None,
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct Split {
    pub panels: Vec<Panel>,
    pub shares: HashMap<usize, f32>,
    pub active: bool,
    #[serde(default)]
    pub name: Option<String>,
}

impl Schematic {
    pub fn viewports(&self) -> Vec<&Viewport> {
        let mut out = Vec::new();
        for elem in &self.elems {
            if let SchematicElem::Panel(panel) = elem {
                collect_viewports(panel, &mut out);
            }
        }
        out
    }

    pub fn cinematic_viewports(&self) -> Vec<&Viewport> {
        self.viewports()
            .into_iter()
            .filter(|viewport| viewport.cinematic)
            .collect()
    }
}

fn collect_viewports<'a>(panel: &'a Panel, out: &mut Vec<&'a Viewport>) {
    match panel {
        Panel::Viewport(viewport) => out.push(viewport),
        Panel::VSplit(split) | Panel::HSplit(split) => {
            for child in &split.panels {
                collect_viewports(child, out);
            }
        }
        Panel::Tabs(tabs) => {
            for child in tabs {
                collect_viewports(child, out);
            }
        }
        _ => {}
    }
}

/// More than one cinematic atmosphere owner (KDL viewport and/or sensor camera).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CinematicOwnerError {
    pub owners: Vec<String>,
}

impl fmt::Display for CinematicOwnerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Only one cinematic environment is supported.")?;
        writeln!(f)?;
        writeln!(
            f,
            "Bevy 0.19 can attach AtmosphereSettings to a single active view."
        )?;
        writeln!(
            f,
            "A second owner — a KDL viewport with cinematic=#true, or"
        )?;
        writeln!(
            f,
            "world.sensor_camera(cinematic=True) — trips wgpu bind-group"
        )?;
        writeln!(f, "validation and exits the process.")?;
        writeln!(f)?;
        writeln!(f, "Configured:")?;
        for owner in &self.owners {
            writeln!(f, "  - {owner}")?;
        }
        writeln!(f)?;
        write!(
            f,
            "Fix: prototype look on a cinematic viewport, then move those\n\
             environment / ev100 / bloom values onto exactly one sensor camera\n\
             and remove cinematic=#true and environment {{ earth }} from the\n\
             schematic."
        )
    }
}

impl std::error::Error for CinematicOwnerError {}

/// At most one cinematic owner: a `viewport cinematic=#true` or a
/// `sensor_camera(cinematic=True)`, never both, never two of either.
pub fn validate_single_cinematic_environment(
    schematic: Option<&Schematic>,
    cameras: &[SensorCameraConfig],
) -> Result<(), CinematicOwnerError> {
    let mut owners = Vec::new();
    if let Some(schematic) = schematic {
        for viewport in schematic.cinematic_viewports() {
            let name = viewport.name.as_deref().unwrap_or("unnamed");
            owners.push(format!("viewport \"{name}\" (cinematic=#true)"));
        }
    }
    // Local previews borrow the editor's existing scene environment.
    for camera in cameras
        .iter()
        .filter(|camera| camera.cinematic && !camera.render_local)
    {
        owners.push(format!(
            "sensor camera \"{}\" (world.sensor_camera(cinematic=True))",
            camera.camera_name
        ));
    }
    if owners.len() > 1 {
        Err(CinematicOwnerError { owners })
    } else {
        Ok(())
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct Viewport {
    pub fov: f32,
    #[serde(default)]
    pub near: Option<f32>,
    #[serde(default)]
    pub far: Option<f32>,
    #[serde(default, alias = "aspect_ratio")]
    pub aspect: Option<f32>,
    pub active: bool,
    pub show_grid: bool,
    pub show_arrows: bool,
    #[serde(default)]
    pub create_frustum: bool,
    #[serde(default, alias = "show_frustum")]
    pub show_frustums: bool,
    #[serde(default = "default_viewport_frustums_color")]
    pub frustums_color: Color,
    /// Color for this viewport's source frustum 2D projection in target viewports.
    #[serde(default = "default_viewport_projection_color")]
    pub projection_color: Color,
    #[serde(default = "default_viewport_frustums_thickness")]
    pub frustums_thickness: f32,
    /// Marks the image-up direction on this viewport's frustum.
    #[serde(default)]
    pub frustums_up_marker: FrustumUpMarker,
    /// Repeats [`Self::frustums_up_marker`] along the top of this viewport's
    /// own pane. Off by default: a viewport is an interactive scene view, and
    /// several panes carrying the marker at once read as clutter.
    #[serde(default)]
    pub frustums_up_marker_overlay: bool,
    #[serde(default = "default_true")]
    pub show_view_cube: bool,
    /// Which shared view-cube mesh (ENU/NED/ECEF) this viewport shows.
    /// Falls back to [`Self::frame`], then ENU, when omitted.
    #[serde(default)]
    pub view_cube_frame: Option<bevy_geo_frames::GeoFrame>,
    /// When true (default), this viewport's camera includes the thruster
    /// particle render layer. Set `#false` to hide Hanabi thruster effects in
    /// this viewport only (shared simulation; draw is per-camera).
    #[serde(default = "default_true")]
    pub effects: bool,
    pub hdr: bool,
    /// Enables the cinematic Earth camera pipeline.
    #[serde(default)]
    pub cinematic: bool,
    #[serde(default)]
    pub bloom: Option<BloomConfig>,
    /// Camera exposure (EV100). Sunny-16 daylight is ~14-15. Absent = the
    /// editor's default physical-camera exposure (~EV 8.6).
    #[serde(default)]
    pub ev100: Option<f32>,
    pub name: Option<String>,
    pub pos: Option<String>,
    pub look_at: Option<String>,
    /// Optional camera up vector in world frame. EQL that evaluates to a 3-vector (e.g. "(0,0,1)" or "pose.direction(0,1,1)" for body-frame direction).
    pub up: Option<String>,
    /// Follow-camera low-pass time constant in seconds. 0 (default) disables
    /// smoothing; the camera pose is applied straight from telemetry.
    #[serde(default)]
    pub smoothing: f32,
    #[serde(default)]
    pub frame: Option<bevy_geo_frames::GeoFrame>,
    #[serde(default)]
    pub local_arrows: Vec<VectorArrow3d>,
    #[serde(default)]
    pub node_id: NodeId,
}

impl Default for Viewport {
    fn default() -> Self {
        Self {
            fov: 45.0,
            near: None,
            far: None,
            aspect: None,
            active: false,
            show_grid: false,
            show_arrows: true,
            create_frustum: false,
            show_frustums: false,
            frustums_color: default_viewport_frustums_color(),
            projection_color: default_viewport_projection_color(),
            frustums_thickness: default_viewport_frustums_thickness(),
            frustums_up_marker: FrustumUpMarker::None,
            frustums_up_marker_overlay: false,
            show_view_cube: true,
            view_cube_frame: None,
            effects: true,
            hdr: false,
            cinematic: false,
            bloom: None,
            ev100: None,
            name: None,
            pos: None,
            look_at: None,
            frame: None,
            up: None,
            smoothing: 0.0,
            local_arrows: Vec::new(),
            node_id: NodeId::default(),
        }
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct BloomConfig {
    #[serde(default)]
    pub preset: BloomPreset,
    #[serde(default)]
    pub intensity: Option<f32>,
    #[serde(default)]
    pub threshold: Option<f32>,
    #[serde(default)]
    pub threshold_softness: Option<f32>,
}

#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum BloomPreset {
    #[default]
    Natural,
    OldSchool,
}

impl Asset for Panel {
    const NAME: &'static str = "panel";
}

pub const DISPLAY_KERNEL_BATCH_SIZE: u32 = 256;
pub const DISPLAY_KERNEL_ASSET_PREFIX: &str = "schematics/kernels/";

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
pub struct DisplayKernelInput {
    pub component: String,
    #[serde(default)]
    pub shape: Vec<u64>,
    #[serde(default)]
    pub dtype: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
pub struct DisplayKernelBinding {
    pub hash: String,
    pub asset: String,
    #[serde(default)]
    pub inputs: Vec<DisplayKernelInput>,
}

impl DisplayKernelBinding {
    pub fn asset_key(hash: &str) -> String {
        format!("{DISPLAY_KERNEL_ASSET_PREFIX}{hash}")
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct DisplayKernelTensor {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub component: String,
    pub shape: Vec<u64>,
    pub dtype: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct DisplayKernelArtifact {
    pub version: u32,
    pub hash: String,
    pub batch_size: u32,
    pub inputs: Vec<DisplayKernelTensor>,
    pub outputs: Vec<DisplayKernelTensor>,
    pub scalar_mlir: String,
    pub batched_mlir: String,
}

impl DisplayKernelArtifact {
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        serde_json::from_slice(bytes).map_err(|err| err.to_string())
    }

    pub fn input_nbytes(&self, batched: bool) -> Result<Vec<usize>, String> {
        self.inputs
            .iter()
            .map(|tensor| tensor_nbytes(tensor, batched.then_some(self.batch_size)))
            .collect()
    }

    pub fn output_nbytes(&self, batched: bool) -> Result<Vec<usize>, String> {
        self.outputs
            .iter()
            .map(|tensor| tensor_nbytes(tensor, batched.then_some(self.batch_size)))
            .collect()
    }

    /// Canonical JSON used for the content hash (hash field itself excluded).
    pub fn hash_payload(&self) -> Result<Vec<u8>, String> {
        let inputs: Vec<serde_json::Value> = self
            .inputs
            .iter()
            .map(|tensor| {
                serde_json::json!({
                    "name": tensor.name,
                    "component": tensor.component,
                    "shape": tensor.shape,
                    "dtype": tensor.dtype,
                })
            })
            .collect();
        let outputs: Vec<serde_json::Value> = self
            .outputs
            .iter()
            .map(|tensor| {
                serde_json::json!({
                    "shape": tensor.shape,
                    "dtype": tensor.dtype,
                })
            })
            .collect();
        let payload = serde_json::json!({
            "batch_size": self.batch_size,
            "inputs": inputs,
            "outputs": outputs,
            "scalar_mlir": self.scalar_mlir,
            "batched_mlir": self.batched_mlir,
        });
        canonical_json_bytes(&payload)
    }
}

fn canonical_json_bytes(value: &serde_json::Value) -> Result<Vec<u8>, String> {
    Ok(canonical_json_value(value).to_string().into_bytes())
}

fn canonical_json_value(value: &serde_json::Value) -> serde_json::Value {
    match value {
        serde_json::Value::Object(map) => {
            let mut keys: Vec<_> = map.keys().cloned().collect();
            keys.sort();
            let mut out = serde_json::Map::new();
            for key in keys {
                if let Some(item) = map.get(&key) {
                    out.insert(key, canonical_json_value(item));
                }
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(items) => {
            serde_json::Value::Array(items.iter().map(canonical_json_value).collect())
        }
        other => other.clone(),
    }
}

fn tensor_nbytes(tensor: &DisplayKernelTensor, batch: Option<u32>) -> Result<usize, String> {
    let width = dtype_width(&tensor.dtype)?;
    let mut count = tensor.shape.iter().try_fold(1usize, |acc, dim| {
        acc.checked_mul(*dim as usize)
            .ok_or_else(|| "display kernel tensor is too large".to_string())
    })?;
    if let Some(batch) = batch {
        count = count
            .checked_mul(batch as usize)
            .ok_or_else(|| "display kernel batch is too large".to_string())?;
    }
    count
        .checked_mul(width)
        .ok_or_else(|| "display kernel tensor is too large".to_string())
}

pub fn dtype_width(dtype: &str) -> Result<usize, String> {
    match dtype {
        "f64" | "i64" | "u64" => Ok(8),
        "f32" | "i32" | "u32" => Ok(4),
        "f16" | "i16" | "u16" => Ok(2),
        "i8" | "u8" | "bool" => Ok(1),
        other => Err(format!("unsupported display kernel dtype {other}")),
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct Graph {
    pub eql: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<DisplayKernelBinding>,
    pub name: Option<String>,
    #[serde(default)]
    pub graph_type: GraphType,
    #[serde(default)]
    pub locked: bool,
    pub auto_y_range: bool,
    pub y_range: Range<f64>,
    #[serde(default)]
    pub node_id: NodeId,
    pub colors: Vec<crate::Color>,
}

#[derive(Serialize, Deserialize, Clone, Copy, Hash, PartialEq, Eq, Debug, Default)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub enum GraphType {
    #[default]
    Line,
    Point,
    Bar,
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct Line3d {
    pub eql: String,
    pub line_width: f32,
    /// Played-segment color. `None` falls back to the timeline played color.
    #[serde(default)]
    pub color: Option<Color>,
    /// Future-segment color. `None` falls back to `color`, then the timeline
    /// future color.
    #[serde(default)]
    pub future_color: Option<Color>,
    pub perspective: bool,
    #[serde(default)]
    pub frame: Option<bevy_geo_frames::GeoFrame>,
    pub node_id: NodeId,
}

impl Asset for Line3d {
    const NAME: &'static str = "line_3d";
}

/// Trails and cube heads for N points stored in one flat `3 × N` f64
/// component, axis-major: `[x0..xN-1, y0..yN-1, z0..zN-1]`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PointTrailsHeadShape {
    #[default]
    Cube,
    Sphere,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct PointTrails {
    pub component: String,
    /// Optional `(N,)` integer component; a nonzero element draws that point's
    /// trail and head in `hit_color`.
    #[serde(default)]
    pub status: Option<String>,
    /// Optional scalar component whose first nonzero sample starts the trails.
    #[serde(default)]
    pub start: Option<String>,
    pub head_size: f32,
    #[serde(default)]
    pub head_shape: PointTrailsHeadShape,
    pub line_width: f32,
    /// Maximum cumulative trail length in meters. `None` keeps the full window.
    #[serde(default)]
    pub max_length: Option<f32>,
    /// `None` falls back to the timeline played color.
    #[serde(default)]
    pub color: Option<Color>,
    /// `None` falls back to red.
    #[serde(default)]
    pub hit_color: Option<Color>,
    #[serde(default)]
    pub frame: Option<bevy_geo_frames::GeoFrame>,
    pub node_id: NodeId,
}

#[derive(Clone, PartialEq, Debug, Serialize, Deserialize)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct VectorArrow3d {
    pub vector: String,
    pub origin: Option<String>,
    #[serde(default = "VectorArrow3d::default_scale")]
    pub scale: f64,
    pub name: Option<String>,
    #[serde(default = "VectorArrow3d::default_color")]
    pub color: Color,
    #[serde(default)]
    #[serde(alias = "in_body_frame")]
    pub body_frame: bool,
    #[serde(default)]
    pub normalize: bool,
    #[serde(default = "VectorArrow3d::default_show_name")]
    pub show_name: bool,
    #[serde(default = "VectorArrow3d::default_thickness")]
    pub thickness: ArrowThickness,
    #[serde(default = "VectorArrow3d::default_label_position")]
    pub label_position: LabelPosition,
    #[serde(default)]
    pub frame: Option<bevy_geo_frames::GeoFrame>,
    pub node_id: NodeId,
}

#[derive(Default, Debug, Clone, PartialEq, Serialize, Deserialize)]
/// The position of a label.
pub enum LabelPosition {
    /// No label position.
    #[default]
    None,
    /// A value from [0, 1] meant to represent some proportion of a whole.
    Proportionate(f32),
    /// An absolute magnitude in meters.
    Absolute(f32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct ArrowThickness(pub f32);

impl ArrowThickness {
    pub const DEFAULT: f32 = 0.1;
    const MIN: f32 = 0.001;

    pub fn new(raw: f32) -> Self {
        if !raw.is_finite() {
            return Self(Self::DEFAULT);
        }

        Self(Self::round_to_precision(raw.max(Self::MIN)))
    }

    pub fn value(self) -> f32 {
        if !self.0.is_finite() {
            return Self::DEFAULT;
        }

        Self::round_to_precision(self.0.max(Self::MIN))
    }

    pub fn round_to_precision(value: f32) -> f32 {
        (value * 1000.0).round() / 1000.0
    }
}

impl Serialize for ArrowThickness {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_f32(self.value())
    }
}

impl<'de> Deserialize<'de> for ArrowThickness {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ThicknessVisitor;

        impl<'de> de::Visitor<'de> for ThicknessVisitor {
            type Value = ArrowThickness;

            fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
                formatter.write_str("a numeric arrow thickness")
            }

            fn visit_f32<E>(self, value: f32) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(ArrowThickness::new(value))
            }

            fn visit_f64<E>(self, value: f64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(ArrowThickness::new(value as f32))
            }

            fn visit_i64<E>(self, value: i64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(ArrowThickness::new(value as f32))
            }

            fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(ArrowThickness::new(value as f32))
            }

            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                v.parse::<f32>()
                    .map(ArrowThickness::new)
                    .map_err(|_| E::custom(format!("invalid arrow thickness '{v}'")))
            }

            fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
            where
                E: de::Error,
            {
                self.visit_str(&v)
            }
        }

        deserializer.deserialize_any(ThicknessVisitor)
    }
}

impl Default for ArrowThickness {
    fn default() -> Self {
        Self(Self::DEFAULT)
    }
}

impl VectorArrow3d {
    fn default_scale() -> f64 {
        1.0
    }

    fn default_color() -> Color {
        Color::WHITE
    }

    fn default_show_name() -> bool {
        true
    }

    fn default_thickness() -> ArrowThickness {
        ArrowThickness::default()
    }

    fn default_label_position() -> LabelPosition {
        LabelPosition::default()
    }
}

impl Asset for VectorArrow3d {
    const NAME: &'static str = "vector_arrow";
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct Camera;

#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct BodyAxes {
    pub entity_id: EntityId,
    pub scale: f32,
}

impl Asset for BodyAxes {
    const NAME: &'static str = "body_axes";
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub enum Mesh {
    Sphere { radius: f32 },
    Box { x: f32, y: f32, z: f32 },
    Cylinder { radius: f32, height: f32 },
    Plane { width: f32, depth: f32 },
}

impl Mesh {
    pub fn cuboid(x: f32, y: f32, z: f32) -> Self {
        Self::Box { x, y, z }
    }

    pub fn sphere(radius: f32) -> Self {
        Self::Sphere { radius }
    }

    pub fn plane(width: f32, depth: f32) -> Self {
        Self::Plane { width, depth }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct Glb(pub String);

impl Asset for Mesh {
    const NAME: &'static str = "mesh";
}

impl Asset for Glb {
    const NAME: &'static str = "glb";
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq, Default)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct Material {
    pub base_color: Color,
    #[serde(default)]
    pub emissivity: f32,
}

impl Material {
    pub fn color(r: f32, g: f32, b: f32) -> Self {
        Material {
            base_color: Color::rgb(r, g, b),
            emissivity: 0.0,
        }
    }

    pub fn color_with_alpha(r: f32, g: f32, b: f32, a: f32) -> Self {
        Material {
            base_color: Color::rgba(r, g, b, a),
            emissivity: 0.0,
        }
    }

    pub fn color_with_emissivity(r: f32, g: f32, b: f32, emissivity: f32) -> Self {
        Material {
            base_color: Color::rgb(r, g, b),
            emissivity,
        }
    }

    pub fn with_color(color: Color) -> Self {
        Material {
            base_color: color,
            emissivity: 0.0,
        }
    }
}

impl Asset for Material {
    const NAME: &'static str = "material";
}

pub fn default_ellipsoid_scale_expr() -> String {
    "(1, 1, 1)".to_string()
}

pub fn default_ellipsoid_color() -> Color {
    Color::WHITE
}

pub fn default_ellipsoid_confidence_interval() -> f32 {
    70.0
}

pub fn default_ellipsoid_show_grid() -> bool {
    false
}

pub fn default_ellipsoid_grid_color() -> Color {
    Color::BLACK
}

pub fn default_glb_scale() -> f32 {
    1.0
}

pub fn default_glb_translate() -> (f32, f32, f32) {
    (0.0, 0.0, 0.0)
}

pub fn default_glb_rotate() -> (f32, f32, f32) {
    (0.0, 0.0, 0.0)
}

fn default_glb_animations() -> Vec<JointAnimation> {
    Vec::new()
}

/// How an animation binding samples its telemetry inputs at the playhead.
#[derive(Debug, Default, Serialize, Deserialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum JointInterpolation {
    #[default]
    Linear,
    Step,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct JointAnimation {
    #[serde(default)]
    pub interpolation: JointInterpolation,
    pub joint_name: String,
    pub eql_expr: String,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub enum Object3DMesh {
    Glb {
        path: String,
        #[serde(default = "default_glb_scale")]
        scale: f32,
        #[serde(default = "default_glb_translate")]
        translate: (f32, f32, f32),
        #[serde(default = "default_glb_rotate")]
        rotate: (f32, f32, f32),
        #[serde(default = "default_glb_animations")]
        animations: Vec<JointAnimation>,
        /// Overrides the GLB's own material emissive so it self-illuminates
        /// (0.0 = use the file's material unchanged). Mirrors `Material::emissivity`.
        #[serde(default)]
        emissivity: f32,
        /// View-dependent rim glow strength, independent from surface emissivity.
        #[serde(default)]
        glow: f32,
        /// Optional rim glow color. Defaults to white when `glow` is non-zero.
        #[serde(default)]
        glow_color: Option<Color>,
    },
    Mesh {
        mesh: Mesh,
        material: Material,
    },
    Ellipsoid {
        #[serde(default = "default_ellipsoid_scale_expr")]
        scale: String,
        #[serde(default = "default_ellipsoid_color")]
        color: Color,
        #[serde(default)]
        error_covariance_cholesky: Option<String>,
        #[serde(default)]
        error_covariance: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error_covariance_cholesky_kernel: Option<DisplayKernelBinding>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error_covariance_kernel: Option<DisplayKernelBinding>,
        #[serde(default = "default_ellipsoid_confidence_interval")]
        error_confidence_interval: f32,
        #[serde(default = "default_ellipsoid_show_grid")]
        show_grid: bool,
        #[serde(default = "default_ellipsoid_grid_color")]
        grid_color: Color,
    },
}

impl Object3DMesh {
    /// Create a GLB mesh with default scale (1.0), translate (0,0,0), and rotate (0,0,0)
    pub fn glb(path: impl Into<String>) -> Self {
        Self::Glb {
            path: path.into(),
            scale: default_glb_scale(),
            translate: default_glb_translate(),
            rotate: default_glb_rotate(),
            animations: default_glb_animations(),
            emissivity: 0.0,
            glow: 0.0,
            glow_color: None,
        }
    }

    pub fn path(&self) -> Option<&str> {
        match self {
            Self::Glb { path, .. } => Some(path),
            _ => None,
        }
    }
}

impl fmt::Display for Object3DMesh {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Glb { path, .. } => write!(f, "GLB '{}'", path),
            Self::Mesh { mesh, .. } => match mesh {
                Mesh::Sphere { radius } => write!(f, "Sphere(radius={})", radius),
                Mesh::Box { x, y, z } => write!(f, "Box({}x{}x{})", x, y, z),
                Mesh::Cylinder { radius, height } => {
                    write!(f, "Cylinder(radius={}, height={})", radius, height)
                }
                Mesh::Plane { width, depth } => write!(f, "Plane({}x{})", width, depth),
            },
            Self::Ellipsoid { .. } => write!(f, "Ellipsoid"),
        }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub enum Object3DIconSource {
    Path(String),
    Builtin(String),
}

pub fn default_icon_color() -> Color {
    Color {
        r: 1.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    }
}

pub fn default_icon_size() -> f32 {
    32.0
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub struct VisRange {
    #[serde(default)]
    pub min: f32,
    #[serde(default = "vis_range_default_max")]
    pub max: f32,
    #[serde(default)]
    pub fade_distance: f32,
}

fn vis_range_default_max() -> f32 {
    f32::MAX
}

impl Default for VisRange {
    fn default() -> Self {
        Self {
            min: 0.0,
            max: f32::MAX,
            fade_distance: 0.0,
        }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub struct Object3DIcon {
    pub source: Object3DIconSource,
    #[serde(default = "default_icon_color")]
    pub color: Color,
    #[serde(default = "default_icon_size")]
    pub size: f32,
    #[serde(default)]
    pub visibility_range: Option<VisRange>,
    /// Built-in icons draw from the filled Material Symbols; `false` draws
    /// the outline style (a ring for `radio_button_unchecked`).
    #[serde(default = "default_true")]
    pub fill: bool,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct Thruster {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub body_frame: bool,
    pub position: (f32, f32, f32),
    /// Exhaust direction for scalar `intensity`. Omit for vector `intensity` (direction from EQL).
    #[serde(default)]
    pub direction: Option<(f32, f32, f32)>,
    pub intensity: String,
    /// Built-in particle preset (`plume`, default, or `cold_gas`) — or a hanabi
    /// `.effect` asset path (detected by the `.effect` suffix), resolved like
    /// GLB paths (`db:` keys via the DB Asset Server).
    #[serde(default = "Thruster::default_effect")]
    pub effect: String,
    /// Additional stacked effect layers rendered from the same emitter
    /// (KDL: repeated `effect "path"` child nodes). The standard use is a
    /// camera-facing halo layer over a velocity-stretched core so the plume
    /// keeps its volume from every viewing angle — one thruster node instead
    /// of duplicate emitters. `emission_rate`/`light` apply to the primary
    /// `effect` only; layers always use their authored rates.
    #[serde(default)]
    pub extra_effects: Vec<String>,
    /// Particles/second at intensity 1.0. For preset effects, absent means
    /// [`Thruster::default_emission_rate`]; for `.effect` files, absent means
    /// "use the rate authored inside the effect file" and a value overrides it.
    #[serde(default)]
    pub emission_rate: Option<f32>,
    #[serde(default = "Thruster::default_cutoff")]
    pub cutoff: f32,
    /// Vector-mode only: maps the EQL vector's magnitude onto the `0..1` intensity range.
    #[serde(default = "Thruster::default_scale")]
    pub scale: f32,
    /// Optional dynamic light at the nozzle, scaled by the same intensity
    /// signal as the particle spawn rate. Additive plume particles emit no
    /// light of their own, so this is what illuminates the nozzle, structure,
    /// and ground. Emitter-level config — not part of the `.effect` file
    /// (that is a pure bevy_hanabi asset).
    #[serde(default)]
    pub light: Option<ThrusterLight>,
    /// Optional apparent-temperature profile for sensor-camera rendering.
    ///
    /// Temperatures describe the particle effect's LWIR appearance, not a
    /// radiometric measurement of the physical exhaust. One profile applies
    /// to every visual effect layer on this thruster. Use separate thruster
    /// nodes when layers need different thermal profiles.
    #[serde(default)]
    pub thermal: Option<ThrusterThermal>,
}

/// Apparent-temperature profile for thermally rendered thruster particles.
#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq)]
#[serde(try_from = "ThrusterThermalRepr")]
pub struct ThrusterThermal {
    /// Apparent temperature at particle birth, in degrees Celsius.
    pub temperature_c: f32,
    /// Apparent temperature at the end of the particle lifetime, in degrees
    /// Celsius. The value interpolates linearly over normalized particle age.
    pub end_temperature_c: f32,
    /// Effective LWIR emissivity in the inclusive range 0..=1.
    pub emissivity: f32,
}

impl ThrusterThermal {
    pub const MIN_TEMPERATURE_C: f32 = -100.0;
    pub const MAX_TEMPERATURE_C: f32 = 3000.0;

    pub fn new(
        temperature_c: f32,
        end_temperature_c: Option<f32>,
        emissivity: f32,
    ) -> Result<Self, &'static str> {
        let thermal = Self {
            temperature_c,
            end_temperature_c: end_temperature_c.unwrap_or(temperature_c),
            emissivity,
        };
        thermal.validate()?;
        Ok(thermal)
    }

    pub fn validate(&self) -> Result<(), &'static str> {
        if !self.temperature_c.is_finite()
            || !(Self::MIN_TEMPERATURE_C..=Self::MAX_TEMPERATURE_C).contains(&self.temperature_c)
        {
            return Err("temperature_c must be finite and between -100 and 3000 degrees Celsius");
        }
        if !self.end_temperature_c.is_finite()
            || !(Self::MIN_TEMPERATURE_C..=Self::MAX_TEMPERATURE_C)
                .contains(&self.end_temperature_c)
        {
            return Err(
                "end_temperature_c must be finite and between -100 and 3000 degrees Celsius",
            );
        }
        if !self.emissivity.is_finite() || !(0.0..=1.0).contains(&self.emissivity) {
            return Err("emissivity must be finite and between 0 and 1");
        }
        Ok(())
    }
}

#[derive(Deserialize)]
struct ThrusterThermalRepr {
    temperature_c: f32,
    #[serde(default)]
    end_temperature_c: Option<f32>,
    #[serde(default = "default_thermal_emissivity")]
    emissivity: f32,
}

impl TryFrom<ThrusterThermalRepr> for ThrusterThermal {
    type Error = &'static str;

    fn try_from(repr: ThrusterThermalRepr) -> Result<Self, Self::Error> {
        Self::new(repr.temperature_c, repr.end_temperature_c, repr.emissivity)
    }
}

fn default_thermal_emissivity() -> f32 {
    1.0
}

/// Bevy light attached to a thruster: a point light, or — when `spot_angle`
/// is set — a spot light aimed down the exhaust axis. Mirrors pyrotechnique's
/// `LightConfig` so tuned values port 1:1.
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub struct ThrusterLight {
    /// Linear RGB, 0-1 per channel.
    pub color: (f32, f32, f32),
    /// Peak luminous power in lumens (at intensity = 1). Illuminance at
    /// distance d is `lm / (4 pi d^2)` lux; megalumens are normal for an
    /// engine that must read against a ~100 klx sun.
    pub intensity: f32,
    /// Range in meters beyond which the light has no effect.
    #[serde(default = "ThrusterLight::default_range")]
    pub range: f32,
    /// Meters down the exhaust axis from the thruster position. Emitters
    /// usually sit inside the nozzle; the light wants to hang at/below the
    /// exit plane so it does not blast the bell interior at point-blank range.
    #[serde(default)]
    pub offset: f32,
    /// Full cone angle in degrees for a spot light down the exhaust axis;
    /// absent = omnidirectional point light.
    #[serde(default)]
    pub spot_angle: Option<f32>,
    /// Cast shadows (expensive — keep to one or two lights per scene).
    #[serde(default)]
    pub shadows: bool,
}

impl ThrusterLight {
    pub fn default_range() -> f32 {
        30.0
    }
}

impl Thruster {
    pub fn default_emission_rate() -> f32 {
        400.0
    }

    pub fn default_cutoff() -> f32 {
        0.02
    }

    pub fn default_scale() -> f32 {
        1.0
    }

    pub fn default_effect() -> String {
        "plume".to_string()
    }

    pub fn vector_intensity(&self) -> bool {
        self.direction.is_none()
    }

    /// All effect layers, primary first.
    pub fn effect_layers(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.effect.as_str()).chain(self.extra_effects.iter().map(String::as_str))
    }

    /// True when `effect` names a hanabi `.effect` asset file rather than a
    /// built-in preset.
    pub fn effect_is_file(&self) -> bool {
        Self::effect_path_is_file(&self.effect)
    }

    pub fn effect_path_is_file(effect: &str) -> bool {
        effect.ends_with(".effect")
    }
}

/// Maps a built-in icon name (snake_case) to its Material Icons Unicode codepoint.
pub fn builtin_icon_char(name: &str) -> Option<char> {
    let cp: u32 = match name {
        "satellite_alt" => 0xeb3a,
        "satellite" => 0xe562,
        "rocket_launch" => 0xeb9b,
        "rocket" => 0xeba5,
        "flight" => 0xe539,
        "flight_takeoff" => 0xe53d,
        "public" => 0xe80b,
        "language" => 0xe894,
        "circle" => 0xef4a,
        "fiber_manual_record" => 0xe061,
        "star" => 0xe838,
        "star_outline" => 0xe83a,
        "location_on" => 0xe0c8,
        "place" => 0xe55f,
        "adjust" => 0xe39e,
        "gps_fixed" => 0xe1b3,
        "my_location" => 0xe55c,
        "explore" => 0xe87a,
        "navigation" => 0xe55d,
        "near_me" => 0xe569,
        "diamond" => 0xead5,
        "hexagon" => 0xeb39,
        "change_history" => 0xe86b,
        "lens" => 0xe3fa,
        "panorama_fish_eye" => 0xe40c,
        "radio_button_unchecked" => 0xe836,
        "check_box_outline_blank" => 0xe835,
        "crop_square" => 0xe3c6,
        "brightness_1" => 0xe3a6,
        "flare" => 0xef4e,
        "wb_sunny" => 0xe430,
        "bolt" => 0xea0b,
        _ => return None,
    };
    char::from_u32(cp)
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct Object3D {
    pub eql: String,
    pub mesh: Object3DMesh,
    #[serde(default)]
    pub frame: Option<bevy_geo_frames::GeoFrame>,
    #[serde(default)]
    pub frame_orientation: Option<bevy_geo_frames::GeoFrame>,
    #[serde(default)]
    pub orientation: bevy_geo_frames::RotationKind,
    #[serde(default = "default_true")]
    pub sensor_visible: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel: Option<DisplayKernelBinding>,
    pub icon: Option<Object3DIcon>,
    #[serde(default)]
    pub thrusters: Vec<Thruster>,
    #[serde(default)]
    pub mesh_visibility_range: Option<VisRange>,
    #[serde(default)]
    pub node_id: NodeId,
}

impl Asset for Object3D {
    const NAME: &'static str = "object3d";
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct ComponentMonitor {
    /// The component name that we are monitoring.
    ///
    /// NOTE: It may be nice to allow this to be an EQL expression that we
    /// monitor, which can be a simple component_name.
    pub component_name: String,
    pub name: Option<String>,
}

/// A gauge for a geographic position: reads an EQL-bound position expressed
/// in `source` and displays it, converted, in `display` (a spatial frame or
/// LLA) as three labelled values.
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct GeoPositionGauge {
    /// EQL expression yielding a position (a 3-vector), or a pose whose tail 3
    /// elements are the position (e.g. a `world_pos` 7-vector).
    pub eql: String,
    /// Coordinate frame the EQL result is expressed in.
    ///
    /// When `None`, inherits the schematic global `coordinate` frame (same as
    /// viewport `frame`); if that is also unset, the editor falls back to ENU.
    pub source: Option<bevy_geo_frames::GeoFrame>,
    /// Coordinate system to display the position in (a spatial frame or LLA).
    pub display: DisplayFrame,
    pub name: Option<String>,
    /// Ephemeral runtime id bound to the gauge entity (schematic tree
    /// selection); not persisted in KDL. See [`crate::NodeId`].
    #[serde(default)]
    pub node_id: NodeId,
}

/// A gauge for an attitude: reads an EQL-bound quaternion (a bare `[x,y,z,w]`
/// 4-vector, or the head of a `world_pos`-style 7-vector) expressed relative
/// to `source` and renders it as a 3D gimbal against the `display` triad.
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct OrientationGauge {
    /// EQL expression yielding a quaternion (4-vector), or a pose whose head 4
    /// elements are the quaternion (e.g. a `world_pos` 7-vector).
    pub eql: String,
    /// Coordinate frame the quaternion rotates from (body→`source`).
    ///
    /// When `None`, inherits the schematic global `coordinate` frame; if that
    /// is also unset, the editor falls back to ENU.
    pub source: Option<bevy_geo_frames::GeoFrame>,
    /// Frame whose triad (axis labels / physical directions) the gimbal draws.
    /// `None` defaults to NED. LLA is geodetic, not a rotation frame, so only
    /// the Cartesian frames are valid here.
    pub display: Option<bevy_geo_frames::GeoFrame>,
    /// Attitude quaternion (`[x, y, z, w]`, body→`source`) shown as neutral:
    /// the displayed attitude is `q · reference⁻¹`. `None` means identity
    /// (raw component attitude).
    #[serde(default)]
    pub reference: Option<[f64; 4]>,
    pub name: Option<String>,
    /// Ephemeral runtime id bound to the gauge entity (schematic tree
    /// selection); not persisted in KDL. See [`crate::NodeId`].
    #[serde(default)]
    pub node_id: NodeId,
}

/// An artificial horizon (attitude indicator): reads an EQL-bound pose and
/// renders pitch and bank as a cockpit-view horizon.
///
/// There is deliberately no `display` field: a horizon is intrinsically local,
/// so the frame choice only matters as the `source` of the incoming attitude.
/// In ECEF the local vertical is derived from the pose's own position, so the
/// expression must yield a full pose there.
#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct HorizonGauge {
    /// EQL expression yielding a pose (`world_pos`-style 7-vector), or a bare
    /// quaternion 4-vector when `source` is a local tangent frame.
    pub eql: String,
    /// Coordinate frame the quaternion rotates from (body→`source`).
    ///
    /// When `None`, inherits the schematic global `coordinate` frame; if that
    /// is also unset, the editor falls back to ENU.
    pub source: Option<bevy_geo_frames::GeoFrame>,
    /// Attitude quaternion (`[x, y, z, w]`, body→`source`) shown as level: the
    /// displayed attitude is `q · reference⁻¹`. `None` means identity (raw
    /// component attitude).
    #[serde(default)]
    pub reference: Option<[f64; 4]>,
    pub name: Option<String>,
    /// Ephemeral runtime id bound to the gauge entity (schematic tree
    /// selection); not persisted in KDL. See [`crate::NodeId`].
    #[serde(default)]
    pub node_id: NodeId,
}

/// Display coordinate choice for a [`GeoPositionGauge`]: the spatial
/// [`bevy_geo_frames::GeoFrame`]s plus geodetic latitude/longitude/altitude.
#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Default)]
pub enum DisplayFrame {
    ECEF,
    #[default]
    NED,
    ENU,
    /// Geodetic latitude/longitude/altitude (deg, deg, m).
    LLA,
}

impl DisplayFrame {
    /// The matching [`bevy_geo_frames::GeoFrame`], or `None` for
    /// [`DisplayFrame::LLA`] (which is not a Cartesian frame).
    pub fn geo_frame(self) -> Option<bevy_geo_frames::GeoFrame> {
        match self {
            DisplayFrame::ECEF => Some(bevy_geo_frames::GeoFrame::ECEF),
            DisplayFrame::NED => Some(bevy_geo_frames::GeoFrame::NED),
            DisplayFrame::ENU => Some(bevy_geo_frames::GeoFrame::ENU),
            DisplayFrame::LLA => None,
        }
    }

    /// Parse from a case-insensitive string (`ECEF`, `NED`, `ENU`, `LLA`).
    pub fn from_str_ci(s: &str) -> Option<Self> {
        match s.to_ascii_uppercase().as_str() {
            "ECEF" => Some(DisplayFrame::ECEF),
            "NED" => Some(DisplayFrame::NED),
            "ENU" => Some(DisplayFrame::ENU),
            "LLA" => Some(DisplayFrame::LLA),
            _ => None,
        }
    }

    /// Uppercase tag used in KDL (`ECEF`, `NED`, `ENU`, `LLA`).
    pub fn as_str(self) -> &'static str {
        match self {
            DisplayFrame::ECEF => "ECEF",
            DisplayFrame::NED => "NED",
            DisplayFrame::ENU => "ENU",
            DisplayFrame::LLA => "LLA",
        }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Default)]
pub enum OverlayShape {
    #[default]
    Ring,
    Circle,
    Cross,
    Plus,
    Diamond,
    Box,
}

impl OverlayShape {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ring => "ring",
            Self::Circle => "circle",
            Self::Cross => "cross",
            Self::Plus => "plus",
            Self::Diamond => "diamond",
            Self::Box => "box",
        }
    }

    pub fn from_str_ci(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "ring" => Some(Self::Ring),
            "circle" | "dot" => Some(Self::Circle),
            "cross" | "x" => Some(Self::Cross),
            "plus" | "+" => Some(Self::Plus),
            "diamond" => Some(Self::Diamond),
            "box" | "rect" => Some(Self::Box),
            _ => None,
        }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub enum VideoOverlay {
    Marker {
        pos: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        size: Option<String>,
        #[serde(default)]
        shape: OverlayShape,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        radius: Option<f32>,
        #[serde(default = "default_overlay_color")]
        color: Color,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        line_width: Option<f32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label_eql: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        highlight_eql: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        highlight_mask: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        highlight_color: Option<Color>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        group: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        filter_eql: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_age_ms: Option<u64>,
    },
    Ellipse {
        center: String,
        covariance: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        active: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        confidence: Option<f64>,
        #[serde(default = "default_overlay_color")]
        color: Color,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        line_width: Option<f32>,
        #[serde(default)]
        dashed: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        label: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_age_ms: Option<u64>,
    },
}

fn default_overlay_color() -> Color {
    Color::WHITE
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub struct VideoStream {
    /// Message name of the frames: H.264 access units, or raw pixels when a
    /// sensor camera with this name is registered (e.g. "drone.scene_cam")
    pub msg_name: String,
    /// Display name for the tile
    pub name: Option<String>,
    /// Pixel space of the overlay coordinates. Defaults to the video's own size,
    /// which is only known once a frame arrives.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    /// EQL `(entrance_ns, latency_ns)` or `capture_ns`: shows the frame captured
    /// then, instead of the one at the playhead
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame_time_eql: Option<String>,
    /// Declarative 2D telemetry overlays drawn in source-image pixel space
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub overlays: Vec<VideoOverlay>,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub struct LogStream {
    /// Message name for the log entry stream (e.g. "fsw.log")
    pub msg_name: String,
    /// Display name for the tile
    pub name: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum TelemetryFormat {
    #[default]
    Scalar,
    Enum,
    Age,
    LatencyAge,
    Uv,
    Size2d,
    Vec3,
    CountPositive,
    Cov2dAxes,
    AltEcef,
    AttCovNed,
    AttErrNed,
    CamGeom,
    CamProjUv,
}

impl TelemetryFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Enum => "enum",
            Self::Age => "age",
            Self::LatencyAge => "latency_age",
            Self::Uv => "uv",
            Self::Size2d => "size2d",
            Self::Vec3 => "vec3",
            Self::CountPositive => "count_positive",
            Self::Cov2dAxes => "cov2d_axes",
            Self::AltEcef => "alt_ecef",
            Self::AttCovNed => "att_cov_ned",
            Self::AttErrNed => "att_err_ned",
            Self::CamGeom => "cam_geom",
            Self::CamProjUv => "cam_proj_uv",
        }
    }

    pub fn from_str_ci(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "scalar" => Some(Self::Scalar),
            "enum" => Some(Self::Enum),
            "age" => Some(Self::Age),
            "latency_age" => Some(Self::LatencyAge),
            "uv" => Some(Self::Uv),
            "size2d" => Some(Self::Size2d),
            "vec3" => Some(Self::Vec3),
            "count_positive" => Some(Self::CountPositive),
            "cov2d_axes" => Some(Self::Cov2dAxes),
            "alt_ecef" => Some(Self::AltEcef),
            "att_cov_ned" => Some(Self::AttCovNed),
            "att_err_ned" => Some(Self::AttErrNed),
            "cam_geom" => Some(Self::CamGeom),
            "cam_proj_uv" => Some(Self::CamProjUv),
            _ => None,
        }
    }

    /// Whether the readout depends on a camera, so `cam_params` is required.
    pub fn needs_camera(self) -> bool {
        matches!(self, Self::CamGeom | Self::CamProjUv)
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq, Default)]
pub struct TelemetryField {
    pub label: String,
    pub eql: String,
    #[serde(default)]
    pub column: u8,
    #[serde(default)]
    pub format: TelemetryFormat,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub offset: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub precision: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    #[serde(default)]
    pub signed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub enum_map: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bitmask: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filter_eql: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub index_eql: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_age_ms: Option<u64>,
    /// Optional `[fx, fy, cx, cy, width, height, yaw_c2b_deg, pitch_c2b_deg, roll_c2b_deg]`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cam_params: Option<[f64; 9]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geoid_undulation_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<Color>,
}

fn default_section_columns() -> u8 {
    1
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub struct TelemetrySection {
    pub title: String,
    #[serde(default = "default_section_columns")]
    pub columns: u8,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub col_titles: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fields: Vec<TelemetryField>,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
pub struct TelemetryPanel {
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_size: Option<f32>,
    #[serde(default = "default_true")]
    pub hide_empty: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sections: Vec<TelemetrySection>,
}

fn default_format() -> String {
    "rgba".to_string()
}

fn default_fps() -> f32 {
    30.0
}

fn default_rot_offset() -> [f64; 3] {
    [0.0, 0.0, 0.0]
}

fn default_sensor_effect_params() -> serde_json::Value {
    serde_json::json!({})
}

pub fn vertical_fov_from_hfov(hfov_degrees: f32, width: u32, height: u32) -> f32 {
    let aspect_scale = height as f32 / width as f32;
    (2.0 * ((hfov_degrees.to_radians() * 0.5).tan() * aspect_scale).atan()).to_degrees()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermalTagConfig {
    pub entity_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
    pub temperature_c: f32,
    pub emissivity: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SensorCameraConfig {
    pub entity_name: String,
    pub camera_name: String,
    pub width: u32,
    pub height: u32,
    pub fov_degrees: f32,
    pub near: f32,
    pub far: f32,
    pub pos_offset: [f64; 3],
    #[serde(default = "default_rot_offset")]
    pub rot_offset: [f64; 3],
    #[serde(default = "default_format")]
    pub format: String,
    #[serde(default)]
    pub effect: String,
    /// Complete look parameters, validated by [`crate::SensorEffect::parse`].
    #[serde(default = "default_sensor_effect_params")]
    pub effect_params: serde_json::Value,
    #[serde(default)]
    pub lens_hfov_degrees: Option<f32>,
    #[serde(default)]
    pub create_frustum: bool,
    #[serde(default)]
    pub show_ellipsoids: bool,
    #[serde(default = "default_viewport_frustums_color")]
    pub frustums_color: Color,
    #[serde(default = "default_viewport_projection_color")]
    pub projection_color: Color,
    #[serde(default = "default_viewport_frustums_thickness")]
    pub frustums_thickness: f32,
    /// Marks the image-up direction on this camera's frustum.
    #[serde(default)]
    pub frustums_up_marker: FrustumUpMarker,
    /// Repeats [`Self::frustums_up_marker`] along the top of this camera's own
    /// pane. On by default, unlike the viewport one: that pane exists only to
    /// show this camera's image, so the marker annotates rather than clutters.
    #[serde(default = "default_true")]
    pub frustums_up_marker_overlay: bool,
    /// Target rendering rate in frames per second of sim time. The headless
    /// render server emits one frame per camera every `1 / fps` µs of sim time.
    #[serde(default = "default_fps")]
    pub fps: f32,
    /// Same meaning as KDL `viewport cinematic=#true`.
    #[serde(default)]
    pub cinematic: bool,
    /// Scene exposure. Required by `lwir`; absent + `cinematic` uses
    /// [`CINEMATIC_DEFAULT_EV100`].
    #[serde(default)]
    pub ev100: Option<f32>,
    /// Viewport `bloom { … }`. Absent + `cinematic` uses the cinematic preset.
    #[serde(default)]
    pub bloom: Option<BloomConfig>,
    /// Schematic `environment { … }`. Absent + `cinematic` uses
    /// [`cinematic_house_environment`].
    #[serde(default)]
    pub environment: Option<EnvironmentConfig>,
    /// Opacity of the filled 3D frustum volume, independent of the edge and
    /// 2D-projection colors. Kept last so older serialized camera records can
    /// default the newly appended field.
    #[serde(default = "default_frustums_face_alpha")]
    pub frustums_face_alpha: f32,
    /// Render from the replayed scene in the editor instead of recording frames
    /// through the native render server. Supported on desktop and WebGPU.
    #[serde(default)]
    pub render_local: bool,
}

impl Default for SensorCameraConfig {
    fn default() -> Self {
        Self {
            render_local: false,
            entity_name: String::new(),
            camera_name: String::new(),
            width: 0,
            height: 0,
            fov_degrees: 90.0,
            near: 0.01,
            far: 1000.0,
            pos_offset: [0.0; 3],
            rot_offset: [0.0; 3],
            format: default_format(),
            effect: String::new(),
            effect_params: default_sensor_effect_params(),
            lens_hfov_degrees: None,
            create_frustum: false,
            show_ellipsoids: false,
            frustums_color: default_viewport_frustums_color(),
            frustums_face_alpha: default_frustums_face_alpha(),
            projection_color: default_viewport_projection_color(),
            frustums_thickness: default_viewport_frustums_thickness(),
            frustums_up_marker: FrustumUpMarker::None,
            frustums_up_marker_overlay: true,
            fps: default_fps(),
            cinematic: false,
            ev100: None,
            bloom: None,
            environment: None,
        }
    }
}

impl SensorCameraConfig {
    pub fn sensor_effect(&self) -> Result<crate::SensorEffect, crate::SensorEffectError> {
        crate::SensorEffect::parse(&self.effect, &self.effect_params, self.ev100)
    }

    pub fn resolved_environment(&self) -> Option<EnvironmentConfig> {
        if !self.cinematic {
            return None;
        }
        Some(
            self.environment
                .clone()
                .unwrap_or_else(cinematic_house_environment),
        )
    }

    pub fn cinematic_ev100(&self) -> f32 {
        self.ev100.unwrap_or(CINEMATIC_DEFAULT_EV100)
    }
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq, Default)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct QueryTable {
    pub name: Option<String>,
    pub query: String,
    pub query_type: QueryType,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct ActionPane {
    pub name: String,
    pub lua: String,
}

#[derive(Debug, Serialize, Deserialize, Clone, PartialEq)]
#[cfg_attr(feature = "bevy", derive(bevy::prelude::Component))]
pub struct QueryPlot {
    pub name: String,
    pub query: String,
    pub refresh_interval: Duration,
    pub auto_refresh: bool,
    pub color: Color,
    pub query_type: QueryType,
    /// Plot mode: TimeSeries (default) or XY for arbitrary X/Y plotting
    #[serde(default)]
    pub plot_mode: PlotMode,
    /// Optional X-axis label (only used in XY mode)
    #[serde(default)]
    pub x_label: Option<String>,
    /// Optional Y-axis label
    #[serde(default)]
    pub y_label: Option<String>,
    #[serde(default)]
    pub node_id: NodeId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Deserialize, Serialize)]
pub enum QueryType {
    #[default]
    EQL,
    SQL,
}

/// Plot mode for query plots - determines how the X-axis is interpreted and displayed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Deserialize, Serialize)]
pub enum PlotMode {
    /// Time-series mode: X-axis represents time, labels formatted as durations
    #[default]
    TimeSeries,
    /// XY mode: X-axis represents arbitrary numeric values, labels formatted as numbers
    XY,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cinematic_viewport(name: &str) -> Viewport {
        Viewport {
            name: Some(name.to_string()),
            cinematic: true,
            ..Default::default()
        }
    }

    fn cinematic_camera(name: &str) -> SensorCameraConfig {
        SensorCameraConfig {
            camera_name: name.to_string(),
            cinematic: true,
            ..Default::default()
        }
    }

    #[test]
    fn earth_true_deserializes_to_default_config() {
        let env: EnvironmentConfig =
            serde_json::from_str(r#"{"earth":true,"ambient_scale":0.05}"#).unwrap();
        assert!(env.earth.is_some());
        assert!((env.ambient_scale - 0.05).abs() < f32::EPSILON);
    }

    #[test]
    fn one_cinematic_viewport_ok() {
        let schematic = Schematic {
            elems: vec![SchematicElem::Panel(Panel::Viewport(cinematic_viewport(
                "Chase",
            )))],
            ..Default::default()
        };
        validate_single_cinematic_environment(Some(&schematic), &[]).unwrap();
    }

    #[test]
    fn one_cinematic_sensor_camera_ok() {
        validate_single_cinematic_environment(None, &[cinematic_camera("bdx.fpv_cam")]).unwrap();
    }

    #[test]
    fn local_sensor_borrows_cinematic_viewport_environment() {
        let schematic = Schematic {
            elems: vec![SchematicElem::Panel(Panel::Viewport(cinematic_viewport(
                "Chase",
            )))],
            ..Default::default()
        };
        let camera = SensorCameraConfig {
            render_local: true,
            ..cinematic_camera("booster.ir_cam")
        };
        validate_single_cinematic_environment(Some(&schematic), &[camera]).unwrap();
    }

    #[test]
    fn old_sensor_metadata_still_selects_recorded_frames() {
        let mut value = serde_json::to_value(SensorCameraConfig::default()).unwrap();
        value.as_object_mut().unwrap().remove("render_local");
        let config: SensorCameraConfig = serde_json::from_value(value).unwrap();
        assert!(!config.render_local);
    }

    #[test]
    fn two_cinematic_sensor_cameras_err() {
        let err = validate_single_cinematic_environment(
            None,
            &[cinematic_camera("a.cam"), cinematic_camera("b.cam")],
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("a.cam"), "{msg}");
        assert!(msg.contains("b.cam"), "{msg}");
        assert!(msg.contains("Bevy 0.19"), "{msg}");
    }

    #[test]
    fn viewport_and_sensor_camera_err() {
        let schematic = Schematic {
            elems: vec![SchematicElem::Panel(Panel::Viewport(cinematic_viewport(
                "Chase",
            )))],
            ..Default::default()
        };
        let err = validate_single_cinematic_environment(
            Some(&schematic),
            &[cinematic_camera("bdx.fpv_cam")],
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains("Chase"), "{msg}");
        assert!(msg.contains("bdx.fpv_cam"), "{msg}");
    }

    #[test]
    fn cinematic_false_has_no_resolved_environment() {
        let camera = SensorCameraConfig {
            environment: Some(cinematic_house_environment()),
            ..Default::default()
        };
        assert!(camera.resolved_environment().is_none());
    }

    #[test]
    fn cinematic_true_omitted_environment_uses_house_look() {
        let camera = SensorCameraConfig {
            cinematic: true,
            ..Default::default()
        };
        let env = camera.resolved_environment().expect("house look");
        assert!(env.earth.is_some());
        assert!((env.ambient_scale - 0.05).abs() < f32::EPSILON);
        assert_eq!(camera.cinematic_ev100(), CINEMATIC_DEFAULT_EV100);
    }

    #[test]
    fn vertical_fov_follows_aspect() {
        let vfov = vertical_fov_from_hfov(18.0, 640, 512);
        assert!((vfov - 14.442_653).abs() < 1.0e-5);
    }

    #[test]
    fn appended_camera_fields_default_when_absent() {
        let mut value = serde_json::to_value(SensorCameraConfig::default()).unwrap();
        let object = value.as_object_mut().unwrap();
        object.remove("lens_hfov_degrees");
        object.remove("frustums_face_alpha");
        let config: SensorCameraConfig = serde_json::from_value(value).unwrap();
        assert!(config.lens_hfov_degrees.is_none());
        assert!((config.frustums_face_alpha - default_frustums_face_alpha()).abs() < f32::EPSILON);
    }

    #[test]
    fn thruster_thermal_deserialize_defaults_end_temperature_and_emissivity() {
        let profile: ThrusterThermal =
            serde_json::from_value(serde_json::json!({"temperature_c": 1800.0})).unwrap();
        assert_eq!(profile.temperature_c, 1800.0);
        assert_eq!(profile.end_temperature_c, 1800.0);
        assert_eq!(profile.emissivity, 1.0);
    }

    #[test]
    fn thruster_thermal_deserialize_rejects_invalid_values() {
        for value in [
            serde_json::json!({"temperature_c": 3001.0}),
            serde_json::json!({"temperature_c": 100.0, "end_temperature_c": -101.0}),
            serde_json::json!({"temperature_c": 100.0, "emissivity": 1.01}),
        ] {
            assert!(serde_json::from_value::<ThrusterThermal>(value).is_err());
        }
        assert!(ThrusterThermal::new(f32::NAN, None, 1.0).is_err());
        assert!(ThrusterThermal::new(100.0, Some(f32::INFINITY), 1.0).is_err());
        assert!(ThrusterThermal::new(100.0, None, f32::NAN).is_err());
    }

    #[test]
    fn display_kernel_hash_payload_is_canonical_and_excludes_hash() {
        let artifact = DisplayKernelArtifact {
            version: 1,
            hash: "should-not-appear".into(),
            batch_size: 256,
            inputs: vec![DisplayKernelTensor {
                name: "cov".into(),
                component: "drone.nav.covariance".into(),
                shape: vec![6],
                dtype: "f64".into(),
            }],
            outputs: vec![DisplayKernelTensor {
                name: String::new(),
                component: String::new(),
                shape: vec![3, 3],
                dtype: "f64".into(),
            }],
            scalar_mlir: "module {}".into(),
            batched_mlir: "module {}".into(),
        };
        let payload = String::from_utf8(artifact.hash_payload().unwrap()).unwrap();
        assert!(!payload.contains("should-not-appear"));
        assert!(!payload.contains("\"version\""));
        assert_eq!(
            payload,
            r#"{"batch_size":256,"batched_mlir":"module {}","inputs":[{"component":"drone.nav.covariance","dtype":"f64","name":"cov","shape":[6]}],"outputs":[{"dtype":"f64","shape":[3,3]}],"scalar_mlir":"module {}"}"#
        );
        assert_eq!(
            artifact.hash_payload().unwrap(),
            artifact.hash_payload().unwrap()
        );
    }

    #[test]
    fn gauge_panel_label_falls_back_from_name_to_eql_to_default() {
        let mut gauge = HorizonGauge {
            eql: "bdx.world_pos".into(),
            source: None,
            reference: None,
            name: Some("ADI".into()),
            node_id: NodeId::default(),
        };
        assert_eq!(Panel::HorizonGauge(gauge.clone()).label(), "ADI");

        gauge.name = None;
        assert_eq!(Panel::HorizonGauge(gauge.clone()).label(), "bdx.world_pos");

        gauge.name = Some("  ".into());
        assert_eq!(Panel::HorizonGauge(gauge.clone()).label(), "bdx.world_pos");

        gauge.eql = "  ".into();
        assert_eq!(Panel::HorizonGauge(gauge).label(), "Horizon Gauge");
    }
}
