use bevy::camera::visibility::RenderLayers;
use bevy::ecs::{hierarchy::ChildOf, relationship::Relationship};
use bevy::log::warn_once;
use bevy::material::AlphaMode;
use bevy::math::{DMat3, DQuat, DVec3};
use bevy::prelude::Mesh;
use bevy::prelude::*;
use bevy::world_serialization::{WorldAssetRoot, WorldInstance, WorldInstanceSpawner};
use bevy_geo_frames::{GeoContext, GeoFrame, GeoPosition, GeoRotation};
use bevy_mat3_material::{Mat3Material, Mat3Params, Mat3TransformExt, uv_sphere_grid_line_mesh};
use bitvec::prelude::*;
use eql::Expr;
use impeller_bevy::{EntityMap, TelemetryCache};
use impeller_wkt::{
    ComponentValue, CurrentTimestamp, JointInterpolation, Object3D, Object3DIconSource,
};
use nox::Array;
use smallvec::smallvec;

use crate::icon_rasterizer::IconTextureCache;
use crate::iter::JoinDisplayExt;
use crate::plugins::{
    render_layer_alloc::{CINEMATIC_EARTH_RENDER_LAYER, RenderLayerLease},
    scene_environment::CinematicViewport,
};
use crate::rim_glow_material::{RimGlowExt, RimGlowMaterial, RimGlowParams};
use crate::ui::tiles::ViewportConfig;
use crate::{
    BevyExt, Coordinate, EqlContext, MainCamera, plugins::navigation_gizmo::NavGizmoCamera,
};
use bevy::platform::hash::FixedHasher;
use bevy_geo_frames::prelude::*;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::hash::BuildHasher;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::Arc;
type ImportedCameraFilter = (Added<Camera>, Without<NavGizmoCamera>, Without<MainCamera>);

type ImportedCameraQuery<'w, 's> = Query<'w, 's, (Entity, &'static ChildOf), ImportedCameraFilter>;
type GlbSceneQuery<'w, 's> =
    Query<'w, 's, (Entity, &'static ChildOf), (With<Object3DMeshChild>, With<WorldAssetRoot>)>;

pub const ELLIPSOID_RENDER_LAYER: usize = 29;

fn client_asset_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V4(v4) if v4.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(v6) if v6.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        other => other,
    }
}

/// Socket address of the DB assets HTTP server for a DB TCP address
/// (TCP port + offset; unspecified bind IPs mapped to loopback).
pub fn assets_http_addr(connection_addr: SocketAddr) -> SocketAddr {
    SocketAddr::new(
        client_asset_ip(connection_addr.ip()),
        connection_addr
            .port()
            .saturating_add(impeller::ASSETS_HTTP_PORT_OFFSET),
    )
}

pub fn assets_http_base(connection_addr: SocketAddr) -> String {
    let addr = assets_http_addr(connection_addr);
    match addr.ip() {
        IpAddr::V4(v4) => format!("http://{v4}:{}", addr.port()),
        IpAddr::V6(v6) => format!("http://[{v6}]:{}", addr.port()),
    }
}

/// Resolves schematic asset paths (`db:…`) to the embedded HTTP assets URL.
pub fn resolve_db_asset_url(path: &str, connection_addr: Option<SocketAddr>) -> String {
    resolve_db_endpoint(
        path,
        connection_addr
            .map(impeller_bevy::DbEndpoint::from_socket)
            .as_ref(),
    )
}

pub fn resolve_db_endpoint(path: &str, endpoint: Option<&impeller_bevy::DbEndpoint>) -> String {
    if let Some(name) = path.strip_prefix("db:") {
        let name = name.trim_start_matches('/');
        match endpoint {
            Some(endpoint) => endpoint.assets_url(name).to_string(),
            None => {
                let base = assets_http_base("127.0.0.1:2240".parse().expect("valid addr"));
                impeller::asset_http_url(&base, name)
            }
        }
    } else {
        path.to_string()
    }
}

/// Like [`resolve_db_asset_url`], but when `local_root` is set (local
/// iteration via CLI `--kdl`) a `db:` key that exists under the local assets
/// root resolves to the bare relative path instead, so it loads — and
/// hot-reloads — from disk rather than the DB.
pub fn resolve_db_asset_url_prefer_local(
    path: &str,
    endpoint: Option<&impeller_bevy::DbEndpoint>,
    local_root: Option<&std::path::Path>,
) -> String {
    if let Some(root) = local_root
        && let Some(key) = path.strip_prefix("db:")
    {
        let key = key.trim_start_matches('/');
        if root.join(key).is_file() {
            bevy::log::info_once!(
                key = %key,
                root = %root.display(),
                "db asset shadowed by local file (--kdl session)"
            );
            return key.to_string();
        }
    }
    resolve_db_endpoint(path, endpoint)
}

/// Local assets root override for `db:` keys: set when the session was opened
/// with a CLI `--kdl` schematic (local iteration), `None` otherwise.
pub fn local_assets_root(
    initial_kdl: Option<&crate::plugins::kdl_document::InitialKdlPath>,
) -> Option<std::path::PathBuf> {
    if initial_kdl?.0.is_some() {
        crate::plugins::env_asset_source::resolve_assets_dir()
    } else {
        None
    }
}

/// ExprObject3D component that holds an EQL expression for dynamic positioning
#[derive(Component)]
pub struct Object3DState {
    pub compiled_expr: Option<CompiledExpr>,
    pub scale_expr: Option<CompiledExpr>,
    pub scale_error: Option<CompileError>,
    /// When set, ellipsoid shape is driven by error covariance (Mat3 path); evaluated each frame.
    pub error_covariance_cholesky_expr: Option<CompiledExpr>,
    /// When set, ellipsoid shape is driven by symmetric error covariance P; Cholesky-decomposed each frame.
    pub error_covariance_expr: Option<CompiledExpr>,
    pub last_pose_kernel_input: Option<Vec<u8>>,
    pub last_cov_kernel_input: Option<Vec<u8>>,
    pub joint_animations: Vec<(String, String, JointInterpolation)>, // Compiled when the scene loads.
    pub data: Object3D,
}

#[derive(Component, Reflect)]
pub struct EllipsoidVisual {
    pub color: impeller_wkt::Color,
    pub oversized: bool,
    pub max_extent: f32,
}

/// Component attached to joint entities for animation
/// The compiled_expr is filled in lazily on first access when the EQL context is available
#[derive(Component)]
pub struct JointAnimationComponent {
    // pub eql_expr: String,
    pub compiled_expr: CompiledExpr,
    pub original_transform: Transform,
    pub interpolation: JointInterpolation,
}

#[derive(Default)]
pub struct EditableEQL {
    pub eql: String,
    pub compiled_expr: Option<CompiledExpr>,
}

impl EditableEQL {
    pub fn new(eql: String, compiled_expr: CompiledExpr) -> Self {
        Self {
            eql,
            compiled_expr: Some(compiled_expr),
        }
    }

    /// Retry a spawn-time compile that failed because the component set was
    /// still empty or partial. No-op when the text is empty or already compiled.
    ///
    /// `geo` must be the schematic `coordinate` origin: a retry that fell back
    /// to the default origin would silently misplace ECEF converters.
    pub fn retry_compile(&mut self, ctx: &eql::Context, geo: &GeoContext) {
        self.retry_compile_with(ctx, &EqlCompileCtx::new(geo));
    }

    /// Same as [`Self::retry_compile`], keeping the viewport/object `frame=`.
    pub fn retry_compile_with(&mut self, ctx: &eql::Context, compile_ctx: &EqlCompileCtx<'_>) {
        if self.eql.trim().is_empty() || self.compiled_expr.is_some() {
            return;
        }
        if let Ok(expr) = ctx.parse_str(&self.eql) {
            self.compiled_expr = compile_eql_expr_with_ctx(expr, compile_ctx).ok();
        }
    }
}

/// Schematic origin plus the compile-site `frame=` for body-frame translate/direction.
#[derive(Clone, Copy)]
pub struct EqlCompileCtx<'a> {
    pub geo: &'a GeoContext,
    pub frame: Option<GeoFrame>,
}

impl<'a> EqlCompileCtx<'a> {
    pub fn new(geo: &'a GeoContext) -> Self {
        Self { geo, frame: None }
    }

    pub fn with_frame(mut self, frame: Option<GeoFrame>) -> Self {
        self.frame = frame;
        self
    }
}

#[derive(Component)]
pub struct Object3DIconState {
    pub billboards: HashMap<Entity, Entity>,
    pub icon_min_distance: f32,
    pub icon_max_distance: f32,
    pub icon_fade_distance: f32,
    pub icon_base_alpha: f32,
    pub screen_size_px: f32,
    pub billboard_material: Handle<StandardMaterial>,
    pub billboard_mesh: Handle<Mesh>,
}

/// An `object_3d` mesh's `visibility_range`: each viewport draws the mesh only
/// from cameras within these distances, with or without an icon.
#[derive(Component)]
pub struct MeshVisibilityRange {
    pub min: f32,
    pub max: f32,
}

#[derive(Component)]
pub struct BillboardIcon;

#[derive(Component)]
pub struct Object3DMeshChild;

/// Marker inserted once `WorldPos` has been set from telemetry data.
/// Distinguishes "genuinely at the origin" from "not yet received any data."
#[derive(Component)]
pub struct WorldPosReceived;

#[derive(Clone, Copy)]
pub struct JointSample<'a> {
    cache: &'a TelemetryCache,
    time: impeller::types::Timestamp,
    interpolation: JointInterpolation,
}

impl JointSample<'_> {
    fn get(self, id: &impeller::types::ComponentId) -> Option<ComponentValue> {
        if self.interpolation == JointInterpolation::Linear
            && let Some(value) =
                impeller_bevy::interpolation::sample_linear(self.cache, id, self.time)
        {
            return Some(value);
        }
        self.cache.get_at_or_before(id, self.time).cloned()
    }
}

type ExprFn = dyn for<'a, 'b> Fn(
        &'a EntityMap,
        &'a Query<'b, 'b, &'static ComponentValue>,
        Option<JointSample<'a>>,
    ) -> Result<ComponentValue, ComponentError>
    + Send
    + Sync;

pub enum CompiledExpr {
    Closure(Box<ExprFn>),
    Value(ComponentValue),
}

#[derive(thiserror::Error, Debug, Clone)]
pub enum CompileError {
    #[error("{0:?} can't be converted to a component value")]
    CannotConvert(Expr),
    #[error("component error: {0}")]
    ComponentError(#[from] ComponentError),
    #[error("parse error: {0}")]
    Parse(#[from] eql::Error),
}

#[derive(Debug, thiserror::Error, Hash, PartialEq, Eq, Clone)]
pub enum ComponentError {
    #[error("binary operation requires arrays be broadcastable")]
    BinaryBroadcastError,
    #[error("cast: shape does not match data length")]
    ShapeMismatch,
    #[error("invalid array shape when promoting to f64")]
    InvalidPromotion,
    #[error("cannot be empty")]
    InvalidEmpty,
    #[error("{0} cannot be empty")]
    InvalidEmptyIn(&'static str),
    #[error("requires a spatial transform")]
    RequiresTransform,
    #[error("requires 7-element array, got {0}")]
    RequiresSevenElements(usize),
    #[error("{0} requires tuple expression")]
    RequiresTuple(&'static str),
    #[error("{0} requires receiver and angle")]
    RequiresReceiverAndAngle(&'static str),
    #[error("{0} requires receiver and three angles (x, y, z)")]
    RequiresReceiverAndThreeAngles(&'static str),
    #[error("{0} requires receiver and distance")]
    RequiresReceiverAndDistance(&'static str),
    #[error("{0} requires receiver and three distances (x, y, z)")]
    RequiresReceiverAndThreeDistances(&'static str),
    #[error("{0} requires receiver and three components (x, y, z)")]
    RequiresReceiverAndThreeComponents(&'static str),
    #[error("formula '{0}' is not supported in editor runtime")]
    EditorNotSupported(&'static str),
    #[error("component '{0}' not found in entity map")]
    NoComponent(String),
    #[error("no component value map found for component '{0}'")]
    NoComponentValue(String),
    #[error("array index {index} out of bounds (length {length})")]
    OutOfBounds { index: usize, length: usize },
    #[error("array access can only be applied to numeric arrays")]
    RequireNumericArray,
    #[error("tuple elements must be numeric")]
    RequireNumericTuple,
    #[error(
        "Expected 3 elements for rotation_vector (axis direction with magnitude as angle in degrees), got {length}"
    )]
    RequireThreeElements { length: usize },
    #[error("expression must yield at least {required} values, got {length}")]
    NotEnoughComponents { required: usize, length: usize },
    #[error("expression must yield an {requires}")]
    InvalidComponentType { requires: &'static str },
    #[error("{0}")]
    Message(Cow<'static, str>),
}

impl CompiledExpr {
    fn closure<F>(closure: F) -> Self
    where
        F: for<'a, 'b> Fn(
                &'a EntityMap,
                &'a Query<'b, 'b, &'static ComponentValue>,
                Option<JointSample<'a>>,
            ) -> Result<ComponentValue, ComponentError>
            + Send
            + Sync
            + 'static,
    {
        Self::Closure(Box::new(closure))
    }

    /// Executes the compiled expression
    pub fn execute<'a, 'b>(
        &'a self,
        entity_map: &'a EntityMap,
        values: &'a Query<'b, 'b, &'static ComponentValue>,
    ) -> Result<ComponentValue, ComponentError> {
        self.execute_sampled(entity_map, values, None)
    }

    /// Executes the compiled expression, reading component samples from `cache` at or before `time`.
    pub fn execute_at<'a, 'b>(
        &'a self,
        entity_map: &'a EntityMap,
        values: &'a Query<'b, 'b, &'static ComponentValue>,
        cache: &'a TelemetryCache,
        time: impeller::types::Timestamp,
    ) -> Result<ComponentValue, ComponentError> {
        self.execute_sampled(
            entity_map,
            values,
            Some(JointSample {
                cache,
                time,
                interpolation: JointInterpolation::Step,
            }),
        )
    }

    fn execute_sampled<'a, 'b>(
        &'a self,
        entity_map: &'a EntityMap,
        values: &'a Query<'b, 'b, &'static ComponentValue>,
        sample: Option<JointSample<'a>>,
    ) -> Result<ComponentValue, ComponentError> {
        match self {
            Self::Closure(c) => (c)(entity_map, values, sample),
            Self::Value(value) => Ok(value.clone()),
        }
    }
}

// ============================================================================
// Quaternion and transform helper functions
// ============================================================================

/// Reference frame for rotation/translation operations
#[derive(Clone, Copy)]
enum Frame {
    Body,
    World,
}

/// Hamilton product for quaternion multiplication: q1 * q2
/// Quaternions are stored as (x, y, z, w) where w is the scalar component
fn quat_multiply(q1: (f64, f64, f64, f64), q2: (f64, f64, f64, f64)) -> (f64, f64, f64, f64) {
    let (x1, y1, z1, w1) = q1;
    let (x2, y2, z2, w2) = q2;
    (
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, // x
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, // y
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, // z
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, // w
    )
}

/// Create rotation quaternion from axis index (0=X, 1=Y, 2=Z) and angle in radians
fn axis_angle_to_quat(axis: usize, angle_rad: f64) -> (f64, f64, f64, f64) {
    let half = angle_rad / 2.0;
    let (s, c) = (half.sin(), half.cos());
    match axis {
        0 => (s, 0.0, 0.0, c),
        1 => (0.0, s, 0.0, c),
        2 => (0.0, 0.0, s, c),
        _ => (0.0, 0.0, 0.0, 1.0),
    }
}

/// Rotate vector by quaternion: q * v * q^-1
fn rotate_vector_by_quat(q: (f64, f64, f64, f64), v: (f64, f64, f64)) -> (f64, f64, f64) {
    let (qx, qy, qz, qw) = q;
    let (vx, vy, vz) = v;
    // t = q * v (treating v as quaternion with w=0)
    let tw = -qx * vx - qy * vy - qz * vz;
    let tx = qw * vx + qy * vz - qz * vy;
    let ty = qw * vy + qz * vx - qx * vz;
    let tz = qw * vz + qx * vy - qy * vx;
    // result = t * q_conjugate
    (
        tw * (-qx) + tx * qw + ty * (-qz) - tz * (-qy),
        tw * (-qy) - tx * (-qz) + ty * qw + tz * (-qx),
        tw * (-qz) + tx * (-qy) - ty * (-qx) + tz * qw,
    )
}

/// Extract spatial transform data (qx, qy, qz, qw, px, py, pz), validating it has 7 elements
fn extract_spatial(val: ComponentValue) -> Result<[f64; 7], ComponentError> {
    use nox::ArrayBuf;
    let ComponentValue::F64(array) = val else {
        return Err(ComponentError::RequiresTransform);
    };
    let data = array.buf.as_buf();
    if data.len() < 7 {
        return Err(ComponentError::RequiresSevenElements(data.len()));
    }
    Ok([
        data[0], data[1], data[2], data[3], data[4], data[5], data[6],
    ])
}

/// Extract a scalar f64 from component value
fn extract_scalar(val: ComponentValue) -> Result<f64, ComponentError> {
    use nox::ArrayBuf;
    let empty = Err(ComponentError::InvalidEmpty);
    let v = match val {
        ComponentValue::F64(arr) => {
            let d = arr.buf.as_buf();
            if d.is_empty() {
                return empty;
            }
            d[0]
        }
        ComponentValue::F32(arr) => {
            let d = arr.buf.as_buf();
            if d.is_empty() {
                return empty;
            }
            d[0] as f64
        }
        ComponentValue::U8(arr) => {
            let d = arr.buf.as_buf();
            if d.is_empty() {
                return empty;
            }
            d[0] as f64
        }
        ComponentValue::U16(arr) => {
            let d = arr.buf.as_buf();
            if d.is_empty() {
                return empty;
            }
            d[0] as f64
        }
        ComponentValue::U32(arr) => {
            let d = arr.buf.as_buf();
            if d.is_empty() {
                return empty;
            }
            d[0] as f64
        }
        ComponentValue::U64(arr) => {
            let d = arr.buf.as_buf();
            if d.is_empty() {
                return empty;
            }
            d[0] as f64
        }
        ComponentValue::I8(arr) => {
            let d = arr.buf.as_buf();
            if d.is_empty() {
                return empty;
            }
            d[0] as f64
        }
        ComponentValue::I16(arr) => {
            let d = arr.buf.as_buf();
            if d.is_empty() {
                return empty;
            }
            d[0] as f64
        }
        ComponentValue::I32(arr) => {
            let d = arr.buf.as_buf();
            if d.is_empty() {
                return empty;
            }
            d[0] as f64
        }
        ComponentValue::I64(arr) => {
            let d = arr.buf.as_buf();
            if d.is_empty() {
                return empty;
            }
            d[0] as f64
        }
        ComponentValue::Bool(arr) => {
            let d = arr.buf.as_buf();
            if d.is_empty() {
                return empty;
            }
            if d[0] { 1.0 } else { 0.0 }
        }
    };
    Ok(v)
}

/// Build result array from quaternion and position
fn build_spatial_result(q: (f64, f64, f64, f64), pos: (f64, f64, f64)) -> ComponentValue {
    let result = vec![q.0, q.1, q.2, q.3, pos.0, pos.1, pos.2];
    let result_array = Array::from_shape_vec(smallvec![7], result).unwrap();
    ComponentValue::F64(result_array)
}

/// Build result array from a 3-vector (e.g. direction in world frame)
fn build_vec3_result(v: (f64, f64, f64)) -> ComponentValue {
    let result = vec![v.0, v.1, v.2];
    let result_array = Array::from_shape_vec(smallvec![3], result).unwrap();
    ComponentValue::F64(result_array)
}

pub(crate) fn component_buf_as_f64_vec(value: &ComponentValue) -> Result<Vec<f64>, ComponentError> {
    use nox::ArrayBuf;
    Ok(match value {
        ComponentValue::U8(a) => a.buf.as_buf().iter().map(|&x| x as f64).collect(),
        ComponentValue::U16(a) => a.buf.as_buf().iter().map(|&x| x as f64).collect(),
        ComponentValue::U32(a) => a.buf.as_buf().iter().map(|&x| x as f64).collect(),
        ComponentValue::U64(a) => a.buf.as_buf().iter().map(|&x| x as f64).collect(),
        ComponentValue::I8(a) => a.buf.as_buf().iter().map(|&x| x as f64).collect(),
        ComponentValue::I16(a) => a.buf.as_buf().iter().map(|&x| x as f64).collect(),
        ComponentValue::I32(a) => a.buf.as_buf().iter().map(|&x| x as f64).collect(),
        ComponentValue::I64(a) => a.buf.as_buf().iter().map(|&x| x as f64).collect(),
        ComponentValue::Bool(a) => a
            .buf
            .as_buf()
            .iter()
            .map(|&b| if b { 1.0 } else { 0.0 })
            .collect(),
        ComponentValue::F32(a) => a.buf.as_buf().iter().map(|&x| x as f64).collect(),
        ComponentValue::F64(a) => a.buf.as_buf().to_vec(),
    })
}

fn promote_component_to_f64(value: ComponentValue) -> Result<Array<f64, nox::Dyn>, ComponentError> {
    use smallvec::SmallVec;
    match value {
        ComponentValue::F64(arr) => Ok(arr),
        other => {
            let data = component_buf_as_f64_vec(&other)?;
            let shape_sv: SmallVec<[usize; 4]> = SmallVec::from_slice(other.shape());
            Array::from_shape_vec(shape_sv, data).ok_or(ComponentError::InvalidPromotion)
        }
    }
}

fn cast_dyn_array_from_field<T: nox::Field>(
    shape_sv: &smallvec::SmallVec<[usize; 4]>,
    flat: Vec<T>,
) -> Result<Array<T, nox::Dyn>, ComponentError> {
    Array::from_shape_vec(shape_sv.clone(), flat).ok_or(ComponentError::ShapeMismatch)
}

fn cast_component_value(
    value: ComponentValue,
    target: eql::CastTarget,
) -> Result<ComponentValue, ComponentError> {
    use nox::ArrayBuf;
    use smallvec::SmallVec;
    let sh = value.shape();
    let data = component_buf_as_f64_vec(&value)?;
    let shape_sv: SmallVec<[usize; 4]> = SmallVec::from_slice(sh);
    match target {
        eql::CastTarget::U8 => {
            let mut arr = Array::<u8, nox::Dyn>::zeroed(sh);
            for (s, &x) in arr.buf.as_mut_buf().iter_mut().zip(&data) {
                *s = x as u8;
            }
            Ok(ComponentValue::U8(arr))
        }
        eql::CastTarget::U16 => Ok(ComponentValue::U16(cast_dyn_array_from_field(
            &shape_sv,
            data.iter().map(|&x| x as u16).collect(),
        )?)),
        eql::CastTarget::U32 => Ok(ComponentValue::U32(cast_dyn_array_from_field(
            &shape_sv,
            data.iter().map(|&x| x as u32).collect(),
        )?)),
        eql::CastTarget::U64 => Ok(ComponentValue::U64(cast_dyn_array_from_field(
            &shape_sv,
            data.iter().map(|&x| x as u64).collect(),
        )?)),
        eql::CastTarget::I8 => {
            let mut arr = Array::<i8, nox::Dyn>::zeroed(sh);
            for (s, &x) in arr.buf.as_mut_buf().iter_mut().zip(&data) {
                *s = x as i8;
            }
            Ok(ComponentValue::I8(arr))
        }
        eql::CastTarget::I16 => Ok(ComponentValue::I16(cast_dyn_array_from_field(
            &shape_sv,
            data.iter().map(|&x| x as i16).collect(),
        )?)),
        eql::CastTarget::I32 => Ok(ComponentValue::I32(cast_dyn_array_from_field(
            &shape_sv,
            data.iter().map(|&x| x as i32).collect(),
        )?)),
        eql::CastTarget::I64 => Ok(ComponentValue::I64(cast_dyn_array_from_field(
            &shape_sv,
            data.iter().map(|&x| x as i64).collect(),
        )?)),
        eql::CastTarget::Bool => {
            let mut arr = Array::<bool, nox::Dyn>::zeroed(sh);
            for (s, &x) in arr.buf.as_mut_buf().iter_mut().zip(&data) {
                *s = x != 0.0;
            }
            Ok(ComponentValue::Bool(arr))
        }
        eql::CastTarget::F32 => Ok(ComponentValue::F32(cast_dyn_array_from_field(
            &shape_sv,
            data.iter().map(|&x| x as f32).collect(),
        )?)),
        eql::CastTarget::F64 => Ok(ComponentValue::F64(cast_dyn_array_from_field(
            &shape_sv, data,
        )?)),
    }
}

fn schematic_to_bevy_s() -> DMat3 {
    DMat3::from_cols(DVec3::X, DVec3::NEG_Z, DVec3::Y)
}

/// Relative-sense correction `bevy_R_(frame)ᵀ · bevy_R_enu_plane`.
/// Identity when `frame` is ENU or omitted; skipped when `absolute`.
fn body_offset_correction(ctx: &EqlCompileCtx<'_>, absolute: bool) -> DMat3 {
    if absolute {
        return DMat3::IDENTITY;
    }
    let frame = ctx.frame.unwrap_or(GeoFrame::ENU);
    GeoFrame::bevy_R_(&frame, ctx.geo).transpose() * schematic_to_bevy_s()
}

fn apply_mat3(m: DMat3, (x, y, z): (f64, f64, f64)) -> (f64, f64, f64) {
    let v = m * DVec3::new(x, y, z);
    (v.x, v.y, v.z)
}

fn pop_orientation_flag(elements: &[eql::Expr]) -> Result<(&[eql::Expr], bool), CompileError> {
    match elements.last() {
        Some(eql::Expr::StringLiteral(s)) if s.eq_ignore_ascii_case("true") => {
            Ok((&elements[..elements.len() - 1], true))
        }
        Some(eql::Expr::StringLiteral(s)) if s.eq_ignore_ascii_case("false") => {
            Ok((&elements[..elements.len() - 1], false))
        }
        Some(eql::Expr::StringLiteral(s)) => Err(ComponentError::Message(
            format!("orientation flag must be true or false, got {s:?}").into(),
        )
        .into()),
        _ => Ok((elements, false)),
    }
}

/// Compiles a formula expression into a runtime closure
fn compile_formula(
    formula: Arc<dyn eql::Formula>,
    inner_expr: eql::Expr,
    ctx: &EqlCompileCtx<'_>,
) -> Result<CompiledExpr, CompileError> {
    if let Some(target) = formula.editor_cast_target() {
        let inner_compiled = compile_eql_expr_with_ctx(inner_expr, ctx)?;
        return Ok(CompiledExpr::closure(
            move |entity_map, component_values, sample| {
                let v = inner_compiled.execute_sampled(entity_map, component_values, sample)?;
                cast_component_value(v, target)
            },
        ));
    }

    if let Some(conv) = formula.frame_conversion() {
        return compile_frame_conversion(conv, inner_expr, ctx);
    }

    let n = formula.name();
    Ok(match n {
        // Single-axis rotation formulas (body and world frame)
        "rotate_x" | "rotate_y" | "rotate_z" | "rotate_world_x" | "rotate_world_y"
        | "rotate_world_z" => {
            let (axis, frame) = match n {
                "rotate_x" => (0, Frame::Body),
                "rotate_y" => (1, Frame::Body),
                "rotate_z" => (2, Frame::Body),
                "rotate_world_x" => (0, Frame::World),
                "rotate_world_y" => (1, Frame::World),
                "rotate_world_z" => (2, Frame::World),
                _ => unreachable!(),
            };

            let eql::Expr::Tuple(elements) = inner_expr else {
                return Err(ComponentError::RequiresTuple(n).into());
            };
            if elements.len() != 2 {
                return Err(ComponentError::RequiresReceiverAndAngle(n).into());
            }

            let receiver_compiled = compile_eql_expr_with_ctx(elements[0].clone(), ctx)?;
            let angle_compiled = compile_eql_expr_with_ctx(elements[1].clone(), ctx)?;

            CompiledExpr::closure(move |entity_map, component_values, sample| {
                let spatial =
                    receiver_compiled.execute_sampled(entity_map, component_values, sample)?;
                let data = extract_spatial(spatial)?;
                let angle_val =
                    angle_compiled.execute_sampled(entity_map, component_values, sample)?;
                let angle_deg = extract_scalar(angle_val)?;

                let q_input = (data[0], data[1], data[2], data[3]);
                let q_rot = axis_angle_to_quat(axis, angle_deg.to_radians());

                // Body-frame: q_input * q_rot, World-frame: q_rot * q_input
                let q_result = match frame {
                    Frame::Body => quat_multiply(q_input, q_rot),
                    Frame::World => quat_multiply(q_rot, q_input),
                };

                Ok(build_spatial_result(q_result, (data[4], data[5], data[6])))
            })
        }

        // Multi-axis rotation (body and world frame)
        "rotate" | "rotate_world" => {
            let frame = if n == "rotate" {
                Frame::Body
            } else {
                Frame::World
            };

            let eql::Expr::Tuple(elements) = inner_expr else {
                return Err(ComponentError::RequiresTuple(n).into());
            };
            if elements.len() != 4 {
                return Err(ComponentError::RequiresReceiverAndThreeAngles(n).into());
            }

            let receiver_compiled = compile_eql_expr_with_ctx(elements[0].clone(), ctx)?;
            let x_angle_compiled = compile_eql_expr_with_ctx(elements[1].clone(), ctx)?;
            let y_angle_compiled = compile_eql_expr_with_ctx(elements[2].clone(), ctx)?;
            let z_angle_compiled = compile_eql_expr_with_ctx(elements[3].clone(), ctx)?;

            CompiledExpr::closure(move |entity_map, component_values, sample| {
                let spatial =
                    receiver_compiled.execute_sampled(entity_map, component_values, sample)?;
                let data = extract_spatial(spatial)?;

                let x_deg = extract_scalar(x_angle_compiled.execute_sampled(
                    entity_map,
                    component_values,
                    sample,
                )?)?;
                let y_deg = extract_scalar(y_angle_compiled.execute_sampled(
                    entity_map,
                    component_values,
                    sample,
                )?)?;
                let z_deg = extract_scalar(z_angle_compiled.execute_sampled(
                    entity_map,
                    component_values,
                    sample,
                )?)?;

                let mut q = (data[0], data[1], data[2], data[3]);

                // Apply rotations in order: X, then Y, then Z
                for (axis, deg) in [(0, x_deg), (1, y_deg), (2, z_deg)] {
                    if deg.abs() > 1e-10 {
                        let q_rot = axis_angle_to_quat(axis, deg.to_radians());
                        q = match frame {
                            Frame::Body => quat_multiply(q, q_rot),
                            Frame::World => quat_multiply(q_rot, q),
                        };
                    }
                }

                Ok(build_spatial_result(q, (data[4], data[5], data[6])))
            })
        }

        // Single-axis translation (body and world frame)
        "translate_x" | "translate_y" | "translate_z" | "translate_world_x"
        | "translate_world_y" | "translate_world_z" => {
            let (axis, frame) = match n {
                "translate_x" => (0, Frame::Body),
                "translate_y" => (1, Frame::Body),
                "translate_z" => (2, Frame::Body),
                "translate_world_x" => (0, Frame::World),
                "translate_world_y" => (1, Frame::World),
                "translate_world_z" => (2, Frame::World),
                _ => unreachable!(),
            };

            let eql::Expr::Tuple(elements) = inner_expr else {
                return Err(ComponentError::RequiresTuple(n).into());
            };
            let (elements, absolute) = pop_orientation_flag(&elements)?;
            if elements.len() != 2 {
                return Err(ComponentError::RequiresReceiverAndDistance(n).into());
            }

            let receiver_compiled = compile_eql_expr_with_ctx(elements[0].clone(), ctx)?;
            let distance_compiled = compile_eql_expr_with_ctx(elements[1].clone(), ctx)?;
            let correction = match frame {
                Frame::Body => body_offset_correction(ctx, absolute),
                Frame::World => DMat3::IDENTITY,
            };

            CompiledExpr::closure(move |entity_map, component_values, sample| {
                let spatial =
                    receiver_compiled.execute_sampled(entity_map, component_values, sample)?;
                let data = extract_spatial(spatial)?;
                let dist_val =
                    distance_compiled.execute_sampled(entity_map, component_values, sample)?;
                let dist = extract_scalar(dist_val)?;

                let q = (data[0], data[1], data[2], data[3]);
                let offset_body = match axis {
                    0 => (dist, 0.0, 0.0),
                    1 => (0.0, dist, 0.0),
                    2 => (0.0, 0.0, dist),
                    _ => unreachable!(),
                };
                let offset_body = apply_mat3(correction, offset_body);

                // Body-frame: rotate offset to world frame; World-frame: use directly
                let (dx, dy, dz) = match frame {
                    Frame::Body => rotate_vector_by_quat(q, offset_body),
                    Frame::World => offset_body,
                };

                Ok(build_spatial_result(
                    q,
                    (data[4] + dx, data[5] + dy, data[6] + dz),
                ))
            })
        }

        // Multi-axis translation (body and world frame)
        "translate" | "translate_world" => {
            let frame = if n == "translate" {
                Frame::Body
            } else {
                Frame::World
            };

            let eql::Expr::Tuple(elements) = inner_expr else {
                return Err(ComponentError::RequiresTuple(n).into());
            };
            let (elements, absolute) = pop_orientation_flag(&elements)?;
            if elements.len() != 4 {
                return Err(ComponentError::RequiresReceiverAndThreeDistances(n).into());
            }

            let receiver_compiled = compile_eql_expr_with_ctx(elements[0].clone(), ctx)?;
            let x_dist_compiled = compile_eql_expr_with_ctx(elements[1].clone(), ctx)?;
            let y_dist_compiled = compile_eql_expr_with_ctx(elements[2].clone(), ctx)?;
            let z_dist_compiled = compile_eql_expr_with_ctx(elements[3].clone(), ctx)?;
            let correction = match frame {
                Frame::Body => body_offset_correction(ctx, absolute),
                Frame::World => DMat3::IDENTITY,
            };

            CompiledExpr::closure(move |entity_map, component_values, sample| {
                let spatial =
                    receiver_compiled.execute_sampled(entity_map, component_values, sample)?;
                let data = extract_spatial(spatial)?;

                let dx = extract_scalar(x_dist_compiled.execute_sampled(
                    entity_map,
                    component_values,
                    sample,
                )?)?;
                let dy = extract_scalar(y_dist_compiled.execute_sampled(
                    entity_map,
                    component_values,
                    sample,
                )?)?;
                let dz = extract_scalar(z_dist_compiled.execute_sampled(
                    entity_map,
                    component_values,
                    sample,
                )?)?;

                let q = (data[0], data[1], data[2], data[3]);
                let offset = apply_mat3(correction, (dx, dy, dz));

                // Body-frame: rotate offset to world frame; World-frame: use directly
                let (rx, ry, rz) = match frame {
                    Frame::Body => rotate_vector_by_quat(q, offset),
                    Frame::World => offset,
                };

                Ok(build_spatial_result(
                    q,
                    (data[4] + rx, data[5] + ry, data[6] + rz),
                ))
            })
        }

        // direction(x, y, z): body-frame direction transformed to world frame (returns 3-vector)
        "direction" => {
            let eql::Expr::Tuple(elements) = inner_expr else {
                return Err(ComponentError::RequiresTuple(n).into());
            };
            let (elements, absolute) = pop_orientation_flag(&elements)?;
            if elements.len() != 4 {
                return Err(ComponentError::RequiresReceiverAndThreeComponents(n).into());
            }

            let receiver_compiled = compile_eql_expr_with_ctx(elements[0].clone(), ctx)?;
            let x_compiled = compile_eql_expr_with_ctx(elements[1].clone(), ctx)?;
            let y_compiled = compile_eql_expr_with_ctx(elements[2].clone(), ctx)?;
            let z_compiled = compile_eql_expr_with_ctx(elements[3].clone(), ctx)?;
            let correction = body_offset_correction(ctx, absolute);

            CompiledExpr::closure(move |entity_map, component_values, sample| {
                let spatial =
                    receiver_compiled.execute_sampled(entity_map, component_values, sample)?;
                let data = extract_spatial(spatial)?;
                let dx = extract_scalar(x_compiled.execute_sampled(
                    entity_map,
                    component_values,
                    sample,
                )?)?;
                let dy = extract_scalar(y_compiled.execute_sampled(
                    entity_map,
                    component_values,
                    sample,
                )?)?;
                let dz = extract_scalar(z_compiled.execute_sampled(
                    entity_map,
                    component_values,
                    sample,
                )?)?;
                let q = (data[0], data[1], data[2], data[3]);
                let offset = apply_mat3(correction, (dx, dy, dz));
                let world = rotate_vector_by_quat(q, offset);
                Ok(build_vec3_result(world))
            })
        }

        // Scalar and elementwise math shares the graph evaluator's functions.
        _ if eql::eval::supports(&Expr::Formula(
            formula.clone(),
            Box::new(inner_expr.clone()),
        )) =>
        {
            compile_sample_formula(Expr::Formula(formula, Box::new(inner_expr)))
        }

        _ => {
            return Err(ComponentError::EditorNotSupported(n).into());
        }
    })
}

/// Evaluates `expr` with the graph evaluator on the current component values.
fn compile_sample_formula(expr: Expr) -> CompiledExpr {
    use eql::eval::{EvalError, EvalValue};
    CompiledExpr::closure(move |entity_map, component_values, sample| {
        let value = eql::eval::evaluate(&expr, &|part| {
            let missing = || EvalError::MissingComponent(part.name.clone());
            let sampled = sample.and_then(|s| s.get(&part.id));
            let value = if let Some(value) = sampled.as_ref() {
                value
            } else {
                let entity = entity_map.get(&part.id).ok_or_else(missing)?;
                component_values.get(*entity).map_err(|_| missing())?
            };
            let data = component_buf_as_f64_vec(value).map_err(|_| missing())?;
            Ok(if value.shape().is_empty() && data.len() == 1 {
                EvalValue::Scalar(data[0])
            } else {
                EvalValue::Vector(data)
            })
        })
        .map_err(|err| match err {
            EvalError::MissingComponent(name) => ComponentError::NoComponent(name),
            err => ComponentError::Message(err.to_string().into()),
        })?;
        Ok(match value {
            EvalValue::Scalar(v) => ComponentValue::F64(nox::array!(v).to_dyn()),
            EvalValue::Vector(values) => {
                ComponentValue::F64(Array::from_shape_vec(smallvec![values.len()], values).unwrap())
            }
        })
    })
}

fn compile_frame_conversion(
    conv: eql::FrameConversion,
    inner_expr: eql::Expr,
    ctx: &EqlCompileCtx<'_>,
) -> Result<CompiledExpr, CompileError> {
    use eql::FrameConvertKind;
    use nox::ArrayBuf;

    let from = conv.from;
    let to = conv.to;
    let geo = ctx.geo.clone();
    let receiver_compiled = compile_eql_expr_with_ctx(inner_expr, ctx)?;

    Ok(CompiledExpr::closure(
        move |entity_map, component_values, sample| {
            let val = receiver_compiled.execute_sampled(entity_map, component_values, sample)?;
            let data: Vec<f64> = match val {
                ComponentValue::F64(array) => array.buf.as_buf().to_vec(),
                ComponentValue::F32(array) => {
                    array.buf.as_buf().iter().map(|&x| f64::from(x)).collect()
                }
                _ => {
                    return Err(ComponentError::Message(
                        "frame conversion expects an f32 or f64 array".into(),
                    ));
                }
            };
            match (conv.kind, data.len()) {
                (FrameConvertKind::Direction, 3) => {
                    let v = DVec3::new(data[0], data[1], data[2]);
                    let out = to._R_(&from, &geo) * v;
                    Ok(build_vec3_result((out.x, out.y, out.z)))
                }
                (FrameConvertKind::Point, 3) => {
                    let v = DVec3::new(data[0], data[1], data[2]);
                    let out = to._M_(&from, &geo).transform_point3(v);
                    Ok(build_vec3_result((out.x, out.y, out.z)))
                }
                (FrameConvertKind::Point, 7) => {
                    let att = DQuat::from_xyzw(data[0], data[1], data[2], data[3]);
                    let pos = DVec3::new(data[4], data[5], data[6]);
                    let new_pos = to._M_(&from, &geo).transform_point3(pos);
                    let new_att = GeoRotation::absolute(from, att).as_frame(to, &geo).1;
                    Ok(build_spatial_result(
                        (new_att.x, new_att.y, new_att.z, new_att.w),
                        (new_pos.x, new_pos.y, new_pos.z),
                    ))
                }
                (FrameConvertKind::Direction, n) => Err(ComponentError::Message(
                    format!("vector frame conversion expects a 3-vector, got {n} elements").into(),
                )),
                (FrameConvertKind::Point, n) => Err(ComponentError::Message(
                    format!("frame conversion expects a 3-vector or 7-element pose, got {n}")
                        .into(),
                )),
            }
        },
    ))
}

/// Compiles an EQL expression with the default geo origin (lat/lon 0).
/// Prefer [`compile_eql_expr_with_geo`] when the schematic `coordinate` origin is available.
pub fn compile_eql_expr(expression: eql::Expr) -> Result<CompiledExpr, CompileError> {
    compile_eql_expr_with_geo(expression, &GeoContext::default())
}

/// Compiles an EQL expression into a closure-based form.
///
/// `geo` supplies the schematic origin for ECEF ↔ ENU/NED converters.
pub fn compile_eql_expr_with_geo(
    expression: eql::Expr,
    geo: &GeoContext,
) -> Result<CompiledExpr, CompileError> {
    compile_eql_expr_with_ctx(expression, &EqlCompileCtx::new(geo))
}

/// Compiles an EQL expression with an optional schematic `frame=` for body-frame offsets.
pub fn compile_eql_expr_with_ctx(
    expression: eql::Expr,
    ctx: &EqlCompileCtx<'_>,
) -> Result<CompiledExpr, CompileError> {
    Ok(match expression {
        Expr::ComponentPart(component) => {
            let component_id = component.id;
            CompiledExpr::closure(move |entity_map, component_value, sample| {
                if let Some(value) = sample.and_then(|s| s.get(&component_id)) {
                    return Ok(value);
                }
                let entity_id = entity_map
                    .get(&component_id)
                    .ok_or(ComponentError::NoComponent(component.name.clone()))?;
                component_value
                    .get(*entity_id)
                    .map_err(|_| ComponentError::NoComponentValue(component.name.clone()))
                    .cloned()
            })
        }
        Expr::ArrayAccess(expr, index) => {
            let compiled_expr = compile_eql_expr_with_ctx(*expr, ctx)?;
            CompiledExpr::closure(move |entity_map, component_value_maps, sample| {
                let resolved_expr =
                    compiled_expr.execute_sampled(entity_map, component_value_maps, sample)?;
                match resolved_expr {
                    ComponentValue::F64(array) => {
                        use nox::ArrayBuf;
                        let data = array.buf.as_buf();
                        if index < data.len() {
                            let value = data[index];
                            let value = nox::Array::<_, ()> { buf: value }.to_dyn();
                            Ok(ComponentValue::F64(value))
                        } else {
                            Err(ComponentError::OutOfBounds {
                                index,
                                length: data.len(),
                            })
                        }
                    }
                    ComponentValue::F32(array) => {
                        use nox::ArrayBuf;
                        let data = array.buf.as_buf();
                        if index < data.len() {
                            let value = data[index];
                            let value = nox::Array::<_, ()> { buf: value }.to_dyn();
                            Ok(ComponentValue::F32(value))
                        } else {
                            Err(ComponentError::OutOfBounds {
                                index,
                                length: data.len(),
                            })
                        }
                    }
                    other => {
                        let data = component_buf_as_f64_vec(&other)?;
                        let value = *data.get(index).ok_or(ComponentError::OutOfBounds {
                            index,
                            length: data.len(),
                        })?;
                        Ok(ComponentValue::F64(nox::array!(value).to_dyn()))
                    }
                }
            })
        }
        Expr::Tuple(exprs) => {
            let compiled_exprs: Result<Vec<CompiledExpr>, CompileError> = exprs
                .into_iter()
                .map(|e| compile_eql_expr_with_ctx(e, ctx))
                .collect();
            let compiled_exprs = compiled_exprs?;
            CompiledExpr::closure(move |entity_map, component_value_maps, sample| {
                use nox::ArrayBuf;
                let mut values = Vec::new();
                for compiled_expr in &compiled_exprs {
                    let resolved =
                        compiled_expr.execute_sampled(entity_map, component_value_maps, sample)?;
                    match resolved {
                        ComponentValue::F64(array) => {
                            values.extend_from_slice(array.buf.as_buf());
                        }
                        other => values.extend(component_buf_as_f64_vec(&other)?),
                    }
                }
                let tuple_array = Array::from_shape_vec(smallvec![values.len()], values).unwrap();
                Ok(ComponentValue::F64(tuple_array))
            })
        }
        Expr::BinaryOp(left, right, op) => {
            let left_compiled = compile_eql_expr_with_ctx(*left, ctx)?;
            let right_compiled = compile_eql_expr_with_ctx(*right, ctx)?;
            CompiledExpr::closure(move |entity_map, component_value_maps, sample| {
                let left_val =
                    left_compiled.execute_sampled(entity_map, component_value_maps, sample)?;
                let right_val =
                    right_compiled.execute_sampled(entity_map, component_value_maps, sample)?;

                let left = promote_component_to_f64(left_val)?;
                let right = promote_component_to_f64(right_val)?;
                let result = match op {
                    eql::BinaryOp::Add => left.try_add(&right),
                    eql::BinaryOp::Sub => left.try_sub(&right),
                    eql::BinaryOp::Mul => left.try_mul(&right),
                    eql::BinaryOp::Div => left.try_div(&right),
                }
                .map_err(|_| ComponentError::BinaryBroadcastError)?;

                Ok(ComponentValue::F64(result))
            })
        }
        Expr::FloatLiteral(f) => CompiledExpr::Value(ComponentValue::F64(nox::array!(f).to_dyn())),
        Expr::Formula(formula, inner_expr) => compile_formula(formula, *inner_expr, ctx)?,
        expr => {
            return Err(CompileError::CannotConvert(expr));
        }
    })
}

pub fn compile_scale_eql(scale: &str, ctx: &eql::Context) -> Result<CompiledExpr, CompileError> {
    let trimmed = scale.trim();
    if trimmed.is_empty() {
        return Err(ComponentError::InvalidEmptyIn("scale expression").into());
    }

    ctx.parse_str(trimmed).map(compile_eql_expr)?
}

/// Compiles an EQL expression that must yield at least 6 floats (lower-triangular Cholesky L).
pub fn compile_cholesky_eql(expr: &str, ctx: &eql::Context) -> Result<CompiledExpr, CompileError> {
    compile_6float_eql(expr, "error_covariance_cholesky", ctx)
}

/// Compiles an EQL expression that must yield at least 6 floats (symmetric covariance P).
pub fn compile_covariance_eql(
    expr: &str,
    ctx: &eql::Context,
) -> Result<CompiledExpr, CompileError> {
    compile_6float_eql(expr, "error_covariance", ctx)
}

fn compile_6float_eql(
    expr: &str,
    field: &'static str,
    ctx: &eql::Context,
) -> Result<CompiledExpr, CompileError> {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return Err(ComponentError::InvalidEmptyIn(field).into());
    }
    ctx.parse_str(trimmed).map(compile_eql_expr)?
}

/// Ellipsoid shape driver selected by field presence.
/// Cholesky takes precedence over symmetric covariance when both are set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EllipsoidShapeMode {
    Scale,
    Cholesky,
    Covariance,
}

fn ellipsoid_shape_mode(mesh: &impeller_wkt::Object3DMesh) -> Option<EllipsoidShapeMode> {
    match mesh {
        impeller_wkt::Object3DMesh::Ellipsoid {
            error_covariance_cholesky: Some(_),
            ..
        }
        | impeller_wkt::Object3DMesh::Ellipsoid {
            error_covariance_cholesky_kernel: Some(_),
            ..
        } => Some(EllipsoidShapeMode::Cholesky),
        impeller_wkt::Object3DMesh::Ellipsoid {
            error_covariance: Some(_),
            ..
        }
        | impeller_wkt::Object3DMesh::Ellipsoid {
            error_covariance_kernel: Some(_),
            ..
        } => Some(EllipsoidShapeMode::Covariance),
        impeller_wkt::Object3DMesh::Ellipsoid { .. } => Some(EllipsoidShapeMode::Scale),
        _ => None,
    }
}

const ELLIPSOID_OVERSIZED_THRESHOLD: f32 = 10_000.0;

/// Chi-squared quantile for 3 degrees of freedom (confidence as fraction 0..1).
/// Used to scale the covariance ellipsoid so the boundary corresponds to the
/// given confidence.
///
/// Once could use statrs' chi_square_ppf but this way we avoid a dependency and
/// it's faster. The Mean Absolute Error (MAE) for this approximation is 0.11.
///
/// The domain is [0, 1] and the range is [0, ~12].
fn chi2_3_quantile(confidence_fraction: f32) -> f32 {
    const TABLE: [(f32, f32); 6] = [
        (0.25, 1.213),
        (0.50, 2.366),
        (0.70, 3.665),
        (0.90, 6.251),
        (0.95, 7.815),
        (0.99, 11.345),
    ];
    let p = confidence_fraction.clamp(0.01, 0.999);
    for i in 0..TABLE.len() - 1 {
        if p <= TABLE[i + 1].0 {
            let t = (p - TABLE[i].0) / (TABLE[i + 1].0 - TABLE[i].0);
            return TABLE[i].1 + t * (TABLE[i + 1].1 - TABLE[i].1);
        }
    }
    TABLE[TABLE.len() - 1].1
}

fn find_entities<'a, T>(
    entity: Entity,
    children: &'a Query<&Children>,
    mut predicate: impl FnMut(Entity) -> Option<T> + 'a,
) -> impl Iterator<Item = (Entity, T)> + 'a {
    children
        .iter_descendants(entity)
        .filter_map(move |id| predicate(id).map(|x| (id, x)))
}

/// Conditional system that checks if scenes are ready. Returns true when at
/// least one scene is ready, false otherwise.
pub fn on_scene_ready(
    mut scene_queue: Local<HashSet<Entity>>,
    added_scenes: Query<Entity, Added<WorldAssetRoot>>,
    scene_instances: Query<&WorldInstance>,
    scene_roots: Query<&WorldAssetRoot>,
    names: Query<&Name>,
    scene_spawner: Res<WorldInstanceSpawner>,
) -> Option<Entity> {
    // Add newly added scenes to the queue.
    for entity in added_scenes.iter() {
        scene_queue.insert(entity);
    }

    // Collect which queued scenes became ready this frame.
    let mut ready_entity = None;
    scene_queue.retain(|&entity| {
        if ready_entity.is_some() {
            // Keep in queue to evaluate later. We do this one frame at a
            // time rather than allocating a Vec.
            true
        } else if let Ok(instance) = scene_instances.get(entity) {
            if scene_spawner.instance_is_ready(**instance) {
                ready_entity = Some(entity);
                false // Remove from queue since it's ready.
            } else {
                true // Keep in queue since it's not ready yet.
            }
        } else {
            // WorldInstance not found yet; keep in queue.
            true
        }
    });

    if let Some(entity) = ready_entity.as_ref() {
        let name = names
            .get(*entity)
            .map(|n| n.as_str())
            .unwrap_or("<no name>");
        let scene_info = scene_roots
            .get(*entity)
            .map(|r| format!("handle id={:?}", r.0.id()))
            .unwrap_or_else(|_| "<no WorldAssetRoot>".to_string());
        info!(
            entity = ?entity,
            name = %name,
            scene = %scene_info,
            "A scene is ready."
        );
    }
    ready_entity
}

/// System that updates 3D object entities based on their EQL expressions
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn update_object_3d_system(
    mut commands: Commands,
    mut objects_query: Query<(
        Entity,
        &mut Object3DState,
        &mut impeller_wkt::WorldPos,
        Option<&mut EllipsoidVisual>,
        Has<WorldPosReceived>,
        Option<&Children>,
    )>,
    mut transforms: Query<&mut Transform>,
    mut mat3_params: Query<&mut Mat3Params>,
    mesh_child_markers: Query<(), With<Object3DMeshChild>>,
    entity_map: Res<EntityMap>,
    component_value_maps: Query<&'static ComponentValue>,
    geo_context: Res<GeoContext>,
    coordinate: Res<Coordinate>,
    eql_ctx: Res<EqlContext>,
    mut logged_pose_errors: Local<HashSet<Entity>>,
) {
    let eql_ctx_changed = eql_ctx.is_changed();
    for (entity, mut object_3d, mut pos, ellipse, has_received, children_maybe) in
        objects_query.iter_mut()
    {
        if let Some(compiled_expr) = &object_3d.compiled_expr {
            match compiled_expr.execute(&entity_map, &component_value_maps) {
                Ok(component_value) => {
                    if let Some(world_pos) = component_value.as_world_pos() {
                        *pos = world_pos;
                        if !has_received {
                            commands.entity(entity).insert(WorldPosReceived);
                        }
                    }
                }
                // No data yet: the object appears once its components arrive.
                Err(ComponentError::NoComponent(_) | ComponentError::NoComponentValue(_)) => {}
                Err(err) => {
                    if logged_pose_errors.insert(entity) {
                        warn!(?entity, ?err, "object_3d pose failed to evaluate");
                    }
                }
            }
        }

        let Some(mut ellipse) = ellipse else {
            continue;
        };

        let impeller_wkt::Object3DMesh::Ellipsoid {
            error_confidence_interval,
            ..
        } = &object_3d.data.mesh
        else {
            continue;
        };
        let error_confidence_interval = *error_confidence_interval;

        let Some(shape_mode) = ellipsoid_shape_mode(&object_3d.data.mesh) else {
            continue;
        };

        // Schematics can load before the sim registers its components, in
        // which case the spawn-time compile of the shape-driver expression
        // fails. Retry whenever the EQL context gains components.
        if eql_ctx_changed {
            retry_ellipsoid_expr_compile(&mut object_3d, shape_mode, &eql_ctx.0);
        }

        let covariance_frame = resolve_covariance_frame(&object_3d.data, &coordinate);

        let mesh_child = children_maybe.and_then(|children| {
            let mut mesh_children = children
                .iter()
                .filter(|child| mesh_child_markers.contains(*child));
            let first = mesh_children.next();
            if mesh_children.next().is_some() {
                warn_once!(
                    entity = ?entity,
                    "object_3d ellipsoid has multiple mesh children; using first"
                );
            }
            if first.is_none() {
                warn_once!(
                    entity = ?entity,
                    total_children = children.len(),
                    "object_3d ellipsoid has no mesh child"
                );
            }
            first
        });

        // Branch on field presence (not successful compile) so a failed Cholesky/covariance
        // compile stays on the Mat3 path instead of falling through to scale / the other mode.
        match shape_mode {
            EllipsoidShapeMode::Cholesky => {
                if let Some(ref cholesky_expr) = object_3d.error_covariance_cholesky_expr
                    && let Ok(cv) = cholesky_expr.execute(&entity_map, &component_value_maps)
                    && let Ok(l) = component_value_to_6floats(&cv)
                {
                    let linear = covariance_linear_from_l(
                        &l,
                        error_confidence_interval,
                        covariance_frame,
                        &geo_context,
                    );
                    if let Some(child) = mesh_child
                        && let Ok(mut params) = mat3_params.get_mut(child)
                    {
                        params.set_if_neq(Mat3Params { linear });
                    }
                    ellipse.max_extent = max_linear_extent(&linear);
                    ellipse.oversized = ellipse.max_extent > ELLIPSOID_OVERSIZED_THRESHOLD;
                }
            }
            EllipsoidShapeMode::Covariance => {
                if let Some(ref covariance_expr) = object_3d.error_covariance_expr
                    && let Ok(cv) = covariance_expr.execute(&entity_map, &component_value_maps)
                    && let Ok(p) = component_value_to_6floats(&cv)
                {
                    let p_mat = symmetric_6_to_mat3(&p);
                    if let Some(l) = cholesky_3x3_spd(&p_mat) {
                        let linear = covariance_linear_from_l(
                            &l,
                            error_confidence_interval,
                            covariance_frame,
                            &geo_context,
                        );
                        if let Some(child) = mesh_child
                            && let Ok(mut params) = mat3_params.get_mut(child)
                        {
                            params.set_if_neq(Mat3Params { linear });
                        }
                        ellipse.max_extent = max_linear_extent(&linear);
                        ellipse.oversized = ellipse.max_extent > ELLIPSOID_OVERSIZED_THRESHOLD;
                    } else {
                        warn_once!(
                            entity = ?entity,
                            "ellipsoid error_covariance is not positive-definite; skipping update"
                        );
                    }
                }
            }
            EllipsoidShapeMode::Scale => {
                match evaluate_scale(&object_3d, &entity_map, &component_value_maps) {
                    Ok(scale) => {
                        let scale = ellipsoid_scale_to_bevy(
                            scale.max(Vec3::splat(f32::EPSILON)),
                            object_3d.data.orientation,
                        );
                        if let Some(child) = mesh_child {
                            if let Ok(mut child_transform) = transforms.get_mut(child) {
                                child_transform.scale = scale;
                                child_transform.translation = Vec3::ZERO;
                            }
                            ellipse.max_extent = scale.max_element();
                            ellipse.oversized = ellipse.max_extent > ELLIPSOID_OVERSIZED_THRESHOLD;
                            if object_3d.scale_expr.is_some() {
                                object_3d.scale_error = None;
                            }
                        }
                    }
                    Err(err) => {
                        warn_once!(
                            entity = ?entity,
                            error = %err,
                            "ellipsoid scale failed to evaluate"
                        );
                        object_3d.scale_error = Some(err.into());
                        ellipse.oversized = false;
                        ellipse.max_extent = 0.0;
                    }
                }
            }
        }
    }
}

/// Converts a ComponentValue to an angle-axis rotation (axis Vec3, angle f32 in radians).
///
/// Input: 3-element vector where direction is axis and magnitude is angle in DEGREES
/// Output: (normalized axis, angle in radians)
fn component_value_to_axis_angle(value: &ComponentValue) -> Result<(Vec3, f32), ComponentError> {
    use nox::ArrayBuf;
    match value {
        ComponentValue::F64(array) => {
            let data = array.buf.as_buf();
            if data.len() == 3 {
                // 3-element format: [x, y, z] where direction is axis and magnitude is angle in degrees
                let vec = Vec3::new(data[0] as f32, data[1] as f32, data[2] as f32);
                let angle_deg = vec.length();
                let normalized_axis = if angle_deg > f32::EPSILON {
                    vec / angle_deg
                } else {
                    Vec3::Y // Default axis if vector is zero
                };
                // Convert degrees to radians
                let angle_rad = angle_deg.to_radians();
                Ok((normalized_axis, angle_rad))
            } else {
                Err(ComponentError::RequireThreeElements { length: data.len() })
            }
        }
        ComponentValue::F32(array) => {
            let data = array.buf.as_buf();
            if data.len() == 3 {
                // 3-element format: [x, y, z] where direction is axis and magnitude is angle in degrees
                let vec = Vec3::new(data[0], data[1], data[2]);
                let angle_deg = vec.length();
                let normalized_axis = if angle_deg > f32::EPSILON {
                    vec / angle_deg
                } else {
                    Vec3::Y // Default axis if vector is zero
                };
                // Convert degrees to radians
                let angle_rad = angle_deg.to_radians();
                Ok((normalized_axis, angle_rad))
            } else {
                Err(ComponentError::RequireThreeElements { length: data.len() })
            }
        }
        _ => Err(ComponentError::InvalidComponentType {
            requires: "f32 or f64 rotation_vector rotation",
        }),
    }
}

/// System that attaches JointAnimationComponent to joint entities when scenes load
/// This runs when Object3DState changes (e.g., when a scene finishes loading)
#[allow(clippy::too_many_arguments)]
pub fn attach_joint_animations(
    In(scene_entity): In<Option<Entity>>,
    objects_query: Query<&Object3DState>,
    children: Query<&Children>,
    parent: Query<&ChildOf>,
    names: Query<&Name>,
    transforms: Query<&Transform>,
    existing_components: Query<Entity, With<JointAnimationComponent>>,
    mut commands: Commands,
    ctx: Res<EqlContext>,
) {
    let Some(scene_entity) = scene_entity else {
        return;
    };
    debug!("Run attach joint animations for scene {scene_entity}.");
    let Ok(object_3d_entity) = parent.get(scene_entity).map(|p| p.get()) else {
        // This can be ok. So I'm leaving debug instead of warn because the axes
        // cube triggers it.
        debug!("Could not get parent for scene {scene_entity}.");
        return;
    };

    if let Ok(object_3d) = objects_query.get(object_3d_entity) {
        // Only process GLB meshes with animations.
        if !matches!(object_3d.data.mesh, impeller_wkt::Object3DMesh::Glb { .. }) {
            debug!("Not a mesh for object 3d {object_3d_entity}.");
            return;
        }

        if object_3d.joint_animations.is_empty() {
            debug!("No joint animations for object 3d {object_3d_entity}.");
            return;
        }
        const MAX_ANIMATIONS: usize = 32 * 4;
        let mut found_animations_store = bitarr![u32, Lsb0; 0; MAX_ANIMATIONS];
        let found_animations = found_animations_store.as_mut_bitslice();

        if object_3d.joint_animations.len() > MAX_ANIMATIONS {
            warn!(
                "The object_3d with path '{:?}' has {} animations; cannot account for missing animations past {}.",
                object_3d.data.mesh,
                object_3d.joint_animations.len(),
                MAX_ANIMATIONS
            );
        }

        // Find entities that match joint names and compile their expressions.
        let entity_compiled_expr = find_entities(object_3d_entity, &children, |id| {
            names.get(id).ok().and_then(|name| {
                object_3d.joint_animations.iter().enumerate().find_map(
                    |(i, (joint_name, eql_expr, interpolation))| {
                        if name.as_str() == joint_name {
                            found_animations.set(i, true);
                            // Compile the EQL expression here.
                            ctx.0
                                .parse_str(eql_expr)
                                .map(|expr| {
                                    compile_eql_expr(expr)
                                        .map(|compiled| (compiled, *interpolation))
                                })
                                .inspect_err(|err| {
                                    warn!(
                                        joint = %joint_name,
                                        eql = %eql_expr,
                                        error = %err,
                                        "Failed to compile EQL expression for joint animation."
                                    );
                                })
                                .ok()
                        } else {
                            None
                        }
                    },
                )
            })
        });

        let mut entity_count = 0;
        for (joint_entity, compiled_expr) in entity_compiled_expr {
            entity_count += 1;
            if existing_components.contains(joint_entity) {
                continue;
            }
            let Ok((compiled_expr, interpolation)) = compiled_expr else {
                continue;
            };

            // Get the original transform to preserve the bone's initial rotation.
            let original_transform = transforms
                .get(joint_entity)
                .cloned()
                .unwrap_or(Transform::IDENTITY);

            // Attach the component with the compiled expression and original transform.
            commands
                .entity(joint_entity)
                .insert(JointAnimationComponent {
                    compiled_expr,
                    original_transform,
                    interpolation,
                });
        }

        info!(
            "For {} joint animations, found {} matching entities.",
            object_3d.joint_animations.len(),
            entity_count
        );

        let found_animations = found_animations_store.as_bitslice();

        if found_animations[..object_3d.joint_animations.len()].not_all() {
            let items = found_animations[..object_3d.joint_animations.len()]
                .iter_zeros()
                .map(|i| &object_3d.joint_animations[i].0);
            warn!(
                "The object_3d {} did not have any animation joints named: {}",
                &object_3d.data.mesh,
                items.join_display(", ")
            );
        }
    } else {
        debug!(
            "Could not get `Object3dState` for entity {object_3d_entity} for scene {scene_entity}."
        );
    }
}

/// System that updates joint animations based on EQL expressions. This queries
/// for entities with both Transform and JointAnimationComponent.
pub fn update_joint_animations(
    mut joint_query: Query<(&mut Transform, &JointAnimationComponent)>,
    entity_map: Res<EntityMap>,
    component_value_maps: Query<&'static ComponentValue>,
    cache: Res<TelemetryCache>,
    current_ts: Res<CurrentTimestamp>,
    mut errors: Local<HashSet<u64>>,
) {
    let hasher = FixedHasher;
    for (mut joint_transform, joint_anim) in joint_query.iter_mut() {
        // Evaluate the EQL expression
        let component_value = match joint_anim.compiled_expr.execute_sampled(
            &entity_map,
            &component_value_maps,
            Some(JointSample {
                cache: &cache,
                time: current_ts.0,
                interpolation: joint_anim.interpolation,
            }),
        ) {
            Ok(value) => value,
            Err(err) => {
                if errors.insert(hasher.hash_one(&err)) {
                    warn!(
                        error = %err,
                        "Failed to evaluate EQL expression for joint animation"
                    );
                }
                continue;
            }
        };

        // Convert to axis-angle rotation
        let (axis, angle) = match component_value_to_axis_angle(&component_value) {
            Ok(result) => result,
            Err(err) => {
                if errors.insert(hasher.hash_one(&err)) {
                    warn!(
                        error = %err,
                        "Failed to convert EQL result to axis-angle rotation for joint animation"
                    );
                }
                continue;
            }
        };

        // Create the animation rotation
        let animation_rotation = Quat::from_axis_angle(axis, angle);

        // Multiply by the original transform's rotation to preserve the bone's initial orientation
        joint_transform.rotation = joint_anim.original_transform.rotation * animation_rotation;

        // Preserve the original translation and scale
        joint_transform.translation = joint_anim.original_transform.translation;
        joint_transform.scale = joint_anim.original_transform.scale;
    }
}

/// Emits a warning when a GLB spawns a camera so the user can decide how to handle it.
pub fn warn_imported_cameras(
    object_states: Query<&Object3DState>,
    parents: Query<&ChildOf>,
    imported_cameras: ImportedCameraQuery,
) {
    for (camera_entity, parent) in imported_cameras.iter() {
        let mut current = parent.0;
        let mut owning_object = None;

        // Walk up the hierarchy to see if this camera belongs to an object_3d root.
        loop {
            if object_states.get(current).is_ok() {
                owning_object = Some(current);
                break;
            }

            let Ok(next_parent) = parents.get(current) else {
                break;
            };
            current = next_parent.0;
        }

        let Some(object_root) = owning_object else {
            continue;
        };

        if let Ok(state) = object_states.get(object_root) {
            let source = match &state.data.mesh {
                impeller_wkt::Object3DMesh::Glb { path, .. } => format!("GLB '{path}'"),
                _ => "object_3d".to_string(),
            };
            warn_once!(
                "Imported {source} contains camera entity {camera_entity:?}; \
                 embedded cameras stay active. Remove the camera from the asset if this is unintended."
            );
        } else {
            warn_once!(
                "Imported object_3d contains camera entity {camera_entity:?}; \
                 embedded cameras stay active. Remove the camera from the asset if this is unintended."
            );
        }
    }
}

/// Retries the spawn-time compile of the field-selected shape-driver
/// expression if it failed (e.g. the schematic loaded before the sim's
/// components were registered).
fn retry_ellipsoid_expr_compile(
    state: &mut Object3DState,
    shape_mode: EllipsoidShapeMode,
    ctx: &eql::Context,
) {
    let (scale, cholesky, covariance) = match &state.data.mesh {
        impeller_wkt::Object3DMesh::Ellipsoid {
            scale,
            error_covariance_cholesky,
            error_covariance,
            ..
        } => (
            scale.clone(),
            error_covariance_cholesky.clone(),
            error_covariance.clone(),
        ),
        _ => return,
    };
    match shape_mode {
        EllipsoidShapeMode::Scale if state.scale_expr.is_none() => {
            match compile_scale_eql(&scale, ctx) {
                Ok(compiled) => {
                    state.scale_expr = Some(compiled);
                    state.scale_error = None;
                }
                Err(err) => {
                    warn_once!(scale = %scale, error = %err, "ellipsoid scale failed to compile");
                    state.scale_error = Some(err);
                }
            }
        }
        EllipsoidShapeMode::Cholesky if state.error_covariance_cholesky_expr.is_none() => {
            if let Some(expr) = cholesky {
                state.error_covariance_cholesky_expr = compile_cholesky_eql(&expr, ctx).ok();
            }
        }
        EllipsoidShapeMode::Covariance if state.error_covariance_expr.is_none() => {
            if let Some(expr) = covariance {
                state.error_covariance_expr = compile_covariance_eql(&expr, ctx).ok();
            }
        }
        _ => {}
    }
}

fn evaluate_scale(
    state: &Object3DState,
    entity_map: &EntityMap,
    component_value_maps: &Query<&'static ComponentValue>,
) -> Result<Vec3, ComponentError> {
    if let Some(expr) = &state.scale_expr {
        let value = expr.execute(entity_map, component_value_maps)?;
        component_value_to_vec3(&value)
    } else {
        Ok(Vec3::ONE)
    }
}

fn component_value_to_vec3(value: &ComponentValue) -> Result<Vec3, ComponentError> {
    use nox::ArrayBuf;
    match value {
        ComponentValue::F64(array) => {
            let data = array.buf.as_buf();
            if data.len() >= 3 {
                Ok(Vec3::new(data[0] as f32, data[1] as f32, data[2] as f32).abs())
            } else {
                Err(ComponentError::NotEnoughComponents {
                    required: 3,
                    length: data.len(),
                })
            }
        }
        ComponentValue::F32(array) => {
            let data = array.buf.as_buf();
            if data.len() >= 3 {
                Ok(Vec3::new(data[0], data[1], data[2]).abs())
            } else {
                Err(ComponentError::NotEnoughComponents {
                    required: 3,
                    length: data.len(),
                })
            }
        }
        _ => Err(ComponentError::InvalidComponentType {
            requires: "f32 or f64 array",
        }),
    }
}

fn component_value_to_6floats(value: &ComponentValue) -> Result<[f32; 6], ComponentError> {
    use nox::ArrayBuf;
    match value {
        ComponentValue::F64(array) => {
            let data = array.buf.as_buf();
            if data.len() >= 6 {
                Ok([
                    data[0] as f32,
                    data[1] as f32,
                    data[2] as f32,
                    data[3] as f32,
                    data[4] as f32,
                    data[5] as f32,
                ])
            } else {
                Err(ComponentError::NotEnoughComponents {
                    required: 6,
                    length: data.len(),
                })
            }
        }
        ComponentValue::F32(array) => {
            let data = array.buf.as_buf();
            if data.len() >= 6 {
                Ok([data[0], data[1], data[2], data[3], data[4], data[5]])
            } else {
                Err(ComponentError::NotEnoughComponents {
                    required: 6,
                    length: data.len(),
                })
            }
        }
        _ => Err(ComponentError::InvalidComponentType {
            requires: "F32 or F64 array",
        }),
    }
}

/// The mesh-child scale for an ellipsoid's `scale` (x, y, z). A relative mesh
/// keeps Bevy's Y-up axes, so ENU (East, North, Up) maps to (East, Up, South);
/// an absolute mesh already sits in the frame's axes.
#[inline]
fn ellipsoid_scale_to_bevy(scale: Vec3, orientation: RotationKind) -> Vec3 {
    match orientation {
        RotationKind::Relative => Vec3::new(scale.x, scale.z, scale.y),
        RotationKind::Absolute => scale,
    }
}

fn resolve_covariance_frame(object: &Object3D, coordinate: &Coordinate) -> GeoFrame {
    object.frame.or(coordinate.0).unwrap_or(GeoFrame::ENU)
}

/// Build symmetric covariance P from 6-pack (a,b,c,d,e,f) -> [[a,b,c],[b,d,e],[c,e,f]].
fn symmetric_6_to_mat3(p: &[f32; 6]) -> Mat3 {
    Mat3::from_cols(
        Vec3::new(p[0], p[1], p[2]),
        Vec3::new(p[1], p[3], p[4]),
        Vec3::new(p[2], p[4], p[5]),
    )
}

/// Build lower-triangular Cholesky L from 6-pack (a,b,c,d,e,f).
fn lower_cholesky_pack_to_mat3(l: &[f32; 6]) -> Mat3 {
    Mat3::from_cols(
        Vec3::new(l[0], l[1], l[3]),
        Vec3::new(0.0, l[2], l[4]),
        Vec3::new(0.0, 0.0, l[5]),
    )
}

fn cholesky_3x3_spd(p: &Mat3) -> Option<[f32; 6]> {
    let cols = p.to_cols_array();
    let p00 = cols[0];
    let p10 = cols[3];
    let p20 = cols[6];
    let p11 = cols[4];
    let p21 = cols[7];
    let p22 = cols[8];

    if !(p00 > 0.0 && p00.is_finite()) {
        return None;
    }
    let l00 = p00.sqrt();

    let l10 = p10 / l00;
    let l20 = p20 / l00;

    let d11 = p11 - l10 * l10;
    if !(d11 > 0.0 && d11.is_finite()) {
        return None;
    }
    let l11 = d11.sqrt();

    let l21 = (p21 - l20 * l10) / l11;

    let d22 = p22 - l20 * l20 - l21 * l21;
    if !(d22 > 0.0 && d22.is_finite()) {
        return None;
    }
    let l22 = d22.sqrt();

    Some([l00, l10, l11, l20, l21, l22])
}

fn dmat3_to_mat3(m: DMat3) -> Mat3 {
    Mat3::from_cols(m.x_axis.as_vec3(), m.y_axis.as_vec3(), m.z_axis.as_vec3())
}

fn frame_rotation_to_bevy(frame: GeoFrame, geo_context: &GeoContext) -> Mat3 {
    dmat3_to_mat3(GeoFrame::bevy_R_(&frame, geo_context))
}

fn covariance_linear_from_l(
    l: &[f32; 6],
    confidence_percent: f32,
    frame: GeoFrame,
    geo_context: &GeoContext,
) -> Mat3 {
    let confidence_fraction = (confidence_percent / 100.0).clamp(0.01, 0.999);
    let scale = chi2_3_quantile(confidence_fraction).sqrt();
    let l_mat = lower_cholesky_pack_to_mat3(l) * scale;
    frame_rotation_to_bevy(frame, geo_context) * l_mat
}

fn max_linear_extent(linear: &Mat3) -> f32 {
    let cols = linear.to_cols_array();
    let c0 = Vec3::new(cols[0], cols[1], cols[2]).length();
    let c1 = Vec3::new(cols[3], cols[4], cols[5]).length();
    let c2 = Vec3::new(cols[6], cols[7], cols[8]).length();
    c0.max(c1).max(c2)
}

pub trait ComponentArrayExt {
    fn as_world_pos(&self) -> Option<impeller_wkt::WorldPos>;
}

impl ComponentArrayExt for ComponentValue {
    fn as_world_pos(&self) -> Option<impeller_wkt::WorldPos> {
        if let ComponentValue::F64(array) = self {
            use nox::ArrayBuf;
            let data = array.buf.as_buf();
            if data.len() >= 7 {
                return Some(impeller_wkt::WorldPos {
                    att: nox::Quaternion::new(data[3], data[0], data[1], data[2]),
                    pos: nox::Vector3::new(data[4], data[5], data[6]),
                });
            }
        }
        None
    }
}

#[allow(clippy::too_many_arguments)]
pub fn create_object_3d_entity(
    commands: &mut Commands,
    data: impeller_wkt::Object3D,
    expr: eql::Expr,
    ctx: &eql::Context,
    material_assets: &mut Assets<StandardMaterial>,
    mesh_assets: &mut Assets<Mesh>,
    mat3_material_assets: &mut Assets<Mat3Material>,
    assets: &AssetServer,
    geo_context: &GeoContext,
    connection_addr: Option<&impeller_bevy::DbEndpoint>,
    local_root: Option<&std::path::Path>,
) -> Result<Entity, CompileError> {
    // Compile only the field-selected driver. Failed Cholesky/covariance compiles leave the
    // expr as None but keep Mat3 spawning (spawn_mesh keys off field presence); update must
    // not fall through to scale or the other covariance mode.
    let (scale_expr, scale_error, error_covariance_cholesky_expr, error_covariance_expr) =
        match (&data.mesh, ellipsoid_shape_mode(&data.mesh)) {
            (
                impeller_wkt::Object3DMesh::Ellipsoid {
                    error_covariance_cholesky: Some(cholesky),
                    error_covariance_cholesky_kernel: None,
                    ..
                },
                Some(EllipsoidShapeMode::Cholesky),
            ) => (None, None, compile_cholesky_eql(cholesky, ctx).ok(), None),
            (
                impeller_wkt::Object3DMesh::Ellipsoid {
                    error_covariance: Some(covariance),
                    error_covariance_kernel: None,
                    ..
                },
                Some(EllipsoidShapeMode::Covariance),
            ) => (
                None,
                None,
                None,
                compile_covariance_eql(covariance, ctx).ok(),
            ),
            (
                impeller_wkt::Object3DMesh::Ellipsoid { scale, .. },
                Some(EllipsoidShapeMode::Scale),
            ) => match compile_scale_eql(scale, ctx) {
                Ok(compiled) => (Some(compiled), None, None, None),
                Err(err) => (None, Some(err), None, None),
            },
            _ => (None, None, None, None),
        };

    let joint_animations = match &data.mesh {
        impeller_wkt::Object3DMesh::Glb {
            animations, path, ..
        } => {
            info!(
                count = animations.len(),
                path = %path,
                "Found {} animation(s) in GLB mesh '{}'",
                animations.len(),
                path
            );
            if animations.is_empty() {
                debug!("GLB mesh '{}' has no animations.", path);
            }
            animations
                .iter()
                .map(|anim| {
                    (
                        anim.joint_name.clone(),
                        anim.eql_expr.clone(),
                        anim.interpolation,
                    )
                })
                .collect()
        }
        _ => Vec::new(),
    };

    let geo_frame = data.frame;
    let rotation_frame = data.frame_orientation.or(geo_frame);

    let entity_id = commands
        .spawn((
            Object3DState {
                compiled_expr: if data.kernel.is_some() {
                    None
                } else {
                    Some(compile_eql_expr_with_ctx(
                        expr,
                        &EqlCompileCtx::new(geo_context).with_frame(geo_frame),
                    )?)
                },
                scale_expr,
                scale_error,
                error_covariance_cholesky_expr,
                error_covariance_expr,
                last_pose_kernel_input: None,
                last_cov_kernel_input: None,
                joint_animations,
                data: data.clone(),
            },
            Transform::default(),
            GlobalTransform::default(),
            Visibility::default(),
            InheritedVisibility::default(),
            ViewVisibility::default(),
            crate::spatial::GridCell::default(),
            impeller_wkt::WorldPos::default(),
            Name::new(format!("object_3d {}", data.mesh)),
        ))
        .id();

    // Add GeoPosition and GeoRotation components.
    if let Some(pos_frame) = geo_frame.or_default() {
        let rot_frame = rotation_frame.or_default().unwrap_or(pos_frame);
        commands.entity(entity_id).insert((
            GeoPosition(pos_frame, DVec3::ZERO),
            GeoRotation::from_bevy_kind(rot_frame, DQuat::IDENTITY, geo_context, data.orientation),
        ));
    }

    spawn_mesh(
        commands,
        entity_id,
        &data.mesh,
        material_assets,
        mesh_assets,
        mat3_material_assets,
        assets,
        connection_addr,
        local_root,
    );
    Ok(entity_id)
}

#[allow(clippy::too_many_arguments)]
pub fn spawn_billboard_icon(
    commands: &mut Commands,
    parent: Entity,
    icon: &impeller_wkt::Object3DIcon,
    material_assets: &mut ResMut<Assets<StandardMaterial>>,
    mesh_assets: &mut ResMut<Assets<Mesh>>,
    image_assets: &mut ResMut<Assets<Image>>,
    asset_server: &Res<AssetServer>,
    icon_cache: &mut ResMut<IconTextureCache>,
    connection_addr: Option<&impeller_bevy::DbEndpoint>,
    local_root: Option<&std::path::Path>,
) {
    let texture_handle: Handle<Image> = match &icon.source {
        Object3DIconSource::Path(path) => {
            let url = resolve_db_asset_url_prefer_local(path, connection_addr, local_root);
            asset_server.load(url)
        }
        Object3DIconSource::Builtin(name) => {
            let raster_size = (icon.size * 2.0).max(64.0) as u32;
            icon_cache.get_or_insert(name, raster_size, icon.fill, image_assets)
        }
    };

    let icon_color = Color::srgba(icon.color.r, icon.color.g, icon.color.b, icon.color.a);

    let material = material_assets.add(StandardMaterial {
        base_color: icon_color,
        base_color_texture: Some(texture_handle),
        alpha_mode: AlphaMode::Blend,
        unlit: true,
        double_sided: true,
        cull_mode: None,
        ..Default::default()
    });

    let quad = mesh_assets.add(Mesh::from(bevy::math::primitives::Rectangle::new(1.0, 1.0)));

    let icon_vr = icon.visibility_range.as_ref();
    let icon_min = icon_vr.map(|vr| vr.min).unwrap_or(0.0);
    let icon_max = icon_vr.map(|vr| vr.max).unwrap_or(f32::MAX);
    let icon_fade = icon_vr.map(|vr| vr.fade_distance).unwrap_or(0.0);

    commands.entity(parent).insert(Object3DIconState {
        billboards: HashMap::new(),
        icon_min_distance: icon_min,
        icon_max_distance: icon_max,
        icon_fade_distance: icon_fade,
        icon_base_alpha: icon.color.a,
        screen_size_px: icon.size,
        billboard_material: material,
        billboard_mesh: quad,
    });
}

const ELLIPSOID_GRID_SECTORS: u32 = 20;
const ELLIPSOID_GRID_STACKS: u32 = 10;

#[allow(clippy::too_many_arguments)]
pub fn spawn_mesh(
    commands: &mut Commands,
    entity: Entity,
    mesh: &impeller_wkt::Object3DMesh,
    material_assets: &mut Assets<StandardMaterial>,
    mesh_assets: &mut Assets<Mesh>,
    mat3_material_assets: &mut Assets<Mat3Material>,
    assets: &AssetServer,
    connection_addr: Option<&impeller_bevy::DbEndpoint>,
    local_root: Option<&std::path::Path>,
) {
    match mesh {
        impeller_wkt::Object3DMesh::Glb {
            path,
            scale,
            translate,
            rotate,
            animations: _,
            emissivity: _,
            glow: _,
            glow_color: _,
        } => {
            let resolved = resolve_db_asset_url_prefer_local(path, connection_addr, local_root);
            let url = format!("{resolved}#Scene0");
            let scene = assets.load(&url);

            let translation = Vec3::new(translate.0, translate.1, translate.2);
            let rotation = Quat::from_euler(
                EulerRot::XYZ,
                rotate.0.to_radians(),
                rotate.1.to_radians(),
                rotate.2.to_radians(),
            );
            let offset_transform = Transform {
                translation,
                rotation,
                scale: Vec3::splat(*scale),
            };

            commands.spawn((
                WorldAssetRoot(scene),
                offset_transform,
                GlobalTransform::default(),
                Visibility::default(),
                InheritedVisibility::default(),
                ViewVisibility::default(),
                Object3DMeshChild,
                ChildOf(entity),
                Name::new(format!("object_3d_scene {}", path)),
            ));

            commands
                .entity(entity)
                .insert(Name::new(format!("object_3d {}", path)));
        }
        impeller_wkt::Object3DMesh::Mesh { mesh, material } => {
            let mut material = material.clone().into_bevy();
            if matches!(mesh, impeller_wkt::Mesh::Plane { .. }) {
                material.double_sided = true;
                material.cull_mode = None;
                // Prefer losing depth tests against the editor infinite grid so
                // coplanar ground planes (ball example) do not shimmer.
                material.depth_bias = 2.0;
            }
            let material = material_assets.add(material);
            let mesh = mesh.clone().into_bevy();
            let mesh = mesh_assets.add(mesh);
            commands.spawn((
                Mesh3d(mesh),
                MeshMaterial3d(material),
                Transform::IDENTITY,
                GlobalTransform::IDENTITY,
                Visibility::default(),
                InheritedVisibility::default(),
                ViewVisibility::default(),
                Object3DMeshChild,
                ChildOf(entity),
                Name::new("object_3d_mesh"),
            ));
        }
        impeller_wkt::Object3DMesh::Ellipsoid {
            color,
            error_covariance_cholesky,
            error_covariance,
            error_covariance_cholesky_kernel,
            error_covariance_kernel,
            error_confidence_interval: _error_confidence_interval,
            show_grid,
            grid_color,
            ..
        } => {
            let ellipsoid_layers = RenderLayers::layer(ELLIPSOID_RENDER_LAYER);
            let bevy_color = Color::srgba(color.r, color.g, color.b, color.a);
            let alpha_mode = if color.a < 1.0 {
                AlphaMode::Blend
            } else {
                AlphaMode::Opaque
            };

            if error_covariance_cholesky.is_some()
                || error_covariance.is_some()
                || error_covariance_cholesky_kernel.is_some()
                || error_covariance_kernel.is_some()
            {
                let initial_linear = Mat3::IDENTITY;
                let mat3_material = mat3_material_assets.add(Mat3Material {
                    base: StandardMaterial {
                        base_color: bevy_color,
                        alpha_mode,
                        unlit: color.a < 1.0,
                        double_sided: true,
                        cull_mode: None,
                        perceptual_roughness: 0.6,
                        ..Default::default()
                    },
                    extension: Mat3TransformExt {
                        params: initial_linear.into(),
                    },
                });
                let sphere_handle =
                    mesh_assets.add(Mesh::from(bevy::math::primitives::Sphere { radius: 1.0 }));

                let mut child_cmd = commands.spawn((
                    Mesh3d(sphere_handle),
                    MeshMaterial3d(mat3_material),
                    Mat3Params {
                        linear: initial_linear,
                    },
                    ellipsoid_layers.clone(),
                    Transform::IDENTITY,
                    GlobalTransform::IDENTITY,
                    Visibility::default(),
                    InheritedVisibility::default(),
                    ViewVisibility::default(),
                    Object3DMeshChild,
                    ChildOf(entity),
                ));

                if *show_grid {
                    let grid_mesh = mesh_assets.add(uv_sphere_grid_line_mesh(
                        1.0,
                        ELLIPSOID_GRID_SECTORS,
                        ELLIPSOID_GRID_STACKS,
                    ));
                    let grid_bevy_color =
                        Color::srgba(grid_color.r, grid_color.g, grid_color.b, grid_color.a);
                    let grid_mat = mat3_material_assets.add(Mat3Material {
                        base: StandardMaterial {
                            base_color: grid_bevy_color,
                            unlit: true,
                            ..Default::default()
                        },
                        extension: Mat3TransformExt {
                            params: initial_linear.into(),
                        },
                    });
                    child_cmd.with_children(|p| {
                        p.spawn((
                            Mesh3d(grid_mesh),
                            MeshMaterial3d(grid_mat),
                            ellipsoid_layers.clone(),
                            bevy::light::NotShadowCaster,
                            bevy::light::NotShadowReceiver,
                        ));
                    });
                }

                let _child = child_cmd.id();
            } else {
                let material_handle = material_assets.add(StandardMaterial {
                    base_color: bevy_color,
                    alpha_mode,
                    unlit: false,
                    double_sided: true,
                    cull_mode: None,
                    perceptual_roughness: 0.6,
                    ..Default::default()
                });
                let mesh_handle =
                    mesh_assets.add(Mesh::from(bevy::math::primitives::Sphere { radius: 1.0 }));

                let mut child_cmd = commands.spawn((
                    Mesh3d(mesh_handle),
                    MeshMaterial3d(material_handle),
                    ellipsoid_layers.clone(),
                    Transform::IDENTITY,
                    GlobalTransform::IDENTITY,
                    Visibility::default(),
                    InheritedVisibility::default(),
                    ViewVisibility::default(),
                    Object3DMeshChild,
                    ChildOf(entity),
                ));

                if *show_grid {
                    let grid_mesh = mesh_assets.add(uv_sphere_grid_line_mesh(
                        1.0,
                        ELLIPSOID_GRID_SECTORS,
                        ELLIPSOID_GRID_STACKS,
                    ));
                    let grid_bevy_color =
                        Color::srgba(grid_color.r, grid_color.g, grid_color.b, grid_color.a);
                    let grid_material = material_assets.add(StandardMaterial {
                        base_color: grid_bevy_color,
                        unlit: true,
                        ..Default::default()
                    });
                    child_cmd.with_children(|p| {
                        p.spawn((
                            Mesh3d(grid_mesh),
                            MeshMaterial3d(grid_material),
                            ellipsoid_layers.clone(),
                            bevy::light::NotShadowCaster,
                            bevy::light::NotShadowReceiver,
                        ));
                    });
                }

                let _child = child_cmd.id();
            }

            commands.entity(entity).insert((
                EllipsoidVisual {
                    color: *color,
                    oversized: false,
                    max_extent: 0.0,
                },
                Name::new("object_3d ellipsoid"),
            ));
        }
    }
}

fn add_camera_mesh_layers(
    mesh_layers: RenderLayers,
    camera_layers: &RenderLayers,
    shows_mesh: bool,
    is_cinematic: bool,
) -> RenderLayers {
    if !shows_mesh {
        return mesh_layers;
    }
    let layers = mesh_layers.union(camera_layers);
    if is_cinematic {
        layers.with(CINEMATIC_EARTH_RENDER_LAYER)
    } else {
        layers
    }
}

#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn update_object_3d_billboard_system(
    mut commands: Commands,
    mut objects: Query<
        (
            Entity,
            Option<&mut Object3DIconState>,
            Option<&MeshVisibilityRange>,
            &GlobalTransform,
        ),
        (
            With<WorldPosReceived>,
            Or<(With<Object3DIconState>, With<MeshVisibilityRange>)>,
        ),
    >,
    cameras: Query<
        (
            Entity,
            &Camera,
            &GlobalTransform,
            &Projection,
            &RenderLayerLease,
            Has<CinematicViewport>,
        ),
        (With<MainCamera>, With<ViewportConfig>),
    >,
    mut billboard_transforms: Query<&mut Transform, (With<BillboardIcon>, Without<MainCamera>)>,
    billboard_materials_query: Query<
        &MeshMaterial3d<StandardMaterial>,
        (With<BillboardIcon>, Without<MainCamera>),
    >,
    mut materials: ResMut<Assets<StandardMaterial>>,
    children_query: Query<&Children>,
    mesh_child_markers: Query<(), With<Object3DMeshChild>>,
    mesh3d_query: Query<(), With<Mesh3d>>,
) {
    for (parent_entity, mut icon_state, mesh_range, obj_gt) in objects.iter_mut() {
        let obj_pos = obj_gt.translation();
        let parent_rotation = obj_gt.to_scale_rotation_translation().1;
        let mut mesh_layers = RenderLayers::none();
        let mut seen_cameras: HashSet<Entity> = HashSet::new();
        let (mesh_min, mesh_max) = mesh_range.map_or((0.0, f32::MAX), |r| (r.min, r.max));

        for (cam_entity, camera, cam_gt, projection, render_layer_lease, is_cinematic) in
            cameras.iter()
        {
            let viewport_h = camera.logical_viewport_size().map(|s| s.y).unwrap_or(0.0);
            if viewport_h < 1.0 {
                continue;
            }
            // Billboards and mesh visibility must stay isolated to the
            // viewport-specific lease layer. Reusing the camera's full
            // RenderLayers mask would also copy shared layers like 0 / gizmo /
            // grid and make icons leak into other viewports.
            let render_layers = render_layer_lease.render_layers();

            seen_cameras.insert(cam_entity);
            let distance = (obj_pos - cam_gt.translation()).length();
            let shows_mesh = distance >= mesh_min && distance <= mesh_max;

            mesh_layers =
                add_camera_mesh_layers(mesh_layers, &render_layers, shows_mesh, is_cinematic);

            let Some(icon_state) = icon_state.as_deref_mut() else {
                continue;
            };
            let icon_min = icon_state.icon_min_distance;
            let icon_max = icon_state.icon_max_distance;
            let icon_fade = icon_state.icon_fade_distance;
            let base_alpha = icon_state.icon_base_alpha;
            let screen_px = icon_state.screen_size_px;
            let bb_mesh_handle = icon_state.billboard_mesh.clone();
            let bb_mat_source = icon_state.billboard_material.clone();
            let shows_billboard = distance >= icon_min && distance <= icon_max;

            if shows_billboard {
                let cam_rotation = cam_gt.to_scale_rotation_translation().1;
                let fov = match projection {
                    Projection::Perspective(persp) => persp.fov,
                    _ => std::f32::consts::FRAC_PI_4,
                };
                let world_size = distance * screen_px * 2.0 * (fov / 2.0).tan() / viewport_h;

                let mesh_clone = bb_mesh_handle.clone();
                let mat_clone = bb_mat_source.clone();
                let cloned_mat_data = materials.get(&mat_clone).cloned();
                let bb_entity = icon_state.billboards.entry(cam_entity).or_insert_with(|| {
                    let cloned_mat = if let Some(mat_data) = cloned_mat_data {
                        materials.add(mat_data)
                    } else {
                        mat_clone
                    };
                    commands
                        .spawn((
                            Mesh3d(mesh_clone),
                            MeshMaterial3d(cloned_mat),
                            Transform::IDENTITY,
                            GlobalTransform::IDENTITY,
                            Visibility::Hidden,
                            InheritedVisibility::default(),
                            ViewVisibility::default(),
                            render_layers.clone(),
                            render_layer_lease.clone(),
                            BillboardIcon,
                            ChildOf(parent_entity),
                            Name::new(format!("billboard_icon_cam_{cam_entity}")),
                        ))
                        .id()
                });

                commands.entity(*bb_entity).insert(render_layers);

                let alpha = if icon_fade > 0.0 {
                    let min_fade = if distance < icon_min + icon_fade {
                        ((distance - icon_min) / icon_fade).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    let max_fade = if icon_max < f32::MAX && distance > icon_max - icon_fade {
                        ((icon_max - distance) / icon_fade).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    min_fade.min(max_fade)
                } else {
                    1.0
                };

                if let Ok(mat_handle) = billboard_materials_query.get(*bb_entity)
                    && let Some(mut mat) = materials.get_mut(mat_handle)
                {
                    let mut c = mat.base_color;
                    c.set_alpha(base_alpha * alpha);
                    mat.base_color = c;
                }

                if let Ok(mut bb_transform) = billboard_transforms.get_mut(*bb_entity) {
                    bb_transform.rotation = parent_rotation.inverse() * cam_rotation;
                    bb_transform.scale = Vec3::splat(world_size);
                    commands.entity(*bb_entity).insert(Visibility::Inherited);
                }
            } else if let Some(bb_entity) = icon_state.billboards.get(&cam_entity) {
                commands.entity(*bb_entity).insert(RenderLayers::none());
            }
        }

        if let Some(icon_state) = icon_state.as_deref_mut() {
            icon_state.billboards.retain(|cam_entity, bb_entity| {
                if seen_cameras.contains(cam_entity) {
                    true
                } else {
                    commands.entity(*bb_entity).despawn();
                    false
                }
            });
        }

        if let Ok(children) = children_query.get(parent_entity) {
            for child in children.iter() {
                if icon_state
                    .as_ref()
                    .is_some_and(|s| s.billboards.values().any(|bb| *bb == child))
                {
                    continue;
                }
                if mesh_child_markers.get(child).is_ok() {
                    propagate_render_layers(
                        &mut commands,
                        child,
                        &mesh_layers,
                        &children_query,
                        &mesh3d_query,
                    );
                }
            }
        }
    }
}

fn propagate_render_layers(
    commands: &mut Commands,
    entity: Entity,
    layers: &RenderLayers,
    children_query: &Query<&Children>,
    mesh3d_query: &Query<(), With<Mesh3d>>,
) {
    if mesh3d_query.get(entity).is_ok() {
        commands.entity(entity).insert(layers.clone());
    }
    if let Ok(children) = children_query.get(entity) {
        for child in children.iter() {
            propagate_render_layers(commands, child, layers, children_query, mesh3d_query);
        }
    }
}

/// Override a GLB's embedded materials with an emissive glow when the object_3d
/// sets `emissivity` (GLBs carry their own materials, so the schematic value has
/// no effect until we apply it here once the scene's materials are loaded).
///
/// The emissive is the base color boosted by `4 * emissivity` (in sRGB space),
/// modulated by the base-color texture so the surface pattern still shows.
/// `emissivity` is an open-ended strength, not a 0..1 factor: ~1.0 subtly
/// self-illuminates, while a few units push luminance far past white so the
/// viewport's bloom pass produces a visible glow. Each object_3d gets its own
/// cloned material so other instances of the same GLB are unaffected.
///
/// Keyed on the spawned scene child (not the object_3d root): inspector edits
/// respawn the scene child, so a fresh entity id re-applies the override with
/// the latest value (and dropping emissivity to 0 restores the GLB's own
/// materials via the respawn).
#[allow(clippy::too_many_arguments)]
pub fn apply_glb_material_overrides(
    objects: Query<&Object3DState>,
    scenes: GlbSceneQuery,
    children: Query<&Children>,
    mesh_materials: Query<&MeshMaterial3d<StandardMaterial>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut rim_glow_materials: ResMut<Assets<RimGlowMaterial>>,
    mut commands: Commands,
    mut applied: Local<HashSet<Entity>>,
) {
    applied.retain(|entity| scenes.contains(*entity));
    for (scene_entity, child_of) in scenes.iter() {
        if applied.contains(&scene_entity) {
            continue;
        }
        let Ok(state) = objects.get(child_of.0) else {
            continue;
        };
        let impeller_wkt::Object3DMesh::Glb {
            emissivity,
            glow,
            glow_color,
            ..
        } = state.data.mesh
        else {
            continue;
        };
        if emissivity <= 0.0 && glow <= 0.0 {
            continue;
        }
        let boost = 4.0 * emissivity;
        let mut updates = Vec::new();
        for child in children.iter_descendants(scene_entity) {
            let Ok(handle) = mesh_materials.get(child) else {
                continue;
            };
            let Some(material) = materials.get(&handle.0) else {
                continue;
            };
            let mut material = material.clone();
            if emissivity > 0.0 {
                let c = material.base_color.to_srgba();
                material.emissive =
                    Color::srgb(c.red * boost, c.green * boost, c.blue * boost).into();
                if material.emissive_texture.is_none() {
                    material.emissive_texture = material.base_color_texture.clone();
                }
            }
            updates.push((child, material, glow, glow_color));
        }
        if updates.is_empty() {
            // Scene or its materials are not loaded yet; retry on a later frame.
            continue;
        }
        for (child, material, glow, glow_color) in updates {
            if glow > 0.0 {
                let color = glow_color.unwrap_or(impeller_wkt::Color::WHITE);
                let linear = Color::srgba(color.r, color.g, color.b, color.a).to_linear();
                let handle = rim_glow_materials.add(RimGlowMaterial {
                    base: material,
                    extension: RimGlowExt {
                        params: RimGlowParams {
                            color: Vec4::new(linear.red, linear.green, linear.blue, linear.alpha),
                            strength: glow,
                            power: 3.0,
                        },
                    },
                });
                commands
                    .entity(child)
                    .remove::<MeshMaterial3d<StandardMaterial>>()
                    .insert(MeshMaterial3d(handle));
            } else {
                let handle = materials.add(material);
                commands.entity(child).insert(MeshMaterial3d(handle));
            }
        }
        applied.insert(scene_entity);
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::too_many_lines
)]
pub fn update_object_3d_kernels(
    mut commands: Commands,
    mut objects_query: Query<(
        Entity,
        &mut Object3DState,
        &mut impeller_wkt::WorldPos,
        Option<&mut EllipsoidVisual>,
        Has<WorldPosReceived>,
        Option<&Children>,
    )>,
    mut mat3_params: Query<&mut Mat3Params>,
    mesh_child_markers: Query<(), With<Object3DMeshChild>>,
    entity_map: Res<EntityMap>,
    component_value_maps: Query<&'static ComponentValue>,
    geo_context: Res<GeoContext>,
    coordinate: Res<Coordinate>,
    mut kernels: ResMut<crate::plugins::display_kernel::DisplayKernelCache>,
    connection_addr: Option<Res<impeller_bevy::ConnectionAddr>>,
    initial_kdl: Option<Res<crate::plugins::kdl_document::InitialKdlPath>>,
) {
    use crate::plugins::display_kernel::{
        KernelStatus, current_kernel_inputs, invoke_scalar, kernel_fetch_ctx, output_floats,
    };

    let fetch = kernel_fetch_ctx(connection_addr, initial_kdl);

    for (entity, mut object_3d, mut pos, ellipse, has_received, children_maybe) in
        objects_query.iter_mut()
    {
        if let Some(binding) = object_3d.data.kernel.clone()
            && let Some(inputs) =
                current_kernel_inputs(&binding, &entity_map, &component_value_maps)
        {
            let fingerprint: Vec<u8> = inputs.iter().flatten().copied().collect();
            if object_3d.last_pose_kernel_input.as_deref() != Some(fingerprint.as_slice()) {
                match kernels.poll(&binding, &fetch) {
                    KernelStatus::Ready(compiled) => match invoke_scalar(compiled, &inputs) {
                        Ok(outputs) => {
                            if let Some(world_pos) = kernel_outputs_to_world_pos(&outputs) {
                                *pos = world_pos;
                                if !has_received {
                                    commands.entity(entity).insert(WorldPosReceived);
                                }
                                object_3d.last_pose_kernel_input = Some(fingerprint);
                            }
                        }
                        Err(err) => {
                            warn_once!(?err, "object_3d display kernel failed");
                        }
                    },
                    KernelStatus::Loading => {}
                    KernelStatus::Failed(err) => {
                        warn_once!(?err, "object_3d display kernel failed");
                    }
                }
            }
        }

        let Some(mut ellipse) = ellipse else {
            continue;
        };
        let Some(shape_mode) = ellipsoid_shape_mode(&object_3d.data.mesh) else {
            continue;
        };
        let impeller_wkt::Object3DMesh::Ellipsoid {
            error_confidence_interval,
            error_covariance_cholesky_kernel,
            error_covariance_kernel,
            ..
        } = &object_3d.data.mesh
        else {
            continue;
        };
        let binding = match shape_mode {
            EllipsoidShapeMode::Cholesky => error_covariance_cholesky_kernel.clone(),
            EllipsoidShapeMode::Covariance => error_covariance_kernel.clone(),
            EllipsoidShapeMode::Scale => None,
        };
        let Some(binding) = binding else {
            continue;
        };
        let Some(inputs) = current_kernel_inputs(&binding, &entity_map, &component_value_maps)
        else {
            continue;
        };
        let fingerprint: Vec<u8> = inputs.iter().flatten().copied().collect();
        if object_3d.last_cov_kernel_input.as_deref() == Some(fingerprint.as_slice()) {
            continue;
        }
        let compiled = match kernels.poll(&binding, &fetch) {
            KernelStatus::Ready(compiled) => compiled,
            KernelStatus::Loading => continue,
            KernelStatus::Failed(err) => {
                warn_once!(?err, "ellipsoid display kernel failed to load");
                continue;
            }
        };
        let dtype = compiled
            .artifact
            .outputs
            .first()
            .map(|tensor| tensor.dtype.clone())
            .unwrap_or_else(|| "f64".into());
        let Ok(outputs) = invoke_scalar(compiled, &inputs) else {
            continue;
        };
        let Some(values) = outputs
            .first()
            .and_then(|bytes| output_floats(bytes, &dtype).ok())
        else {
            continue;
        };
        let Some(packed) = (match shape_mode {
            EllipsoidShapeMode::Cholesky => floats_to_cholesky_6(&values),
            EllipsoidShapeMode::Covariance => floats_to_6(&values),
            EllipsoidShapeMode::Scale => None,
        }) else {
            warn_once!("ellipsoid kernel output must be 6 packed values or a 3x3 matrix");
            continue;
        };
        let covariance_frame = resolve_covariance_frame(&object_3d.data, &coordinate);
        let l = match shape_mode {
            EllipsoidShapeMode::Cholesky => packed,
            EllipsoidShapeMode::Covariance => {
                let p_mat = symmetric_6_to_mat3(&packed);
                let Some(l) = cholesky_3x3_spd(&p_mat) else {
                    warn_once!("ellipsoid kernel covariance is not positive-definite");
                    continue;
                };
                l
            }
            EllipsoidShapeMode::Scale => continue,
        };
        let linear = covariance_linear_from_l(
            &l,
            *error_confidence_interval,
            covariance_frame,
            &geo_context,
        );
        let mesh_child = children_maybe.and_then(|children| {
            children
                .iter()
                .find(|child| mesh_child_markers.contains(*child))
        });
        // The mesh child is spawned with a deferred command, so it can be
        // missing on the frame the kernel first succeeds. Stamp the input
        // only after Mat3Params is written, or later frames skip the apply.
        let Some(child) = mesh_child else {
            continue;
        };
        let Ok(mut params) = mat3_params.get_mut(child) else {
            continue;
        };
        params.set_if_neq(Mat3Params { linear });
        ellipse.max_extent = max_linear_extent(&linear);
        ellipse.oversized = ellipse.max_extent > ELLIPSOID_OVERSIZED_THRESHOLD;
        object_3d.last_cov_kernel_input = Some(fingerprint);
    }
}

fn kernel_outputs_to_world_pos(outputs: &[Vec<u8>]) -> Option<impeller_wkt::WorldPos> {
    let bytes = outputs.first()?;
    let values = output_f64s(bytes)?;
    match values.as_slice() {
        [x, y, z] => Some(impeller_wkt::WorldPos {
            att: nox::Quaternion::identity(),
            pos: nox::Vector3::new(*x, *y, *z),
        }),
        [qx, qy, qz, qw, x, y, z] => Some(impeller_wkt::WorldPos {
            att: nox::Quaternion::new(*qw, *qx, *qy, *qz),
            pos: nox::Vector3::new(*x, *y, *z),
        }),
        _ => None,
    }
}

fn output_f64s(bytes: &[u8]) -> Option<Vec<f64>> {
    let (chunks8, rest8) = bytes.as_chunks::<8>();
    if rest8.is_empty() {
        return Some(
            chunks8
                .iter()
                .map(|&chunk| f64::from_le_bytes(chunk))
                .collect(),
        );
    }
    let (chunks4, rest4) = bytes.as_chunks::<4>();
    if rest4.is_empty() {
        return Some(
            chunks4
                .iter()
                .map(|&chunk| f32::from_le_bytes(chunk) as f64)
                .collect(),
        );
    }
    None
}

fn floats_to_6(values: &[f64]) -> Option<[f32; 6]> {
    match values {
        [a, b, c, d, e, f] => Some([
            *a as f32, *b as f32, *c as f32, *d as f32, *e as f32, *f as f32,
        ]),
        [p00, p10, p20, p01, p11, p21, p02, p12, p22] => {
            let _ = (p01, p02, p12);
            Some([
                *p00 as f32,
                *p10 as f32,
                *p20 as f32,
                *p11 as f32,
                *p21 as f32,
                *p22 as f32,
            ])
        }
        _ => None,
    }
}

/// Packed Cholesky `[l00, l10, l11, l20, l21, l22]`, or a row-major 3×3 L (JAX).
fn floats_to_cholesky_6(values: &[f64]) -> Option<[f32; 6]> {
    match values {
        [a, b, c, d, e, f] => Some([
            *a as f32, *b as f32, *c as f32, *d as f32, *e as f32, *f as f32,
        ]),
        [l00, _u01, _u02, l10, l11, _u12, l20, l21, l22] => Some([
            *l00 as f32,
            *l10 as f32,
            *l11 as f32,
            *l20 as f32,
            *l21 as f32,
            *l22 as f32,
        ]),
        _ => None,
    }
}

pub struct Object3DPlugin;

/// Scene-joint animations shared by editor viewports and headless sensor cameras.
pub struct Object3DAnimationPlugin;

impl Plugin for Object3DAnimationPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(
            Update,
            (
                on_scene_ready.pipe(attach_joint_animations),
                update_joint_animations,
            )
                .chain(),
        );
    }
}

impl Plugin for Object3DPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(Object3DAnimationPlugin)
            .init_resource::<IconTextureCache>()
            .add_systems(
                Update,
                (
                    warn_imported_cameras,
                    update_object_3d_billboard_system,
                    apply_glb_material_overrides,
                ),
            );
    }
}

#[cfg(test)]
mod billboard_render_layer_tests {
    use super::add_camera_mesh_layers;
    use crate::plugins::render_layer_alloc::CINEMATIC_EARTH_RENDER_LAYER;
    use bevy::camera::visibility::RenderLayers;

    #[test]
    fn cinematic_layer_tracks_cinematic_mesh_visibility() {
        let regular_lease = RenderLayers::layer(4);
        let cinematic_lease = RenderLayers::layer(5);

        let layers = add_camera_mesh_layers(RenderLayers::none(), &regular_lease, true, false);
        assert_eq!(layers, regular_lease);

        let layers = add_camera_mesh_layers(layers, &cinematic_lease, true, true);
        assert_eq!(
            layers,
            RenderLayers::from_layers(&[4, 5, CINEMATIC_EARTH_RENDER_LAYER])
        );

        let layers = add_camera_mesh_layers(RenderLayers::none(), &cinematic_lease, false, true);
        assert_eq!(layers, RenderLayers::none());
    }
}

#[cfg(test)]
mod mesh_visibility_range_tests {
    use bevy::camera::visibility::RenderLayers;
    use bevy::camera::{ComputedCameraValues, RenderTargetInfo};
    use bevy::prelude::*;

    use super::{
        MeshVisibilityRange, Object3DMeshChild, WorldPosReceived, update_object_3d_billboard_system,
    };
    use crate::MainCamera;
    use crate::plugins::render_layer_alloc::RenderLayerAllocator;
    use crate::ui::tiles::ViewportConfig;

    /// The mesh child's layers of an icon-less object with a 0..10 m range,
    /// seen by one viewport camera `distance` away, and that viewport's layers.
    fn mesh_layers_from(distance: f32) -> (RenderLayers, RenderLayers) {
        let mut world = World::new();
        world.init_resource::<Assets<StandardMaterial>>();
        let lease = RenderLayerAllocator::default()
            .alloc()
            .expect("a free layer");
        let viewport = impeller_wkt::Viewport::default();
        world.spawn((
            Camera {
                computed: ComputedCameraValues {
                    target_info: Some(RenderTargetInfo {
                        physical_size: UVec2::new(640, 480),
                        scale_factor: 1.0,
                    }),
                    ..default()
                },
                ..default()
            },
            GlobalTransform::from_translation(Vec3::new(0.0, 0.0, distance)),
            Projection::default(),
            lease.clone(),
            MainCamera,
            ViewportConfig {
                aspect: None,
                configured_near: None,
                configured_far: None,
                show_arrows: false,
                create_frustum: false,
                show_frustums: false,
                show_coverage_in_viewport: false,
                show_projection_2d: false,
                frustums_color: viewport.frustums_color,
                projection_color: viewport.projection_color,
                frustums_thickness: viewport.frustums_thickness,
                frustums_up_marker: viewport.frustums_up_marker,
                frustums_up_marker_overlay: false,
                cinematic: false,
                bloom: None,
            },
        ));
        let object = world
            .spawn((
                MeshVisibilityRange {
                    min: 0.0,
                    max: 10.0,
                },
                WorldPosReceived,
                GlobalTransform::IDENTITY,
            ))
            .id();
        let mesh = world
            .spawn((
                Object3DMeshChild,
                Mesh3d(Handle::default()),
                ChildOf(object),
            ))
            .id();
        world
            .run_system_cached(update_object_3d_billboard_system)
            .expect("run the per-camera visibility system");
        let layers = world
            .get::<RenderLayers>(mesh)
            .cloned()
            .expect("mesh layers");
        (layers, lease.render_layers())
    }

    #[test]
    fn a_mesh_without_an_icon_draws_only_within_its_visibility_range() {
        let (near, viewport) = mesh_layers_from(5.0);
        assert_eq!(near, viewport);
        let (far, _) = mesh_layers_from(100.0);
        assert_eq!(far, RenderLayers::none());
    }
}

#[cfg(test)]
mod joint_eql_cast_tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use bevy::ecs::system::SystemState;
    use bevy::prelude::{Query, World};
    use impeller::schema::Schema;
    use impeller::types::{ComponentId, PrimType, Timestamp};
    use impeller_bevy::{EntityMap, TelemetryCache};
    use impeller_wkt::ComponentValue;
    use nox::{Array, ArrayBuf};

    use super::compile_eql_expr;
    use crate::ui::widgets::SystemStateExt;

    #[test]
    fn joint_bindings_sample_independently_before_rotation_and_on_backward_seek() {
        use bevy::prelude::{Quat, Transform};
        use impeller_bevy::{ComponentAdapters, ComponentMetadataRegistry, ComponentPathRegistry};
        use impeller_wkt::{CurrentTimestamp, JointInterpolation};
        let id = ComponentId::new("drone.phase");
        let ctx = eql::Context::from_leaves(
            [Arc::new(eql::Component::new(
                "drone.phase".into(),
                id,
                Schema::new(PrimType::F64, [1usize]).unwrap(),
            ))],
            Timestamp(0),
            Timestamp(10_000),
        );
        let mut world = World::new();
        let held = ComponentValue::F64(nox::array![0.0f64].to_dyn());
        let telemetry = world.spawn(held.clone()).id();
        world.insert_resource(EntityMap(HashMap::from([(id, telemetry)])));
        world.init_resource::<ComponentAdapters>();
        world.init_resource::<ComponentMetadataRegistry>();
        world.init_resource::<ComponentPathRegistry>();
        let mut cache = TelemetryCache::default();
        cache.insert(id, Timestamp(0), held);
        cache.insert(
            id,
            Timestamp(10_000),
            ComponentValue::F64(nox::array![936.0f64].to_dyn()),
        );
        world.insert_resource(cache);
        world.insert_resource(CurrentTimestamp(Timestamp(2_500)));
        let joints =
            [JointInterpolation::default(), JointInterpolation::Step].map(|interpolation| {
                world
                    .spawn((
                        Transform::IDENTITY,
                        super::JointAnimationComponent {
                            compiled_expr: compile_eql_expr(
                                ctx.parse_str("(0, drone.phase[0], 0)").unwrap(),
                            )
                            .unwrap(),
                            original_transform: Transform::IDENTITY,
                            interpolation,
                        },
                    ))
                    .id()
            });
        // Nonlinear expressions must operate on sampled inputs, not interpolated outputs.
        let curved = world
            .spawn((
                Transform::IDENTITY,
                super::JointAnimationComponent {
                    compiled_expr: compile_eql_expr(
                        ctx.parse_str("(0, drone.phase[0] * drone.phase[0] / 936.0, 0)")
                            .unwrap(),
                    )
                    .unwrap(),
                    original_transform: Transform::IDENTITY,
                    interpolation: JointInterpolation::Linear,
                },
            ))
            .id();
        // No covered neighboring pair yet: both joints hold the recording.
        world
            .run_system_cached(super::update_joint_animations)
            .unwrap();
        assert_eq!(
            world.get::<Transform>(joints[0]).unwrap().rotation,
            Quat::IDENTITY
        );
        world
            .resource_mut::<TelemetryCache>()
            .mark_covered(id, Timestamp(0), Timestamp(10_001));
        // New coverage at a paused playhead, forward playback, backward seek, pause,
        // and the live edge all use the same sampling path.
        for (time, smooth, stepped) in [
            (2_500, 234.0f32, 0.0f32),
            (7_500, 702.0, 0.0),
            (2_500, 234.0, 0.0),
            (2_500, 234.0, 0.0),
            (10_001, 936.0, 936.0),
        ] {
            world.resource_mut::<CurrentTimestamp>().0 = Timestamp(time);
            world
                .run_system_cached(impeller_bevy::apply_cached_data)
                .unwrap();
            world
                .run_system_cached(super::update_joint_animations)
                .unwrap();
            for (joint, degrees) in joints.into_iter().zip([smooth, stepped]) {
                assert!(
                    world
                        .get::<Transform>(joint)
                        .unwrap()
                        .rotation
                        .abs_diff_eq(Quat::from_rotation_y(degrees.to_radians()), 1e-5)
                );
            }
            assert!(
                world
                    .get::<Transform>(curved)
                    .unwrap()
                    .rotation
                    .abs_diff_eq(
                        Quat::from_rotation_y((smooth * smooth / 936.0).to_radians()),
                        1e-5
                    )
            );
            let ComponentValue::F64(recorded) = world.get::<ComponentValue>(telemetry).unwrap()
            else {
                panic!()
            };
            assert_eq!(recorded.buf.as_buf(), &[stepped as f64]);
        }
    }

    #[test]
    fn grid_fin_deployment_uses_recorded_angles_without_accumulating_rotation() {
        use bevy::prelude::{Quat, Transform, Vec3};
        let id = ComponentId::new("booster.fin_deploy");
        let component = Arc::new(eql::Component::new(
            "booster.fin_deploy".into(),
            id,
            Schema::new(PrimType::F64, [1usize]).unwrap(),
        ));
        let ctx = eql::Context::from_leaves([component], Timestamp(0), Timestamp(1000));
        let expr = compile_eql_expr(
            ctx.parse_str("(booster.fin_deploy[0] * -57.29577951308232, 0, 0)")
                .unwrap(),
        )
        .unwrap();
        let mut world = World::new();
        world.init_resource::<TelemetryCache>();
        world.insert_resource(impeller_wkt::CurrentTimestamp(Timestamp(0)));
        let telemetry = world
            .spawn(ComponentValue::F64(nox::array![0.0f64].to_dyn()))
            .id();
        world.insert_resource(EntityMap(HashMap::from([(id, telemetry)])));
        let original = Transform::from_xyz(1.0, 2.0, 3.0)
            .with_rotation(Quat::from_rotation_z(0.7))
            .with_scale(Vec3::splat(2.0));
        let joint = world
            .spawn((
                original,
                super::JointAnimationComponent {
                    compiled_expr: expr,
                    interpolation: Default::default(),
                    original_transform: original,
                },
            ))
            .id();
        for angle in [
            0.0,
            std::f64::consts::FRAC_PI_4,
            std::f64::consts::FRAC_PI_2,
            std::f64::consts::FRAC_PI_4,
            0.0,
        ] {
            *world.get_mut::<ComponentValue>(telemetry).unwrap() =
                ComponentValue::F64(nox::array![angle].to_dyn());
            world
                .run_system_cached(super::update_joint_animations)
                .unwrap();
            let actual = world.get::<Transform>(joint).unwrap();
            assert!(actual.rotation.abs_diff_eq(
                original.rotation * Quat::from_rotation_x(-angle as f32),
                1e-6
            ));
            assert_eq!(actual.translation, original.translation);
            assert_eq!(actual.scale, original.scale);
        }
    }

    #[test]
    fn joint_rotation_vector_string_with_cast_evaluates_like_kdl_example() {
        let component = Arc::new(eql::Component::new(
            "test_fixture0.actual_position".to_string(),
            ComponentId::new("test_fixture0.actual_position"),
            Schema::new(PrimType::I32, [1usize]).unwrap(),
        ));
        let component_id = component.id;
        let ctx = eql::Context::from_leaves([component], Timestamp(0), Timestamp(1000));
        let kdl_rotation_vector = "(0, test_fixture0.actual_position.cast(f32)/1000.0 - 22, 0)";
        let compiled = compile_eql_expr(
            ctx.parse_str(kdl_rotation_vector)
                .expect("parse joint rotation_vector EQL"),
        );

        let mut world = World::new();
        let arr = Array::<i32, nox::Dyn>::from_shape_vec(smallvec::smallvec![1], vec![42_000])
            .expect("i32 telemetry buffer");
        let entity = world.spawn(ComponentValue::I32(arr)).id();
        let entity_map = EntityMap(HashMap::from([(component_id, entity)]));

        let mut system_state: SystemState<(Query<'static, 'static, &ComponentValue>,)> =
            SystemState::new(&mut world);
        let (q,) = system_state.params(&world);
        let out = compiled
            .expect("compiled expr")
            .execute(&entity_map, &q)
            .expect("editor EQL runtime evaluation");

        let ComponentValue::F64(arr) = &out else {
            panic!("expected F64 tuple result, got {out:?}");
        };
        let buf = arr.buf.as_buf();
        assert_eq!(buf.len(), 3, "tuple length");
        assert!((buf[0] - 0.0).abs() < 1e-9);
        assert!((buf[1] - 20.0).abs() < 1e-6, "y = 42000/1000 - 22");
        assert!((buf[2] - 0.0).abs() < 1e-9);
    }

    #[test]
    fn graph_math_formulas_evaluate_in_3d_expressions() {
        let vector = Arc::new(eql::Component::new(
            "sample.vector".to_string(),
            ComponentId::new("sample.vector"),
            Schema::new(PrimType::F64, [3usize]).unwrap(),
        ));
        let scalar = Arc::new(eql::Component::new(
            "sample.scalar".to_string(),
            ComponentId::new("sample.scalar"),
            Schema::new(PrimType::F32, Vec::<usize>::new()).unwrap(),
        ));
        let (vector_id, scalar_id) = (vector.id, scalar.id);
        let ctx = eql::Context::from_leaves([vector, scalar], Timestamp(0), Timestamp(1000));

        let mut world = World::new();
        let v =
            Array::<f64, nox::Dyn>::from_shape_vec(smallvec::smallvec![3], vec![3.0, 4.0, 12.0])
                .unwrap();
        let s = Array::<f32, nox::Dyn>::from_shape_vec(smallvec::smallvec![], vec![-2.0]).unwrap();
        let entity_map = EntityMap(HashMap::from([
            (vector_id, world.spawn(ComponentValue::F64(v)).id()),
            (scalar_id, world.spawn(ComponentValue::F32(s)).id()),
        ]));
        let mut system_state: SystemState<(Query<'static, 'static, &ComponentValue>,)> =
            SystemState::new(&mut world);
        let (q,) = system_state.params(&world);

        for (eql, expected) in [
            ("sample.vector.norm()", 13.0),
            ("sample.vector[0].sqrt()", 3f64.sqrt()),
            ("sample.scalar.abs()", 2.0),
            ("sample.scalar.sign()", -1.0),
            ("sample.scalar.clip(0.0, 1.0)", 0.0),
            ("sample.vector[1].atan2(sample.vector[0])", 4f64.atan2(3.0)),
            ("(1.0 + sample.scalar.abs()) * 2.0", 6.0),
        ] {
            let compiled = compile_eql_expr(ctx.parse_str(eql).expect(eql)).expect(eql);
            let out = compiled.execute(&entity_map, &q).expect(eql);
            let ComponentValue::F64(arr) = &out else {
                panic!("{eql}: expected F64, got {out:?}");
            };
            assert!(
                (arr.buf.as_buf()[0] - expected).abs() < 1e-9,
                "{eql}: {out:?}"
            );
        }
    }

    #[test]
    fn integer_elements_index_and_mix_with_floats() {
        let component = Arc::new(eql::Component::new(
            "rda3.counts".to_string(),
            ComponentId::new("rda3.counts"),
            Schema::new(PrimType::U32, [4usize]).unwrap(),
        ));
        let component_id = component.id;
        let ctx = eql::Context::from_leaves([component], Timestamp(0), Timestamp(1000));
        let compiled = compile_eql_expr(
            ctx.parse_str("(rda3.counts[3], -0.1 / (rda3.counts[3] + 0.000001))")
                .expect("parse"),
        )
        .expect("compile");

        let mut world = World::new();
        let arr = Array::<u32, nox::Dyn>::from_shape_vec(smallvec::smallvec![4], vec![0, 0, 0, 1])
            .expect("u32 telemetry buffer");
        let entity = world.spawn(ComponentValue::U32(arr)).id();
        let entity_map = EntityMap(HashMap::from([(component_id, entity)]));
        let mut system_state: SystemState<(Query<'static, 'static, &ComponentValue>,)> =
            SystemState::new(&mut world);
        let (q,) = system_state.params(&world);
        let out = compiled.execute(&entity_map, &q).expect("evaluate");

        let ComponentValue::F64(arr) = &out else {
            panic!("expected an F64 tuple, got {out:?}");
        };
        let buf = arr.buf.as_buf();
        assert_eq!(buf[0], 1.0);
        assert!((buf[1] + 0.1).abs() < 1e-6);
    }
}

#[cfg(test)]
mod ellipsoid_scale_eql_tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use bevy::ecs::system::SystemState;
    use bevy::prelude::{Query, Vec3, World};
    use impeller::schema::Schema;
    use impeller::types::{ComponentId, PrimType, Timestamp};
    use impeller_bevy::EntityMap;
    use impeller_wkt::ComponentValue;
    use nox::Array;

    use super::{compile_scale_eql, component_value_to_vec3};
    use crate::ui::widgets::SystemStateExt;

    fn pos_std_var_component(name: &str) -> Arc<eql::Component> {
        f64_component(name, &[3])
    }

    fn f64_component(name: &str, shape: &[u64]) -> Arc<eql::Component> {
        Arc::new(eql::Component::new(
            name.to_string(),
            ComponentId::new(name),
            Schema::new(PrimType::F64, shape.to_vec()).unwrap(),
        ))
    }

    fn f64_component_value(values: [f64; 3]) -> ComponentValue {
        f64_component_value_with_shape(smallvec::smallvec![3], values.to_vec())
    }

    fn f64_component_value_with_shape(
        shape: smallvec::SmallVec<[usize; 4]>,
        values: Vec<f64>,
    ) -> ComponentValue {
        ComponentValue::F64(
            Array::<f64, nox::Dyn>::from_shape_vec(shape, values).expect("f64 telemetry buffer"),
        )
    }

    fn assert_vec3_close(actual: Vec3, expected: Vec3) {
        let delta = (actual - expected).abs();
        assert!(
            delta.max_element() < 1e-5,
            "expected {expected:?}, got {actual:?}"
        );
    }

    #[test]
    fn absolute_scale_keeps_its_axes_and_relative_maps_enu_to_y_up() {
        use bevy_geo_frames::RotationKind;
        let scale = Vec3::new(1.0, 10.0, 2.0);
        assert_eq!(
            super::ellipsoid_scale_to_bevy(scale, RotationKind::Absolute),
            scale
        );
        assert_eq!(
            super::ellipsoid_scale_to_bevy(scale, RotationKind::Relative),
            Vec3::new(1.0, 2.0, 10.0)
        );
    }

    #[test]
    fn object_3d_eql_binary_ops_reject_same_len_incompatible_shapes() {
        let left = f64_component("left", &[2, 3]);
        let right = f64_component("right", &[3, 2]);
        let left_id = left.id;
        let right_id = right.id;
        let ctx =
            eql::Context::from_leaves([left.clone(), right.clone()], Timestamp(0), Timestamp(1000));

        let mut world = World::new();
        let left_entity = world
            .spawn(f64_component_value_with_shape(
                smallvec::smallvec![2, 3],
                vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            ))
            .id();
        let right_entity = world
            .spawn(f64_component_value_with_shape(
                smallvec::smallvec![3, 2],
                vec![10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            ))
            .id();
        let entity_map = EntityMap(HashMap::from([
            (left_id, left_entity),
            (right_id, right_entity),
        ]));

        let mut system_state: SystemState<(Query<'static, 'static, &ComponentValue>,)> =
            SystemState::new(&mut world);
        let (component_values,) = system_state.params(&world);
        let compiled = compile_scale_eql("left + right", &ctx).expect("expression should compile");

        let err = compiled
            .execute(&entity_map, &component_values)
            .expect_err("incompatible shapes should not be flattened together");

        assert_eq!(err, crate::object_3d::ComponentError::BinaryBroadcastError);
    }

    #[test]
    fn ellipsoid_scale_eql_accepts_scalar_tuple_and_component_expressions() {
        let vehicle = pos_std_var_component("vehicle.pos_std_var");
        let target = pos_std_var_component("target.pos_std_var");
        let vehicle_id = vehicle.id;
        let target_id = target.id;
        let ctx = eql::Context::from_leaves(
            [vehicle.clone(), target.clone()],
            Timestamp(0),
            Timestamp(1000),
        );

        let mut world = World::new();
        let vehicle_entity = world.spawn(f64_component_value([10.0, 20.0, 30.0])).id();
        let target_entity = world.spawn(f64_component_value([100.0, 200.0, 300.0])).id();
        let entity_map = EntityMap(HashMap::from([
            (vehicle_id, vehicle_entity),
            (target_id, target_entity),
        ]));

        let mut system_state: SystemState<(Query<'static, 'static, &ComponentValue>,)> =
            SystemState::new(&mut world);
        let (component_values,) = system_state.params(&world);

        for (scale_expr, expected) in [
            (
                "1.91*(vehicle.pos_std_var[1], vehicle.pos_std_var[0], vehicle.pos_std_var[2])",
                Vec3::new(38.2, 19.1, 57.3),
            ),
            (
                "(1.91*vehicle.pos_std_var[1], 1.91*vehicle.pos_std_var[0], 1.91*vehicle.pos_std_var[2])",
                Vec3::new(38.2, 19.1, 57.3),
            ),
            ("2.0 * vehicle.pos_std_var", Vec3::new(20.0, 40.0, 60.0)),
            (
                "3.0 * (vehicle.pos_std_var[1], 0.0, target.pos_std_var[2])",
                Vec3::new(60.0, 0.0, 900.0),
            ),
        ] {
            let compiled =
                compile_scale_eql(scale_expr, &ctx).expect("scale expression should compile");
            let value = compiled
                .execute(&entity_map, &component_values)
                .expect("scale expression should evaluate");
            let scale = component_value_to_vec3(&value).expect("scale should yield a Vec3");

            assert_vec3_close(scale, expected);
        }
    }
}

#[cfg(test)]
mod ellipsoid_covariance_tests {
    use bevy::prelude::Mat3;
    use bevy_geo_frames::{GeoContext, GeoFrame, Present};

    use crate::{Coordinate, WorldPosExt};

    use super::{
        EllipsoidShapeMode, cholesky_3x3_spd, covariance_linear_from_l, ellipsoid_shape_mode,
        lower_cholesky_pack_to_mat3, resolve_covariance_frame, symmetric_6_to_mat3,
    };
    use impeller_wkt::{
        Object3D, Object3DMesh, default_ellipsoid_color, default_ellipsoid_confidence_interval,
        default_ellipsoid_grid_color, default_ellipsoid_scale_expr, default_ellipsoid_show_grid,
    };

    fn assert_mat3_close(actual: Mat3, expected: Mat3) {
        let delta = (actual - expected).to_cols_array();
        let max = delta.iter().map(|v| v.abs()).fold(0.0_f32, f32::max);
        assert!(max < 1e-4, "expected {expected:?}, got {actual:?}");
    }

    fn ellipsoid_mesh(cholesky: Option<&str>, covariance: Option<&str>) -> Object3DMesh {
        Object3DMesh::Ellipsoid {
            scale: default_ellipsoid_scale_expr(),
            color: default_ellipsoid_color(),
            error_covariance_cholesky: cholesky.map(str::to_string),
            error_covariance: covariance.map(str::to_string),
            error_covariance_cholesky_kernel: None,
            error_covariance_kernel: None,
            error_confidence_interval: default_ellipsoid_confidence_interval(),
            show_grid: default_ellipsoid_show_grid(),
            grid_color: default_ellipsoid_grid_color(),
        }
    }

    #[test]
    fn shape_mode_prefers_cholesky_field_over_covariance() {
        assert_eq!(
            ellipsoid_shape_mode(&ellipsoid_mesh(
                Some("(1,0,1,0,0,1)"),
                Some("(1,0,0,1,0,1)")
            )),
            Some(EllipsoidShapeMode::Cholesky)
        );
        assert_eq!(
            ellipsoid_shape_mode(&ellipsoid_mesh(None, Some("(1,0,0,1,0,1)"))),
            Some(EllipsoidShapeMode::Covariance)
        );
        assert_eq!(
            ellipsoid_shape_mode(&ellipsoid_mesh(None, None)),
            Some(EllipsoidShapeMode::Scale)
        );
    }

    #[test]
    fn shape_mode_keeps_cholesky_when_expression_is_invalid() {
        // Field presence alone selects the driver; a failed compile must not fall through.
        assert_eq!(
            ellipsoid_shape_mode(&ellipsoid_mesh(Some(""), Some("(1,0,0,1,0,1)"))),
            Some(EllipsoidShapeMode::Cholesky)
        );
    }

    #[test]
    fn symmetric_cholesky_recovers_llt() {
        let l_in = [2.0, 0.5, 3.0, 1.0, 0.25, 4.0];
        let l = lower_cholesky_pack_to_mat3(&l_in);
        let p = l * l.transpose();
        let recovered = cholesky_3x3_spd(&p).expect("SPD matrix should factorize");
        let l_out = lower_cholesky_pack_to_mat3(&recovered);
        assert_mat3_close(l_out * l_out.transpose(), p);
    }

    #[test]
    fn identity_symmetric_covariance_factors_to_identity_cholesky() {
        let p = symmetric_6_to_mat3(&[1.0, 0.0, 0.0, 1.0, 0.0, 1.0]);
        let l = cholesky_3x3_spd(&p).expect("identity covariance");
        assert!((l[0] - 1.0).abs() < 1e-5);
        assert!(l[1].abs() < 1e-5);
        assert!((l[2] - 1.0).abs() < 1e-5);
        assert!(l[3].abs() < 1e-5);
        assert!(l[4].abs() < 1e-5);
        assert!((l[5] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn world_frame_enu_differs_from_ned() {
        let ctx = GeoContext::default().with_present(Present::Plane);
        let l = [1.0, 0.0, 1.0, 0.0, 0.0, 1.0];
        let enu = covariance_linear_from_l(&l, 70.0, GeoFrame::ENU, &ctx);
        let ned = covariance_linear_from_l(&l, 70.0, GeoFrame::NED, &ctx);
        assert!(!enu.abs_diff_eq(ned, 1e-5));
    }

    #[test]
    fn resolve_covariance_frame_uses_position_frame() {
        let object = Object3D {
            eql: "x".to_string(),
            mesh: Object3DMesh::glb("m.glb"),
            frame: Some(GeoFrame::NED),
            frame_orientation: Some(GeoFrame::ECEF),
            orientation: Default::default(),
            sensor_visible: true,
            icon: None,
            thrusters: Vec::new(),
            mesh_visibility_range: None,
            node_id: Default::default(),
            kernel: None,
        };
        assert_eq!(
            resolve_covariance_frame(&object, &Coordinate(None)),
            GeoFrame::NED
        );
    }

    #[test]
    fn kernel_pose_accepts_3_or_7_values() {
        let pos = super::kernel_outputs_to_world_pos(&[16.0_f64
            .to_le_bytes()
            .into_iter()
            .chain(0.0_f64.to_le_bytes())
            .chain(2.0_f64.to_le_bytes())
            .collect()]);
        let pos = pos.expect("xyz pose");
        assert!((pos.pos().x - 16.0).abs() < 1e-12);

        let mut seven = Vec::new();
        for value in [0.0_f64, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0] {
            seven.extend_from_slice(&value.to_le_bytes());
        }
        let pose = super::kernel_outputs_to_world_pos(&[seven]).expect("7-value pose");
        assert!((pose.pos().z - 3.0).abs() < 1e-12);
    }

    #[test]
    fn kernel_covariance_accepts_packed_or_matrix() {
        let packed = super::floats_to_6(&[1.0, 0.0, 0.0, 2.0, 0.0, 3.0]).unwrap();
        assert_eq!(packed[3], 2.0);
        let matrix = super::floats_to_6(&[1.0, 0.1, 0.2, 0.1, 2.0, 0.3, 0.2, 0.3, 3.0]).unwrap();
        assert_eq!(matrix[0], 1.0);
        assert_eq!(matrix[3], 2.0);
        assert_eq!(matrix[5], 3.0);
        assert!(super::floats_to_6(&[1.0, 2.0]).is_none());
    }

    #[test]
    fn kernel_cholesky_accepts_row_major_matrix() {
        // JAX row-major L = [[2, 0, 0], [0, 1, 0], [0, 0, 3]]
        let packed =
            super::floats_to_cholesky_6(&[2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 3.0]).unwrap();
        assert_eq!(packed, [2.0, 0.0, 1.0, 0.0, 0.0, 3.0]);
        let linear = super::lower_cholesky_pack_to_mat3(&packed);
        let cols = linear.to_cols_array();
        assert!((cols[0] - 2.0).abs() < 1e-6);
        assert!((cols[4] - 1.0).abs() < 1e-6);
        assert!((cols[8] - 3.0).abs() < 1e-6);
        assert!(cols[3].abs() < 1e-6);
    }
}

#[cfg(test)]
mod translate_body_frame_tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use bevy::ecs::system::SystemState;
    use bevy::math::{DMat3, DQuat, DVec3};
    use bevy::prelude::{Query, World};
    use impeller::schema::Schema;
    use impeller::types::{ComponentId, PrimType, Timestamp};
    use impeller_bevy::EntityMap;
    use impeller_wkt::ComponentValue;
    use nox::Array;

    use super::{ComponentArrayExt, EqlCompileCtx, compile_eql_expr, compile_eql_expr_with_ctx};
    use crate::WorldPosExt;
    use crate::ui::widgets::SystemStateExt;

    /// Cape Canaveral–scale ECEF position so we exercise planetary magnitudes.
    const ROCKET_ECEF: DVec3 = DVec3::new(918_000.0, -5_530_000.0, 3_040_000.0);

    fn world_pos_component() -> Arc<eql::Component> {
        Arc::new(eql::Component::new(
            "rocket.world_pos".to_string(),
            ComponentId::new("rocket.world_pos"),
            Schema::new(PrimType::F64, vec![7u64]).unwrap(),
        ))
    }

    fn spatial_value(att: DQuat, pos: DVec3) -> ComponentValue {
        let buf = vec![att.x, att.y, att.z, att.w, pos.x, pos.y, pos.z];
        ComponentValue::F64(
            Array::<f64, nox::Dyn>::from_shape_vec(smallvec::smallvec![7], buf)
                .expect("spatial buffer"),
        )
    }

    fn eval_eql(expr: &str, att: DQuat, pos: DVec3) -> impeller_wkt::WorldPos {
        let component = world_pos_component();
        let component_id = component.id;
        let ctx = eql::Context::from_leaves([component], Timestamp(0), Timestamp(1000));
        let compiled = compile_eql_expr(
            ctx.parse_str(expr)
                .unwrap_or_else(|e| panic!("parse {expr:?}: {e}")),
        )
        .unwrap_or_else(|e| panic!("compile {expr:?}: {e}"));

        let mut world = World::new();
        let entity = world.spawn(spatial_value(att, pos)).id();
        let entity_map = EntityMap(HashMap::from([(component_id, entity)]));
        let mut system_state: SystemState<(Query<'static, 'static, &ComponentValue>,)> =
            SystemState::new(&mut world);
        let (values,) = system_state.params(&world);
        compiled
            .execute(&entity_map, &values)
            .expect("execute")
            .as_world_pos()
            .expect("WorldPos")
    }

    fn eval_eql_with_ctx(
        expr: &str,
        att: DQuat,
        pos: DVec3,
        compile_ctx: &EqlCompileCtx<'_>,
    ) -> impeller_wkt::WorldPos {
        let component = world_pos_component();
        let component_id = component.id;
        let ctx = eql::Context::from_leaves([component], Timestamp(0), Timestamp(1000));
        let compiled = compile_eql_expr_with_ctx(
            ctx.parse_str(expr)
                .unwrap_or_else(|e| panic!("parse {expr:?}: {e}")),
            compile_ctx,
        )
        .unwrap_or_else(|e| panic!("compile {expr:?}: {e}"));

        let mut world = World::new();
        let entity = world.spawn(spatial_value(att, pos)).id();
        let entity_map = EntityMap(HashMap::from([(component_id, entity)]));
        let mut system_state: SystemState<(Query<'static, 'static, &ComponentValue>,)> =
            SystemState::new(&mut world);
        let (values,) = system_state.params(&world);
        compiled
            .execute(&entity_map, &values)
            .expect("execute")
            .as_world_pos()
            .expect("WorldPos")
    }

    fn eval_direction_with_ctx(
        expr: &str,
        att: DQuat,
        pos: DVec3,
        compile_ctx: &EqlCompileCtx<'_>,
    ) -> DVec3 {
        let component = world_pos_component();
        let component_id = component.id;
        let ctx = eql::Context::from_leaves([component], Timestamp(0), Timestamp(1000));
        let compiled = compile_eql_expr_with_ctx(
            ctx.parse_str(expr)
                .unwrap_or_else(|e| panic!("parse {expr:?}: {e}")),
            compile_ctx,
        )
        .unwrap_or_else(|e| panic!("compile {expr:?}: {e}"));

        let mut world = World::new();
        let entity = world.spawn(spatial_value(att, pos)).id();
        let entity_map = EntityMap(HashMap::from([(component_id, entity)]));
        let mut system_state: SystemState<(Query<'static, 'static, &ComponentValue>,)> =
            SystemState::new(&mut world);
        let (values,) = system_state.params(&world);
        let out = compiled.execute(&entity_map, &values).expect("execute");
        let ComponentValue::F64(arr) = out else {
            panic!("expected f64");
        };
        use nox::ArrayBuf;
        let d = arr.buf.as_buf();
        DVec3::new(d[0], d[1], d[2])
    }

    #[test]
    fn body_translate_with_identity_matches_world_axes() {
        let out = eval_eql(
            "rocket.world_pos.translate(-2.0, 0.0, 0.0)",
            DQuat::IDENTITY,
            ROCKET_ECEF,
        );
        let delta = out.pos() - ROCKET_ECEF;
        assert!(
            (delta - DVec3::new(-2.0, 0.0, 0.0)).length() < 1e-9,
            "identity attitude: body translate must equal ECEF axes, got {delta:?}"
        );
    }

    /// Chase camera: 2 m aft along body −X with a non-identity ECEF attitude.
    /// Body +X is pitched 90° onto ECEF +Z (nose "up" along +Z).
    #[test]
    fn body_translate_neg_x_follows_attitude_in_ecef() {
        let att = DQuat::from_rotation_y(-std::f64::consts::FRAC_PI_2);
        let out = eval_eql(
            "rocket.world_pos.translate(-2.0, 0.0, 0.0)",
            att,
            ROCKET_ECEF,
        );
        let delta = out.pos() - ROCKET_ECEF;
        let expected = att * DVec3::new(-2.0, 0.0, 0.0);
        assert!(
            (delta - expected).length() < 1e-9,
            "body −X must rotate into ECEF by attitude: got {delta:?}, expected {expected:?}"
        );
        // Must not silently fall back to world-frame axes.
        assert!(
            (delta - DVec3::new(-2.0, 0.0, 0.0)).length() > 1.0,
            "body translate must differ from world translate for this attitude"
        );
    }

    #[test]
    fn body_translate_differs_from_translate_world_when_rotated() {
        let att = DQuat::from_euler(bevy::math::EulerRot::XYZ, 0.4, -1.1, 0.7);
        let body = eval_eql(
            "rocket.world_pos.translate(-2.0, 0.0, 0.0)",
            att,
            ROCKET_ECEF,
        );
        let world = eval_eql(
            "rocket.world_pos.translate_world(-2.0, 0.0, 0.0)",
            att,
            ROCKET_ECEF,
        );
        let body_delta = body.pos() - ROCKET_ECEF;
        let world_delta = world.pos() - ROCKET_ECEF;
        assert!(
            (world_delta - DVec3::new(-2.0, 0.0, 0.0)).length() < 1e-9,
            "translate_world must ignore attitude"
        );
        assert!(
            (body_delta - (att * DVec3::new(-2.0, 0.0, 0.0))).length() < 1e-9,
            "translate must apply attitude: got {body_delta:?}"
        );
        assert!(
            (body_delta - world_delta).length() > 1e-6,
            "body and world translates must diverge when attitude is non-identity"
        );
    }

    #[test]
    fn body_translate_xyz_combined_in_ecef() {
        let att = DQuat::from_euler(bevy::math::EulerRot::ZYX, 0.9, -0.3, 1.2);
        let offset = DVec3::new(-2.0, 0.5, 1.0);
        let out = eval_eql(
            "rocket.world_pos.translate(-2.0, 0.5, 1.0)",
            att,
            ROCKET_ECEF,
        );
        let delta = out.pos() - ROCKET_ECEF;
        let expected = att * offset;
        assert!(
            (delta - expected).length() < 1e-9,
            "combined body translate: got {delta:?}, expected {expected:?}"
        );
    }

    /// Compiled **without** a `frame=` (identity correction). `.translate()`
    /// then equals Absolute composition. Pass `true` or compile with an ECEF
    /// `frame=` to pick Absolute vs Relative explicitly — see
    /// `ecef_translate_flag_matches_relative_and_absolute`.
    #[test]
    fn ecef_body_translate_diverges_from_default_relative_mesh() {
        use bevy_geo_frames::{
            GeoContext, GeoFrame, GeoPosition, GeoRotation, Present, RotationKind,
        };

        let ctx = GeoContext::default().with_present(Present::Plane);
        let att = DQuat::from_euler(bevy::math::EulerRot::XYZ, 0.5, -0.8, 1.2);
        let body_aft = DVec3::new(-2.0, 0.0, 0.0);

        let translated = eval_eql(
            "rocket.world_pos.translate(-2.0, 0.0, 0.0)",
            att,
            ROCKET_ECEF,
        );
        let cam_delta_bevy = GeoPosition(GeoFrame::ECEF, translated.pos()).to_bevy(&ctx)
            - GeoPosition(GeoFrame::ECEF, ROCKET_ECEF).to_bevy(&ctx);

        assert_eq!(RotationKind::default(), RotationKind::Relative);
        let relative_aft = GeoRotation::relative(GeoFrame::ECEF, att).to_bevy(&ctx) * body_aft;
        let absolute_aft = GeoRotation::absolute(GeoFrame::ECEF, att).to_bevy(&ctx) * body_aft;

        assert!(
            (cam_delta_bevy - absolute_aft).length() < 1e-6,
            "body translate is Absolute composition: Δ={cam_delta_bevy:?}, aft={absolute_aft:?}"
        );
        assert!(
            (cam_delta_bevy - relative_aft).length() > 0.1,
            "Relative similarity must not match ECEF body translate"
        );
    }

    /// Same contract, still compiled without a `frame=` (identity correction).
    /// `.translate(..., true)` is the explicit Absolute form when a frame is set.
    #[test]
    fn ecef_body_translate_matches_rendered_aft_with_absolute_orientation() {
        use bevy_geo_frames::{GeoContext, GeoFrame, GeoPosition, GeoRotation, Present};

        let ctx = GeoContext::default().with_present(Present::Plane);
        let att = DQuat::from_euler(bevy::math::EulerRot::XYZ, 0.5, -0.8, 1.2);
        let body_aft = DVec3::new(-2.0, 0.0, 0.0);

        let translated = eval_eql(
            "rocket.world_pos.translate(-2.0, 0.0, 0.0)",
            att,
            ROCKET_ECEF,
        );
        let cam_delta_bevy = GeoPosition(GeoFrame::ECEF, translated.pos()).to_bevy(&ctx)
            - GeoPosition(GeoFrame::ECEF, ROCKET_ECEF).to_bevy(&ctx);
        let rendered_aft = GeoRotation::absolute(GeoFrame::ECEF, att).to_bevy(&ctx) * body_aft;

        assert!(
            (cam_delta_bevy - rendered_aft).length() < 1e-6,
            "ECEF Absolute mesh aft must match body translate: Δ={cam_delta_bevy:?}, aft={rendered_aft:?}"
        );
    }

    /// With an ECEF compile-site `frame=`, bare `.translate()` matches Relative
    /// mesh aft; `.translate(..., true)` matches Absolute.
    #[test]
    fn ecef_translate_flag_matches_relative_and_absolute() {
        use bevy_geo_frames::{
            GeoContext, GeoFrame, GeoPosition, GeoRotation, Present, RotationKind,
        };

        let geo = GeoContext::default().with_present(Present::Plane);
        let compile_ctx = EqlCompileCtx::new(&geo).with_frame(Some(GeoFrame::ECEF));
        let att = DQuat::from_euler(bevy::math::EulerRot::XYZ, 0.5, -0.8, 1.2);
        let body_aft = DVec3::new(-2.0, 0.0, 0.0);
        let s = DMat3::from_cols(DVec3::X, DVec3::NEG_Z, DVec3::Y);

        let relative = eval_eql_with_ctx(
            "rocket.world_pos.translate(-2.0, 0.0, 0.0)",
            att,
            ROCKET_ECEF,
            &compile_ctx,
        );
        let absolute = eval_eql_with_ctx(
            "rocket.world_pos.translate(-2.0, 0.0, 0.0, true)",
            att,
            ROCKET_ECEF,
            &compile_ctx,
        );

        let rel_delta = GeoPosition(GeoFrame::ECEF, relative.pos()).to_bevy(&geo)
            - GeoPosition(GeoFrame::ECEF, ROCKET_ECEF).to_bevy(&geo);
        let abs_delta = GeoPosition(GeoFrame::ECEF, absolute.pos()).to_bevy(&geo)
            - GeoPosition(GeoFrame::ECEF, ROCKET_ECEF).to_bevy(&geo);

        assert_eq!(RotationKind::default(), RotationKind::Relative);
        let relative_aft =
            GeoRotation::relative(GeoFrame::ECEF, att).to_bevy(&geo) * (s * body_aft);
        let absolute_aft = GeoRotation::absolute(GeoFrame::ECEF, att).to_bevy(&geo) * body_aft;

        assert!(
            (rel_delta - relative_aft).length() < 1e-6,
            "bare translate must match Relative aft: Δ={rel_delta:?}, aft={relative_aft:?}"
        );
        assert!(
            (abs_delta - absolute_aft).length() < 1e-6,
            "translate(..., true) must match Absolute: Δ={abs_delta:?}, aft={absolute_aft:?}"
        );
        assert!(
            (rel_delta - abs_delta).length() > 0.1,
            "Relative and Absolute ECEF offsets must diverge"
        );
    }

    #[test]
    fn enu_translate_flag_coincides() {
        use bevy_geo_frames::{GeoContext, GeoFrame, GeoPosition, Present};

        let geo = GeoContext::default().with_present(Present::Plane);
        let compile_ctx = EqlCompileCtx::new(&geo).with_frame(Some(GeoFrame::ENU));
        let att = DQuat::from_euler(bevy::math::EulerRot::XYZ, 0.5, -0.8, 1.2);

        let bare = eval_eql_with_ctx(
            "rocket.world_pos.translate(-2.0, 0.0, 0.0)",
            att,
            ROCKET_ECEF,
            &compile_ctx,
        );
        let flagged = eval_eql_with_ctx(
            "rocket.world_pos.translate(-2.0, 0.0, 0.0, true)",
            att,
            ROCKET_ECEF,
            &compile_ctx,
        );
        let bare_delta = GeoPosition(GeoFrame::ENU, bare.pos()).to_bevy(&geo)
            - GeoPosition(GeoFrame::ENU, ROCKET_ECEF).to_bevy(&geo);
        let flagged_delta = GeoPosition(GeoFrame::ENU, flagged.pos()).to_bevy(&geo)
            - GeoPosition(GeoFrame::ENU, ROCKET_ECEF).to_bevy(&geo);
        assert!(
            (bare_delta - flagged_delta).length() < 1e-9,
            "ENU correction is identity: bare={bare_delta:?}, flagged={flagged_delta:?}"
        );
    }

    #[test]
    fn ecef_direction_flag_matches_relative_and_absolute() {
        use bevy_geo_frames::{GeoContext, GeoFrame, GeoRotation, Present};

        let geo = GeoContext::default().with_present(Present::Plane);
        let compile_ctx = EqlCompileCtx::new(&geo).with_frame(Some(GeoFrame::ECEF));
        let att = DQuat::from_euler(bevy::math::EulerRot::XYZ, 0.5, -0.8, 1.2);
        let up = DVec3::Z;
        let s = DMat3::from_cols(DVec3::X, DVec3::NEG_Z, DVec3::Y);

        let relative = eval_direction_with_ctx(
            "rocket.world_pos.direction(0.0, 0.0, 1.0)",
            att,
            ROCKET_ECEF,
            &compile_ctx,
        );
        let absolute = eval_direction_with_ctx(
            "rocket.world_pos.direction(0.0, 0.0, 1.0, true)",
            att,
            ROCKET_ECEF,
            &compile_ctx,
        );

        let relative_up = GeoRotation::relative(GeoFrame::ECEF, att).to_bevy(&geo) * (s * up);
        let absolute_up = GeoRotation::absolute(GeoFrame::ECEF, att).to_bevy(&geo) * up;
        // direction() returns a frame-space vector; convert to Bevy for comparison.
        let rel_bevy = GeoFrame::bevy_R_(&GeoFrame::ECEF, &geo) * relative;
        let abs_bevy = GeoFrame::bevy_R_(&GeoFrame::ECEF, &geo) * absolute;

        assert!(
            (rel_bevy - relative_up).length() < 1e-6,
            "bare direction must match Relative: {rel_bevy:?} vs {relative_up:?}"
        );
        assert!(
            (abs_bevy - absolute_up).length() < 1e-6,
            "direction(..., true) must match Absolute: {abs_bevy:?} vs {absolute_up:?}"
        );
    }
}

#[cfg(test)]
mod frame_convert_eql_tests {
    use std::collections::HashMap;
    use std::sync::Arc;

    use bevy::ecs::system::SystemState;
    use bevy::math::{DQuat, DVec3};
    use bevy::prelude::{Query, World};
    use bevy_geo_frames::{GeoContext, GeoFrame, GeoOrigin, Present};
    use impeller::schema::Schema;
    use impeller::types::{ComponentId, PrimType, Timestamp};
    use impeller_bevy::EntityMap;
    use impeller_wkt::ComponentValue;
    use nox::Array;

    use super::{ComponentArrayExt, compile_eql_expr_with_geo};
    use crate::WorldPosExt;
    use crate::ui::widgets::SystemStateExt;

    const ROCKET_ECEF: DVec3 = DVec3::new(918_000.0, -5_530_000.0, 3_040_000.0);

    fn world_pos_component(name: &str, dim: u64) -> Arc<eql::Component> {
        Arc::new(eql::Component::new(
            name.to_string(),
            ComponentId::new(name),
            Schema::new(PrimType::F64, vec![dim]).unwrap(),
        ))
    }

    fn eval_vec3(expr: &str, value: ComponentValue, geo: &GeoContext) -> DVec3 {
        let component = world_pos_component("rocket.world_pos", 3);
        let component_id = component.id;
        let ctx = eql::Context::from_leaves([component], Timestamp(0), Timestamp(1000));
        let compiled = compile_eql_expr_with_geo(
            ctx.parse_str(expr)
                .unwrap_or_else(|e| panic!("parse {expr:?}: {e}")),
            geo,
        )
        .unwrap_or_else(|e| panic!("compile {expr:?}: {e}"));

        let mut world = World::new();
        let entity = world.spawn(value).id();
        let entity_map = EntityMap(HashMap::from([(component_id, entity)]));
        let mut system_state: SystemState<(Query<'static, 'static, &ComponentValue>,)> =
            SystemState::new(&mut world);
        let (values,) = system_state.params(&world);
        let out = compiled.execute(&entity_map, &values).expect("execute");
        let ComponentValue::F64(arr) = out else {
            panic!("expected f64");
        };
        use nox::ArrayBuf;
        let d = arr.buf.as_buf();
        DVec3::new(d[0], d[1], d[2])
    }

    fn f64_vec3(v: DVec3) -> ComponentValue {
        ComponentValue::F64(
            Array::<f64, nox::Dyn>::from_shape_vec(smallvec::smallvec![3], vec![v.x, v.y, v.z])
                .unwrap(),
        )
    }

    #[test]
    fn enu_to_ned_swaps_axes() {
        let geo = GeoContext::default();
        let out = eval_vec3(
            "rocket.world_pos.enu_to_ned()",
            f64_vec3(DVec3::new(1.0, 2.0, 3.0)),
            &geo,
        );
        assert!((out - DVec3::new(2.0, 1.0, -3.0)).length() < 1e-12);
    }

    #[test]
    fn ecef_to_ned_origin_is_near_zero() {
        let origin = GeoOrigin::new_from_degrees(28.5, -80.6, 0.0);
        let geo = GeoContext::from(origin).with_present(Present::Plane);
        let origin_ecef = GeoFrame::ECEF
            ._M_(&GeoFrame::NED, &geo)
            .transform_point3(DVec3::ZERO);
        // Inverse: ECEF of NED origin → NED ≈ 0
        let out = eval_vec3(
            "rocket.world_pos.ecef_to_ned()",
            f64_vec3(origin_ecef),
            &geo,
        );
        assert!(
            out.length() < 1e-6,
            "ECEF of local origin must map to ~0 NED, got {out:?}"
        );
    }

    #[test]
    fn ecef_vector_differs_from_point_far_from_origin() {
        let origin = GeoOrigin::new_from_degrees(28.5, -80.6, 0.0);
        let geo = GeoContext::from(origin).with_present(Present::Plane);
        let v = DVec3::new(1000.0, 0.0, 0.0);
        let point = eval_vec3("rocket.world_pos.ecef_to_ned()", f64_vec3(v), &geo);
        let dir = eval_vec3("rocket.world_pos.ecef_to_ned_vector()", f64_vec3(v), &geo);
        assert!(
            (point - dir).length() > 1.0,
            "point affine must include origin translation; got point={point:?} dir={dir:?}"
        );
    }

    #[test]
    fn ecef_to_ned_pose_converts_position() {
        let origin = GeoOrigin::new_from_degrees(28.5, -80.6, 0.0);
        let geo = GeoContext::from(origin).with_present(Present::Plane);
        let component = world_pos_component("rocket.world_pos", 7);
        let component_id = component.id;
        let ctx = eql::Context::from_leaves([component], Timestamp(0), Timestamp(1000));
        let compiled = compile_eql_expr_with_geo(
            ctx.parse_str("rocket.world_pos.ecef_to_ned()").unwrap(),
            &geo,
        )
        .unwrap();

        let att = DQuat::IDENTITY;
        let buf = vec![
            att.x,
            att.y,
            att.z,
            att.w,
            ROCKET_ECEF.x,
            ROCKET_ECEF.y,
            ROCKET_ECEF.z,
        ];
        let mut world = World::new();
        let entity = world
            .spawn(ComponentValue::F64(
                Array::<f64, nox::Dyn>::from_shape_vec(smallvec::smallvec![7], buf).unwrap(),
            ))
            .id();
        let entity_map = EntityMap(HashMap::from([(component_id, entity)]));
        let mut system_state: SystemState<(Query<'static, 'static, &ComponentValue>,)> =
            SystemState::new(&mut world);
        let (values,) = system_state.params(&world);
        let wp = compiled
            .execute(&entity_map, &values)
            .unwrap()
            .as_world_pos()
            .unwrap();
        let expected = GeoFrame::NED
            ._M_(&GeoFrame::ECEF, &geo)
            .transform_point3(ROCKET_ECEF);
        assert!(
            (wp.pos() - expected).length() < 1e-6,
            "got {:?}, expected {expected:?}",
            wp.pos()
        );
    }
}

#[cfg(test)]
mod db_asset_url_tests {
    use super::resolve_db_asset_url;
    use std::net::SocketAddr;

    #[test]
    fn nested_effects_and_textures_use_the_page_database() {
        let endpoint = impeller_bevy::DbEndpoint::from_assets(
            "https://db.example/recordings/f9/".parse().unwrap(),
        );
        for key in [
            "effects/falcon9/merlin_flame.effect",
            "textures/smoke_puff.png",
        ] {
            assert_eq!(
                super::resolve_db_asset_url_prefer_local(
                    &format!("db:{key}"),
                    Some(&endpoint),
                    None,
                ),
                format!("https://db.example/recordings/f9/assets/{key}")
            );
        }
        assert_eq!(
            endpoint.ws_urls().0,
            "wss://db.example/recordings/f9/impeller"
        );
    }

    #[test]
    fn resolve_db_asset_url_uses_connection_host_and_offset_port() {
        let conn: SocketAddr = "127.0.0.1:2240".parse().unwrap();
        assert_eq!(
            resolve_db_asset_url("db:rocket.glb", Some(conn)),
            "http://127.0.0.1:2241/assets/rocket.glb"
        );
    }

    #[test]
    fn resolve_http_asset_url_is_unchanged() {
        let url = "http://127.0.0.1:2241/assets/rocket.glb";
        assert_eq!(resolve_db_asset_url(url, None), url);
    }

    #[test]
    fn resolve_db_asset_url_ipv6() {
        let conn: SocketAddr = "[::1]:2240".parse().unwrap();
        assert_eq!(
            resolve_db_asset_url("db:rocket.glb", Some(conn)),
            "http://[::1]:2241/assets/rocket.glb"
        );
    }

    #[test]
    fn resolve_db_asset_url_normalizes_unspecified_ipv6_to_loopback() {
        let conn: SocketAddr = "[::]:2240".parse().unwrap();
        assert_eq!(
            resolve_db_asset_url("db:rocket.glb", Some(conn)),
            "http://[::1]:2241/assets/rocket.glb"
        );
    }

    #[test]
    fn resolve_db_asset_url_normalizes_unspecified_ipv4_to_loopback() {
        let conn: SocketAddr = "0.0.0.0:2240".parse().unwrap();
        assert_eq!(
            resolve_db_asset_url("db:rocket.glb", Some(conn)),
            "http://127.0.0.1:2241/assets/rocket.glb"
        );
    }

    #[test]
    fn resolve_db_asset_url_defaults_to_localhost_when_disconnected() {
        assert_eq!(
            resolve_db_asset_url("db:rocket.glb", None),
            "http://127.0.0.1:2241/assets/rocket.glb"
        );
    }

    #[test]
    fn resolve_db_asset_url_supports_png_icon_paths() {
        let conn: SocketAddr = "127.0.0.1:2240".parse().unwrap();
        assert_eq!(
            resolve_db_asset_url("db:icons/marker.png", Some(conn)),
            "http://127.0.0.1:2241/assets/icons/marker.png"
        );
    }

    #[test]
    fn assets_http_addr_offsets_port_and_maps_unspecified_to_loopback() {
        let conn: SocketAddr = "0.0.0.0:2240".parse().unwrap();
        assert_eq!(
            super::assets_http_addr(conn),
            "127.0.0.1:2241".parse::<SocketAddr>().unwrap()
        );
    }

    #[test]
    fn prefer_local_resolves_existing_file_to_bare_path() {
        let root = std::env::temp_dir().join(format!(
            "elodin-prefer-local-{}-{}",
            std::process::id(),
            line!()
        ));
        std::fs::create_dir_all(root.join("textures")).unwrap();
        std::fs::write(root.join("textures/soft_circle.png"), b"png").unwrap();
        let conn = impeller_bevy::DbEndpoint::from_socket("10.0.0.5:2240".parse().unwrap());

        assert_eq!(
            super::resolve_db_asset_url_prefer_local(
                "db:textures/soft_circle.png",
                Some(&conn),
                Some(&root)
            ),
            "textures/soft_circle.png"
        );
        // Missing locally: falls through to the DB URL.
        assert_eq!(
            super::resolve_db_asset_url_prefer_local(
                "db:textures/missing.png",
                Some(&conn),
                Some(&root)
            ),
            "http://10.0.0.5:2241/assets/textures/missing.png"
        );
        // Bare (non-db:) paths pass through untouched.
        assert_eq!(
            super::resolve_db_asset_url_prefer_local("models/x.glb", Some(&conn), Some(&root)),
            "models/x.glb"
        );
        // No local root (no --kdl): DB URL as before.
        assert_eq!(
            super::resolve_db_asset_url_prefer_local(
                "db:textures/soft_circle.png",
                Some(&conn),
                None
            ),
            "http://10.0.0.5:2241/assets/textures/soft_circle.png"
        );

        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn resolve_db_endpoint_keeps_dns_host() {
        let endpoint = impeller_bevy::DbEndpoint::parse("db.local:2240").unwrap();
        assert_eq!(
            super::resolve_db_endpoint("db:rocket.glb", Some(&endpoint)),
            "http://db.local:2241/assets/rocket.glb"
        );
    }

    #[test]
    fn resolve_db_endpoint_uses_assets_override() {
        let assets: impeller_bevy::HostOrUrl = "https://cdn.example/runs/a".parse().unwrap();
        let endpoint = impeller_bevy::DbEndpoint::parse("db.local:2240")
            .unwrap()
            .with_assets(assets);
        assert_eq!(
            super::resolve_db_endpoint("db:rocket.glb", Some(&endpoint)),
            "https://cdn.example/runs/a/assets/rocket.glb"
        );
    }
}
