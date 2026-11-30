//! GPU thruster exhaust driven by KDL `thruster` nodes on `object_3d`.
//!
//! Each node carries a scalar or 3-vector `intensity` EQL expression plus the
//! emitter geometry (position, direction, scale, rate, cutoff). Apollo's RCS and
//! DPS plumes are authored this way in the lander schematic; this plugin only
//! evaluates the nodes and drives the particle effects.
//!
//! Particle integration uses hanabi `Time<EffectSimulation>`, synced each
//! frame to the Impeller playhead (`CurrentTimestamp` / `Paused`): pause freezes
//! trails, playback speed scales spawn/integration, and playhead seeks despawn
//! jet entities so Hanabi frees the GPU particle slab (there is no clear API).
//! `ensure_kdl_thrusters` rebuilds from cached effect/image handles. Live 1x
//! viewing does not require paced sim ticks for trail correctness.
//!
//! Effects come from two sources:
//! - built-in Rust presets (`plume`, `cold_gas`), or
//! - hanabi `.effect` RON files (`effect="db:effects/<project>/<name>.effect"`),
//!   authored/tuned externally (pyrotechnique) and served by the DB Asset
//!   Server like GLBs. File effects load asynchronously; the jet stays hidden
//!   and `ParticleEffect` + `EffectMaterial` are inserted *together* once the
//!   asset is ready, so hanabi never sees a compiled effect whose texture
//!   slots have no bound images (that mismatch asserts in
//!   `prepare_bind_groups`). Sprite textures bind by slot-name convention:
//!   `mask` -> the built-in procedural soft circle, `smoke` ->
//!   `db:textures/smoke_puff.png`, anything else ->
//!   `db:textures/soft_circle.png`.

use std::collections::{HashMap, HashSet};

use web_time::Instant;

use bevy::asset::{AssetId, LoadState, RenderAssetUsages};
use bevy::camera::visibility::{NoFrustumCulling, RenderLayers};
use bevy::math::{DQuat, DVec3, Quat, Vec4};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::render::{
    ExtractSchedule, MainWorld, RenderApp, render_asset::RenderAssets, texture::GpuImage,
};
use bevy::transform::TransformSystems;
use bevy_geo_frames::{GeoContext, GeoFrame, GeoPosition, GeoRotation};
use bevy_hanabi::{
    AlphaMode, Attribute, CpuValue, EffectAsset, EffectMaterial, EffectProperties,
    EffectSimulation, EffectSimulationTime, EffectSpawner, Gradient, HanabiPlugin, Module,
    ParticleEffect, SimulationSpace, SlotDimension, SpawnerSettings,
    modifier::{
        ShapeDimension,
        attr::SetAttributeModifier,
        force::LinearDragModifier,
        output::{
            ColorBlendMask, ColorBlendMode, ColorOverLifetimeModifier, ImageSampleMapping,
            OrientMode, OrientModifier, ParticleTextureModifier, SizeOverLifetimeModifier,
        },
        position::SetPositionCone3dModifier,
        velocity::SetVelocitySphereModifier,
    },
};
use impeller_bevy::{ConnectionAddr, EntityMap};
use impeller_wkt::{
    ComponentValue as WktComponentValue, CurrentTimestamp, Thruster, ThrusterThermal, WorldPos,
};

use crate::EqlContext;
use crate::WorldPosExt;
use crate::object_3d::{
    CompiledExpr, Object3DState, WorldPosReceived, compile_eql_expr, local_assets_root,
    resolve_db_asset_url_prefer_local,
};
use crate::plugins::kdl_document::InitialKdlPath;
use crate::plugins::render_layer_alloc::{
    THERMAL_MASK_RENDER_LAYER, THRUSTER_PARTICLES_RENDER_LAYER,
};
use crate::ui::Paused;
use crate::ui::timeline::LatestFollow;
use crate::vector_arrow::component_value_tail_to_vec3;

/// Reference exhaust axis used to build each emitter's local orientation (Bevy Y-up).
const DPS_EXHAUST_BODY: Vec3 = Vec3::NEG_Y;
const MIN_THRUST_VECTOR_LENGTH_SQUARED: f32 = 1e-12;

/// Property names of the anchored-trail contract, shared with pyrotechnique
/// (see its `builders::exhaust_smoke`): a `.effect` declaring these vec3
/// properties runs `SimulationSpace::Local` on a **world-fixed anchor entity**
/// and receives the live nozzle pose (in the anchor's frame) through them
/// every frame. Particles hang in world space — a persistent smoke trail —
/// while surviving big_space floating-origin rebases, which
/// `SimulationSpace::Global` cannot.
pub const SPAWN_ORIGIN_PROPERTY: &str = "spawn_origin";
pub const SPAWN_AXIS_PROPERTY: &str = "spawn_axis";

/// Optional throttle property (shared convention with pyrotechnique): effects
/// declaring `intensity` receive the live 0..1 signal as a shader uniform
/// every frame, next to the spawner-rate scaling, so throttle can drive plume
/// length/brightness instead of only particle density.
pub const INTENSITY_PROPERTY: &str = "intensity";

#[derive(Resource)]
struct ThrusterEffectAssets {
    plume: Handle<EffectAsset>,
    cold_gas: Handle<EffectAsset>,
    /// Soft radial mask so billboards render as round puffs, not hard squares.
    mask: Handle<Image>,
}

impl ThrusterEffectAssets {
    /// Selects a built-in preset by name, falling back to the plume.
    fn by_name(&self, effect: &str) -> Handle<EffectAsset> {
        match effect {
            "cold_gas" => self.cold_gas.clone(),
            _ => self.plume.clone(),
        }
    }
}

/// Retained strong handles for hanabi `.effect` files. Schematic refresh still
/// despawns jets; this map keeps the asset resident across that rebuild.
#[derive(Resource, Default)]
struct FileEffectAssets {
    /// Keyed by the resolved load path (`db:…` → `http://…` URL, or bare path).
    handles: HashMap<String, Handle<EffectAsset>>,
}

/// Cache of thermal variants cloned from visual effects. The variant is
/// shared by every instance (and therefore every sensor camera) with the same
/// source asset and thermal profile.
#[derive(Resource, Default)]
struct ThermalEffectAssets {
    handles: HashMap<ThermalEffectKey, Handle<EffectAsset>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ThermalEffectKey {
    source: AssetId<EffectAsset>,
    temperature_c: u32,
    end_temperature_c: u32,
    emissivity: u32,
}

impl ThermalEffectKey {
    fn new(source: AssetId<EffectAsset>, profile: ThrusterThermal) -> Self {
        Self {
            source,
            temperature_c: profile.temperature_c.to_bits(),
            end_temperature_c: profile.end_temperature_c.to_bits(),
            emissivity: profile.emissivity.to_bits(),
        }
    }
}

/// Observable readiness state for editor and headless diagnostics. A failed
/// source effect or texture is never silently reported as a cold camera.
#[derive(Resource, Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThrusterParticleDiagnostics {
    /// The active schematic has completed thruster-rig discovery. A loaded
    /// scene with no thrusters is complete with zero instances; a scene still
    /// fetching/parsing is not ready even though all counters are zero.
    pub discovery_complete: bool,
    pub ready_instances: usize,
    pub pending_effects: usize,
    pub pending_textures: usize,
    pub failed_assets: usize,
    pub thermal_instances: usize,
}

/// Lifecycle bridge set by the headless schematic loader. Keeping discovery
/// explicit prevents its initial all-zero diagnostic snapshot from being
/// mistaken for a genuinely thruster-free, fully loaded scene.
#[derive(Resource, Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ThrusterRigDiscovery {
    #[default]
    Discovering,
    Settled,
}

impl FileEffectAssets {
    fn get_or_load(&mut self, path: String, asset_server: &AssetServer) -> Handle<EffectAsset> {
        if let Some(handle) = self.handles.get(&path) {
            return handle.clone();
        }
        let handle = asset_server.load::<EffectAsset>(path.clone());
        self.handles.insert(path, handle.clone());
        handle
    }
}

/// CPU load completion does not imply GPU readiness when uploads are budgeted.
#[derive(Resource, Default)]
pub(crate) struct ReadyEffectImages(HashSet<AssetId<Image>>);

pub(crate) fn init_ready_effect_images(app: &mut App) {
    if app.world().contains_resource::<ReadyEffectImages>() {
        return;
    }
    app.init_resource::<ReadyEffectImages>();
    if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
        render_app.add_systems(ExtractSchedule, sync_ready_effect_images);
    }
}

fn sync_ready_effect_images(
    mut main_world: ResMut<MainWorld>,
    gpu_images: Res<RenderAssets<GpuImage>>,
) {
    main_world.resource_mut::<ReadyEffectImages>().0 =
        gpu_images.iter().map(|(id, _)| id).collect();
}

pub(crate) fn images_ready(
    images: &[Handle<Image>],
    server: &AssetServer,
    ready: &ReadyEffectImages,
) -> bool {
    images.iter().all(|h| {
        server.get_load_state(h.id()).is_none_or(|s| s.is_loaded()) && ready.0.contains(&h.id())
    })
}

fn images_failed(images: &[Handle<Image>], server: &AssetServer) -> bool {
    images
        .iter()
        .any(|h| matches!(server.get_load_state(h.id()), Some(LoadState::Failed(_))))
}

/// Retained sprite handles (`smoke` / fallback). Seek despawns jets; this map
/// keeps textures resident so `slot_image` does not call `AssetServer::load`.
#[derive(Resource, Default)]
struct FileImageAssets {
    /// Keyed by the logical `db:` path so resolve + load run only on first miss.
    handles: HashMap<String, Handle<Image>>,
}

impl FileImageAssets {
    fn get_or_load(
        &mut self,
        db_path: &str,
        asset_server: &AssetServer,
        connection_addr: Option<&impeller_bevy::DbEndpoint>,
        local_root: Option<&std::path::Path>,
    ) -> Handle<Image> {
        if let Some(handle) = self.handles.get(db_path) {
            return handle.clone();
        }
        let resolved = resolve_db_asset_url_prefer_local(db_path, connection_addr, local_root);
        let handle = asset_server.load::<Image>(resolved);
        self.handles.insert(db_path.to_string(), handle.clone());
        handle
    }
}

/// One-shot flag: a playhead seek should despawn jets so Hanabi drops GPU particles.
#[derive(Resource, Default)]
struct SeekParticleReset(bool);

#[derive(Component)]
struct KdlThrusterRig {
    jets: Vec<Entity>,
    /// The thruster configs this rig was built from. A schematic live-reload
    /// that changes them tears the rig down so it is rebuilt from the new
    /// configs (stale emitter positions were invisible otherwise).
    configs: Vec<Thruster>,
}

/// Back-reference from a jet entity to the `object_3d` it belongs to. Jets are
/// parented under that object (`ChildOf`) so they inherit its `GridCell` /
/// floating-origin pose; this handle is what lets orphaned jets be swept when
/// their object despawns.
#[derive(Component)]
struct KdlThrusterJetOf(Entity);

/// Light child of a jet entity (KDL `thruster { light ... }`). Luminous power
/// follows the jet's live intensity; the local transform holds the authored
/// down-exhaust offset (and, for spots, the -Z -> -Y exhaust aim).
#[derive(Component)]
struct KdlThrusterLight {
    /// Peak luminous power (lumens) at intensity = 1.
    peak_lm: f32,
}

/// Jet re-homed onto a world-fixed anchor because its `.effect` declares the
/// anchored-trail properties. The jet rides the anchor with an identity
/// transform; `sync_kdl_thruster_transforms` writes the nozzle pose into the
/// effect properties instead of moving the jet.
#[derive(Component)]
struct TrailAnchoredJet {
    anchor: Entity,
}

/// World-fixed anchor entity of an anchored-trail jet (back-reference for
/// cleanup when the jet despawns).
#[derive(Component)]
struct KdlTrailAnchorOf(Entity);

#[derive(Component)]
struct KdlThrusterJet {
    body_offset: Vec3,
    fixed_exhaust: Vec3,
    vector_intensity: bool,
    body_frame: bool,
    frame: Option<GeoFrame>,
    intensity: Option<CompiledExpr>,
    scale: f32,
    /// `Some(rate)`: spawn `intensity × rate`/s (presets always; file effects
    /// when the KDL sets `emission_rate` as an override).
    /// `None`: scale the rate authored inside the `.effect` file
    /// (`authored_settings`) by `intensity`.
    base_rate: Option<f32>,
    /// `.effect` file handle awaiting load; `ParticleEffect` + `EffectMaterial`
    /// are inserted together once the asset is ready, then this is cleared.
    pending_effect: Option<Handle<EffectAsset>>,
    /// Spawner settings authored in the loaded `.effect` (file effects only).
    authored_settings: Option<SpawnerSettings>,
    /// The loaded `.effect` declares the `intensity` throttle property.
    has_intensity_property: bool,
    /// Present only on the synchronized thermal-mask twin.
    thermal_profile: Option<ThrusterThermal>,
    cutoff: f32,
}

/// Marker for particle instances that render apparent temperature into the
/// sensor-camera mask rather than visible color into the scene.
#[derive(Component)]
struct ThermalThrusterParticle;

struct KdlThrusterEval {
    exhaust: Vec3,
    intensity: f32,
}

pub struct ThrusterParticlesPlugin;

impl Plugin for ThrusterParticlesPlugin {
    fn build(&self, app: &mut App) {
        #[cfg(target_arch = "wasm32")]
        if !crate::wasm_webgpu_adapter_available() {
            return;
        }
        init_ready_effect_images(app);
        app.add_plugins(HanabiPlugin)
            .init_resource::<EffectPlayheadClock>()
            .init_resource::<FileEffectAssets>()
            .init_resource::<ThermalEffectAssets>()
            .init_resource::<FileImageAssets>()
            .init_resource::<SeekParticleReset>()
            .init_resource::<ThrusterRigDiscovery>()
            .init_resource::<ThrusterParticleDiagnostics>()
            .add_systems(Startup, setup_thruster_effects)
            // Drive hanabi's EffectSimulation clock from the Impeller playhead
            // before TimeSystems advances it from Virtual.
            .add_systems(
                First,
                (
                    sync_effect_simulation_clock,
                    reset_thruster_particles_on_seek,
                )
                    .chain()
                    .before(bevy::time::TimeSystems),
            )
            .add_systems(
                PostUpdate,
                (
                    refresh_kdl_thrusters,
                    sweep_trail_anchors,
                    ensure_kdl_thrusters,
                    bind_file_effect_assets,
                    sync_kdl_thruster_transforms,
                    sync_kdl_thruster_particles,
                    update_thruster_particle_diagnostics,
                )
                    .chain()
                    .after(TransformSystems::Propagate),
            );
    }
}

/// Tracks the last Impeller playhead sample so we can derive sim-time Δt and
/// detect playhead seeks (which reset thruster GPU instances).
#[derive(Resource, Default)]
struct EffectPlayheadClock {
    last_playhead_us: Option<i64>,
    last_wall: Option<Instant>,
    last_seek_wall: Option<Instant>,
}

/// Max sim-time advance applied to particles in one render frame (avoids
/// spawn bursts / capacity clamps at high playback speeds).
const MAX_EFFECT_DT_S: f64 = 0.25;

/// Playhead jump (seconds) that counts as a timeline scrub in either direction.
const SEEK_SIM_DT_S: f64 = 5.0;
/// Wall-time gap between jet despawns so a dragged slider cannot rebuild every frame.
const SEEK_DEBOUNCE_S: f64 = 0.5;

/// True when the playhead jumped by more than [`SEEK_SIM_DT_S`] and the user
/// is not in follow-latest (live-tail snaps are not scrubs).
fn is_playhead_seek(sim_dt: f64, following_latest: bool) -> bool {
    !following_latest && sim_dt.abs() > SEEK_SIM_DT_S
}

/// Sync `Time<EffectSimulation>` to the editor playhead: pause when the
/// timeline is paused or the playhead stalls; set `relative_speed` so particle
/// integration tracks sim time; on a seek, despawn jets so Hanabi frees the
/// GPU slab (no reverse integration; caches keep assets resident).
fn sync_effect_simulation_clock(
    mut effect_time: ResMut<Time<EffectSimulation>>,
    current: Res<CurrentTimestamp>,
    paused: Res<Paused>,
    latest_follow: Res<LatestFollow>,
    mut clock: ResMut<EffectPlayheadClock>,
    mut seek_reset: ResMut<SeekParticleReset>,
) {
    let now = Instant::now();
    let playhead = current.0.0;
    let (Some(last_ph), Some(last_wall)) = (clock.last_playhead_us, clock.last_wall) else {
        clock.last_playhead_us = Some(playhead);
        clock.last_wall = Some(now);
        effect_time.pause();
        return;
    };

    let wall_dt = now
        .saturating_duration_since(last_wall)
        .as_secs_f64()
        .max(1e-6);
    let sim_dt = (playhead - last_ph) as f64 * 1e-6;

    if is_playhead_seek(sim_dt, latest_follow.0) {
        let cooled_down = clock
            .last_seek_wall
            .is_none_or(|t| now.saturating_duration_since(t).as_secs_f64() >= SEEK_DEBOUNCE_S);
        if cooled_down {
            seek_reset.0 = true;
            clock.last_seek_wall = Some(now);
        }
        effect_time.pause();
        clock.last_playhead_us = Some(playhead);
        clock.last_wall = Some(now);
        return;
    }

    if paused.0 || sim_dt <= 1e-9 {
        effect_time.pause();
    } else {
        effect_time.unpause();
        let speed = (sim_dt / wall_dt).clamp(0.0, 64.0);
        let max_speed = MAX_EFFECT_DT_S / wall_dt;
        effect_time.set_relative_speed_f64(speed.min(max_speed));
    }

    clock.last_playhead_us = Some(playhead);
    clock.last_wall = Some(now);
}

/// Despawn jet entities so Hanabi drops the GPU particle slab (no public
/// clear API; the cache is keyed by entity). `ensure_kdl_thrusters` rebuilds
/// from `FileEffectAssets` / `FileImageAssets`.
fn reset_thruster_particles_on_seek(
    mut pending: ResMut<SeekParticleReset>,
    mut commands: Commands,
    rigs: Query<(Entity, &KdlThrusterRig)>,
) {
    if !std::mem::take(&mut pending.0) {
        return;
    }
    for (object, rig) in &rigs {
        for &jet in &rig.jets {
            commands.entity(jet).despawn();
        }
        commands.entity(object).remove::<KdlThrusterRig>();
    }
}

fn setup_thruster_effects(
    mut commands: Commands,
    mut effects: ResMut<Assets<EffectAsset>>,
    mut images: ResMut<Assets<Image>>,
) {
    let plume = effects.add(build_dps_exhaust());
    let cold_gas = effects.add(build_rcs_jet());
    let mask = images.add(build_soft_particle_image());
    commands.insert_resource(ThrusterEffectAssets {
        plume,
        cold_gas,
        mask,
    });
}

/// Single-channel radial falloff (opacity 1 at center, 0 at the rim), sampled
/// via `ImageSampleMapping::ModulateOpacityFromR` so square billboard quads
/// render as soft round puffs even when zoomed in.
fn build_soft_particle_image() -> Image {
    const SIZE: u32 = 64;
    let mut data = vec![0u8; (SIZE * SIZE) as usize];
    let center = (SIZE as f32 - 1.0) * 0.5;
    for y in 0..SIZE {
        for x in 0..SIZE {
            let dx = (x as f32 - center) / center;
            let dy = (y as f32 - center) / center;
            let dist = (dx * dx + dy * dy).sqrt().clamp(0.0, 1.0);
            let falloff = (1.0 - dist) * (1.0 - dist);
            data[(y * SIZE + x) as usize] = (falloff * 255.0) as u8;
        }
    }
    Image::new(
        Extent3d {
            width: SIZE,
            height: SIZE,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::R8Unorm,
        RenderAssetUsages::RENDER_WORLD,
    )
}

fn encode_thermal_temperature(temperature_c: f32) -> f32 {
    ((temperature_c - ThrusterThermal::MIN_TEMPERATURE_C)
        / (ThrusterThermal::MAX_TEMPERATURE_C - ThrusterThermal::MIN_TEMPERATURE_C))
        .clamp(0.0, 1.0)
}

/// Clone a visual effect and replace RGB over particle age with the thermal
/// mask contract. Red stores normalized temperature multiplied by emissivity,
/// green stores emissivity, and alpha remains the source effect's coverage.
/// Normal alpha blending therefore accumulates an emissivity-weighted
/// temperature numerator without losing the visual sprite's fractional
/// coverage.
fn build_thermal_effect(source: &EffectAsset, profile: ThrusterThermal) -> EffectAsset {
    let mut gradient = Gradient::<Vec4>::new();
    gradient.add_key(
        0.0,
        Vec4::new(
            encode_thermal_temperature(profile.temperature_c) * profile.emissivity,
            profile.emissivity,
            0.0,
            1.0,
        ),
    );
    gradient.add_key(
        1.0,
        Vec4::new(
            encode_thermal_temperature(profile.end_temperature_c) * profile.emissivity,
            profile.emissivity,
            0.0,
            1.0,
        ),
    );

    let mut thermal = source.clone();
    thermal.name = format!("{}_thermal", source.name);
    thermal
        .with_alpha_mode(AlphaMode::Blend)
        .render(ColorOverLifetimeModifier {
            gradient,
            blend: ColorBlendMode::Overwrite,
            // Preserve authored alpha, including texture-driven smoke
            // coverage, while replacing visible RGB with mask semantics.
            mask: ColorBlendMask::RGB,
        })
}

fn thermal_effect_handle(
    source: &Handle<EffectAsset>,
    profile: ThrusterThermal,
    effects: &mut Assets<EffectAsset>,
    cache: &mut ThermalEffectAssets,
) -> Option<Handle<EffectAsset>> {
    let key = ThermalEffectKey::new(source.id(), profile);
    if let Some(handle) = cache.handles.get(&key) {
        return Some(handle.clone());
    }
    let source_asset = effects.get(source)?.clone();
    let handle = effects.add(build_thermal_effect(&source_asset, profile));
    cache.handles.insert(key, handle.clone());
    Some(handle)
}

fn build_dps_exhaust() -> EffectAsset {
    let mut module = Module::default();
    let init_pos = SetPositionCone3dModifier {
        height: module.lit(0.18),
        base_radius: module.lit(0.08),
        top_radius: module.lit(0.22),
        dimension: ShapeDimension::Volume,
    };
    let init_vel =
        SetAttributeModifier::new(Attribute::VELOCITY, module.lit(DPS_EXHAUST_BODY * 11.0));
    let lifetime = SetAttributeModifier::new(Attribute::LIFETIME, module.lit(1.05));
    let size = SetAttributeModifier::new(Attribute::SIZE3, module.lit(Vec3::new(0.55, 0.24, 0.24)));
    let drag = LinearDragModifier::new(module.lit(1.6));

    let mut color = Gradient::<Vec4>::new();
    color.add_key(0.0, Vec4::new(1.0, 0.96, 0.86, 0.38));
    color.add_key(0.1, Vec4::new(1.0, 0.82, 0.46, 0.3));
    color.add_key(0.35, Vec4::new(0.82, 0.58, 0.34, 0.17));
    color.add_key(0.7, Vec4::new(0.46, 0.38, 0.3, 0.06));
    color.add_key(1.0, Vec4::ZERO);

    let mut size_over_life = Gradient::<Vec3>::new();
    size_over_life.add_key(0.0, Vec3::new(0.55, 0.24, 0.24));
    size_over_life.add_key(0.15, Vec3::new(1.05, 0.46, 0.46));
    size_over_life.add_key(0.45, Vec3::new(1.45, 0.62, 0.62));
    size_over_life.add_key(0.75, Vec3::new(1.18, 0.52, 0.52));
    size_over_life.add_key(1.0, Vec3::new(0.42, 0.2, 0.2));

    module.add_texture_slot("mask", SlotDimension::D2);

    EffectAsset::new(16384, SpawnerSettings::rate(220.0.into()), module)
        .with_name("dps_exhaust")
        .with_simulation_space(SimulationSpace::Local)
        .with_alpha_mode(AlphaMode::Blend)
        .init(init_pos)
        .init(init_vel)
        .init(lifetime)
        .init(size)
        .update(drag)
        .render(OrientModifier::new(OrientMode::AlongVelocity))
        // Soft round mask so the quads are not visible flat squares up close.
        .render(ParticleTextureModifier {
            texture_slot: 0,
            sample_mapping: ImageSampleMapping::ModulateOpacityFromR,
        })
        .render(SizeOverLifetimeModifier {
            gradient: size_over_life,
            screen_space_size: false,
        })
        .render(ColorOverLifetimeModifier {
            gradient: color,
            blend: ColorBlendMode::Overwrite,
            mask: ColorBlendMask::RGBA,
        })
}

fn build_rcs_jet() -> EffectAsset {
    let mut module = Module::default();

    // Miniature DPS-style plume: anchored at the nozzle mouth, expanding back
    // into the emitter volume while velocity carries particles outward.
    let init_pos = SetPositionCone3dModifier {
        height: module.lit(0.08),
        base_radius: module.lit(0.02),
        top_radius: module.lit(0.04),
        dimension: ShapeDimension::Volume,
    };

    // Tighter, faster cone (center farther behind the nozzle = smaller
    // divergence) so the jet reads as a punchy collimated gas thruster that
    // shoots out, not a slow diffuse vent puff.
    let init_vel = SetVelocitySphereModifier {
        center: module.lit(Vec3::new(0.0, 0.42, 0.0)),
        speed: module.lit(11.0),
    };

    // Slightly longer reach with low drag so particles keep momentum and the
    // stream stays continuous instead of popping out in discrete puffs.
    let lifetime = SetAttributeModifier::new(Attribute::LIFETIME, module.lit(0.5));
    let size = SetAttributeModifier::new(Attribute::SIZE3, module.lit(Vec3::splat(0.09)));
    let drag = LinearDragModifier::new(module.lit(1.2));

    // Blue-white cold gas. Alpha-blended (not additive) and slightly toned down
    // so a dense puff stays readable instead of blooming into a dazzling glow.
    let mut gradient = Gradient::<Vec4>::new();
    gradient.add_key(0.0, Vec4::new(0.85, 0.95, 1.2, 0.6));
    gradient.add_key(0.1, Vec4::new(0.58, 0.78, 1.1, 0.5));
    gradient.add_key(0.35, Vec4::new(0.34, 0.56, 0.95, 0.34));
    gradient.add_key(0.7, Vec4::new(0.18, 0.34, 0.72, 0.16));
    gradient.add_key(1.0, Vec4::ZERO);

    // Round puffs that grow modestly downstream: a tight jet near the nozzle
    // widening slightly, kept dense by the emission rate rather than by size.
    let mut size_over_life = Gradient::<Vec3>::new();
    size_over_life.add_key(0.0, Vec3::splat(0.07));
    size_over_life.add_key(0.15, Vec3::splat(0.16));
    size_over_life.add_key(0.45, Vec3::splat(0.22));
    size_over_life.add_key(0.75, Vec3::splat(0.17));
    size_over_life.add_key(1.0, Vec3::splat(0.07));

    module.add_texture_slot("mask", SlotDimension::D2);

    EffectAsset::new(16384, SpawnerSettings::rate(1100.0.into()), module)
        .with_name("rcs_jet")
        .with_simulation_space(SimulationSpace::Local)
        .with_alpha_mode(AlphaMode::Blend)
        .init(init_pos)
        .init(init_vel)
        .init(lifetime)
        .init(size)
        .update(drag)
        // Camera-facing billboards keep the jet volumetric from any angle.
        .render(OrientModifier::new(OrientMode::FaceCameraPosition))
        // Soft round mask so the quads are not visible flat squares up close.
        .render(ParticleTextureModifier {
            texture_slot: 0,
            sample_mapping: ImageSampleMapping::ModulateOpacityFromR,
        })
        .render(SizeOverLifetimeModifier {
            gradient: size_over_life,
            screen_space_size: false,
        })
        .render(ColorOverLifetimeModifier {
            gradient,
            blend: ColorBlendMode::Overwrite,
            mask: ColorBlendMask::RGBA,
        })
}

/// Tears down thruster rigs that no longer match their schematic data and
/// sweeps jets orphaned by their object despawning.
///
/// Both happen during schematic live-reload: a full reload despawns every
/// `object_3d` (leaking the free-standing jet entities, which would keep
/// emitting at their last world transform), and in-place edits change
/// `Object3DState.data.thrusters` under an existing rig (which would keep
/// stale emitter positions/rates until restart). After teardown,
/// `ensure_kdl_thrusters` rebuilds from the current configs.
fn refresh_kdl_thrusters(
    mut commands: Commands,
    rigs: Query<(Entity, &KdlThrusterRig, &Object3DState)>,
    jets: Query<(Entity, &KdlThrusterJetOf)>,
    objects: Query<(), With<Object3DState>>,
) {
    for (object, rig, state) in &rigs {
        if rig.configs != state.data.thrusters {
            for &jet in &rig.jets {
                commands.entity(jet).despawn();
            }
            commands.entity(object).remove::<KdlThrusterRig>();
        }
    }
    for (jet, owner) in &jets {
        if objects.get(owner.0).is_err() {
            commands.entity(jet).despawn();
        }
    }
}

/// Sweeps trail anchors whose jet has despawned (rig teardown, live reload).
/// Runs separately from `refresh_kdl_thrusters` so the jet despawn commands
/// from the previous frame have applied.
fn sweep_trail_anchors(
    mut commands: Commands,
    anchors: Query<(Entity, &KdlTrailAnchorOf)>,
    jets: Query<(), With<KdlThrusterJet>>,
) {
    for (anchor, of) in &anchors {
        if jets.get(of.0).is_err() {
            commands.entity(anchor).despawn();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn ensure_kdl_thrusters(
    mut commands: Commands,
    objects: Query<(Entity, &Object3DState), Without<KdlThrusterRig>>,
    assets: Res<ThrusterEffectAssets>,
    mut file_effects: ResMut<FileEffectAssets>,
    mut thermal_effects: ResMut<ThermalEffectAssets>,
    mut effect_assets: ResMut<Assets<EffectAsset>>,
    asset_server: Res<AssetServer>,
    connection_addr: Option<Res<ConnectionAddr>>,
    initial_kdl: Option<Res<InitialKdlPath>>,
    eql: Res<EqlContext>,
) {
    let connection_addr = connection_addr.as_ref().map(|addr| addr.endpoint().clone());
    let local_root = local_assets_root(initial_kdl.as_deref());
    for (object, state) in &objects {
        if state.data.thrusters.is_empty() {
            continue;
        }

        let mut jets = Vec::with_capacity(state.data.thrusters.len());
        for (idx, config) in state.data.thrusters.iter().enumerate() {
            // One jet entity per effect layer, all sharing the emitter config
            // (position/direction/intensity). Layers exist so a single KDL
            // node can stack e.g. a camera-facing volume halo over a
            // velocity-stretched core instead of declaring duplicate emitters.
            for (layer_idx, effect) in config.effect_layers().enumerate() {
                let intensity = eql
                    .0
                    .parse_str(&config.intensity)
                    .map_err(crate::object_3d::CompileError::Parse)
                    .and_then(compile_eql_expr)
                    .inspect_err(|err| {
                        if layer_idx == 0 {
                            warn!(
                                "unable to compile thruster intensity '{}' on {}: {err}",
                                config.intensity, state.data.eql
                            );
                        }
                    })
                    .ok();
                let mut jet = KdlThrusterJet::from_config(config, state.data.frame, intensity);
                jet.base_rate = layer_base_rate(config, layer_idx);
                let effect_is_file = Thruster::effect_path_is_file(effect);
                let source_effect = if effect_is_file {
                    // Resolved like GLBs: `db:` keys hit the DB Asset Server;
                    // bare paths fall back to the Bevy asset root (offline
                    // --kdl dev). Retained in FileEffectAssets so seek/schematic
                    // rebuilds clone the same strong handle instead of unloading.
                    let url = resolve_db_asset_url_prefer_local(
                        effect,
                        connection_addr.as_ref(),
                        local_root.as_deref(),
                    );
                    file_effects.get_or_load(url, &asset_server)
                } else {
                    assets.by_name(effect)
                };
                if effect_is_file {
                    jet.pending_effect = Some(source_effect.clone());
                }
                let base_name = config
                    .name
                    .clone()
                    .unwrap_or_else(|| format!("thruster_{idx}"));
                let name = if layer_idx == 0 {
                    base_name.clone()
                } else {
                    format!("{base_name}_layer{layer_idx}")
                };
                let mut entity = commands.spawn((
                    jet,
                    KdlThrusterJetOf(object),
                    ChildOf(object),
                    Transform::default(),
                    GlobalTransform::default(),
                    Visibility::Hidden,
                    // Explicit layer (not inherited): particles must stay on the
                    // thruster layer even though the parent mesh is on layer 0.
                    RenderLayers::layer(THRUSTER_PARTICLES_RENDER_LAYER),
                    Name::new(name),
                ));
                if !effect_is_file {
                    // Presets are ready immediately; file effects get their
                    // ParticleEffect + EffectMaterial in bind_file_effect_assets.
                    entity.insert((
                        ParticleEffect::new(source_effect.clone()),
                        EffectMaterial {
                            images: vec![assets.mask.clone()],
                        },
                    ));
                }
                let jet_entity = entity.id();
                // The light belongs to the nozzle, not to each layer.
                if layer_idx == 0
                    && let Some(light) = &config.light
                {
                    spawn_thruster_light(&mut commands, jet_entity, light);
                }
                jets.push(jet_entity);

                let Some(profile) = config.thermal else {
                    continue;
                };
                if let Err(error) = profile.validate() {
                    warn!(
                        "invalid thermal profile on thruster '{}': {error}",
                        config.name.as_deref().unwrap_or("unnamed")
                    );
                    continue;
                }

                // The twin deliberately recompiles the same EQL expression:
                // CompiledExpr owns a closure and is not Clone, while the two
                // GPU simulations need independent ECS instances.
                let thermal_intensity = eql
                    .0
                    .parse_str(&config.intensity)
                    .map_err(crate::object_3d::CompileError::Parse)
                    .and_then(compile_eql_expr)
                    .ok();
                let mut thermal_jet =
                    KdlThrusterJet::from_config(config, state.data.frame, thermal_intensity);
                thermal_jet.base_rate = layer_base_rate(config, layer_idx);
                thermal_jet.thermal_profile = Some(profile);
                if effect_is_file {
                    thermal_jet.pending_effect = Some(source_effect.clone());
                }
                let thermal_name = if layer_idx == 0 {
                    format!("{base_name}_thermal")
                } else {
                    format!("{base_name}_layer{layer_idx}_thermal")
                };
                let mut thermal_entity = commands.spawn((
                    thermal_jet,
                    ThermalThrusterParticle,
                    KdlThrusterJetOf(object),
                    ChildOf(object),
                    Transform::default(),
                    GlobalTransform::default(),
                    Visibility::Hidden,
                    RenderLayers::layer(THERMAL_MASK_RENDER_LAYER),
                    Name::new(thermal_name),
                ));
                if !effect_is_file {
                    if let Some(thermal_handle) = thermal_effect_handle(
                        &source_effect,
                        profile,
                        &mut effect_assets,
                        &mut thermal_effects,
                    ) {
                        thermal_entity.insert((
                            ParticleEffect::new(thermal_handle),
                            EffectMaterial {
                                images: vec![assets.mask.clone()],
                            },
                        ));
                    } else {
                        warn!(
                            "built-in thruster effect '{}' was unavailable for thermal cloning",
                            effect
                        );
                    }
                }
                jets.push(thermal_entity.id());
            }
        }

        commands.entity(object).insert(KdlThrusterRig {
            jets,
            configs: state.data.thrusters.clone(),
        });
    }
}

/// Spawns the Bevy light child for a thruster (KDL `light` node): a point
/// light, or a spot aimed down the exhaust when `spot_angle` is set (Bevy
/// spots shine along local -Z; the jet's exhaust is local -Y). Starts at zero
/// intensity; `sync_kdl_thruster_particles` drives it with the live signal.
fn spawn_thruster_light(commands: &mut Commands, jet: Entity, light: &impeller_wkt::ThrusterLight) {
    let color = Color::srgb(light.color.0, light.color.1, light.color.2);
    let transform = Transform {
        translation: Vec3::new(0.0, -light.offset, 0.0),
        rotation: Quat::from_rotation_arc(Vec3::NEG_Z, Vec3::NEG_Y),
        scale: Vec3::ONE,
    };
    let mut entity = commands.spawn((
        KdlThrusterLight {
            peak_lm: light.intensity.max(0.0),
        },
        transform,
        GlobalTransform::default(),
        Visibility::default(),
        ChildOf(jet),
        Name::new("thruster_light"),
    ));
    match light.spot_angle {
        Some(angle) => {
            entity.insert(SpotLight {
                color,
                intensity: 0.0,
                range: light.range,
                shadow_maps_enabled: light.shadows,
                outer_angle: (angle.to_radians() * 0.5).clamp(0.0, std::f32::consts::FRAC_PI_2),
                inner_angle: 0.0,
                ..Default::default()
            });
        }
        None => {
            entity.insert(PointLight {
                color,
                intensity: 0.0,
                range: light.range,
                shadow_maps_enabled: light.shadows,
                ..Default::default()
            });
        }
    }
}

/// Sprite for a `.effect` texture slot, by name convention (shared with
/// pyrotechnique): `mask` uses the built-in procedural soft circle, `smoke`
/// the shared smoke sprite from the DB, anything else the DB soft circle.
fn slot_image(
    slot: &str,
    assets: &ThrusterEffectAssets,
    file_images: &mut FileImageAssets,
    asset_server: &AssetServer,
    connection_addr: Option<&impeller_bevy::DbEndpoint>,
    local_root: Option<&std::path::Path>,
) -> Handle<Image> {
    match slot {
        "mask" => assets.mask.clone(),
        "smoke" => file_images.get_or_load(
            "db:textures/smoke_puff.png",
            asset_server,
            connection_addr,
            local_root,
        ),
        _ => file_images.get_or_load(
            "db:textures/soft_circle.png",
            asset_server,
            connection_addr,
            local_root,
        ),
    }
}

/// True when a loaded `.effect` declares the anchored-trail properties.
fn is_anchored_trail(asset: &EffectAsset) -> bool {
    asset
        .properties()
        .iter()
        .any(|p| p.name() == SPAWN_ORIGIN_PROPERTY)
}

/// "Up" in a geo frame's own coordinates, for orienting trail anchors so the
/// effect's authored +Y (buoyancy, kill planes) points away from the ground.
fn frame_up(frame: GeoFrame, position_in_frame: DVec3) -> DVec3 {
    match frame {
        GeoFrame::ENU => DVec3::Z,
        GeoFrame::NED => DVec3::NEG_Z,
        // Geocentric up: within 0.2 deg of geodetic up, invisible at trail scale.
        GeoFrame::ECEF => position_in_frame.try_normalize().unwrap_or(DVec3::Z),
    }
}

/// Spawns the world-fixed anchor for an anchored-trail jet: a regular
/// high-precision world entity (GeoPosition + grid cell) frozen at the owning
/// object's telemetry pose, oriented so anchor-local +Y is up.
///
/// Caller must pass a pose that has already been set from telemetry
/// (`WorldPosReceived`); default/missing `(0,0,0)` would pin ECEF trails at
/// Earth's center for the whole flight.
fn trail_anchor_pose(frame: Option<GeoFrame>, world_pos: &WorldPos) -> (GeoPosition, GeoRotation) {
    let frame = frame.unwrap_or_default();
    let position = world_pos.pos();
    let up = frame_up(frame, position);
    let rotation = DQuat::from_rotation_arc(DVec3::Y, up);
    (
        GeoPosition(frame, position),
        GeoRotation::absolute(frame, rotation),
    )
}

fn spawn_trail_anchor(
    commands: &mut Commands,
    jet_entity: Entity,
    frame: Option<GeoFrame>,
    world_pos: &WorldPos,
) -> Entity {
    let (geo_pos, geo_rot) = trail_anchor_pose(frame, world_pos);
    commands
        .spawn((
            KdlTrailAnchorOf(jet_entity),
            Name::new("thruster_trail_anchor"),
            Transform::default(),
            GlobalTransform::default(),
            Visibility::default(),
            // The `GridCell` add hook parents this under the big_space root.
            crate::spatial::GridCell::default(),
            geo_pos,
            geo_rot,
        ))
        .id()
}

/// Completes file-effect jets whose `.effect` asset has finished loading:
/// captures the authored spawner settings and inserts `ParticleEffect` +
/// `EffectMaterial` in one command so hanabi compiles the effect with its
/// texture slots already bound. Effects declaring the anchored-trail
/// properties are additionally re-homed from the vehicle onto a world-fixed
/// anchor entity — but only once the owner has a telemetry `WorldPos`
/// (`WorldPosReceived`), so the freeze does not capture the spawn default
/// at ECEF origin.
#[allow(clippy::too_many_arguments)]
fn bind_file_effect_assets(
    mut commands: Commands,
    ready_images: Res<ReadyEffectImages>,
    mut jets: Query<(Entity, &mut KdlThrusterJet, &KdlThrusterJetOf)>,
    objects: Query<&WorldPos, (With<Object3DState>, With<WorldPosReceived>)>,
    mut effects: ResMut<Assets<EffectAsset>>,
    mut thermal_effects: ResMut<ThermalEffectAssets>,
    assets: Res<ThrusterEffectAssets>,
    mut file_images: ResMut<FileImageAssets>,
    asset_server: Res<AssetServer>,
    connection_addr: Option<Res<ConnectionAddr>>,
    initial_kdl: Option<Res<InitialKdlPath>>,
) {
    let connection_addr = connection_addr.as_ref().map(|addr| addr.endpoint().clone());
    let local_root = local_assets_root(initial_kdl.as_deref());
    for (entity, mut jet, owner) in &mut jets {
        let Some(handle) = jet.pending_effect.clone() else {
            continue;
        };
        let Some(asset) = effects.get(&handle) else {
            continue;
        };
        let anchored = is_anchored_trail(asset);
        // Anchored trails freeze a world pose at bind time. Object3D spawns
        // with `WorldPos::default()` (zero); binding before the first
        // telemetry sample would pin ECEF trails at Earth's center forever.
        let owner_pose = if anchored {
            let Some(pose) = objects.get(owner.0).ok() else {
                continue;
            };
            Some(pose)
        } else {
            None
        };
        jet.authored_settings = Some(asset.spawner);
        let images: Vec<Handle<Image>> = asset
            .texture_layout()
            .layout
            .iter()
            .map(|slot| {
                slot_image(
                    &slot.name,
                    &assets,
                    &mut file_images,
                    &asset_server,
                    connection_addr.as_ref(),
                    local_root.as_deref(),
                )
            })
            .collect();
        if images_failed(&images, &asset_server) {
            warn!(
                "hanabi effect textures failed to load; skipping bind for {}",
                handle.path().map(|p| p.to_string()).unwrap_or_default()
            );
            jet.pending_effect = None;
            continue;
        }
        if !images_ready(&images, &asset_server, &ready_images) {
            continue;
        }
        jet.has_intensity_property = asset
            .properties()
            .iter()
            .any(|p| p.name() == INTENSITY_PROPERTY);
        let bound_handle = if let Some(profile) = jet.thermal_profile {
            let Some(thermal_handle) =
                thermal_effect_handle(&handle, profile, &mut effects, &mut thermal_effects)
            else {
                warn!(
                    "loaded thruster effect was unavailable for thermal cloning: {}",
                    handle.path().map(|p| p.to_string()).unwrap_or_default()
                );
                continue;
            };
            thermal_handle
        } else {
            handle.clone()
        };
        if let Some(world_pos) = owner_pose {
            let anchor = spawn_trail_anchor(&mut commands, entity, jet.frame, world_pos);
            commands.entity(entity).insert((
                TrailAnchoredJet { anchor },
                EffectProperties::default(),
                // The trail spans kilometers away from the anchor entity;
                // entity-AABB culling would freeze/hide it whenever the anchor
                // leaves the frustum.
                NoFrustumCulling,
                ChildOf(anchor),
                Transform::IDENTITY,
            ));
        } else if jet.has_intensity_property {
            commands.entity(entity).insert(EffectProperties::default());
        }
        let mut entity = commands.entity(entity);
        if images.is_empty() {
            entity.insert(ParticleEffect::new(bound_handle));
        } else {
            entity.insert((ParticleEffect::new(bound_handle), EffectMaterial { images }));
        }
        jet.pending_effect = None;
    }
}

impl KdlThrusterJet {
    fn from_config(
        config: &Thruster,
        frame: Option<GeoFrame>,
        intensity: Option<CompiledExpr>,
    ) -> Self {
        let position = Vec3::new(config.position.0, config.position.1, config.position.2);
        let vector_intensity = config.vector_intensity();
        let fixed_exhaust = config
            .direction
            .map(|direction| {
                let exhaust = Vec3::new(direction.0, direction.1, direction.2).normalize_or_zero();
                if exhaust == Vec3::ZERO {
                    DPS_EXHAUST_BODY
                } else {
                    exhaust
                }
            })
            .unwrap_or(DPS_EXHAUST_BODY);
        let base_rate = layer_base_rate(config, 0);
        Self {
            body_offset: position,
            fixed_exhaust,
            vector_intensity,
            body_frame: config.body_frame,
            frame,
            intensity,
            scale: config.scale.max(0.0),
            base_rate,
            pending_effect: None,
            authored_settings: None,
            has_intensity_property: false,
            thermal_profile: None,
            cutoff: config.cutoff.max(0.0),
        }
    }
}

/// Spawner base rate for one effect layer of a thruster.
///
/// Presets always have a fixed base rate (KDL value or the default). File
/// effects use the rate authored in the `.effect` unless the KDL sets an
/// explicit `emission_rate` override — and that override applies to the
/// **primary layer only**: stacked layers (e.g. the volume halo) are tuned
/// against their own authored rates.
fn layer_base_rate(config: &Thruster, layer_idx: usize) -> Option<f32> {
    let effect = if layer_idx == 0 {
        config.effect.as_str()
    } else {
        config
            .extra_effects
            .get(layer_idx - 1)
            .map(String::as_str)
            .unwrap_or_default()
    };
    if Thruster::effect_path_is_file(effect) {
        if layer_idx == 0 {
            config.emission_rate.map(|rate| rate.max(0.0))
        } else {
            None
        }
    } else {
        let rate = if layer_idx == 0 {
            config
                .emission_rate
                .unwrap_or_else(Thruster::default_emission_rate)
        } else {
            Thruster::default_emission_rate()
        };
        Some(rate.max(0.0))
    }
}

fn body_rotation(world_pos: &WorldPos, frame: Option<GeoFrame>, geo_context: &GeoContext) -> Quat {
    if let Some(frame) = frame {
        GeoRotation::relative(frame, world_pos.att())
            .to_bevy(geo_context)
            .as_quat()
    } else {
        world_pos.bevy_att().as_quat()
    }
}

fn vector_to_bevy(
    vector: Vec3,
    body_frame: bool,
    frame: Option<GeoFrame>,
    body_att: Quat,
    body_transform: Option<&GlobalTransform>,
    geo_context: &GeoContext,
) -> Vec3 {
    if body_frame {
        body_transform
            .map(|transform| transform.compute_transform().rotation * vector)
            .unwrap_or(body_att * vector)
    } else if let Some(frame) = frame {
        (GeoFrame::bevy_R_(&frame, geo_context) * DVec3::from(vector)).as_vec3()
    } else {
        vector
    }
}

fn evaluate_kdl_thruster(
    jet: &KdlThrusterJet,
    world_pos: &WorldPos,
    geo_context: &GeoContext,
    entity_map: &EntityMap,
    component_values: &Query<'_, '_, &'static WktComponentValue>,
    body_transform: Option<&GlobalTransform>,
) -> Option<KdlThrusterEval> {
    let value = jet
        .intensity
        .as_ref()?
        .execute(entity_map, component_values)
        .ok()?;
    let body_att = body_rotation(world_pos, jet.frame, geo_context);

    if jet.vector_intensity {
        let thrust = component_value_tail_to_vec3(&value)?;
        // Body-frame vector intensity is parent-local thrust — same space as
        // scalar `direction=`. Keep exhaust in that frame so sync can aim
        // with `from_rotation_arc` directly; converting through world with a
        // mismatched WorldPos vs GlobalTransform attitude was the Falcon 9
        // Merlin ~90° plume bug.
        let thrust = if jet.body_frame {
            jet.scale * thrust.as_vec3()
        } else {
            jet.scale
                * vector_to_bevy(
                    thrust.as_vec3(),
                    false,
                    jet.frame,
                    body_att,
                    body_transform,
                    geo_context,
                )
        };
        Some(evaluate_vector_thruster(thrust, jet.cutoff))
    } else {
        let intensity = component_value_scalar(&value)?.clamp(0.0, 1.0);
        let exhaust = vector_to_bevy(
            jet.fixed_exhaust,
            jet.body_frame,
            jet.frame,
            body_att,
            body_transform,
            geo_context,
        );
        Some(KdlThrusterEval { exhaust, intensity })
    }
}

fn evaluate_vector_thruster(thrust: Vec3, cutoff: f32) -> KdlThrusterEval {
    let magnitude = thrust.length();
    let intensity = magnitude.clamp(0.0, 1.0);
    if intensity <= cutoff || magnitude * magnitude <= MIN_THRUST_VECTOR_LENGTH_SQUARED {
        return KdlThrusterEval {
            exhaust: Vec3::ZERO,
            intensity: 0.0,
        };
    }
    KdlThrusterEval {
        exhaust: (-thrust).normalize(),
        intensity,
    }
}

/// Rig-object query for the transform sync: `Without<KdlThrusterLight>` keeps
/// it provably disjoint from `LightTransformQuery`'s mutable `GlobalTransform`.
type RigObjectQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static KdlThrusterRig,
        &'static WorldPos,
        &'static GlobalTransform,
    ),
    (Without<KdlThrusterJet>, Without<KdlThrusterLight>),
>;

/// Light children get their `GlobalTransform` written manually, in lockstep
/// with the jets (which bypass transform propagation).
type LightTransformQuery<'w, 's> = Query<
    'w,
    's,
    (&'static Transform, &'static mut GlobalTransform),
    (With<KdlThrusterLight>, Without<KdlThrusterJet>),
>;

/// Anchor transforms are read-only here; disjoint from the jets' mutable
/// `GlobalTransform` access via the marker filters.
type TrailAnchorQuery<'w, 's> = Query<
    'w,
    's,
    &'static GlobalTransform,
    (
        With<KdlTrailAnchorOf>,
        Without<KdlThrusterJet>,
        Without<KdlThrusterLight>,
    ),
>;

/// Jet mutation set for the transform sync (kept as a `type` for clippy).
type JetTransformQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static KdlThrusterJet,
        &'static mut Transform,
        &'static mut GlobalTransform,
        Option<&'static Children>,
        Option<&'static TrailAnchoredJet>,
        Option<&'static mut EffectProperties>,
    ),
>;

fn sync_kdl_thruster_transforms(
    objects: RigObjectQuery,
    mut jets: JetTransformQuery,
    anchors: TrailAnchorQuery,
    mut lights: LightTransformQuery,
    entity_map: Res<EntityMap>,
    component_values: Query<&'static WktComponentValue>,
    geo_context: Res<GeoContext>,
) {
    for (rig, world_pos, object_global_transform) in &objects {
        for &entity in &rig.jets {
            let Ok((jet, mut transform, mut global_transform, children, anchored, properties)) =
                jets.get_mut(entity)
            else {
                continue;
            };
            let body_att = body_rotation(world_pos, jet.frame, &geo_context);
            let Some(eval) = evaluate_kdl_thruster(
                jet,
                world_pos,
                &geo_context,
                &entity_map,
                &component_values,
                Some(object_global_transform),
            ) else {
                continue;
            };
            let exhaust = if eval.exhaust == Vec3::ZERO {
                if jet.vector_intensity {
                    DPS_EXHAUST_BODY
                } else {
                    vector_to_bevy(
                        jet.fixed_exhaust,
                        jet.body_frame,
                        jet.frame,
                        body_att,
                        Some(object_global_transform),
                        &geo_context,
                    )
                }
            } else {
                eval.exhaust
            };
            // Jets are `ChildOf` the object_3d: write LOCAL pose so big_space /
            // GridCell propagation stays consistent with the mesh. Body-frame
            // jets (scalar `direction=` or vector intensity) aim in parent-
            // local space: mesh-relative -Y → authored/exhaust direction.
            // World-space exhaust (non-body-frame) is converted into the
            // parent's frame.
            let parent_rot = object_global_transform.to_scale_rotation_translation().1;
            let local_rotation = if jet.body_frame {
                let local_dir = if jet.vector_intensity {
                    // evaluate_vector_thruster already returns −thrust (body).
                    exhaust.normalize_or_zero()
                } else {
                    jet.fixed_exhaust.normalize_or_zero()
                };
                if local_dir.length_squared() < 1e-12 {
                    Quat::IDENTITY
                } else {
                    Quat::from_rotation_arc(DPS_EXHAUST_BODY, local_dir)
                }
            } else {
                let dir = exhaust.normalize_or_zero();
                if dir.length_squared() < 1e-12 {
                    Quat::IDENTITY
                } else {
                    // World exhaust → parent-local, then align effect -Y.
                    let local_dir = parent_rot.inverse() * dir;
                    Quat::from_rotation_arc(DPS_EXHAUST_BODY, local_dir.normalize_or_zero())
                }
            };
            let nozzle_local = Transform {
                translation: jet.body_offset,
                rotation: local_rotation,
                scale: Vec3::ONE,
            };
            let nozzle_global = *object_global_transform * nozzle_local;

            if let (Some(anchored), Some(mut properties)) = (anchored, properties) {
                // Anchored-trail jet: the jet entity stays put on its anchor
                // (identity transform, normal propagation); the moving nozzle
                // pose flows through the effect properties in anchor-local
                // coordinates. Both globals live in the same render space, so
                // the relative pose is invariant under floating-origin
                // rebases; f32 is exact to ~2 mm at the trail's 20 km reach.
                let Ok(anchor_global) = anchors.get(anchored.anchor) else {
                    continue;
                };
                let relative = anchor_global.affine().inverse() * nozzle_global.affine();
                let origin = Vec3::from(relative.translation);
                let axis = (relative.matrix3 * DPS_EXHAUST_BODY).normalize_or(DPS_EXHAUST_BODY);
                properties.set(SPAWN_ORIGIN_PROPERTY, origin.into());
                properties.set(SPAWN_AXIS_PROPERTY, axis.into());
                continue;
            }

            *transform = nozzle_local;
            // Sync runs after Propagate, so write globals manually (same for
            // light children) or they lag one frame — meters at descent speeds.
            *global_transform = nozzle_global;
            if let Some(children) = children {
                for &child in children {
                    if let Ok((light_local, mut light_global)) = lights.get_mut(child) {
                        *light_global = nozzle_global * *light_local;
                    }
                }
            }
        }
    }
}

/// Jet mutation set for the spawner/visibility sync (kept as a `type` for
/// clippy).
type JetSpawnerQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static KdlThrusterJet,
        &'static mut EffectSpawner,
        &'static mut Visibility,
        Option<&'static Children>,
        Option<&'static mut EffectProperties>,
    ),
>;

fn sync_kdl_thruster_particles(
    rig_objects: Query<(Entity, &KdlThrusterRig, &WorldPos)>,
    object_visibility: Query<(&Visibility, Option<&ChildOf>), Without<KdlThrusterJet>>,
    mut jets: JetSpawnerQuery,
    mut lights: Query<(
        &KdlThrusterLight,
        Option<&mut PointLight>,
        Option<&mut SpotLight>,
    )>,
    entity_map: Res<EntityMap>,
    component_values: Query<&'static WktComponentValue>,
    geo_context: Res<GeoContext>,
) {
    for (owner, rig, world_pos) in &rig_objects {
        // Anchored trails no longer descend from the object, so explicitly
        // apply its visibility to emission, rendering, and light power.
        // Read local visibility along the hierarchy, rather than the previous
        // propagation result: visibility gates may have changed this frame.
        let owner_visible = thruster_owner_visible(owner, &object_visibility);
        for &entity in &rig.jets {
            let Ok((jet, mut spawner, mut visibility, children, properties)) = jets.get_mut(entity)
            else {
                continue;
            };
            let intensity = evaluate_kdl_thruster(
                jet,
                world_pos,
                &geo_context,
                &entity_map,
                &component_values,
                None,
            )
            .map(|eval| eval.intensity)
            .unwrap_or(0.0);
            let intensity = if owner_visible { intensity } else { 0.0 };
            apply_kdl_spawner(&mut spawner, &mut visibility, intensity, jet, owner_visible);
            if jet.has_intensity_property
                && let Some(mut properties) = properties
            {
                properties.set(INTENSITY_PROPERTY, intensity.clamp(0.0, 1.0).into());
            }
            // Light luminous power tracks the same signal (0 below cutoff).
            if let Some(children) = children {
                let lm = if intensity <= jet.cutoff {
                    0.0
                } else {
                    intensity
                };
                for &child in children {
                    let Ok((light, point, spot)) = lights.get_mut(child) else {
                        continue;
                    };
                    if let Some(mut point) = point {
                        point.intensity = light.peak_lm * lm;
                    }
                    if let Some(mut spot) = spot {
                        spot.intensity = light.peak_lm * lm;
                    }
                }
            }
        }
    }
}

type ParticleDiagnosticsQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static KdlThrusterJet,
        Option<&'static ParticleEffect>,
        Option<&'static EffectMaterial>,
        Has<ThermalThrusterParticle>,
    ),
>;

fn update_thruster_particle_diagnostics(
    asset_server: Res<AssetServer>,
    ready_images: Res<ReadyEffectImages>,
    discovery: Res<ThrusterRigDiscovery>,
    headless: Option<Res<crate::sensor_camera::HeadlessMode>>,
    jets: ParticleDiagnosticsQuery,
    mut diagnostics: ResMut<ThrusterParticleDiagnostics>,
) {
    let mut next = ThrusterParticleDiagnostics {
        discovery_complete: headless.is_none()
            || matches!(*discovery, ThrusterRigDiscovery::Settled),
        ..Default::default()
    };
    for (jet, effect, material, thermal) in &jets {
        next.thermal_instances += usize::from(thermal);
        if effect.is_some() {
            let Some(material) = material else {
                next.ready_instances += 1;
                continue;
            };
            if images_failed(&material.images, &asset_server) {
                next.failed_assets += 1;
            } else if images_ready(&material.images, &asset_server, &ready_images) {
                next.ready_instances += 1;
            } else {
                next.pending_textures += 1;
            }
            continue;
        }
        let Some(pending) = jet.pending_effect.as_ref() else {
            next.failed_assets += 1;
            continue;
        };
        if matches!(
            asset_server.get_load_state(pending.id()),
            Some(LoadState::Failed(_))
        ) {
            next.failed_assets += 1;
        } else {
            next.pending_effects += 1;
        }
    }
    if next.failed_assets > diagnostics.failed_assets {
        warn!(
            failed_assets = next.failed_assets,
            pending_effects = next.pending_effects,
            pending_textures = next.pending_textures,
            "thruster particle assets failed; thermal sensor frames may be incomplete"
        );
    }
    *diagnostics = next;
}

fn thruster_owner_visible(
    mut entity: Entity,
    visibility: &Query<(&Visibility, Option<&ChildOf>), Without<KdlThrusterJet>>,
) -> bool {
    while let Ok((visibility, parent)) = visibility.get(entity) {
        match visibility {
            Visibility::Hidden => return false,
            Visibility::Visible => return true,
            Visibility::Inherited => match parent {
                Some(parent) => entity = parent.parent(),
                None => return true,
            },
        }
    }
    true
}

/// Scales a spawner count by `factor`, preserving `Uniform` ranges (the same
/// formula pyrotechnique uses, so intensity semantics match the authoring
/// tool).
fn scale_cpu_value(value: &CpuValue<f32>, factor: f32) -> CpuValue<f32> {
    match value {
        CpuValue::Single(v) => CpuValue::Single(v * factor),
        CpuValue::Uniform((lo, hi)) => CpuValue::Uniform((lo * factor, hi * factor)),
        other => *other,
    }
}

fn apply_kdl_spawner(
    spawner: &mut EffectSpawner,
    visibility: &mut Visibility,
    intensity: f32,
    jet: &KdlThrusterJet,
    owner_visible: bool,
) {
    if !owner_visible {
        spawner.active = false;
        *visibility = Visibility::Hidden;
        return;
    }
    // Restore inheritance after the owner reappears, including at zero
    // throttle so already emitted particles can finish their lifetime.
    if jet.base_rate.is_some() || jet.authored_settings.is_some() {
        *visibility = Visibility::Inherited;
    }
    if intensity <= jet.cutoff {
        // Stop spawning only; existing trails/smoke can age out.
        spawner.active = false;
        return;
    }
    let settings = match (jet.base_rate, jet.authored_settings) {
        // Fixed rate: presets, or file effects with an emission_rate override.
        (Some(base_rate), _) => SpawnerSettings::rate((intensity * base_rate).into()),
        // File effect: authored settings from the asset, count scaled.
        (None, Some(authored)) => {
            let mut settings = authored;
            settings.set_count(scale_cpu_value(&settings.count(), intensity));
            settings
        }
        // File effect still loading; keep hidden until bound.
        (None, None) => {
            spawner.active = false;
            *visibility = Visibility::Hidden;
            return;
        }
    };
    *visibility = Visibility::Inherited;
    spawner.active = true;
    spawner.settings = settings;
}

fn component_value_f64_array(value: &WktComponentValue) -> Option<Vec<f64>> {
    use nox::ArrayBuf;
    match value {
        WktComponentValue::F32(array) => {
            Some(array.buf.as_buf().iter().map(|v| f64::from(*v)).collect())
        }
        WktComponentValue::F64(array) => Some(array.buf.as_buf().to_vec()),
        _ => None,
    }
}

fn component_value_scalar(value: &WktComponentValue) -> Option<f32> {
    component_value_f64_array(value).and_then(|values| values.first().copied().map(|v| v as f32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thruster_discovery_defaults_to_unsettled() {
        assert_eq!(
            ThrusterRigDiscovery::default(),
            ThrusterRigDiscovery::Discovering
        );
    }

    fn thermal_profile(start: f32, end: f32, emissivity: f32) -> ThrusterThermal {
        ThrusterThermal::new(start, Some(end), emissivity).unwrap()
    }

    #[test]
    fn thermal_temperature_encoding_covers_declared_range() {
        assert_eq!(
            encode_thermal_temperature(ThrusterThermal::MIN_TEMPERATURE_C),
            0.0
        );
        assert_eq!(
            encode_thermal_temperature(ThrusterThermal::MAX_TEMPERATURE_C),
            1.0
        );
        let encoded = encode_thermal_temperature(120.0);
        assert!((encoded - 220.0 / 3100.0).abs() < f32::EPSILON);
    }

    #[test]
    fn thermal_clone_preserves_simulation_and_seed_and_adds_rgb_profile() {
        let mut source = build_dps_exhaust();
        source.prng_seed = 0x6a09_e667;
        let source_render_modifiers = source.render_modifiers().count();
        let profile = thermal_profile(1800.0, 1200.0, 0.95);

        let thermal = build_thermal_effect(&source, profile);

        assert_eq!(thermal.capacity(), source.capacity());
        assert_eq!(thermal.spawner, source.spawner);
        assert_eq!(thermal.simulation_space, source.simulation_space);
        assert_eq!(thermal.motion_integration, source.motion_integration);
        assert_eq!(thermal.prng_seed, source.prng_seed);
        assert_eq!(thermal.texture_layout(), source.texture_layout());
        assert_eq!(thermal.alpha_mode, AlphaMode::Blend);
        assert_eq!(
            thermal.render_modifiers().count(),
            source_render_modifiers + 1
        );

        let modifier = thermal
            .render_modifiers()
            .last()
            .unwrap()
            .as_reflect()
            .downcast_ref::<ColorOverLifetimeModifier>()
            .unwrap();
        assert_eq!(modifier.mask, ColorBlendMask::RGB);
        assert_eq!(modifier.blend, ColorBlendMode::Overwrite);
        let keys = modifier.gradient.keys();
        assert_eq!(keys.len(), 2);
        assert_eq!(keys[0].ratio(), 0.0);
        assert_eq!(keys[1].ratio(), 1.0);
        assert_eq!(keys[0].value.y, 0.95);
        assert_eq!(keys[1].value.y, 0.95);
        assert_eq!(keys[0].value.w, 1.0);
        assert_eq!(keys[1].value.w, 1.0);
        assert_eq!(
            keys[0].value.x,
            encode_thermal_temperature(1800.0) * profile.emissivity
        );
        assert_eq!(
            keys[1].value.x,
            encode_thermal_temperature(1200.0) * profile.emissivity
        );
    }

    #[test]
    fn thermal_effect_cache_reuses_one_variant_per_source_and_profile() {
        let mut effects = Assets::<EffectAsset>::default();
        let mut source_asset = build_dps_exhaust();
        source_asset.prng_seed = 12345;
        let source = effects.add(source_asset);
        let mut cache = ThermalEffectAssets::default();
        let profile = thermal_profile(1800.0, 1800.0, 0.95);

        let first = thermal_effect_handle(&source, profile, &mut effects, &mut cache).unwrap();
        let second = thermal_effect_handle(&source, profile, &mut effects, &mut cache).unwrap();
        assert_eq!(first.id(), second.id());
        assert_eq!(cache.handles.len(), 1);
        assert_eq!(effects.get(&first).unwrap().prng_seed, 12345);

        let cooler = thermal_effect_handle(
            &source,
            thermal_profile(120.0, 30.0, 0.85),
            &mut effects,
            &mut cache,
        )
        .unwrap();
        assert_ne!(first.id(), cooler.id());
        assert_eq!(cache.handles.len(), 2);
    }

    fn assert_vec3_near(actual: Vec3, expected: Vec3) {
        assert!(
            (actual - expected).length() < 1e-6,
            "expected {expected:?}, got {actual:?}",
        );
    }

    #[test]
    fn vector_thruster_eval_reports_direction_sense_and_intensity() {
        let eval = evaluate_vector_thruster(Vec3::new(0.0, 0.0, 0.25), 0.0);

        assert_vec3_near(eval.exhaust, Vec3::NEG_Z);
        assert!((eval.intensity - 0.25).abs() < 1e-6);

        let saturated = evaluate_vector_thruster(Vec3::new(0.0, 0.0, -2.0), 0.0);

        assert_vec3_near(saturated.exhaust, Vec3::Z);
        assert!((saturated.intensity - 1.0).abs() < 1e-6);
    }

    #[test]
    fn vector_thruster_eval_hides_below_cutoff() {
        let eval = evaluate_vector_thruster(Vec3::new(0.0, 0.0, 0.004), 0.006);

        assert_vec3_near(eval.exhaust, Vec3::ZERO);
        assert_eq!(eval.intensity, 0.0);
    }

    #[test]
    fn vector_body_frame_conversion_can_use_attitude_without_render_transform() {
        let attitude = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let render_transform = GlobalTransform::from(Transform::from_rotation(
            Quat::from_rotation_x(std::f32::consts::FRAC_PI_2),
        ));

        let via_attitude =
            vector_to_bevy(Vec3::X, true, None, attitude, None, &GeoContext::default());
        let via_render_transform = vector_to_bevy(
            Vec3::X,
            true,
            None,
            attitude,
            Some(&render_transform),
            &GeoContext::default(),
        );

        assert_vec3_near(via_attitude, Vec3::Y);
        assert!((via_render_transform - via_attitude).length() > 0.5);
    }

    #[test]
    fn body_frame_vector_thrust_plus_x_aims_exhaust_aft() {
        // Falcon 9 plume_viz ≈ (1, 0, 0) · throttle: thrust along body +X,
        // exhaust must be body −X (same as scalar direction=(-1,0,0)).
        let eval = evaluate_vector_thruster(Vec3::X, 0.0);
        assert_vec3_near(eval.exhaust, Vec3::NEG_X);
        let local_rot = Quat::from_rotation_arc(DPS_EXHAUST_BODY, eval.exhaust);
        let aimed = local_rot * DPS_EXHAUST_BODY;
        assert_vec3_near(aimed, Vec3::NEG_X);
    }

    #[test]
    fn sync_transform_queries_are_disjoint() {
        let mut app = App::new();
        app.init_resource::<EntityMap>()
            .insert_resource(GeoContext::default())
            .add_systems(Update, sync_kdl_thruster_transforms);

        app.update();
    }

    fn test_thruster(position: (f32, f32, f32)) -> Thruster {
        Thruster {
            name: Some("DPS".to_string()),
            body_frame: true,
            position,
            direction: Some((0.0, -1.0, 0.0)),
            intensity: "lander.main_thrust_viz[2]".to_string(),
            effect: Thruster::default_effect(),
            extra_effects: Vec::new(),
            emission_rate: None,
            cutoff: 0.0,
            scale: 1.0,
            light: None,
            thermal: None,
        }
    }

    fn test_object_state(thrusters: Vec<Thruster>) -> Object3DState {
        Object3DState {
            compiled_expr: None,
            scale_expr: None,
            scale_error: None,
            error_covariance_cholesky_expr: None,
            error_covariance_expr: None,
            last_pose_kernel_input: None,
            last_cov_kernel_input: None,
            joint_animations: Vec::new(),
            data: impeller_wkt::Object3D {
                eql: "lander.world_pos".to_string(),
                mesh: impeller_wkt::Object3DMesh::glb("lander.glb"),
                frame: None,
                frame_orientation: None,
                orientation: Default::default(),
                sensor_visible: true,
                icon: None,
                thrusters,
                mesh_visibility_range: None,
                node_id: Default::default(),
                kernel: None,
            },
        }
    }

    #[test]
    fn refresh_tears_down_rig_when_configs_change() {
        let mut app = App::new();
        app.add_systems(Update, refresh_kdl_thrusters);

        let object = app
            .world_mut()
            .spawn(test_object_state(vec![test_thruster((0.0, -1.9, 0.0))]))
            .id();
        let jet = app.world_mut().spawn(KdlThrusterJetOf(object)).id();
        app.world_mut().entity_mut(object).insert(KdlThrusterRig {
            jets: vec![jet],
            configs: vec![test_thruster((0.0, -0.12, 0.0))],
        });

        app.update();

        assert!(
            app.world().get::<KdlThrusterRig>(object).is_none(),
            "changed configs must remove the rig so it rebuilds"
        );
        assert!(
            app.world().get_entity(jet).is_err(),
            "stale jets must despawn"
        );
    }

    #[test]
    fn refresh_keeps_rig_when_configs_match() {
        let mut app = App::new();
        app.add_systems(Update, refresh_kdl_thrusters);

        let configs = vec![test_thruster((0.0, -1.9, 0.0))];
        let object = app
            .world_mut()
            .spawn(test_object_state(configs.clone()))
            .id();
        let jet = app.world_mut().spawn(KdlThrusterJetOf(object)).id();
        app.world_mut().entity_mut(object).insert(KdlThrusterRig {
            jets: vec![jet],
            configs,
        });

        app.update();

        assert!(app.world().get::<KdlThrusterRig>(object).is_some());
        assert!(app.world().get_entity(jet).is_ok());
    }

    #[test]
    fn layer_base_rate_override_applies_to_primary_only() {
        let mut config = test_thruster((0.0, -1.9, 0.0));
        config.effect = "effects/apollo-lander/descent_plume.effect".to_string();
        config.extra_effects = vec!["effects/apollo-lander/descent_glow.effect".to_string()];

        // No override: both layers use their authored rates.
        assert_eq!(layer_base_rate(&config, 0), None);
        assert_eq!(layer_base_rate(&config, 1), None);

        // KDL emission_rate override pins the primary; the halo layer keeps
        // its authored rate.
        config.emission_rate = Some(1234.0);
        assert_eq!(layer_base_rate(&config, 0), Some(1234.0));
        assert_eq!(layer_base_rate(&config, 1), None);

        // Presets always have a fixed rate.
        config.effect = "plume".to_string();
        assert_eq!(layer_base_rate(&config, 0), Some(1234.0));
        config.emission_rate = None;
        assert_eq!(
            layer_base_rate(&config, 0),
            Some(Thruster::default_emission_rate())
        );
    }

    #[test]
    fn refresh_sweeps_jets_of_despawned_objects() {
        let mut app = App::new();
        app.add_systems(Update, refresh_kdl_thrusters);

        let object = app
            .world_mut()
            .spawn(test_object_state(vec![test_thruster((0.0, -1.9, 0.0))]))
            .id();
        let jet = app.world_mut().spawn(KdlThrusterJetOf(object)).id();
        app.world_mut().entity_mut(object).despawn();

        app.update();

        assert!(
            app.world().get_entity(jet).is_err(),
            "jets orphaned by schematic reload must despawn"
        );
    }

    fn test_jet(frame: Option<GeoFrame>) -> KdlThrusterJet {
        KdlThrusterJet {
            body_offset: Vec3::ZERO,
            fixed_exhaust: DPS_EXHAUST_BODY,
            vector_intensity: false,
            body_frame: true,
            frame,
            intensity: None,
            scale: 1.0,
            base_rate: Some(100.0),
            pending_effect: None,
            authored_settings: None,
            has_intensity_property: false,
            thermal_profile: None,
            cutoff: 0.0,
        }
    }

    #[test]
    fn hidden_owner_stops_attached_and_anchored_effects_and_lights() {
        for anchored in [false, true] {
            let mut app = App::new();
            app.init_resource::<EntityMap>()
                .insert_resource(GeoContext::default())
                .add_systems(Update, sync_kdl_thruster_particles);
            let ancestor = app.world_mut().spawn(Visibility::Inherited).id();
            let owner = app
                .world_mut()
                .spawn((
                    WorldPos::default(),
                    Visibility::Inherited,
                    ChildOf(ancestor),
                ))
                .id();
            let parent = if anchored {
                app.world_mut().spawn(Visibility::Inherited).id()
            } else {
                owner
            };
            let mut config = test_jet(None);
            config.intensity =
                Some(compile_eql_expr(eql::Context::default().parse_str("1.0").unwrap()).unwrap());
            let jet = app
                .world_mut()
                .spawn((
                    config,
                    EffectSpawner::default(),
                    Visibility::Hidden,
                    ChildOf(parent),
                ))
                .id();
            let point = app
                .world_mut()
                .spawn((
                    KdlThrusterLight { peak_lm: 100.0 },
                    PointLight::default(),
                    ChildOf(jet),
                ))
                .id();
            let spot = app
                .world_mut()
                .spawn((
                    KdlThrusterLight { peak_lm: 200.0 },
                    SpotLight::default(),
                    ChildOf(jet),
                ))
                .id();
            app.world_mut().entity_mut(owner).insert(KdlThrusterRig {
                jets: vec![jet],
                configs: Vec::new(),
            });
            for (local, ancestor_hidden, visible) in [
                (Visibility::Inherited, false, true),
                (Visibility::Hidden, false, false),
                (Visibility::Inherited, true, false),
                (Visibility::Inherited, false, true),
                (Visibility::Visible, true, true),
            ] {
                *app.world_mut().get_mut::<Visibility>(owner).unwrap() = local;
                *app.world_mut().get_mut::<Visibility>(ancestor).unwrap() = if ancestor_hidden {
                    Visibility::Hidden
                } else {
                    Visibility::Inherited
                };
                app.update();
                assert_eq!(
                    app.world().get::<EffectSpawner>(jet).unwrap().active,
                    visible
                );
                assert_eq!(
                    *app.world().get::<Visibility>(jet).unwrap(),
                    if visible {
                        Visibility::Inherited
                    } else {
                        Visibility::Hidden
                    },
                );
                assert_eq!(
                    app.world().get::<PointLight>(point).unwrap().intensity,
                    if visible { 100.0 } else { 0.0 },
                );
                assert_eq!(
                    app.world().get::<SpotLight>(spot).unwrap().intensity,
                    if visible { 200.0 } else { 0.0 },
                );
            }
        }
    }

    #[test]
    fn zero_throttle_preserves_trails_without_revealing_unbound_effects() {
        let mut jet = test_jet(None);
        let mut spawner = EffectSpawner::default();
        let mut visibility = Visibility::Hidden;
        apply_kdl_spawner(&mut spawner, &mut visibility, 0.0, &jet, true);
        assert!(!spawner.active);
        assert_eq!(visibility, Visibility::Inherited);
        jet.base_rate = None;
        visibility = Visibility::Hidden;
        apply_kdl_spawner(&mut spawner, &mut visibility, 0.0, &jet, true);
        assert!(!spawner.active);
        assert_eq!(visibility, Visibility::Hidden);
    }

    #[test]
    fn trail_anchor_freezes_telemetry_pose_not_default_origin() {
        let mut world = World::new();
        let jet = world.spawn_empty().id();
        let world_pos = WorldPos {
            att: Default::default(),
            pos: nox::Vector3::new(916_000.0, -5_540_000.0, 3_040_000.0),
        };
        let anchor = {
            let mut commands = world.commands();
            spawn_trail_anchor(&mut commands, jet, Some(GeoFrame::ECEF), &world_pos)
        };
        world.flush();

        let geo = world
            .get::<GeoPosition>(anchor)
            .expect("anchor GeoPosition");
        assert_eq!(geo.0, GeoFrame::ECEF);
        assert_eq!(
            geo.1,
            DVec3::new(916_000.0, -5_540_000.0, 3_040_000.0),
            "anchor must freeze the telemetry ECEF pose, not (0,0,0)"
        );
        assert!(
            world.get::<KdlTrailAnchorOf>(anchor).is_some(),
            "anchor must back-reference its jet"
        );
    }

    #[test]
    fn file_effect_cache_survives_seek_teardown() {
        let mut effects = Assets::<EffectAsset>::default();
        let mut cache = FileEffectAssets::default();
        let path = "http://127.0.0.1:2240/assets/effects/apollo-lander/rcs_puff.effect".to_string();

        let loaded = effects.add(build_rcs_jet());
        cache.handles.insert(path.clone(), loaded.clone());

        // First ensure: jet takes a clone (pending_effect / ParticleEffect).
        let jet_handle = cache
            .handles
            .get(&path)
            .cloned()
            .expect("cache populated on first load");
        assert_eq!(jet_handle.id(), loaded.id());

        // Backward seek: despawn jets → drop jet-held handles only.
        drop(jet_handle);
        drop(loaded);

        let retained = cache
            .handles
            .get(&path)
            .expect("FileEffectAssets must retain across seek rebuild");
        assert!(
            effects.get(retained).is_some(),
            "EffectAsset must stay resident while the cache holds a strong handle"
        );

        // Second ensure: same path returns the same handle (no new load).
        let again = cache.handles.get(&path).cloned().unwrap();
        assert_eq!(
            retained.id(),
            again.id(),
            "rebuild must clone the retained handle, not allocate a new asset"
        );
        assert_eq!(cache.handles.len(), 1);
    }

    #[test]
    fn file_image_cache_survives_material_drop() {
        let mut images = Assets::<Image>::default();
        let mut cache = FileImageAssets::default();
        let path = "db:textures/smoke_puff.png".to_string();

        let loaded = images.add(build_soft_particle_image());
        cache.handles.insert(path.clone(), loaded.clone());

        let jet_handle = cache
            .handles
            .get(&path)
            .cloned()
            .expect("cache populated on first load");
        assert_eq!(jet_handle.id(), loaded.id());

        drop(jet_handle);
        drop(loaded);

        let retained = cache
            .handles
            .get(&path)
            .expect("FileImageAssets must retain across seek recycle");
        assert!(
            images.get(retained).is_some(),
            "Image must stay resident while the cache holds a strong handle"
        );

        let again = cache.handles.get(&path).cloned().unwrap();
        assert_eq!(
            retained.id(),
            again.id(),
            "rebind must clone the retained handle, not allocate a new asset"
        );
        assert_eq!(cache.handles.len(), 1);
    }

    #[test]
    fn playhead_seek_is_five_second_jump() {
        assert!(is_playhead_seek(5.1, false), "forward jump over 5s");
        assert!(is_playhead_seek(-5.1, false), "backward jump over 5s");
        assert!(!is_playhead_seek(5.0, false), "exactly 5s is not a seek");
        assert!(
            !is_playhead_seek(1.0, false),
            "playback-sized step is not a seek"
        );
        assert!(
            !is_playhead_seek(0.0, false),
            "still playhead is not a seek"
        );
        assert!(
            !is_playhead_seek(6.0, true),
            "follow-latest catch-up is not a scrub"
        );
    }

    #[test]
    fn seek_despawns_jets_and_removes_rig() {
        let mut app = App::new();
        app.init_resource::<SeekParticleReset>()
            .add_systems(Update, reset_thruster_particles_on_seek);

        let configs = vec![test_thruster((0.0, -1.9, 0.0))];
        let object = app
            .world_mut()
            .spawn(test_object_state(configs.clone()))
            .id();
        let jet = app
            .world_mut()
            .spawn((test_jet(None), KdlThrusterJetOf(object)))
            .id();
        app.world_mut().entity_mut(object).insert(KdlThrusterRig {
            jets: vec![jet],
            configs,
        });

        app.world_mut().resource_mut::<SeekParticleReset>().0 = true;
        app.update();

        assert!(
            app.world().get::<KdlThrusterRig>(object).is_none(),
            "seek must remove the rig so ensure rebuilds new jet entities"
        );
        assert!(
            app.world().get_entity(jet).is_err(),
            "seek must despawn jets so Hanabi frees the GPU slab"
        );
    }

    #[test]
    fn backward_seek_clock_flags_reset() {
        let mut app = App::new();
        app.init_resource::<Time<EffectSimulation>>()
            .init_resource::<EffectPlayheadClock>()
            .init_resource::<SeekParticleReset>()
            .insert_resource(Paused(false))
            .insert_resource(LatestFollow(false))
            .insert_resource(CurrentTimestamp(impeller::types::Timestamp(6_000_000)))
            .add_systems(Update, sync_effect_simulation_clock);

        app.update();
        app.world_mut().resource_mut::<CurrentTimestamp>().0 = impeller::types::Timestamp(0);
        app.update();

        assert!(
            app.world().resource::<SeekParticleReset>().0,
            "backward jump over 5s must flag a particle reset"
        );
    }

    #[test]
    fn forward_seek_clock_flags_reset() {
        let mut app = App::new();
        app.init_resource::<Time<EffectSimulation>>()
            .init_resource::<EffectPlayheadClock>()
            .init_resource::<SeekParticleReset>()
            .insert_resource(Paused(false))
            .insert_resource(LatestFollow(false))
            .insert_resource(CurrentTimestamp(impeller::types::Timestamp(0)))
            .add_systems(Update, sync_effect_simulation_clock);

        app.update();
        app.world_mut().resource_mut::<CurrentTimestamp>().0 =
            impeller::types::Timestamp(6_000_000);
        app.update();

        assert!(
            app.world().resource::<SeekParticleReset>().0,
            "forward jump over 5s must flag a particle reset"
        );
    }

    #[test]
    fn follow_latest_jump_does_not_flag_reset() {
        let mut app = App::new();
        app.init_resource::<Time<EffectSimulation>>()
            .init_resource::<EffectPlayheadClock>()
            .init_resource::<SeekParticleReset>()
            .insert_resource(Paused(false))
            .insert_resource(LatestFollow(true))
            .insert_resource(CurrentTimestamp(impeller::types::Timestamp(0)))
            .add_systems(Update, sync_effect_simulation_clock);

        app.update();
        app.world_mut().resource_mut::<CurrentTimestamp>().0 =
            impeller::types::Timestamp(6_000_000);
        app.update();

        assert!(
            !app.world().resource::<SeekParticleReset>().0,
            "follow-latest must not despawn jets on a live-tail jump"
        );
    }
}
