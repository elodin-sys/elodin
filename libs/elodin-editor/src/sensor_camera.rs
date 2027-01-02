use std::{
    collections::{HashMap, HashSet},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::Duration,
};
use web_time::Instant;

use bevy::{
    app::{App, Plugin},
    asset::{Assets, RenderAssetUsages, embedded_asset},
    camera::{
        Camera3dDepthLoadOp, CameraOutputMode, ClearColorConfig, Exposure, Hdr, RenderTarget,
        visibility::RenderLayers,
    },
    core_pipeline::{
        Core3d, Core3dSystems, FullscreenShader,
        tonemapping::{DebandDither, Tonemapping, tonemapping},
    },
    ecs::system::SystemParam,
    image::Image,
    light::AmbientLight,
    math::{DVec3, Vec3},
    prelude::*,
    render::{
        Extract, Render, RenderApp, RenderStartup, RenderSystems,
        extract_component::{
            ComponentUniforms, DynamicUniformIndex, ExtractComponent, ExtractComponentPlugin,
            UniformComponentPlugin,
        },
        render_asset::RenderAssets,
        render_resource::{
            Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, Extent3d, MapMode,
            PollType, TexelCopyBufferInfo, TexelCopyBufferLayout, TextureDimension, TextureFormat,
            TextureUsages,
            binding_types::{sampler, texture_2d, uniform_buffer},
            *,
        },
        renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
        view::{ViewDepthTexture, ViewTarget},
    },
};
#[cfg(not(all(feature = "wasm-cut", target_family = "wasm")))]
use bevy_ai_skybox::prelude::PrimarySkybox;
use bevy_geo_frames::{GeoContext, GeoFrame, GeoPosition, GeoRotation};
use impeller::types::{ComponentId, LenPacket, Timestamp, msg_id};
use impeller_bevy::MsgPacketTx;
pub use impeller_wkt::SensorCameraConfig;
use impeller_wkt::{
    AgcMode, CurrentTimestamp, DbConfig, LwirParams, SensorEffect, SensorPalette, ThermalTagConfig,
    ThrusterThermal,
};

use crate::object_3d::{ComponentArrayExt, ELLIPSOID_RENDER_LAYER, Object3DState};
use crate::plugins::render_layer_alloc::{CINEMATIC_EARTH_RENDER_LAYER, THERMAL_MASK_RENDER_LAYER};
use crate::plugins::scene_environment::CinematicViewport;
use crate::ui::tiles::bloom_from_config;

/// GPU images for sensor panes rendered from the current replay position.
#[derive(Resource, Default)]
pub(crate) struct LocalSensorImages(pub HashMap<String, Handle<Image>>);

#[derive(Resource)]
struct LocalSensorPreview;

pub struct LocalSensorCameraPlugin;

impl Plugin for LocalSensorCameraPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(LocalSensorPreview)
            .init_resource::<LocalSensorImages>()
            .add_plugins(SensorCameraPlugin)
            .add_systems(
                Update,
                (update_local_sensor_activity, update_local_auto_agc),
            );
    }
}

#[derive(Resource, Default, Debug, Clone)]
pub struct SensorCameraConfigs(pub Vec<SensorCameraConfig>);

#[derive(Resource, Default, Debug, Clone)]
pub struct ThermalTagConfigs(pub Vec<ThermalTagConfig>);

// ---------------------------------------------------------------------------
// ECS components
// ---------------------------------------------------------------------------

#[derive(Component, Clone, ExtractComponent)]
pub struct SensorCamera {
    pub config_index: usize,
}

/// Sensor config served by a thermal-mask camera; follows the sensor camera's
/// activity and shares its depth texture.
#[derive(Component, Clone, ExtractComponent)]
pub(crate) struct ThermalMaskPass {
    config_index: usize,
}

#[derive(Component)]
struct ThermalMaskCamera;

#[derive(Component)]
struct ThermalMaskProxy;

#[derive(Component)]
pub struct SensorCameraFrustumSource {
    pub config_index: usize,
}

/// Complete sensor output model, extracted as one dynamic uniform per camera.
#[derive(Component, Clone, Copy, ExtractComponent, ShaderType)]
pub struct SensorOutputSettings {
    pub mode: UVec4,
    pub viewport: Vec4,
    pub view_rotation: Vec4,
    pub lens: Vec4,
    pub legacy: Vec4,
    pub thermal: Vec4,
    pub agc: Vec4,
    pub sensor: Vec4,
    pub range: Vec4,
    pub clutter: Vec4,
    pub clutter_origin: Vec4,
}

/// Base-octave lattice cells per clutter period. Must match `CLUTTER_PERIOD_CELLS`
/// in sensor_output.wgsl.
const CLUTTER_PERIOD_CELLS: f64 = 256.0;

#[derive(Component, Clone, ExtractComponent)]
struct SensorOutputTarget {
    /// When set (LWIR), the scene color rendered by the parent `SensorCamera`.
    /// Otherwise `view_target.main_texture_view()` is sampled directly.
    scene_image: Option<Handle<Image>>,
    /// Intermediate `Rg16Float` temperature + sky-mask field for 2-pass LWIR.
    temp_field: Option<Handle<Image>>,
    output_image: Handle<Image>,
    palette_lut: Handle<Image>,
    thermal_mask: Handle<Image>,
    /// AGC statistics side channel (R = temperature, G = sky flag).
    temp_map: Handle<Image>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReadbackPixelFormat {
    Rgba8,
    Gray8Monochrome,
    Gray8Luma,
}

/// Double-buffered GPU readback state for a single sensor camera.
/// One buffer can be mapped for CPU read while the other receives the next frame.
/// The active buffer index is tracked in the render-world `BufferToggle` resource
/// so it persists across extract rebuilds.
#[derive(Clone, Component)]
struct ImageCopier {
    buffers: Vec<Buffer>,
    in_flight: Vec<Arc<AtomicBool>>,
    src_image: Handle<Image>,
    camera_name: String,
    width: u32,
    height: u32,
    pixel_format: ReadbackPixelFormat,
    direct_db_emit: bool,
    is_active: bool,
}

/// Readback of the AGC temperature map for LWIR cameras. Same double-buffered
/// machinery as [`ImageCopier`]; its frames are consumed by `update_auto_agc`
/// and never pushed to the DB.
#[derive(Clone, Component)]
struct TempMapCopier {
    copier: ImageCopier,
    /// Sim-time spacing of readbacks, from `agc.update_hz`.
    interval_us: u64,
}

/// Suffix distinguishing temperature-map readbacks from DB camera frames in
/// the shared frame channel.
pub const TEMP_MAP_SUFFIX: &str = "#temp";

pub fn temp_map_msg_name(camera_name: &str) -> String {
    format!("{camera_name}{TEMP_MAP_SUFFIX}")
}

const READBACK_BUFFER_COUNT: usize = 4;
const READBACK_WORKER_COUNT: usize = 2;
const READBACK_MAP_TIMEOUT: Duration = Duration::from_secs(2);

#[derive(Clone, Default, Resource)]
struct ImageCopiers(pub Vec<ImageCopier>, pub Timestamp, pub Option<MsgPacketTx>);

#[derive(Resource)]
pub struct SensorFrameReceiver(pub flume::Receiver<(String, Timestamp, Vec<u8>, u32, u32)>);

#[derive(Resource, Clone)]
struct SensorFrameSender(flume::Sender<(String, Timestamp, Vec<u8>, u32, u32)>);

#[derive(Clone, Default, Resource)]
pub struct SensorReadbackStatus(Arc<AtomicUsize>);

impl SensorReadbackStatus {
    pub fn pending(&self) -> usize {
        self.0.load(Ordering::Acquire)
    }
}

struct PendingReadback(SensorReadbackStatus);

impl PendingReadback {
    fn new(status: SensorReadbackStatus) -> Self {
        status.0.fetch_add(1, Ordering::AcqRel);
        Self(status)
    }
}

impl Drop for PendingReadback {
    fn drop(&mut self) {
        self.0.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Render-world resource that persists the next readback-buffer index.
#[derive(Resource, Default)]
struct BufferToggle(Vec<usize>);

#[derive(Resource, Default)]
pub struct SensorCamerasSpawned(pub bool);

#[derive(Resource, Default)]
pub struct SensorCameraFrustumSourcesSpawned(pub bool);

/// Controls whether GPU readback is active for this sensor camera.
/// Separate from Camera.is_active: cameras stay rendering (pipeline warm),
/// but GPU readback only happens when this is true.
#[derive(Component, Default)]
pub struct ReadbackArmed(pub bool);

/// Marker resource set only in the headless render app. When present, readback is controlled
/// solely by ReadbackArmed (cameras stay active for pipeline warm). When absent (editor),
/// readback runs when ReadbackArmed or Camera.is_active is true.
#[derive(Resource, Default)]
pub struct HeadlessMode;

/// `Globals.tick`, written on every sim commit. The render server paces from it.
pub const SIM_TICK_ID: ComponentId = ComponentId::new("Globals.tick");

#[derive(Clone, Copy, Debug, Default, Resource)]
pub struct SensorCameraRenderMetrics {
    pub image_copy_driver_ms: f64,
    pub receive_image_poll_wait_ms: f64,
    pub receive_image_from_buffer_ms: f64,
}

/// Atomic cumulative timing counters for readback worker and Auto-AGC stages.
pub struct SensorStageTimings {
    map_wait_ns: std::sync::atomic::AtomicU64,
    map_wait_max_ns: std::sync::atomic::AtomicU64,
    copy_ns: std::sync::atomic::AtomicU64,
    copy_max_ns: std::sync::atomic::AtomicU64,
    readback_count: std::sync::atomic::AtomicU64,
    agc_ns: std::sync::atomic::AtomicU64,
    agc_max_ns: std::sync::atomic::AtomicU64,
    agc_count: std::sync::atomic::AtomicU64,
}

impl SensorStageTimings {
    const fn new() -> Self {
        use std::sync::atomic::AtomicU64;
        Self {
            map_wait_ns: AtomicU64::new(0),
            map_wait_max_ns: AtomicU64::new(0),
            copy_ns: AtomicU64::new(0),
            copy_max_ns: AtomicU64::new(0),
            readback_count: AtomicU64::new(0),
            agc_ns: AtomicU64::new(0),
            agc_max_ns: AtomicU64::new(0),
            agc_count: AtomicU64::new(0),
        }
    }

    fn record_readback(&self, map_wait: Duration, copy: Duration) {
        use std::sync::atomic::Ordering::Relaxed;
        let mw = map_wait.as_nanos() as u64;
        let cp = copy.as_nanos() as u64;
        self.map_wait_ns.fetch_add(mw, Relaxed);
        self.map_wait_max_ns.fetch_max(mw, Relaxed);
        self.copy_ns.fetch_add(cp, Relaxed);
        self.copy_max_ns.fetch_max(cp, Relaxed);
        self.readback_count.fetch_add(1, Relaxed);
    }

    fn record_agc(&self, elapsed: Duration) {
        use std::sync::atomic::Ordering::Relaxed;
        let ns = elapsed.as_nanos() as u64;
        self.agc_ns.fetch_add(ns, Relaxed);
        self.agc_max_ns.fetch_max(ns, Relaxed);
        self.agc_count.fetch_add(1, Relaxed);
    }

    pub fn snapshot(&self) -> SensorStageTimingsSnapshot {
        use std::sync::atomic::Ordering::Relaxed;
        let rc = self.readback_count.load(Relaxed);
        let ac = self.agc_count.load(Relaxed);
        SensorStageTimingsSnapshot {
            readback_count: rc,
            map_wait_mean_ms: if rc > 0 {
                self.map_wait_ns.load(Relaxed) as f64 / (rc as f64 * 1e6)
            } else {
                0.0
            },
            map_wait_max_ms: self.map_wait_max_ns.load(Relaxed) as f64 / 1e6,
            copy_mean_ms: if rc > 0 {
                self.copy_ns.load(Relaxed) as f64 / (rc as f64 * 1e6)
            } else {
                0.0
            },
            copy_max_ms: self.copy_max_ns.load(Relaxed) as f64 / 1e6,
            agc_count: ac,
            agc_mean_ms: if ac > 0 {
                self.agc_ns.load(Relaxed) as f64 / (ac as f64 * 1e6)
            } else {
                0.0
            },
            agc_max_ms: self.agc_max_ns.load(Relaxed) as f64 / 1e6,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SensorStageTimingsSnapshot {
    pub readback_count: u64,
    pub map_wait_mean_ms: f64,
    pub map_wait_max_ms: f64,
    pub copy_mean_ms: f64,
    pub copy_max_ms: f64,
    pub agc_count: u64,
    pub agc_mean_ms: f64,
    pub agc_max_ms: f64,
}

static SENSOR_STAGE_TIMINGS: SensorStageTimings = SensorStageTimings::new();

pub fn sensor_stage_timings_snapshot() -> SensorStageTimingsSnapshot {
    SENSOR_STAGE_TIMINGS.snapshot()
}

// ---------------------------------------------------------------------------
// Post-process render pass
// ---------------------------------------------------------------------------

/// Shares each `SensorCamera`'s depth buffer with its child `ThermalMaskCamera`
/// so thermal mask geometry and thruster plumes occlude against the scene
/// without a redundant depth-only scene pass.
fn share_sensor_depth_with_thermal_mask(
    sensor_depths: Query<(&SensorCamera, &ViewDepthTexture), Without<ThermalMaskPass>>,
    mut mask_depths: Query<(&ThermalMaskPass, &mut ViewDepthTexture), Without<SensorCamera>>,
) {
    for (mask, mut mask_depth) in &mut mask_depths {
        if let Some((_, sensor_depth)) = sensor_depths
            .iter()
            .find(|(sensor, _)| sensor.config_index == mask.config_index)
        {
            let shared = bevy::render::texture::CachedTexture {
                texture: sensor_depth.texture.clone(),
                default_view: sensor_depth.view().clone(),
            };
            *mask_depth = ViewDepthTexture::new(shared, None);
        }
    }
}

/// Final sensor-output pass shared by normal and cinematic cameras.
fn sensor_output_pass(
    view: ViewQuery<(
        &'static ViewTarget,
        &'static ViewDepthTexture,
        &'static SensorOutputTarget,
        &'static SensorOutputSettings,
        &'static DynamicUniformIndex<SensorOutputSettings>,
    )>,
    pipeline_res: Res<SensorOutputPipeline>,
    pipeline_cache: Res<PipelineCache>,
    settings_uniforms: Res<ComponentUniforms<SensorOutputSettings>>,
    gpu_images: Res<RenderAssets<bevy::render::texture::GpuImage>>,
    mut render_context: RenderContext,
) {
    let (view_target, depth, target, _settings, settings_index) = view.into_inner();
    let Some(output) = gpu_images.get(&target.output_image) else {
        return;
    };
    let Some(palette_lut) = gpu_images.get(&target.palette_lut) else {
        return;
    };
    let Some(temp_map) = gpu_images.get(&target.temp_map) else {
        return;
    };
    let Some(settings_binding) = settings_uniforms.uniforms().binding() else {
        return;
    };

    if let (Some(scene_handle), Some(temp_field_handle)) = (&target.scene_image, &target.temp_field)
    {
        let Some(scene_image) = gpu_images.get(scene_handle) else {
            return;
        };
        let Some(temp_field) = gpu_images.get(temp_field_handle) else {
            return;
        };
        let (Some(temp_pipeline), Some(output_pipeline), Some(temp_map_pipeline)) = (
            pipeline_cache.get_render_pipeline(pipeline_res.lwir_temp_pipeline_id),
            pipeline_cache.get_render_pipeline(pipeline_res.lwir_output_pipeline_id),
            pipeline_cache.get_render_pipeline(pipeline_res.lwir_temp_map_pipeline_id),
        ) else {
            return;
        };

        let thermal_mask_view = view_target.main_texture_view();
        let temp_bind_group = render_context.render_device().create_bind_group(
            "sensor_lwir_temp_bind_group",
            &pipeline_res.bind_group_layout,
            &BindGroupEntries::sequential((
                &scene_image.texture_view,
                depth.view(),
                &pipeline_res.sampler,
                settings_binding.clone(),
                &palette_lut.texture_view,
                thermal_mask_view,
            )),
        );
        {
            let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
                label: Some("sensor_lwir_temp_pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &temp_field.texture_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations::default(),
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                ..default()
            });
            pass.set_render_pipeline(temp_pipeline);
            pass.set_bind_group(0, &temp_bind_group, &[settings_index.index()]);
            pass.draw(0..3, 0..1);
        }

        let field_bind_group = render_context.render_device().create_bind_group(
            "sensor_lwir_field_bind_group",
            &pipeline_res.bind_group_layout,
            &BindGroupEntries::sequential((
                &temp_field.texture_view,
                depth.view(),
                &pipeline_res.sampler,
                settings_binding.clone(),
                &palette_lut.texture_view,
                thermal_mask_view,
            )),
        );
        {
            let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
                label: Some("sensor_lwir_output_pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &output.texture_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations::default(),
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                ..default()
            });
            pass.set_render_pipeline(output_pipeline);
            pass.set_bind_group(0, &field_bind_group, &[settings_index.index()]);
            pass.draw(0..3, 0..1);
        }
        {
            let mut pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
                label: Some("sensor_lwir_temp_map_pass"),
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &temp_map.texture_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations::default(),
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                ..default()
            });
            pass.set_render_pipeline(temp_map_pipeline);
            pass.set_bind_group(0, &field_bind_group, &[settings_index.index()]);
            pass.draw(0..3, 0..1);
        }
        return;
    }

    let Some(thermal_mask) = gpu_images.get(&target.thermal_mask) else {
        return;
    };
    let Some(pipeline) = pipeline_cache.get_render_pipeline(pipeline_res.pipeline_id) else {
        return;
    };

    let bind_group = render_context.render_device().create_bind_group(
        "sensor_output_bind_group",
        &pipeline_res.bind_group_layout,
        &BindGroupEntries::sequential((
            view_target.main_texture_view(),
            depth.view(),
            &pipeline_res.sampler,
            settings_binding.clone(),
            &palette_lut.texture_view,
            &thermal_mask.texture_view,
        )),
    );

    let mut render_pass = render_context.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("sensor_output_pass"),
        color_attachments: &[
            Some(RenderPassColorAttachment {
                view: &output.texture_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations::default(),
            }),
            Some(RenderPassColorAttachment {
                view: &temp_map.texture_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations::default(),
            }),
        ],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        ..default()
    });

    render_pass.set_render_pipeline(pipeline);
    render_pass.set_bind_group(0, &bind_group, &[settings_index.index()]);
    render_pass.draw(0..3, 0..1);
}

#[derive(Resource)]
struct SensorOutputPipeline {
    bind_group_layout: BindGroupLayout,
    sampler: Sampler,
    pipeline_id: CachedRenderPipelineId,
    lwir_temp_pipeline_id: CachedRenderPipelineId,
    lwir_output_pipeline_id: CachedRenderPipelineId,
    lwir_temp_map_pipeline_id: CachedRenderPipelineId,
}

fn init_sensor_output_pipeline(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    asset_server: Res<AssetServer>,
    fullscreen_shader: Res<FullscreenShader>,
) {
    let layout_entries = BindGroupLayoutEntries::sequential(
        ShaderStages::FRAGMENT,
        (
            texture_2d(TextureSampleType::Float { filterable: true }),
            texture_2d(TextureSampleType::Float { filterable: false }),
            sampler(SamplerBindingType::NonFiltering),
            uniform_buffer::<SensorOutputSettings>(true),
            texture_2d(TextureSampleType::Float { filterable: true }),
            texture_2d(TextureSampleType::Float { filterable: false }),
        ),
    );
    let layout_descriptor =
        BindGroupLayoutDescriptor::new("sensor_output_bind_group_layout", &layout_entries);
    let bind_group_layout =
        render_device.create_bind_group_layout("sensor_output_bind_group_layout", &layout_entries);

    let sampler = render_device.create_sampler(&SamplerDescriptor::default());

    let shader = asset_server.load("embedded://elodin_editor/assets/shaders/sensor_output.wgsl");
    let vertex_state = fullscreen_shader.to_vertex_state();

    let pipeline_id = pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
        label: Some("sensor_output_pipeline".into()),
        layout: vec![layout_descriptor.clone()],
        vertex: vertex_state.clone(),
        fragment: Some(FragmentState {
            shader: shader.clone(),
            entry_point: Some("fragment".into()),
            targets: vec![
                Some(ColorTargetState {
                    format: TextureFormat::Rgba8UnormSrgb,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                }),
                // Linear (not sRGB) so the temperature normalization written
                // by the shader survives readback unchanged.
                Some(ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                }),
            ],
            ..default()
        }),
        ..default()
    });

    let lwir_temp_pipeline_id = pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
        label: Some("sensor_lwir_temp_pipeline".into()),
        layout: vec![layout_descriptor.clone()],
        vertex: vertex_state.clone(),
        fragment: Some(FragmentState {
            shader: shader.clone(),
            entry_point: Some("fragment_lwir_temp".into()),
            targets: vec![Some(ColorTargetState {
                format: TextureFormat::Rg16Float,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
            ..default()
        }),
        ..default()
    });

    let lwir_output_pipeline_id = pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
        label: Some("sensor_lwir_output_pipeline".into()),
        layout: vec![layout_descriptor.clone()],
        vertex: vertex_state.clone(),
        fragment: Some(FragmentState {
            shader: shader.clone(),
            entry_point: Some("fragment_lwir_output".into()),
            targets: vec![Some(ColorTargetState {
                format: TextureFormat::Rgba8UnormSrgb,
                blend: None,
                write_mask: ColorWrites::ALL,
            })],
            ..default()
        }),
        ..default()
    });

    let lwir_temp_map_pipeline_id =
        pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
            label: Some("sensor_lwir_temp_map_pipeline".into()),
            layout: vec![layout_descriptor],
            vertex: vertex_state,
            fragment: Some(FragmentState {
                shader,
                entry_point: Some("fragment_lwir_temp_map".into()),
                targets: vec![Some(ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
                ..default()
            }),
            ..default()
        });

    commands.insert_resource(SensorOutputPipeline {
        bind_group_layout,
        sampler,
        pipeline_id,
        lwir_temp_pipeline_id,
        lwir_output_pipeline_id,
        lwir_temp_map_pipeline_id,
    });
}

// ---------------------------------------------------------------------------
// Plugin
// ---------------------------------------------------------------------------

pub struct SensorCameraPlugin;

impl Plugin for SensorCameraPlugin {
    fn build(&self, app: &mut App) {
        let (tx, rx) = flume::unbounded();
        let readback_status = SensorReadbackStatus::default();

        embedded_asset!(app, "assets/shaders/sensor_output.wgsl");

        app.init_resource::<SensorCameraConfigs>()
            .init_resource::<ThermalTagConfigs>()
            .init_resource::<SensorCamerasSpawned>()
            .insert_resource(readback_status.clone())
            .insert_resource(SensorFrameReceiver(rx))
            .add_plugins((
                ExtractComponentPlugin::<SensorCamera>::default(),
                ExtractComponentPlugin::<ThermalMaskPass>::default(),
                ExtractComponentPlugin::<SensorOutputSettings>::default(),
                UniformComponentPlugin::<SensorOutputSettings>::default(),
                ExtractComponentPlugin::<SensorOutputTarget>::default(),
            ))
            // Headless path only; editor registers load_sensor_configs_from_db in lib.rs.
            .add_systems(
                PreUpdate,
                (load_sensor_configs_from_db, load_thermal_tags_from_db),
            )
            .add_systems(
                PreUpdate,
                spawn_sensor_cameras.run_if(should_spawn_sensor_cameras),
            )
            .add_systems(
                PreUpdate,
                update_sensor_camera_transforms.after(crate::PositionSync),
            )
            .add_systems(
                Update,
                (
                    update_sensor_camera_render_layers,
                    update_sensor_output_seed,
                    spawn_thermal_mask_proxies,
                ),
            )
            .add_systems(PostUpdate, sync_thermal_mask_output_settings);

        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .insert_resource(SensorFrameSender(tx))
                .insert_resource(readback_status)
                .init_resource::<BufferToggle>()
                .init_resource::<SensorCameraRenderMetrics>()
                .add_systems(RenderStartup, init_sensor_output_pipeline)
                .add_systems(
                    Render,
                    share_sensor_depth_with_thermal_mask
                        .in_set(RenderSystems::PrepareResourcesFlush),
                )
                .add_systems(
                    Core3d,
                    sensor_output_pass
                        .in_set(Core3dSystems::PostProcess)
                        .after(tonemapping),
                )
                .add_systems(ExtractSchedule, image_copy_extract)
                .add_systems(Render, image_copy_driver.after(RenderSystems::Render));
        }
    }
}

// ---------------------------------------------------------------------------
// Main-world systems
// ---------------------------------------------------------------------------

pub fn load_sensor_configs_from_db(
    db_config: Res<DbConfig>,
    mut configs: ResMut<SensorCameraConfigs>,
    spawned: Res<SensorCamerasSpawned>,
    headless: Option<Res<HeadlessMode>>,
) {
    if spawned.0 || !configs.0.is_empty() {
        return;
    }

    if let Some(json) = db_config.metadata.get("sensor_cameras") {
        match serde_json::from_str::<Vec<SensorCameraConfig>>(json) {
            Ok(mut camera_configs) if !camera_configs.is_empty() => {
                if headless.is_some() {
                    camera_configs.retain(|camera| !camera.render_local);
                }
                bevy::log::debug!(
                    "Loaded {} sensor camera configs from DB metadata",
                    camera_configs.len()
                );
                configs.0 = camera_configs;
            }
            Ok(_) => {}
            Err(e) => {
                bevy::log::warn!("Failed to parse sensor_cameras from DB config: {e}");
            }
        }
    }
}

fn load_thermal_tags_from_db(db_config: Res<DbConfig>, mut tags: ResMut<ThermalTagConfigs>) {
    if !tags.0.is_empty() {
        return;
    }
    let Some(json) = db_config.metadata.get("thermal_tags") else {
        return;
    };
    match serde_json::from_str::<Vec<ThermalTagConfig>>(json) {
        Ok(loaded) => tags.0 = loaded,
        Err(error) => bevy::log::warn!("Failed to parse thermal_tags from DB config: {error}"),
    }
}

fn should_spawn_sensor_cameras(
    configs: Res<SensorCameraConfigs>,
    spawned: Res<SensorCamerasSpawned>,
) -> bool {
    !configs.0.is_empty() && !spawned.0
}

pub fn should_spawn_sensor_camera_frustum_sources(
    configs: Res<SensorCameraConfigs>,
    spawned: Res<SensorCameraFrustumSourcesSpawned>,
) -> bool {
    !configs.0.is_empty() && !spawned.0
}

pub fn spawn_sensor_camera_frustum_sources(
    mut commands: Commands,
    configs: Res<SensorCameraConfigs>,
    mut spawned: ResMut<SensorCameraFrustumSourcesSpawned>,
    root: Option<Res<crate::spatial::BigSpaceRootEntity>>,
) {
    for (i, config) in configs.0.iter().enumerate() {
        let mut perspective = PerspectiveProjection {
            fov: config.fov_degrees.to_radians(),
            near: config.near,
            far: config.far,
            near_clip_plane: crate::plugins::frustum_common::near_clip_plane(config.near),
            ..default()
        };
        if config.height > 0 {
            perspective.aspect_ratio = config.width as f32 / config.height as f32;
        }

        let mut entity = commands.spawn((
            Transform::default(),
            GlobalTransform::default(),
            Projection::Perspective(perspective),
            crate::spatial::GridCell::default(),
            SensorCameraFrustumSource { config_index: i },
            Name::new(format!("sensor_camera_frustum_{}", config.camera_name)),
        ));
        crate::spatial::parent_under_big_space(&mut entity, root.as_deref());
    }

    spawned.0 = true;
}

fn effect_palette(effect: &SensorEffect) -> SensorPalette {
    match effect {
        SensorEffect::Thermal(thermal) => thermal.palette,
        SensorEffect::Lwir(lwir) => lwir.palette,
        // Their shaders never sample the LUT.
        SensorEffect::Normal | SensorEffect::Depth | SensorEffect::NightVision(_) => {
            SensorPalette::WhiteHot
        }
    }
}

fn palette_image(palette: SensorPalette) -> Image {
    let mut data = Vec::with_capacity(256 * 4);
    for value in 0..=255 {
        let t = value as f32 / 255.0;
        let rgb = match palette {
            SensorPalette::WhiteHot => [t, t, t],
            SensorPalette::BlackHot => [1.0 - t, 1.0 - t, 1.0 - t],
            SensorPalette::Ironbow => {
                let r = (1.5 * t - 0.25).clamp(0.0, 1.0);
                let g = (2.0 * t - 0.75).clamp(0.0, 1.0);
                let b = (3.0 * (t - 0.1) * (0.6 - t)).clamp(0.0, 1.0)
                    + ((t - 0.85).clamp(0.0, 1.0) * 3.0);
                [r, g, b.clamp(0.0, 1.0)]
            }
        };
        data.extend(rgb.map(|channel| (channel * 255.0).round() as u8));
        data.push(255);
    }
    Image::new(
        Extent3d {
            width: 256,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        data,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    )
}

fn empty_thermal_mask_image() -> Image {
    Image::new(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        // RGBA16Float: normalized-temperature times emissivity, emissivity,
        // reserved, and coverage. Normal alpha blending premultiplies R/G by
        // coverage. A transparent clear means "no thermal tag".
        vec![0; 8],
        TextureFormat::Rgba16Float,
        RenderAssetUsages::default(),
    )
}

fn thermal_mask_target_image(width: u32, height: u32) -> Image {
    let mut image = Image::new_target_texture(width, height, TextureFormat::Rgba16Float, None);
    image.texture_descriptor.usage |= TextureUsages::TEXTURE_BINDING;
    image
}

/// Thermal-mask encoding: R = normalized temperature × emissivity, G =
/// emissivity. Alpha blending keeps R/G an emissivity-weighted temperature.
pub(crate) fn thermal_mask_rgba(temperature_c: f32, emissivity: f32) -> Vec4 {
    let normalized = ((temperature_c - ThrusterThermal::MIN_TEMPERATURE_C)
        / (ThrusterThermal::MAX_TEMPERATURE_C - ThrusterThermal::MIN_TEMPERATURE_C))
        .clamp(0.0, 1.0);
    let emissivity = emissivity.clamp(0.0, 1.0);
    Vec4::new(normalized * emissivity, emissivity, 0.0, 1.0)
}

fn sensor_output_settings(
    config: &SensorCameraConfig,
    effect: &SensorEffect,
) -> SensorOutputSettings {
    let palette_index = match effect_palette(effect) {
        SensorPalette::WhiteHot => 0,
        SensorPalette::BlackHot => 1,
        SensorPalette::Ironbow => 2,
    };
    let mut settings = SensorOutputSettings {
        mode: UVec4::new(0, palette_index, 0, 0),
        viewport: Vec4::new(
            config.width as f32,
            config.height as f32,
            config.near.max(1.0e-6),
            config.far.max(config.near + 1.0e-6),
        ),
        view_rotation: Vec4::new(0.0, 0.0, 0.0, 1.0),
        lens: Vec4::new(
            config.fov_degrees.to_radians(),
            config.width as f32 / config.height.max(1) as f32,
            0.0,
            0.0,
        ),
        legacy: Vec4::ZERO,
        thermal: Vec4::ZERO,
        agc: Vec4::ZERO,
        sensor: Vec4::ZERO,
        range: Vec4::new(0.0, 0.0, (config.fov_degrees.to_radians() * 0.5).tan(), 0.0),
        clutter: Vec4::ZERO,
        clutter_origin: Vec4::ZERO,
    };
    match effect {
        SensorEffect::Normal => {}
        SensorEffect::Depth => settings.mode.x = 3,
        SensorEffect::Thermal(thermal) => {
            settings.mode.x = 1;
            settings.legacy = Vec4::new(thermal.contrast, thermal.noise_sigma, 0.0, 0.0);
        }
        SensorEffect::NightVision(night) => {
            settings.mode.x = 2;
            settings.legacy = Vec4::new(night.gain, night.noise_sigma, 0.0, 0.0);
        }
        SensorEffect::Lwir(lwir) => {
            settings.mode.x = 4;
            settings.lens.z = lwir.agc.stats_range_c[0];
            settings.lens.w = lwir.agc.stats_range_c[1];
            settings.legacy = Vec4::new(0.0, 0.0, lwir.agc.gamma, lwir.sky_offset_dn / 255.0);
            settings.thermal = Vec4::new(
                lwir.t_air_c,
                lwir.t_sky_zenith_c,
                lwir.t_base_c,
                lwir.sun_gain,
            );
            settings.agc = Vec4::new(lwir.agc.min_c, lwir.agc.max_c, 0.0, lwir.dde);
            settings.sensor = Vec4::new(
                lwir.mtf_blur_px,
                lwir.temporal_noise_sigma_dn,
                lwir.column_fpn_sigma_dn,
                lwir.vignette,
            );
            settings.range = Vec4::new(
                lwir.transmission_km,
                lwir.dead_pixel_ppm,
                (config.fov_degrees.to_radians() * 0.5).tan(),
                0.0,
            );
            settings.clutter = Vec4::new(
                lwir.clutter_sigma_c,
                lwir.clutter_scale_m,
                lwir.clutter_gain,
                lwir.clutter_octaves as f32,
            );
        }
    }
    settings
}

#[expect(clippy::too_many_arguments, reason = "Bevy system parameters")]
fn spawn_sensor_cameras(
    mut commands: Commands,
    configs: Res<SensorCameraConfigs>,
    mut images: ResMut<Assets<Image>>,
    render_device: Res<RenderDevice>,
    asset_server: Res<AssetServer>,
    mut spawned: ResMut<SensorCamerasSpawned>,
    root: Option<Res<crate::spatial::BigSpaceRootEntity>>,
    local: Option<Res<LocalSensorPreview>>,
    mut local_images: Option<ResMut<LocalSensorImages>>,
) {
    for (i, config) in configs.0.iter().enumerate() {
        if config.render_local != local.is_some() {
            continue;
        }
        let effect = match config.sensor_effect() {
            Ok(effect) => effect,
            Err(err) => {
                bevy::log::error!("sensor camera '{}' not rendered: {err}", config.camera_name);
                continue;
            }
        };
        // LDR clipping erases the radiance variation used for LWIR terrain contrast.
        let hdr_input = config.cinematic || config.effect == "lwir";
        let size = Extent3d {
            width: config.width,
            height: config.height,
            depth_or_array_layers: 1,
        };

        let render_target_handle = if hdr_input {
            let mut hdr_image = Image::new_target_texture(
                size.width,
                size.height,
                TextureFormat::Rgba16Float,
                None,
            );
            hdr_image.texture_descriptor.usage |= TextureUsages::TEXTURE_BINDING;
            images.add(hdr_image)
        } else {
            let mut render_target_image = Image::new_target_texture(
                size.width,
                size.height,
                TextureFormat::Rgba8UnormSrgb,
                None,
            );
            render_target_image.texture_descriptor.usage |= TextureUsages::TEXTURE_BINDING;
            images.add(render_target_image)
        };

        let mut output_image =
            Image::new_target_texture(size.width, size.height, TextureFormat::Rgba8UnormSrgb, None);
        output_image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        let output_image = images.add(output_image);
        if let Some(local_images) = local_images.as_mut() {
            local_images
                .0
                .insert(config.camera_name.clone(), output_image.clone());
        }
        let mut output_settings = sensor_output_settings(config, &effect);
        let palette_lut = images.add(palette_image(effect_palette(&effect)));
        let has_thermal_mask = config.effect == "lwir";
        let thermal_mask = if has_thermal_mask {
            output_settings.mode.z |= 1;
            images.add(thermal_mask_target_image(size.width, size.height))
        } else {
            images.add(empty_thermal_mask_image())
        };
        let thermal_mask_target = thermal_mask.clone();
        let temp_field = has_thermal_mask.then(|| {
            let mut img =
                Image::new_target_texture(size.width, size.height, TextureFormat::Rg16Float, None);
            img.texture_descriptor.usage |= TextureUsages::TEXTURE_BINDING;
            images.add(img)
        });
        let (temp_w, temp_h) = if has_thermal_mask {
            (
                (size.width / 2).max(size.width.min(16)),
                (size.height / 2).max(size.height.min(16)),
            )
        } else {
            (size.width, size.height)
        };
        let mut temp_map_image =
            Image::new_target_texture(temp_w, temp_h, TextureFormat::Rgba8Unorm, None);
        temp_map_image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
        let temp_map = images.add(temp_map_image);
        let output_target = SensorOutputTarget {
            scene_image: has_thermal_mask.then(|| render_target_handle.clone()),
            temp_field,
            output_image: output_image.clone(),
            palette_lut,
            thermal_mask,
            temp_map: temp_map.clone(),
        };

        let make_readback_buffer = |width: u32, height: u32, label: &str| {
            let padded_bytes_per_row = RenderDevice::align_copy_bytes_per_row((width as usize) * 4);
            let buffer_size = padded_bytes_per_row as u64 * height as u64;
            render_device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size: buffer_size,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let pixel_format = if config.format == "gray8" {
            let monochrome_lwir = matches!(
                effect,
                SensorEffect::Lwir(lwir) if lwir.palette != SensorPalette::Ironbow
            );
            if monochrome_lwir {
                ReadbackPixelFormat::Gray8Monochrome
            } else {
                ReadbackPixelFormat::Gray8Luma
            }
        } else {
            ReadbackPixelFormat::Rgba8
        };

        let copier = (!config.render_local).then(|| ImageCopier {
            buffers: (0..READBACK_BUFFER_COUNT)
                .map(|_| make_readback_buffer(size.width, size.height, "sensor_camera_readback"))
                .collect(),
            in_flight: (0..READBACK_BUFFER_COUNT)
                .map(|_| Arc::new(AtomicBool::new(false)))
                .collect(),
            src_image: output_image,
            camera_name: config.camera_name.clone(),
            width: config.width,
            height: config.height,
            pixel_format,
            direct_db_emit: config.format != "h264",
            is_active: false,
        });
        let auto_agc = match effect {
            SensorEffect::Lwir(LwirParams { agc, .. }) if agc.mode == AgcMode::Auto => Some(agc),
            _ => None,
        };
        let temp_map_copier = auto_agc.map(|agc| TempMapCopier {
            copier: ImageCopier {
                buffers: (0..READBACK_BUFFER_COUNT)
                    .map(|_| make_readback_buffer(temp_w, temp_h, "sensor_camera_temp_readback"))
                    .collect(),
                in_flight: (0..READBACK_BUFFER_COUNT)
                    .map(|_| Arc::new(AtomicBool::new(false)))
                    .collect(),
                src_image: temp_map,
                camera_name: temp_map_msg_name(&config.camera_name),
                width: temp_w,
                height: temp_h,
                pixel_format: ReadbackPixelFormat::Rgba8,
                direct_db_emit: false,
                is_active: false,
            },
            interval_us: (1.0e6 / f64::from(agc.update_hz)).round() as u64,
        });

        let perspective = PerspectiveProjection {
            fov: config.fov_degrees.to_radians(),
            near: config.near,
            far: config.far,
            near_clip_plane: crate::plugins::frustum_common::near_clip_plane(config.near),
            ..default()
        };
        let mask_perspective = perspective.clone();
        let camera_order = sensor_camera_order(i);

        let camera_3d = Camera3d {
            depth_texture_usages: (TextureUsages::RENDER_ATTACHMENT
                | TextureUsages::TEXTURE_BINDING)
                .into(),
            ..default()
        };

        let mut entity = commands.spawn((
            (
                camera_3d,
                Camera {
                    order: camera_order,
                    is_active: false,
                    ..default()
                },
                RenderTarget::Image(render_target_handle.into()),
                Projection::Perspective(perspective),
                if hdr_input {
                    Tonemapping::TonyMcMapface
                } else {
                    Tonemapping::None
                },
                bevy::render::view::Msaa::Off,
            ),
            Transform::from_xyz(0.0, 5.0, 0.0).looking_at(Vec3::ZERO, Vec3::Y),
            GlobalTransform::default(),
            crate::spatial::GridCell::default(),
            SensorCamera { config_index: i },
            effect,
            output_settings,
            ReadbackArmed(false),
            sensor_camera_render_layers(config),
            Name::new(format!("sensor_camera_{}", config.camera_name)),
        ));
        if !has_thermal_mask {
            entity.insert(output_target.clone());
        }
        crate::spatial::parent_under_big_space(&mut entity, root.as_deref());
        if let Some(copier) = copier {
            entity.insert(copier);
        }
        if let Some(temp_map_copier) = temp_map_copier {
            entity.insert(temp_map_copier);
        }

        // Earth owns the cinematic cubemap (`CinematicSkybox`). Tagging this
        // camera as `PrimarySkybox` makes the render-server wait forever for
        // that cubemap to disappear before emitting frames.
        #[cfg(not(all(feature = "wasm-cut", target_family = "wasm")))]
        if !config.cinematic {
            entity.insert(PrimarySkybox);
        }

        if hdr_input {
            let ev100 = match effect {
                SensorEffect::Lwir(lwir) => lwir.ev100,
                _ => config.cinematic_ev100(),
            };
            entity.insert((Hdr, Exposure { ev100 }));
        }
        if matches!(effect, SensorEffect::Lwir(_)) {
            // Auto AGC stretches a flat scene's 1/255 deband dither into a static pattern.
            entity.insert(DebandDither::Disabled);
        }

        if config.cinematic {
            entity.insert((
                AmbientLight {
                    brightness: 0.0,
                    ..default()
                },
                EnvironmentMapLight {
                    diffuse_map: asset_server.load("embedded://elodin_editor/assets/diffuse.ktx2"),
                    specular_map: asset_server
                        .load("embedded://elodin_editor/assets/specular.ktx2"),
                    intensity: 2000.0,
                    ..Default::default()
                },
            ));
            if !config.render_local {
                entity.insert(CinematicViewport);
            }
            if config.effect != "lwir" {
                entity.insert(bloom_from_config(config.bloom.as_ref(), true));
            }
        }
        let sensor_entity = entity.id();

        if has_thermal_mask {
            // Runs right after `SensorCamera`, loads its shared scene depth,
            // renders only thermal-mask geometry/plumes, and runs the 2-pass
            // LWIR post-process directly from `SensorCamera`'s color target.
            commands.spawn((
                (
                    thermal_mask_camera_3d(),
                    thermal_mask_camera(camera_order),
                    RenderTarget::Image(thermal_mask_target.into()),
                    Projection::Perspective(mask_perspective),
                    // Without Hdr, Bevy's default deband dither is added to mesh
                    // output in-shader, which would perturb encoded temperatures.
                    Hdr,
                    Tonemapping::None,
                    DebandDither::Disabled,
                    bevy::render::view::Msaa::Off,
                ),
                Transform::IDENTITY,
                GlobalTransform::IDENTITY,
                ThermalMaskCamera,
                ThermalMaskPass { config_index: i },
                output_settings,
                output_target,
                RenderLayers::layer(THERMAL_MASK_RENDER_LAYER),
                ChildOf(sensor_entity),
                Name::new(format!("thermal_mask_camera_{}", config.camera_name)),
            ));
        }

        bevy::log::debug!(
            "Spawned sensor camera '{}' ({}x{}, effect={}, cinematic={})",
            config.camera_name,
            config.width,
            config.height,
            config.effect,
            config.cinematic,
        );
    }

    spawned.0 = true;
}

/// Tells which sensor cameras have a visible pane that renders locally.
///
/// `Camera::is_active` cannot tell: it also goes off between two preview frames.
#[derive(SystemParam)]
pub(crate) struct VisibleSensorPanes<'w, 's> {
    configs: Res<'w, SensorCameraConfigs>,
    streams: Query<
        'w,
        's,
        (
            &'static crate::ui::video_stream::VideoStream,
            &'static crate::ui::video_stream::IsTileVisible,
        ),
    >,
}

impl VisibleSensorPanes<'_, '_> {
    pub(crate) fn shows(&self, sensor: &SensorCamera) -> bool {
        self.configs
            .0
            .get(sensor.config_index)
            .is_some_and(|config| {
                self.streams.iter().any(|(stream, visible)| {
                    visible.0 && stream.render_local && stream.msg_name == config.camera_name
                })
            })
    }
}

/// Local previews render only visible panes, at the configured wall-clock rate.
/// UI samples the output texture; only auto-AGC LWIR reads back its temp map.
fn update_local_sensor_activity(
    panes: VisibleSensorPanes,
    mut cameras: Query<(&SensorCamera, &mut Camera), Without<ThermalMaskPass>>,
    mut passes: Query<(&ThermalMaskPass, &mut Camera), Without<SensorCamera>>,
    mut last_frames: Local<HashMap<usize, Instant>>,
) {
    let now = Instant::now();
    for (sensor, mut camera) in &mut cameras {
        let Some(config) = panes.configs.0.get(sensor.config_index) else {
            continue;
        };
        let interval = Duration::from_secs_f32(1.0 / config.fps.clamp(1.0, 60.0));
        camera.is_active = panes.shows(sensor)
            && last_frames
                .get(&sensor.config_index)
                .is_none_or(|last| now.duration_since(*last) >= interval);
        if camera.is_active {
            last_frames.insert(sensor.config_index, now);
        }
        for (pass, mut pass_camera) in &mut passes {
            if pass.config_index == sensor.config_index {
                pass_camera.is_active = camera.is_active;
            }
        }
    }
}

fn update_local_auto_agc(world: &mut World) {
    let temp_frames: Vec<_> = world
        .resource::<SensorFrameReceiver>()
        .0
        .try_iter()
        .map(|(name, _, bytes, _, _)| (name, bytes))
        .collect();
    update_auto_agc(world, &temp_frames);
}

fn sensor_camera_render_layers(config: &SensorCameraConfig) -> RenderLayers {
    // LWIR receives exhaust through the temperature/emissivity mask. Keeping
    // the visible particle layer out of that scene pass prevents visible RGB
    // art from leaking into the calibrated thermal terrain response.
    let mut layers = RenderLayers::default();
    if config.effect != "lwir" {
        layers = layers.with(crate::plugins::render_layer_alloc::THRUSTER_PARTICLES_RENDER_LAYER);
    }
    if config.cinematic {
        layers = layers.with(CINEMATIC_EARTH_RENDER_LAYER);
    }
    if config.show_ellipsoids {
        layers = layers.with(ELLIPSOID_RENDER_LAYER);
    }
    layers
}

fn sensor_camera_order(config_index: usize) -> isize {
    // Reserve consecutive (sensor, thermal_mask) order pairs well before main views.
    -(100 + config_index as isize * 2)
}

fn thermal_mask_camera_order(camera_order: isize) -> isize {
    camera_order + 1
}

fn thermal_mask_camera(camera_order: isize) -> Camera {
    Camera {
        order: thermal_mask_camera_order(camera_order),
        is_active: false,
        clear_color: ClearColorConfig::Custom(Color::linear_rgba(0.0, 0.0, 0.0, 0.0)),
        output_mode: CameraOutputMode::Write {
            blend_state: Some(BlendState::REPLACE),
            clear_color: ClearColorConfig::None,
        },
        ..default()
    }
}

fn thermal_mask_camera_3d() -> Camera3d {
    Camera3d {
        depth_load_op: Camera3dDepthLoadOp::Load,
        depth_texture_usages: (TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING)
            .into(),
    }
}

fn sync_thermal_mask_output_settings(
    sensors: Query<(&SensorCamera, &SensorOutputSettings), Without<ThermalMaskPass>>,
    mut masks: Query<(&ThermalMaskPass, &mut SensorOutputSettings), Without<SensorCamera>>,
) {
    for (mask, mut mask_settings) in &mut masks {
        if let Some((_, sensor_settings)) = sensors
            .iter()
            .find(|(sensor, _)| sensor.config_index == mask.config_index)
        {
            *mask_settings = *sensor_settings;
        }
    }
}

pub(crate) fn update_sensor_camera_render_layers(
    configs: Res<SensorCameraConfigs>,
    mut sensor_cameras: Query<(&SensorCamera, &mut RenderLayers), Without<ThermalMaskPass>>,
) {
    for (sensor_cam, mut layers) in &mut sensor_cameras {
        let Some(config) = configs.0.get(sensor_cam.config_index) else {
            continue;
        };
        let desired_layers = sensor_camera_render_layers(config);
        if *layers != desired_layers {
            *layers = desired_layers;
        }
    }
}

fn update_sensor_output_seed(
    timestamp: Option<Res<CurrentTimestamp>>,
    mut query: Query<&mut SensorOutputSettings>,
) {
    let timestamp = timestamp.map_or(0, |timestamp| timestamp.0.0 as u64);
    let seed = (timestamp ^ (timestamp >> 32)) as u32;
    for mut settings in &mut query {
        settings.mode.w = seed;
    }
}

type ThermalMaskSourceMeshes<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static Mesh3d),
    (
        Without<ThermalMaskProxy>,
        Without<bevy_cesium::CesiumPrimitive>,
    ),
>;

fn tag_matches_object(tag: &ThermalTagConfig, object_eql: &str) -> bool {
    object_eql
        .strip_prefix(&tag.entity_name)
        .is_some_and(|suffix| suffix.starts_with(".world_pos"))
}

/// Indexes of node tags outside `settled` whose entity has all its models loaded.
fn unmatched_node_tags<'a>(
    tags: &[ThermalTagConfig],
    objects: impl Iterator<Item = (Entity, &'a str)> + Clone,
    loaded: &HashSet<Entity>,
    settled: &HashSet<usize>,
) -> Vec<usize> {
    let is_unmatched = |index: usize, tag: &ThermalTagConfig| {
        let mut models = objects
            .clone()
            .filter(|(_, eql)| tag_matches_object(tag, eql))
            .peekable();
        tag.node.is_some()
            && !settled.contains(&index)
            && models.peek().is_some()
            && models.all(|(object, _)| loaded.contains(&object))
    };
    tags.iter()
        .enumerate()
        .filter(|(index, tag)| is_unmatched(*index, tag))
        .map(|(index, _)| index)
        .collect()
}

fn resolve_thermal_tag<'a>(
    tags: &'a [ThermalTagConfig],
    object_eql: &str,
    ancestor_names: &[&str],
) -> Option<&'a ThermalTagConfig> {
    let mut entity_default = None;
    let mut best_node: Option<(usize, &'a ThermalTagConfig)> = None;
    for tag in tags {
        if !tag_matches_object(tag, object_eql) {
            continue;
        }
        match tag.node.as_deref() {
            Some(node_name) => {
                if let Some(depth) = ancestor_names.iter().position(|&name| name == node_name)
                    && best_node.is_none_or(|(best_depth, _)| depth < best_depth)
                {
                    best_node = Some((depth, tag));
                }
            }
            None => {
                if entity_default.is_none() {
                    entity_default = Some(tag);
                }
            }
        }
    }
    best_node.map(|(_, tag)| tag).or(entity_default)
}

#[allow(clippy::too_many_arguments)]
fn spawn_thermal_mask_proxies(
    mut commands: Commands,
    tags: Res<ThermalTagConfigs>,
    source_meshes: ThermalMaskSourceMeshes,
    mut removed_meshes: RemovedComponents<Mesh3d>,
    parents: Query<&ChildOf>,
    names: Query<&Name>,
    objects: Query<(Entity, &Object3DState)>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut inspected: Local<HashSet<Entity>>,
    mut loaded_objects: Local<HashSet<Entity>>,
    // Node tags that matched a node or were already reported.
    mut settled_nodes: Local<HashSet<usize>>,
    mut material_cache: Local<HashMap<(u32, u32), Handle<StandardMaterial>>>,
) {
    for entity in removed_meshes.read() {
        inspected.remove(&entity);
    }
    if tags.0.is_empty() {
        return;
    }
    let mut object_loaded = false;
    for (mesh_entity, mesh) in &source_meshes {
        if inspected.contains(&mesh_entity) {
            continue;
        }
        let mut ancestor = mesh_entity;
        let mut ancestor_names: Vec<&str> = Vec::new();
        let object = loop {
            if let Ok(name) = names.get(ancestor) {
                ancestor_names.push(name.as_str());
            }
            if let Ok((_, object)) = objects.get(ancestor) {
                break Some(object);
            }
            let Ok(parent) = parents.get(ancestor) else {
                break None;
            };
            ancestor = parent.parent();
        };
        let tag = object
            .and_then(|object| resolve_thermal_tag(&tags.0, &object.data.eql, &ancestor_names));
        if let Some(tag) = tag {
            let key = (tag.temperature_c.to_bits(), tag.emissivity.to_bits());
            let material = material_cache
                .entry(key)
                .or_insert_with(|| {
                    materials.add(StandardMaterial {
                        base_color: LinearRgba::from_vec4(thermal_mask_rgba(
                            tag.temperature_c,
                            tag.emissivity,
                        ))
                        .into(),
                        unlit: true,
                        ..default()
                    })
                })
                .clone();
            commands.spawn((
                Mesh3d(mesh.0.clone()),
                MeshMaterial3d(material),
                Transform::IDENTITY,
                RenderLayers::layer(THERMAL_MASK_RENDER_LAYER),
                bevy::light::NotShadowCaster,
                bevy::light::NotShadowReceiver,
                ThermalMaskProxy,
                ChildOf(mesh_entity),
                Name::new("thermal mask proxy"),
            ));
        }
        // Only permanently stop re-checking a mesh once its ancestor chain
        // actually resolved to an Object3DState. If `object` is still
        // `None` here, the entity's hierarchy may simply not be fully
        // linked up yet on this frame (e.g. during initial GLB scene
        // spawn), and should be retried on a later frame rather than
        // blacklisted forever.
        if let Some(object) = object {
            inspected.insert(mesh_entity);
            object_loaded |= loaded_objects.insert(ancestor);
            for (index, tag) in tags.0.iter().enumerate() {
                if tag_matches_object(tag, &object.data.eql)
                    && tag
                        .node
                        .as_deref()
                        .is_some_and(|node| ancestor_names.contains(&node))
                {
                    settled_nodes.insert(index);
                }
            }
        }
    }
    if !object_loaded {
        return;
    }
    let objects = objects
        .iter()
        .map(|(entity, object)| (entity, object.data.eql.as_str()));
    for index in unmatched_node_tags(&tags.0, objects, &loaded_objects, &settled_nodes) {
        let tag = &tags.0[index];
        bevy::log::warn!(
            entity = tag.entity_name,
            node = tag.node,
            "thermal_tag node matches no mesh in the entity's model; check the GLB node name"
        );
        settled_nodes.insert(index);
    }
}

/// Split an absolute translation across the floating-origin grid.
///
/// `Transform` alone is not the position. `big_space` moves a translation past
/// `maximum_distance_from_origin` into `GridCell` in `PostUpdate`, so writing
/// the absolute value back the next frame while leaving the cell where it
/// landed makes the two add up, and the entity walks a further cell out on
/// every frame after that.
fn place_on_grid(
    settings: &crate::spatial::FloatingOriginSettings,
    cell: &mut crate::spatial::GridCell,
    transform: &mut Transform,
    translation: DVec3,
) {
    let (new_cell, local_translation) = settings.translation_to_grid(translation);
    *cell = new_cell;
    transform.translation = local_translation;
}

#[derive(Default)]
struct WorldPosLog {
    missing_since: Vec<Option<Instant>>,
    last_emit: Vec<Option<Instant>>,
}

struct CachedWorldPos {
    len: usize,
    newest: Option<impeller::types::Timestamp>,
    sample_ts: Option<impeller::types::Timestamp>,
    world_pos: Option<impeller_wkt::WorldPos>,
}

fn cached_world_pos(
    cache: &impeller_bevy::TelemetryCache,
    id: &ComponentId,
    ts: impeller::types::Timestamp,
) -> CachedWorldPos {
    let Some(series) = cache.series(id) else {
        return CachedWorldPos {
            len: 0,
            newest: None,
            sample_ts: None,
            world_pos: None,
        };
    };
    let newest = series.last_key_value().map(|(timestamp, _)| *timestamp);
    let (sample_ts, world_pos) = match series.range(..=ts).next_back() {
        Some((timestamp, value)) => (Some(*timestamp), value.as_world_pos()),
        None => (None, None),
    };
    CachedWorldPos {
        len: series.len(),
        newest,
        sample_ts,
        world_pos,
    }
}

fn log_world_pos(
    log: &mut WorldPosLog,
    index: usize,
    camera: &str,
    render_ts: i64,
    cached: &CachedWorldPos,
) {
    if log.missing_since.len() <= index {
        log.missing_since.resize(index + 1, None);
        log.last_emit.resize(index + 1, None);
    }
    let now = Instant::now();
    // An old sample is still the pose: recording is sparse, so a camera that does not move
    // has no newer one.
    let missing = match cached.sample_ts {
        None => {
            let since = *log.missing_since[index].get_or_insert(now);
            now.duration_since(since) >= Duration::from_secs(1)
        }
        Some(_) => {
            log.missing_since[index] = None;
            false
        }
    };
    let due =
        log.last_emit[index].is_none_or(|at| now.duration_since(at) >= Duration::from_secs(1));
    if !due {
        return;
    }
    log.last_emit[index] = Some(now);
    let sample_age_ms = cached
        .sample_ts
        .map(|timestamp| render_ts.saturating_sub(timestamp.0) / 1_000);
    let newest_age_ms = cached
        .newest
        .map(|timestamp| render_ts.saturating_sub(timestamp.0) / 1_000);
    let quat = cached.world_pos.map(|world_pos| {
        let [x, y, z, w] = world_pos.att.parts().map(nox::Tensor::into_buf);
        (x, y, z, w)
    });
    if missing {
        tracing::warn!(
            camera,
            series_len = cached.len,
            sample_age_ms,
            newest_age_ms,
            ?quat,
            "sensor camera world_pos is missing at the render time"
        );
    } else {
        tracing::debug!(
            camera,
            series_len = cached.len,
            sample_age_ms,
            newest_age_ms,
            ?quat,
            "sensor camera world_pos"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn update_sensor_camera_transforms(
    configs: Res<SensorCameraConfigs>,
    mut sensor_cameras: Query<(
        Entity,
        &SensorCamera,
        &mut Transform,
        &mut SensorOutputSettings,
    )>,
    mut cells: Query<&mut crate::spatial::GridCell>,
    settings: Res<crate::spatial::FloatingOriginSettings>,
    cache: Res<impeller_bevy::TelemetryCache>,
    current_ts: Res<impeller_wkt::CurrentTimestamp>,
    coordinate: Res<crate::Coordinate>,
    geo_context: Res<GeoContext>,
    mut pose_log: Local<WorldPosLog>,
) {
    let ts = current_ts.0;
    let frame = coordinate.0.unwrap_or_default();
    for (_entity, sensor_cam, mut transform, mut output) in &mut sensor_cameras {
        let Some(config) = configs.0.get(sensor_cam.config_index) else {
            continue;
        };
        let world_pos_id = ComponentId::new(&format!("{}.world_pos", config.entity_name));
        let cached = cached_world_pos(&cache, &world_pos_id, ts);
        log_world_pos(
            &mut pose_log,
            sensor_cam.config_index,
            &config.camera_name,
            ts.0,
            &cached,
        );
        let Some(world_pos) = cached.world_pos else {
            continue;
        };
        let Some(pose) = sensor_camera_pose(config, world_pos, frame, &geo_context) else {
            continue;
        };
        transform.rotation = pose.rotation;
        output.view_rotation = Vec4::from_array(pose.rotation.to_array());
        if output.clutter.x > 0.0 {
            // Wrapped in f64: ECEF-scale positions would quantize the noise in f32.
            let period = f64::from(output.clutter.y) * CLUTTER_PERIOD_CELLS;
            let origin = pose.translation.rem_euclid(DVec3::splat(period));
            output.clutter_origin = origin.as_vec3().extend(0.0);
        }

        if let Ok(mut cell) = cells.get_mut(_entity) {
            place_on_grid(&settings, &mut cell, &mut transform, pose.translation);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn update_sensor_camera_frustum_source_transforms(
    configs: Res<SensorCameraConfigs>,
    mut sources: Query<(
        Entity,
        &SensorCameraFrustumSource,
        &mut Transform,
        &mut Projection,
    )>,
    mut cells: Query<&mut crate::spatial::GridCell>,
    settings: Res<crate::spatial::FloatingOriginSettings>,
    cache: Res<impeller_bevy::TelemetryCache>,
    current_ts: Res<impeller_wkt::CurrentTimestamp>,
    coordinate: Res<crate::Coordinate>,
    geo_context: Res<GeoContext>,
) {
    let ts = current_ts.0;
    let frame = coordinate.0.unwrap_or_default();
    for (_entity, source, mut transform, mut projection) in &mut sources {
        let Some(config) = configs.0.get(source.config_index) else {
            continue;
        };

        if let Some(pose) = sensor_camera_transform(config, &cache, ts, frame, &geo_context) {
            transform.rotation = pose.rotation;
            if let Ok(mut cell) = cells.get_mut(_entity) {
                place_on_grid(&settings, &mut cell, &mut transform, pose.translation);
            }
        }

        if let Projection::Perspective(perspective) = projection.as_mut() {
            perspective.fov = config.fov_degrees.to_radians();
            perspective.near = config.near;
            perspective.far = config.far;
            if config.height > 0 {
                perspective.aspect_ratio = config.width as f32 / config.height as f32;
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct SensorCameraPose {
    translation: DVec3,
    rotation: Quat,
}

fn sensor_camera_transform(
    config: &SensorCameraConfig,
    cache: &impeller_bevy::TelemetryCache,
    ts: impeller::types::Timestamp,
    frame: GeoFrame,
    geo_context: &GeoContext,
) -> Option<SensorCameraPose> {
    let world_pos_id = ComponentId::new(&format!("{}.world_pos", config.entity_name));
    let value = cache.get_at_or_before(&world_pos_id, ts)?;
    let world_pos = value.as_world_pos()?;
    sensor_camera_pose(config, world_pos, frame, geo_context)
}

fn sensor_camera_pose(
    config: &SensorCameraConfig,
    world_pos: impeller_wkt::WorldPos,
    frame: GeoFrame,
    geo_context: &GeoContext,
) -> Option<SensorCameraPose> {
    let entity_pos: DVec3 = {
        let [x, y, z] = world_pos.pos.parts().map(nox::Tensor::into_buf);
        DVec3::new(x, y, z)
    };
    let entity_att: bevy::math::DQuat = {
        let [i, j, k, w] = world_pos.att.parts().map(nox::Tensor::into_buf);
        bevy::math::DQuat::from_xyzw(i, j, k, w)
    };

    let pos_offset_body = DVec3::new(
        config.pos_offset[0],
        config.pos_offset[1],
        config.pos_offset[2],
    );
    let [roll_deg, pitch_deg, yaw_deg] = config.rot_offset;
    let rot_offset_body = bevy::math::DQuat::from_axis_angle(DVec3::X, roll_deg.to_radians())
        * bevy::math::DQuat::from_axis_angle(DVec3::Y, pitch_deg.to_radians())
        * bevy::math::DQuat::from_axis_angle(DVec3::Z, yaw_deg.to_radians());

    let cam_forward_body = rot_offset_body * DVec3::X;
    let cam_up_body = rot_offset_body * DVec3::Z;
    let cam_pos = entity_pos + entity_att * pos_offset_body;
    let cam_forward = entity_att * cam_forward_body;
    let cam_up = entity_att * cam_up_body;

    if !cam_pos.is_finite()
        || !cam_forward.is_finite()
        || !cam_up.is_finite()
        || cam_forward.length_squared() <= 1e-12
    {
        return None;
    }

    Some(SensorCameraPose {
        translation: GeoPosition(frame, cam_pos).to_bevy(geo_context),
        rotation: GeoRotation::look_at(frame, cam_forward, Some(cam_up), geo_context)
            .to_bevy(geo_context)
            .as_quat(),
    })
}

// ---------------------------------------------------------------------------
// Render-world systems (GPU readback)
// ---------------------------------------------------------------------------

type ImageCopierQuery<'w, 's> = Query<
    'w,
    's,
    (
        Option<&'static ImageCopier>,
        Option<&'static TempMapCopier>,
        &'static ReadbackArmed,
        &'static Camera,
    ),
>;

fn image_copy_extract(
    mut commands: Commands,
    headless_mode: Option<Res<HeadlessMode>>,
    image_copiers: Extract<ImageCopierQuery>,
    current_timestamp: Extract<Res<CurrentTimestamp>>,
    msg_tx: Extract<Option<Res<MsgPacketTx>>>,
    mut last_temp_readback: Local<HashMap<String, Timestamp>>,
) {
    let headless = headless_mode.is_some();
    let mut copiers = Vec::new();
    for (copier, temp_map_copier, readback_armed, camera) in image_copiers.iter() {
        let is_active = if headless {
            readback_armed.0
        } else {
            readback_armed.0 || camera.is_active
        };
        if let Some(copier) = copier {
            let mut main = copier.clone();
            main.is_active = is_active;
            copiers.push(main);
        }
        if let Some(TempMapCopier {
            copier: temp,
            interval_us,
        }) = temp_map_copier
        {
            let mut temp = temp.clone();
            let last = last_temp_readback.get(&temp.camera_name).copied();
            // abs_diff keeps adapting after a replay seeks backwards.
            temp.is_active = is_active
                && last.is_none_or(|last| current_timestamp.0.0.abs_diff(last.0) >= *interval_us);
            if temp.is_active {
                last_temp_readback.insert(temp.camera_name.clone(), current_timestamp.0);
            }
            copiers.push(temp);
        }
    }
    let direct_msg_tx = if headless {
        msg_tx.as_deref().cloned()
    } else {
        None
    };
    commands.insert_resource(ImageCopiers(copiers, current_timestamp.0, direct_msg_tx));
}

struct InFlightSlot(Arc<AtomicBool>);

impl Drop for InFlightSlot {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

struct MappedBufferGuard<'a>(&'a Buffer);

impl Drop for MappedBufferGuard<'_> {
    fn drop(&mut self) {
        self.0.unmap();
    }
}

enum ReadbackMapOutcome {
    Mapped,
    Failed,
    TimedOut,
}

fn claim_readback_slot(in_flight: &[Arc<AtomicBool>], preferred: usize) -> Option<usize> {
    (0..in_flight.len())
        .map(|offset| (preferred + offset) % in_flight.len())
        .find(|&index| !in_flight[index].swap(true, Ordering::AcqRel))
}

struct ReadbackJob {
    buffer: Buffer,
    in_flight: Option<InFlightSlot>,
    _pending: PendingReadback,
    camera_name: String,
    timestamp: Timestamp,
    width: u32,
    height: u32,
    pixel_format: ReadbackPixelFormat,
    direct_msg_tx: Option<MsgPacketTx>,
}

struct SensorReadbackWorker {
    sender: Option<std::sync::mpsc::Sender<ReadbackJob>>,
    #[cfg(not(all(feature = "wasm-cut", target_family = "wasm")))]
    handle: Option<std::thread::JoinHandle<()>>,
    #[cfg(all(feature = "wasm-cut", target_family = "wasm"))]
    handle: Option<()>,
}

impl SensorReadbackWorker {
    fn new(
        index: usize,
        render_device: RenderDevice,
        frame_sender: SensorFrameSender,
    ) -> Result<Self, std::io::Error> {
        #[cfg(all(feature = "wasm-cut", target_family = "wasm"))]
        {
            let _ = (index, render_device, frame_sender);
            Ok(Self {
                sender: None,
                handle: None,
            })
        }
        #[cfg(not(all(feature = "wasm-cut", target_family = "wasm")))]
        {
            let (sender, receiver) = std::sync::mpsc::channel::<ReadbackJob>();
            let handle = std::thread::Builder::new()
                .name(format!("sensor-readback-{index}"))
                .spawn(move || {
                    while let Ok(mut job) = receiver.recv() {
                        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            readback_sensor_frame(&render_device, &frame_sender, &mut job);
                        }))
                        .is_err()
                        {
                            tracing::error!(
                                worker = index,
                                "sensor readback worker recovered from panic"
                            );
                        }
                    }
                })?;
            Ok(Self {
                sender: Some(sender),
                handle: Some(handle),
            })
        }
    }

    fn send(&self, job: ReadbackJob) {
        if let Some(sender) = &self.sender {
            let _ = sender.send(job);
        }
    }
}

impl Drop for SensorReadbackWorker {
    fn drop(&mut self) {
        self.sender.take();
        #[cfg(not(all(feature = "wasm-cut", target_family = "wasm")))]
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
        #[cfg(all(feature = "wasm-cut", target_family = "wasm"))]
        {
            self.handle.take();
        }
    }
}

fn release_slot_after_late_map<E: Send + 'static>(
    receiver: crossbeam_channel::Receiver<Result<(), E>>,
    buffer: Buffer,
    slot: Option<InFlightSlot>,
) {
    #[cfg(all(feature = "wasm-cut", target_family = "wasm"))]
    {
        let _ = (receiver, buffer, slot);
    }
    #[cfg(not(all(feature = "wasm-cut", target_family = "wasm")))]
    {
        let _ = std::thread::Builder::new()
            .name("sensor-readback-late-map".to_string())
            .spawn(move || {
                if let Ok(Ok(())) = receiver.recv() {
                    drop(MappedBufferGuard(&buffer));
                }
                drop(slot);
            });
    }
}

fn readback_sensor_frame(
    render_device: &RenderDevice,
    frame_sender: &SensorFrameSender,
    job: &mut ReadbackJob,
) {
    let map_started = Instant::now();
    let (sender, receiver) = crossbeam_channel::bounded(1);
    job.buffer
        .slice(..)
        .map_async(MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
    let deadline = Instant::now() + READBACK_MAP_TIMEOUT;
    let outcome = loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            break ReadbackMapOutcome::TimedOut;
        }
        let _ = render_device.poll(PollType::Wait {
            submission_index: None,
            timeout: Some(remaining.min(Duration::from_millis(20))),
        });
        match receiver.try_recv() {
            Ok(Ok(())) => break ReadbackMapOutcome::Mapped,
            Ok(Err(err)) => {
                tracing::warn!(
                    camera = %job.camera_name,
                    %err,
                    "sensor buffer map failed"
                );
                break ReadbackMapOutcome::Failed;
            }
            Err(crossbeam_channel::TryRecvError::Empty) => {
                std::thread::sleep(Duration::from_micros(200));
            }
            Err(crossbeam_channel::TryRecvError::Disconnected) => {
                tracing::warn!(
                    camera = %job.camera_name,
                    "sensor buffer map callback disconnected"
                );
                break ReadbackMapOutcome::Failed;
            }
        }
    };
    let map_wait_elapsed = map_started.elapsed();
    match outcome {
        ReadbackMapOutcome::Mapped => {}
        ReadbackMapOutcome::Failed => return,
        ReadbackMapOutcome::TimedOut => {
            tracing::warn!(
                camera = %job.camera_name,
                timeout_ms = READBACK_MAP_TIMEOUT.as_millis(),
                "sensor buffer map timed out; waiting to release readback slot"
            );
            release_slot_after_late_map(receiver, job.buffer.clone(), job.in_flight.take());
            return;
        }
    }

    let copy_started = Instant::now();
    let mapped_buffer = MappedBufferGuard(&job.buffer);
    let buffer_slice = job.buffer.slice(..);
    let data = buffer_slice.get_mapped_range();
    let width = job.width as usize;
    let height = job.height as usize;
    let row_bytes = width * 4;
    let aligned_row_bytes = RenderDevice::align_copy_bytes_per_row(row_bytes);
    let frame = match job.pixel_format {
        ReadbackPixelFormat::Rgba8 => {
            let required_len = height * row_bytes;
            let mut out = vec![0u8; required_len];
            if row_bytes == aligned_row_bytes {
                let copy_len = required_len.min(data.len());
                out[..copy_len].copy_from_slice(&data[..copy_len]);
            } else {
                for (row_idx, chunk) in data.chunks(aligned_row_bytes).take(height).enumerate() {
                    let len = row_bytes.min(chunk.len());
                    let start = row_idx * row_bytes;
                    if start + len <= out.len() {
                        out[start..start + len].copy_from_slice(&chunk[..len]);
                    }
                }
            }
            out
        }
        ReadbackPixelFormat::Gray8Monochrome => {
            let mut out = Vec::with_capacity(width * height);
            // Copy each row via memcpy first so mapped GPU WC memory is read
            // with streaming loads instead of strided single-byte reads.
            let mut row_buf = vec![0u8; row_bytes];
            for chunk in data.chunks(aligned_row_bytes).take(height) {
                let len = row_bytes.min(chunk.len());
                row_buf[..len].copy_from_slice(&chunk[..len]);
                out.extend(row_buf[..len].as_chunks::<4>().0.iter().map(|px| px[0]));
            }
            out
        }
        ReadbackPixelFormat::Gray8Luma => {
            let mut out = Vec::with_capacity(width * height);
            let mut row_buf = vec![0u8; row_bytes];
            for chunk in data.chunks(aligned_row_bytes).take(height) {
                let len = row_bytes.min(chunk.len());
                row_buf[..len].copy_from_slice(&chunk[..len]);
                out.extend(row_buf[..len].as_chunks::<4>().0.iter().map(|px| {
                    ((77 * u32::from(px[0]) + 150 * u32::from(px[1]) + 29 * u32::from(px[2]) + 128)
                        >> 8) as u8
                }));
            }
            out
        }
    };
    drop(data);
    drop(mapped_buffer);
    SENSOR_STAGE_TIMINGS.record_readback(map_wait_elapsed, copy_started.elapsed());
    if let Some(tx) = &job.direct_msg_tx {
        let mut pkt =
            LenPacket::msg_with_timestamp(msg_id(&job.camera_name), job.timestamp, frame.len());
        pkt.extend_from_slice(&frame);
        if tx.0.try_send(Some(pkt)).is_err() {
            tracing::debug!(
                camera = %job.camera_name,
                "render server: MsgPacketTx queue full; dropping frame"
            );
        }
        return;
    }
    let _ = frame_sender.0.send((
        job.camera_name.clone(),
        job.timestamp,
        frame,
        job.width,
        job.height,
    ));
}

#[allow(clippy::too_many_arguments)]
fn image_copy_driver(
    image_copiers: Res<ImageCopiers>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    gpu_images: Res<RenderAssets<bevy::render::texture::GpuImage>>,
    frame_sender: Res<SensorFrameSender>,
    readback_status: Res<SensorReadbackStatus>,
    mut buffer_toggle: ResMut<BufferToggle>,
    mut workers: Local<Vec<SensorReadbackWorker>>,
    mut metrics: ResMut<SensorCameraRenderMetrics>,
) {
    if image_copiers.0.is_empty() {
        return;
    }
    let _span = tracing::info_span!("sensor_camera_image_copy_driver").entered();
    let copy_start = Instant::now();
    if buffer_toggle.0.len() < image_copiers.0.len() {
        buffer_toggle.0.resize(image_copiers.0.len(), 0);
    }
    if workers.is_empty() {
        for index in 0..READBACK_WORKER_COUNT {
            match SensorReadbackWorker::new(index, render_device.clone(), frame_sender.clone()) {
                Ok(readback_worker) => workers.push(readback_worker),
                Err(err) => {
                    tracing::error!("failed to start sensor readback worker: {err}");
                    return;
                }
            }
        }
    }

    let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor::default());
    let mut jobs = Vec::new();

    for (i, image_copier) in image_copiers.0.iter().enumerate() {
        if !image_copier.is_active {
            continue;
        }
        let Some(src_image) = gpu_images.get(&image_copier.src_image) else {
            continue;
        };

        let block_dimensions = src_image.texture_descriptor.format.block_dimensions();
        let block_size = src_image
            .texture_descriptor
            .format
            .block_copy_size(None)
            .unwrap();

        let padded_bytes_per_row = RenderDevice::align_copy_bytes_per_row(
            (src_image.texture_descriptor.size.width as usize / block_dimensions.0 as usize)
                * block_size as usize,
        );

        let preferred = buffer_toggle.0[i];
        let buffer_count = image_copier.buffers.len();
        let Some(buf_idx) = claim_readback_slot(&image_copier.in_flight, preferred) else {
            tracing::debug!(
                camera = %image_copier.camera_name,
                "sensor readback ring full; dropping frame"
            );
            continue;
        };
        encoder.copy_texture_to_buffer(
            src_image.texture.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &image_copier.buffers[buf_idx],
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(
                        std::num::NonZero::<u32>::new(padded_bytes_per_row as u32)
                            .unwrap()
                            .into(),
                    ),
                    rows_per_image: None,
                },
            },
            src_image.texture_descriptor.size,
        );
        buffer_toggle.0[i] = (buf_idx + 1) % buffer_count;
        jobs.push((
            i,
            ReadbackJob {
                buffer: image_copier.buffers[buf_idx].clone(),
                in_flight: Some(InFlightSlot(image_copier.in_flight[buf_idx].clone())),
                _pending: PendingReadback::new(readback_status.clone()),
                camera_name: image_copier.camera_name.clone(),
                timestamp: image_copiers.1,
                width: image_copier.width,
                height: image_copier.height,
                pixel_format: image_copier.pixel_format,
                direct_msg_tx: if image_copier.direct_db_emit {
                    image_copiers.2.clone()
                } else {
                    None
                },
            },
        ));
    }

    if !jobs.is_empty() {
        render_queue.submit(std::iter::once(encoder.finish()));
    }
    for (index, job) in jobs {
        workers[index % workers.len()].send(job);
    }
    metrics.image_copy_driver_ms = copy_start.elapsed().as_secs_f64() * 1000.0;
}

// ---------------------------------------------------------------------------
// Patch video panel dimensions once sensor camera configs arrive
// ---------------------------------------------------------------------------

/// A video panel named after a sensor camera takes that camera's frame format,
/// which can load after the panel spawns.
pub fn patch_sensor_view_dims(
    configs: Res<SensorCameraConfigs>,
    mut streams: Query<(
        &mut crate::ui::video_stream::VideoStream,
        &mut crate::ui::video_stream::VideoFrameCache,
    )>,
) {
    if configs.0.is_empty() {
        return;
    }
    for (mut stream, mut cache) in streams.iter_mut() {
        if let Some(config) = configs.0.iter().find(|c| c.camera_name == stream.msg_name) {
            stream.render_local = config.render_local;
            if config.format == "h264" {
                if stream.raw_dims.take().is_some() || !cache.is_h264 {
                    *cache = crate::ui::video_stream::VideoFrameCache::default();
                }
            } else {
                let format = if config.format == "gray8" {
                    crate::ui::video_stream::RawPixelFormat::Gray8
                } else {
                    crate::ui::video_stream::RawPixelFormat::Rgba8
                };
                let dimensions = (config.width, config.height, format);
                if stream.raw_dims != Some(dimensions) || cache.is_h264 {
                    stream.raw_dims = Some(dimensions);
                    *cache = crate::ui::video_stream::VideoFrameCache::for_raw();
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Headless render server helpers
// ---------------------------------------------------------------------------

/// Arm or disarm GPU readback for specific cameras by name.
/// Called by the headless render server to control which cameras perform
/// expensive GPU texture-to-buffer copies.
pub fn set_readback_armed(world: &mut World, camera_names: &[String], armed: bool) {
    let configs = world.resource::<SensorCameraConfigs>();
    let target_indices: Vec<usize> = camera_names
        .iter()
        .filter_map(|name| configs.0.iter().position(|c| &c.camera_name == name))
        .collect();

    let mut query = world.query::<(&SensorCamera, &mut ReadbackArmed)>();
    for (sensor, mut readback) in query.iter_mut(world) {
        if target_indices.contains(&sensor.config_index) {
            readback.0 = armed;
        }
    }
}

/// Toggle `Camera.is_active` for specific sensor cameras by name. Bevy's
/// render extract skips inactive cameras, so flipping this off between
/// scheduled frames prevents the GPU from rendering an unread scene on every
/// polling iteration. Headless steady state is "all sensor cameras inactive";
/// the render-server flips the due set on for each `render_and_emit` cycle
/// and back off afterwards.
pub fn set_cameras_active(world: &mut World, camera_names: &[String], active: bool) {
    let configs = world.resource::<SensorCameraConfigs>();
    let target_indices: Vec<usize> = camera_names
        .iter()
        .filter_map(|name| configs.0.iter().position(|c| &c.camera_name == name))
        .collect();

    {
        let mut query = world.query::<(&SensorCamera, &mut Camera)>();
        for (sensor, mut camera) in query.iter_mut(world) {
            if target_indices.contains(&sensor.config_index) {
                camera.is_active = active;
            }
        }
    }
    let mut passes = world.query::<(&ThermalMaskPass, &mut Camera)>();
    for (pass, mut camera) in passes.iter_mut(world) {
        if target_indices.contains(&pass.config_index) {
            camera.is_active = active;
        }
    }
}

fn percentile_bin(histogram: &[u32; 256], fraction: f32) -> u8 {
    let total: u32 = histogram.iter().sum();
    let threshold = ((total as f32 * fraction.clamp(0.0, 1.0)).ceil() as u32).max(1);
    let mut seen = 0;
    for (value, count) in histogram.iter().enumerate() {
        seen += count;
        if seen >= threshold {
            return value as u8;
        }
    }
    255
}

/// The shader writes the temperature map over `agc.stats_range_c`.
fn stats_bin_to_c(bin: u8, [low_c, high_c]: [f32; 2]) -> f32 {
    low_c + f32::from(bin) / 255.0 * (high_c - low_c)
}

/// Fraction of the configured outlier cut occupied by clipped hot samples.
///
/// Boson's outlier cut keeps unusually hot objects out of level/span while
/// ACE shifts the remaining shades lighter or darker. The temperature map
/// clips at the top of `agc.stats_range_c`, so bin 255 is the only indication
/// that a source exceeds the calibrated scene range. Normalizing its occupancy
/// by the excluded upper-tail width makes a filled tail a unit response.
fn clipped_hot_tail_weight(histogram: &[u32; 256], high_fraction: f32) -> f32 {
    let clipped_count = histogram[255];
    let excluded_tail_fraction = 1.0 - high_fraction.clamp(0.0, 1.0);
    if clipped_count == 0 || excluded_tail_fraction <= 0.0 {
        return 0.0;
    }
    let total: u32 = histogram.iter().sum();
    let clipped_fraction = clipped_count as f32 / total.max(1) as f32;
    (clipped_fraction / excluded_tail_fraction).min(1.0)
}

/// Adapt LWIR level/span/gamma from the pre-AGC temperature-map readback.
///
/// Statistics come from the scene temperature field with sky masked out, so
/// they are independent of the current AGC state: a maneuver through
/// sky-only views can freeze adaptation but can never latch it.
pub fn update_auto_agc(world: &mut World, temp_frames: &[(String, Vec<u8>)]) {
    if temp_frames.is_empty() {
        return;
    }
    let agc_started = Instant::now();
    world.resource_scope(|world, configs: Mut<SensorCameraConfigs>| {
        let mut cameras =
            world.query::<(&SensorCamera, &SensorEffect, &mut SensorOutputSettings)>();
        for (camera, effect, mut settings) in cameras.iter_mut(world) {
            let SensorEffect::Lwir(LwirParams { agc, .. }) = effect else {
                continue;
            };
            let Some(config) = configs.0.get(camera.config_index) else {
                continue;
            };
            if let Some((_, bytes)) = temp_frames.iter().find(|(name, _)| {
                name.strip_suffix(TEMP_MAP_SUFFIX) == Some(config.camera_name.as_str())
            }) {
                adapt_agc(&config.camera_name, agc, bytes, &mut settings);
            }
        }
    });
    SENSOR_STAGE_TIMINGS.record_agc(agc_started.elapsed());
}

fn adapt_agc(
    camera_name: &str,
    agc: &impeller_wkt::LwirAgc,
    temp_map: &[u8],
    settings: &mut SensorOutputSettings,
) {
    let mut histogram = [0u32; 256];
    let mut sky = 0u32;
    for pixel in temp_map.as_chunks::<4>().0 {
        if pixel[1] >= 128 {
            sky += 1;
        } else {
            histogram[pixel[0] as usize] += 1;
        }
    }
    let ground: u32 = histogram.iter().sum();
    let ground_fraction = ground as f32 / (ground + sky).max(1) as f32;
    if ground == 0 || ground_fraction < agc.min_ground_fraction {
        tracing::debug!(
            camera = camera_name,
            ground_fraction,
            "lwir agc frozen: sky-dominant frame"
        );
        return;
    }
    let percentile_c =
        |fraction| stats_bin_to_c(percentile_bin(&histogram, fraction), agc.stats_range_c);
    let candidate_min = percentile_c(agc.low);
    let candidate_max = percentile_c(agc.high)
        .max(candidate_min + agc.min_span_c)
        .min(candidate_min + agc.max_span_c);
    let median_c = percentile_c(0.5);
    let hot_tail_weight = clipped_hot_tail_weight(&histogram, agc.high);
    let history = agc.smoothing;
    settings.agc.x = settings.agc.x * history + candidate_min * (1.0 - history);
    settings.agc.y = settings.agc.y * history + candidate_max * (1.0 - history);

    let span = (settings.agc.y - settings.agc.x).max(1.0e-3);
    let median_signal = (median_c - settings.agc.x) / span;
    if (0.02..=0.98).contains(&median_signal) {
        let target_median =
            agc.target_median + hot_tail_weight * (agc.hot_tail_median - agc.target_median);
        let candidate_gamma =
            (target_median.ln() / median_signal.ln()).clamp(agc.gamma_range[0], agc.gamma_range[1]);
        settings.legacy.z = settings.legacy.z * history + candidate_gamma * (1.0 - history);
    }
    tracing::debug!(
        camera = camera_name,
        min_c = settings.agc.x,
        max_c = settings.agc.y,
        gamma = settings.legacy.z,
        clipped_hot_tail_weight = hot_tail_weight,
        ground_fraction,
        "lwir agc update"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_geo_frames::GeoOrigin;

    fn camera_config(pos_offset: [f64; 3]) -> SensorCameraConfig {
        SensorCameraConfig {
            entity_name: "vehicle".into(),
            camera_name: "camera".into(),
            width: 640,
            height: 480,
            fov_degrees: 90.0,
            near: 0.1,
            far: 100_000.0,
            pos_offset,
            rot_offset: [0.0; 3],
            format: "rgba8".into(),
            effect: String::new(),
            effect_params: Default::default(),
            create_frustum: false,
            show_ellipsoids: false,
            frustums_color: Default::default(),
            projection_color: Default::default(),
            frustums_thickness: 0.006,
            fps: 30.0,
            ..Default::default()
        }
    }

    #[test]
    fn lwir_scene_excludes_visible_thrusters_but_normal_scene_keeps_them() {
        let mut config = camera_config([0.0; 3]);
        let particle_layer = RenderLayers::layer(
            crate::plugins::render_layer_alloc::THRUSTER_PARTICLES_RENDER_LAYER,
        );
        let thermal_layer = RenderLayers::layer(THERMAL_MASK_RENDER_LAYER);
        let ordinary_scene_layer = RenderLayers::default();

        config.effect = "normal".into();
        assert!(sensor_camera_render_layers(&config).intersects(&particle_layer));

        config.effect = "lwir".into();
        let occluder_layers = sensor_camera_render_layers(&config);
        assert!(occluder_layers.intersects(&ordinary_scene_layer));
        assert!(!occluder_layers.intersects(&particle_layer));
        assert!(!occluder_layers.intersects(&thermal_layer));
    }

    #[test]
    fn thermal_mask_depth_pass_precedes_mask_and_loads_shared_depth() {
        let camera_order = sensor_camera_order(0);
        let mask = thermal_mask_camera(camera_order);
        assert_eq!(camera_order + 1, mask.order);
        assert!(mask.order < 0);
        let CameraOutputMode::Write { blend_state, .. } = mask.output_mode else {
            panic!("mask pass must create a ViewTarget and write its target");
        };
        assert_eq!(blend_state, Some(BlendState::REPLACE));

        let adjacent_order = sensor_camera_order(1);
        let adjacent_mask = thermal_mask_camera(adjacent_order);
        assert_ne!(camera_order, adjacent_order);
        assert_ne!(camera_order, adjacent_mask.order);
        assert_ne!(mask.order, adjacent_order);
        assert_ne!(mask.order, adjacent_mask.order);

        let mask_camera = thermal_mask_camera_3d();
        assert!(matches!(
            mask_camera.depth_load_op,
            Camera3dDepthLoadOp::Load
        ));
    }

    #[test]
    fn thermal_mask_uses_rgba16float_and_declared_temperature_range() {
        let image = thermal_mask_target_image(16, 8);
        assert_eq!(image.texture_descriptor.format, TextureFormat::Rgba16Float);

        assert_eq!(
            thermal_mask_rgba(ThrusterThermal::MIN_TEMPERATURE_C, 0.0),
            Vec4::new(0.0, 0.0, 0.0, 1.0)
        );
        assert_eq!(
            thermal_mask_rgba(ThrusterThermal::MAX_TEMPERATURE_C, 0.95),
            Vec4::new(0.95, 0.95, 0.0, 1.0)
        );
        let encoded = thermal_mask_rgba(120.0, 1.0);
        assert!((encoded.x - 220.0 / 3100.0).abs() < f32::EPSILON);
    }

    #[test]
    fn pending_readback_tracks_job_lifetime() {
        let status = SensorReadbackStatus::default();
        let pending = PendingReadback::new(status.clone());
        assert_eq!(status.pending(), 1);
        drop(pending);
        assert_eq!(status.pending(), 0);
    }

    #[test]
    fn in_flight_slot_clears_on_drop() {
        let flag = Arc::new(AtomicBool::new(true));
        drop(InFlightSlot(flag.clone()));
        assert!(!flag.load(Ordering::Acquire));
    }

    #[test]
    fn claim_readback_slot_skips_when_ring_is_full() {
        let slots: Vec<_> = (0..4).map(|_| Arc::new(AtomicBool::new(true))).collect();
        assert_eq!(claim_readback_slot(&slots, 0), None);
        slots[2].store(false, Ordering::Release);
        assert_eq!(claim_readback_slot(&slots, 0), Some(2));
        assert!(slots[2].load(Ordering::Acquire));
    }

    #[test]
    fn late_map_releases_readback_slot() {
        let flag = Arc::new(AtomicBool::new(true));
        drop(InFlightSlot(flag.clone()));
        let slots = [flag.clone()];
        assert_eq!(claim_readback_slot(&slots, 0), Some(0));
    }

    fn world_pos(pos: DVec3, att: bevy::math::DQuat) -> impeller_wkt::WorldPos {
        impeller_wkt::WorldPos {
            att: nox::Quaternion::new(att.w, att.x, att.y, att.z),
            pos: nox::Vector3::new(pos.x, pos.y, pos.z),
        }
    }

    #[test]
    fn enu_sensor_camera_preserves_legacy_plane_mapping() {
        let context = GeoContext::default();
        let config = camera_config([1.0, 2.0, 3.0]);
        let pose = sensor_camera_pose(
            &config,
            world_pos(DVec3::new(10.0, 20.0, 30.0), bevy::math::DQuat::IDENTITY),
            GeoFrame::ENU,
            &context,
        )
        .expect("valid sensor camera pose");

        let expected_translation = DVec3::new(11.0, 33.0, -22.0);
        assert!(
            pose.translation.abs_diff_eq(expected_translation, 1e-12),
            "got {:?}, expected {expected_translation:?}",
            pose.translation
        );
        let expected_rotation = Transform::from_translation(expected_translation.as_vec3())
            .looking_at((expected_translation + DVec3::X).as_vec3(), Vec3::Y)
            .rotation;
        assert!(
            pose.rotation.dot(expected_rotation).abs() > 1.0 - 1e-6,
            "got {:?}, expected {expected_rotation:?}",
            pose.rotation
        );
    }

    #[test]
    fn positive_pitch_offset_turns_camera_toward_body_down() {
        let context = GeoContext::default();
        let mut config = camera_config([0.0, 0.0, 0.0]);
        config.rot_offset = [0.0, 10.0, 0.0];
        let pose = sensor_camera_pose(
            &config,
            world_pos(DVec3::ZERO, bevy::math::DQuat::IDENTITY),
            GeoFrame::ENU,
            &context,
        )
        .expect("valid sensor camera pose");

        let pitch = 10.0_f64.to_radians();
        let forward_enu = DVec3::new(pitch.cos(), 0.0, -pitch.sin());
        let up_enu = DVec3::new(pitch.sin(), 0.0, pitch.cos());
        let to_bevy = |vector: DVec3| DVec3::new(vector.x, vector.z, -vector.y);
        let forward = to_bevy(forward_enu);
        let expected_rotation = Transform::from_translation(pose.translation.as_vec3())
            .looking_at(
                (pose.translation + forward).as_vec3(),
                to_bevy(up_enu).as_vec3(),
            )
            .rotation;
        assert!(
            pose.rotation.dot(expected_rotation).abs() > 1.0 - 1e-6,
            "got {:?}, expected {expected_rotation:?}",
            pose.rotation
        );
    }

    #[test]
    fn ecef_sensor_camera_uses_schematic_origin_rebase() {
        let context =
            GeoContext::from(GeoOrigin::new_from_degrees(35.350664, -117.809027, 589.274));
        let ecef_r_enu = GeoFrame::ecef_R_(&GeoFrame::ENU, &context.origin);
        let entity_att = bevy::math::DQuat::from_mat3(&ecef_r_enu);
        let entity_pos = GeoFrame::ecef_M_(&GeoFrame::ENU, &context)
            .transform_point3(DVec3::new(100.0, 200.0, 300.0));
        let offset = DVec3::new(1.2, 0.0, 0.1);
        let config = camera_config(offset.to_array());

        let pose = sensor_camera_pose(
            &config,
            world_pos(entity_pos, entity_att),
            GeoFrame::ECEF,
            &context,
        )
        .expect("valid ECEF sensor camera pose");

        let camera_ecef = entity_pos + entity_att * offset;
        let expected_translation = GeoPosition(GeoFrame::ECEF, camera_ecef).to_bevy(&context);
        assert!(
            pose.translation.abs_diff_eq(expected_translation, 1e-8),
            "got {:?}, expected {expected_translation:?}",
            pose.translation
        );

        let expected_forward =
            GeoFrame::bevy_R_(&GeoFrame::ECEF, &context) * (entity_att * DVec3::X);
        let expected_up = GeoFrame::bevy_R_(&GeoFrame::ECEF, &context) * (entity_att * DVec3::Z);
        let actual_forward = pose.rotation.as_dquat() * DVec3::NEG_Z;
        let actual_up = pose.rotation.as_dquat() * DVec3::Y;
        assert!(actual_forward.abs_diff_eq(expected_forward, 1e-6));
        assert!(actual_up.abs_diff_eq(expected_up, 1e-6));

        let legacy_unrebased = DVec3::new(camera_ecef.x, camera_ecef.z, -camera_ecef.y);
        assert!(
            pose.translation.distance(legacy_unrebased) > 1.0e6,
            "ECEF pose still looks like an unrebased flat swizzle"
        );
    }

    #[test]
    fn sensor_output_shader_translates_to_webgl2() {
        let source = include_str!("assets/shaders/sensor_output.wgsl").replace(
            "#import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput",
            "struct FullscreenVertexOutput { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32> }",
        );
        let module = naga::front::wgsl::parse_str(&source).expect("valid WGSL");
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::default(),
        )
        .validate(&module)
        .expect("valid module");
        let options = naga::back::glsl::Options {
            version: naga::back::glsl::Version::Embedded {
                version: 300,
                is_webgl: true,
            },
            ..Default::default()
        };
        for entry_point in [
            "fragment",
            "fragment_lwir_temp",
            "fragment_lwir_output",
            "fragment_lwir_temp_map",
        ] {
            let pipeline = naga::back::glsl::PipelineOptions {
                shader_stage: naga::ShaderStage::Fragment,
                entry_point: entry_point.into(),
                multiview: None,
            };
            let mut glsl = String::new();
            naga::back::glsl::Writer::new(
                &mut glsl,
                &module,
                &info,
                &options,
                &pipeline,
                naga::proc::BoundsCheckPolicies::default(),
            )
            .and_then(|mut writer| writer.write())
            .unwrap_or_else(|err| panic!("WebGL2 GLSL failed for {entry_point}: {err:?}"));
        }
    }

    #[test]
    fn depth_effect_uses_output_pipeline_settings() {
        let mut config = camera_config([0.0; 3]);
        config.effect = "depth".into();
        let settings = sensor_output_settings(&config, &SensorEffect::Depth);
        assert_eq!(settings.mode.x, 3);
        assert_eq!(settings.viewport, Vec4::new(640.0, 480.0, 0.1, 100_000.0));
        assert_eq!(settings.view_rotation, Vec4::new(0.0, 0.0, 0.0, 1.0));
        assert!((settings.lens.x - 90.0_f32.to_radians()).abs() < f32::EPSILON);
        assert!((settings.lens.y - 640.0 / 480.0).abs() < f32::EPSILON);
    }

    const STATS_RANGE_C: [f32; 2] = [-60.0, 140.0];

    fn lwir_config(smoothing: f64) -> SensorCameraConfig {
        let mut config = camera_config([0.0; 3]);
        config.effect = "lwir".into();
        config.camera_name = "vehicle.ir".into();
        config.ev100 = Some(13.5);
        config.effect_params = serde_json::json!({
            "palette": "black_hot",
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
                "hot_tail_median": 0.5, "smoothing": smoothing,
                "min_span_c": 2.0, "max_span_c": 120.0, "gamma_range": [0.25, 4.0],
                "min_ground_fraction": 0.02, "stats_range_c": STATS_RANGE_C,
                "update_hz": 10.0
            }
        });
        config
    }

    #[test]
    fn lwir_profile_fills_every_uniform_slot() {
        let config = lwir_config(0.9);
        let effect = config.sensor_effect().unwrap();
        let settings = sensor_output_settings(&config, &effect);
        assert_eq!(settings.mode.xy(), UVec2::new(4, 1));
        assert_eq!(settings.lens.zw(), Vec2::from(STATS_RANGE_C));
        assert_eq!(settings.legacy, Vec4::new(0.0, 0.0, 1.0, 2.0 / 255.0));
        assert_eq!(settings.thermal, Vec4::new(30.0, -50.0, 45.0, 10.0));
        assert_eq!(settings.agc, Vec4::new(20.0, 60.0, 0.0, 0.6));
        assert_eq!(settings.sensor, Vec4::new(0.65, 2.526, 0.25, 0.1));
        assert_eq!(
            settings.range,
            Vec4::new(8.0, 0.0, (config.fov_degrees.to_radians() * 0.5).tan(), 0.0)
        );
        assert_eq!(settings.clutter, Vec4::new(1.5, 40.0, 0.6, 5.0));
    }

    fn lwir_agc_world(smoothing: f64) -> (World, Entity) {
        let config = lwir_config(smoothing);
        let effect = config.sensor_effect().unwrap();
        let settings = sensor_output_settings(&config, &effect);
        let mut world = World::new();
        world.insert_resource(SensorCameraConfigs(vec![config]));
        let camera = world
            .spawn((SensorCamera { config_index: 0 }, effect, settings))
            .id();
        (world, camera)
    }

    /// RGBA temperature-map pixels: R = temperature bin, G = sky flag.
    fn temp_map_frame(ground_bins: &[u8], sky_pixels: usize) -> (String, Vec<u8>) {
        let mut bytes = Vec::with_capacity((ground_bins.len() + sky_pixels) * 4);
        for bin in ground_bins {
            bytes.extend_from_slice(&[*bin, 0, 0, 255]);
        }
        for _ in 0..sky_pixels {
            bytes.extend_from_slice(&[0, 255, 0, 255]);
        }
        (temp_map_msg_name("vehicle.ir"), bytes)
    }

    #[test]
    fn auto_agc_converges_toward_ground_percentiles() {
        let (mut world, camera) = lwir_agc_world(0.0);
        // Uniform ground temperatures across bins 100..=200.
        let bins: Vec<u8> = (100..=200).collect();
        update_auto_agc(&mut world, &[temp_map_frame(&bins, 0)]);
        let settings = world.get::<SensorOutputSettings>(camera).unwrap();
        assert!((settings.agc.x - stats_bin_to_c(101, STATS_RANGE_C)).abs() < 1.0);
        assert!((settings.agc.y - stats_bin_to_c(199, STATS_RANGE_C)).abs() < 1.0);
        assert!(settings.agc.y > settings.agc.x);
    }

    #[test]
    fn auto_agc_without_clipped_samples_has_no_hot_tail_response() {
        let mut histogram = [0u32; 256];
        histogram[100] = 200;
        histogram[150] = 600;
        histogram[200] = 200;
        assert_eq!(clipped_hot_tail_weight(&histogram, 0.99), 0.0);
    }

    #[test]
    fn auto_agc_without_outlier_cut_has_no_hot_tail_response() {
        let mut histogram = [0u32; 256];
        histogram[150] = 997;
        histogram[255] = 3;
        assert_eq!(clipped_hot_tail_weight(&histogram, 1.0), 0.0);
    }

    #[test]
    fn auto_agc_clipped_hot_tail_brightens_white_hot_midtones_then_recovers() {
        let baseline: Vec<u8> = std::iter::repeat_n(100, 200)
            .chain(std::iter::repeat_n(150, 600))
            .chain(std::iter::repeat_n(200, 200))
            .collect();
        let mut clipped = baseline.clone();
        clipped.extend_from_slice(&[255; 3]);

        let mut histogram = [0u32; 256];
        for bin in &clipped {
            histogram[*bin as usize] += 1;
        }
        let expected_weight = (3.0 / 1003.0) / 0.01;
        assert!((clipped_hot_tail_weight(&histogram, 0.99) - expected_weight).abs() < 1.0e-6);

        let (mut control_world, control_camera) = lwir_agc_world(0.9);
        let (mut hot_world, hot_camera) = lwir_agc_world(0.9);
        for _ in 0..100 {
            update_auto_agc(&mut control_world, &[temp_map_frame(&baseline, 0)]);
            update_auto_agc(&mut hot_world, &[temp_map_frame(&baseline, 0)]);
        }
        update_auto_agc(&mut control_world, &[temp_map_frame(&baseline, 0)]);
        update_auto_agc(&mut hot_world, &[temp_map_frame(&clipped, 0)]);

        let control = *control_world
            .get::<SensorOutputSettings>(control_camera)
            .unwrap();
        let influenced = *hot_world.get::<SensorOutputSettings>(hot_camera).unwrap();
        // Outlier cut remains the frozen 1/99 percentile: only the existing
        // ACE-like gamma path responds to the clipped hot source.
        assert_eq!(influenced.agc, control.agc);
        assert!(influenced.legacy.z < control.legacy.z);
        let background_temperature_c = stats_bin_to_c(150, STATS_RANGE_C);
        let displayed_signal = |settings: &SensorOutputSettings| {
            let span = (settings.agc.y - settings.agc.x).max(1.0e-3);
            ((background_temperature_c - settings.agc.x) / span)
                .clamp(0.0, 1.0)
                .powf(settings.legacy.z)
        };
        assert!(displayed_signal(&influenced) > displayed_signal(&control));

        for _ in 0..200 {
            update_auto_agc(&mut control_world, &[temp_map_frame(&baseline, 0)]);
            update_auto_agc(&mut hot_world, &[temp_map_frame(&baseline, 0)]);
        }
        let recovered_control = control_world
            .get::<SensorOutputSettings>(control_camera)
            .unwrap();
        let recovered_hot = hot_world.get::<SensorOutputSettings>(hot_camera).unwrap();
        assert_eq!(recovered_hot.agc, recovered_control.agc);
        // The f32 EMA settles on adjacent representable values depending on
        // approach direction; the residual is far below one display DN.
        assert!((recovered_hot.legacy.z - recovered_control.legacy.z).abs() < 1.0e-5);
    }

    #[test]
    fn auto_agc_freezes_on_sky_dominant_frames() {
        let (mut world, camera) = lwir_agc_world(0.0);
        let before = *world.get::<SensorOutputSettings>(camera).unwrap();
        update_auto_agc(&mut world, &[temp_map_frame(&[150; 4], 996)]);
        let after = world.get::<SensorOutputSettings>(camera).unwrap();
        assert_eq!(after.agc, before.agc);
        assert_eq!(after.legacy, before.legacy);
    }

    #[test]
    fn auto_agc_recovers_after_sky_exposure() {
        // The latch regression: sky-only frames must freeze (not corrupt) the
        // state, and ground statistics must then re-converge through the EMA.
        let (mut world, camera) = lwir_agc_world(0.9);
        for _ in 0..30 {
            update_auto_agc(&mut world, &[temp_map_frame(&[], 1000)]);
        }
        let frozen = *world.get::<SensorOutputSettings>(camera).unwrap();
        assert_eq!(frozen.agc.x, 20.0);
        assert_eq!(frozen.agc.y, 60.0);
        let bins: Vec<u8> = (100..=200).collect();
        for _ in 0..80 {
            update_auto_agc(&mut world, &[temp_map_frame(&bins, 0)]);
        }
        let settings = world.get::<SensorOutputSettings>(camera).unwrap();
        assert!((settings.agc.x - stats_bin_to_c(101, STATS_RANGE_C)).abs() < 1.0);
        assert!((settings.agc.y - stats_bin_to_c(199, STATS_RANGE_C)).abs() < 1.0);
    }

    #[test]
    fn auto_agc_enforces_minimum_span() {
        let (mut world, camera) = lwir_agc_world(0.0);
        update_auto_agc(&mut world, &[temp_map_frame(&[150; 1000], 0)]);
        let settings = world.get::<SensorOutputSettings>(camera).unwrap();
        assert!(settings.agc.y - settings.agc.x >= 2.0 - 1.0e-3);
    }

    fn object_3d_state(eql: &str) -> Object3DState {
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
                eql: eql.to_string(),
                mesh: impeller_wkt::Object3DMesh::Mesh {
                    mesh: impeller_wkt::Mesh::Sphere { radius: 0.1 },
                    material: impeller_wkt::Material::with_color(impeller_wkt::Color::rgb(
                        1.0, 1.0, 1.0,
                    )),
                },
                frame: None,
                frame_orientation: None,
                orientation: Default::default(),
                sensor_visible: true,
                kernel: None,
                icon: None,
                thrusters: Vec::new(),
                mesh_visibility_range: None,
                node_id: impeller_wkt::NodeId::default(),
            },
        }
    }

    #[test]
    fn spawn_thermal_mask_proxies_retries_until_ancestor_object_state_attaches() {
        let mut world = World::new();
        world.insert_resource(ThermalTagConfigs(vec![ThermalTagConfig {
            entity_name: "heat_source".to_string(),
            node: None,
            temperature_c: 400.0,
            emissivity: 0.9,
        }]));
        world.insert_resource(Assets::<StandardMaterial>::default());

        let mut meshes = Assets::<Mesh>::default();
        let mesh_handle = meshes.add(Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        ));
        world.insert_resource(meshes);

        let parent = world.spawn_empty().id();
        world.spawn((Mesh3d(mesh_handle), ChildOf(parent)));

        let system_id = world.register_system(spawn_thermal_mask_proxies);

        // Frame 1: the mesh is observed before its ancestor has an
        // Object3DState -- exactly what can happen on the first frame a
        // GLB hierarchy spawns, if the components don't all land together.
        world.run_system(system_id).expect("system runs");
        assert_eq!(
            world.query::<&ThermalMaskProxy>().iter(&world).count(),
            0,
            "no Object3DState yet, so correctly no proxy spawned this frame"
        );

        // Frame 2: the hierarchy catches up and the ancestor gets its
        // Object3DState a frame late.
        world
            .entity_mut(parent)
            .insert(object_3d_state("heat_source.world_pos"));
        world.run_system(system_id).expect("system runs");

        assert_eq!(
            world.query::<&ThermalMaskProxy>().iter(&world).count(),
            1,
            "the mesh entity's ancestor only resolved to the heat_source tag \
             on frame 2; the one-shot `inspected` cache must not permanently \
             blacklist it on frame 1 just because the object chain wasn't \
             ready yet"
        );
    }

    #[test]
    fn spawn_thermal_mask_proxies_does_not_reconsider_a_resolved_but_untagged_mesh() {
        // A mesh whose ancestor resolves immediately but to an object with
        // no matching thermal tag (e.g. the drone's own body) should be
        // marked inspected right away and never re-checked -- confirming
        // the fix only retries entities whose object chain genuinely
        // wasn't resolved yet, not every non-matching mesh forever.
        let mut world = World::new();
        world.insert_resource(ThermalTagConfigs(vec![ThermalTagConfig {
            entity_name: "heat_source".to_string(),
            node: None,
            temperature_c: 400.0,
            emissivity: 0.9,
        }]));
        world.insert_resource(Assets::<StandardMaterial>::default());

        let mut meshes = Assets::<Mesh>::default();
        let mesh_handle = meshes.add(Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        ));
        world.insert_resource(meshes);

        let parent = world.spawn(object_3d_state("drone.world_pos")).id();
        world.spawn((Mesh3d(mesh_handle), ChildOf(parent)));

        let system_id = world.register_system(spawn_thermal_mask_proxies);
        world.run_system(system_id).expect("system runs");
        world.run_system(system_id).expect("system runs");

        assert_eq!(
            world.query::<&ThermalMaskProxy>().iter(&world).count(),
            0,
            "an untagged mesh should stay untagged across frames, not \
             suddenly match"
        );
    }

    #[test]
    fn spawn_thermal_mask_proxies_prefers_matching_node_tag_and_falls_back_to_entity_tag() {
        let mut world = World::new();
        world.insert_resource(ThermalTagConfigs(vec![
            ThermalTagConfig {
                entity_name: "aircraft".to_string(),
                node: None,
                temperature_c: 18.0,
                emissivity: 0.92,
            },
            ThermalTagConfig {
                entity_name: "aircraft".to_string(),
                node: Some("Engine".to_string()),
                temperature_c: 120.0,
                emissivity: 0.95,
            },
        ]));
        world.insert_resource(Assets::<StandardMaterial>::default());

        let mut meshes = Assets::<Mesh>::default();
        let mesh_handle = meshes.add(Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        ));
        world.insert_resource(meshes);

        let root = world.spawn(object_3d_state("aircraft.world_pos")).id();
        let engine_node = world.spawn((Name::new("Engine"), ChildOf(root))).id();
        let engine_mesh = world
            .spawn((Mesh3d(mesh_handle.clone()), ChildOf(engine_node)))
            .id();
        let wing_mesh = world
            .spawn((Name::new("Wing"), Mesh3d(mesh_handle), ChildOf(root)))
            .id();

        let system_id = world.register_system(spawn_thermal_mask_proxies);
        world.run_system(system_id).expect("system runs");

        let proxies: Vec<(Entity, Handle<StandardMaterial>)> = world
            .query_filtered::<(&ChildOf, &MeshMaterial3d<StandardMaterial>), With<ThermalMaskProxy>>()
            .iter(&world)
            .map(|(child_of, mat)| (child_of.parent(), mat.0.clone()))
            .collect();
        let materials = world.resource::<Assets<StandardMaterial>>();
        let colors_by_parent: HashMap<Entity, LinearRgba> = proxies
            .into_iter()
            .map(|(parent, handle)| {
                (
                    parent,
                    materials.get(&handle).unwrap().base_color.to_linear(),
                )
            })
            .collect();
        assert_eq!(colors_by_parent.len(), 2);
        assert_eq!(
            colors_by_parent[&engine_mesh],
            LinearRgba::from_vec4(thermal_mask_rgba(120.0, 0.95))
        );
        assert_eq!(
            colors_by_parent[&wing_mesh],
            LinearRgba::from_vec4(thermal_mask_rgba(18.0, 0.92))
        );
    }

    #[test]
    fn unmatched_node_tags_waits_for_every_model_of_the_entity() {
        let tag = |node: Option<&str>| ThermalTagConfig {
            entity_name: "aircraft".to_string(),
            node: node.map(str::to_string),
            temperature_c: 120.0,
            emissivity: 0.95,
        };
        let tags = [tag(None), tag(Some("Engine")), tag(Some("Typo"))];
        let mut world = World::new();
        let (body, pod, other) = (
            world.spawn_empty().id(),
            world.spawn_empty().id(),
            world.spawn_empty().id(),
        );
        let objects = [
            (body, "aircraft.world_pos"),
            (pod, "aircraft.world_pos.translate(1,0,0)"),
            (other, "tower.world_pos"),
        ];
        let engine_found = HashSet::from([1]);
        let unmatched = |loaded: &[Entity], settled: &HashSet<usize>| {
            let loaded = loaded.iter().copied().collect();
            unmatched_node_tags(&tags, objects.into_iter(), &loaded, settled)
        };
        assert_eq!(unmatched(&[body], &engine_found), Vec::<usize>::new());
        assert_eq!(unmatched(&[body, pod], &engine_found), vec![2]);
        assert_eq!(
            unmatched(&[body, pod], &HashSet::from([1, 2])),
            Vec::<usize>::new()
        );
    }

    #[test]
    fn spawn_thermal_mask_proxies_node_only_tag_leaves_other_meshes_untagged() {
        let mut world = World::new();
        world.insert_resource(ThermalTagConfigs(vec![ThermalTagConfig {
            entity_name: "aircraft".to_string(),
            node: Some("Engine".to_string()),
            temperature_c: 120.0,
            emissivity: 0.95,
        }]));
        world.insert_resource(Assets::<StandardMaterial>::default());

        let mut meshes = Assets::<Mesh>::default();
        let mesh_handle = meshes.add(Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        ));
        world.insert_resource(meshes);

        let root = world.spawn(object_3d_state("aircraft.world_pos")).id();
        let engine_mesh = world
            .spawn((
                Name::new("Engine"),
                Mesh3d(mesh_handle.clone()),
                ChildOf(root),
            ))
            .id();
        world.spawn((Name::new("Wing"), Mesh3d(mesh_handle), ChildOf(root)));

        let system_id = world.register_system(spawn_thermal_mask_proxies);
        world.run_system(system_id).expect("system runs");

        let proxies: Vec<Entity> = world
            .query_filtered::<&ChildOf, With<ThermalMaskProxy>>()
            .iter(&world)
            .map(ChildOf::parent)
            .collect();
        assert_eq!(proxies, vec![engine_mesh]);
    }
}
