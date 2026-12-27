//! GPU rendering for plot data
#![allow(dead_code)] // Shader struct fields appear unused to Rust but are used by GPU

use bevy::asset::{AssetApp, AssetId, Assets, Handle, uuid_handle};
use bevy::color::ColorToComponents;
use bevy::core_pipeline::core_2d::CORE_2D_DEPTH_FORMAT;
use bevy::ecs::bundle::Bundle;
use bevy::ecs::entity::Entity;
use bevy::ecs::hierarchy::ChildOf;
use bevy::ecs::lifecycle::HookContext;
use bevy::ecs::schedule::{IntoScheduleConfigs, SystemSet};
use bevy::ecs::system::{Commands, Query, Res, ResMut, SystemState};
use bevy::ecs::world::DeferredWorld;
#[cfg(not(target_family = "wasm"))]
use bevy::log::warn_once;
#[cfg(target_family = "wasm")]
use bevy::math::Rect;
use bevy::math::{FloatOrd, Vec4};
use bevy::prelude::Deref;
use bevy::render::extract_component::{ComponentUniforms, DynamicUniformIndex};
use bevy::render::render_phase::{
    DrawFunctions, PhaseItemExtraIndex, RenderCommandResult, SetItemPipeline,
    ViewSortedRenderPhases,
};

use bevy::camera::{Projection, visibility::RenderLayers};
use bevy::mesh::VertexBufferLayout;
use bevy::render::renderer::RenderQueue;
use bevy::render::view::{ExtractedView, Msaa};
use bevy::render::{ExtractSchedule, MainWorld, Render, RenderStartup, RenderSystems};
use bevy::shader::Shader;
use bevy::sprite_render::{Mesh2dPipeline, SetMesh2dViewBindGroup, init_mesh_2d_pipeline};
use bevy::{
    app::{Last, Plugin},
    asset::load_internal_asset,
    core_pipeline::core_2d::Transparent2d,
    ecs::{
        component::Component,
        system::lifetimeless::{Read, SRes},
    },
    prelude::{Color, Mut, Resource, World},
    render::{
        RenderApp,
        extract_component::UniformComponentPlugin,
        render_phase::{AddRenderCommand, PhaseItem, RenderCommand},
        render_resource::{binding_types::uniform_buffer, *},
        renderer::RenderDevice,
    },
};
use bevy_render::extract_component::ExtractComponent;
use bevy_render::sync_world::{MainEntity, SyncToRenderWorld, TemporaryRenderEntity};
#[cfg(not(target_family = "wasm"))]
use binding_types::storage_buffer_read_only_sized;
use impeller::types::Timestamp;
use impeller_wkt::GraphType;
use std::collections::HashSet;
use std::num::NonZeroU64;
use std::ops::Range;
use std::sync::Arc;
#[cfg(target_family = "wasm")]
use zerocopy::IntoBytes;

#[cfg(not(target_family = "wasm"))]
use crate::plugins::hw_stats::HardwareStats;
use crate::ui::ViewportRect;
use crate::ui::plot::{CHUNK_COUNT, Line, XYLine};

use super::data::{
    IndexLayout, PLOT_GPU_NEW_VALUE_BUFFERS_PER_FRAME, PLOT_VALUE_SHARD_CLASSES, value_buffer_bytes,
};
use super::{
    BufferShardAlloc, CollectedGraphData, PlotGpuAllocationPause, PlotGpuBufferPool,
    PlotGpuPoolTrim, PlotLineKey, PlotLineUsers,
};
use crate::ui::widgets::SystemStateExt;

const LINE_SHADER_HANDLE: Handle<Shader> = uuid_handle!("e44f3b60-cb86-42a2-b7d8-d8dbf1f0299a");
const POINT_SHADER_HANDLE: Handle<Shader> = uuid_handle!("4f1aa57d-aacd-4d17-859f-0dad0ee3890f");
const BAR_SHADER_HANDLE: Handle<Shader> = uuid_handle!("091989F7-D5B1-4C6C-B9C1-EDD5EE51F1B1");

pub(crate) fn timeseries_uses_zoh(graph_type: GraphType) -> bool {
    matches!(graph_type, GraphType::Line)
}

/// Wasm timeseries x is scaled from microseconds into seconds.
///
/// The orthographic scale for a multi-minute window in microseconds is ~1e-8.
/// ANGLE WebGL2 does not rasterize the resulting line quads. Query plots are
/// already in seconds and draw on this same pipeline, so the graph camera and
/// the vertex buffer both use this scale.
pub(crate) const WASM_TIMESERIES_X_SCALE: f64 = 1.0 / 1_000_000.0;

pub(crate) fn timeseries_data_range(
    line: &Line,
    range: Range<Timestamp>,
    graph_type: GraphType,
) -> Range<Timestamp> {
    if timeseries_uses_zoh(graph_type) {
        line.data.range_with_predecessor(range)
    } else {
        range
    }
}

pub const VALUE_BUFFER_SIZE: NonZeroU64 = NonZeroU64::new(value_buffer_bytes(CHUNK_COUNT)).unwrap();
pub const MIN_VALUE_BUFFER_SIZE: NonZeroU64 =
    NonZeroU64::new(value_buffer_bytes(PLOT_VALUE_SHARD_CLASSES[0])).unwrap();
/// Sized for ≤30 s @ ~4 kHz truth strips (plus per-chunk sentinel overhead).
pub const INDEX_BUFFER_LEN: usize = 1024 * 128;
pub const INDEX_BUFFER_SIZE: NonZeroU64 =
    NonZeroU64::new((INDEX_BUFFER_LEN * size_of::<u32>()) as u64).unwrap();

#[derive(SystemSet, Clone, Debug, Hash, PartialEq, Eq)]
pub enum PlotSystem {
    QueueLine,
}

pub struct PlotGpuPlugin;

impl Plugin for PlotGpuPlugin {
    fn build(&self, app: &mut bevy::prelude::App) {
        app.add_plugins(UniformComponentPlugin::<LineUniform>::default())
            .init_resource::<ExtractLinesState>()
            .init_resource::<PlotGpuAllocationPause>()
            .init_resource::<PlotGpuBufferPool>()
            .init_resource::<PlotLineUsers>()
            .init_resource::<PendingUnusedPlotLines>()
            .init_asset::<Line>()
            .init_asset::<XYLine>()
            .add_systems(Last, apply_pending_unused_plot_lines);

        load_internal_asset!(app, LINE_SHADER_HANDLE, "./line.wgsl", Shader::from_wgsl);
        load_internal_asset!(app, POINT_SHADER_HANDLE, "./points.wgsl", Shader::from_wgsl);
        load_internal_asset!(app, BAR_SHADER_HANDLE, "./bars.wgsl", Shader::from_wgsl);
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };

        render_app
            .add_render_command::<Transparent2d, DrawLine2d>()
            .init_resource::<SpecializedRenderPipelines<LinePipeline>>()
            .configure_sets(
                Render,
                PlotSystem::QueueLine
                    .in_set(RenderSystems::Queue)
                    .ambiguous_with(bevy::pbr::queue_material_meshes),
            )
            .add_systems(
                RenderStartup,
                init_line_pipeline.after(init_mesh_2d_pipeline),
            )
            .add_systems(
                Render,
                prepare_uniform_bind_group.in_set(RenderSystems::PrepareBindGroups),
            )
            .add_systems(
                Render,
                queue_line.in_set(PlotSystem::QueueLine), //.after(prepare_gpu_line),
            );
        #[cfg(not(target_family = "wasm"))]
        render_app.add_systems(ExtractSchedule, extract_lines);
        #[cfg(target_family = "wasm")]
        render_app.add_systems(ExtractSchedule, extract_plot_lines_wasm);
    }

    fn finish(&self, app: &mut bevy::prelude::App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };

        // End the `RenderDevice` borrow before inserting resources (E0502).
        let layouts = {
            let render_device = render_app.world().resource::<RenderDevice>();
            let single = BindGroupLayoutEntries::single(
                ShaderStages::VERTEX,
                uniform_buffer::<LineUniform>(true),
            );
            let uniform_descriptor = BindGroupLayoutDescriptor::new("LineUniform layout", &single);
            let uniform_layout =
                render_device.create_bind_group_layout("LineUniform layout", &single);

            #[cfg(not(target_family = "wasm"))]
            let storage = {
                let layout_entries = BindGroupLayoutEntries::sequential(
                    ShaderStages::VERTEX,
                    (
                        storage_buffer_read_only_sized(false, Some(MIN_VALUE_BUFFER_SIZE)),
                        storage_buffer_read_only_sized(false, Some(MIN_VALUE_BUFFER_SIZE)),
                        storage_buffer_read_only_sized(false, Some(INDEX_BUFFER_SIZE)),
                    ),
                );
                let values_descriptor =
                    BindGroupLayoutDescriptor::new("LineValues layout", &layout_entries);
                let values_layout =
                    render_device.create_bind_group_layout("LineValues layout", &layout_entries);
                (values_layout, values_descriptor)
            };
            (
                uniform_layout,
                uniform_descriptor,
                #[cfg(not(target_family = "wasm"))]
                storage,
            )
        };
        render_app.insert_resource(UniformLayout {
            layout: layouts.0,
            descriptor: layouts.1,
        });
        #[cfg(not(target_family = "wasm"))]
        {
            let (layout, descriptor) = layouts.2;
            render_app.insert_resource(LineValuesLayout { layout, descriptor });
        }
    }
}

#[derive(Component, Debug, Clone, ExtractComponent)]
#[require(SyncToRenderWorld)]
#[component(on_add = on_line_handle_add, on_remove = on_line_handle_remove)]
pub enum LineHandle {
    Timeseries(Handle<Line>),
    XY(Handle<XYLine>),
}

impl LineHandle {
    fn plot_line_key(&self) -> PlotLineKey {
        match self {
            Self::Timeseries(handle) => PlotLineKey::Timeseries(handle.id()),
            Self::XY(handle) => PlotLineKey::XY(handle.id()),
        }
    }
}

fn on_line_handle_add(mut world: DeferredWorld, ctx: HookContext) {
    let Some(handle) = world.get::<LineHandle>(ctx.entity) else {
        return;
    };
    let key = handle.plot_line_key();
    if let Some(mut users) = world.get_resource_mut::<PlotLineUsers>() {
        users.retain(key);
    }
    if let Some(mut pending) = world.get_resource_mut::<PendingUnusedPlotLines>() {
        pending.cancel(key);
    }
}

fn on_line_handle_remove(mut world: DeferredWorld, ctx: HookContext) {
    if let Some(mut cache) = world.get_mut::<GpuLineCache>(ctx.entity)
        && let Some(index_buffer) = cache.take_index_buffer()
        && let Some(mut pool) = world.get_resource_mut::<PlotGpuBufferPool>()
    {
        pool.release_index(index_buffer);
    }
    let Some(handle) = world.get::<LineHandle>(ctx.entity) else {
        return;
    };
    let key = handle.plot_line_key();
    let remaining = world
        .get_resource_mut::<PlotLineUsers>()
        .map(|mut users| users.release(key))
        .unwrap_or(0);
    if remaining == 0
        && let Some(mut pending) = world.get_resource_mut::<PendingUnusedPlotLines>()
    {
        pending.insert(key);
    }
}

#[derive(Resource, Default)]
pub(crate) struct PendingUnusedPlotLines {
    keys: HashSet<PlotLineKey>,
}

impl PendingUnusedPlotLines {
    fn insert(&mut self, key: PlotLineKey) {
        self.keys.insert(key);
    }

    fn cancel(&mut self, key: PlotLineKey) {
        self.keys.remove(&key);
    }

    fn drain(&mut self) -> Vec<PlotLineKey> {
        self.keys.drain().collect()
    }
}

/// After the current command flush, so a same-batch retain can cancel first.
pub(crate) fn apply_pending_unused_plot_lines(world: &mut World) {
    let keys = world
        .get_resource_mut::<PendingUnusedPlotLines>()
        .map(|mut pending| pending.drain())
        .unwrap_or_default();
    for key in keys {
        release_unused_plot_line(world, key);
    }
}

fn release_unused_plot_line(world: &mut World, key: PlotLineKey) {
    if world
        .get_resource::<PlotLineUsers>()
        .is_some_and(|users| users.is_used(key))
    {
        return;
    }
    if world.get_resource::<PlotGpuBufferPool>().is_none() {
        world.init_resource::<PlotGpuBufferPool>();
    }
    world.resource_scope(|world, mut pool: Mut<PlotGpuBufferPool>| match key {
        PlotLineKey::Timeseries(id) => {
            if let Some(mut lines) = world.get_resource_mut::<Assets<Line>>()
                && let Some(mut line) = lines.get_mut(id)
            {
                line.data.unload_gpu(&mut pool);
            }
            if let Some(mut collected) = world.get_resource_mut::<CollectedGraphData>() {
                collected.remove_line_handle(id);
            }
        }
        PlotLineKey::XY(id) => {
            if let Some(mut xy_lines) = world.get_resource_mut::<Assets<XYLine>>()
                && let Some(mut xy) = xy_lines.get_mut(id)
            {
                xy.unload_gpu(&mut pool);
            }
        }
    });
}

pub enum LineMut<'a> {
    Timeseries(&'a mut Line),
    XY(&'a mut XYLine),
}

impl LineMut<'_> {
    fn uses_zoh(&self, graph_type: GraphType) -> bool {
        matches!(self, Self::Timeseries(_)) && timeseries_uses_zoh(graph_type)
    }

    fn data_range(&self, range: Range<Timestamp>, graph_type: GraphType) -> Range<Timestamp> {
        match self {
            Self::Timeseries(line) => timeseries_data_range(line, range, graph_type),
            _ => range,
        }
    }

    pub fn queue_load_range(
        &mut self,
        range: Range<Timestamp>,
        render_queue: &RenderQueue,
        render_device: &RenderDevice,
        pool: &mut PlotGpuBufferPool,
    ) {
        match self {
            LineMut::Timeseries(line) => {
                line.data
                    .queue_load_range(range, render_queue, render_device, pool)
            }
            LineMut::XY(xy_line) => {
                xy_line.queue_load(render_queue, render_device, pool);
            }
        }
    }

    pub fn gpu_resident(&self) -> bool {
        match self {
            LineMut::Timeseries(line) => line.data.gpu_resident(),
            LineMut::XY(xy_line) => xy_line.gpu_resident(),
        }
    }

    pub fn value_buffers_needing_allocation(&self, range: Range<Timestamp>) -> usize {
        match self {
            LineMut::Timeseries(line) => line.data.value_buffers_needing_allocation(range),
            LineMut::XY(line) => line.value_buffers_needing_allocation(),
        }
    }

    pub fn required_value_shards(&self, range: Range<Timestamp>) -> usize {
        match self {
            LineMut::Timeseries(line) => line.data.required_value_shards(range),
            LineMut::XY(line) => line.required_value_shards(),
        }
    }

    pub fn has_samples(&self) -> bool {
        match self {
            LineMut::Timeseries(line) => line.data.has_samples(),
            LineMut::XY(xy_line) => xy_line.has_samples(),
        }
    }

    pub fn unload_gpu(&mut self, pool: &mut PlotGpuBufferPool) {
        match self {
            LineMut::Timeseries(line) => line.data.unload_gpu(pool),
            LineMut::XY(xy_line) => xy_line.unload_gpu(pool),
        }
    }

    /// `pixel_width` only sizes the XY stride; timeseries strips are budgeted
    /// from the index buffer alone (see [`super::data::index_sampling_step`]).
    pub fn write_to_index_buffer(
        &mut self,
        index_buffer: &Buffer,
        render_queue: &RenderQueue,
        line_visible_range: Range<Timestamp>,
        pixel_width: usize,
        zoh: bool,
        prev: Option<&IndexLayout>,
    ) -> Option<(u32, Option<IndexLayout>)> {
        match self {
            LineMut::Timeseries(line) => line
                .data
                .write_to_index_buffer(index_buffer, render_queue, line_visible_range, zoh, prev)
                .map(|layout| (layout.count(), Some(layout))),
            LineMut::XY(xy_line) => xy_line
                .write_to_index_buffer(index_buffer, render_queue, pixel_width)
                .map(|count| (count, None)),
        }
    }

    pub fn x_buffer_shard_alloc(&self) -> Option<&BufferShardAlloc> {
        match self {
            LineMut::Timeseries(line) => line.data.timestamp_buffer_shard_alloc(),
            LineMut::XY(xy_line) => xy_line.x_shard_alloc.as_ref(),
        }
    }

    pub fn y_buffer_shard_alloc(&self) -> Option<&BufferShardAlloc> {
        match self {
            LineMut::Timeseries(line) => line.data.data_buffer_shard_alloc(),
            LineMut::XY(xy_line) => xy_line.y_shard_alloc.as_ref(),
        }
    }

    /// Content generation for index-cache invalidation: bumps on any tree
    /// content change — live appends, clear, rebuild (shard offsets can move
    /// within the same buffers, and the live tip must keep advancing).
    /// XY lines are append-only, so the point count serves as their gen.
    pub fn content_gen(&self) -> u64 {
        match self {
            LineMut::Timeseries(line) => line.data.content_gen(),
            LineMut::XY(xy_line) => xy_line.point_count() as u64,
        }
    }
}

impl LineHandle {
    pub fn as_timeseries(&self) -> Option<&Handle<Line>> {
        if let Self::Timeseries(v) = self {
            Some(v)
        } else {
            None
        }
    }

    pub fn as_xy(&self) -> Option<&Handle<XYLine>> {
        if let Self::XY(v) = self {
            Some(v)
        } else {
            None
        }
    }

    pub fn get<'m>(
        &self,
        lines: &'m mut Assets<Line>,
        xy_lines: &'m mut Assets<XYLine>,
    ) -> Option<LineMut<'m>> {
        // Untracked: the only caller (`extract_lines`) mutates GPU buffers every
        // frame; marking `AssetEvent::Modified` here would dirty every visible
        // line each extract. CPU-side Line/XYLine edits use `Assets::get_mut`
        // directly and stay change-tracked.
        match self {
            Self::Timeseries(handle) => lines
                .get_mut(handle)
                .map(|line| LineMut::Timeseries(line.into_inner_untracked())),
            Self::XY(handle) => xy_lines
                .get_mut(handle)
                .map(|line| LineMut::XY(line.into_inner_untracked())),
        }
    }
}

#[derive(Component, Deref, Debug, Clone, PartialEq, ExtractComponent)]
#[require(SyncToRenderWorld)]
pub struct LineVisibleRange(pub Range<Timestamp>);

#[derive(Bundle)]
pub struct LineBundle {
    pub line: LineHandle,
    pub uniform: LineUniform,
    pub config: LineConfig,
    pub line_visible_range: LineVisibleRange,
    pub graph_type: GraphType,
}

// These fields are used by GPU shaders, not Rust code, so dead_code warnings are false positives
#[allow(dead_code)]
#[derive(Component, ShaderType, Clone, Copy, ExtractComponent)]
pub struct LineUniform {
    pub line_width: f32,
    pub color: Vec4,
    pub zoh: f32,
    #[cfg(target_arch = "wasm32")]
    _padding: bevy::math::Vec2,
}

impl LineUniform {
    pub fn new(line_width: f32, color: Color) -> Self {
        Self {
            line_width,
            color: Vec4::from_array(color.to_linear().to_f32_array()),
            zoh: 0.0,
            #[cfg(target_arch = "wasm32")]
            _padding: Default::default(),
        }
    }

    fn with_zoh(mut self, zoh: bool) -> Self {
        self.zoh = if zoh { 1.0 } else { 0.0 };
        self
    }
}

#[cfg(not(target_family = "wasm"))]
#[derive(Resource)]
struct LineValuesLayout {
    layout: BindGroupLayout,
    descriptor: BindGroupLayoutDescriptor,
}

#[derive(Resource)]
struct UniformLayout {
    layout: BindGroupLayout,
    descriptor: BindGroupLayoutDescriptor,
}

#[derive(Resource)]
pub struct UniformBindGroup {
    bindgroup: BindGroup,
}

fn prepare_uniform_bind_group(
    mut commands: Commands,
    line_uniform_layout: Res<UniformLayout>,
    render_device: Res<RenderDevice>,
    line_uniforms: Res<ComponentUniforms<LineUniform>>,
) {
    if let Some(binding) = line_uniforms.uniforms().binding() {
        commands.insert_resource(UniformBindGroup {
            bindgroup: render_device.create_bind_group(
                "LineUniform bindgroup",
                &line_uniform_layout.layout,
                &BindGroupEntries::single(binding),
            ),
        });
    }
}

#[derive(Resource)]
pub struct LinePipeline {
    mesh_pipeline: Mesh2dPipeline,
    uniform_layout: BindGroupLayoutDescriptor,
    #[cfg(not(target_family = "wasm"))]
    storage_layout: BindGroupLayoutDescriptor,
}

fn init_line_pipeline(
    mut commands: Commands,
    mesh_pipeline: Res<Mesh2dPipeline>,
    uniform_layout: Res<UniformLayout>,
    #[cfg(not(target_family = "wasm"))] storage_layout: Res<LineValuesLayout>,
) {
    commands.insert_resource(LinePipeline {
        mesh_pipeline: mesh_pipeline.clone(),
        uniform_layout: uniform_layout.descriptor.clone(),
        #[cfg(not(target_family = "wasm"))]
        storage_layout: storage_layout.descriptor.clone(),
    });
}

#[derive(PartialEq, Eq, Hash, Clone)]
pub struct LinePipelineKey {
    msaa_samples: u32,
    /// The view's color target format (Bevy 0.19 removed the
    /// `Mesh2dPipelineKey::HDR` bit in favor of `ExtractedView::target_format`).
    target_format: TextureFormat,
    graph_type: GraphType,
}

impl SpecializedRenderPipeline for LinePipeline {
    type Key = LinePipelineKey;

    fn specialize(
        &self,
        key: Self::Key,
    ) -> bevy::render::render_resource::RenderPipelineDescriptor {
        let shader_defs = vec![
            #[cfg(target_arch = "wasm32")]
            "SIXTEEN_BYTE_ALIGNMENT".into(),
            #[cfg(target_family = "wasm")]
            "LINE_VERTEX_ATTRIBUTES".into(),
        ];

        let view_layout = self.mesh_pipeline.view_layout.clone();

        let mut layout = vec![view_layout, self.uniform_layout.clone()];
        #[cfg(not(target_family = "wasm"))]
        layout.push(self.storage_layout.clone());

        let format = key.target_format;
        let shader = match key.graph_type {
            GraphType::Line => LINE_SHADER_HANDLE,
            GraphType::Point => POINT_SHADER_HANDLE,
            GraphType::Bar => BAR_SHADER_HANDLE,
        };

        RenderPipelineDescriptor {
            vertex: VertexState {
                shader: shader.clone(),
                entry_point: Some("vertex".into()),
                shader_defs: shader_defs.clone(),
                buffers: line_vertex_buffer_layouts(key.graph_type),
            },
            fragment: Some(FragmentState {
                shader,
                shader_defs,
                entry_point: Some("fragment".into()),
                targets: vec![Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
            }),
            layout,
            primitive: PrimitiveState {
                topology: if cfg!(target_family = "wasm") {
                    PrimitiveTopology::TriangleList
                } else {
                    PrimitiveTopology::TriangleStrip
                },
                strip_index_format: if cfg!(target_family = "wasm") {
                    None
                } else {
                    Some(IndexFormat::Uint32)
                },
                ..Default::default()
            },
            depth_stencil: Some(DepthStencilState {
                format: CORE_2D_DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(CompareFunction::Always),
                stencil: StencilState {
                    front: StencilFaceState::IGNORE,
                    back: StencilFaceState::IGNORE,
                    read_mask: 0,
                    write_mask: 0,
                },
                bias: DepthBiasState {
                    constant: 0,
                    slope_scale: 0.0,
                    clamp: 0.0,
                },
            }),
            multisample: MultisampleState {
                count: key.msaa_samples,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            label: Some("Plot Line Pipeline".into()),
            immediate_size: 0,
            zero_initialize_workgroup_memory: false,
        }
    }
}

fn line_vertex_buffer_layouts(graph_type: GraphType) -> Vec<VertexBufferLayout> {
    #[cfg(not(target_family = "wasm"))]
    {
        let _ = graph_type;
        vec![]
    }
    #[cfg(target_family = "wasm")]
    match graph_type {
        GraphType::Line => vec![VertexBufferLayout {
            array_stride: 24,
            step_mode: VertexStepMode::Instance,
            attributes: vec![
                VertexAttribute {
                    format: VertexFormat::Float32x2,
                    offset: 0,
                    shader_location: 0,
                },
                VertexAttribute {
                    format: VertexFormat::Float32x2,
                    offset: 8,
                    shader_location: 1,
                },
                VertexAttribute {
                    format: VertexFormat::Float32,
                    offset: 16,
                    shader_location: 2,
                },
            ],
        }],
        GraphType::Point | GraphType::Bar => vec![VertexBufferLayout::from_vertex_formats(
            VertexStepMode::Instance,
            [VertexFormat::Float32x2],
        )],
    }
}

#[derive(Component, Clone, ExtractComponent)]
pub struct LineConfig {
    pub render_layers: RenderLayers,
}

#[derive(Component, Clone, ExtractComponent)]
pub struct LineWidgetWidth(pub usize);

#[derive(Clone, Component, ExtractComponent)]
pub struct GpuLine {
    #[cfg(not(target_family = "wasm"))]
    values_bind_group: BindGroup,
    #[cfg(not(target_family = "wasm"))]
    index_buffer: Buffer,
    /// On wasm this is the instance count. Native `count` is the index-strip
    /// length, and the draw command turns that into instances.
    #[cfg(target_family = "wasm")]
    segment_buffer: Buffer,
    count: u32,
    zoh: bool,
    /// Cache key part A: `(selected_span_micros, clip_start)`.
    last_index_range: Option<(i64, i64)>,
    /// Cache key part B: `(clip_end, pixel_width)`.
    last_clip_range: Option<(i64, i64)>,
    /// Cache key part C: LineTree `content_gen` — a clear/rebuild moves shard
    /// offsets inside the same buffers, so the index strip must be rewritten
    /// even when the visible range is unchanged (same as `plot_3d`).
    content_gen: u64,
    /// Orthographic area the wasm vertices were clipped against.
    #[cfg(target_family = "wasm")]
    clip_key: [u32; 4],
    /// Identity of the x/y value buffers the bind group references; the bind
    /// group must be rebuilt if the underlying `BufferShardAlloc` changes.
    #[cfg(not(target_family = "wasm"))]
    value_buffer_ids: (BufferId, BufferId),
    /// Where `index_buffer` holds each chunk's strip, so the next write keeps
    /// the unchanged ones. `None` for XY lines, which rewrite in full.
    index_layout: Option<Arc<IndexLayout>>,
}

/// Main-world cache of the per-line GPU resources, written back by
/// `extract_lines` — same pattern as `plot_3d::gpu::GpuLineIndexCache`.
/// Without it, every frame allocated a fresh 512 KB index buffer, created a
/// new bind group and rewrote the full index strip for every line, which
/// dominates frame time on graph-heavy schematics.
#[derive(Component, Default)]
pub struct GpuLineCache(Option<GpuLine>);

impl GpuLineCache {
    fn take_index_buffer(&mut self) -> Option<Buffer> {
        let gpu = self.0.take()?;
        #[cfg(not(target_family = "wasm"))]
        {
            Some(gpu.index_buffer)
        }
        #[cfg(target_family = "wasm")]
        {
            let _ = gpu;
            None
        }
    }
}

pub struct SetLineBindGroup;

impl<P: PhaseItem> RenderCommand<P> for SetLineBindGroup {
    type Param = SRes<UniformBindGroup>;
    type ViewQuery = ();
    type ItemQuery = Read<DynamicUniformIndex<LineUniform>>;

    fn render<'w>(
        _item: &P,
        _view: bevy::ecs::query::ROQueryItem<'w, '_, Self::ViewQuery>,
        uniform_index: Option<bevy::ecs::query::ROQueryItem<'w, '_, Self::ItemQuery>>,
        bind_group: bevy::ecs::system::SystemParamItem<'w, '_, Self::Param>,
        pass: &mut bevy::render::render_phase::TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(uniform_index) = uniform_index else {
            return RenderCommandResult::Failure("no uniform index");
        };
        pass.set_bind_group(
            1,
            &bind_group.into_inner().bindgroup,
            &[uniform_index.index()],
        );
        RenderCommandResult::Success
    }
}

pub struct DrawLine;

impl<P: PhaseItem> RenderCommand<P> for DrawLine {
    type Param = ();

    type ViewQuery = ();

    type ItemQuery = Read<GpuLine>;

    fn render<'w>(
        _item: &P,
        _view: bevy::ecs::query::ROQueryItem<'w, '_, Self::ViewQuery>,
        handle: Option<bevy::ecs::query::ROQueryItem<'w, '_, Self::ItemQuery>>,
        _param: bevy::ecs::system::SystemParamItem<'w, '_, Self::Param>,
        pass: &mut bevy::render::render_phase::TrackedRenderPass<'w>,
    ) -> RenderCommandResult {
        let Some(gpu_line) = handle else {
            return RenderCommandResult::Failure("no gpu line");
        };
        #[cfg(target_family = "wasm")]
        {
            pass.set_vertex_buffer(0, gpu_line.segment_buffer.slice(..));
            pass.draw(0..6, 0..gpu_line.count);
        }
        #[cfg(not(target_family = "wasm"))]
        {
            pass.set_bind_group(2, &gpu_line.values_bind_group, &[]);
            let segments = gpu_line.count.saturating_sub(1);
            let instances = if gpu_line.zoh {
                segments.saturating_mul(2)
            } else {
                segments
            };
            pass.draw(0..4, 0..instances);
        }
        RenderCommandResult::Success
    }
}

type DrawLine2d = (
    SetItemPipeline,
    SetMesh2dViewBindGroup<0>,
    SetLineBindGroup,
    DrawLine,
);

type LineQueryMut = (
    Entity,
    &'static LineHandle,
    Option<&'static ChildOf>,
    &'static LineConfig,
    &'static mut LineUniform,
    &'static mut LineVisibleRange,
    &'static mut LineWidgetWidth,
    &'static mut GraphType,
    Option<&'static mut GpuLineCache>,
);

type ExtractLinesParams = (
    Query<'static, 'static, LineQueryMut>,
    Query<'static, 'static, &'static ViewportRect>,
    Query<'static, 'static, &'static Projection>,
    ResMut<'static, Assets<Line>>,
    ResMut<'static, Assets<XYLine>>,
    Res<'static, crate::SelectedTimeRange>,
    Res<'static, impeller_wkt::EarliestTimestamp>,
    ResMut<'static, PlotGpuBufferPool>,
    Commands<'static, 'static>,
);

/// Main-world `SystemState` kept across frames; rebuilding it every extract
/// re-runs query archetype matching.
#[derive(Resource)]
struct ExtractLinesState {
    state: SystemState<ExtractLinesParams>,
}

impl bevy::prelude::FromWorld for ExtractLinesState {
    fn from_world(world: &mut bevy::prelude::World) -> Self {
        Self {
            state: SystemState::new(world),
        }
    }
}

/// Whether last frame's draw may stand in for a line whose upload was deferred.
///
/// Only when the cache still names the value buffers the line owns. An
/// allocation the line has given up may already have been handed to another
/// line and overwritten, and replaying that bind group would draw the wrong
/// data — a far worse failure than a gap.
pub(crate) fn plot_draw_replay_allowed<T: PartialEq>(cached: Option<T>, owned: Option<T>) -> bool {
    owned.is_some() && cached == owned
}

/// Last frame's draw for this line, if replaying it is safe.
#[cfg(not(target_family = "wasm"))]
fn replayable_gpu_line<'a>(
    cache: Option<&'a GpuLineCache>,
    line: &LineMut<'_>,
    zoh: bool,
) -> Option<&'a GpuLine> {
    let owned = line
        .x_buffer_shard_alloc()
        .zip(line.y_buffer_shard_alloc())
        .map(|(x, y)| (x.buffer().id(), y.buffer().id()));
    let gpu = cache?.0.as_ref()?;
    (gpu.zoh == zoh && plot_draw_replay_allowed(Some(gpu.value_buffer_ids), owned)).then_some(gpu)
}

fn line_gpu_pane_on_screen(
    child_of: Option<&ChildOf>,
    viewport_rects: &Query<&ViewportRect>,
) -> bool {
    let Some(child) = child_of else {
        return true;
    };
    viewport_rects
        .get(child.parent())
        .ok()
        .and_then(|rect| rect.0)
        .is_some()
}

pub(crate) fn visible_plot_gpu_asset_ids<'a>(
    entries: impl IntoIterator<Item = (&'a LineHandle, bool)>,
) -> (HashSet<AssetId<Line>>, HashSet<AssetId<XYLine>>) {
    let mut timeseries = HashSet::new();
    let mut xy = HashSet::new();
    for (handle, on_screen) in entries {
        if !on_screen {
            continue;
        }
        match handle {
            LineHandle::Timeseries(h) => {
                timeseries.insert(h.id());
            }
            LineHandle::XY(h) => {
                xy.insert(h.id());
            }
        }
    }
    (timeseries, xy)
}

pub(crate) fn unload_plot_gpu_not_on_screen(
    line_assets: &mut Assets<Line>,
    xy_assets: &mut Assets<XYLine>,
    visible_ts: &HashSet<AssetId<Line>>,
    visible_xy: &HashSet<AssetId<XYLine>>,
    pool: &mut PlotGpuBufferPool,
) {
    let ts_unload: Vec<AssetId<Line>> = line_assets
        .iter()
        .filter_map(|(id, line)| {
            if visible_ts.contains(&id) || !line.data.gpu_resident() {
                None
            } else {
                Some(id)
            }
        })
        .collect();
    for id in ts_unload {
        if let Some(mut line) = line_assets.get_mut(id) {
            line.data.unload_gpu(pool);
        }
    }

    let xy_unload: Vec<AssetId<XYLine>> = xy_assets
        .iter()
        .filter_map(|(id, xy_line)| {
            if visible_xy.contains(&id) || !xy_line.gpu_resident() {
                None
            } else {
                Some(id)
            }
        })
        .collect();
    for id in xy_unload {
        if let Some(mut xy_line) = xy_assets.get_mut(id) {
            xy_line.unload_gpu(pool);
        }
    }
}

pub(crate) fn evict_all_plot_gpu(
    main_world: &mut bevy::prelude::World,
    render_world: &mut bevy::prelude::World,
) -> PlotGpuPoolTrim {
    let trim =
        main_world.resource_scope(|world, mut pool: bevy::prelude::Mut<PlotGpuBufferPool>| {
            if let Some(mut lines) = world.get_resource_mut::<Assets<Line>>() {
                for (_, line) in lines.iter_mut() {
                    line.data.unload_gpu(&mut pool);
                }
            }
            if let Some(mut xy_lines) = world.get_resource_mut::<Assets<XYLine>>() {
                for (_, line) in xy_lines.iter_mut() {
                    line.unload_gpu(&mut pool);
                }
            }
            let mut caches = world.query::<&mut GpuLineCache>();
            for mut cache in caches.iter_mut(world) {
                if let Some(gpu) = cache.0.take() {
                    #[cfg(not(target_family = "wasm"))]
                    pool.release_index(gpu.index_buffer);
                    #[cfg(target_family = "wasm")]
                    let _ = gpu;
                }
            }
            pool.set_live_shard_occupancy(0, 0);
            pool.drain()
        });
    if let Some(mut pause) = main_world.get_resource_mut::<PlotGpuAllocationPause>() {
        pause.pause_for_recovery();
    }

    let mut gpu_lines = render_world.query_filtered::<Entity, bevy::prelude::With<GpuLine>>();
    let entities: Vec<_> = gpu_lines.iter(render_world).collect();
    for entity in entities {
        render_world.despawn(entity);
    }
    trim
}

#[cfg(not(target_family = "wasm"))]
fn extract_lines(
    mut main_world: ResMut<MainWorld>,
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    values_layout: Res<LineValuesLayout>,
) {
    main_world.resource_scope(
        |world, mut cached_state: bevy::prelude::Mut<ExtractLinesState>| {
            if world
                .get_resource_mut::<PlotGpuAllocationPause>()
                .is_some_and(|mut pause| pause.is_active())
            {
                return;
            }
            #[cfg(not(target_family = "wasm"))]
            let gpu_pressure_high = world
                .get_resource::<HardwareStats>()
                .and_then(|stats| stats.device_memory)
                .is_some_and(|memory| {
                    memory.total_bytes > 0
                        && memory.used_bytes.saturating_mul(100)
                            >= memory.total_bytes.saturating_mul(92)
                });
            #[cfg(target_family = "wasm")]
            let gpu_pressure_high = false;
            let mut new_value_budget = if gpu_pressure_high {
                0
            } else {
                PLOT_GPU_NEW_VALUE_BUFFERS_PER_FRAME
            };
            let (
                mut lines,
                viewport_rects,
                _projections,
                mut line_assets,
                mut xy_lines,
                selected_range,
                _earliest,
                mut plot_gpu_pool,
                mut main_commands,
            ) = cached_state.state.params_mut(world);
            let selected = selected_range.0.clone();
            let selected_span_micros = selected.end.0.saturating_sub(selected.start.0);
            let short_window = crate::is_short_accuracy_window(&selected);

            plot_gpu_pool.tick();

            let mut on_screen_entries = Vec::new();
            for (entity, line_handle, child_of, _, _, _, _, _, mut cache) in lines.iter_mut() {
                let on_screen = line_gpu_pane_on_screen(child_of, &viewport_rects);
                if !on_screen
                    && let Some(ref mut cache) = cache
                    && let Some(gpu) = cache.0.take()
                {
                    plot_gpu_pool.release_index(gpu.index_buffer);
                }
                on_screen_entries.push((entity, line_handle.clone(), on_screen));
            }
            let (visible_ts, visible_xy) = visible_plot_gpu_asset_ids(
                on_screen_entries
                    .iter()
                    .map(|(_, handle, on_screen)| (handle, *on_screen)),
            );
            unload_plot_gpu_not_on_screen(
                &mut line_assets,
                &mut xy_lines,
                &visible_ts,
                &visible_xy,
                &mut plot_gpu_pool,
            );

            for (
                entity,
                line_handle,
                child_of,
                config,
                uniform,
                line_visible_range,
                width,
                graph_type,
                mut cache,
            ) in lines.iter_mut()
            {
                if !line_gpu_pane_on_screen(child_of, &viewport_rects) {
                    continue;
                }
                let Some(mut line) = line_handle.get(&mut line_assets, &mut xy_lines) else {
                    continue;
                };
                if !line.has_samples() {
                    if line.gpu_resident() {
                        line.unload_gpu(&mut plot_gpu_pool);
                    }
                    if let Some(ref mut cache) = cache
                        && let Some(gpu) = cache.0.take()
                    {
                        plot_gpu_pool.release_index(gpu.index_buffer);
                    }
                    continue;
                }
                let zoh = line.uses_zoh(*graph_type);
                let draw_uniform = uniform.with_zoh(zoh);
                let has_index_cache = cache.as_ref().is_some_and(|c| c.0.is_some());
                // Camera / clip: continuous visible range for short windows (silky scrub);
                // long windows keep 100 ms quantum to limit index rewrite churn.
                let visible = line_visible_range.0.clone();
                let clip_range = if short_window {
                    visible.clone()
                } else {
                    crate::quantize_visible_range(
                        visible.clone(),
                        crate::TRAILING_RANGE_QUANTUM_MICROS,
                    )
                };
                let data_range = line.data_range(clip_range.clone(), *graph_type);
                let required_value_shards = line.required_value_shards(data_range.clone());
                let value_buffers_needed =
                    line.value_buffers_needing_allocation(data_range.clone());
                let new_values = plot_gpu_pool
                    .new_value_allocations_needed(value_buffers_needed, required_value_shards);
                if plot_gpu_pool.defer_new_allocs(
                    value_buffers_needed,
                    has_index_cache,
                    required_value_shards,
                ) || new_values > new_value_budget
                {
                    // Replay last frame's geometry rather than leaving the line
                    // out of this frame: the draw is rebuilt from scratch every
                    // frame, so a gap here is a visible flicker while a few
                    // stale frames are not.
                    if let Some(gpu_line) = replayable_gpu_line(cache.as_deref(), &line, zoh) {
                        commands.spawn((
                            MainEntity::from(entity),
                            LineBundle {
                                line: line_handle.clone(),
                                config: config.clone(),
                                uniform: draw_uniform,
                                line_visible_range: line_visible_range.clone(),
                                graph_type: *graph_type,
                            },
                            gpu_line.clone(),
                            TemporaryRenderEntity,
                        ));
                    }
                    continue;
                }
                new_value_budget -= new_values;
                // Short windows: step = 1 on clip (truth). Long windows: pixel stride on clip.
                line.queue_load_range(
                    data_range.clone(),
                    &render_queue,
                    &render_device,
                    &mut plot_gpu_pool,
                );
                let Some(x_alloc) = line.x_buffer_shard_alloc() else {
                    continue;
                };
                let x_size = Some(x_alloc.binding_size());
                let x_buffer = x_alloc.buffer().clone();
                let Some(y_alloc) = line.y_buffer_shard_alloc() else {
                    continue;
                };
                let y_size = Some(y_alloc.binding_size());
                let y_buffer = y_alloc.buffer().clone();
                let value_buffer_ids = (x_buffer.id(), y_buffer.id());
                // The bind group must be rebuilt when the value buffers move, but the
                // index buffer does not reference them and is rewritten below. Carry it
                // over instead of releasing it: quarantining it here would make
                // `take_index` refuse a replacement for the whole quarantine window.
                let mut salvaged_index = None;
                if let Some(ref mut cache) = cache
                    && cache
                        .0
                        .as_ref()
                        .is_some_and(|gpu| gpu.value_buffer_ids != value_buffer_ids)
                    && let Some(stale) = cache.0.take()
                {
                    salvaged_index = Some(stale.index_buffer);
                }
                // Reuse the cached buffers/bind group unless the value buffers were
                // reallocated (new `BufferShardAlloc`).
                let cached = cache
                    .as_ref()
                    .and_then(|c| c.0.as_ref())
                    .filter(|g| g.value_buffer_ids == value_buffer_ids);
                let (index_buffer, values_bind_group) = if let Some(gpu_line) = cached {
                    (
                        gpu_line.index_buffer.clone(),
                        gpu_line.values_bind_group.clone(),
                    )
                } else {
                    let Some(index_buffer) =
                        salvaged_index.or_else(|| plot_gpu_pool.take_index(&render_device))
                    else {
                        continue;
                    };
                    let values_bind_group = render_device.create_bind_group(
                        "line values",
                        &values_layout.layout,
                        &[
                            BindGroupEntry {
                                binding: 0,
                                resource: BindingResource::Buffer(BufferBinding {
                                    buffer: &x_buffer,
                                    offset: 0,
                                    size: x_size,
                                }),
                            },
                            BindGroupEntry {
                                binding: 1,
                                resource: BindingResource::Buffer(BufferBinding {
                                    buffer: &y_buffer,
                                    offset: 0,
                                    size: y_size,
                                }),
                            },
                            BindGroupEntry {
                                binding: 2,
                                resource: BindingResource::Buffer(BufferBinding {
                                    buffer: &index_buffer,
                                    offset: 0,
                                    size: Some(INDEX_BUFFER_SIZE),
                                }),
                            },
                        ],
                    );
                    (index_buffer, values_bind_group)
                };
                let content_gen = line.content_gen();
                let range_key = match &line {
                    LineMut::Timeseries(_) => (
                        selected_span_micros,
                        clip_range.start.0,
                        clip_range.end.0,
                        width.0 as i64,
                    ),
                    LineMut::XY(_) => (0, 0, 0, width.0 as i64),
                };
                let prev_key = cached.and_then(|g| {
                    let (sa, sb) = g.last_index_range?;
                    let (ca, cb) = g.last_clip_range?;
                    Some((sa, sb, ca, cb, g.content_gen, g.zoh))
                });
                let written = if prev_key
                    == Some((
                        range_key.0,
                        range_key.1,
                        range_key.2,
                        range_key.3,
                        content_gen,
                        zoh,
                    )) {
                    cached.map(|g| (g.count, g.index_layout.clone()))
                } else {
                    line.write_to_index_buffer(
                        &index_buffer,
                        &render_queue,
                        data_range,
                        width.0,
                        zoh,
                        cached.and_then(|g| g.index_layout.as_deref()),
                    )
                    .map(|(count, layout)| (count, layout.map(Arc::new)))
                };
                let Some((count, index_layout)) = written else {
                    if cached.is_none() {
                        plot_gpu_pool.release_index(index_buffer);
                    }
                    warn_once!("Plot index upload failed; waiting for renderer recovery");
                    continue;
                };
                let gpu_line = GpuLine {
                    values_bind_group,
                    index_buffer,
                    count,
                    zoh,
                    last_index_range: Some((range_key.0, range_key.1)),
                    last_clip_range: Some((range_key.2, range_key.3)),
                    content_gen,
                    value_buffer_ids,
                    index_layout,
                };

                // Persist for the next frame's extract.
                if let Some(ref mut cache) = cache {
                    cache.0 = Some(gpu_line.clone());
                } else {
                    main_commands
                        .entity(entity)
                        .insert(GpuLineCache(Some(gpu_line.clone())));
                }

                commands.spawn((
                    MainEntity::from(entity),
                    LineBundle {
                        line: line_handle.clone(),
                        config: config.clone(),
                        uniform: draw_uniform,
                        line_visible_range: line_visible_range.clone(),
                        graph_type: *graph_type,
                    },
                    gpu_line,
                    TemporaryRenderEntity,
                ));
            }
            let mut shards_used = 0;
            let mut shards_capacity = 0;
            for (_, line) in line_assets.iter() {
                for alloc in [
                    line.data.data_buffer_shard_alloc(),
                    line.data.timestamp_buffer_shard_alloc(),
                ]
                .into_iter()
                .flatten()
                {
                    shards_used += alloc.used_shards();
                    shards_capacity += alloc.capacity_shards();
                }
            }
            for (_, line) in xy_lines.iter() {
                for alloc in [line.x_shard_alloc.as_ref(), line.y_shard_alloc.as_ref()]
                    .into_iter()
                    .flatten()
                {
                    shards_used += alloc.used_shards();
                    shards_capacity += alloc.capacity_shards();
                }
            }
            plot_gpu_pool.set_live_shard_occupancy(shards_used, shards_capacity);
            cached_state.state.apply(world);
        },
    );
}

/// Packed line instances: `point_a.xy, point_b.xy, hold`.
///
/// Zero-order hold is baked here. The last sample of the last strip is one
/// instance with `hold = 1`, which the shader stretches to the right edge.
#[cfg(any(target_family = "wasm", test))]
fn line_segments_from_strips(strips: &[Vec<(f32, f32)>], zoh: bool) -> Vec<f32> {
    let mut out = Vec::new();
    let mut last = None;
    for strip in strips {
        let mut prev = None;
        for &point in strip {
            if let Some(a) = prev {
                if zoh {
                    push_line_segment(&mut out, a, (point.0, a.1), 0.0);
                    if a.1 != point.1 {
                        push_line_segment(&mut out, (point.0, a.1), point, 0.0);
                    }
                } else {
                    push_line_segment(&mut out, a, point, 0.0);
                }
            }
            prev = Some(point);
            last = Some(point);
        }
    }
    if zoh && let Some(point) = last {
        push_line_segment(&mut out, point, point, 1.0);
    }
    out
}

#[cfg(any(target_family = "wasm", test))]
fn push_line_segment(out: &mut Vec<f32>, a: (f32, f32), b: (f32, f32), hold: f32) {
    // Pad to 24 bytes so the instance stride is a multiple of the vec2 alignment.
    out.extend_from_slice(&[a.0, a.1, b.0, b.1, hold, 0.0]);
}

#[cfg(any(target_family = "wasm", test))]
fn point_instances_from_strips(strips: &[Vec<(f32, f32)>]) -> Vec<f32> {
    let mut out = Vec::new();
    for strip in strips {
        for &(x, y) in strip {
            out.extend_from_slice(&[x, y]);
        }
    }
    out
}

#[cfg(target_family = "wasm")]
fn plot_instance_stride(graph_type: GraphType) -> usize {
    match graph_type {
        GraphType::Line => 6,
        GraphType::Point | GraphType::Bar => 2,
    }
}

#[cfg(target_family = "wasm")]
fn orthographic_area(projection: Option<&Projection>) -> Rect {
    match projection {
        Some(Projection::Orthographic(ortho)) => ortho.area,
        _ => Rect::new(-1.0, -1.0, 1.0, 1.0),
    }
}

#[cfg(target_family = "wasm")]
fn plot_to_clip(area: Rect, point: (f32, f32)) -> (f32, f32) {
    let width = area.max.x - area.min.x;
    let height = area.max.y - area.min.y;
    let x = if width.abs() > f32::EPSILON {
        (point.0 - area.min.x) / width * 2.0 - 1.0
    } else {
        0.0
    };
    let y = if height.abs() > f32::EPSILON {
        (point.1 - area.min.y) / height * 2.0 - 1.0
    } else {
        0.0
    };
    (x, y)
}

/// Line instances are plot-space. The wasm line shader consumes clip space.
#[cfg(target_family = "wasm")]
fn preclip_line_floats(floats: &mut [f32], area: Rect) {
    let mut i = 0;
    while i + 5 < floats.len() {
        let a = plot_to_clip(area, (floats[i], floats[i + 1]));
        let b = plot_to_clip(area, (floats[i + 2], floats[i + 3]));
        floats[i] = a.0;
        floats[i + 1] = a.1;
        floats[i + 2] = b.0;
        floats[i + 3] = b.1;
        i += 6;
    }
}

#[cfg(target_family = "wasm")]
fn plot_vertex_floats(
    line: &LineMut<'_>,
    data_range: Range<Timestamp>,
    earliest: Timestamp,
    pixel_width: usize,
    visible_x: (f32, f32),
    graph_type: GraphType,
    zoh: bool,
) -> Vec<f32> {
    let strips = match line {
        LineMut::Timeseries(line) => {
            let strips = line
                .data
                .visible_plot_strips(data_range.clone(), earliest, zoh);
            let mut strips = if strips.iter().any(|strip| !strip.is_empty()) {
                strips
            } else if let Some(span) = line.data.stored_exclusive_span() {
                // The camera range can miss chunks when it was quantized from a
                // stale visible range. The stored span still matches the samples
                // that produced the axis bounds.
                line.data.visible_plot_strips(span, earliest, zoh)
            } else {
                strips
            };
            let x_scale = WASM_TIMESERIES_X_SCALE as f32;
            for strip in &mut strips {
                for point in strip.iter_mut() {
                    point.0 *= x_scale;
                }
                if graph_type == GraphType::Line {
                    // Budget against the actual camera, including when the stored
                    // fallback span is wider than the displayed time window.
                    *strip = pixel_envelope(strip, visible_x, pixel_width);
                }
            }
            strips
        }
        LineMut::XY(xy) => vec![xy.visible_plot_points(pixel_width)],
    };
    match graph_type {
        GraphType::Line => line_segments_from_strips(&strips, zoh),
        GraphType::Point | GraphType::Bar => point_instances_from_strips(&strips),
    }
}

/// Preserve the ordered endpoints and extrema of each occupied pixel column.
/// Each strip is processed separately so decimation cannot bridge data gaps.
#[cfg(any(target_family = "wasm", test))]
fn pixel_envelope(points: &[(f32, f32)], range: (f32, f32), width: usize) -> Vec<(f32, f32)> {
    let span = f64::from(range.1) - f64::from(range.0);
    if points.len() <= 4 || !span.is_finite() || span <= 0.0 || width == 0 {
        return points.to_vec();
    }
    let column = |x: f32| {
        (((f64::from(x) - f64::from(range.0)) / span * width as f64).floor())
            .clamp(-1.0, width as f64) as i64
    };
    let mut out = Vec::with_capacity(points.len().min(width.saturating_add(2).saturating_mul(4)));
    let mut first = 0;
    while first < points.len() {
        if !points[first].0.is_finite() || !points[first].1.is_finite() {
            out.push(points[first]);
            first += 1;
            continue;
        }
        let bucket = column(points[first].0);
        let mut end = first + 1;
        let mut min = first;
        let mut max = first;
        while end < points.len()
            && points[end].0.is_finite()
            && points[end].1.is_finite()
            && column(points[end].0) == bucket
        {
            if points[end].1 < points[min].1 {
                min = end;
            }
            if points[end].1 > points[max].1 {
                max = end;
            }
            end += 1;
        }
        let mut indices = [first, min, max, end - 1];
        indices.sort_unstable();
        let mut previous = None;
        for index in indices {
            if previous != Some(index) {
                out.push(points[index]);
            }
            previous = Some(index);
        }
        first = end;
    }
    out
}

#[cfg(target_family = "wasm")]
fn extract_plot_lines_wasm(
    mut main_world: ResMut<MainWorld>,
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    main_world.resource_scope(
        |world, mut cached_state: bevy::prelude::Mut<ExtractLinesState>| {
            let (
                mut lines,
                viewport_rects,
                projections,
                mut line_assets,
                mut xy_lines,
                selected_range,
                earliest,
                mut plot_gpu_pool,
                mut main_commands,
            ) = cached_state.state.params_mut(world);
            plot_gpu_pool.tick();
            let selected = selected_range.0.clone();
            let selected_span_micros = selected.end.0.saturating_sub(selected.start.0);
            let short_window = crate::is_short_accuracy_window(&selected);
            let mut ts_seen = 0u32;
            let mut xy_seen = 0u32;
            let mut off_screen = 0u32;
            let mut missing_asset = 0u32;
            let mut no_samples = 0u32;
            let mut empty_upload = 0u32;
            let mut spawned = 0u32;
            let mut rebuilt: Vec<String> = Vec::new();

            for (
                entity,
                line_handle,
                child_of,
                config,
                uniform,
                line_visible_range,
                width,
                graph_type,
                mut cache,
            ) in lines.iter_mut()
            {
                match line_handle {
                    LineHandle::Timeseries(_) => ts_seen += 1,
                    LineHandle::XY(_) => xy_seen += 1,
                }
                if !line_gpu_pane_on_screen(child_of, &viewport_rects) {
                    off_screen += 1;
                    if let Some(ref mut cache) = cache {
                        cache.0.take();
                    }
                    continue;
                }
                let Some(line) = line_handle.get(&mut line_assets, &mut xy_lines) else {
                    missing_asset += 1;
                    continue;
                };
                if !line.has_samples() {
                    no_samples += 1;
                    if let Some(ref mut cache) = cache {
                        cache.0.take();
                    }
                    continue;
                }
                let zoh = line.uses_zoh(*graph_type);
                let draw_uniform = uniform.with_zoh(zoh);
                let visible = line_visible_range.0.clone();
                let clip_range = if short_window {
                    visible
                } else {
                    crate::quantize_visible_range(visible, crate::TRAILING_RANGE_QUANTUM_MICROS)
                };
                // Match auto-y, which reads `SelectedTimeRange`. The per-line visible
                // range can be a short prefix of that window, so the stroke's samples
                // never enter the y span the axis was built from.
                let data_range = line.data_range(selected.clone(), *graph_type);
                let content_gen = line.content_gen();
                let area = orthographic_area(
                    child_of.and_then(|child| projections.get(child.parent()).ok()),
                );
                let clip_key = [
                    area.min.x.to_bits(),
                    area.min.y.to_bits(),
                    area.max.x.to_bits(),
                    area.max.y.to_bits(),
                ];
                let range_key = (
                    selected_span_micros,
                    clip_range.start.0,
                    clip_range.end.0,
                    width.0 as i64,
                );
                let cached = cache.as_ref().and_then(|c| c.0.as_ref());
                let prev_key = cached.and_then(|gpu| {
                    let (span, start) = gpu.last_index_range?;
                    let (end, pixels) = gpu.last_clip_range?;
                    Some((
                        span,
                        start,
                        end,
                        pixels,
                        gpu.content_gen,
                        gpu.zoh,
                        gpu.clip_key,
                    ))
                });
                let awaiting_earliest = matches!(line_handle, LineHandle::Timeseries(_))
                    && earliest.0 == Timestamp(i64::MAX);
                // Cached vertices use the previous origin. Draw nothing until the new one arrives.
                let gpu_line = if awaiting_earliest {
                    None
                } else if prev_key
                    == Some((
                        range_key.0,
                        range_key.1,
                        range_key.2,
                        range_key.3,
                        content_gen,
                        zoh,
                        clip_key,
                    ))
                {
                    cached.cloned()
                } else {
                    let mut floats = plot_vertex_floats(
                        &line,
                        data_range.clone(),
                        earliest.0,
                        width.0,
                        (area.min.x, area.max.x),
                        *graph_type,
                        zoh,
                    );
                    let mut plot_min = (f32::MAX, f32::MAX);
                    let mut plot_max = (f32::MIN, f32::MIN);
                    if matches!(*graph_type, GraphType::Line) {
                        let mut i = 0;
                        while i + 3 < floats.len() {
                            for k in [0, 2] {
                                plot_min.0 = plot_min.0.min(floats[i + k]);
                                plot_max.0 = plot_max.0.max(floats[i + k]);
                            }
                            for k in [1, 3] {
                                plot_min.1 = plot_min.1.min(floats[i + k]);
                                plot_max.1 = plot_max.1.max(floats[i + k]);
                            }
                            i += 6;
                        }
                        preclip_line_floats(&mut floats, area);
                    }
                    if matches!(line_handle, LineHandle::Timeseries(_)) {
                        let n = floats.len() / 6;
                        rebuilt.push(format!(
                            "{n} y={:.3}..{:.3} area_y={:.2}..{:.2}",
                            plot_min.1, plot_max.1, area.min.y, area.max.y
                        ));
                    }
                    let stride = plot_instance_stride(*graph_type);
                    if floats.len() < stride {
                        empty_upload += 1;
                        None
                    } else {
                        let required = floats.as_bytes().len() as u64;
                        // Moving plot windows rewrite these vertices frequently.
                        // Keep the allocation instead of creating mapped buffers
                        // faster than the browser can reclaim them.
                        let segment_buffer = cached
                            .filter(|line| line.segment_buffer.size() >= required)
                            .map(|line| line.segment_buffer.clone())
                            .unwrap_or_else(|| {
                                render_device.create_buffer(&BufferDescriptor {
                                    label: Some("plot line segments"),
                                    size: required.next_power_of_two(),
                                    usage: BufferUsages::VERTEX | BufferUsages::COPY_DST,
                                    mapped_at_creation: false,
                                })
                            });
                        render_queue.write_buffer(&segment_buffer, 0, floats.as_bytes());
                        Some(GpuLine {
                            segment_buffer,
                            count: (floats.len() / stride) as u32,
                            zoh,
                            last_index_range: Some((range_key.0, range_key.1)),
                            last_clip_range: Some((range_key.2, range_key.3)),
                            content_gen,
                            clip_key,
                            index_layout: None,
                        })
                    }
                };
                let Some(gpu_line) = gpu_line else {
                    if let Some(ref mut cache) = cache {
                        cache.0.take();
                    }
                    continue;
                };
                spawned += 1;
                if let Some(ref mut cache) = cache {
                    cache.0 = Some(gpu_line.clone());
                } else {
                    main_commands
                        .entity(entity)
                        .insert(GpuLineCache(Some(gpu_line.clone())));
                }
                commands.spawn((
                    MainEntity::from(entity),
                    LineBundle {
                        line: line_handle.clone(),
                        config: config.clone(),
                        uniform: draw_uniform,
                        line_visible_range: line_visible_range.clone(),
                        graph_type: *graph_type,
                    },
                    gpu_line,
                    TemporaryRenderEntity,
                ));
            }
            if !rebuilt.is_empty() {
                static LOGS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if LOGS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    bevy::log::warn!(
                        "plot wasm ts={ts_seen} xy={xy_seen} off={off_screen} miss={missing_asset} nosamp={no_samples} empty={empty_upload} spawned={spawned} rebuilt={}",
                        rebuilt.join(" ")
                    );
                }
            }
            cached_state.state.apply(world);
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn queue_line(
    draw_functions: Res<DrawFunctions<Transparent2d>>,
    pipeline: Res<LinePipeline>,
    mut pipelines: ResMut<SpecializedRenderPipelines<LinePipeline>>,
    pipeline_cache: Res<PipelineCache>,
    lines: Query<(Entity, &MainEntity, &LineConfig, &GraphType)>,
    mut transparent_render_phases: ResMut<ViewSortedRenderPhases<Transparent2d>>,
    mut views: Query<(&ExtractedView, &Msaa, Option<&RenderLayers>)>,
) {
    let draw_function = draw_functions.read().get_id::<DrawLine2d>().unwrap();

    for (view, msaa, render_layers) in &mut views {
        let Some(transparent_phase) = transparent_render_phases.get_mut(&view.retained_view_entity)
        else {
            continue;
        };

        let render_layers = render_layers.unwrap_or_default();
        for (entity, main_entity, config, graph_type) in &lines {
            if !config.render_layers.intersects(render_layers) {
                continue;
            }

            let pipeline = pipelines.specialize(
                &pipeline_cache,
                &pipeline,
                LinePipelineKey {
                    msaa_samples: msaa.samples(),
                    target_format: view.target_format,
                    graph_type: *graph_type,
                },
            );

            transparent_phase.add_transient(Transparent2d {
                entity: (entity, *main_entity),
                draw_function,
                pipeline,
                batch_range: 0..1,
                extra_index: PhaseItemExtraIndex::None,
                sort_key: FloatOrd(0.0),
                extracted_index: 0,
                indexed: !cfg!(target_family = "wasm"),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        LineHandle, PendingUnusedPlotLines, apply_pending_unused_plot_lines,
        line_segments_from_strips, plot_draw_replay_allowed, release_unused_plot_line,
        timeseries_data_range, timeseries_uses_zoh,
    };
    use crate::ui::plot::data::Chunk;
    use crate::ui::plot::{
        CollectedGraphData, Line, PlotDataComponent, PlotGpuBufferPool, PlotLineKey, PlotLineUsers,
        XYLine,
    };
    use bevy::asset::Assets;
    use bevy::ecs::system::SystemState;
    use bevy::prelude::{Commands, World};
    use impeller::types::{ComponentId, Timestamp};
    use impeller_wkt::GraphType;

    #[test]
    fn pixel_envelope_preserves_spikes_and_temporal_order() {
        let mut points: Vec<_> = (0..1000).map(|i| (i as f32, 0.0)).collect();
        points[351].1 = 90.0;
        points[352].1 = -70.0;
        let sampled = super::pixel_envelope(&points, (0.0, 1000.0), 10);
        assert!(sampled.len() <= 40);
        assert_eq!(sampled.first(), points.first());
        assert_eq!(sampled.last(), points.last());
        assert!(sampled.contains(&points[351]));
        assert!(sampled.contains(&points[352]));
        assert!(sampled.windows(2).all(|pair| pair[0].0 < pair[1].0));
    }

    #[test]
    fn pixel_envelope_uses_displayed_window_for_wider_stored_data() {
        let points: Vec<_> = (0..5200).map(|i| (i as f32 / 10.0, i as f32)).collect();
        let sampled = super::pixel_envelope(&points, (420.0, 450.0), 300);
        // Samples a pixel apart within the view must survive, even if the
        // fallback data contains the entire recording.
        for point in &points[4200..4500] {
            assert!(sampled.contains(point));
        }
        assert!(sampled.len() <= 4 * 302);
        assert!(sampled.contains(&points[4199]));
        assert!(sampled.contains(&points[4500]));
    }

    #[test]
    fn pixel_envelope_keeps_gaps_and_terminal_hold() {
        let strips = [
            vec![(0.0, 1.0), (0.1, 5.0), (0.2, 2.0), (0.3, 3.0), (0.4, 4.0)],
            vec![(5.0, 7.0), (6.0, 8.0)],
        ];
        let reduced: Vec<_> = strips
            .iter()
            .map(|strip| super::pixel_envelope(strip, (0.0, 10.0), 1))
            .collect();
        let segments = super::line_segments_from_strips(&reduced, true);
        assert!(
            !segments
                .as_chunks::<6>()
                .0
                .iter()
                .any(|s| s[0] < 1.0 && s[2] >= 5.0)
        );
        assert_eq!(
            &segments[segments.len() - 6..],
            &[6.0, 8.0, 6.0, 8.0, 1.0, 0.0]
        );
    }

    #[test]
    fn pixel_envelope_does_not_discard_nonfinite_breaks() {
        let points = [
            (0.0, 1.0),
            (0.1, 1.0),
            (0.2, f32::NAN),
            (0.3, 1.0),
            (0.4, 1.0),
        ];
        let sampled = super::pixel_envelope(&points, (0.0, 1.0), 1);
        assert_eq!(sampled.len(), 5);
        assert!(sampled[2].1.is_nan());
        assert_eq!(
            super::pixel_envelope(&points[..2], (0.0, 1.0), 1),
            points[..2]
        );
    }

    fn plot_world() -> World {
        let mut world = World::new();
        world.init_resource::<PlotLineUsers>();
        world.init_resource::<PendingUnusedPlotLines>();
        world.init_resource::<CollectedGraphData>();
        world.init_resource::<PlotGpuBufferPool>();
        world.insert_resource(Assets::<Line>::default());
        world
    }

    fn insert_collected_line(world: &mut World, handle: bevy::asset::Handle<Line>) -> ComponentId {
        let component_id = ComponentId::new("rocket.mach");
        let mut collected = world.resource_mut::<CollectedGraphData>();
        let mut component = PlotDataComponent::new("rocket.mach", vec!["x".into()]);
        component.lines.insert(0, handle);
        collected.components.insert(component_id, component);
        component_id
    }

    #[test]
    fn release_is_noop_while_line_still_has_users() {
        let mut world = plot_world();
        let handle = world.resource_mut::<Assets<Line>>().add(Line::default());
        let component_id = insert_collected_line(&mut world, handle.clone());
        world.spawn(LineHandle::Timeseries(handle.clone()));
        let key = PlotLineKey::Timeseries(handle.id());

        release_unused_plot_line(&mut world, key);

        assert!(
            world
                .resource::<CollectedGraphData>()
                .get_line(&component_id, 0)
                .is_some(),
            "in-use line must not be removed from collected data"
        );
        assert_eq!(world.resource::<PlotLineUsers>().count(key), 1);
    }

    #[test]
    fn deferred_release_skips_line_reacquired_before_apply() {
        let mut world = plot_world();
        let handle = world.resource_mut::<Assets<Line>>().add(Line::default());
        let component_id = insert_collected_line(&mut world, handle.clone());
        let entity = world.spawn(LineHandle::Timeseries(handle.clone())).id();
        let key = PlotLineKey::Timeseries(handle.id());
        assert_eq!(world.resource::<PlotLineUsers>().count(key), 1);

        // Same command batch: last user drops, then a new handle retains the key.
        // A hook-queued Command would flush after despawn and unload the live line.
        let mut system_state: SystemState<Commands> = SystemState::new(&mut world);
        {
            let mut commands = system_state.get_mut(&mut world).expect("commands");
            commands.entity(entity).despawn();
            commands.spawn(LineHandle::Timeseries(handle));
        }
        system_state.apply(&mut world);
        world.flush();
        apply_pending_unused_plot_lines(&mut world);

        assert!(
            world
                .resource::<CollectedGraphData>()
                .get_line(&component_id, 0)
                .is_some(),
            "reacquired line must stay collected after deferred release"
        );
        assert_eq!(world.resource::<PlotLineUsers>().count(key), 1);
        assert_eq!(world.query::<&LineHandle>().iter(&world).count(), 1);
    }

    #[test]
    fn deferred_release_drops_line_that_stays_unused() {
        let mut world = plot_world();
        let handle = world.resource_mut::<Assets<Line>>().add(Line::default());
        let component_id = insert_collected_line(&mut world, handle.clone());
        let entity = world.spawn(LineHandle::Timeseries(handle.clone())).id();
        let key = PlotLineKey::Timeseries(handle.id());

        world.despawn(entity);
        apply_pending_unused_plot_lines(&mut world);

        assert!(
            world
                .resource::<CollectedGraphData>()
                .get_line(&component_id, 0)
                .is_none(),
            "unused line must still be dropped"
        );
        assert_eq!(world.resource::<PlotLineUsers>().count(key), 0);
    }

    #[test]
    fn draw_replay_needs_the_line_to_still_own_the_cached_buffers() {
        assert!(plot_draw_replay_allowed(Some((1, 2)), Some((1, 2))));
        assert!(
            !plot_draw_replay_allowed(Some((1, 2)), Some((3, 4))),
            "buffers moved: the cached bind group may now hold another line's data"
        );
        assert!(
            !plot_draw_replay_allowed(Some((1, 2)), None),
            "line owns no buffers, so nothing keeps the cached ones out of the pool"
        );
        assert!(
            !plot_draw_replay_allowed(None, Some((1, 2))),
            "nothing drawn yet"
        );
        assert!(!plot_draw_replay_allowed::<(u32, u32)>(None, None));
    }

    #[test]
    fn zoh_segments_step_inside_a_strip_and_hold_the_last_sample() {
        let strips = vec![vec![(0.0, 1.0), (2.0, 3.0)], vec![(4.0, 5.0)]];
        let segments = line_segments_from_strips(&strips, true);
        assert_eq!(
            segments,
            vec![
                0.0, 1.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0, 2.0, 3.0, 0.0, 0.0, 4.0, 5.0, 4.0, 5.0,
                1.0, 0.0,
            ]
        );
    }

    #[test]
    fn line_segments_do_not_bridge_strips() {
        let strips = vec![vec![(0.0, 0.0), (1.0, 1.0)], vec![(3.0, 0.0), (4.0, 1.0)]];
        let segments = line_segments_from_strips(&strips, false);
        assert_eq!(
            segments,
            vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 3.0, 0.0, 4.0, 1.0, 0.0, 0.0,]
        );
    }

    #[test]
    fn flat_zoh_step_skips_a_zero_length_riser() {
        let strips = vec![vec![(0.0, 1.0), (2.0, 1.0)]];
        let segments = line_segments_from_strips(&strips, true);
        assert_eq!(
            segments,
            vec![0.0, 1.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0, 2.0, 1.0, 1.0, 0.0]
        );
    }

    #[test]
    fn graph_type_controls_predecessor_rendering_and_bounds() {
        let mut line = Line::default();
        line.data.insert(
            Chunk::from_iter(
                &[Timestamp(0), Timestamp(10)],
                Timestamp(0),
                [100.0f32, 2.0].into_iter(),
            )
            .expect("chunk"),
        );
        let visible = Timestamp(10)..Timestamp(20);

        assert!(timeseries_uses_zoh(GraphType::Line));
        assert!(!timeseries_uses_zoh(GraphType::Point));
        assert!(!timeseries_uses_zoh(GraphType::Bar));
        let line_range = timeseries_data_range(&line, visible.clone(), GraphType::Line);
        assert_eq!(line_range, Timestamp(0)..Timestamp(20));
        assert_eq!(line.data.range_summary(line_range).max, Some(100.0));
        for graph_type in [GraphType::Point, GraphType::Bar] {
            let range = timeseries_data_range(&line, visible.clone(), graph_type);
            assert_eq!(range, visible);
            assert_eq!(line.data.range_summary(range).max, Some(2.0));
        }
    }

    /// Bevy runs `on_discard`/`on_insert` — not `on_add`/`on_remove` — when a
    /// component is overwritten, so `LineHandle`'s hooks skip a replacement and
    /// neither retain the new asset nor release the old one. No caller replaces
    /// a handle with a different asset today; this records the latent trap.
    #[test]
    #[ignore = "LineHandle still uses on_add/on_remove; see #822 follow-up"]
    fn replacing_line_handle_runs_retain_and_release_hooks() {
        let mut world = plot_world();
        world.insert_resource(Assets::<XYLine>::default());
        let old = world
            .resource_mut::<Assets<XYLine>>()
            .add(XYLine::default());
        let new = world
            .resource_mut::<Assets<XYLine>>()
            .add(XYLine::default());
        let old_key = PlotLineKey::XY(old.id());
        let new_key = PlotLineKey::XY(new.id());

        let entity = world.spawn(LineHandle::XY(old.clone())).id();
        assert_eq!(world.resource::<PlotLineUsers>().count(old_key), 1);

        world.entity_mut(entity).insert(LineHandle::XY(new.clone()));
        world.flush();
        apply_pending_unused_plot_lines(&mut world);

        assert_eq!(
            world.resource::<PlotLineUsers>().count(new_key),
            1,
            "replacement handle must be retained"
        );
        assert_eq!(
            world.resource::<PlotLineUsers>().count(old_key),
            0,
            "replaced handle must be released"
        );
    }
}
