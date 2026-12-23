//! Height readback for ortho batch captures: a job with a `heights` path also gets the world
//! height of each pixel's topmost opaque surface, read from the main pass's depth buffer.
//!
//! The GPU-driven draw is a `Transparent3d` phase item, so it renders into the view's
//! `ViewDepthTexture`: the opaque pass clears it to 0 (reverse-z far), the main pass writes it
//! after the cut-field discard, and nothing later in the graph touches it. Translucent passes
//! (water, decal colour) do not write depth, so a height under water is the floor beneath it.
//!
//! The view is multisampled (Bevy's default `Msaa`), so it cannot be copied to a buffer; a compute
//! pass resolves it to one f32 per pixel, taking the nearest sample.

use bevy::core_pipeline::core_3d::graph::{Core3d, Node3d};
use bevy::ecs::query::QueryItem;
use bevy::prelude::*;
use bevy::render::{
    extract_resource::{ExtractResource, ExtractResourcePlugin},
    render_graph::{
        NodeRunError, RenderGraphContext, RenderGraphExt, RenderLabel, ViewNode, ViewNodeRunner,
    },
    render_resource::{
        binding_types::{storage_buffer_sized, uniform_buffer_sized, texture_depth_2d, texture_depth_2d_multisampled},
        BindGroupEntries, BindGroupLayout, BindGroupLayoutEntries, Buffer, BufferDescriptor,
        BufferUsages, CachedComputePipelineId, ComputePassDescriptor, ComputePipelineDescriptor,
        PipelineCache, ShaderStages,
    },
    renderer::{RenderContext, RenderDevice},
    view::ViewDepthTexture,
    Render, RenderApp, RenderStartup, RenderSystems,
};
use std::sync::Mutex;

/// Main world -> render world: resolve the depth of the frame this is extracted with, for request
/// `gen`. Generations only grow; 0 asks for nothing.
#[derive(Resource, Clone, Default)]
pub struct HeightsRequest {
    pub gen: u64,
    /// Eye height, near, far: for the 16-bit resolve.
    pub clip: [f32; 4],
}

impl ExtractResource for HeightsRequest {
    type Source = HeightsRequest;
    fn extract_resource(s: &Self) -> Self {
        s.clone()
    }
}

/// Raw reverse-z depth, row-major, `width x height`.
pub struct Depth {
    pub width: u32,
    pub height: u32,
    pub data: Vec<f32>,
    pub cm: Vec<u16>,
}

static FREED: Mutex<Vec<Buffer>> = Mutex::new(Vec::new());
static RESULTS: Mutex<Vec<(u64, Result<Depth, String>)>> = Mutex::new(Vec::new());

/// The resolved depth for request `gen`, once the render world has read it back.
pub fn take(gen: u64) -> Option<Result<Depth, String>> {
    let mut r = RESULTS.lock().unwrap();
    let i = r.iter().position(|(g, _)| *g == gen)?;
    Some(r.swap_remove(i).1)
}

#[derive(Resource)]
struct HeightsPipelines {
    single: (BindGroupLayout, CachedComputePipelineId),
    multi: (BindGroupLayout, CachedComputePipelineId),
    clip: Buffer,
}

#[derive(Default)]
struct State {
    done_gen: u64,
    storage: Option<Buffer>,
    free: Vec<Buffer>,
    /// Copied this frame, mapped in `Cleanup` once the frame is submitted.
    pending: Option<(u64, Buffer, u32, u32)>,
    waiting: Vec<(u64, Buffer, u32, u32, std::sync::mpsc::Receiver<bool>)>,
}

#[derive(Resource, Default)]
struct HeightsState(Mutex<State>);

fn init_pipelines(
    mut commands: Commands,
    device: Res<RenderDevice>,
    cache: Res<PipelineCache>,
    asset_server: Res<AssetServer>,
) {
    let shader = asset_server.load("shaders/ortho_heights.wgsl");
    let h16 = crate::ortho::perf().h16;
    let make = |multisampled: bool| {
        let depth = if multisampled { texture_depth_2d_multisampled() } else { texture_depth_2d() };
        let layout = if h16 {
            device.create_bind_group_layout(
                "eft_ortho_heights_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::COMPUTE,
                    (depth, storage_buffer_sized(false, None), uniform_buffer_sized(false, None)),
                ),
            )
        } else {
            device.create_bind_group_layout(
                "eft_ortho_heights_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::COMPUTE,
                    (depth, storage_buffer_sized(false, None)),
                ),
            )
        };
        let id = cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some("eft_ortho_heights".into()),
            layout: vec![layout.clone()],
            push_constant_ranges: vec![],
            shader: shader.clone(),
            shader_defs: {
                let mut d = vec![];
                if multisampled {
                    d.push("MULTISAMPLED".into());
                }
                if h16 {
                    d.push("PACK16".into());
                }
                d
            },
            entry_point: Some(if h16 { "cs_pack16" } else { "cs_resolve" }.into()),
            zero_initialize_workgroup_memory: false,
        });
        (layout, id)
    };
    let single = make(false);
    let multi = make(true);
    let clip = device.create_buffer(&BufferDescriptor {
        label: Some("eft_ortho_heights_clip"),
        size: 16,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    commands.insert_resource(HeightsPipelines { single, multi, clip });
}

#[derive(RenderLabel, Debug, Clone, Hash, PartialEq, Eq)]
struct HeightsLabel;

#[derive(Default)]
struct HeightsNode;

impl ViewNode for HeightsNode {
    type ViewQuery = &'static ViewDepthTexture;

    fn run<'w>(
        &self,
        graph: &mut RenderGraphContext,
        render_context: &mut RenderContext<'w>,
        depth: QueryItem<'w, '_, Self::ViewQuery>,
        world: &'w World,
    ) -> Result<(), NodeRunError> {
        if world.get::<crate::render::CullCamera>(graph.view_entity()).is_none() {
            return Ok(());
        }
        let (Some(req), Some(pipes), Some(state)) = (
            world.get_resource::<HeightsRequest>(),
            world.get_resource::<HeightsPipelines>(),
            world.get_resource::<HeightsState>(),
        ) else {
            return Ok(());
        };
        let mut st = state.0.lock().unwrap();
        if req.gen <= st.done_gen || st.pending.is_some() {
            return Ok(());
        }
        let tex = &depth.texture;
        let (layout, id) = if tex.sample_count() > 1 { &pipes.multi } else { &pipes.single };
        // Still compiling: the request stays open and the next frame, with the same camera, retries.
        let Some(pipeline) = world.resource::<PipelineCache>().get_compute_pipeline(*id) else {
            return Ok(());
        };
        let (w, h) = (tex.width(), tex.height());
        let h16 = crate::ortho::perf().h16;
        let size = w as u64 * h as u64 * if h16 { 2 } else { 4 };
        let device = render_context.render_device().clone();
        if st.storage.as_ref().is_none_or(|b| b.size() != size) {
            st.storage = Some(device.create_buffer(&BufferDescriptor {
                label: Some("eft_ortho_heights"),
                size,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
        }
        let storage = st.storage.clone().unwrap();
        st.free.retain(|b| b.size() == size);
        let readback = st.free.pop().unwrap_or_else(|| device.create_buffer(&BufferDescriptor {
            label: Some("eft_ortho_heights_readback"),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        let bind = if h16 {
            world.resource::<bevy::render::renderer::RenderQueue>()
                .write_buffer(&pipes.clip, 0, bytemuck::cast_slice(&req.clip));
            device.create_bind_group(
                "eft_ortho_heights_bg",
                layout,
                &BindGroupEntries::sequential((depth.view(), storage.as_entire_binding(), pipes.clip.as_entire_binding())),
            )
        } else {
            device.create_bind_group(
                "eft_ortho_heights_bg",
                layout,
                &BindGroupEntries::sequential((depth.view(), storage.as_entire_binding())),
            )
        };
        let encoder = render_context.command_encoder();
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("eft_ortho_heights"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(if h16 { w.div_ceil(16) } else { w.div_ceil(8) }, h.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&storage, 0, &readback, 0, size);
        st.done_gen = req.gen;
        st.pending = Some((req.gen, readback, w, h));
        Ok(())
    }
}

/// After the frame's submit: map the copy and hand it to the main world. Blocking, once per tile.
fn read_back(state: Option<Res<HeightsState>>, device: Res<RenderDevice>) {
    let Some(state) = state else { return };
    if crate::ortho::perf().pipe > 0 {
        let mut st = state.0.lock().unwrap();
        st.free.append(&mut FREED.lock().unwrap());
        let mut i = 0;
        while i < st.waiting.len() {
            if st.waiting[i].4.try_recv() == Ok(true) {
                let (gen, buf, w, h, _) = st.waiting.swap_remove(i);
                bevy::tasks::AsyncComputeTaskPool::get()
                    .spawn(async move {
                        let (mut data, mut cm) = (Vec::new(), Vec::new());
                        {
                            let range = buf.slice(..).get_mapped_range();
                            if crate::ortho::perf().h16 {
                                cm = bytemuck::cast_slice::<u8, u16>(&range).to_vec();
                            } else {
                                data = bytemuck::cast_slice::<u8, f32>(&range).to_vec();
                            }
                        }
                        buf.unmap();
                        if crate::ortho::perf().rbpool {
                            FREED.lock().unwrap().push(buf);
                        }
                        RESULTS.lock().unwrap().push((gen, Ok(Depth { width: w, height: h, data, cm })));
                    })
                    .detach();
            } else {
                i += 1;
            }
        }
        if let Some((gen, buf, w, h)) = st.pending.take() {
            let (tx, rx) = std::sync::mpsc::channel();
            buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r.is_ok());
            });
            st.waiting.push((gen, buf, w, h, rx));
        }
        return;
    }
    let Some((gen, buf, w, h)) = state.0.lock().unwrap().pending.take() else { return };
    let (tx, rx) = std::sync::mpsc::channel();
    buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let result = match device.poll(wgpu::PollType::Wait) {
        Err(e) => Err(format!("poll: {e}")),
        Ok(_) => match rx.recv() {
            Ok(Ok(())) => {
                let data = bytemuck::cast_slice::<u8, f32>(&buf.slice(..).get_mapped_range()).to_vec();
                buf.unmap();
                Ok(Depth { width: w, height: h, data, cm: Vec::new() })
            }
            Ok(Err(e)) => Err(format!("map: {e}")),
            Err(e) => Err(format!("map: {e}")),
        },
    };
    RESULTS.lock().unwrap().push((gen, result));
}

pub struct OrthoHeightsPlugin;

impl Plugin for OrthoHeightsPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<HeightsRequest>()
            .add_plugins(ExtractResourcePlugin::<HeightsRequest>::default());
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else { return };
        render_app
            .init_resource::<HeightsState>()
            .add_systems(RenderStartup, init_pipelines)
            .add_systems(Render, read_back.in_set(RenderSystems::Cleanup))
            .add_render_graph_node::<ViewNodeRunner<HeightsNode>>(Core3d, HeightsLabel)
            .add_render_graph_edges(
                Core3d,
                (Node3d::MainTransparentPass, HeightsLabel, Node3d::EndMainPass),
            );
    }
}
