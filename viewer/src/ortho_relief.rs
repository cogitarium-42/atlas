//! Relief shading for ortho captures, opt-in with `EFT_ORTHO_RELIEF="contact,edge[,radius]"`.
//!
//! Top-down, the rig lights almost every visible surface alike, so a wall cut at the view's height
//! and the floor beside it, or a platform and the ground below it, differ only by albedo. This
//! pass reads the main pass's depth after the cut field has discarded what the view hides, and
//! darkens the linear scene before the grade:
//!
//! - contact: by the share of a disc of `radius` metres whose ground rises above the pixel, each
//!   rise weighted up to [`FULL_RISE_M`], so walls and tall blocks shade their foot more than
//!   furniture does;
//! - edge: on the upper lip of a drop of [`EDGE_START_M`] to [`EDGE_FULL_M`], so wall sections and
//!   ledges get an outline and an open doorway, which has no drop, does not.
//!
//! Heights and distances are metres from depth under the orthographic camera, so the result does
//! not depend on the tile; the edge looks 0.06 m aside, but never less than one pixel, so below
//! about 17 px/m edges widen. The neighbourhood must stay inside Periscope's overscan (2 m) for
//! adjoining chunks to agree; `radius` is capped below it.

use bevy::core_pipeline::core_3d::graph::{Core3d, Node3d};
use bevy::ecs::query::QueryItem;
use bevy::prelude::*;
use bevy::render::{
    render_graph::{
        NodeRunError, RenderGraphContext, RenderGraphExt, RenderLabel, ViewNode, ViewNodeRunner,
    },
    render_resource::{
        binding_types::{
            texture_2d, texture_depth_2d, texture_depth_2d_multisampled, uniform_buffer_sized,
        },
        BindGroupEntries, BindGroupLayout, BindGroupLayoutEntries, BufferInitDescriptor,
        BufferUsages, CachedRenderPipelineId, ColorTargetState, ColorWrites, FragmentState, LoadOp,
        MultisampleState, Operations, PipelineCache, PrimitiveState, RenderPassColorAttachment,
        RenderPassDescriptor, RenderPipelineDescriptor, ShaderStages, StoreOp, TextureSampleType,
        VertexState,
    },
    renderer::{RenderContext, RenderDevice},
    view::{ExtractedView, ViewDepthTexture, ViewTarget},
    RenderApp, RenderStartup,
};
use bytemuck::{Pod, Zeroable};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Set once a frame has been shaded. Captures wait for it, as they wait for the draw pipelines:
/// a frame rendered while this pipeline compiles is silently left unshaded.
static READY: AtomicBool = AtomicBool::new(false);
static WAIT_START: OnceLock<Instant> = OnceLock::new();
/// Far longer than the pipeline takes to compile during a pack load. A missing or broken shader,
/// or a view the pass cannot shade, never gets ready, and the capture fails instead of hanging.
const READY_TIMEOUT: Duration = Duration::from_secs(60);

/// Whether a capture may start: `Ok(true)` when relief is off or has shaded a frame, `Ok(false)`
/// while waiting, called once the rest of the scene is ready.
pub fn ready() -> Result<bool, String> {
    if relief().is_none() || READY.load(Ordering::Relaxed) {
        return Ok(true);
    }
    if WAIT_START.get_or_init(Instant::now).elapsed() < READY_TIMEOUT {
        return Ok(false);
    }
    Err(format!(
        "relief shaded no frame in {} s: shaders/ortho_relief.wgsl missing or failing to compile, \
         or the capture view is not HDR",
        READY_TIMEOUT.as_secs()
    ))
}

/// A drop shorter than this draws no edge; a step or a kerb stays plain.
const EDGE_START_M: f32 = 0.3;
/// A drop this tall draws the full edge. Furniture (about 0.8 m) gets a fraction of it.
const EDGE_FULL_M: f32 = 1.8;
/// A neighbour this much higher occludes fully; a storey-height wall does, a table does not.
const FULL_RISE_M: f32 = 2.0;
const DEFAULT_RADIUS_M: f32 = 0.8;
const MAX_RADIUS_M: f32 = 1.5;

/// Strengths and radius from `EFT_ORTHO_RELIEF`, or `None`: the pass is then not added at all.
#[derive(Clone, Copy, Debug)]
pub struct Relief {
    pub contact: f32,
    pub edge: f32,
    pub radius_m: f32,
}

pub fn relief() -> Option<Relief> {
    static RELIEF: OnceLock<Option<Relief>> = OnceLock::new();
    *RELIEF.get_or_init(|| {
        let raw = std::env::var("EFT_ORTHO_RELIEF").ok()?;
        let v: Vec<f32> =
            raw.split(',').map(|x| x.trim().parse::<f32>()).collect::<Result<_, _>>().unwrap_or_default();
        let ok = (v.len() == 2 || v.len() == 3)
            && v[..2].iter().all(|x| (0.0..=1.0).contains(x))
            && v.get(2).is_none_or(|r| (0.05..=MAX_RADIUS_M).contains(r));
        if !ok {
            error!(
                "EFT_ORTHO_RELIEF='{raw}': want \"contact,edge[,radius]\", strengths in 0..=1, \
                 radius in 0.05..={MAX_RADIUS_M} m; relief off"
            );
            return None;
        }
        let r = Relief { contact: v[0], edge: v[1], radius_m: v.get(2).copied().unwrap_or(DEFAULT_RADIUS_M) };
        info!("ortho relief: {r:?}");
        Some(r)
    })
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReliefGpu {
    a: [f32; 4],
    b: [f32; 4],
}

#[derive(Resource)]
struct ReliefPipelines {
    single: (BindGroupLayout, CachedRenderPipelineId),
    multi: (BindGroupLayout, CachedRenderPipelineId),
}

fn init_pipelines(
    mut commands: Commands,
    device: Res<RenderDevice>,
    cache: Res<PipelineCache>,
    asset_server: Res<AssetServer>,
) {
    let shader = asset_server.load("shaders/ortho_relief.wgsl");
    let make = |multisampled: bool| {
        let depth = if multisampled { texture_depth_2d_multisampled() } else { texture_depth_2d() };
        let layout = device.create_bind_group_layout(
            "eft_ortho_relief_layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::FRAGMENT,
                (
                    texture_2d(TextureSampleType::Float { filterable: true }),
                    depth,
                    uniform_buffer_sized(false, None),
                ),
            ),
        );
        let defs = if multisampled { vec!["MULTISAMPLED".into()] } else { vec![] };
        let id = cache.queue_render_pipeline(RenderPipelineDescriptor {
            label: Some("eft_ortho_relief".into()),
            layout: vec![layout.clone()],
            push_constant_ranges: vec![],
            vertex: VertexState {
                shader: shader.clone(),
                shader_defs: defs.clone(),
                entry_point: Some("vs_fullscreen".into()),
                buffers: vec![],
            },
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            fragment: Some(FragmentState {
                shader: shader.clone(),
                shader_defs: defs,
                entry_point: Some("fs_relief".into()),
                targets: vec![Some(ColorTargetState {
                    format: ViewTarget::TEXTURE_FORMAT_HDR,
                    blend: None,
                    write_mask: ColorWrites::ALL,
                })],
            }),
            zero_initialize_workgroup_memory: false,
        });
        (layout, id)
    };
    let single = make(false);
    let multi = make(true);
    commands.insert_resource(ReliefPipelines { single, multi });
}

#[derive(RenderLabel, Debug, Clone, Hash, PartialEq, Eq)]
struct ReliefLabel;

#[derive(Default)]
struct ReliefNode;

impl ViewNode for ReliefNode {
    type ViewQuery = (&'static ViewTarget, &'static ViewDepthTexture, &'static ExtractedView);

    fn run<'w>(
        &self,
        graph: &mut RenderGraphContext,
        render_context: &mut RenderContext<'w>,
        (target, depth, view): QueryItem<'w, '_, Self::ViewQuery>,
        world: &'w World,
    ) -> Result<(), NodeRunError> {
        if world.get::<crate::render::CullCamera>(graph.view_entity()).is_none() {
            return Ok(());
        }
        let (Some(r), Some(pipes)) = (relief(), world.get_resource::<ReliefPipelines>()) else {
            return Ok(());
        };
        if target.main_texture_format() != ViewTarget::TEXTURE_FORMAT_HDR {
            return Ok(());
        }
        let tex = &depth.texture;
        let (layout, id) = if tex.sample_count() > 1 { &pipes.multi } else { &pipes.single };
        let Some(pipeline) = world.resource::<PipelineCache>().get_render_pipeline(*id) else {
            return Ok(());
        };
        READY.store(true, Ordering::Relaxed);
        let m = view.clip_from_view;
        let per_metre = m.z_axis.z.abs();
        let metres_per_px = 2.0 / m.x_axis.x.abs() / view.viewport.z.max(1) as f32;
        let params = ReliefGpu {
            a: [per_metre, metres_per_px, r.radius_m / metres_per_px, r.contact],
            b: [r.edge, EDGE_START_M, EDGE_FULL_M, FULL_RISE_M],
        };
        let device = render_context.render_device().clone();
        let uniform = device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("eft_ortho_relief_params"),
            contents: bytemuck::bytes_of(&params),
            usage: BufferUsages::UNIFORM,
        });
        let post = target.post_process_write();
        let bind = device.create_bind_group(
            "eft_ortho_relief_bg",
            layout,
            &BindGroupEntries::sequential((post.source, depth.view(), uniform.as_entire_binding())),
        );
        let mut pass = render_context.command_encoder().begin_render_pass(&RenderPassDescriptor {
            label: Some("eft_ortho_relief"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: post.destination,
                depth_slice: None,
                resolve_target: None,
                ops: Operations { load: LoadOp::Clear(Default::default()), store: StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.draw(0..3, 0..1);
        Ok(())
    }
}

pub struct OrthoReliefPlugin;

impl Plugin for OrthoReliefPlugin {
    fn build(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else { return };
        render_app
            .add_systems(RenderStartup, init_pipelines)
            .add_render_graph_node::<ViewNodeRunner<ReliefNode>>(Core3d, ReliefLabel)
            .add_render_graph_edges(Core3d, (Node3d::EndMainPass, ReliefLabel, Node3d::Bloom));
    }
}
