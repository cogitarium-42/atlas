//! Readback of batch tiles: the frame's colour and, for a job with a `heights` path, the depth of
//! each pixel's topmost opaque surface, copied into one buffer once the frame is submitted. The
//! buffer maps while later tiles render, so tiles overlap; `arrived` hands them over in order.
//!
//! The GPU-driven draw is a `Transparent3d` phase item, so it renders into the view's
//! `ViewDepthTexture`: the opaque pass clears it to 0 (reverse-z far), the main pass writes it
//! after the cut-field discard, and nothing later in the graph touches it. Translucent passes
//! (water, decal colour) do not write depth, so a height under water is the floor beneath it.
//!
//! The view is multisampled (Bevy's default `Msaa`), so its depth cannot be copied to a buffer; a
//! compute pass resolves it to one f32 per pixel, taking the nearest sample.

use bevy::prelude::*;
use bevy::render::{
    extract_resource::{ExtractResource, ExtractResourcePlugin},
    render_asset::RenderAssets,
    render_resource::{
        binding_types::{storage_buffer_sized, texture_depth_2d, texture_depth_2d_multisampled},
        BindGroupEntries, BindGroupLayout, BindGroupLayoutEntries, Buffer, BufferDescriptor,
        BufferUsages, CachedComputePipelineId, CommandEncoderDescriptor, ComputePassDescriptor,
        ComputePipelineDescriptor, PipelineCache, ShaderStages,
    },
    renderer::{RenderDevice, RenderQueue},
    texture::GpuImage,
    view::ViewDepthTexture,
    Render, RenderApp, RenderStartup, RenderSystems,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

/// Main world -> render world: read back the frame this is extracted with, as tile `gen`.
/// Generations only grow; 0 asks for nothing.
#[derive(Resource, Clone, Default)]
pub struct ReadbackRequest {
    pub gen: u64,
    pub heights: bool,
    /// The camera's target, `Rgba8UnormSrgb`.
    pub image: Handle<Image>,
}

impl ExtractResource for ReadbackRequest {
    type Source = ReadbackRequest;
    fn extract_resource(s: &Self) -> Self {
        s.clone()
    }
}

/// A tile's pixels in a mapped buffer: colour rows of `stride` bytes, then the depths.
pub struct Tile {
    pub width: u32,
    pub height: u32,
    stride: u32,
    heights: bool,
    buffer: Buffer,
}

impl Tile {
    /// Give `f` the RGBA8 rows, each padded to the stride in bytes passed with them, and the raw
    /// reverse-z depths, row-major.
    pub fn read<R>(self, f: impl FnOnce(&[u8], usize, Option<&[f32]>) -> R) -> R {
        let result = {
            let view = self.buffer.slice(..).get_mapped_range();
            let (colour, depth) = view.split_at(self.stride as usize * self.height as usize);
            let depth = self.heights.then(|| {
                bytemuck::cast_slice(&depth[..self.width as usize * self.height as usize * 4])
            });
            f(colour, self.stride as usize, depth)
        };
        self.buffer.unmap();
        FREE.lock().unwrap().push(self.buffer);
        result
    }
}

static ARRIVED: Mutex<Vec<Result<Tile, String>>> = Mutex::new(Vec::new());
static FREE: Mutex<Vec<Buffer>> = Mutex::new(Vec::new());

/// The pipelines a readback needs have compiled.
pub static READY: AtomicBool = AtomicBool::new(false);

/// The tiles that arrived since the last call, in the order they were asked for.
pub fn arrived() -> Vec<Result<Tile, String>> {
    std::mem::take(&mut ARRIVED.lock().unwrap())
}

#[derive(Resource)]
struct HeightsPipelines {
    single: (BindGroupLayout, CachedComputePipelineId),
    multi: (BindGroupLayout, CachedComputePipelineId),
}

#[derive(Resource, Default)]
struct ReadbackState {
    done_gen: u64,
    depths: Option<Buffer>,
}

fn init_pipelines(
    mut commands: Commands,
    device: Res<RenderDevice>,
    cache: Res<PipelineCache>,
    asset_server: Res<AssetServer>,
) {
    let shader = asset_server.load("shaders/ortho_heights.wgsl");
    let make = |multisampled: bool| {
        let depth = if multisampled { texture_depth_2d_multisampled() } else { texture_depth_2d() };
        let layout = device.create_bind_group_layout(
            "eft_ortho_heights_layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (depth, storage_buffer_sized(false, None)),
            ),
        );
        let id = cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some("eft_ortho_heights".into()),
            layout: vec![layout.clone()],
            push_constant_ranges: vec![],
            shader: shader.clone(),
            shader_defs: if multisampled { vec!["MULTISAMPLED".into()] } else { vec![] },
            entry_point: Some("cs_resolve".into()),
            zero_initialize_workgroup_memory: false,
        });
        (layout, id)
    };
    let single = make(false);
    let multi = make(true);
    commands.insert_resource(HeightsPipelines { single, multi });
}

/// After the frame's submit: copy what it drew and map the copy.
#[allow(clippy::too_many_arguments)]
fn read_back(
    request: Option<Res<ReadbackRequest>>,
    mut state: ResMut<ReadbackState>,
    pipelines: Res<HeightsPipelines>,
    cache: Res<PipelineCache>,
    images: Res<RenderAssets<GpuImage>>,
    depths: Query<&ViewDepthTexture, With<crate::render::CullCamera>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    let compiled = |id| cache.get_compute_pipeline(id);
    READY.store(
        compiled(pipelines.single.1).is_some() && compiled(pipelines.multi.1).is_some(),
        Ordering::Relaxed,
    );
    let Some(request) = request else { return };
    if request.gen <= state.done_gen {
        return;
    }
    // The camera moves on with the next frame, so a tile that cannot be copied now is lost.
    state.done_gen = request.gen;
    let lost = |what: &str| ARRIVED.lock().unwrap().push(Err(what.into()));
    let Some(image) = images.get(&request.image) else { return lost("no render target") };
    let (width, height) = (image.size.width, image.size.height);
    let stride = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let colour_bytes = stride as u64 * height as u64;
    let depth_bytes = if request.heights { width as u64 * height as u64 * 4 } else { 0 };
    let size = colour_bytes + depth_bytes;

    let mut encoder =
        device.create_command_encoder(&CommandEncoderDescriptor { label: Some("eft_ortho_readback") });
    let free = {
        let mut free = FREE.lock().unwrap();
        free.iter().position(|b| b.size() == size).map(|i| free.swap_remove(i))
    };
    let buffer = free.unwrap_or_else(|| {
        device.create_buffer(&BufferDescriptor {
            label: Some("eft_ortho_readback"),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    encoder.copy_texture_to_buffer(
        image.texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(stride),
                rows_per_image: None,
            },
        },
        image.size,
    );
    if request.heights {
        let Ok(depth) = depths.single() else { return lost("no depth") };
        let texture = &depth.texture;
        if (texture.width(), texture.height()) != (width, height) {
            return lost("depth and colour differ in size");
        }
        let (layout, id) =
            if texture.sample_count() > 1 { &pipelines.multi } else { &pipelines.single };
        let Some(pipeline) = compiled(*id) else { return lost("heights pipeline not compiled") };
        if state.depths.as_ref().is_none_or(|b| b.size() != depth_bytes) {
            state.depths = Some(device.create_buffer(&BufferDescriptor {
                label: Some("eft_ortho_heights"),
                size: depth_bytes,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }));
        }
        let resolved = state.depths.as_ref().unwrap();
        let bind = device.create_bind_group(
            "eft_ortho_heights_bg",
            layout,
            &BindGroupEntries::sequential((depth.view(), resolved.as_entire_binding())),
        );
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("eft_ortho_heights"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(resolved, 0, &buffer, colour_bytes, depth_bytes);
    }
    queue.submit([encoder.finish()]);

    let tile = Tile { width, height, stride, heights: request.heights, buffer: buffer.clone() };
    // Runs in a later frame's device poll.
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |mapped| {
        ARRIVED.lock().unwrap().push(mapped.map(|_| tile).map_err(|e| format!("map: {e}")));
    });
}

pub struct OrthoReadbackPlugin;

impl Plugin for OrthoReadbackPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ReadbackRequest>()
            .add_plugins(ExtractResourcePlugin::<ReadbackRequest>::default());
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else { return };
        render_app
            .init_resource::<ReadbackState>()
            .add_systems(RenderStartup, init_pipelines)
            .add_systems(Render, read_back.in_set(RenderSystems::Cleanup));
    }
}
