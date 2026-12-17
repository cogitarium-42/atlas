// Ortho capture relief (viewer/src/ortho_relief.rs): darkens the linear scene where the depth
// says geometry rises beside a pixel (contact) and on the upper lip of a drop (edge). Heights come
// from the main pass's reverse-z depth under the straight-down orthographic camera, so every
// distance and height here is in metres and the result does not depend on the tile.

struct FsIn {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

struct Relief {
    // x = depth units per metre of height, y = metres per pixel, z = contact radius in pixels,
    // w = contact strength.
    a: vec4<f32>,
    // x = edge strength, y/z = drop (m) where the edge starts / is full, w = height (m) at which
    // a neighbour occludes fully.
    b: vec4<f32>,
};

@group(0) @binding(0) var scene: texture_2d<f32>;
#ifdef MULTISAMPLED
@group(0) @binding(1) var depth: texture_depth_multisampled_2d;
#else
@group(0) @binding(1) var depth: texture_depth_2d;
#endif
@group(0) @binding(2) var<uniform> p: Relief;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FsIn {
    var out: FsIn;
    let uv = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
    out.uv = uv;
    out.clip = vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.0, 1.0);
    return out;
}

// Nearest sample, as the heights readback takes it; 0 is nothing drawn.
fn depth_at(q: vec2<i32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(depth));
    let c = clamp(q, vec2<i32>(0), dims - 1);
#ifdef MULTISAMPLED
    var d = 0.0;
    for (var s = 0u; s < textureNumSamples(depth); s++) {
        d = max(d, textureLoad(depth, c, i32(s)));
    }
    return d;
#else
    return textureLoad(depth, c, 0);
#endif
}

@fragment
fn fs_relief(in: FsIn) -> @location(0) vec4<f32> {
    let q = vec2<i32>(in.clip.xy);
    let colour = textureLoad(scene, q, 0);
    let d0 = depth_at(q);
    if (d0 <= 0.0) {
        return colour;
    }
    let per_metre = p.a.x;

    // Contact, half each: the share of a disc whose ground rises above this pixel, and the
    // strongest rise nearby fading with distance, so a thin wall, which fills little of the disc,
    // still shades its foot. Rises are weighted by height so a wall occludes more than a chair.
    var occluded = 0.0;
    var total = 0.0;
    var halo = 0.0;
    let radius = p.a.z;
    for (var ring = 1u; ring <= 6u; ring++) {
        let r = radius * f32(ring) / 6.0;
        let near = 1.0 - r / (radius + 1.0);
        for (var k = 0u; k < 16u; k++) {
            // Rings offset by half a step so their samples interleave.
            let angle = (f32(k) + 0.5 * f32(ring & 1u)) * 0.39269908;
            let o = vec2<i32>(round(vec2<f32>(cos(angle), sin(angle)) * r));
            let d = depth_at(q + o);
            var w = 0.0;
            if (d > 0.0) {
                w = smoothstep(0.3, p.b.w, (d - d0) / per_metre);
            }
            occluded += w * near;
            total += near;
            halo = max(halo, w * near);
        }
    }
    let contact = p.a.w * (0.5 * halo + 0.5 * occluded / max(total, 1e-6));

    // Edge: the largest drop to a drawn neighbour 0.06 m (at least a pixel) away. Drops into nothing are
    // left alone, since a layer's empty area is the cut field's choice, not a ledge.
    var drop = 0.0;
    var rise = 0.0;
    let reach = max(1.0, 0.06 / p.a.y);
    for (var k = 0u; k < 8u; k++) {
        let o = vec2<i32>(round(vec2<f32>(cos(f32(k) * 0.78539816), sin(f32(k) * 0.78539816)) * reach));
        let d = depth_at(q + o);
        if (d > 0.0) {
            drop = max(drop, (d0 - d) / per_metre);
            rise = max(rise, (d - d0) / per_metre);
        }
    }
    let edge = p.b.x * smoothstep(p.b.y, p.b.z, drop);

    // A pixel with both a rise and a drop beside it is rough, such as a tree crown or rubble, not
    // a wall's foot (rises only) or its lip (drops only); its bumps are no structure to show.
    let smooth_surface = 1.0 - smoothstep(0.15, 0.4, min(drop, rise));
    let factor = 1.0 - (1.0 - (1.0 - contact) * (1.0 - edge)) * smooth_surface;
    return vec4<f32>(colour.rgb * factor, colour.a);
}
