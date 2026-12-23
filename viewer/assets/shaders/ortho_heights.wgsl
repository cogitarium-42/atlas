// Ortho capture height readback (viewer/src/ortho_heights.rs): the main pass's depth, one f32 per
// pixel, row-major. Reverse-z, so the MAXIMUM over MSAA samples is the nearest surface, which
// under the straight-down camera is the topmost one. 0 means nothing was drawn.

#ifdef MULTISAMPLED
@group(0) @binding(0) var depth: texture_depth_multisampled_2d;
#else
@group(0) @binding(0) var depth: texture_depth_2d;
#endif
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
#ifdef PACK16
struct Clip { eye: f32, near: f32, far: f32, pad: f32 }
@group(0) @binding(2) var<uniform> clip: Clip;

fn nearest(p: vec2<i32>) -> f32 {
#ifdef MULTISAMPLED
    var d = 0.0;
    for (var s = 0u; s < textureNumSamples(depth); s++) {
        d = max(d, textureLoad(depth, p, i32(s)));
    }
    return d;
#else
    return textureLoad(depth, p, 0);
#endif
}

fn centimetres(p: vec2<i32>) -> u32 {
    let z = nearest(p);
    if (z <= 0.0) {
        return 0u;
    }
    let y = clip.eye - (clip.far - z * (clip.far - clip.near));
    return u32(clamp(floor((y + 200.0) * 100.0 + 0.5), 1.0, 65535.0));
}

@compute @workgroup_size(8, 8)
fn cs_pack16(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(depth);
    if (gid.x * 2u >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(i32(gid.x) * 2, i32(gid.y));
    out[gid.y * (dims.x / 2u) + gid.x] = bitcast<f32>(centimetres(p) | (centimetres(p + vec2<i32>(1, 0)) << 16u));
}
#endif

@compute @workgroup_size(8, 8)
fn cs_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(depth);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = vec2<i32>(gid.xy);
#ifdef MULTISAMPLED
    var d = 0.0;
    for (var s = 0u; s < textureNumSamples(depth); s++) {
        d = max(d, textureLoad(depth, p, i32(s)));
    }
#else
    let d = textureLoad(depth, p, 0);
#endif
    out[gid.y * dims.x + gid.x] = d;
}
