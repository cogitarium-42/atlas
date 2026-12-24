// Ortho capture height readback (viewer/src/ortho_readback.rs): the main pass's depth, one f32 per
// pixel, row-major. Reverse-z, so the MAXIMUM over MSAA samples is the nearest surface, which
// under the straight-down camera is the topmost one. 0 means nothing was drawn.

#ifdef MULTISAMPLED
@group(0) @binding(0) var depth: texture_depth_multisampled_2d;
#else
@group(0) @binding(0) var depth: texture_depth_2d;
#endif
@group(0) @binding(1) var<storage, read_write> out: array<f32>;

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
