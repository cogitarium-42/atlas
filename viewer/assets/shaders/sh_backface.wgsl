// sh_backface — wgpu-compute port of sh_bake.rs::backface_ratio's ray loop, one thread per POINT:
// cast every `stride`-th of `n_dir` Fibonacci directions to its NEAREST hit and count hits and
// backfaces. The host turns the counts into probe validity or a virtual-offset choice. Same chunked
// BVH bindings and nearest-hit walk as sh_bounce.wgsl.

struct Node { min: vec3<f32>, start: u32, max: vec3<f32>, count: u32 };
struct Tri  { a: vec3<f32>, mat: u32, b: vec3<f32>, p1: u32, c: vec3<f32>, p2: u32 };

struct Params {
    dims: vec4<u32>,   // x=n_points y=n_dir z=stride w=n_node
    fconst: vec4<f32>, // x=golden_angle y,z,w=unused
    chunk: vec4<u32>,  // x=tris_per_chunk y=nodes_per_chunk z=point batch offset w=unused
};

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> tris0: array<Tri>;
@group(0) @binding(2) var<storage, read> tris1: array<Tri>;
@group(0) @binding(3) var<storage, read> tris2: array<Tri>;
@group(0) @binding(4) var<storage, read> nodes0: array<Node>;
@group(0) @binding(5) var<storage, read> nodes1: array<Node>;
@group(0) @binding(6) var<storage, read> nodes2: array<Node>;
@group(0) @binding(7) var<storage, read> points: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> out_counts: array<u32>; // 2 per point: hits, backfaces

const RAY_EPS: f32 = 0.02;
const NO_LIMIT: f32 = 3.0e38;

fn tri_at(i: u32) -> Tri {
    let c = i / P.chunk.x; let li = i % P.chunk.x;
    if (c == 0u) { return tris0[li]; }
    if (c == 1u) { return tris1[li]; }
    return tris2[li];
}
fn node_at(i: u32) -> Node {
    let c = i / P.chunk.y; let li = i % P.chunk.y;
    if (c == 0u) { return nodes0[li]; }
    if (c == 1u) { return nodes1[li]; }
    return nodes2[li];
}

fn ray_tri_t(o: vec3<f32>, d: vec3<f32>, t: Tri, t_max: f32) -> f32 {
    let e1 = t.b.xyz - t.a.xyz;
    let e2 = t.c.xyz - t.a.xyz;
    let p = cross(d, e2);
    let det = dot(e1, p);
    if (abs(det) < 1.0e-8) { return -1.0; }
    let inv = 1.0 / det;
    let tv = o - t.a.xyz;
    let u = dot(tv, p) * inv;
    if (u < 0.0 || u > 1.0) { return -1.0; }
    let q = cross(tv, e1);
    let v = dot(d, q) * inv;
    if (v < 0.0 || u + v > 1.0) { return -1.0; }
    let tt = dot(e2, q) * inv;
    if (tt > RAY_EPS && tt < t_max) { return tt; }
    return -1.0;
}

// Nearest-hit face index, 0xffffffff on a miss.
fn nearest_face(o: vec3<f32>, d: vec3<f32>) -> u32 {
    var best_t = NO_LIMIT;
    var best_face = 0xffffffffu;
    if (P.dims.w == 0u) { return best_face; }
    let inv_d = 1.0 / d;
    var stack: array<u32, 64>;
    var sp = 1u;
    stack[0] = 0u;
    loop {
        if (sp == 0u) { break; }
        sp = sp - 1u;
        let node = node_at(stack[sp]);
        let t0 = (node.min - o) * inv_d;
        let t1 = (node.max - o) * inv_d;
        let enter = max(max(max(min(t0.x, t1.x), min(t0.y, t1.y)), min(t0.z, t1.z)), RAY_EPS);
        let exit = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), max(t0.z, t1.z));
        if (enter > exit || enter > best_t) { continue; }
        let count = node.count;
        let start = node.start;
        if (count > 0u) {
            for (var i = 0u; i < count; i = i + 1u) {
                let tt = ray_tri_t(o, d, tri_at(start + i), best_t);
                if (tt > 0.0 && tt < best_t) { best_t = tt; best_face = start + i; }
            }
        } else {
            let na = node_at(start);
            let nb = node_at(start + 1u);
            let pa = min((na.min - o) * inv_d, (na.max - o) * inv_d);
            let pb = min((nb.min - o) * inv_d, (nb.max - o) * inv_d);
            let ea = max(max(pa.x, pa.y), pa.z);
            let eb = max(max(pb.x, pb.y), pb.z);
            if (ea <= eb) {
                if (sp < 63u) { stack[sp] = start + 1u; sp = sp + 1u; }
                if (sp < 63u) { stack[sp] = start;      sp = sp + 1u; }
            } else {
                if (sp < 63u) { stack[sp] = start;      sp = sp + 1u; }
                if (sp < 63u) { stack[sp] = start + 1u; sp = sp + 1u; }
            }
        }
    }
    return best_face;
}

fn fib_dir(i: u32, n: u32, ga: f32) -> vec3<f32> {
    let z = 1.0 - (2.0 * f32(i) + 1.0) / f32(n);
    let r = sqrt(max(1.0 - z * z, 0.0));
    let phi = ga * f32(i);
    return vec3<f32>(r * cos(phi), z, r * sin(phi));
}

@compute @workgroup_size(64)
fn cs_backface(@builtin(global_invocation_id) gid: vec3<u32>) {
    let pi = P.chunk.z + gid.x;
    if (pi >= P.dims.x) { return; }
    let o = points[pi].xyz;
    let n_dir = P.dims.y;
    let stride = P.dims.z;
    var hit = 0u;
    var back = 0u;
    for (var i = 0u; i < n_dir; i = i + stride) {
        let d = fib_dir(i, n_dir, P.fconst.x);
        let f = nearest_face(o, d);
        if (f == 0xffffffffu) { continue; }
        hit = hit + 1u;
        let t = tri_at(f);
        if (dot(cross(t.b.xyz - t.a.xyz, t.c.xyz - t.a.xyz), d) > 0.0) { back = back + 1u; }
    }
    out_counts[pi * 2u] = hit;
    out_counts[pi * 2u + 1u] = back;
}
