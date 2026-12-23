//! project-decals — clip receiving geometry against StaticDeferredDecal projection boxes.
//!
//! `atlas project-decals <dataset> --job <job.npz> --names <names.json> --output <result.json>`
//!
//! Called by `extraction/intel/decal_project.py`. Per decal it writes `meshes/decal_bake_<i>__gen.obj`
//! and `.vcol.npy` beside it. COLOR_0 carries what the game's decal shader works from per pixel, for
//! `gpu_draw.wgsl` to do the same: rgb = position in the projector's box (0..1 per axis), a = the
//! receiver normal along the projection axis, mapped from -1..1 to 0..1.
//!
//! Job arrays (`np.savez`): `inst_mesh` i64[N] index into names, `inst_m` f64[N,16] raw instance
//! matrices, `dec_m` f64[D,16], `dec_clip` f64[D] (the normal clip). Result: `{"results": [...]}`,
//! per decal null (unusable box), "empty" or `[faces, area kept, area painted]`.

use crate::npz;
use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

const USAGE: &str =
    "usage: atlas project-decals <dataset> --job <job.npz> --names <names.json> --output <result.json>";

const SURFACE_OFFSET_M: f64 = 0.012;
const MAX_BOX_M: f64 = 200.0;
/// Past this many triangles, a decal keeps only receivers it paints at `MIN_AREA_PER_TRI` (m²) or
/// more: floors and walls stay, small dense props in its box go. A receiver painted over
/// `LARGE_PIECE_M2` may be denser, since leaving it out would show as an edge in the paint.
const TRI_BUDGET: usize = 1500;
const MIN_AREA_PER_TRI: f64 = 0.01;
const LARGE_PIECE_M2: f64 = 5.0;
const LARGE_PIECE_MIN_AREA_PER_TRI: f64 = 0.002;
const WORLD_CACHE_VERTS: usize = 50000;
const MSH_MAGIC: &[u8; 8] = b"EMSH1\x00\x00\x00";

type V3 = [f64; 3];

/// `np.dot` of two 3-vectors.
#[inline]
fn dot(a: V3, b: V3) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

/// `np.einsum` summing products over a length-3 axis.
#[inline]
fn ein(a: V3, b: V3) -> f64 {
    (a[0] * b[0] + a[2] * b[2]) + a[1] * b[1]
}

/// One row of `(n, 3) @ (3,)` for n >= 2 (OpenBLAS gemv); n == 1 goes through `dot`.
#[inline]
fn gemv(a: V3, b: V3) -> f64 {
    a[2].mul_add(b[2], a[0].mul_add(b[0], a[1] * b[1]))
}

/// One element of `(n, 3) @ (3, 3)` for n >= 2 (OpenBLAS gemm); n == 1 takes `gemv`'s order.
#[inline]
fn gemm(a: V3, b: V3) -> f64 {
    a[2].mul_add(b[2], a[1].mul_add(b[1], a[0] * b[0]))
}

/// `np.linalg.norm` of a 3-vector, and of each row with `axis=1`.
#[inline]
fn norm(a: V3) -> f64 {
    dot(a, a).sqrt()
}

/// `np.cross`.
#[inline]
fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn absv(a: V3) -> V3 {
    [a[0].abs(), a[1].abs(), a[2].abs()]
}

/// numpy's min and max propagate NaN.
#[inline]
fn nmin(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if b < a {
        b
    } else {
        a
    }
}

#[inline]
fn nmax(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if b > a {
        b
    } else {
        a
    }
}

type M3 = [V3; 3];

/// `(A @ B)` for 3x3 matrices, row-major.
fn matmul(a: &M3, b: &M3) -> M3 {
    let mut out = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            out[i][j] = gemm(a[i], [b[0][j], b[1][j], b[2][j]]);
        }
    }
    out
}

const G3: M3 = [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// `G3 @ M @ G3` and `G3 @ t` from a raw 4x4 Unity matrix.
fn conjugate(m: &[f64]) -> (M3, V3) {
    let raw = [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]];
    let m3 = matmul(&matmul(&G3, &raw), &G3);
    let t = [m[3], m[7], m[11]];
    (m3, [gemv(G3[0], t), gemv(G3[1], t), gemv(G3[2], t)])
}

/// PERF_DEC: median-split tree over boxes, answering which of them meet a box.
struct Tree {
    /// Bounds, then (first, count) of `order` for a leaf or (right child, 0).
    nodes: Vec<([f32; 6], u32, u32)>,
    order: Vec<u32>,
}

impl Tree {
    fn new(boxes: &[[f32; 6]]) -> Self {
        let mut t = Tree { nodes: Vec::new(), order: (0..boxes.len() as u32).collect() };
        if !boxes.is_empty() {
            t.split(boxes, 0, boxes.len());
        }
        t
    }
    fn split(&mut self, boxes: &[[f32; 6]], a: usize, b: usize) {
        let mut bb = [f32::INFINITY, f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
        for &i in &self.order[a..b] {
            for k in 0..3 {
                bb[k] = bb[k].min(boxes[i as usize][k]);
                bb[k + 3] = bb[k + 3].max(boxes[i as usize][k + 3]);
            }
        }
        let at = self.nodes.len();
        self.nodes.push((bb, a as u32, (b - a) as u32));
        if b - a <= 8 {
            return;
        }
        let axis = (0..3).max_by(|&i, &j| (bb[i + 3] - bb[i]).total_cmp(&(bb[j + 3] - bb[j]))).unwrap();
        let mid = (a + b) / 2;
        self.order[a..b].select_nth_unstable_by(mid - a, |&i, &j| {
            let c = |i: u32| boxes[i as usize][axis] + boxes[i as usize][axis + 3];
            c(i).total_cmp(&c(j))
        });
        self.split(boxes, a, mid);
        let right = self.nodes.len() as u32;
        self.split(boxes, mid, b);
        self.nodes[at].1 = right;
        self.nodes[at].2 = 0;
    }
    fn query(&self, boxes: &[[f32; 6]], q: &[f32; 6], out: &mut Vec<u32>) {
        let meets = |b: &[f32; 6]| (0..3).all(|k| b[k] <= q[k + 3] && b[k + 3] >= q[k]);
        let mut stack = if self.nodes.is_empty() { vec![] } else { vec![0u32] };
        while let Some(i) = stack.pop() {
            let (bb, first, n) = &self.nodes[i as usize];
            if !meets(bb) {
                continue;
            }
            if *n == 0 {
                stack.push(i + 1);
                stack.push(*first);
            } else {
                out.extend(self.order[*first as usize..(*first + *n) as usize].iter().filter(|&&j| meets(&boxes[j as usize])));
            }
        }
    }
}

/// PERF_DEC: thread seconds by phase: mesh load, near faces (tree), box test, normals, clip, output text.
static SPENT: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];
fn spent(k: usize, t: Instant) -> Instant {
    let n = Instant::now();
    SPENT[k].fetch_add((n - t).as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    n
}

fn probe() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PERF_DEC").is_some())
}

struct Mesh {
    verts: Vec<[f32; 3]>,
    faces: Vec<[u32; 3]>,
    normals: OnceLock<Vec<V3>>,
    tree: OnceLock<(Tree, Vec<[f32; 6]>)>,
}

impl Mesh {
    fn tree(&self) -> &(Tree, Vec<[f32; 6]>) {
        self.tree.get_or_init(|| {
            let boxes: Vec<[f32; 6]> = self.faces.iter().map(|f| {
                let v = f.map(|i| self.verts[i as usize]);
                std::array::from_fn(|k| {
                    let c = |i: usize| v[i][k % 3];
                    if k < 3 { c(0).min(c(1)).min(c(2)) } else { c(0).max(c(1)).max(c(2)) }
                })
            }).collect();
            (Tree::new(&boxes), boxes)
        })
    }

    /// Area-weighted vertex normals. The extractor keeps Unity's vertices, which are split at
    /// hard edges, so these follow the mesh's own smoothing.
    fn normals(&self) -> &[V3] {
        self.normals.get_or_init(|| {
            let mut out = vec![[0.0; 3]; self.verts.len()];
            let at = |i: u32| self.verts[i as usize].map(f64::from);
            for f in &self.faces {
                let n = cross(sub(at(f[1]), at(f[0])), sub(at(f[2]), at(f[0])));
                for &v in f {
                    out[v as usize] = add(out[v as usize], n);
                }
            }
            out
        })
    }
}

struct Receivers {
    mesh_dir: PathBuf,
    names: Vec<String>,
    meshes: Vec<OnceLock<Option<Arc<Mesh>>>>,
    mesh: Vec<usize>,
    m3: Vec<M3>,
    t: Vec<V3>,
    centers: Vec<V3>,
    radii: Vec<f64>,
    world: Vec<OnceLock<Arc<Vec<V3>>>>,
    tree: Option<(Tree, Vec<[f32; 6]>)>,
}

impl Receivers {
    fn mesh(&self, i: usize) -> Option<Arc<Mesh>> {
        self.meshes[i].get_or_init(|| load_mesh(&self.mesh_dir.join(&self.names[i]))).clone()
    }

    fn world(&self, r: usize, mesh: &Mesh) -> Arc<Vec<V3>> {
        let place = || Arc::new(place(&mesh.verts, &self.m3[r], self.t[r]));
        if mesh.verts.len() >= WORLD_CACHE_VERTS {
            self.world[r].get_or_init(place).clone()
        } else {
            place()
        }
    }
}

/// `V.astype(np.float64) @ M3.T + T`.
fn place(verts: &[[f32; 3]], m3: &M3, t: V3) -> Vec<V3> {
    let one = verts.len() == 1;
    verts
        .iter()
        .map(|v| {
            let v = [v[0] as f64, v[1] as f64, v[2] as f64];
            let f = |row: V3| if one { gemv(v, row) } else { gemm(v, row) };
            [f(m3[0]) + t[0], f(m3[1]) + t[1], f(m3[2]) + t[2]]
        })
        .collect()
}

fn mtime_ns_and_size(path: &Path) -> Option<(i64, i64)> {
    let md = std::fs::metadata(path).ok()?;
    let ns = md.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos();
    Some((ns as i64, md.len() as i64))
}

/// objio.load_obj: the `.msh` sidecar when its stamp matches the OBJ, else a parse of the OBJ,
/// stored as a sidecar for the assembler. None for a missing mesh or one without vertices or faces.
fn load_mesh(path: &Path) -> Option<Arc<Mesh>> {
    let stamp = mtime_ns_and_size(path)?;
    let msh = PathBuf::from(format!("{}.msh", path.display()));
    let mesh = match read_msh(&msh, stamp) {
        Some(m) => m,
        None => {
            let parsed = parse_obj(&std::fs::read(path).ok()?);
            write_msh(&msh, path, &parsed);
            Mesh {
                verts: parsed.verts,
                faces: parsed.faces.iter().map(|f| [f[0][0] as u32, f[1][0] as u32, f[2][0] as u32]).collect(),
                normals: OnceLock::new(),
                tree: OnceLock::new(),
            }
        }
    };
    if mesh.verts.is_empty() || mesh.faces.is_empty() {
        return None;
    }
    Some(Arc::new(mesh))
}

fn read_msh(path: &Path, stamp: (i64, i64)) -> Option<Mesh> {
    let buf = std::fs::read(path).ok()?;
    if buf.len() < 36 || &buf[..8] != MSH_MAGIC {
        return None;
    }
    let i64_at = |o: usize| i64::from_le_bytes(buf[o..o + 8].try_into().unwrap());
    let u32_at = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap()) as usize;
    if (i64_at(8), i64_at(16)) != stamp {
        return None;
    }
    let (nv, nt, nf) = (u32_at(24), u32_at(28), u32_at(32));
    let o1 = 36 + nv * 12;
    let o2 = o1 + nt * 8;
    let o3 = o2 + nf * 24;
    if buf.len() < o3 {
        return None;
    }
    let f32_at = |o: usize| f32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
    let verts = (0..nv).map(|i| {
        let o = 36 + i * 12;
        [f32_at(o), f32_at(o + 4), f32_at(o + 8)]
    });
    let faces = (0..nf).map(|i| {
        let o = o2 + i * 24;
        [u32_at(o) as u32, u32_at(o + 8) as u32, u32_at(o + 16) as u32]
    });
    Some(Mesh { verts: verts.collect(), faces: faces.collect(), normals: OnceLock::new(), tree: OnceLock::new() })
}

struct ParsedObj {
    verts: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    faces: Vec<[[i32; 2]; 3]>,
}

/// numpy converts a decimal string to float32 through float64.
fn parse_f32(tok: &str) -> f32 {
    tok.parse::<f64>().unwrap_or(f64::NAN) as f32
}

/// objio._load_obj_slow, which the fast parser matches value for value.
fn parse_obj(data: &[u8]) -> ParsedObj {
    let text = String::from_utf8_lossy(data);
    let mut out = ParsedObj { verts: Vec::new(), uvs: Vec::new(), faces: Vec::new() };
    for line in text.split(['\n', '\r']) {
        if let Some(rest) = line.strip_prefix("v ") {
            let t: Vec<&str> = rest.split_whitespace().take(3).collect();
            if t.len() == 3 {
                out.verts.push([parse_f32(t[0]), parse_f32(t[1]), parse_f32(t[2])]);
            }
        } else if let Some(rest) = line.strip_prefix("vt ") {
            let t: Vec<&str> = rest.split_whitespace().take(2).collect();
            if t.len() == 2 {
                out.uvs.push([parse_f32(t[0]), parse_f32(t[1])]);
            }
        } else if let Some(rest) = line.strip_prefix("f ") {
            let idx: Vec<[i32; 2]> = rest
                .split_whitespace()
                .map(|tok| {
                    let mut a = tok.split('/');
                    let v = a.next().and_then(|s| s.parse::<i32>().ok()).unwrap_or(0) - 1;
                    let uv = match a.next() {
                        Some(s) if !s.is_empty() => s.parse::<i32>().unwrap_or(0) - 1,
                        _ => -1,
                    };
                    [v, uv]
                })
                .collect();
            for k in 1..idx.len().saturating_sub(1) {
                out.faces.push([idx[0], idx[k], idx[k + 1]]);
            }
        }
    }
    out
}

/// objio._msh_store: header, then V, VT (one zero row when the OBJ has none) and F as raw blobs.
fn write_msh(msh: &Path, obj: &Path, p: &ParsedObj) {
    let Some((mt, sz)) = mtime_ns_and_size(obj) else { return };
    let zero_uv = [[0.0f32; 2]];
    let uvs: &[[f32; 2]] = if p.uvs.is_empty() { &zero_uv } else { &p.uvs };
    let mut b = Vec::with_capacity(36 + p.verts.len() * 12 + uvs.len() * 8 + p.faces.len() * 24);
    b.extend_from_slice(MSH_MAGIC);
    b.extend_from_slice(&mt.to_le_bytes());
    b.extend_from_slice(&sz.to_le_bytes());
    for n in [p.verts.len(), uvs.len(), p.faces.len()] {
        b.extend_from_slice(&(n as u32).to_le_bytes());
    }
    p.verts.iter().flatten().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
    uvs.iter().flatten().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
    p.faces.iter().flatten().flatten().for_each(|v| b.extend_from_slice(&v.to_le_bytes()));
    let tmp = PathBuf::from(format!("{}.{}.tmp", msh.display(), std::process::id()));
    if std::fs::write(&tmp, &b).is_err() || std::fs::rename(&tmp, msh).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// The OBJ's vertex bounds, parsed as float64.
fn local_bbox(path: &Path) -> Option<(V3, V3)> {
    let data = std::fs::read(path).ok()?;
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for line in data.split(|&c| c == b'\n') {
        let Some(rest) = line.strip_prefix(b"v ") else { continue };
        let rest = std::str::from_utf8(rest).ok()?;
        for (k, tok) in rest.split_ascii_whitespace().take(3).enumerate() {
            let v = tok.parse::<f64>().unwrap_or(f64::NAN);
            mn[k] = nmin(mn[k], v);
            mx[k] = nmax(mx[k], v);
        }
    }
    (mn.iter().all(|v| v.is_finite())).then_some((mn, mx))
}

struct Decal {
    m: [f64; 16],
    /// Surfaces whose normal along the projection axis is below this take no paint.
    normal_clip: f64,
}

enum Outcome {
    Unusable,
    Empty,
    Baked { faces: usize, text: String, color: Vec<f32>, area: [f64; 2] },
}

/// What one receiver takes of a decal.
#[derive(Default)]
struct Part {
    polys: Vec<(V3, Vec<Corner>)>,
    faces: usize,
    /// Painted area as the projector sees it.
    area: f64,
}

/// A clipped point: position from the box centre, and the receiver normal along the box's Y.
type Corner = (V3, f64);

/// Sutherland-Hodgman: keep the half-space `dot(p, normal) <= dist`.
fn clip_poly(poly: &[Corner], normal: V3, dist: f64) -> Vec<Corner> {
    let n = poly.len();
    let mut out = Vec::with_capacity(n + 2);
    for i in 0..n {
        let (a, fa) = poly[i];
        let (b, fb) = poly[(i + 1) % n];
        let da = dot(a, normal) - dist;
        let db = dot(b, normal) - dist;
        if da <= 0.0 {
            out.push((a, fa));
        }
        if (da > 0.0) != (db > 0.0) {
            let t = da / (da - db);
            out.push((add(a, scale(sub(b, a), t)), fa + (fb - fa) * t));
        }
    }
    out
}

/// The inverse transpose's direction: a normal's way through `m`, kept outward by the
/// determinant's sign for a mirrored instance.
fn normal_matrix(m: &M3) -> M3 {
    let c = [cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])];
    if dot(m[0], c[0]) < 0.0 {
        c.map(|r| scale(r, -1.0))
    } else {
        c
    }
}

/// Exact triangle-box overlap (Akenine-Moller separating axes) over one receiver's faces.
fn tri_box_overlap(bx: &[f64], by: &[f64], bz: &[f64], faces: &[[u32; 3]], h: V3) -> Vec<bool> {
    let (hx, hy, hz) = (h[0], h[1], h[2]);
    let coords = |f: &[u32; 3], c: &[f64]| [c[f[0] as usize], c[f[1] as usize], c[f[2] as usize]];
    let min3 = |a: V3| nmin(nmin(a[0], a[1]), a[2]);
    let max3 = |a: V3| nmax(nmax(a[0], a[1]), a[2]);
    let mut ok: Vec<bool> = faces
        .iter()
        .map(|f| {
            let (tx, ty, tz) = (coords(f, bx), coords(f, by), coords(f, bz));
            min3(tx) <= hx && max3(tx) >= -hx && min3(ty) <= hy && max3(ty) >= -hy && min3(tz) <= hz && max3(tz) >= -hz
        })
        .collect();
    let survivors: Vec<usize> = (0..faces.len()).filter(|&i| ok[i]).collect();
    // `(m, 3) @ (3,)` is a dot product when m == 1.
    let rowdot: fn(V3, V3) -> f64 = if survivors.len() == 1 { dot } else { gemv };
    for &i in &survivors {
        let f = &faces[i];
        let v: [V3; 3] = std::array::from_fn(|k| {
            let j = f[k] as usize;
            [bx[j], by[j], bz[j]]
        });
        let e = [sub(v[1], v[0]), sub(v[2], v[1]), sub(v[0], v[2])];
        let n = cross(e[0], e[1]);
        let mut good = ein(n, v[0]).abs() <= rowdot(absv(n), h);
        for f in e {
            for k in 0..3 {
                let (i1, i2) = ((k + 1) % 3, (k + 2) % 3);
                let mut a = [0.0; 3];
                a[i1] = -f[i2];
                a[i2] = f[i1];
                let pr = [ein(v[0], a), ein(v[1], a), ein(v[2], a)];
                let r = rowdot(absv(a), h);
                good &= min3(pr) <= r && max3(pr) >= -r;
            }
        }
        ok[i] = good;
    }
    ok
}

/// Faces of a receiver whose box, in the mesh's own space, meets the decal's: a superset of those the exact test keeps.
fn near_faces(geo: &Mesh, m3: &M3, t: V3, c: V3, axes: [V3; 3], h: V3) -> Option<Vec<u32>> {
    let det = dot(m3[0], cross(m3[1], m3[2]));
    let size = norm(m3[0]).max(norm(m3[1])).max(norm(m3[2]));
    if !(det.abs() > 1e-6 * size * size * size) {
        return None;
    }
    let inv = [cross(m3[1], m3[2]), cross(m3[2], m3[0]), cross(m3[0], m3[1])].map(|r| scale(r, 1.0 / det));
    // inverse = columns `inv`
    let back = |p: V3| -> V3 { std::array::from_fn(|k| inv[0][k] * p[0] + inv[1][k] * p[1] + inv[2][k] * p[2]) };
    let mid = back(sub(c, t));
    let half: V3 = std::array::from_fn(|k| (0..3).map(|a| (back(axes[a])[k] * h[a]).abs()).sum::<f64>());
    let q: [f32; 6] = std::array::from_fn(|k| {
        let pad = 1e-4 + 1e-5 * (mid[k % 3].abs() + half[k % 3]);
        if k < 3 { (mid[k] - half[k] - pad) as f32 } else { (mid[k - 3] + half[k - 3] + pad) as f32 }
    });
    let (tree, boxes) = geo.tree();
    let mut out = Vec::new();
    tree.query(boxes, &q, &mut out);
    out.sort_unstable();
    Some(out)
}

fn project_one(di: usize, dec: &Decal, recv: &Receivers) -> Outcome {
    let (md, c) = conjugate(&dec.m);
    let ax = [md[0][0], md[1][0], md[2][0]];
    let ay = [md[0][1], md[1][1], md[2][1]];
    let az = [md[0][2], md[1][2], md[2][2]];
    let (hx, hy, hz) = (norm(ax) / 2.0, norm(ay) / 2.0, norm(az) / 2.0);
    // Python's min() and max() keep the earlier value unless a later one compares past it.
    let lo = [hy, hz].into_iter().fold(hx, |m, v| if v < m { v } else { m });
    let hi = [hy, hz].into_iter().fold(hx, |m, v| if v > m { v } else { m });
    if lo < 1e-4 || hi > MAX_BOX_M {
        return Outcome::Unusable;
    }
    let unit = |a: V3, half: f64| [a[0] / (half * 2.0), a[1] / (half * 2.0), a[2] / (half * 2.0)];
    let (ux, uy, uz) = (unit(ax, hx), unit(ay, hy), unit(az, hz));
    let reach = norm([hx, hy, hz]);
    let h = [hx, hy, hz];

    let mut parts: Vec<Part> = Vec::new();
    // The box is |rel . u| <= h, so its corners lie along the dual basis: the same axes unless the matrix shears.
    let det = dot(ux, cross(uy, uz));
    let dual = [cross(uy, uz), cross(uz, ux), cross(ux, uy)].map(|d| scale(d, 1.0 / det));
    let mut near = Vec::new();
    if let Some((tree, boxes)) = &recv.tree {
        let e: V3 = std::array::from_fn(|k| dual[0][k].abs() * hx + dual[1][k].abs() * hy + dual[2][k].abs() * hz);
        let q: [f32; 6] = std::array::from_fn(|k| if k < 3 { (c[k] - e[k] - 1e-3) as f32 } else { (c[k - 3] + e[k - 3] + 1e-3) as f32 });
        tree.query(boxes, &q, &mut near);
        near.sort_unstable();
    } else {
        near = (0..recv.centers.len() as u32).collect();
    }
    for ii in near {
        let ii = ii as usize;
        if !(norm(sub(recv.centers[ii], c)) <= recv.radii[ii] + reach) {
            continue;
        }
        let t = Instant::now();
        let Some(geo) = recv.mesh(recv.mesh[ii]) else { continue };
        let t = spent(0, t);
        // The probe swaps in a small mesh of the faces near the box; every value is computed as before.
        let few = if probe() { near_faces(&geo, &recv.m3[ii], recv.t[ii], c, dual, h) } else { None };
        let t = spent(1, t);
        if few.as_ref().is_some_and(Vec::is_empty) {
            continue;
        }
        let few_faces: Vec<[u32; 3]>;
        let corners: Vec<u32>;
        let (w, faces, whole) = match &few {
            Some(f) => {
                corners = f.iter().flat_map(|&i| geo.faces[i as usize]).collect();
                few_faces = (0..f.len() as u32).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
                let v: Vec<[f32; 3]> = corners.iter().map(|&i| geo.verts[i as usize]).collect();
                (Arc::new(place(&v, &recv.m3[ii], recv.t[ii])), &few_faces, Some(&corners))
            }
            None => (recv.world(ii, &geo), &geo.faces, None),
        };
        let one = w.len() == 1;
        let rowdot = |r: V3, u: V3| if one { dot(r, u) } else { gemv(r, u) };
        let n = w.len();
        let (mut bx, mut by, mut bz) = (Vec::with_capacity(n), Vec::with_capacity(n), Vec::with_capacity(n));
        for p in w.iter() {
            let rel = sub(*p, c);
            bx.push(rowdot(rel, ux));
            by.push(rowdot(rel, uy));
            bz.push(rowdot(rel, uz));
        }
        let lo = |a: &[f64]| a.iter().copied().fold(f64::INFINITY, nmin);
        let hi = |a: &[f64]| a.iter().copied().fold(f64::NEG_INFINITY, nmax);
        if lo(&bx) > hx || hi(&bx) < -hx || lo(&by) > hy || hi(&by) < -hy || lo(&bz) > hz || hi(&bz) < -hz {
            continue;
        }
        let touch = tri_box_overlap(&bx, &by, &bz, faces, h);
        let t = spent(2, t);
        if !touch.iter().any(|&t| t) {
            continue;
        }
        let normals = geo.normals();
        let t = spent(3, t);
        let m3 = &recv.m3[ii];
        let nm = normal_matrix(m3);
        let mirror = if dot(m3[0], cross(m3[1], m3[2])) < 0.0 { -1.0 } else { 1.0 };
        let mut part = Part::default();
        for (fi, f) in faces.iter().enumerate() {
            if !touch[fi] {
                continue;
            }
            let tri = [w[f[0] as usize], w[f[1] as usize], w[f[2] as usize]];
            let e1 = sub(tri[1], tri[0]);
            let e2 = sub(tri[2], tri[0]);
            let nrm = cross(e1, e2);
            let ln = norm(nrm);
            if ln < 1e-12 {
                continue;
            }
            let nrm = scale(nrm, mirror / ln);
            let mut poly: Vec<Corner> = (0..3)
                .map(|k| {
                    let v = normals[whole.map_or(f[k], |c| c[f[k] as usize]) as usize];
                    let w = [dot(nm[0], v), dot(nm[1], v), dot(nm[2], v)];
                    let l = norm(w);
                    let facing = if l > 1e-12 { dot(w, uy) / l } else { dot(nrm, uy) };
                    (sub(tri[k], c), facing.clamp(-1.0, 1.0))
                })
                .collect();
            if poly.iter().all(|p| p.1 <= dec.normal_clip) {
                continue;
            }
            for (axis, half) in [(ux, hx), (uz, hz), (uy, hy)] {
                poly = clip_poly(&poly, axis, half);
                if poly.len() < 3 {
                    break;
                }
                poly = clip_poly(&poly, [-axis[0], -axis[1], -axis[2]], half);
                if poly.len() < 3 {
                    break;
                }
            }
            if poly.len() < 3 {
                continue;
            }
            for k in 1..poly.len() - 1 {
                let n = cross(sub(poly[k].0, poly[0].0), sub(poly[k + 1].0, poly[0].0));
                part.area += dot(n, uy).abs() * 0.5;
            }
            part.faces += poly.len() - 2;
            part.polys.push((nrm, poly));
        }
        spent(4, t);
        if part.faces > 0 {
            parts.push(part);
        }
    }
    if parts.is_empty() {
        return Outcome::Empty;
    }
    let t = Instant::now();
    let painted: f64 = parts.iter().map(|p| p.area).sum();
    if parts.iter().map(|p| p.faces).sum::<usize>() > TRI_BUDGET {
        let worth = |p: &Part| p.area / p.faces as f64;
        parts.sort_by(|a, b| worth(b).total_cmp(&worth(a)));
        let mut used = 0;
        parts.retain(|p| {
            let least = if p.area >= LARGE_PIECE_M2 { LARGE_PIECE_MIN_AREA_PER_TRI } else { MIN_AREA_PER_TRI };
            let keep = used + p.faces <= TRI_BUDGET || worth(p) >= least;
            used += if keep { p.faces } else { 0 };
            keep
        });
    }
    let kept: f64 = parts.iter().map(|p| p.area).sum();

    let mut verts_out: Vec<V3> = Vec::new();
    let mut uvs_out: Vec<(f64, f64)> = Vec::new();
    let mut color: Vec<f32> = Vec::new();
    let mut faces_out: Vec<[usize; 3]> = Vec::new();
    for (nrm, poly) in parts.iter().flat_map(|p| &p.polys) {
        let nrm = *nrm;
        let base = verts_out.len();
        for (p, facing) in poly {
            verts_out.push(add(add(c, *p), scale(nrm, SURFACE_OFFSET_M)));
            let at = [dot(*p, ux) / (hx * 2.0), dot(*p, uy) / (hy * 2.0), dot(*p, uz) / (hz * 2.0)];
            color.extend(at.map(|v| (v + 0.5).clamp(0.0, 1.0) as f32));
            color.push(((facing + 1.0) * 0.5) as f32);
            uvs_out.push((0.5 - at[0], at[2] + 0.5));
        }
        for k in 1..poly.len() - 1 {
            let tri_n = cross(sub(poly[k].0, poly[0].0), sub(poly[k + 1].0, poly[0].0));
            if dot(tri_n, nrm) >= 0.0 {
                faces_out.push([base, base + k, base + k + 1]);
            } else {
                faces_out.push([base, base + k + 1, base + k]);
            }
        }
    }
    use std::fmt::Write;
    let mut text = String::with_capacity(verts_out.len() * 64 + faces_out.len() * 40);
    let _ = write!(text, "g decal_bake_{di:05}\n");
    for v in &verts_out {
        let _ = write!(text, "v {:.5} {:.5} {:.5}\n", v[0], v[1], v[2]);
    }
    for (u, v) in &uvs_out {
        let _ = write!(text, "vt {u:.6} {v:.6}\n");
    }
    for f in &faces_out {
        let (a, b, c) = (f[0] + 1, f[1] + 1, f[2] + 1);
        let _ = write!(text, "f {a}/{a} {b}/{b} {c}/{c}\n");
    }
    spent(5, t);
    Outcome::Baked { faces: faces_out.len(), text, color, area: [kept, painted] }
}

pub fn run_cli(args: &[String]) -> i32 {
    let mut dataset: Option<&str> = None;
    let mut job: Option<&str> = None;
    let mut names: Option<&str> = None;
    let mut output: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        let value = args.get(i + 1).map(String::as_str);
        match args[i].as_str() {
            "--job" => job = value,
            "--names" => names = value,
            "--output" => output = value,
            s if s.starts_with('-') => {
                eprintln!("project-decals: unknown flag '{s}'\n{USAGE}");
                return 2;
            }
            s if dataset.is_none() => {
                dataset = Some(s);
                i += 1;
                continue;
            }
            s => {
                eprintln!("project-decals: unexpected extra argument '{s}'\n{USAGE}");
                return 2;
            }
        }
        i += 2;
    }
    let (Some(dataset), Some(job), Some(names), Some(output)) = (dataset, job, names, output) else {
        eprintln!("{USAGE}");
        return 2;
    };
    match run(Path::new(dataset), Path::new(job), Path::new(names), Path::new(output)) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("project-decals: {e:#}");
            1
        }
    }
}

fn f64s(a: &npz::Array) -> Result<Vec<f64>> {
    if a.descr != "<f8" {
        bail!("expected <f8, found {}", a.descr);
    }
    Ok(a.data.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect())
}

fn run(dataset: &Path, job: &Path, names: &Path, output: &Path) -> Result<()> {
    let t0 = Instant::now();
    let arrays = npz::read(job)?;
    let get = |k: &str| arrays.iter().find(|(n, _)| n == k).map(|(_, a)| a).ok_or_else(|| anyhow!("job has no '{k}'"));
    let inst_mesh = get("inst_mesh")?.i64()?;
    let inst_m = f64s(get("inst_m")?)?;
    let dec_m = f64s(get("dec_m")?)?;
    let dec_clip = f64s(get("dec_clip")?)?;
    if inst_m.len() != inst_mesh.len() * 16 || dec_m.len() != dec_clip.len() * 16 {
        bail!("job arrays disagree in length");
    }
    let names: Vec<String> = serde_json::from_slice(&std::fs::read(names).context("reading names")?)?;
    let mesh_dir = dataset.join("meshes");

    let bbox: Vec<Option<(V3, V3)>> = names.par_iter().map(|n| {
        let path = mesh_dir.join(n);
        if probe() {
            // Header and vertices of the sidecar; its floats are the OBJ's rounded once.
            let stamp = mtime_ns_and_size(&path)?;
            let read = || -> Option<(V3, V3)> {
                use std::io::Read;
                let mut f = std::fs::File::open(format!("{}.msh", path.display())).ok()?;
                let mut head = [0u8; 36];
                f.read_exact(&mut head).ok()?;
                let i = |o: usize| i64::from_le_bytes(head[o..o + 8].try_into().unwrap());
                if &head[..8] != MSH_MAGIC || (i(8), i(16)) != stamp {
                    return None;
                }
                let mut b = vec![0u8; u32::from_le_bytes(head[24..28].try_into().unwrap()) as usize * 12];
                f.read_exact(&mut b).ok()?;
                let (mut mn, mut mx) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                for v in b.chunks_exact(12) {
                    for k in 0..3 {
                        let x = f32::from_le_bytes(v[k * 4..k * 4 + 4].try_into().unwrap()) as f64;
                        mn[k] = nmin(mn[k], x);
                        mx[k] = nmax(mx[k], x);
                    }
                }
                mn.iter().all(|v| v.is_finite()).then_some((mn, mx))
            };
            if let Some(b) = read() {
                return Some(b);
            }
        }
        local_bbox(&path)
    }).collect();
    let t_bbox = t0.elapsed().as_secs_f64();
    let mut recv = Receivers {
        mesh_dir: mesh_dir.clone(),
        meshes: (0..names.len()).map(|_| OnceLock::new()).collect(),
        names,
        mesh: Vec::new(),
        m3: Vec::new(),
        t: Vec::new(),
        centers: Vec::new(),
        radii: Vec::new(),
        world: Vec::new(),
        tree: None,
    };
    let mut boxes: Vec<[f32; 6]> = Vec::new();
    for (k, &mi) in inst_mesh.iter().enumerate() {
        let mi = mi as usize;
        let Some((mn, mx)) = bbox.get(mi).copied().flatten() else { continue };
        let (m3, t) = conjugate(&inst_m[k * 16..k * 16 + 16]);
        let mut wmin = [f64::INFINITY; 3];
        let mut wmax = [f64::NEG_INFINITY; 3];
        for x in [mn[0], mx[0]] {
            for y in [mn[1], mx[1]] {
                for z in [mn[2], mx[2]] {
                    let p = [x, y, z];
                    for j in 0..3 {
                        let w = gemm(p, m3[j]) + t[j];
                        wmin[j] = nmin(wmin[j], w);
                        wmax[j] = nmax(wmax[j], w);
                    }
                }
            }
        }
        if probe() {
            let pad = |v: f64| 1e-3 + 1e-5 * v.abs();
            boxes.push(std::array::from_fn(|k| if k < 3 { (wmin[k] - pad(wmin[k])) as f32 } else { (wmax[k - 3] + pad(wmax[k - 3])) as f32 }));
        }
        let c = scale(add(wmin, wmax), 0.5);
        recv.centers.push(c);
        recv.radii.push(norm(sub(wmax, c)));
        recv.mesh.push(mi);
        recv.m3.push(m3);
        recv.t.push(t);
    }
    if probe() {
        recv.tree = Some((Tree::new(&boxes), boxes));
    }
    let t_recv = t0.elapsed().as_secs_f64();
    let ms = |k: usize| SPENT[k].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e9;
    recv.world = (0..recv.centers.len()).map(|_| OnceLock::new()).collect();
    if recv.centers.is_empty() {
        bail!("no usable instance geometry");
    }

    let decals: Vec<Decal> = (0..dec_clip.len())
        .map(|d| Decal {
            m: dec_m[d * 16..d * 16 + 16].try_into().unwrap(),
            normal_clip: dec_clip[d],
        })
        .collect();
    let results: Vec<Result<serde_json::Value>> = decals
        .par_iter()
        .enumerate()
        .map(|(di, dec)| {
            Ok(match project_one(di, dec, &recv) {
                Outcome::Unusable => serde_json::Value::Null,
                Outcome::Empty => "empty".into(),
                Outcome::Baked { faces, text, color, area } => {
                    if std::env::var_os("PERF_DEC_NOWRITE").is_some() {
                        return Ok(serde_json::json!([faces, area[0], area[1]]));
                    }
                    let name = format!("decal_bake_{di:05}__gen");
                    std::fs::write(mesh_dir.join(format!("{name}.obj")), text)?;
                    let arr = npz::Array::from_f32(&[color.len() / 4, 4], &color);
                    std::fs::write(mesh_dir.join(format!("{name}.vcol.npy")), npz::npy_bytes(&arr)?)?;
                    serde_json::json!([faces, area[0], area[1]])
                }
            })
        })
        .collect();
    let results: Vec<serde_json::Value> = results.into_iter().collect::<Result<_>>()?;
    std::fs::write(output, serde_json::to_vec(&serde_json::json!({ "results": results }))?)?;
    eprintln!("PERF receivers ready {t_recv:.2} s; thread s: load {:.1}, tree {:.1}, box {:.1}, normals {:.1}, clip {:.1}, text {:.1}",
        ms(0), ms(1), ms(2), ms(3), ms(4), ms(5));
    eprintln!(
        "  [decals] rust: {} decal(s), {} receiver(s); bounds {:.1} s, total {:.1} s",
        decals.len(),
        recv.centers.len(),
        t_bbox,
        t0.elapsed().as_secs_f64()
    );
    if probe() {
        std::mem::forget(recv);
    }
    Ok(())
}
