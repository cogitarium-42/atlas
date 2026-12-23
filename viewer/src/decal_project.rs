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
use std::io::Read;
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

/// Axis-aligned bounds, for picking candidates: padded past rounding, never used in the result.
#[derive(Clone, Copy)]
struct Aabb {
    min: [f32; 3],
    max: [f32; 3],
}

impl Aabb {
    const EMPTY: Aabb = Aabb { min: [f32::INFINITY; 3], max: [f32::NEG_INFINITY; 3] };

    /// `min..max` grown by `pad` metres and a hundred-thousandth of the coordinates; NaN, from a
    /// projector whose axes lie in one plane, is unbounded.
    fn padded(min: V3, max: V3, pad: f64) -> Aabb {
        let grow = |v: f64| pad + 1e-5 * v.abs();
        let or = |v: f64, open: f32| if v.is_nan() { open } else { v as f32 };
        Aabb {
            min: min.map(|v| or(v - grow(v), f32::NEG_INFINITY)),
            max: max.map(|v| or(v + grow(v), f32::INFINITY)),
        }
    }

    fn add(&mut self, min: [f32; 3], max: [f32; 3]) {
        for k in 0..3 {
            self.min[k] = self.min[k].min(min[k]);
            self.max[k] = self.max[k].max(max[k]);
        }
    }

    fn meets(&self, o: &Aabb) -> bool {
        (0..3).all(|k| self.min[k] <= o.max[k] && self.max[k] >= o.min[k])
    }
}

/// Median-split tree over boxes, answering which of them meet a box.
struct BoxTree {
    nodes: Vec<BoxNode>,
    /// Each box with its index in the list the tree was built from, leaf by leaf.
    items: Vec<(Aabb, u32)>,
}

struct BoxNode {
    bounds: Aabb,
    /// First item and item count of a leaf; the right child and 0 otherwise, the left child being
    /// the next node.
    first: u32,
    count: u32,
}

impl BoxTree {
    fn new(boxes: impl Iterator<Item = Aabb>) -> Self {
        let mut tree = BoxTree { nodes: Vec::new(), items: boxes.zip(0..).collect() };
        if !tree.items.is_empty() {
            tree.split(0, tree.items.len());
        }
        tree
    }

    fn split(&mut self, a: usize, b: usize) {
        let mut bounds = Aabb::EMPTY;
        for (item, _) in &self.items[a..b] {
            bounds.add(item.min, item.max);
        }
        let at = self.nodes.len();
        self.nodes.push(BoxNode { bounds, first: a as u32, count: (b - a) as u32 });
        if b - a <= 8 {
            return;
        }
        let size = |k: usize| bounds.max[k] - bounds.min[k];
        let axis = (0..3).max_by(|&i, &j| size(i).total_cmp(&size(j))).unwrap();
        let mid = (a + b) / 2;
        let middle = |(item, _): &(Aabb, u32)| item.min[axis] + item.max[axis];
        self.items[a..b].select_nth_unstable_by(mid - a, |x, y| middle(x).total_cmp(&middle(y)));
        self.split(a, mid);
        let right = self.nodes.len() as u32;
        self.split(mid, b);
        (self.nodes[at].first, self.nodes[at].count) = (right, 0);
    }

    /// Indices of the boxes that meet `q`, ascending.
    fn meeting(&self, q: &Aabb) -> Vec<u32> {
        let mut out = Vec::new();
        let mut stack = if self.nodes.is_empty() { vec![] } else { vec![0u32] };
        while let Some(i) = stack.pop() {
            let node = &self.nodes[i as usize];
            if !node.bounds.meets(q) {
                continue;
            }
            if node.count == 0 {
                stack.extend([i + 1, node.first]);
            } else {
                let items = &self.items[node.first as usize..(node.first + node.count) as usize];
                out.extend(items.iter().filter(|(item, _)| item.meets(q)).map(|(_, i)| i));
            }
        }
        out.sort_unstable();
        out
    }
}

struct Mesh {
    verts: Vec<[f32; 3]>,
    faces: Vec<[u32; 3]>,
    normals: OnceLock<Vec<V3>>,
    tree: OnceLock<BoxTree>,
}

impl Mesh {
    fn new(verts: Vec<[f32; 3]>, faces: Vec<[u32; 3]>) -> Self {
        Mesh { verts, faces, normals: OnceLock::new(), tree: OnceLock::new() }
    }

    /// Faces whose box meets, in the mesh's own space, the one around `c` ± `axes[k] * h[k]` in the
    /// world the instance `m3`, `t` stands in.
    fn faces_near(&self, m3: &M3, t: V3, c: V3, axes: [V3; 3], h: V3) -> Vec<u32> {
        let cof = [cross(m3[1], m3[2]), cross(m3[2], m3[0]), cross(m3[0], m3[1])];
        let det = dot(m3[0], cof[0]);
        let size = m3.iter().map(|r| norm(*r)).fold(0.0, f64::max);
        if !(det.abs() > 1e-6 * size * size * size) {
            return (0..self.faces.len() as u32).collect();
        }
        // The inverse's columns are `cof / det`.
        let back = |p: V3| -> V3 { std::array::from_fn(|k| (cof[0][k] * p[0] + cof[1][k] * p[1] + cof[2][k] * p[2]) / det) };
        let mid = back(sub(c, t));
        let half = (0..3).fold([0.0; 3], |s, a| add(s, absv(scale(back(axes[a]), h[a]))));
        let tree = self.tree.get_or_init(|| {
            BoxTree::new(self.faces.iter().map(|f| {
                let mut b = Aabb::EMPTY;
                for &v in f {
                    b.add(self.verts[v as usize], self.verts[v as usize]);
                }
                b
            }))
        });
        tree.meeting(&Aabb::padded(sub(mid, half), add(mid, half), 1e-4))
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
}

impl Receivers {
    fn mesh(&self, i: usize) -> Option<Arc<Mesh>> {
        self.meshes[i].get_or_init(|| load_mesh(&self.mesh_dir.join(&self.names[i]))).clone()
    }
}

/// One row of `V.astype(np.float64) @ M3.T + T`.
fn place(v: [f32; 3], m3: &M3, t: V3) -> V3 {
    let v = v.map(f64::from);
    [gemm(v, m3[0]) + t[0], gemm(v, m3[1]) + t[1], gemm(v, m3[2]) + t[2]]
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
            let faces = parsed.faces.iter().map(|f| [f[0][0] as u32, f[1][0] as u32, f[2][0] as u32]).collect();
            Mesh::new(parsed.verts, faces)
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
    Some(Mesh::new(verts.collect(), faces.collect()))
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

/// The mesh's vertex bounds, from the head of its `.msh` when that is current.
fn local_bbox(path: &Path) -> Option<(V3, V3)> {
    let verts = match msh_verts(path) {
        Some(v) => v,
        None => load_mesh(path)?.verts.clone(),
    };
    let mut mn = [f64::INFINITY; 3];
    let mut mx = [f64::NEG_INFINITY; 3];
    for v in verts {
        for k in 0..3 {
            mn[k] = nmin(mn[k], v[k] as f64);
            mx[k] = nmax(mx[k], v[k] as f64);
        }
    }
    mn.iter().all(|v| v.is_finite()).then_some((mn, mx))
}

fn msh_verts(path: &Path) -> Option<Vec<[f32; 3]>> {
    let stamp = mtime_ns_and_size(path)?;
    let mut file = std::fs::File::open(format!("{}.msh", path.display())).ok()?;
    let mut head = [0u8; 36];
    file.read_exact(&mut head).ok()?;
    let i64_at = |o: usize| i64::from_le_bytes(head[o..o + 8].try_into().unwrap());
    if &head[..8] != MSH_MAGIC || (i64_at(8), i64_at(16)) != stamp {
        return None;
    }
    let mut buf = vec![0u8; u32::from_le_bytes(head[24..28].try_into().unwrap()) as usize * 12];
    file.read_exact(&mut buf).ok()?;
    let f32_at = |v: &[u8], k: usize| f32::from_le_bytes(v[k * 4..k * 4 + 4].try_into().unwrap());
    Some(buf.chunks_exact(12).map(|v| std::array::from_fn(|k| f32_at(v, k))).collect())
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

/// Exact triangle-box overlap (Akenine-Moller separating axes) over triangles in the box's axes.
fn tri_box_overlap(tris: &[[V3; 3]], h: V3) -> Vec<bool> {
    let min3 = |a: V3| nmin(nmin(a[0], a[1]), a[2]);
    let max3 = |a: V3| nmax(nmax(a[0], a[1]), a[2]);
    let mut ok: Vec<bool> = tris
        .iter()
        .map(|v| {
            (0..3).all(|k| {
                let c = [v[0][k], v[1][k], v[2][k]];
                min3(c) <= h[k] && max3(c) >= -h[k]
            })
        })
        .collect();
    let survivors: Vec<usize> = (0..tris.len()).filter(|&i| ok[i]).collect();
    // `(m, 3) @ (3,)` is a dot product when m == 1.
    let rowdot: fn(V3, V3) -> f64 = if survivors.len() == 1 { dot } else { gemv };
    for &i in &survivors {
        let v = &tris[i];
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

fn project_one(di: usize, dec: &Decal, recv: &Receivers, tree: &BoxTree) -> Outcome {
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
    // The box is |rel . u| <= h, so its edges run along the dual basis: the axes unless they shear.
    let det = dot(ux, cross(uy, uz));
    let edges = [cross(uy, uz), cross(uz, ux), cross(ux, uy)].map(|d| scale(d, 1.0 / det));
    let half = (0..3).fold([0.0; 3], |s, k| add(s, absv(scale(edges[k], h[k]))));
    for ii in tree.meeting(&Aabb::padded(sub(c, half), add(c, half), 1e-3)) {
        let ii = ii as usize;
        if !(norm(sub(recv.centers[ii], c)) <= recv.radii[ii] + reach) {
            continue;
        }
        let Some(geo) = recv.mesh(recv.mesh[ii]) else { continue };
        let faces: Vec<[u32; 3]> =
            geo.faces_near(&recv.m3[ii], recv.t[ii], c, edges, h).iter().map(|&f| geo.faces[f as usize]).collect();
        let world: Vec<[V3; 3]> =
            faces.iter().map(|f| f.map(|v| place(geo.verts[v as usize], &recv.m3[ii], recv.t[ii]))).collect();
        let boxed: Vec<[V3; 3]> = world
            .iter()
            .map(|tri| {
                tri.map(|p| {
                    let rel = sub(p, c);
                    [gemv(rel, ux), gemv(rel, uy), gemv(rel, uz)]
                })
            })
            .collect();
        let touch = tri_box_overlap(&boxed, h);
        if !touch.iter().any(|&t| t) {
            continue;
        }
        let normals = geo.normals();
        let m3 = &recv.m3[ii];
        let nm = normal_matrix(m3);
        let mirror = if dot(m3[0], cross(m3[1], m3[2])) < 0.0 { -1.0 } else { 1.0 };
        let mut part = Part::default();
        for (fi, f) in faces.iter().enumerate() {
            if !touch[fi] {
                continue;
            }
            let tri = world[fi];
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
                    let v = normals[f[k] as usize];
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
        if part.faces > 0 {
            parts.push(part);
        }
    }
    if parts.is_empty() {
        return Outcome::Empty;
    }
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

    let bbox: Vec<Option<(V3, V3)>> = names.par_iter().map(|n| local_bbox(&mesh_dir.join(n))).collect();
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
    };
    let mut boxes: Vec<Aabb> = Vec::new();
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
        boxes.push(Aabb::padded(wmin, wmax, 1e-3));
        let c = scale(add(wmin, wmax), 0.5);
        recv.centers.push(c);
        recv.radii.push(norm(sub(wmax, c)));
        recv.mesh.push(mi);
        recv.m3.push(m3);
        recv.t.push(t);
    }
    if recv.centers.is_empty() {
        bail!("no usable instance geometry");
    }

    let tree = BoxTree::new(boxes.into_iter());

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
            Ok(match project_one(di, dec, &recv, &tree) {
                Outcome::Unusable => serde_json::Value::Null,
                Outcome::Empty => "empty".into(),
                Outcome::Baked { faces, text, color, area } => {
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
    eprintln!(
        "  [decals] rust: {} decal(s), {} receiver(s); bounds {:.1} s, total {:.1} s",
        decals.len(),
        recv.centers.len(),
        t_bbox,
        t0.elapsed().as_secs_f64()
    );
    // The process ends here, and freeing the meshes one by one takes seconds.
    std::mem::forget(recv);
    Ok(())
}
