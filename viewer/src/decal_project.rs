//! project-decals — clip receiving geometry against StaticDeferredDecal projection boxes.
//!
//! `atlas project-decals <dataset> --job <job.npz> --names <names.json> --output <result.json>`
//!
//! A port of `extraction/intel/decal_project.py::_project_one` and its receiver setup, called by
//! `project_decals` there. It writes the same files: `meshes/decal_bake_<i>__gen.obj` and, for
//! feathered decals, `.vcol.npy` beside it. Output is byte-identical to the Python path: every
//! reduction below reproduces the order numpy's kernels use on this build (OpenBLAS gemm/gemv
//! fuse multiply-adds; `np.dot`, `np.linalg.norm` and `np.einsum` do not), measured per
//! operation and per array size. Any change to the arithmetic has to keep that order.
//!
//! Job arrays (`np.savez`): `inst_mesh` i64[N] index into names, `inst_m` f64[N,16] raw instance
//! matrices, `dec_m` f64[D,16], `dec_feather` i64[D], `dec_peak` f64[D], `dec_power` f64[D].
//! Result: `{"results": [...]}`, per decal null (unusable box), "empty", "heavy" or a face count.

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
const FACING_MIN: f64 = 0.50;
const MAX_TRIS_PER_DECAL: usize = 4000;
const DEPTH_REACH: f64 = 1.0;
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

struct Mesh {
    verts: Vec<[f32; 3]>,
    faces: Vec<[u32; 3]>,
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
    Some(Mesh { verts: verts.collect(), faces: faces.collect() })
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

/// decal_project._local_bbox: the OBJ's vertex bounds, parsed as float64.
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
    feather: bool,
    peak: f64,
    power: f64,
}

enum Outcome {
    Unusable,
    Empty,
    Heavy,
    Baked { faces: usize, text: String, coverage: Option<Vec<f32>> },
}

/// Sutherland-Hodgman: keep the half-space `dot(p, normal) <= dist`.
fn clip_poly(poly: &[V3], normal: V3, dist: f64) -> Vec<V3> {
    let n = poly.len();
    let mut out = Vec::with_capacity(n + 2);
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let da = dot(a, normal) - dist;
        let db = dot(b, normal) - dist;
        if da <= 0.0 {
            out.push(a);
        }
        if (da > 0.0) != (db > 0.0) {
            let t = da / (da - db);
            out.push(add(a, scale(sub(b, a), t)));
        }
    }
    out
}

/// decal_project._tri_box_overlap over one receiver's faces.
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

    let mut verts_out: Vec<V3> = Vec::new();
    let mut uvs_out: Vec<(f64, f64)> = Vec::new();
    let mut cov_out: Vec<f64> = Vec::new();
    let mut faces_out: Vec<[usize; 3]> = Vec::new();
    for ii in 0..recv.centers.len() {
        if !(norm(sub(recv.centers[ii], c)) <= recv.radii[ii] + reach) {
            continue;
        }
        let Some(geo) = recv.mesh(recv.mesh[ii]) else { continue };
        let w = recv.world(ii, &geo);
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
        let touch = tri_box_overlap(&bx, &by, &bz, &geo.faces, h);
        if !touch.iter().any(|&t| t) {
            continue;
        }
        let mut cand = touch;
        let touches = (0..n).any(|j| bx[j].abs() <= hx && by[j].abs() <= hy && bz[j].abs() <= hz);
        if touches {
            let inside: Vec<bool> = (0..n)
                .map(|j| bx[j].abs() <= hx * 1.2 && by[j].abs() <= hy * DEPTH_REACH && bz[j].abs() <= hz * 1.2)
                .collect();
            for (fi, f) in geo.faces.iter().enumerate() {
                cand[fi] |= f.iter().any(|&v| inside[v as usize]);
            }
        }
        for (fi, f) in geo.faces.iter().enumerate() {
            if !cand[fi] {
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
            let nrm = [nrm[0] / ln, nrm[1] / ln, nrm[2] / ln];
            let facing = dot(nrm, uy);
            if facing < FACING_MIN {
                continue;
            }
            let mut poly: Vec<V3> = tri.iter().map(|p| sub(*p, c)).collect();
            for (axis, half) in [(ux, hx), (uz, hz), (uy, hy * DEPTH_REACH)] {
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
            // Python's max(0.0, x) and min(1.0, x) keep their first argument on ties.
            let face = if facing > 0.0 { facing } else { 0.0 };
            let cov = face.powf(dec.power) * dec.peak;
            let cov = if cov < 1.0 { cov } else { 1.0 };
            let cov = (if cov > 0.0 { cov } else { 0.0 }).powf(0.5);
            let base = verts_out.len();
            for p in &poly {
                verts_out.push(add(add(c, *p), scale(nrm, SURFACE_OFFSET_M)));
                if dec.feather {
                    cov_out.push(cov);
                }
                uvs_out.push((0.5 - (dot(*p, ux) / (hx * 2.0)), (dot(*p, uz) / (hz * 2.0)) + 0.5));
            }
            for k in 1..poly.len() - 1 {
                let tri_n = cross(sub(poly[k], poly[0]), sub(poly[k + 1], poly[0]));
                if dot(tri_n, nrm) >= 0.0 {
                    faces_out.push([base, base + k, base + k + 1]);
                } else {
                    faces_out.push([base, base + k + 1, base + k]);
                }
            }
            if faces_out.len() > MAX_TRIS_PER_DECAL {
                return Outcome::Heavy;
            }
        }
    }
    if faces_out.is_empty() {
        return Outcome::Empty;
    }
    use std::fmt::Write;
    // Python writes the OBJ in text mode, so its newlines are CRLF.
    let mut text = String::with_capacity(verts_out.len() * 64 + faces_out.len() * 40);
    let _ = write!(text, "g decal_bake_{di:05}\r\n");
    for v in &verts_out {
        let _ = write!(text, "v {:.5} {:.5} {:.5}\r\n", v[0], v[1], v[2]);
    }
    for (u, v) in &uvs_out {
        let _ = write!(text, "vt {u:.6} {v:.6}\r\n");
    }
    for f in &faces_out {
        let (a, b, c) = (f[0] + 1, f[1] + 1, f[2] + 1);
        let _ = write!(text, "f {a}/{a} {b}/{b} {c}/{c}\r\n");
    }
    let coverage = (dec.feather && cov_out.len() == verts_out.len()).then(|| cov_out.iter().map(|&v| v as f32).collect());
    Outcome::Baked { faces: faces_out.len(), text, coverage }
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
    let dec_feather = get("dec_feather")?.i64()?;
    let dec_peak = f64s(get("dec_peak")?)?;
    let dec_power = f64s(get("dec_power")?)?;
    if inst_m.len() != inst_mesh.len() * 16 || dec_m.len() != dec_feather.len() * 16 {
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
        world: Vec::new(),
    };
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
        let c = scale(add(wmin, wmax), 0.5);
        recv.centers.push(c);
        recv.radii.push(norm(sub(wmax, c)));
        recv.mesh.push(mi);
        recv.m3.push(m3);
        recv.t.push(t);
    }
    recv.world = (0..recv.centers.len()).map(|_| OnceLock::new()).collect();
    if recv.centers.is_empty() {
        bail!("no usable instance geometry");
    }

    let decals: Vec<Decal> = (0..dec_feather.len())
        .map(|d| Decal {
            m: dec_m[d * 16..d * 16 + 16].try_into().unwrap(),
            feather: dec_feather[d] != 0,
            peak: dec_peak[d],
            power: dec_power[d],
        })
        .collect();
    let results: Vec<Result<serde_json::Value>> = decals
        .par_iter()
        .enumerate()
        .map(|(di, dec)| {
            Ok(match project_one(di, dec, &recv) {
                Outcome::Unusable => serde_json::Value::Null,
                Outcome::Empty => "empty".into(),
                Outcome::Heavy => "heavy".into(),
                Outcome::Baked { faces, text, coverage } => {
                    let name = format!("decal_bake_{di:05}__gen");
                    std::fs::write(mesh_dir.join(format!("{name}.obj")), text)?;
                    if let Some(cov) = coverage {
                        let mut vc = Vec::with_capacity(cov.len() * 4);
                        for a in cov {
                            vc.extend_from_slice(&[1.0, 1.0, 1.0, a]);
                        }
                        let arr = npz::Array::from_f32(&[vc.len() / 4, 4], &vc);
                        std::fs::write(mesh_dir.join(format!("{name}.vcol.npy")), npz::npy_bytes(&arr)?)?;
                    }
                    faces.into()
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
    Ok(())
}
