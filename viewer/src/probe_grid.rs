//! probe-grid — every render surface along vertical lines on a regular grid over a box.
//!
//! `atlas probe-grid <pack_dir> --box X0 Z0 X1 Z1 --step <m> --output <grid.npz>
//!  [--exclude <albedo prefix>]... [--layers 16] [--max-y <m>]`
//!
//! [`probe_geometry`](crate::probe_geometry)'s scene and selection, rasterised: each triangle is
//! crossed only with the grid lines under its footprint, so a box costs its triangles plus its
//! points rather than their product. Hits above `--max-y`, such as canopy over a basement, are
//! dropped before the `--layers` cap. The box is in game space (pack x is game -x); point `(i, j)`
//! lies at `(X0 + (i + 0.5) step, Z0 + (j + 0.5) step)`.
//!
//! Output arrays, `[nz, nx, layers]` with hits from the top: `y` (NaN where none), `instance`
//! (-1 where none), `material` and `normalUp`. Faces of one instance and material crossed within
//! 1 mm and facing the same way are one hit, as in `probe-geometry`. `<grid>.json` beside it names
//! the instances and materials that occur: object (`<mesh>.<instance>`), root, world AABB, and
//! each material's role and albedo.

use crate::eftpack::Pack;
use crate::npz;
use crate::render_bvh::{import_mesh, instance_tris, lod0_instances, vertical_crossing};
use anyhow::{bail, Context, Result};
use glam::{Mat3, Vec3};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

const USAGE: &str = "usage: atlas probe-grid <pack_dir> --box X0 Z0 X1 Z1 --step <m> --output <grid.npz> \
     [--exclude <albedo prefix>]... [--layers 16] [--max-y <m>]";

const SAME_SURFACE: f32 = 1.0e-3;

pub fn run_cli(args: &[String]) -> i32 {
    let mut pack_dir: Option<&str> = None;
    let mut bounds: Option<[f32; 4]> = None;
    let mut step: Option<f32> = None;
    let mut output: Option<&str> = None;
    let mut exclude: Vec<String> = Vec::new();
    let mut layers = 16usize;
    let mut max_y = f32::INFINITY;
    let mut i = 0;
    while i < args.len() {
        let value = args.get(i + 1).map(String::as_str);
        match args[i].as_str() {
            "--box" => {
                let v: Vec<f32> = args.iter().skip(i + 1).take(4).filter_map(|s| s.parse().ok()).collect();
                if v.len() != 4 || v[2] <= v[0] || v[3] <= v[1] {
                    eprintln!("probe-grid: --box needs X0 Z0 X1 Z1 with X1 > X0 and Z1 > Z0");
                    return 2;
                }
                bounds = Some([v[0], v[1], v[2], v[3]]);
                i += 5;
                continue;
            }
            "--step" => step = value.and_then(|s| s.parse().ok()).filter(|v: &f32| *v > 0.0),
            "--output" => output = value,
            "--max-y" => match value.and_then(|s| s.parse::<f32>().ok()) {
                Some(v) if v.is_finite() => max_y = v,
                _ => {
                    eprintln!("probe-grid: --max-y needs a number");
                    return 2;
                }
            },
            "--exclude" => match value {
                Some(v) if !v.is_empty() => exclude.push(v.to_string()),
                _ => {
                    eprintln!("probe-grid: --exclude needs a prefix");
                    return 2;
                }
            },
            "--layers" => match value.and_then(|s| s.parse::<usize>().ok()) {
                Some(v) if v > 0 => layers = v,
                _ => {
                    eprintln!("probe-grid: --layers needs a positive integer");
                    return 2;
                }
            },
            s if s.starts_with('-') => {
                eprintln!("probe-grid: unknown flag '{s}'\n{USAGE}");
                return 2;
            }
            s if pack_dir.is_none() => {
                pack_dir = Some(s);
                i += 1;
                continue;
            }
            s => {
                eprintln!("probe-grid: unexpected extra argument '{s}'\n{USAGE}");
                return 2;
            }
        }
        i += 2;
    }
    let (Some(pack_dir), Some(bounds), Some(step), Some(output)) = (pack_dir, bounds, step, output) else {
        eprintln!("{USAGE}");
        return 2;
    };
    match probe(Path::new(pack_dir), bounds, step, Path::new(output), &exclude, layers, max_y) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("probe-grid: {e:#}");
            1
        }
    }
}

#[derive(Clone, Copy)]
struct Hit {
    y: f32,
    instance: u32,
    material: u32,
    normal_up: f32,
}

fn probe(
    pack_dir: &Path,
    b: [f32; 4],
    step: f32,
    output: &Path,
    exclude: &[String],
    layers: usize,
    max_y: f32,
) -> Result<()> {
    let t0 = Instant::now();
    let nx = ((b[2] - b[0]) / step).round() as usize;
    let nz = ((b[3] - b[1]) / step).round() as usize;
    if nx == 0 || nz == 0 || nx * nz > 60_000_000 {
        bail!("grid of {nx} x {nz} points is empty or too large");
    }
    let pack = Pack::load(pack_dir).with_context(|| format!("loading pack {}", pack_dir.display()))?;
    let aabbs = pack.mesh_local_aabbs()?;
    let t_load = t0.elapsed().as_secs_f32();

    // Pack-space box: x is game -x.
    let (by_mesh, world_aabb) = placed_instances(&pack, &aabbs, exclude, [-b[2], -b[0], b[1], b[3]]);

    // Per mesh in parallel: (point index, hit) pairs of its placements.
    let meshes: Vec<(&usize, &Vec<usize>)> = by_mesh.iter().collect();
    let found: Vec<Vec<(u32, Hit)>> = meshes
        .par_iter()
        .map(|(mid, members)| {
            let mut out: Vec<(u32, Hit)> = Vec::new();
            let Some(mesh) = import_mesh(&pack, **mid) else {
                return out;
            };
            for &i in members.iter() {
                let mut own: Vec<(u32, Hit)> = Vec::new();
                instance_tris(&mesh, &pack.instances[i], |t| {
                    let (tx0, tx1) = (t.a.x.min(t.b.x).min(t.c.x), t.a.x.max(t.b.x).max(t.c.x));
                    let (tz0, tz1) = (t.a.z.min(t.b.z).min(t.c.z), t.a.z.max(t.b.z).max(t.c.z));
                    // Game x = -pack x; column i lies at game x0 + (i + 0.5) step.
                    let gx0 = -tx1;
                    let gx1 = -tx0;
                    let i0 = (((gx0 - b[0]) / step - 0.5).ceil().max(0.0)) as i64;
                    let i1 = (((gx1 - b[0]) / step - 0.5).floor()).min(nx as f32 - 1.0) as i64;
                    let j0 = (((tz0 - b[1]) / step - 0.5).ceil().max(0.0)) as i64;
                    let j1 = (((tz1 - b[1]) / step - 0.5).floor()).min(nz as f32 - 1.0) as i64;
                    if i1 < i0 || j1 < j0 {
                        return;
                    }
                    for j in j0..=j1 {
                        let z = b[1] + (j as f32 + 0.5) * step;
                        for ii in i0..=i1 {
                            let x = -(b[0] + (ii as f32 + 0.5) * step);
                            if let Some(y) = vertical_crossing(&t, x, z).filter(|y| *y <= max_y) {
                                own.push((
                                    (j as usize * nx + ii as usize) as u32,
                                    Hit { y, instance: i as u32, material: t.mat, normal_up: t.ny },
                                ));
                            }
                        }
                    }
                });
                out.extend(own);
            }
            out
        })
        .collect();

    let mut per_point: Vec<Vec<Hit>> = vec![Vec::new(); nx * nz];
    for list in found {
        for (p, h) in list {
            per_point[p as usize].push(h);
        }
    }
    let n = nx * nz * layers;
    let mut ys = vec![f32::NAN; n];
    let mut insts = vec![-1i32; n];
    let mut mats = vec![-1i32; n];
    let mut ups = vec![0f32; n];
    let mut used_inst: BTreeSet<u32> = BTreeSet::new();
    let mut used_mat: BTreeSet<u32> = BTreeSet::new();
    let mut total = 0usize;
    for (p, hits) in per_point.iter_mut().enumerate() {
        hits.sort_by(|a, b| b.y.total_cmp(&a.y).then(a.instance.cmp(&b.instance)));
        let mut kept: Vec<Hit> = Vec::with_capacity(hits.len().min(layers));
        for h in hits.iter() {
            let repeat = kept.iter().any(|k| {
                k.instance == h.instance
                    && k.material == h.material
                    && (k.normal_up > 0.0) == (h.normal_up > 0.0)
                    && k.y - h.y < SAME_SURFACE
            });
            if !repeat {
                kept.push(*h);
                if kept.len() == layers {
                    break;
                }
            }
        }
        for (k, h) in kept.iter().enumerate() {
            let o = p * layers + k;
            ys[o] = h.y;
            insts[o] = h.instance as i32;
            mats[o] = h.material as i32;
            ups[o] = h.normal_up;
            used_inst.insert(h.instance);
            used_mat.insert(h.material);
        }
        total += kept.len();
    }

    let shape = [nz, nx, layers];
    let int = |v: &[i32]| npz::Array {
        descr: "<i4".into(),
        shape: shape.to_vec(),
        data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    };
    let (ya, ia, ma, ua) = (npz::Array::from_f32(&shape, &ys), int(&insts), int(&mats), npz::Array::from_f32(&shape, &ups));
    npz::write(output, &[("y", &ya), ("instance", &ia), ("material", &ma), ("normalUp", &ua)])?;

    let roots = &pack.manifest.roots;
    let instances: serde_json::Map<String, Value> = used_inst
        .iter()
        .map(|&i| {
            let inst = &pack.instances[i as usize];
            let mesh = &pack.manifest.meshes[inst.mesh_id as usize];
            let base = mesh.name.strip_suffix(".obj").or_else(|| mesh.name.strip_suffix(".OBJ")).unwrap_or(&mesh.name);
            let base: String = if base.is_empty() { format!("mesh{}", inst.mesh_id) } else { base.chars().take(40).collect() };
            let root = roots.get(inst.root_id as usize).filter(|r| !r.is_empty());
            let (lo, hi) = world_aabb[&(i as usize)];
            (
                i.to_string(),
                json!({
                    "object": format!("{base}.{i:05}"),
                    "root": root,
                    // Game space: x negated, so min and max swap.
                    "aabbMin": [-hi.x, lo.y, lo.z],
                    "aabbMax": [-lo.x, hi.y, hi.z],
                }),
            )
        })
        .collect();
    let materials: serde_json::Map<String, Value> = used_mat
        .iter()
        .map(|&m| {
            let mat = pack.materials.get(m as usize);
            let role = mat.map(|m| m.role.as_str()).filter(|r| !r.is_empty()).unwrap_or("opaque");
            let albedo = mat
                .and_then(|m| m.albedo.as_deref())
                .map(|a| a.rsplit(['/', '\\']).next().unwrap_or(a))
                .filter(|a| !a.is_empty());
            (m.to_string(), json!({"role": role, "albedo": albedo}))
        })
        .collect();
    let meta = json!({
        "box": b, "step": step, "nx": nx, "nz": nz, "layers": layers,
        "maxY": max_y.is_finite().then_some(max_y),
        "instances": instances, "materials": materials,
    });
    std::fs::write(output.with_extension("json"), serde_json::to_string(&meta)?)?;
    eprintln!(
        "probe-grid: {nx} x {nz} points, {total} hit(s), {} instances placed; load {t_load:.1}s, {:.2}s total",
        world_aabb.len(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

/// The instances `probe-geometry` keeps whose world AABB meets the pack-space box `[x0, x1, z0,
/// z1]`, grouped by mesh, with each one's world AABB. An instance is dropped when a submesh's
/// albedo starts with an `exclude` prefix, or when it repeats an earlier one's mesh and placement.
pub(crate) fn placed_instances(
    pack: &Pack,
    aabbs: &[(Vec3, Vec3)],
    exclude: &[String],
    [px0, px1, pz0, pz1]: [f32; 4],
) -> (HashMap<usize, Vec<usize>>, HashMap<usize, (Vec3, Vec3)>) {
    let excluded = |mid: usize| -> bool {
        !exclude.is_empty()
            && pack.manifest.meshes[mid].submeshes.iter().any(|sm| {
                pack.materials
                    .get(sm.material_id as usize)
                    .and_then(|m| m.albedo.as_deref())
                    .is_some_and(|a| {
                        let name = a.rsplit(['/', '\\']).next().unwrap_or(a);
                        exclude.iter().any(|p| name.starts_with(p.as_str()))
                    })
            })
    };
    let mut seen: HashSet<(u32, [i64; 12])> = HashSet::new();
    let mut by_mesh: HashMap<usize, Vec<usize>> = HashMap::new();
    let mut world_aabb: HashMap<usize, (Vec3, Vec3)> = HashMap::new();
    for i in lod0_instances(pack) {
        let inst = &pack.instances[i];
        let mid = inst.mesh_id as usize;
        if excluded(mid) {
            continue;
        }
        let a = &inst.affine;
        if !seen.insert((inst.mesh_id, std::array::from_fn(|k| (a[k] * 1000.0).round() as i64))) {
            continue;
        }
        let (lo, hi) = aabbs[mid];
        let m = Mat3::from_cols(Vec3::new(a[0], a[4], a[8]), Vec3::new(a[1], a[5], a[9]), Vec3::new(a[2], a[6], a[10]));
        let center = m * (0.5 * (lo + hi)) + Vec3::new(a[3], a[7], a[11]);
        let extent = Mat3::from_cols(m.x_axis.abs(), m.y_axis.abs(), m.z_axis.abs()) * (0.5 * (hi - lo));
        if center.x + extent.x < px0 || center.x - extent.x > px1 || center.z + extent.z < pz0 || center.z - extent.z > pz1 {
            continue;
        }
        world_aabb.insert(i, (center - extent, center + extent));
        by_mesh.entry(mid).or_default().push(i);
    }
    (by_mesh, world_aabb)
}
