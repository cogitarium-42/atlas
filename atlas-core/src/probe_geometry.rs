//! probe-geometry — every render surface along vertical lines through a few points.
//!
//! `atlas probe-geometry <pack_dir> --points <points.json> --output <hits.json>
//!  [--exclude <albedo prefix>]... [--max-hits 64]`
//!
//! Replaces Periscope's Blender `probe_geometry.py`. The scene is [`RenderBvh::lod0`]'s, the one
//! `bake-coverage` casts against, with the tile renderer's instance selection on top: instances
//! whose albedo file name starts with an `--exclude` prefix are dropped, as are repeated
//! placements of one mesh (`capture_select`). Only instances whose world AABB contains a point
//! are placed, so a probe costs the pack load and milliseconds, not a whole-map BVH.
//!
//! Input: a JSON list of game-space `[x, z]` points (pack x is game -x).
//! Output: per point `{"world": [x, z], "hits": [...]}`, hits from the top, each with `y`,
//! `object` (the importer's `<mesh name>.<instance>`), `root`, `material`, `role`, `albedo` (file
//! name) and `normalUp`. Faces of one instance and material crossed within 1 mm of each other
//! and facing the same way are one hit, as where the line runs along an edge they share.
//!
//! In process, [`ProbeScene`] selects the instances once and [`ProbeScene::probe`] returns the
//! same hits as [`ProbeHit`]s. A pack loaded with [`LoadOptions::PROBE`] serves both while
//! meshes.bin stays on disk.
//!
//! [`RenderBvh::lod0`]: crate::render_bvh::RenderBvh::lod0

use crate::bvh::Tri;
use crate::eftpack::{GpuInstance, LoadOptions, Pack, PackTier};
use crate::render_bvh::{import_mesh, instance_tris, lod0_instances, vertical_crossing, ImportedMesh};
use anyhow::{bail, Context, Result};
use glam::{Mat3, Vec3};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

const USAGE: &str = "usage: atlas probe-geometry <pack_dir> --points <points.json> --output <hits.json> \
     [--exclude <albedo prefix>]... [--max-hits 64]";

/// Hits of one instance closer than this are one surface.
const SAME_SURFACE: f32 = 1.0e-3;

pub fn run_cli(args: &[String]) -> i32 {
    let mut pack_dir: Option<&str> = None;
    let mut points: Option<&str> = None;
    let mut output: Option<&str> = None;
    let mut exclude: Vec<String> = Vec::new();
    let mut max_hits = 64usize;
    let mut i = 0;
    while i < args.len() {
        let value = args.get(i + 1).map(String::as_str);
        match args[i].as_str() {
            "--points" => points = value,
            "--output" => output = value,
            "--exclude" => match value {
                Some(v) if !v.is_empty() => exclude.push(v.to_string()),
                _ => {
                    eprintln!("probe-geometry: --exclude needs a prefix");
                    return 2;
                }
            },
            "--max-hits" => match value.and_then(|s| s.parse::<usize>().ok()) {
                Some(v) if v > 0 => max_hits = v,
                _ => {
                    eprintln!("probe-geometry: --max-hits needs a positive integer");
                    return 2;
                }
            },
            s if s.starts_with('-') => {
                eprintln!("probe-geometry: unknown flag '{s}'\n{USAGE}");
                return 2;
            }
            s if pack_dir.is_none() => {
                pack_dir = Some(s);
                i += 1;
                continue;
            }
            s => {
                eprintln!("probe-geometry: unexpected extra argument '{s}'\n{USAGE}");
                return 2;
            }
        }
        i += 2;
    }
    let (Some(pack_dir), Some(points), Some(output)) = (pack_dir, points, output) else {
        eprintln!("{USAGE}");
        return 2;
    };
    match probe(Path::new(pack_dir), Path::new(points), Path::new(output), &exclude, max_hits) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("probe-geometry: {e:#}");
            1
        }
    }
}

struct Hit {
    y: f32,
    instance: usize,
    material: u32,
    normal_up: f32,
}

/// One surface a vertical line crosses, with the values `probe-geometry` writes.
#[derive(Clone, Debug, PartialEq)]
pub struct ProbeHit {
    /// Height, rounded to the millimetre.
    pub y: f64,
    /// The importer's object name, `<mesh name>.<instance>`.
    pub object: String,
    /// Name of the instance's root, unless it has none or an empty one.
    pub root: Option<String>,
    /// Material name, `eft.<id>.<role>`.
    pub material: String,
    /// Material role, unless the material id is not in the pack.
    pub role: Option<String>,
    /// Albedo file name, unless the material has none.
    pub albedo: Option<String>,
    /// World normal's Y, rounded to hundredths.
    pub normal_up: f64,
    /// Index of the instance in `Pack::instances`.
    pub instance: usize,
    /// The face's material id.
    pub material_id: u32,
}

impl ProbeHit {
    /// The hit as `probe-geometry` writes it.
    pub fn to_json(&self) -> Value {
        json!({
            "y": self.y,
            "object": self.object,
            "root": self.root,
            "material": self.material,
            "role": self.role,
            "albedo": self.albedo,
            "normalUp": self.normal_up,
        })
    }
}

/// Hits per point, top first, and how many instances the points placed.
pub struct Probe {
    pub hits: Vec<Vec<ProbeHit>>,
    pub placed: usize,
}

/// An instance a probe may place: its world AABB centre and half extent.
struct Candidate {
    instance: usize,
    mesh: usize,
    center: Vec3,
    extent: Vec3,
}

impl Candidate {
    /// Whether the vertical line through pack-space (x, z) may cross the instance.
    #[inline]
    fn covers(&self, x: f32, z: f32) -> bool {
        (x - self.center.x).abs() <= self.extent.x + SAME_SURFACE && (z - self.center.z).abs() <= self.extent.z + SAME_SURFACE
    }
}

/// The instances of one pack a probe may place, selected once.
pub struct ProbeScene<'a> {
    pack: &'a Pack,
    candidates: Vec<Candidate>,
    boxes: BoxGrid,
    /// Instances dropped by an exclusion prefix.
    pub excluded: usize,
    /// Repeated placements of one mesh dropped.
    pub duplicates: usize,
}

impl<'a> ProbeScene<'a> {
    /// `pack`'s LOD-0 instances less those whose albedo file name starts with an `exclude`
    /// prefix and repeated placements of one mesh.
    pub fn new(pack: &'a Pack, exclude: &[String]) -> Result<ProbeScene<'a>> {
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
        let mut kept = Vec::new();
        let (mut n_excluded, mut n_duplicate) = (0usize, 0usize);
        // In instance order, so the first placement is kept, as the importer keeps it.
        for i in lod0_instances(pack) {
            let inst = &pack.instances[i];
            let mid = inst.mesh_id as usize;
            if excluded(mid) {
                n_excluded += 1;
                continue;
            }
            let a = &inst.affine;
            if !seen.insert((inst.mesh_id, std::array::from_fn(|k| (a[k] * 1000.0).round() as i64))) {
                n_duplicate += 1;
                continue;
            }
            kept.push(i);
        }
        let mut meshes: Vec<usize> = kept.iter().map(|&i| pack.instances[i].mesh_id as usize).collect();
        meshes.sort_unstable();
        meshes.dedup();
        let aabbs = pack.mesh_local_aabbs_of(&meshes)?;
        let candidates: Vec<Candidate> = kept
            .into_iter()
            .map(|i| {
                let a = &pack.instances[i].affine;
                let mid = pack.instances[i].mesh_id as usize;
                let (lo, hi) = aabbs[meshes.binary_search(&mid).expect("a kept instance's mesh")];
                let m = Mat3::from_cols(Vec3::new(a[0], a[4], a[8]), Vec3::new(a[1], a[5], a[9]), Vec3::new(a[2], a[6], a[10]));
                let center = m * (0.5 * (lo + hi)) + Vec3::new(a[3], a[7], a[11]);
                let extent = Mat3::from_cols(m.x_axis.abs(), m.y_axis.abs(), m.z_axis.abs()) * (0.5 * (hi - lo));
                Candidate { instance: i, mesh: mid, center, extent }
            })
            .collect();
        let boxes = BoxGrid::new(&candidates);
        Ok(ProbeScene { pack, candidates, boxes, excluded: n_excluded, duplicates: n_duplicate })
    }

    /// Hits along the vertical line through each game-space `[x, z]` point (pack x is game -x),
    /// top first, at most `max_hits` per point. Only instances whose world AABB contains a point
    /// are placed.
    pub fn probe(&self, raw: &[[f64; 2]], max_hits: usize) -> Result<Probe> {
        let pack = self.pack;
        if raw.iter().flatten().any(|v| !v.is_finite()) {
            bail!("a point has a non-finite coordinate");
        }
        // Pack space: x is game -x.
        let points: Vec<(f32, f32)> = raw.iter().map(|p| (-p[0] as f32, p[1] as f32)).collect();

        // Each candidate's points, ascending, as CSR rows over the candidates.
        let per_point: Vec<Vec<u32>> = points
            .par_iter()
            .map(|&(x, z)| {
                let mut found: Vec<u32> = self.boxes.near(x, z).filter(|&c| self.candidates[c as usize].covers(x, z)).collect();
                found.sort_unstable();
                found
            })
            .collect();
        let mut row = vec![0u32; self.candidates.len() + 1];
        for found in &per_point {
            for &c in found {
                row[c as usize + 1] += 1;
            }
        }
        for c in 0..self.candidates.len() {
            row[c + 1] += row[c];
        }
        let mut fill = row.clone();
        let mut inside = vec![0u32; row[self.candidates.len()] as usize];
        for (p, found) in per_point.iter().enumerate() {
            for &c in found {
                inside[fill[c as usize] as usize] = p as u32;
                fill[c as usize] += 1;
            }
        }
        drop(per_point);
        let mut placed: Vec<u32> = (0..self.candidates.len() as u32).filter(|&c| row[c as usize + 1] > row[c as usize]).collect();
        let n_candidates = placed.len();
        placed.sort_by_key(|&c| (self.candidates[c as usize].mesh, c));
        let groups: Vec<&[u32]> = placed.chunk_by(|&a, &b| self.candidates[a as usize].mesh == self.candidates[b as usize].mesh).collect();

        let found: Vec<Vec<(u32, Vec<Hit>)>> = groups
            .par_iter()
            .map(|group| {
                let Some(mesh): Option<ImportedMesh> = import_mesh(pack, self.candidates[group[0] as usize].mesh) else {
                    return Vec::new();
                };
                let mut out = Vec::new();
                for &c in *group {
                    let at = &inside[row[c as usize] as usize..row[c as usize + 1] as usize];
                    let i = self.candidates[c as usize].instance;
                    for (k, kept) in instance_hits(&mesh, i, &pack.instances[i], at, &points).into_iter().enumerate() {
                        if !kept.is_empty() {
                            out.push((at[k], kept));
                        }
                    }
                }
                out
            })
            .collect();
        let mut hits: Vec<Vec<Hit>> = (0..points.len()).map(|_| Vec::new()).collect();
        for (p, kept) in found.into_iter().flatten() {
            hits[p as usize].extend(kept);
        }

        let roots = &pack.manifest.roots;
        let hits = hits
            .into_par_iter()
            .map(|mut found| {
                // Stable: one instance's hits keep their order, as `instance_hits` returns them.
                found.sort_by(|a, b| b.y.total_cmp(&a.y).then(a.instance.cmp(&b.instance)));
                found.truncate(max_hits);
                found
                    .iter()
                    .map(|h| {
                        let inst = &pack.instances[h.instance];
                        let mesh = &pack.manifest.meshes[inst.mesh_id as usize];
                        let base = mesh.name.strip_suffix(".obj").or_else(|| mesh.name.strip_suffix(".OBJ")).unwrap_or(&mesh.name);
                        let base: String = if base.is_empty() { format!("mesh{}", inst.mesh_id) } else { base.chars().take(40).collect() };
                        let root = roots.get(inst.root_id as usize).filter(|r| !r.is_empty());
                        let material = pack.materials.get(h.material as usize);
                        let role = material.map(|m| m.role.as_str());
                        let albedo = material
                            .and_then(|m| m.albedo.as_deref())
                            .map(|a| a.rsplit(['/', '\\']).next().unwrap_or(a))
                            .filter(|a| !a.is_empty());
                        ProbeHit {
                            y: (h.y as f64 * 1000.0).round() / 1000.0,
                            object: format!("{base}.{:05}", h.instance),
                            root: root.cloned(),
                            material: format!("eft.{:04}.{}", h.material, role.filter(|r| !r.is_empty()).unwrap_or("opaque")),
                            role: role.map(str::to_string),
                            albedo: albedo.map(str::to_string),
                            normal_up: (h.normal_up as f64 * 100.0).round() / 100.0,
                            instance: h.instance,
                            material_id: h.material,
                        }
                    })
                    .collect()
            })
            .collect();
        Ok(Probe { hits, placed: n_candidates })
    }
}

/// Instances with at least this many points find each face's points through a [`PointGrid`];
/// fewer test every face against every point.
const POINT_GRID_MIN: usize = 16;

/// The surfaces one instance puts on the vertical lines through `at`'s points, each line's top
/// first with repeats of one surface merged. Every point's faces are visited in face order,
/// whichever way they are found, so ties at one height keep face order.
fn instance_hits(mesh: &ImportedMesh, index: usize, inst: &GpuInstance, at: &[u32], points: &[(f32, f32)]) -> Vec<Vec<Hit>> {
    let mut own: Vec<Vec<Hit>> = at.iter().map(|_| Vec::new()).collect();
    let test = |own: &mut Vec<Vec<Hit>>, k: usize, t: &Tri| {
        let (x, z) = points[at[k] as usize];
        if let Some(y) = vertical_crossing(t, x, z) {
            own[k].push(Hit { y, instance: index, material: t.mat, normal_up: t.ny });
        }
    };
    if at.len() < POINT_GRID_MIN {
        instance_tris(mesh, inst, |t| {
            for k in 0..at.len() {
                test(&mut own, k, &t);
            }
        });
    } else {
        let grid = PointGrid::new(at.iter().map(|&p| points[p as usize]));
        instance_tris(mesh, inst, |t| match crossing_reach(&t) {
            Reach::Nowhere => {}
            Reach::Everywhere => {
                for k in 0..at.len() {
                    test(&mut own, k, &t);
                }
            }
            Reach::Within(b) => grid.visit(b, |k| test(&mut own, k, &t)),
        });
    }
    for found in &mut own {
        found.sort_by(|a, b| b.y.total_cmp(&a.y));
        let mut kept: Vec<Hit> = Vec::with_capacity(found.len());
        for h in found.drain(..) {
            let repeat = kept
                .iter()
                .any(|k| k.material == h.material && (k.normal_up > 0.0) == (h.normal_up > 0.0) && k.y - h.y < SAME_SURFACE);
            if !repeat {
                kept.push(h);
            }
        }
        *found = kept;
    }
    own
}

/// Where in XZ [`vertical_crossing`] can accept a face.
enum Reach {
    Nowhere,
    Everywhere,
    /// `[x0, x1, z0, z1]`: outside it every point is rejected.
    Within([f64; 4]),
}

/// The face's XZ bounds grown by a bound on `vertical_crossing`'s f32 rounding. A point at
/// distance D outside the bounds has a true barycentric of at most -D / 3s (s = width + depth);
/// the computed ones are within E (1 + D / s) of the true, E = 20 eps k (1 + 2k), k = s² / |den|,
/// so every D > 3Es / (1 - 3E) is rejected. Ill-conditioned faces test every point.
fn crossing_reach(t: &Tri) -> Reach {
    let (v0x, v0z, v1x, v1z) = (t.b.x - t.a.x, t.b.z - t.a.z, t.c.x - t.a.x, t.c.z - t.a.z);
    let den = v0x * v1z - v1x * v0z;
    if den.abs() < 1.0e-12 {
        return Reach::Nowhere;
    }
    let xs = [t.a.x as f64, t.b.x as f64, t.c.x as f64];
    let zs = [t.a.z as f64, t.b.z as f64, t.c.z as f64];
    let (x0, x1) = (xs[0].min(xs[1]).min(xs[2]), xs[0].max(xs[1]).max(xs[2]));
    let (z0, z1) = (zs[0].min(zs[1]).min(zs[2]), zs[0].max(zs[1]).max(zs[2]));
    let s = (x1 - x0) + (z1 - z0);
    let k = s * s / (den.abs() as f64);
    let e = 64.0 * f32::EPSILON as f64 * k * (1.0 + 2.0 * k);
    if !(e < 0.01 && den.is_finite() && t.a.y.is_finite() && t.b.y.is_finite() && t.c.y.is_finite()) {
        return Reach::Everywhere;
    }
    let pad = 4.0 * e * s / (1.0 - 3.0 * e) + 1.0e-6 * (1.0 + x0.abs().max(x1.abs()).max(z0.abs()).max(z1.abs()));
    Reach::Within([x0 - pad, x1 + pad, z0 - pad, z1 + pad])
}

/// Uniform XZ cells over `[x0, x0 + nx * cell) x [z0, z0 + nz * cell)`, each listing its items
/// (CSR, ascending). Cell lookup is monotone in x and z, so an item listed in every cell meeting
/// a box is found from every point in that box.
struct Cells {
    x0: f64,
    z0: f64,
    cell: f64,
    nx: usize,
    nz: usize,
    start: Vec<u32>,
    items: Vec<u32>,
}

impl Cells {
    /// Cells of side at least `min_cell` over `bounds` (`[x0, x1, z0, z1]`), about `want` of them
    /// and never more than `cap`.
    fn frame(bounds: [f64; 4], want: usize, min_cell: f64, cap: usize) -> Cells {
        let (w, h) = (bounds[1] - bounds[0], bounds[3] - bounds[2]);
        let mut cell = (w * h / want.max(1) as f64).sqrt().max(w.max(h) / want.max(1) as f64).max(min_cell);
        let count = |cell: f64| ((w / cell).floor() + 1.0) * ((h / cell).floor() + 1.0);
        while count(cell) > cap as f64 {
            cell *= 2.0;
        }
        Cells {
            x0: bounds[0],
            z0: bounds[2],
            cell,
            nx: (w / cell).floor() as usize + 1,
            nz: (h / cell).floor() as usize + 1,
            start: Vec::new(),
            items: Vec::new(),
        }
    }

    /// The cell index range meeting `[x0, x1, z0, z1]`, if any.
    fn range(&self, b: [f64; 4]) -> Option<(usize, usize, usize, usize)> {
        let ix = |x: f64| ((x - self.x0) / self.cell).floor();
        let iz = |z: f64| ((z - self.z0) / self.cell).floor();
        let (a, b_, c, d) = (ix(b[0]), ix(b[1]), iz(b[2]), iz(b[3]));
        if !(b_ >= 0.0 && a < self.nx as f64 && d >= 0.0 && c < self.nz as f64) {
            return None;
        }
        Some((a.max(0.0) as usize, (b_ as usize).min(self.nx - 1), c.max(0.0) as usize, (d as usize).min(self.nz - 1)))
    }

    /// Lists each item in the cells `reach` gives it (`None`: no cell), in item order.
    fn fill(&mut self, n: usize, reach: impl Fn(usize) -> Option<(usize, usize, usize, usize)>) {
        let mut start = vec![0u32; self.nx * self.nz + 1];
        for i in 0..n {
            if let Some((a, b, c, d)) = reach(i) {
                for z in c..=d {
                    for x in a..=b {
                        start[z * self.nx + x + 1] += 1;
                    }
                }
            }
        }
        for k in 0..self.nx * self.nz {
            start[k + 1] += start[k];
        }
        let mut next = start.clone();
        let mut items = vec![0u32; start[self.nx * self.nz] as usize];
        for i in 0..n {
            if let Some((a, b, c, d)) = reach(i) {
                for z in c..=d {
                    for x in a..=b {
                        let k = z * self.nx + x;
                        items[next[k] as usize] = i as u32;
                        next[k] += 1;
                    }
                }
            }
        }
        self.start = start;
        self.items = items;
    }

    fn at(&self, k: usize) -> &[u32] {
        &self.items[self.start[k] as usize..self.start[k + 1] as usize]
    }
}

/// Candidate boxes in XZ cells; boxes that are not finite or span too many cells are tried
/// from every point.
struct BoxGrid {
    cells: Option<Cells>,
    everywhere: Vec<u32>,
}

/// Boxes spanning more cells than this are tried from every point.
const BOX_CELLS_MAX: usize = 4096;

impl BoxGrid {
    fn new(candidates: &[Candidate]) -> BoxGrid {
        // Wider than `Candidate::covers` by more than its f32 rounding.
        let reach: Vec<Option<[f64; 4]>> = candidates
            .iter()
            .map(|c| {
                let (cx, cz, ex, ez) = (c.center.x as f64, c.center.z as f64, c.extent.x as f64, c.extent.z as f64);
                if !(cx.is_finite() && cz.is_finite() && ex.is_finite() && ez.is_finite()) {
                    return None;
                }
                let slack = |v: f64, e: f64| e.abs() + 2.0 * SAME_SURFACE as f64 + 1.0e-6 * (v.abs() + e.abs());
                let (sx, sz) = (slack(cx, ex), slack(cz, ez));
                Some([cx - sx, cx + sx, cz - sz, cz + sz])
            })
            .collect();
        let mut bounds = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
        for b in reach.iter().flatten() {
            bounds = [bounds[0].min(b[0]), bounds[1].max(b[1]), bounds[2].min(b[2]), bounds[3].max(b[3])];
        }
        let mut everywhere: Vec<u32> = (0..candidates.len() as u32).filter(|&c| reach[c as usize].is_none()).collect();
        if !(bounds[0] <= bounds[1]) {
            return BoxGrid { cells: None, everywhere };
        }
        let mut cells = Cells::frame(bounds, candidates.len(), 0.25, 1 << 22);
        let spans: Vec<Option<(usize, usize, usize, usize)>> = reach
            .iter()
            .map(|b| b.and_then(|b| cells.range(b)))
            .collect();
        for (c, span) in spans.iter().enumerate() {
            if let Some((a, b, z0, z1)) = span {
                if (b - a + 1) * (z1 - z0 + 1) > BOX_CELLS_MAX {
                    everywhere.push(c as u32);
                }
            }
        }
        everywhere.sort_unstable();
        cells.fill(candidates.len(), |c| spans[c].filter(|(a, b, z0, z1)| (b - a + 1) * (z1 - z0 + 1) <= BOX_CELLS_MAX));
        BoxGrid { cells: Some(cells), everywhere }
    }

    /// Candidates whose box may contain pack-space (x, z): a superset of those that do.
    fn near(&self, x: f32, z: f32) -> impl Iterator<Item = u32> + '_ {
        let (x, z) = (x as f64, z as f64);
        let listed = self.cells.as_ref().and_then(|g| g.range([x, x, z, z]).map(|(a, _, c, _)| g.at(c * g.nx + a)));
        listed.unwrap_or(&[]).iter().chain(&self.everywhere).copied()
    }
}

/// One instance's points in XZ cells.
struct PointGrid {
    cells: Cells,
}

impl PointGrid {
    fn new(points: impl Iterator<Item = (f32, f32)>) -> PointGrid {
        let points: Vec<(f64, f64)> = points.map(|(x, z)| (x as f64, z as f64)).collect();
        let mut bounds = [f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY];
        for &(x, z) in &points {
            bounds = [bounds[0].min(x), bounds[1].max(x), bounds[2].min(z), bounds[3].max(z)];
        }
        let mut cells = Cells::frame(bounds, points.len(), 1.0e-3, 4 * points.len() + 16);
        let spans: Vec<Option<(usize, usize, usize, usize)>> = points.iter().map(|&(x, z)| cells.range([x, x, z, z])).collect();
        cells.fill(points.len(), |k| spans[k]);
        PointGrid { cells }
    }

    /// Calls `f` with every point in `[x0, x1, z0, z1]` (and perhaps some near it), once each.
    fn visit(&self, b: [f64; 4], mut f: impl FnMut(usize)) {
        let g = &self.cells;
        let Some((a, b, c, d)) = g.range(b) else {
            return;
        };
        for z in c..=d {
            for x in a..=b {
                for &k in g.at(z * g.nx + x) {
                    f(k as usize);
                }
            }
        }
    }
}

fn probe(pack_dir: &Path, points_path: &Path, output: &Path, exclude: &[String], max_hits: usize) -> Result<()> {
    let t0 = Instant::now();
    let text = std::fs::read_to_string(points_path).with_context(|| format!("reading {}", points_path.display()))?;
    let raw: Vec<[f64; 2]> = serde_json::from_str(&text).with_context(|| format!("parsing {}", points_path.display()))?;
    if raw.iter().flatten().any(|v| !v.is_finite()) {
        bail!("{} holds a non-finite coordinate", points_path.display());
    }

    let pack = Pack::load_with(pack_dir, PackTier::Full, LoadOptions::PROBE)
        .with_context(|| format!("loading pack {}", pack_dir.display()))?;
    let scene = ProbeScene::new(&pack, exclude)?;
    let t_load = t0.elapsed().as_secs_f32();
    let found = scene.probe(&raw, max_hits)?;

    let mut total = 0usize;
    let results: Vec<Value> = found
        .hits
        .iter()
        .zip(&raw)
        .map(|(hits, world)| {
            total += hits.len();
            json!({ "world": world, "hits": hits.iter().map(ProbeHit::to_json).collect::<Vec<_>>() })
        })
        .collect();
    let building = output.with_extension("building");
    std::fs::write(&building, serde_json::to_string_pretty(&results)?).with_context(|| format!("writing {}", building.display()))?;
    std::fs::rename(&building, output).with_context(|| format!("writing {}", output.display()))?;
    eprintln!(
        "probe-geometry: {} point(s), {total} hit(s); {} instances placed, {} excluded, \
         {} duplicate; load {t_load:.1}s, {:.2}s total",
        raw.len(),
        found.placed,
        scene.excluded,
        scene.duplicates,
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}
