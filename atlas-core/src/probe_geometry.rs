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
//! same hits as [`ProbeHit`]s.
//!
//! [`RenderBvh::lod0`]: crate::render_bvh::RenderBvh::lod0

use crate::eftpack::Pack;
use crate::render_bvh::{import_mesh, instance_tris, lod0_instances, vertical_crossing, ImportedMesh};
use anyhow::{bail, Context, Result};
use glam::{Mat3, Vec3};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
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

/// The instances of one pack a probe may place, selected once.
pub struct ProbeScene<'a> {
    pack: &'a Pack,
    candidates: Vec<Candidate>,
    /// Instances dropped by an exclusion prefix.
    pub excluded: usize,
    /// Repeated placements of one mesh dropped.
    pub duplicates: usize,
}

impl<'a> ProbeScene<'a> {
    /// `pack`'s LOD-0 instances less those whose albedo file name starts with an `exclude`
    /// prefix and repeated placements of one mesh.
    pub fn new(pack: &'a Pack, exclude: &[String]) -> Result<ProbeScene<'a>> {
        let aabbs = pack.mesh_local_aabbs()?;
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
        let mut candidates = Vec::new();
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
            let (lo, hi) = aabbs[mid];
            let m = Mat3::from_cols(Vec3::new(a[0], a[4], a[8]), Vec3::new(a[1], a[5], a[9]), Vec3::new(a[2], a[6], a[10]));
            let center = m * (0.5 * (lo + hi)) + Vec3::new(a[3], a[7], a[11]);
            let extent = Mat3::from_cols(m.x_axis.abs(), m.y_axis.abs(), m.z_axis.abs()) * (0.5 * (hi - lo));
            candidates.push(Candidate { instance: i, mesh: mid, center, extent });
        }
        Ok(ProbeScene { pack, candidates, excluded: n_excluded, duplicates: n_duplicate })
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

        // Candidates by mesh, each with the points its world AABB contains.
        let mut by_mesh: HashMap<usize, Vec<(usize, Vec<usize>)>> = HashMap::new();
        let mut n_candidates = 0usize;
        for c in &self.candidates {
            let (center, extent) = (c.center, c.extent);
            let inside: Vec<usize> = (0..points.len())
                .filter(|&p| {
                    let (x, z) = points[p];
                    (x - center.x).abs() <= extent.x + SAME_SURFACE && (z - center.z).abs() <= extent.z + SAME_SURFACE
                })
                .collect();
            if !inside.is_empty() {
                n_candidates += 1;
                by_mesh.entry(c.mesh).or_default().push((c.instance, inside));
            }
        }

        let mut hits: Vec<Vec<Hit>> = (0..points.len()).map(|_| Vec::new()).collect();
        for (mid, members) in &by_mesh {
            let Some(mesh): Option<ImportedMesh> = import_mesh(pack, *mid) else {
                continue;
            };
            for (i, inside) in members {
                let mut own: Vec<Vec<Hit>> = inside.iter().map(|_| Vec::new()).collect();
                instance_tris(&mesh, &pack.instances[*i], |t| {
                    for (k, &p) in inside.iter().enumerate() {
                        let (x, z) = points[p];
                        if let Some(y) = vertical_crossing(&t, x, z) {
                            own[k].push(Hit { y, instance: *i, material: t.mat, normal_up: t.ny });
                        }
                    }
                });
                for (k, mut found) in own.into_iter().enumerate() {
                    found.sort_by(|a, b| b.y.total_cmp(&a.y));
                    let mut kept: Vec<Hit> = Vec::with_capacity(found.len());
                    for h in found {
                        let repeat = kept.iter().any(|k| {
                            k.material == h.material && (k.normal_up > 0.0) == (h.normal_up > 0.0) && k.y - h.y < SAME_SURFACE
                        });
                        if !repeat {
                            kept.push(h);
                        }
                    }
                    hits[inside[k]].extend(kept);
                }
            }
        }

        let roots = &pack.manifest.roots;
        let hits = hits
            .into_iter()
            .map(|mut found| {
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

fn probe(pack_dir: &Path, points_path: &Path, output: &Path, exclude: &[String], max_hits: usize) -> Result<()> {
    let t0 = Instant::now();
    let text = std::fs::read_to_string(points_path).with_context(|| format!("reading {}", points_path.display()))?;
    let raw: Vec<[f64; 2]> = serde_json::from_str(&text).with_context(|| format!("parsing {}", points_path.display()))?;
    if raw.iter().flatten().any(|v| !v.is_finite()) {
        bail!("{} holds a non-finite coordinate", points_path.display());
    }

    let pack = Pack::load(pack_dir).with_context(|| format!("loading pack {}", pack_dir.display()))?;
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
