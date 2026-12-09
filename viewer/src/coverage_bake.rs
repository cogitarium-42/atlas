//! bake-coverage — is there render geometry above each of a set of surfaces, and how high?
//!
//! `atlas bake-coverage <pack_dir> --surfaces <surfaces.npz> --output <coverage.npz>
//!  [--minimum-clearance 1.8]`
//!
//! Replaces Periscope's Blender coverage probe, over LOD-0 render geometry
//! ([`RenderBvh::lod0`]) without the materials Periscope ignores. From `minimum-clearance` above
//! every surface it casts one ray straight up, ending 1 m above the manifest's bounds; a surface
//! is covered when the ray hits, and its clearance is the hit height above the surface.
//!
//! Input, as written by Periscope's `classify_coverage.py`:
//!   nodes      int64[N]    flat index of each surface in the output grid
//!   positions  float32[N,3] pack-space (x, y, z) of each surface
//!   shape      int64[3]    output grid shape (nz, nx, layers)
//!   ignoredMaterials int64[M] material ids rays pass through; optional
//! Output, `np.savez_compressed`-compatible:
//!   covered          bool[shape]
//!   clearanceMetres  float32[shape], NaN where not covered

use crate::eftpack::Pack;
use crate::npz;
use crate::render_bvh::RenderBvh;
use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use std::path::Path;
use std::time::Instant;

const USAGE: &str =
    "usage: atlas bake-coverage <pack_dir> --surfaces <surfaces.npz> --output <coverage.npz> [--minimum-clearance 1.8]";

pub fn run_cli(args: &[String]) -> i32 {
    let mut pack_dir: Option<&str> = None;
    let mut surfaces: Option<&str> = None;
    let mut output: Option<&str> = None;
    let mut clearance = 1.8f32;
    let mut i = 0;
    while i < args.len() {
        let value = args.get(i + 1).map(String::as_str);
        match args[i].as_str() {
            "--surfaces" => surfaces = value,
            "--output" => output = value,
            "--minimum-clearance" => match value.and_then(|s| s.parse::<f32>().ok()) {
                Some(v) if v > 0.0 => clearance = v,
                _ => {
                    eprintln!("bake-coverage: --minimum-clearance needs a positive number");
                    return 2;
                }
            },
            s if s.starts_with('-') => {
                eprintln!("bake-coverage: unknown flag '{s}'\n{USAGE}");
                return 2;
            }
            s if pack_dir.is_none() => {
                pack_dir = Some(s);
                i += 1;
                continue;
            }
            s => {
                eprintln!("bake-coverage: unexpected extra argument '{s}'\n{USAGE}");
                return 2;
            }
        }
        i += 2;
    }
    let (Some(pack_dir), Some(surfaces), Some(output)) = (pack_dir, surfaces, output) else {
        eprintln!("{USAGE}");
        return 2;
    };
    match bake(Path::new(pack_dir), Path::new(surfaces), Path::new(output), clearance) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("bake-coverage: {e:#}");
            1
        }
    }
}

fn bake(pack_dir: &Path, surfaces: &Path, output: &Path, clearance: f32) -> Result<()> {
    let t0 = Instant::now();
    let mut arrays = npz::read(surfaces)?;
    let mut take = |key: &str| -> Result<npz::Array> {
        let at = arrays.iter().position(|(k, _)| k == key).ok_or_else(|| anyhow!("{} has no '{key}'", surfaces.display()))?;
        Ok(arrays.swap_remove(at).1)
    };
    let nodes = take("nodes")?.i64().context("nodes")?;
    let positions_array = take("positions")?;
    let positions = positions_array.f32().context("positions")?;
    let shape: Vec<usize> = take("shape")?.i64().context("shape")?.iter().map(|&v| v as usize).collect();
    let ignored = match take("ignoredMaterials") {
        Ok(array) => array.i64().context("ignoredMaterials")?,
        Err(_) => Vec::new(),
    };
    if positions_array.shape != [nodes.len(), 3] {
        bail!("positions are {:?}, expected [{}, 3]", positions_array.shape, nodes.len());
    }
    if shape.len() != 3 {
        bail!("shape has {} values, expected 3", shape.len());
    }
    let cells: usize = shape.iter().product();
    if let Some(&bad) = nodes.iter().find(|&&n| n < 0 || n as usize >= cells) {
        bail!("node {bad} lies outside the {shape:?} grid");
    }

    let pack = Pack::load(pack_dir).with_context(|| format!("loading pack {}", pack_dir.display()))?;
    let max_y = pack.manifest.bounds[4];
    let materials = pack.manifest.material_count as i64;
    if let Some(&bad) = ignored.iter().find(|&&m| m < 0 || m >= materials) {
        bail!("ignored material {bad} is not one of the pack's {materials}");
    }
    let ignored: Vec<u32> = ignored.iter().map(|&m| m as u32).collect();
    let t_load = t0.elapsed().as_secs_f32();
    let t_bvh = Instant::now();
    let scene = RenderBvh::lod0(&pack, &ignored);
    drop(pack);
    let bvh_seconds = t_bvh.elapsed().as_secs_f32();

    let t_cast = Instant::now();
    let y_to = max_y + 1.0;
    let hits: Vec<Option<f32>> = positions
        .par_chunks_exact(3)
        .map_init(Vec::new, |stack, p| {
            let start = p[1] + clearance;
            if start >= y_to {
                return None;
            }
            scene.first_hit_up(p[0], p[2], start, y_to, stack).map(|y| y - p[1])
        })
        .collect();
    let cast_seconds = t_cast.elapsed().as_secs_f32();

    let mut covered = vec![false; cells];
    let mut clearance_metres = vec![f32::NAN; cells];
    for (&node, hit) in nodes.iter().zip(&hits) {
        if let Some(h) = hit {
            covered[node as usize] = true;
            clearance_metres[node as usize] = *h;
        }
    }
    npz::write(
        output,
        &[
            ("covered", &npz::Array::from_bool(&shape, &covered)),
            ("clearanceMetres", &npz::Array::from_f32(&shape, &clearance_metres)),
        ],
    )?;
    let n_covered = hits.iter().filter(|h| h.is_some()).count();
    eprintln!(
        "bake-coverage: {} surfaces, {n_covered} covered, {} open; {} triangles; \
         load {t_load:.1}s, BVH {bvh_seconds:.1}s, cast {cast_seconds:.2}s, {:.1}s total",
        nodes.len(),
        nodes.len() - n_covered,
        scene.triangles(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}
