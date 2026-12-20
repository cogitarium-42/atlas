//! probe-pixels — what each pixel of an ortho capture drew, and which objects carry its floors.
//!
//! `atlas probe-pixels <pack_dir> --job <job.json>`
//!
//! For Periscope's object trim. Each chunk names a capture frame as `EFT_ORTHO_BATCH` does
//! (`center`, `right`, `down` in game space, `span`, `pixels`), an `input` npz and an `output`
//! npz. The input holds, per view, the capture's drawn heights and the heights of the nodes the
//! view stands on:
//!
//! - `heights` `[V, N, N]` f32: world Y of each pixel's drawn surface, NaN where none.
//! - `seeds` `[V, SZ, SX, K]` f32: node heights per nav cell, NaN where none. Cell `(j, i)` is
//!   centred on pack `(seedOrigin.x + i seedStep, seedOrigin.z + j seedStep)`, from the chunk's
//!   `seedOrigin` and `seedStep`; a pixel belongs to the nearest cell.
//!
//! A view's carriers are the instances whose upward faces lie under its seeds: the topmost face
//! at most `SEED_ABOVE` over a seed and `SEED_BELOW` under it, among faces facing up by more than
//! `SEED_UP` that are not decals or water. A seed whose carrier is terrain is reported instead.
//! The output holds:
//!
//! - `classes` `[V, N, N]` u8, bits: 1 drawn; 2 a surface within `MATCH` of the drawn height was
//!   found; 4 that surface belongs to a carrier; 8 it is terrain; 16 a carrier's face facing up
//!   by more than `FLOOR_UP` lies under the drawn height (at most `BELOW_SLACK` over it); 32 the
//!   same within `SHALLOW` under it.
//! - `seedTerrain` `[V, SZ, SX, K]` bool: the seed stands on terrain.
//! - `seedInstance` `[V, SZ, SX, K]` i32: the instance under the seed, terrain included, -1 where
//!   none; where several pixels share the cell, the one at the last of them in row order.
//!   `<output>.json` names the instances: object (`<mesh>.<instance>`) and root.
//!
//! The scene is `probe-geometry`'s, without the instances whose albedo starts with an `exclude`
//! prefix from the job.

use crate::eftpack::Pack;
use crate::npz;
use crate::probe_grid::placed_instances;
use crate::render_bvh::{import_mesh, instance_tris, vertical_crossing, ImportedMesh};
use anyhow::{anyhow, bail, Context, Result};
use glam::Vec2;
use rayon::prelude::*;
use serde_json::Value;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::time::Instant;

const USAGE: &str = "usage: atlas probe-pixels <pack_dir> --job <job.json>";

const SEED_ABOVE: f32 = 0.08;
const SEED_BELOW: f32 = 0.3;
const SEED_UP: f32 = 0.3;
const MATCH: f32 = 0.1;
const FLOOR_UP: f32 = 0.5;
const BELOW_SLACK: f32 = 0.05;
const SHALLOW: f32 = 0.6;

pub fn run_cli(args: &[String]) -> i32 {
    let (pack_dir, job) = match args {
        [p, flag, j] if flag == "--job" => (p, j),
        [flag, j, p] if flag == "--job" => (p, j),
        _ => {
            eprintln!("{USAGE}");
            return 2;
        }
    };
    match run(Path::new(pack_dir), Path::new(job)) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("probe-pixels: {e:#}");
            1
        }
    }
}

struct Chunk {
    center: Vec2,
    right: Vec2,
    down: Vec2,
    span: f32,
    pixels: usize,
    seed_origin: Vec2,
    seed_step: f32,
    input: String,
    output: String,
}

fn vec2(v: &Value, key: &str) -> Result<Vec2> {
    let a = v.get(key).and_then(Value::as_array).ok_or_else(|| anyhow!("want \"{key}\": [x, z]"))?;
    match a.as_slice() {
        [x, z] => Ok(Vec2::new(
            x.as_f64().ok_or_else(|| anyhow!("{key}"))? as f32,
            z.as_f64().ok_or_else(|| anyhow!("{key}"))? as f32,
        )),
        _ => bail!("want \"{key}\": [x, z]"),
    }
}

fn number(v: &Value, key: &str) -> Result<f64> {
    v.get(key).and_then(Value::as_f64).ok_or_else(|| anyhow!("want \"{key}\": a number"))
}

fn text(v: &Value, key: &str) -> Result<String> {
    Ok(v.get(key).and_then(Value::as_str).ok_or_else(|| anyhow!("want \"{key}\": a path"))?.to_string())
}

fn run(pack_dir: &Path, job_path: &Path) -> Result<()> {
    let job: Value = serde_json::from_str(&std::fs::read_to_string(job_path)?)
        .with_context(|| format!("reading {}", job_path.display()))?;
    let exclude: Vec<String> = job
        .get("exclude")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    let chunks = job
        .get("chunks")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("want \"chunks\": an array"))?
        .iter()
        .enumerate()
        .map(|(i, c)| -> Result<Chunk> {
            let pixels = number(c, "pixels")? as usize;
            if pixels == 0 || pixels > 16384 {
                bail!("chunk {i}: \"pixels\" out of range");
            }
            Ok(Chunk {
                center: vec2(c, "center")?,
                right: vec2(c, "right")?,
                down: vec2(c, "down")?,
                span: number(c, "span")? as f32,
                pixels,
                seed_origin: vec2(c, "seedOrigin")?,
                seed_step: number(c, "seedStep")? as f32,
                input: text(c, "input")?,
                output: text(c, "output")?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let t0 = Instant::now();
    let pack = Pack::load(pack_dir).with_context(|| format!("loading pack {}", pack_dir.display()))?;
    let aabbs = pack.mesh_local_aabbs()?;
    let terrain: Vec<bool> = pack.manifest.meshes.iter().map(|m| m.name.starts_with("terrain")).collect();
    let decal_mesh: Vec<bool> = pack.manifest.meshes.iter().map(|m| m.name.to_lowercase().contains("decal")).collect();
    let flat_material: Vec<bool> = pack
        .materials
        .iter()
        .map(|m| {
            matches!(m.role.as_str(), "decal" | "water")
                || m.albedo.as_deref().is_some_and(|a| a.to_lowercase().contains("decal"))
        })
        .collect();
    let scene = Scene { pack: &pack, aabbs: &aabbs, exclude: &exclude, terrain, decal_mesh, flat_material };
    eprintln!("probe-pixels: pack loaded in {:.1}s", t0.elapsed().as_secs_f32());
    for (i, chunk) in chunks.iter().enumerate() {
        let t = Instant::now();
        scene.chunk(chunk).with_context(|| format!("chunk {i} ({})", chunk.output))?;
        eprintln!("probe-pixels: chunk {i} in {:.1}s", t.elapsed().as_secs_f32());
    }
    Ok(())
}

struct Scene<'a> {
    pack: &'a Pack,
    aabbs: &'a [(glam::Vec3, glam::Vec3)],
    exclude: &'a [String],
    terrain: Vec<bool>,
    decal_mesh: Vec<bool>,
    flat_material: Vec<bool>,
}

/// Orders f32 as u32 so that larger floats compare larger; 0 is below every finite value.
fn ordered(y: f32) -> u32 {
    let b = y.to_bits();
    let o = if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 };
    o.max(1)
}

fn unordered(o: u32) -> f32 {
    f32::from_bits(if o & 0x8000_0000 != 0 { o & 0x7fff_ffff } else { !o })
}

impl Scene<'_> {
    fn chunk(&self, c: &Chunk) -> Result<()> {
        let arrays = npz::read(Path::new(&c.input)).with_context(|| format!("reading {}", c.input))?;
        let get = |name: &str| arrays.iter().find(|(n, _)| n == name).map(|(_, a)| a);
        let heights_a = get("heights").ok_or_else(|| anyhow!("input has no heights"))?;
        let seeds_a = get("seeds").ok_or_else(|| anyhow!("input has no seeds"))?;
        let n = c.pixels;
        let np = n * n;
        let (views, sz, sx, k) = match (heights_a.shape.as_slice(), seeds_a.shape.as_slice()) {
            ([v, h, w], [v2, sz, sx, k]) if *h == n && *w == n && v == v2 => (*v, *sz, *sx, *k),
            _ => bail!("heights {:?} / seeds {:?} do not fit {n} px", heights_a.shape, seeds_a.shape),
        };
        let heights = heights_a.f32()?;
        let seeds = seeds_a.f32()?;

        // Pixel (col, row) centre in game space: center + (right (col + 0.5 - n/2) + down (row +
        // 0.5 - n/2)) span / n.
        let px = c.span / n as f32;
        let corner = c.center - (c.right + c.down) * (0.5 * c.span);
        let pixel_game = |col: usize, row: usize| corner + c.right * ((col as f32 + 0.5) * px) + c.down * ((row as f32 + 0.5) * px);
        let to_pixel = |g: Vec2| -> Vec2 {
            let d = g - corner;
            Vec2::new(d.dot(c.right) / px - 0.5, d.dot(c.down) / px - 0.5)
        };
        let cell_of = |g: Vec2| -> Option<usize> {
            let i = ((-g.x - c.seed_origin.x) / c.seed_step).round();
            let j = ((g.y - c.seed_origin.y) / c.seed_step).round();
            (i >= 0.0 && j >= 0.0 && (i as usize) < sx && (j as usize) < sz).then(|| j as usize * sx + i as usize)
        };
        let cells: Vec<u32> = (0..np)
            .map(|p| cell_of(pixel_game(p % n, p / n)).map_or(u32::MAX, |c| c as u32))
            .collect();
        let seed = |v: usize, cell: u32, s: usize| seeds[((v * sz * sx) + cell as usize) * k + s];
        let drawn = |p: usize| (0..views).any(|v| heights[v * np + p].is_finite());

        // Scene under the chunk's square, in pack space (x is game -x).
        let corners = [corner, corner + c.right * c.span, corner + c.down * c.span, corner + (c.right + c.down) * c.span];
        let (gx0, gx1) = corners.iter().fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.x), b.max(p.x)));
        let (gz0, gz1) = corners.iter().fold((f32::MAX, f32::MIN), |(a, b), p| (a.min(p.y), b.max(p.y)));
        let (by_mesh, _) = placed_instances(self.pack, self.aabbs, self.exclude, [-gx1, -gx0, gz0, gz1]);
        let meshes: Vec<(usize, Vec<usize>)> = by_mesh.into_iter().collect();
        let imported: Vec<Option<ImportedMesh>> = meshes.par_iter().map(|(mid, _)| import_mesh(self.pack, *mid)).collect();

        // Calls `visit(pixel, y, instance, material, normal_up)` for every crossing of every
        // triangle with a pixel centre that `wanted` accepts.
        let crossings = |wanted: &(dyn Fn(usize) -> bool + Sync), visit: &(dyn Fn(usize, f32, u32, u32, f32) + Sync)| {
            meshes.par_iter().zip(imported.par_iter()).for_each(|((_, members), mesh)| {
                let Some(mesh) = mesh else { return };
                for &inst in members {
                    instance_tris(mesh, &self.pack.instances[inst], |t| {
                        let p = [t.a, t.b, t.c].map(|v| to_pixel(Vec2::new(-v.x, v.z)));
                        let c0 = p.iter().map(|q| q.x).fold(f32::MAX, f32::min).ceil().max(0.0) as i64;
                        let c1 = (p.iter().map(|q| q.x).fold(f32::MIN, f32::max).floor() as i64).min(n as i64 - 1);
                        let r0 = p.iter().map(|q| q.y).fold(f32::MAX, f32::min).ceil().max(0.0) as i64;
                        let r1 = (p.iter().map(|q| q.y).fold(f32::MIN, f32::max).floor() as i64).min(n as i64 - 1);
                        for row in r0..=r1 {
                            for col in c0..=c1 {
                                let pi = row as usize * n + col as usize;
                                if !wanted(pi) {
                                    continue;
                                }
                                let g = pixel_game(col as usize, row as usize);
                                if let Some(y) = vertical_crossing(&t, -g.x, g.y) {
                                    visit(pi, y, inst as u32, t.mat, t.ny);
                                }
                            }
                        }
                    });
                }
            });
        };
        let eligible = |inst: u32, mat: u32, up: f32| {
            up > SEED_UP
                && !self.flat_material.get(mat as usize).copied().unwrap_or(false)
                && !self.decal_mesh[self.pack.instances[inst as usize].mesh_id as usize]
        };

        // Pass 1: the topmost eligible face at most SEED_ABOVE over each seed, per pixel. Pixel p's
        // seeds are slots `start[p]..start[p + 1]`.
        let mut start = Vec::with_capacity(np + 1);
        let mut slot_seed: Vec<(u32, u16, u16)> = Vec::new(); // (pixel, view, seed)
        for p in 0..np {
            start.push(slot_seed.len() as u32);
            let cell = cells[p];
            if cell == u32::MAX {
                continue;
            }
            for v in 0..views {
                for s in 0..k {
                    if seed(v, cell, s).is_finite() {
                        slot_seed.push((p as u32, v as u16, s as u16));
                    }
                }
            }
        }
        start.push(slot_seed.len() as u32);
        let tops: Vec<AtomicU64> = (0..slot_seed.len()).map(|_| AtomicU64::new(0)).collect();
        crossings(&|p| start[p + 1] > start[p], &|p, y, inst, mat, up| {
            if !eligible(inst, mat, up) {
                return;
            }
            for slot in start[p] as usize..start[p + 1] as usize {
                let (_, v, s) = slot_seed[slot];
                if y <= seed(v as usize, cells[p], s as usize) + SEED_ABOVE {
                    tops[slot].fetch_max(((ordered(y) as u64) << 32) | inst as u64, Ordering::Relaxed);
                }
            }
        });
        let ninst = self.pack.instances.len();
        let mut carrier = vec![vec![false; ninst]; views];
        let mut seed_terrain = vec![false; views * sz * sx * k];
        let mut seed_instance = vec![-1i32; views * sz * sx * k];
        for (slot, &(p, v, s)) in slot_seed.iter().enumerate() {
            let top = tops[slot].load(Ordering::Relaxed);
            if top == 0 {
                continue;
            }
            let (v, s) = (v as usize, s as usize);
            let cell = cells[p as usize];
            let sy = seed(v, cell, s);
            let (y, inst) = (unordered((top >> 32) as u32), (top & 0xffff_ffff) as usize);
            if sy - y >= SEED_BELOW {
                continue;
            }
            seed_instance[((v * sz * sx) + cell as usize) * k + s] = inst as i32;
            if self.terrain[self.pack.instances[inst].mesh_id as usize] {
                seed_terrain[((v * sz * sx) + cell as usize) * k + s] = true;
            } else {
                carrier[v][inst] = true;
            }
        }

        // Pass 2: the surface nearest each drawn height, and carrier floors under it.
        let nearest: Vec<AtomicU64> = (0..views * np).map(|_| AtomicU64::new(u64::MAX)).collect();
        let flags: Vec<AtomicU8> = (0..views * np).map(|_| AtomicU8::new(0)).collect();
        crossings(&drawn, &|p, y, inst, _mat, up| {
            for v in 0..views {
                let h = heights[v * np + p];
                if !h.is_finite() {
                    continue;
                }
                let d = ((y - h).abs() * 1.0e4).min(u32::MAX as f32) as u64;
                nearest[v * np + p].fetch_min((d << 32) | inst as u64, Ordering::Relaxed);
                if carrier[v][inst as usize] && up > FLOOR_UP && y <= h + BELOW_SLACK {
                    let bits = if y >= h - SHALLOW { 16 | 32 } else { 16 };
                    flags[v * np + p].fetch_or(bits, Ordering::Relaxed);
                }
            }
        });
        let mut classes = vec![0u8; views * np];
        for v in 0..views {
            for p in 0..np {
                let o = v * np + p;
                if !heights[o].is_finite() {
                    continue;
                }
                let mut bits = 1 | flags[o].load(Ordering::Relaxed);
                let best = nearest[o].load(Ordering::Relaxed);
                if best != u64::MAX && ((best >> 32) as f32) < MATCH * 1.0e4 {
                    let inst = (best & 0xffff_ffff) as usize;
                    bits |= 2;
                    if carrier[v][inst] {
                        bits |= 4;
                    }
                    if self.terrain[self.pack.instances[inst].mesh_id as usize] {
                        bits |= 8;
                    }
                }
                classes[o] = bits;
            }
        }
        let classes_a = npz::Array { descr: "|u1".into(), shape: vec![views, n, n], data: classes };
        let terrain_a = npz::Array::from_bool(&[views, sz, sx, k], &seed_terrain);
        let instance_a = npz::Array {
            descr: "<i4".into(),
            shape: vec![views, sz, sx, k],
            data: seed_instance.iter().flat_map(|x| x.to_le_bytes()).collect(),
        };
        npz::write(
            Path::new(&c.output),
            &[("classes", &classes_a), ("seedTerrain", &terrain_a), ("seedInstance", &instance_a)],
        )?;
        let mut named: Vec<i32> = seed_instance.iter().copied().filter(|&i| i >= 0).collect();
        named.sort_unstable();
        named.dedup();
        let roots = &self.pack.manifest.roots;
        let table: serde_json::Map<String, Value> = named
            .iter()
            .map(|&i| {
                let inst = &self.pack.instances[i as usize];
                let mesh = &self.pack.manifest.meshes[inst.mesh_id as usize];
                let base = mesh.name.strip_suffix(".obj").or_else(|| mesh.name.strip_suffix(".OBJ")).unwrap_or(&mesh.name);
                let root = roots.get(inst.root_id as usize).filter(|r| !r.is_empty());
                (i.to_string(), serde_json::json!({"object": format!("{base}.{i:05}"), "root": root}))
            })
            .collect();
        std::fs::write(Path::new(&c.output).with_extension("json"), serde_json::to_string(&table)?)?;
        let counts: Vec<usize> = carrier.iter().map(|c| c.iter().filter(|&&b| b).count()).collect();
        eprintln!("probe-pixels: {} placed meshes, carriers per view {counts:?}", meshes.len());
        Ok(())
    }
}
