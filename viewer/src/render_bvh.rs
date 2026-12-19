//! render_bvh — a pack's LOD-0 render geometry, untextured, in the nav bake's BVH.
//!
//! The scene Periscope's raster tools ray-cast, matching Blender's
//! `import_eftpack(..., lod=0, with_textures=False)` except in placement:
//!
//!   * the instance selection of `_Importer._select` with `lod=0`: finite affine, valid mesh id,
//!     active, and LOD 0, ungrouped, or the finest shell its LOD group ships;
//!   * every face of every submesh, whatever its material role, except materials the caller
//!     ignores. Without textures nothing is cut out, so foliage cards and glass are as solid as
//!     walls;
//!   * each instance placed by its exact pack affine, shear included, as the tile renderer
//!     places it. Blender's object matrices drop shear and its importer lifts decals and water
//!     6 mm; neither is reproduced;
//!   * no physics colliders.
//!
//! Faces whose XZ projection is a line are dropped, as in the nav bake: a vertical ray is
//! parallel to them.

use crate::eftpack::{GpuInstance, Pack};
use crate::nav_bake::{Bvh, Tri};
use glam::Vec3;
use std::collections::{HashMap, HashSet};

/// Smallest doubled XZ-projected triangle area kept (the nav bake's `MIN_XZ_AREA2`).
const MIN_XZ_AREA2: f32 = 1.0e-6;

/// `EFT_ORTHO_FAR_LOD_M=<metres>` (opt-in): shells `Pack::far_only_shells` flags at this distance,
/// which Periscope's captures and probes leave out.
pub(crate) fn ortho_far_only(pack: &Pack) -> Option<Vec<bool>> {
    let d: f32 = std::env::var("EFT_ORTHO_FAR_LOD_M").ok()?.trim().parse().ok()?;
    (d > 0.0).then(|| pack.far_only_shells(d, crate::eftpack::GAME_MAX_FOV_DEG))
}

/// Indices of the instances the Blender importer keeps at `lod=0` with no region filter, less
/// [`ortho_far_only`] shells when that is set.
pub(crate) fn lod0_instances(pack: &Pack) -> Vec<usize> {
    let far_only = ortho_far_only(pack);
    let mut finest: HashMap<i32, i32> = HashMap::new();
    for inst in &pack.instances {
        if inst.lod_group >= 0 {
            let e = finest.entry(inst.lod_group).or_insert(inst.lod_index);
            *e = (*e).min(inst.lod_index);
        }
    }
    let keep = |inst: &GpuInstance| {
        inst.affine.iter().all(|v| v.is_finite())
            && (inst.mesh_id as usize) < pack.manifest.meshes.len()
            && !inst.is_inactive()
            && (inst.lod_index == 0
                || inst.lod_index < 0
                || (inst.lod_group >= 0 && finest.get(&inst.lod_group) == Some(&inst.lod_index)))
    };
    (0..pack.instances.len())
        .filter(|&i| keep(&pack.instances[i]) && !far_only.as_ref().is_some_and(|f| f[i]))
        .collect()
}

/// One mesh as the importer builds it: mesh-space positions and its non-degenerate faces with
/// their material ids.
pub(crate) struct ImportedMesh {
    positions: Vec<Vec3>,
    faces: Vec<([u32; 3], u32)>,
}

pub(crate) fn import_mesh(pack: &Pack, mid: usize) -> Option<ImportedMesh> {
    let mesh = &pack.manifest.meshes[mid];
    if mesh.vtx_count == 0 || mesh.idx_count < 3 {
        return None;
    }
    let geom = match pack.mesh_geom(mesh) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("  render-bvh: skipping mesh {} '{}': {e}", mesh.id, mesh.name);
            return None;
        }
    };
    let nv = geom.positions.len();
    let ntri = geom.indices.len() / 3;
    // Faces outside every submesh run take the first submesh's material; a later run overrides
    // an earlier one (`_face_materials`).
    let mut face_slot = vec![0usize; ntri];
    for (slot, sub) in mesh.submeshes.iter().enumerate() {
        let a = ((sub.idx_start / 3) as usize).min(ntri);
        let b = (((sub.idx_start / 3) + (sub.idx_count / 3)) as usize).clamp(a, ntri);
        face_slot[a..b].fill(slot);
    }
    let slot_material = |slot: usize| mesh.submeshes.get(slot).map_or(0, |s| s.material_id);

    let mut faces = Vec::with_capacity(ntri);
    for (f, tri) in geom.indices.chunks_exact(3).enumerate() {
        // Out-of-range indices are clamped, then faces with a repeated corner dropped.
        let t = [0, 1, 2].map(|k| tri[k].min(nv as u32 - 1));
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            continue;
        }
        faces.push((t, slot_material(face_slot[f])));
    }
    if faces.is_empty() {
        return None;
    }
    Some(ImportedMesh { positions: geom.positions.iter().map(|&p| Vec3::from(p)).collect(), faces })
}

/// World positions of one instance of `mesh`.
fn place(mesh: &ImportedMesh, inst: &GpuInstance) -> Vec<Vec3> {
    let affine = inst.affine3a();
    mesh.positions.iter().map(|&p| affine.transform_point3(p)).collect()
}

/// World-space triangles of `instances`, ready for [`Bvh::build`].
pub(crate) fn render_tris(pack: &Pack, instances: &[usize]) -> Vec<Tri> {
    let mut by_mesh: Vec<Vec<usize>> = vec![Vec::new(); pack.manifest.meshes.len()];
    for &i in instances {
        by_mesh[pack.instances[i].mesh_id as usize].push(i);
    }
    let mut tris = Vec::new();
    for (mid, members) in by_mesh.iter().enumerate() {
        if members.is_empty() {
            continue;
        }
        let Some(mesh) = import_mesh(pack, mid) else {
            continue;
        };
        for &i in members {
            instance_tris(&mesh, &pack.instances[i], |t| tris.push(t));
        }
    }
    tris
}

/// Hands each world-space triangle of one instance of `mesh` to `emit`, in face order.
pub(crate) fn instance_tris(mesh: &ImportedMesh, inst: &GpuInstance, mut emit: impl FnMut(Tri)) {
    let world = place(mesh, inst);
    for &(t, mat) in &mesh.faces {
        let (a, b, c) = (world[t[0] as usize], world[t[1] as usize], world[t[2] as usize]);
        let n = (b - a).cross(c - a);
        if n.y.abs() < MIN_XZ_AREA2 {
            continue;
        }
        let mut ny = n.y / n.length();
        if inst.is_mirror() {
            ny = -ny;
        }
        emit(Tri { a, b, c, ny, door: false, mat });
    }
}

/// LOD-0 render geometry, no textures.
pub(crate) struct RenderBvh {
    bvh: Bvh,
}

impl RenderBvh {
    /// The scene without the faces of `ignored` materials.
    pub(crate) fn lod0(pack: &Pack, ignored: &[u32]) -> RenderBvh {
        let instances = lod0_instances(pack);
        let mut tris = render_tris(pack, &instances);
        let before = tris.len();
        if !ignored.is_empty() {
            let ignored: HashSet<u32> = ignored.iter().copied().collect();
            tris.retain(|t| !ignored.contains(&t.mat));
        }
        eprintln!(
            "  render-bvh: {} instances, {} triangles; {} dropped with {} ignored materials",
            instances.len(),
            tris.len(),
            before - tris.len(),
            ignored.len()
        );
        RenderBvh { bvh: Bvh::build(tris) }
    }

    pub(crate) fn triangles(&self) -> usize {
        self.bvh.tris.len()
    }

    /// Lowest Y in `[y_from, y_to]` where the vertical line through (x, z) crosses a triangle.
    pub(crate) fn first_hit_up(&self, x: f32, z: f32, y_from: f32, y_to: f32, stack: &mut Vec<u32>) -> Option<f32> {
        let mut best = f32::INFINITY;
        stack.clear();
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let node = &self.bvh.nodes[ni as usize];
            if x < node.min.x
                || x > node.max.x
                || z < node.min.z
                || z > node.max.z
                || node.max.y < y_from
                || node.min.y > best.min(y_to)
            {
                continue;
            }
            if node.count > 0 {
                let s = node.start as usize;
                for t in &self.bvh.tris[s..s + node.count as usize] {
                    if let Some(y) = vertical_crossing(t, x, z) {
                        if y >= y_from && y <= y_to && y < best {
                            best = y;
                        }
                    }
                }
            } else {
                stack.push(node.start);
                stack.push(node.start + 1);
            }
        }
        best.is_finite().then_some(best)
    }
}

/// Y where the vertical line through (x, z) crosses `t`, edges included, or None.
#[inline]
pub(crate) fn vertical_crossing(t: &Tri, x: f32, z: f32) -> Option<f32> {
    let v0x = t.b.x - t.a.x;
    let v0z = t.b.z - t.a.z;
    let v1x = t.c.x - t.a.x;
    let v1z = t.c.z - t.a.z;
    let den = v0x * v1z - v1x * v0z;
    if den.abs() < 1.0e-12 {
        return None;
    }
    let inv = 1.0 / den;
    let px = x - t.a.x;
    let pz = z - t.a.z;
    let v = (px * v1z - v1x * pz) * inv;
    let w = (v0x * pz - px * v0z) * inv;
    let u = 1.0 - v - w;
    if u < 0.0 || v < 0.0 || w < 0.0 {
        return None;
    }
    Some(u * t.a.y + v * t.b.y + w * t.c.y)
}
