//! render_bvh — the render geometry Periscope's Blender importer loads, in the nav bake's BVH.
//!
//! Periscope's raster tools import a pack into Blender with `import_eftpack(..., lod=0,
//! with_textures=False)` and ray-cast the result. This module reproduces that scene on the CPU so
//! the same questions can be answered without Blender:
//!
//!   * the instance selection of `_Importer._select` with `lod=0`: finite affine, valid mesh id,
//!     active, and LOD 0, ungrouped, or the finest shell its LOD group ships;
//!   * every face of every submesh, whatever its material role. Without textures nothing is cut
//!     out, so foliage cards and glass are as solid as walls;
//!   * the importer's 6 mm lift of decal and water vertices along their normal (`DECAL_LIFT`);
//!   * Blender's instance placement. An object matrix holds only location, rotation and scale,
//!     so `matrix_basis = affine` drops any shear: the importer bakes instances whose skew
//!     exceeds `SHEAR_TOL` into world-space geometry, and every other instance is placed by
//!     Blender's loc/rot/scale round trip ([`blender_basis`]). On Factory one door's 3e-4 skew
//!     moves its edge 7.6 mm, enough to decide whether a ray hits it;
//!   * no physics colliders, which Blender never sees.
//!
//! Periscope's per-region bounds and duplicate-placement filters are left out: a region import
//! keeps every instance a ray inside it can reach, and a duplicate adds no new surface.
//!
//! Faces whose XZ projection is a line are dropped, as in the nav bake: a vertical ray is
//! parallel to them and Blender's ray-triangle test reports no hit.

use crate::eftpack::{GpuInstance, Pack};
use crate::nav_bake::{Bvh, Tri};
use glam::{Affine3A, DMat3, DVec3, Mat3, Vec3};
use std::collections::HashMap;

/// `DECAL_LIFT` in atlas `tools/blender/import_eftpack.py`.
const DECAL_LIFT: f32 = 0.006;
/// `SHEAR_TOL` in the importer: larger column skews are baked into world-space geometry.
const SHEAR_TOL: f64 = 0.02;
/// Smallest doubled XZ-projected triangle area kept (the nav bake's `MIN_XZ_AREA2`).
const MIN_XZ_AREA2: f32 = 1.0e-6;

/// Indices of the instances the Blender importer keeps at `lod=0` with no region filter.
pub(crate) fn blender_lod0_instances(pack: &Pack) -> Vec<usize> {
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
    (0..pack.instances.len()).filter(|&i| keep(&pack.instances[i])).collect()
}

/// One mesh as the importer builds it: mesh-space positions and normals, its non-degenerate
/// faces with their material ids, and which vertices the decal/water lift moves.
struct ImportedMesh {
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    lift: Vec<bool>,
    faces: Vec<([u32; 3], u32)>,
}

/// The importer's normalised vertex normal, +Z where it has no length.
fn unit_normal(n: Vec3) -> Vec3 {
    let len = n.length();
    if len < 1.0e-8 {
        Vec3::Z
    } else {
        n / len
    }
}

fn import_mesh(pack: &Pack, mid: usize) -> Option<ImportedMesh> {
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
    let lifted_role = |material: u32| {
        pack.materials
            .get(material as usize)
            .is_some_and(|m| m.role == "decal" || m.role == "water")
    };

    let mut lift = vec![false; nv];
    let mut faces = Vec::with_capacity(ntri);
    for (f, tri) in geom.indices.chunks_exact(3).enumerate() {
        // Out-of-range indices are clamped, then faces with a repeated corner dropped.
        let t = [0, 1, 2].map(|k| tri[k].min(nv as u32 - 1));
        if t[0] == t[1] || t[1] == t[2] || t[0] == t[2] {
            continue;
        }
        let material = slot_material(face_slot[f]);
        if lifted_role(material) {
            for &v in &t {
                lift[v as usize] = true;
            }
        }
        faces.push((t, material));
    }
    if faces.is_empty() {
        return None;
    }
    Some(ImportedMesh {
        positions: geom.positions.iter().map(|&p| Vec3::from(p)).collect(),
        normals: geom.normals.iter().map(|&n| Vec3::from(n)).collect(),
        lift,
        faces,
    })
}

/// The importer's `_classify_shear`: true where the affine is baked into world-space geometry.
fn baked_by_importer(a: &[f32; 12]) -> bool {
    let cols = [0, 1, 2].map(|c| DVec3::new(a[c] as f64, a[4 + c] as f64, a[8 + c] as f64));
    let len = cols.map(|c| c.length());
    let lmax = len[0].max(len[1]).max(len[2]);
    let lmin = len[0].min(len[1]).min(len[2]);
    if lmax <= 1.0e-12 || lmin <= lmax * 1.0e-6 {
        return true;
    }
    let u = [0, 1, 2].map(|i| cols[i] / len[i]);
    let skew = u[0].dot(u[1]).abs().max(u[0].dot(u[2]).abs()).max(u[1].dot(u[2]).abs());
    skew > SHEAR_TOL
}

/// BLI `normalize_v3_v3`: the unit vector and the length, zero below 1e-35 squared.
fn blender_normalize(v: Vec3) -> (Vec3, f32) {
    let d = v.dot(v);
    if d > 1.0e-35 {
        let d = d.sqrt();
        (v * (1.0 / d), d)
    } else {
        (Vec3::ZERO, 0.0)
    }
}

/// The object matrix Blender holds after `obj.matrix_basis = affine`: `mat4_to_loc_rot_size`,
/// `mat3_normalized_to_quat`, `quat_to_eulO` (XYZ) and `BKE_object_to_mat4`, with no delta
/// transforms. Matrices are indexed `m[column][row]` as in Blender's C code.
pub(crate) fn blender_basis(a: &[f32; 12]) -> Affine3A {
    let mut rot = [[0f32; 3]; 3];
    let mut size = [0f32; 3];
    for c in 0..3 {
        let (unit, len) = blender_normalize(Vec3::new(a[c], a[4 + c], a[8 + c]));
        rot[c] = unit.to_array();
        size[c] = len;
    }
    let det = Mat3::from_cols_array_2d(&rot).determinant();
    if det < 0.0 {
        for c in 0..3 {
            rot[c] = rot[c].map(|v| -v);
            size[c] = -size[c];
        }
    }
    if !Mat3::from_cols_array_2d(&rot).determinant().is_finite() {
        rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    let q = mat3_normalized_to_quat_fast(&rot);
    let m = quat_to_mat3(&q);
    let eul = mat3_normalized_to_eul_xyz(&m);
    let r = eul_xyz_to_mat3(&eul);
    let cols = [0, 1, 2].map(|c| Vec3::from_array(r[c]) * size[c]);
    Affine3A::from_mat3_translation(Mat3::from_cols(cols[0], cols[1], cols[2]), Vec3::new(a[3], a[7], a[11]))
}

/// BLI `mat3_normalized_to_quat_fast`, `[w, x, y, z]`.
fn mat3_normalized_to_quat_fast(m: &[[f32; 3]; 3]) -> [f32; 4] {
    let mut q = [0f32; 4];
    if m[2][2] < 0.0 {
        if m[0][0] > m[1][1] {
            let trace = 1.0 + m[0][0] - m[1][1] - m[2][2];
            let mut s = 2.0 * trace.sqrt();
            if m[1][2] < m[2][1] {
                s = -s;
            }
            q[1] = 0.25 * s;
            s = 1.0 / s;
            q[0] = (m[1][2] - m[2][1]) * s;
            q[2] = (m[0][1] + m[1][0]) * s;
            q[3] = (m[2][0] + m[0][2]) * s;
            if trace == 1.0 && q[0] == 0.0 && q[2] == 0.0 && q[3] == 0.0 {
                q[1] = 1.0;
            }
        } else {
            let trace = 1.0 - m[0][0] + m[1][1] - m[2][2];
            let mut s = 2.0 * trace.sqrt();
            if m[2][0] < m[0][2] {
                s = -s;
            }
            q[2] = 0.25 * s;
            s = 1.0 / s;
            q[0] = (m[2][0] - m[0][2]) * s;
            q[1] = (m[0][1] + m[1][0]) * s;
            q[3] = (m[1][2] + m[2][1]) * s;
            if trace == 1.0 && q[0] == 0.0 && q[1] == 0.0 && q[3] == 0.0 {
                q[2] = 1.0;
            }
        }
    } else if m[0][0] < -m[1][1] {
        let trace = 1.0 - m[0][0] - m[1][1] + m[2][2];
        let mut s = 2.0 * trace.sqrt();
        if m[0][1] < m[1][0] {
            s = -s;
        }
        q[3] = 0.25 * s;
        s = 1.0 / s;
        q[0] = (m[0][1] - m[1][0]) * s;
        q[1] = (m[2][0] + m[0][2]) * s;
        q[2] = (m[1][2] + m[2][1]) * s;
        if trace == 1.0 && q[0] == 0.0 && q[1] == 0.0 && q[2] == 0.0 {
            q[3] = 1.0;
        }
    } else {
        let trace = 1.0 + m[0][0] + m[1][1] + m[2][2];
        let mut s = 2.0 * trace.sqrt();
        q[0] = 0.25 * s;
        s = 1.0 / s;
        q[1] = (m[1][2] - m[2][1]) * s;
        q[2] = (m[2][0] - m[0][2]) * s;
        q[3] = (m[0][1] - m[1][0]) * s;
        if trace == 1.0 && q[1] == 0.0 && q[2] == 0.0 && q[3] == 0.0 {
            q[0] = 1.0;
        }
    }
    let len2 = q.iter().map(|v| v * v).sum::<f32>();
    if (len2 as f64 - 1.0).abs() >= 0.0002 * 3.0 {
        let len = len2.sqrt();
        if len != 0.0 {
            q = q.map(|v| v / len);
        }
    }
    q
}

/// BLI `quat_to_mat3`: no normalisation, so a near-unit quaternion gives a near-orthonormal matrix.
fn quat_to_mat3(q: &[f32; 4]) -> [[f32; 3]; 3] {
    let s = std::f64::consts::SQRT_2;
    let (q0, q1, q2, q3) = (s * q[0] as f64, s * q[1] as f64, s * q[2] as f64, s * q[3] as f64);
    let (qda, qdb, qdc) = (q0 * q1, q0 * q2, q0 * q3);
    let (qaa, qab, qac) = (q1 * q1, q1 * q2, q1 * q3);
    let (qbb, qbc, qcc) = (q2 * q2, q2 * q3, q3 * q3);
    [
        [(1.0 - qbb - qcc) as f32, (qdc + qab) as f32, (-qdb + qac) as f32],
        [(-qdc + qab) as f32, (1.0 - qaa - qcc) as f32, (qda + qbc) as f32],
        [(qdb + qac) as f32, (-qda + qbc) as f32, (1.0 - qaa - qbb) as f32],
    ]
}

/// BLI `mat3_normalized_to_eulO` for the XYZ order.
fn mat3_normalized_to_eul_xyz(m: &[[f32; 3]; 3]) -> [f32; 3] {
    let cy = m[0][0].hypot(m[0][1]);
    let (e1, e2) = if cy > 0.0000375 {
        (
            [m[1][2].atan2(m[2][2]), (-m[0][2]).atan2(cy), m[0][1].atan2(m[0][0])],
            [(-m[1][2]).atan2(-m[2][2]), (-m[0][2]).atan2(-cy), (-m[0][1]).atan2(-m[0][0])],
        )
    } else {
        let e = [(-m[2][1]).atan2(m[1][1]), (-m[0][2]).atan2(cy), 0.0];
        (e, e)
    };
    let d1 = e1[0].abs() + e1[1].abs() + e1[2].abs();
    let d2 = e2[0].abs() + e2[1].abs() + e2[2].abs();
    if d1 > d2 {
        e2
    } else {
        e1
    }
}

/// BLI `eulO_to_mat3` for the XYZ order.
fn eul_xyz_to_mat3(e: &[f32; 3]) -> [[f32; 3]; 3] {
    let (ti, tj, th) = (e[0] as f64, e[1] as f64, e[2] as f64);
    let (ci, cj, ch) = (ti.cos(), tj.cos(), th.cos());
    let (si, sj, sh) = (ti.sin(), tj.sin(), th.sin());
    let (cc, cs, sc, ss) = (ci * ch, ci * sh, si * ch, si * sh);
    let mut m = [[0f32; 3]; 3];
    m[0][0] = (cj * ch) as f32;
    m[1][0] = (sj * sc - cs) as f32;
    m[2][0] = (sj * cc + ss) as f32;
    m[0][1] = (cj * sh) as f32;
    m[1][1] = (sj * ss + cc) as f32;
    m[2][1] = (sj * cs - sc) as f32;
    m[0][2] = (-sj) as f32;
    m[1][2] = (cj * si) as f32;
    m[2][2] = (cj * ci) as f32;
    m
}

/// World positions of one instance of `mesh` as the importer places them.
fn place(mesh: &ImportedMesh, inst: &GpuInstance) -> Vec<Vec3> {
    let a = &inst.affine;
    if baked_by_importer(a) {
        // `_baked_mesh`: geometry to world in double precision, normals by the inverse
        // transpose, then the lift in world space.
        let m3 = DMat3::from_cols(
            DVec3::new(a[0] as f64, a[4] as f64, a[8] as f64),
            DVec3::new(a[1] as f64, a[5] as f64, a[9] as f64),
            DVec3::new(a[2] as f64, a[6] as f64, a[10] as f64),
        );
        let t = DVec3::new(a[3] as f64, a[7] as f64, a[11] as f64);
        let normal_matrix = m3.inverse().transpose();
        let normal_matrix = if normal_matrix.is_finite() { normal_matrix } else { m3 };
        mesh.positions
            .iter()
            .enumerate()
            .map(|(v, &p)| {
                let world = (m3 * p.as_dvec3() + t).as_vec3();
                if mesh.lift[v] {
                    world + unit_normal((normal_matrix * mesh.normals[v].as_dvec3()).as_vec3()) * DECAL_LIFT
                } else {
                    world
                }
            })
            .collect()
    } else {
        let basis = blender_basis(a);
        mesh.positions
            .iter()
            .enumerate()
            .map(|(v, &p)| {
                let local = if mesh.lift[v] { p + unit_normal(mesh.normals[v]) * DECAL_LIFT } else { p };
                basis.transform_point3(local)
            })
            .collect()
    }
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
            let inst = &pack.instances[i];
            let world = place(&mesh, inst);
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
                tris.push(Tri { a, b, c, ny, door: false, mat });
            }
        }
    }
    tris
}

/// The Blender coverage probe's scene: LOD-0 render geometry, no textures.
pub(crate) struct RenderBvh {
    bvh: Bvh,
}

impl RenderBvh {
    pub(crate) fn blender_lod0(pack: &Pack) -> RenderBvh {
        let instances = blender_lod0_instances(pack);
        let tris = render_tris(pack, &instances);
        eprintln!("  render-bvh: {} instances, {} triangles", instances.len(), tris.len());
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
fn vertical_crossing(t: &Tri, x: f32, z: f32) -> Option<f32> {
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
