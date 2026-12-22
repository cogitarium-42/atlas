//! World-space triangles and the median-split BVH the nav bake, the lighting bake and the
//! render-geometry probes cast vertical rays against.

use glam::Vec3;
use rayon::prelude::*;

/// Largest leaf of a BVH built by [`Bvh::build`].
pub const LEAF_MAX: usize = 4;

/// One world-space triangle.
#[derive(Clone, Copy)]
pub struct Tri {
    pub a: Vec3,
    pub b: Vec3,
    pub c: Vec3,
    /// Normalised world-space normal Y (sign-corrected for mirror instances).
    pub ny: f32,
    /// Belongs to a DOOR-tagged mesh/root → transparent to the cast + stamps the door footprint.
    pub door: bool,
    /// Belongs to a terrain mesh or the terrain's collider.
    pub terrain: bool,
    /// SubMesh.material_id of the face — the `sh_bake` diffuse bounce reads it to look up per-material
    /// albedo/emissive. `nav_bake` never reads it (it just travels with the tri through the BVH).
    pub mat: u32,
}

// ---- BVH (median-split over XZ, for vertical-ray queries) -------------------------------------

/// One BVH node: its bounds and either its triangles or its children.
#[derive(Clone, Copy)]
pub struct BvhNode {
    pub min: Vec3,
    pub max: Vec3,
    /// Leaf (count>0): tris[start..start+count]. Internal (count==0): children at start, start+1.
    pub start: u32,
    pub count: u32,
}

/// Triangles reordered into leaf order, and the nodes over them; node 0 is the root.
pub struct Bvh {
    pub nodes: Vec<BvhNode>,
    pub tris: Vec<Tri>,
}

impl Bvh {
    /// A BVH split on X or Z only, for vertical rays.
    pub fn build(tris: Vec<Tri>) -> Bvh {
        Self::build_axes(tris, false, LEAF_MAX)
    }

    /// `with_y` also lets a node split on Y when that is its widest extent: for rays in every
    /// direction (the SH bake). Without it, splits are on X or Z only, best for vertical columns.
    /// `leaf_max` bounds a leaf's triangles; the node count halves each time it doubles.
    pub fn build_axes(tris: Vec<Tri>, with_y: bool, leaf_max: usize) -> Bvh {
        let leaf_max = leaf_max.max(1);
        let n = tris.len();
        if n == 0 {
            return Bvh {
                nodes: vec![BvhNode {
                    min: Vec3::ZERO,
                    max: Vec3::ZERO,
                    start: 0,
                    count: 0,
                }],
                tris,
            };
        }
        // Per-triangle centroid XZ for split ordering.
        let cx: Vec<f32> = tris.par_iter().map(|t| (t.a.x + t.b.x + t.c.x) / 3.0).collect();
        let cz: Vec<f32> = tris.par_iter().map(|t| (t.a.z + t.b.z + t.c.z) / 3.0).collect();
        let cy: Vec<f32> = if with_y {
            tris.par_iter().map(|t| (t.a.y + t.b.y + t.c.y) / 3.0).collect()
        } else {
            Vec::new()
        };
        let mut idx: Vec<u32> = (0..n as u32).into_par_iter().collect();

        // Every split is at the midpoint of its range, so the tree's shape, and with it each
        // node's index and range, depends only on `n`. Lay it out first in the order a serial
        // depth-first build allocates nodes (children of a node at consecutive indices, right
        // subtree visited first), then fill bounds and partition subtrees in parallel.
        let mut nodes: Vec<BvhNode> = Vec::with_capacity(2 * (n / leaf_max).max(1) + 8);
        nodes.push(BvhNode { min: Vec3::ZERO, max: Vec3::ZERO, start: 0, count: 0 });
        let mut stack: Vec<(usize, usize, usize)> = vec![(0usize, 0usize, n)];
        while let Some((node, lo, hi)) = stack.pop() {
            let count = hi - lo;
            if count <= leaf_max {
                nodes[node].start = lo as u32;
                nodes[node].count = count as u32;
                continue;
            }
            let mid = (lo + hi) / 2;
            let l = nodes.len();
            nodes.push(BvhNode { min: Vec3::ZERO, max: Vec3::ZERO, start: 0, count: 0 });
            nodes.push(BvhNode { min: Vec3::ZERO, max: Vec3::ZERO, start: 0, count: 0 });
            nodes[node].start = l as u32;
            stack.push((l, lo, mid));
            stack.push((l + 1, mid, hi));
        }

        let shape_starts: Vec<u32> = nodes.iter().map(|n| n.start).collect();
        let shape_leaf: Vec<bool> = nodes.iter().map(|n| n.count > 0).collect();
        struct Out(*mut BvhNode);
        unsafe impl Sync for Out {}
        let out = Out(nodes.as_mut_ptr());

        // Writes only nodes[node] and recurses into disjoint subtrees and disjoint idx ranges.
        fn fill(
            node: usize,
            idx: &mut [u32],
            tris: &[Tri],
            cx: &[f32],
            cz: &[f32],
            cy: &[f32],
            starts: &[u32],
            leaf: &[bool],
            out: &Out,
        ) {
            let (mn, mx) = if idx.len() >= 1 << 16 {
                idx.par_iter()
                    .fold(
                        || (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                        |(mn, mx), &ti| {
                            let t = &tris[ti as usize];
                            (mn.min(t.a).min(t.b).min(t.c), mx.max(t.a).max(t.b).max(t.c))
                        },
                    )
                    .reduce(
                        || (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
                        |a, b| (a.0.min(b.0), a.1.max(b.1)),
                    )
            } else {
                let mut mn = Vec3::splat(f32::INFINITY);
                let mut mx = Vec3::splat(f32::NEG_INFINITY);
                for &ti in idx.iter() {
                    let t = &tris[ti as usize];
                    mn = mn.min(t.a).min(t.b).min(t.c);
                    mx = mx.max(t.a).max(t.b).max(t.c);
                }
                (mn, mx)
            };
            unsafe {
                (*out.0.add(node)).min = mn;
                (*out.0.add(node)).max = mx;
            }
            if leaf[node] {
                return;
            }
            // Split on the wider of X/Z (the axes that matter for vertical-ray XZ pruning), or on
            // Y when it is given and wider than both.
            let (ex, ey, ez) = (mx.x - mn.x, mx.y - mn.y, mx.z - mn.z);
            let keys = if !cy.is_empty() && ey > ex && ey > ez {
                cy
            } else if ex >= ez {
                cx
            } else {
                cz
            };
            let key = |ti: u32| -> f32 { keys[ti as usize] };
            let mid = idx.len() / 2;
            idx.select_nth_unstable_by(mid, |&x, &y| key(x).total_cmp(&key(y)));
            let (a, b) = idx.split_at_mut(mid);
            let l = starts[node] as usize;
            if a.len() + b.len() >= 1 << 12 {
                rayon::join(
                    || fill(l, a, tris, cx, cz, cy, starts, leaf, out),
                    || fill(l + 1, b, tris, cx, cz, cy, starts, leaf, out),
                );
            } else {
                fill(l, a, tris, cx, cz, cy, starts, leaf, out);
                fill(l + 1, b, tris, cx, cz, cy, starts, leaf, out);
            }
        }
        fill(0, &mut idx, &tris, &cx, &cz, &cy, &shape_starts, &shape_leaf, &out);

        // Reorder triangles into leaf (idx) order so leaf ranges index `tris` directly.
        let tris_ordered: Vec<Tri> = idx.par_iter().map(|&i| tris[i as usize]).collect();
        Bvh {
            nodes,
            tris: tris_ordered,
        }
    }
}
