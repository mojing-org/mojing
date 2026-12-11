//! Flat, cache-friendly CPU Bounding Volume Hierarchy (SAH BVH) and Möller–Trumbore
//! ray-triangle intersection for exact local-space mesh raycasting (`FR-001`, `NFR-002`).

use glam::{Vec2, Vec3};

use crate::geometry::GeometryData;
use crate::math::{Aabb, Ray};

/// Single node in a flat binary BVH array (`32` bytes).
///
/// - When `tri_count > 0`, this is a leaf node covering `tri_indices[left_or_first..left_or_first + tri_count]`.
/// - When `tri_count == 0`, this is an internal node whose left child is at `left_or_first` and
///   right child is at `left_or_first + 1`.
#[derive(Debug, Copy, Clone)]
pub struct BvhNode {
    /// Axis-aligned bounding box minimum corner.
    pub aabb_min: Vec3,
    /// Left child node index (internal) or first triangle index (leaf).
    pub left_or_first: u32,
    /// Axis-aligned bounding box maximum corner.
    pub aabb_max: Vec3,
    /// Triangle count (`0` for internal nodes, `> 0` for leaves).
    pub tri_count: u32,
}

/// Exact local-space ray-triangle intersection returned by [`GeometryBvh::intersect_ray`].
#[derive(Debug, Copy, Clone)]
pub struct LocalRayHit {
    /// Ray parameter `t` along the input local-space ray.
    pub distance: f32,
    /// Local-space intersection point.
    pub point: Vec3,
    /// Barycentrically interpolated unit surface normal in local space.
    pub normal: Vec3,
    /// Barycentrically interpolated UV coordinates.
    pub uv: Vec2,
    /// Original triangle index (`indices[triangle_index * 3 .. +3]`).
    pub triangle_index: u32,
}

/// Cached SAH Bounding Volume Hierarchy built over a [`GeometryData`] triangle mesh.
#[derive(Debug, Clone)]
pub struct GeometryBvh {
    nodes: Vec<BvhNode>,
    tri_indices: Vec<u32>,
    positions: Vec<Vec3>,
    normals: Vec<Vec3>,
    uvs: Vec<Vec2>,
    indices: Vec<u32>,
    bounds: Aabb,
}

impl GeometryBvh {
    /// Maximum triangle count per leaf node before splitting via binned SAH.
    const LEAF_MAX_TRIS: usize = 4;
    /// Number of SAH spatial bins evaluated along each axis during splits.
    const SAH_BINS: usize = 8;

    /// Builds a flat binned-SAH BVH (8 bins per axis) over `geometry`'s triangles.
    pub fn build(geometry: &GeometryData) -> Self {
        let positions: Vec<Vec3> = geometry
            .vertices
            .iter()
            .map(|v| Vec3::from_array(v.position))
            .collect();
        let normals: Vec<Vec3> = geometry
            .vertices
            .iter()
            .map(|v| Vec3::from_array(v.normal))
            .collect();
        let uvs: Vec<Vec2> = geometry
            .vertices
            .iter()
            .map(|v| Vec2::from_array(v.uv))
            .collect();
        let indices = geometry.indices.clone();
        let tri_count = indices.len() / 3;

        if tri_count == 0 {
            return Self {
                nodes: Vec::new(),
                tri_indices: Vec::new(),
                positions,
                normals,
                uvs,
                indices,
                bounds: Aabb::empty(),
            };
        }

        // Precompute per-triangle centroids and AABBs once for O(N log N) binned SAH splitting.
        let mut centroids = Vec::with_capacity(tri_count);
        let mut tri_mins = Vec::with_capacity(tri_count);
        let mut tri_maxs = Vec::with_capacity(tri_count);
        let mut root_min = Vec3::splat(f32::INFINITY);
        let mut root_max = Vec3::splat(f32::NEG_INFINITY);

        for t in 0..tri_count {
            let i0 = indices[t * 3] as usize;
            let i1 = indices[t * 3 + 1] as usize;
            let i2 = indices[t * 3 + 2] as usize;
            let v0 = positions[i0];
            let v1 = positions[i1];
            let v2 = positions[i2];
            let mn = v0.min(v1).min(v2);
            let mx = v0.max(v1).max(v2);
            root_min = root_min.min(mn);
            root_max = root_max.max(mx);
            tri_mins.push(mn);
            tri_maxs.push(mx);
            centroids.push((v0 + v1 + v2) * (1.0 / 3.0));
        }

        let mut tri_indices: Vec<u32> = (0..tri_count as u32).collect();
        let mut nodes = Vec::with_capacity(tri_count * 2);
        nodes.push(BvhNode {
            aabb_min: root_min,
            left_or_first: 0,
            aabb_max: root_max,
            tri_count: tri_count as u32,
        });

        Self::subdivide(
            0,
            &mut nodes,
            &mut tri_indices,
            &centroids,
            &tri_mins,
            &tri_maxs,
        );

        Self {
            nodes,
            tri_indices,
            positions,
            normals,
            uvs,
            indices,
            bounds: Aabb {
                min: root_min,
                max: root_max,
            },
        }
    }

    /// Recursively splits `node_idx` into two contiguous child nodes (`left`, `left + 1`) using
    /// an 8-bin Surface Area Heuristic across X/Y/Z axes.
    fn subdivide(
        node_idx: usize,
        nodes: &mut Vec<BvhNode>,
        tri_indices: &mut [u32],
        centroids: &[Vec3],
        tri_mins: &[Vec3],
        tri_maxs: &[Vec3],
    ) {
        let first = nodes[node_idx].left_or_first as usize;
        let count = nodes[node_idx].tri_count as usize;
        if count <= Self::LEAF_MAX_TRIS {
            return;
        }

        // Compute centroid bounds for binning.
        let mut cmin = Vec3::splat(f32::INFINITY);
        let mut cmax = Vec3::splat(f32::NEG_INFINITY);
        for &tid in &tri_indices[first..first + count] {
            let c = centroids[tid as usize];
            cmin = cmin.min(c);
            cmax = cmax.max(c);
        }

        let parent_extent = (nodes[node_idx].aabb_max - nodes[node_idx].aabb_min).max(Vec3::ZERO);
        let parent_area = surface_area(parent_extent);
        let leaf_cost = count as f32 * parent_area;

        let mut best_axis = 0usize;
        let mut best_split_pos = 0.0f32;
        let mut best_cost = f32::INFINITY;

        for axis in 0..3 {
            let min_c = cmin[axis];
            let max_c = cmax[axis];
            let span = max_c - min_c;
            if span < 1e-6 {
                continue;
            }

            let mut bin_counts = [0u32; Self::SAH_BINS];
            let mut bin_mins = [Vec3::splat(f32::INFINITY); Self::SAH_BINS];
            let mut bin_maxs = [Vec3::splat(f32::NEG_INFINITY); Self::SAH_BINS];
            let scale = Self::SAH_BINS as f32 / span;

            for &tid in &tri_indices[first..first + count] {
                let ti = tid as usize;
                let bin =
                    (((centroids[ti][axis] - min_c) * scale) as usize).min(Self::SAH_BINS - 1);
                bin_counts[bin] += 1;
                bin_mins[bin] = bin_mins[bin].min(tri_mins[ti]);
                bin_maxs[bin] = bin_maxs[bin].max(tri_maxs[ti]);
            }

            // Prefix/suffix sweeps compute exact SAH cost for all `SAH_BINS - 1` split planes.
            let mut left_areas = [0.0f32; Self::SAH_BINS - 1];
            let mut left_counts = [0u32; Self::SAH_BINS - 1];
            let mut lmin = Vec3::splat(f32::INFINITY);
            let mut lmax = Vec3::splat(f32::NEG_INFINITY);
            let mut lsum = 0u32;
            for i in 0..(Self::SAH_BINS - 1) {
                lsum += bin_counts[i];
                left_counts[i] = lsum;
                if bin_counts[i] > 0 {
                    lmin = lmin.min(bin_mins[i]);
                    lmax = lmax.max(bin_maxs[i]);
                }
                left_areas[i] = if lsum > 0 {
                    surface_area((lmax - lmin).max(Vec3::ZERO))
                } else {
                    0.0
                };
            }

            let mut rmin = Vec3::splat(f32::INFINITY);
            let mut rmax = Vec3::splat(f32::NEG_INFINITY);
            let mut rsum = 0u32;
            for i in (0..(Self::SAH_BINS - 1)).rev() {
                let b = i + 1;
                rsum += bin_counts[b];
                if bin_counts[b] > 0 {
                    rmin = rmin.min(bin_mins[b]);
                    rmax = rmax.max(bin_maxs[b]);
                }
                if left_counts[i] == 0 || rsum == 0 {
                    continue;
                }
                let r_area = surface_area((rmax - rmin).max(Vec3::ZERO));
                let cost = left_counts[i] as f32 * left_areas[i] + rsum as f32 * r_area;
                if cost < best_cost {
                    best_cost = cost;
                    best_axis = axis;
                    best_split_pos = min_c + ((i + 1) as f32 / Self::SAH_BINS as f32) * span;
                }
            }
        }

        // Stop splitting if no split improves upon leaf cost (or all centroids collapsed).
        if !best_cost.is_finite() || best_cost >= leaf_cost {
            return;
        }

        // In-place Hoare partition around `best_split_pos`.
        let mut i = first;
        let mut j = first + count - 1;
        while i <= j {
            if centroids[tri_indices[i] as usize][best_axis] < best_split_pos {
                i += 1;
            } else {
                tri_indices.swap(i, j);
                if j == 0 {
                    break;
                }
                j -= 1;
            }
        }

        let left_count = i - first;
        if left_count == 0 || left_count == count {
            return;
        }
        let right_first = i;
        let right_count = count - left_count;

        let compute_bounds = |slice: &[u32]| {
            let mut mn = Vec3::splat(f32::INFINITY);
            let mut mx = Vec3::splat(f32::NEG_INFINITY);
            for &tid in slice {
                mn = mn.min(tri_mins[tid as usize]);
                mx = mx.max(tri_maxs[tid as usize]);
            }
            (mn, mx)
        };
        let (lmin, lmax) = compute_bounds(&tri_indices[first..first + left_count]);
        let (rmin, rmax) = compute_bounds(&tri_indices[right_first..right_first + right_count]);

        let left_idx = nodes.len();
        nodes.push(BvhNode {
            aabb_min: lmin,
            left_or_first: first as u32,
            aabb_max: lmax,
            tri_count: left_count as u32,
        });
        nodes.push(BvhNode {
            aabb_min: rmin,
            left_or_first: right_first as u32,
            aabb_max: rmax,
            tri_count: right_count as u32,
        });

        nodes[node_idx].left_or_first = left_idx as u32;
        nodes[node_idx].tri_count = 0;

        Self::subdivide(left_idx, nodes, tri_indices, centroids, tri_mins, tri_maxs);
        Self::subdivide(
            left_idx + 1,
            nodes,
            tri_indices,
            centroids,
            tri_mins,
            tri_maxs,
        );
    }

    /// Returns the local-space AABB enclosing the entire mesh.
    pub fn bounds(&self) -> Aabb {
        self.bounds
    }

    /// Returns the number of BVH nodes allocated.
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Intersects `local_ray` against the BVH up to `max_distance`, returning the closest hit.
    pub fn intersect_ray(&self, local_ray: Ray, max_distance: f32) -> Option<LocalRayHit> {
        if self.nodes.is_empty() || max_distance <= 0.0 {
            return None;
        }

        let inv_dir = Vec3::new(
            if local_ray.direction.x.abs() > 1e-12 {
                1.0 / local_ray.direction.x
            } else {
                f32::copysign(1e12, local_ray.direction.x)
            },
            if local_ray.direction.y.abs() > 1e-12 {
                1.0 / local_ray.direction.y
            } else {
                f32::copysign(1e12, local_ray.direction.y)
            },
            if local_ray.direction.z.abs() > 1e-12 {
                1.0 / local_ray.direction.z
            } else {
                f32::copysign(1e12, local_ray.direction.z)
            },
        );

        let root = &self.nodes[0];
        intersect_ray_aabb(
            local_ray,
            inv_dir,
            root.aabb_min,
            root.aabb_max,
            max_distance,
        )?;

        let mut stack = [0usize; 64];
        let mut sp = 0usize;
        stack[sp] = 0;
        sp += 1;

        let mut closest_t = max_distance;
        let mut best: Option<(u32, f32, f32)> = None; // (triangle_index, u, v)

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp]];
            if node.tri_count > 0 {
                let first = node.left_or_first as usize;
                let end = first + node.tri_count as usize;
                for &tri_idx in &self.tri_indices[first..end] {
                    let base = (tri_idx as usize) * 3;
                    let v0 = self.positions[self.indices[base] as usize];
                    let v1 = self.positions[self.indices[base + 1] as usize];
                    let v2 = self.positions[self.indices[base + 2] as usize];
                    if let Some((t, u, v)) =
                        intersect_ray_triangle(local_ray, v0, v1, v2, closest_t)
                    {
                        closest_t = t;
                        best = Some((tri_idx, u, v));
                    }
                }
            } else {
                let left_idx = node.left_or_first as usize;
                let right_idx = left_idx + 1;
                let l_node = &self.nodes[left_idx];
                let r_node = &self.nodes[right_idx];
                let t_left = intersect_ray_aabb(
                    local_ray,
                    inv_dir,
                    l_node.aabb_min,
                    l_node.aabb_max,
                    closest_t,
                );
                let t_right = intersect_ray_aabb(
                    local_ray,
                    inv_dir,
                    r_node.aabb_min,
                    r_node.aabb_max,
                    closest_t,
                );
                // Push the farther child first so the nearer child is popped & pruned first.
                match (t_left, t_right) {
                    (Some(tl), Some(tr)) => {
                        if tl < tr {
                            if sp < stack.len() {
                                stack[sp] = right_idx;
                                sp += 1;
                            }
                            if sp < stack.len() {
                                stack[sp] = left_idx;
                                sp += 1;
                            }
                        } else {
                            if sp < stack.len() {
                                stack[sp] = left_idx;
                                sp += 1;
                            }
                            if sp < stack.len() {
                                stack[sp] = right_idx;
                                sp += 1;
                            }
                        }
                    }
                    (Some(_), None) => {
                        if sp < stack.len() {
                            stack[sp] = left_idx;
                            sp += 1;
                        }
                    }
                    (None, Some(_)) => {
                        if sp < stack.len() {
                            stack[sp] = right_idx;
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }

        let (tri_idx, u, v) = best?;
        let w = 1.0 - u - v;
        let base = (tri_idx as usize) * 3;
        let i0 = self.indices[base] as usize;
        let i1 = self.indices[base + 1] as usize;
        let i2 = self.indices[base + 2] as usize;

        let normal = (self.normals[i0] * w + self.normals[i1] * u + self.normals[i2] * v)
            .normalize_or(Vec3::Y);
        let uv = self.uvs[i0] * w + self.uvs[i1] * u + self.uvs[i2] * v;

        Some(LocalRayHit {
            distance: closest_t,
            point: local_ray.at(closest_t),
            normal,
            uv,
            triangle_index: tri_idx,
        })
    }
}

#[inline]
fn surface_area(extent: Vec3) -> f32 {
    2.0 * (extent.x * extent.y + extent.y * extent.z + extent.z * extent.x)
}

/// Fast slab-method Ray-AABB intersection returning `Some(t_near)` if the ray enters `[0, max_t]`.
#[inline]
pub fn intersect_ray_aabb(
    ray: Ray,
    inv_dir: Vec3,
    min: Vec3,
    max: Vec3,
    max_t: f32,
) -> Option<f32> {
    let t0 = (min - ray.origin) * inv_dir;
    let t1 = (max - ray.origin) * inv_dir;
    let tmin = t0.min(t1).max_element().max(0.0);
    let tmax = t0.max(t1).min_element().min(max_t);
    if tmax >= tmin { Some(tmin) } else { None }
}

/// Möller–Trumbore ray-triangle intersection returning `(t, bary_u, bary_v)` where
/// `bary_w = 1 - u - v`, `p = w*v0 + u*v1 + v*v2`.
#[inline]
pub fn intersect_ray_triangle(
    ray: Ray,
    v0: Vec3,
    v1: Vec3,
    v2: Vec3,
    max_t: f32,
) -> Option<(f32, f32, f32)> {
    let e1 = v1 - v0;
    let e2 = v2 - v0;
    let h = ray.direction.cross(e2);
    let det = e1.dot(h);
    if det.abs() < 1e-8 {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = ray.origin - v0;
    let u = inv_det * s.dot(h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = s.cross(e1);
    let v = inv_det * ray.direction.dot(q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let t = inv_det * e2.dot(q);
    if t > 1e-6 && t <= max_t {
        Some((t, u, v))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn bvh_hits_single_triangle_with_exact_barycentric_normal_and_uv() {
        let geo = GeometryData::from_attributes(
            &[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            Some(&[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
            Some(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
            None,
            Some(&[0, 1, 2]),
        )
        .unwrap();
        let bvh = GeometryBvh::build(&geo);

        let ray = Ray::new(Vec3::new(0.5, 0.5, 5.0), Vec3::NEG_Z);
        let hit = bvh
            .intersect_ray(ray, 100.0)
            .expect("ray must hit triangle");
        assert!((hit.distance - 5.0).abs() < 1e-5);
        assert!((hit.point - Vec3::new(0.5, 0.5, 0.0)).length() < 1e-5);
        assert!((hit.normal - Vec3::Z).length() < 1e-5);
        assert!((hit.uv - Vec2::new(0.25, 0.25)).length() < 1e-5);
        assert_eq!(hit.triangle_index, 0);

        // Max distance strictly shorter than 5.0 must reject the hit.
        assert!(bvh.intersect_ray(ray, 4.9).is_none());

        // Ray outside triangle must miss.
        let miss_ray = Ray::new(Vec3::new(1.5, 1.5, 5.0), Vec3::NEG_Z);
        assert!(bvh.intersect_ray(miss_ray, 100.0).is_none());
    }

    #[test]
    fn bvh_finds_closest_triangle_across_overlapping_planes_and_handles_empty() {
        // Two parallel triangles at z = -5 and z = -2; ray from z = 0 down -Z must hit z = -2.
        let geo = GeometryData::from_attributes(
            &[
                [-2.0, -2.0, -5.0],
                [2.0, -2.0, -5.0],
                [0.0, 2.0, -5.0],
                [-2.0, -2.0, -2.0],
                [2.0, -2.0, -2.0],
                [0.0, 2.0, -2.0],
            ],
            None,
            None,
            None,
            Some(&[0, 1, 2, 3, 4, 5]),
        )
        .unwrap();
        let bvh = GeometryBvh::build(&geo);
        let hit = bvh
            .intersect_ray(Ray::new(Vec3::ZERO, Vec3::NEG_Z), 100.0)
            .unwrap();
        assert!((hit.distance - 2.0).abs() < 1e-5);
        assert_eq!(hit.triangle_index, 1);

        // Degenerate empty geometry must never panic.
        let empty = GeometryData {
            vertices: Vec::new(),
            indices: Vec::new(),
            aabb: Aabb::empty(),
            bounding_sphere: crate::math::BoundingSphere {
                center: Vec3::ZERO,
                radius: 0.0,
            },
        };
        let empty_bvh = GeometryBvh::build(&empty);
        assert!(
            empty_bvh
                .intersect_ray(Ray::new(Vec3::ZERO, Vec3::NEG_Z), 100.0)
                .is_none()
        );
    }

    #[test]
    fn bvh_50k_triangle_mesh_queries_under_half_millisecond() {
        // 160 x 160 grid = 51,200 triangles (NFR-002).
        let geo = GeometryData::plane(20.0, 20.0, 160, 160);
        assert!(geo.indices.len() / 3 >= 50_000);
        let bvh = GeometryBvh::build(&geo);
        assert!(bvh.node_count() > 100);

        let query_count = 200usize;
        let t0 = Instant::now();
        let mut hits = 0usize;
        for i in 0..query_count {
            let fx = ((i % 20) as f32 / 19.0 - 0.5) * 18.0;
            let fy = ((i / 20) as f32 / 9.0 - 0.5) * 18.0;
            let ray = Ray::new(Vec3::new(fx, fy, 10.0), Vec3::NEG_Z);
            if let Some(hit) = bvh.intersect_ray(ray, 50.0) {
                assert!((hit.distance - 10.0).abs() < 1e-4);
                assert!(hit.normal.z > 0.99);
                hits += 1;
            }
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / query_count as f64;
        assert_eq!(hits, query_count);
        assert!(
            avg_ms < 0.5,
            "50k-triangle SAH BVH average raycast exceeded 0.5 ms budget: {avg_ms:.3} ms"
        );
    }
}
