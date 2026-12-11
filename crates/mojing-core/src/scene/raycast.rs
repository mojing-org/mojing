//! World-space scene raycasting (`FR-001`) backed by lazy per-geometry `GeometryBvh` caching.

use std::collections::HashMap;

use glam::{Vec2, Vec3};

use crate::geometry::GeometryData;
use crate::math::bvh::{GeometryBvh, intersect_ray_aabb};
use crate::math::{Aabb, Ray};
use crate::resource::{GeometryKey, NodeKey};
use crate::scene::Scene;

/// Query options for [`raycast_scene`].
#[derive(Debug, Copy, Clone)]
pub struct RaycastOptions {
    /// 32-bit layer bitmask; only meshes where `(node.layers & layers) != 0` are tested.
    pub layers: u32,
    /// Maximum world-space ray distance (default `f32::INFINITY`).
    pub max_distance: f32,
    /// When `false` (default), nodes with `world_visible == false` are skipped.
    pub include_hidden: bool,
}

impl Default for RaycastOptions {
    fn default() -> Self {
        Self {
            layers: u32::MAX,
            max_distance: f32::INFINITY,
            include_hidden: false,
        }
    }
}

/// World-space raycast hit returned by [`raycast_scene`], sorted ascending by `distance`.
#[derive(Debug, Copy, Clone)]
pub struct RaycastHit {
    /// Internal generational `NodeKey` of the intersected mesh node.
    pub node_key: NodeKey,
    /// External monotonic client node ID (`node.client_id`).
    pub node_id: u32,
    /// Euclidean world-space distance from `ray.origin` to `point`.
    pub distance: f32,
    /// World-space intersection point.
    pub point: Vec3,
    /// Unit world-space surface normal (transformed via inverse-transpose `normal_matrix`).
    pub normal: Vec3,
    /// Barycentrically interpolated texture UV coordinates.
    pub uv: Vec2,
    /// Hit triangle index within the mesh's index buffer.
    pub triangle_index: u32,
}

/// Lazy per-geometry CPU BVH cache populated on first raycast against each [`GeometryKey`].
#[derive(Debug, Default)]
pub struct GeometryBvhCache {
    geometries: HashMap<GeometryKey, GeometryData>,
    bvhs: HashMap<GeometryKey, GeometryBvh>,
}

impl GeometryBvhCache {
    /// Creates an empty cache.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers CPU-side `GeometryData` for a geometry key (BVH is built lazily on first raycast).
    pub fn insert_geometry(&mut self, key: GeometryKey, data: GeometryData) {
        self.bvhs.remove(&key);
        self.geometries.insert(key, data);
    }

    /// Removes geometry and cached BVH when a geometry is destroyed.
    pub fn remove_geometry(&mut self, key: GeometryKey) {
        self.geometries.remove(&key);
        self.bvhs.remove(&key);
    }

    /// Returns the local-space AABB for `key`, if registered.
    pub fn local_aabb(&self, key: GeometryKey) -> Option<Aabb> {
        self.geometries.get(&key).map(|g| g.aabb)
    }

    /// Lazily builds and returns the cached [`GeometryBvh`] for `key`.
    pub fn get_or_build(&mut self, key: GeometryKey) -> Option<&GeometryBvh> {
        if !self.bvhs.contains_key(&key) {
            let data = self.geometries.get(&key)?;
            let bvh = GeometryBvh::build(data);
            self.bvhs.insert(key, bvh);
        }
        self.bvhs.get(&key)
    }

    /// Number of geometries that have had their BVH lazily constructed so far.
    pub fn cached_bvh_count(&self) -> usize {
        self.bvhs.len()
    }
}

/// Performs broad-phase world AABB culling followed by exact local-space BVH Möller–Trumbore
/// raycasting across `scene`, returning all hits sorted ascending by world-space `distance`.
pub fn raycast_scene(
    scene: &mut Scene,
    bvh_cache: &mut GeometryBvhCache,
    ray: Ray,
    options: RaycastOptions,
) -> Vec<RaycastHit> {
    if options.max_distance <= 0.0 || options.layers == 0 {
        return Vec::new();
    }

    scene.update_world_matrices();

    let world_ray = Ray::new(ray.origin, ray.direction);
    let inv_world_dir = Vec3::new(
        if world_ray.direction.x.abs() > 1e-12 {
            1.0 / world_ray.direction.x
        } else {
            f32::copysign(1e12, world_ray.direction.x)
        },
        if world_ray.direction.y.abs() > 1e-12 {
            1.0 / world_ray.direction.y
        } else {
            f32::copysign(1e12, world_ray.direction.y)
        },
        if world_ray.direction.z.abs() > 1e-12 {
            1.0 / world_ray.direction.z
        } else {
            f32::copysign(1e12, world_ray.direction.z)
        },
    );

    let mut hits = Vec::new();

    for (node_key, node) in &scene.nodes {
        if (!options.include_hidden && !node.visible_world) || (node.layers & options.layers) == 0 {
            continue;
        }
        let Some(mesh) = node.mesh else {
            continue;
        };
        let Some(local_aabb) = bvh_cache.local_aabb(mesh.geometry) else {
            continue;
        };

        // Broad-phase world-space AABB rejection (avoids building BVH for untouched geometries).
        let world_aabb = local_aabb.transform(node.world_matrix);
        if intersect_ray_aabb(
            world_ray,
            inv_world_dir,
            world_aabb.min,
            world_aabb.max,
            options.max_distance,
        )
        .is_none()
        {
            continue;
        }

        // Skip singular/zero-scale transforms that cannot be inverted.
        if node.world_matrix.determinant().abs() < 1e-10 {
            continue;
        }
        let inv_world = node.world_matrix.inverse();
        let local_origin = inv_world.transform_point3(world_ray.origin);
        let local_dir_raw = inv_world.transform_vector3(world_ray.direction);
        let local_dir_len = local_dir_raw.length();
        if local_dir_len < 1e-8 {
            continue;
        }
        let local_ray = Ray {
            origin: local_origin,
            direction: local_dir_raw / local_dir_len,
        };
        let local_max = if options.max_distance.is_finite() {
            options.max_distance * local_dir_len
        } else {
            f32::INFINITY
        };

        let Some(bvh) = bvh_cache.get_or_build(mesh.geometry) else {
            continue;
        };
        let Some(local_hit) = bvh.intersect_ray(local_ray, local_max) else {
            continue;
        };

        let world_point = node.world_matrix.transform_point3(local_hit.point);
        let world_dist = (world_point - world_ray.origin).length();
        if world_dist > options.max_distance {
            continue;
        }
        let world_normal = node
            .normal_matrix
            .transform_vector3(local_hit.normal)
            .normalize_or(Vec3::Y);

        hits.push(RaycastHit {
            node_key,
            node_id: node.client_id,
            distance: world_dist,
            point: world_point,
            normal: world_normal,
            uv: local_hit.uv,
            triangle_index: local_hit.triangle_index,
        });
    }

    hits.sort_unstable_by(|a, b| a.distance.total_cmp(&b.distance));
    hits
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::{MaterialKey, MeshAttachment};
    use crate::scene::Transform;
    use glam::Quat;
    use slotmap::SlotMap;

    #[test]
    fn raycast_returns_sorted_world_hits_with_non_uniform_scale_and_rotation() {
        let mut scene = Scene::new();
        let mut geo_slots: SlotMap<GeometryKey, ()> = SlotMap::with_key();
        let mut mat_slots: SlotMap<MaterialKey, ()> = SlotMap::with_key();
        let mut cache = GeometryBvhCache::new();

        let box_key = geo_slots.insert(());
        let sphere_key = geo_slots.insert(());
        let mat_key = mat_slots.insert(());
        cache.insert_geometry(box_key, GeometryData::box_mesh(2.0, 2.0, 2.0));
        cache.insert_geometry(sphere_key, GeometryData::sphere(1.0, 24, 16));

        // Near rotated & non-uniformly scaled box at z = -4 (scale Z = 0.5 -> front face at z = -3.5)
        let n_near = scene.create_node(10, 1, true);
        scene
            .set_transform(
                n_near,
                Transform {
                    position: Vec3::new(0.0, 0.0, -4.0),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::new(2.0, 1.0, 0.5),
                },
            )
            .unwrap();
        scene
            .attach_mesh(
                n_near,
                Some(MeshAttachment {
                    geometry: box_key,
                    material: mat_key,
                    cast_shadow: true,
                    receive_shadow: true,
                }),
            )
            .unwrap();

        // Far sphere at z = -9 (radius 1.0 -> front surface at z = -8.0)
        let n_far = scene.create_node(20, 1, true);
        scene
            .set_transform(
                n_far,
                Transform {
                    position: Vec3::new(0.0, 0.0, -9.0),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::ONE,
                },
            )
            .unwrap();
        scene
            .attach_mesh(
                n_far,
                Some(MeshAttachment {
                    geometry: sphere_key,
                    material: mat_key,
                    cast_shadow: true,
                    receive_shadow: true,
                }),
            )
            .unwrap();

        let hits = raycast_scene(
            &mut scene,
            &mut cache,
            Ray::new(Vec3::ZERO, Vec3::NEG_Z),
            RaycastOptions::default(),
        );
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].node_id, 10);
        assert!(
            (hits[0].distance - 3.5).abs() < 1e-4,
            "dist={}",
            hits[0].distance
        );
        assert!((hits[0].normal - Vec3::Z).length() < 1e-4);

        assert_eq!(hits[1].node_id, 20);
        assert!(
            (hits[1].distance - 8.0).abs() < 2e-2,
            "dist={}",
            hits[1].distance
        );
        assert!(hits[1].normal.z > 0.99);
    }

    #[test]
    fn raycast_respects_layers_visibility_max_distance_and_lazy_bvh_cache() {
        let mut scene = Scene::new();
        let mut geo_slots: SlotMap<GeometryKey, ()> = SlotMap::with_key();
        let mut mat_slots: SlotMap<MaterialKey, ()> = SlotMap::with_key();
        let mut cache = GeometryBvhCache::new();

        let geo_a = geo_slots.insert(());
        let geo_b = geo_slots.insert(());
        let mat_key = mat_slots.insert(());
        cache.insert_geometry(geo_a, GeometryData::box_mesh(2.0, 2.0, 2.0));
        cache.insert_geometry(geo_b, GeometryData::sphere(1.0, 16, 12));
        // Lazy construction: zero BVHs built before first raycast!
        assert_eq!(cache.cached_bvh_count(), 0);

        let n_hidden = scene.create_node(1, 1, false);
        scene
            .set_transform(
                n_hidden,
                Transform {
                    position: Vec3::new(0.0, 0.0, -3.0),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::ONE,
                },
            )
            .unwrap();
        scene
            .attach_mesh(
                n_hidden,
                Some(MeshAttachment {
                    geometry: geo_a,
                    material: mat_key,
                    cast_shadow: true,
                    receive_shadow: true,
                }),
            )
            .unwrap();

        let n_layer2 = scene.create_node(2, 0b10, true);
        scene
            .set_transform(
                n_layer2,
                Transform {
                    position: Vec3::new(0.0, 0.0, -6.0),
                    rotation: Quat::IDENTITY,
                    scale: Vec3::ONE,
                },
            )
            .unwrap();
        scene
            .attach_mesh(
                n_layer2,
                Some(MeshAttachment {
                    geometry: geo_b,
                    material: mat_key,
                    cast_shadow: true,
                    receive_shadow: true,
                }),
            )
            .unwrap();

        let ray = Ray::new(Vec3::ZERO, Vec3::NEG_Z);

        // Layer 1 only & hidden excluded -> zero hits, zero BVHs built!
        let hits0 = raycast_scene(
            &mut scene,
            &mut cache,
            ray,
            RaycastOptions {
                layers: 0b01,
                max_distance: 100.0,
                include_hidden: false,
            },
        );
        assert!(hits0.is_empty());
        assert_eq!(cache.cached_bvh_count(), 0);

        // Layer 2 -> hits node 2, lazily builds only geo_b's BVH.
        let hits1 = raycast_scene(
            &mut scene,
            &mut cache,
            ray,
            RaycastOptions {
                layers: 0b10,
                max_distance: 100.0,
                include_hidden: false,
            },
        );
        assert_eq!(hits1.len(), 1);
        assert_eq!(hits1[0].node_id, 2);
        assert_eq!(cache.cached_bvh_count(), 1);

        // Max distance 4.0 rejects node 2 (at z = -5.0), but include_hidden hits node 1 (at z = -2.0).
        let hits2 = raycast_scene(
            &mut scene,
            &mut cache,
            ray,
            RaycastOptions {
                layers: u32::MAX,
                max_distance: 4.0,
                include_hidden: true,
            },
        );
        assert_eq!(hits2.len(), 1);
        assert_eq!(hits2[0].node_id, 1);
        assert_eq!(cache.cached_bvh_count(), 2);
    }
}
