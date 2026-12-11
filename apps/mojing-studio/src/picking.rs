//! Dual-Track 3D Picking (`GPU O(1)` hardware ID pass + `CPU BVH` world-space raycast)
//! with latency telemetry for Mojing Studio.

use std::time::Instant;

use glam::{Vec3, Vec4};
use mojing::math::Ray;
use mojing::renderer::Engine;
use mojing::renderer::target::OffscreenTarget;
use mojing::resource::{CameraKey, NodeKey};
use mojing::scene::raycast::RaycastOptions;
use mojing::scene::{CameraRecord, Scene};

/// Active picking backend selectable from the Studio toolbar.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PickMode {
    /// Hardware `O(1)` GPU ID-buffer readback pass (`pick_pixel_sync_for_target`).
    #[default]
    GpuO1,
    /// Synchronous CPU SAH-BVH raycast (`engine.raycast`).
    CpuBvh,
}

/// Diagnostic telemetry displayed in the bottom-left 3D viewport pill after a pick.
#[derive(Debug, Clone)]
pub struct PickTelemetry {
    pub mode: PickMode,
    pub hit_node: Option<NodeKey>,
    pub hit_name: String,
    pub world_pos: Vec3,
    pub distance: f32,
    pub elapsed_ms: f32,
}

/// Maps an external monotonic `client_id` (returned by `GpuPickHit::node_id`) to its live `NodeKey`.
pub fn find_node_by_client_id(scene: &Scene, client_id: u32) -> Option<NodeKey> {
    scene
        .nodes
        .iter()
        .find_map(|(k, rec)| (rec.client_id == client_id).then_some(k))
}

/// Unprojects a viewport pixel coordinate `(px_x, px_y)` (top-left origin) into a world-space [`Ray`]
/// for Mojing's Right-Handed Reverse-Z camera (`z_ndc = 1.0` at near plane, `0.0` at far plane).
pub fn screen_pixel_to_ray(
    cam: &CameraRecord,
    px_x: f32,
    px_y: f32,
    viewport_w: u32,
    viewport_h: u32,
) -> Ray {
    let w = (viewport_w.max(1)) as f32;
    let h = (viewport_h.max(1)) as f32;
    let ndc_x = ((px_x + 0.5) / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((px_y + 0.5) / h) * 2.0;

    let inv_vp = (cam.proj_matrix() * cam.view_matrix()).inverse();

    // Reverse-Z: near plane is z_ndc = 1.0, far plane is z_ndc = 0.0 (use 0.001 for finite far stability).
    let near_clip = inv_vp * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
    let far_clip = inv_vp * Vec4::new(ndc_x, ndc_y, 0.001, 1.0);

    let near_world = if near_clip.w.abs() > 1e-6 {
        near_clip.truncate() / near_clip.w
    } else {
        cam.position
    };
    let far_world = if far_clip.w.abs() > 1e-6 {
        far_clip.truncate() / far_clip.w
    } else {
        near_world + Vec3::NEG_Z
    };

    let dir = (far_world - near_world).normalize_or_zero();
    Ray::new(
        near_world,
        if dir.length_squared() > 0.0 {
            dir
        } else {
            Vec3::NEG_Z
        },
    )
}

/// Executes a synchronous pick at physical viewport pixel `(px_x, px_y)` using `mode`.
pub fn perform_pick(
    engine: &mut Engine,
    target: &OffscreenTarget,
    cam_key: CameraKey,
    px_x: u32,
    px_y: u32,
    mode: PickMode,
    elapsed_secs: f32,
) -> Option<PickTelemetry> {
    let cam = engine.scene.cameras.get(cam_key).copied()?;
    let t0 = Instant::now();

    match mode {
        PickMode::GpuO1 => {
            let hit = engine
                .pick_pixel_sync_for_target(target, px_x, px_y, cam_key, elapsed_secs)
                .ok()
                .flatten();
            let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;

            match hit {
                Some(h) => {
                    let node_key = find_node_by_client_id(&engine.scene, h.node_id);
                    let hit_name = node_key
                        .and_then(|k| engine.scene.nodes.get(k))
                        .map(|n| {
                            n.name
                                .clone()
                                .unwrap_or_else(|| format!("Node #0x{:08X}", n.client_id))
                        })
                        .unwrap_or_else(|| format!("ID #0x{:08X}", h.node_id));
                    let distance = cam.position.distance(h.world_position);
                    Some(PickTelemetry {
                        mode,
                        hit_node: node_key,
                        hit_name,
                        world_pos: h.world_position,
                        distance,
                        elapsed_ms,
                    })
                }
                None => Some(PickTelemetry {
                    mode,
                    hit_node: None,
                    hit_name: String::new(),
                    world_pos: Vec3::ZERO,
                    distance: 0.0,
                    elapsed_ms,
                }),
            }
        }
        PickMode::CpuBvh => {
            let (vw, vh) = target.dimensions();
            let ray = screen_pixel_to_ray(&cam, px_x as f32, px_y as f32, vw, vh);
            let hits = engine.raycast(ray, RaycastOptions::default());
            let elapsed_ms = t0.elapsed().as_secs_f32() * 1000.0;

            match hits.first() {
                Some(h) => {
                    let hit_name = engine
                        .scene
                        .nodes
                        .get(h.node_key)
                        .map(|n| {
                            n.name
                                .clone()
                                .unwrap_or_else(|| format!("Node #0x{:08X}", n.client_id))
                        })
                        .unwrap_or_else(|| format!("ID #0x{:08X}", h.node_id));
                    Some(PickTelemetry {
                        mode,
                        hit_node: Some(h.node_key),
                        hit_name,
                        world_pos: h.point,
                        distance: h.distance,
                        elapsed_ms,
                    })
                }
                None => Some(PickTelemetry {
                    mode,
                    hit_node: None,
                    hit_name: String::new(),
                    world_pos: Vec3::ZERO,
                    distance: 0.0,
                    elapsed_ms,
                }),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn center_pixel_ray_points_along_camera_forward() {
        let mut cam = CameraRecord::new_perspective(45f32.to_radians(), 16.0 / 9.0, 0.1, 1000.0);
        cam.look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        let ray = screen_pixel_to_ray(&cam, 499.5, 499.5, 1000, 1000);
        assert!(
            ray.direction.dot(Vec3::NEG_Z) > 0.999,
            "expected -Z ray direction, got {:?}",
            ray.direction
        );
        assert!((ray.origin.z - 4.9).abs() < 0.05);
    }

    #[test]
    fn find_node_by_client_id_resolves_live_node() {
        let mut scene = Scene::new();
        let k1 = scene.create_node(0x8000_0001, u32::MAX, true);
        let k2 = scene.create_node(0x8000_0002, u32::MAX, true);
        assert_eq!(find_node_by_client_id(&scene, 0x8000_0001), Some(k1));
        assert_eq!(find_node_by_client_id(&scene, 0x8000_0002), Some(k2));
        assert_eq!(find_node_by_client_id(&scene, 0xDEAD_BEEF), None);
    }
}
