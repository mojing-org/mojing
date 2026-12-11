//! Native Headless GPU integration test for Spec 005:
//! - O(1) GPU ID-Buffer single-pixel `pick` (standard mesh + 1,000-instance `InstancedPool`)
//!   with Reverse-Z `world_position` reconstruction (`FR-002`, `AC-001`)
//! - 256-byte-aligned marquee `pick_rect` deduplication & viewport clamping (`FR-002`)
//! - Synchronous CPU BVH `Engine::raycast` (`FR-001`, `AC-002`)
//! - Non-destructive broken WGSL error recovery (`FR-004`, `NFR-003`, `AC-004`)

use glam::{Quat, Vec3, Vec4};
use mojing_core::geometry::GeometryData;
use mojing_core::math::Ray;
use mojing_core::resource::custom_material::{CustomMaterialMode, CustomShaderDesc};
use mojing_core::resource::{MeshAttachment, PbrMaterialDesc};
use mojing_core::scene::instanced_pool::TransformMode;
use mojing_core::scene::light::{LightKind, LightRecord};
use mojing_core::scene::raycast::RaycastOptions;
use mojing_core::scene::{BackgroundMode, CameraRecord, Transform};
use mojing_native::HeadlessRenderer;

#[test]
fn gpu_picking_bvh_raycast_and_non_destructive_shader_errors() {
    let width = 384;
    let height = 384;
    let mut renderer = HeadlessRenderer::new(width, height).expect("headless GPU init failed");
    renderer.engine.scene.background = BackgroundMode::Solid([0.04, 0.05, 0.08, 1.0]);

    renderer.engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.5, 0.8, 0.4),
            color: Vec3::ONE,
            intensity: 2.2,
            cast_shadow: false,
        },
    });

    // Standard hero cube on the left (`node_id = 42`) at x = -2.2, z = 0.0.
    let cube_geo = renderer
        .engine
        .create_geometry(&GeometryData::box_mesh(1.8, 1.8, 1.8));
    let mat = renderer.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.3, 0.7, 0.95, 1.0),
        metallic: 0.2,
        roughness: 0.4,
        ..Default::default()
    });
    let hero_node = renderer.engine.scene.create_node(42, 1, true);
    renderer
        .engine
        .scene
        .set_transform(
            hero_node,
            Transform {
                position: Vec3::new(-2.2, 0.0, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        )
        .unwrap();
    renderer
        .engine
        .scene
        .attach_mesh(
            hero_node,
            Some(MeshAttachment {
                geometry: cube_geo,
                material: mat,
                cast_shadow: true,
                receive_shadow: true,
            }),
        )
        .unwrap();

    // 1,000-cube InstancedPool (`pool_id = 100`) on the right side (x in [0.8 .. 4.4]).
    let small_box = renderer
        .engine
        .create_geometry(&GeometryData::box_mesh(0.26, 0.26, 0.26));
    let pool_key =
        renderer
            .engine
            .create_instanced_pool(100, small_box, mat, 1_000, TransformMode::Trs, true);
    {
        let pool = renderer.engine.instanced_pools.get_mut(pool_key).unwrap();
        pool.set_active_count(1_000).unwrap();
        for i in 0..1_000usize {
            let ix = (i % 10) as f32;
            let iy = ((i / 10) % 10) as f32;
            let iz = (i / 100) as f32;
            pool.set_trs(
                i,
                Vec3::new(0.9 + ix * 0.34, -1.5 + iy * 0.34, -iz * 0.34),
                Quat::IDENTITY,
                Vec3::ONE,
            )
            .unwrap();
        }
    }

    let mut cam = CameraRecord::new_perspective(45.0_f32.to_radians(), 1.0, 0.1, 100.0);
    cam.look_at(Vec3::new(0.0, 0.0, 9.5), Vec3::ZERO, Vec3::Y);
    let cam_key = renderer.engine.scene.create_camera(cam);

    // Warm up one render frame so GPU state is fully initialized.
    let _ = renderer.render_to_rgba8(cam_key, 0.0).unwrap();

    // 1. Background & out-of-bounds picks return None cleanly.
    assert_eq!(
        renderer.engine.pick_pixel_sync(cam_key, 2, 2, 0.0).unwrap(),
        None
    );
    assert_eq!(
        renderer
            .engine
            .pick_pixel_sync(cam_key, 9999, 9999, 0.0)
            .unwrap(),
        None
    );

    // 2. Single-pixel pick on the left hero cube (approx screen x = 0.25*W, y = 0.5*H).
    let hero_hit = renderer
        .engine
        .pick_pixel_sync(cam_key, width / 4, height / 2, 0.0)
        .unwrap()
        .expect("must hit hero cube node 42");
    assert_eq!(hero_hit.node_id, 42);
    assert_eq!(hero_hit.instance_id, 0);
    // Front face of 1.8 cube centered at (-2.2, 0, 0) lies at z = +0.9.
    assert!(
        (hero_hit.world_position.z - 0.9).abs() < 0.08,
        "reconstructed world_pos.z = {} expected ~0.9",
        hero_hit.world_position.z
    );

    // 3. Single-pixel pick on the right InstancedPool (approx screen x = 0.72*W, y = 0.5*H).
    let inst_hit = renderer
        .engine
        .pick_pixel_sync(cam_key, (width * 72) / 100, height / 2, 0.0)
        .unwrap()
        .expect("must hit instanced pool 100");
    assert_eq!(inst_hit.node_id, 100);
    assert!(inst_hit.instance_id < 1_000);

    // 4. Marquee pick_rect across the entire viewport returns deduplicated node 42 + many instances.
    let rect_hits = renderer
        .engine
        .pick_rect_sync(cam_key, 0, 0, width, height, 0.0)
        .unwrap();
    assert!(
        rect_hits
            .iter()
            .any(|h| h.node_id == 42 && h.instance_id == 0)
    );
    let pool_hit_count = rect_hits.iter().filter(|h| h.node_id == 100).count();
    assert!(
        pool_hit_count >= 50,
        "marquee pick_rect should capture >= 50 front-layer instances, got {pool_hit_count}"
    );
    // Empty/OOB marquee returns empty vec cleanly.
    assert!(
        renderer
            .engine
            .pick_rect_sync(cam_key, 9999, 9999, 50, 50, 0.0)
            .unwrap()
            .is_empty()
    );

    // 5. Synchronous CPU BVH raycast hits node 42 at exact front face z = +0.9.
    let bvh_hits = renderer.engine.raycast(
        Ray::new(Vec3::new(-2.2, 0.0, 5.0), Vec3::NEG_Z),
        RaycastOptions::default(),
    );
    assert_eq!(bvh_hits.len(), 1);
    assert_eq!(bvh_hits[0].node_id, 42);
    assert!((bvh_hits[0].distance - 4.1).abs() < 1e-4);
    assert!((bvh_hits[0].normal - Vec3::Z).length() < 1e-4);

    // 6. Non-destructive broken WGSL error recovery (FR-004, NFR-003, AC-004).
    let broken_err = pollster::block_on(
        renderer
            .engine
            .create_custom_material_async(CustomShaderDesc {
                mode: CustomMaterialMode::Raw,
                vertex_wgsl:
                    "@vertex fn vs_main() -> @builtin(position) vec4<f32> { BROKEN_SYNTAX !!! }"
                        .into(),
                fragment_wgsl:
                    "@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"
                        .into(),
                ..Default::default()
            }),
    )
    .unwrap_err();
    assert_eq!(broken_err.code(), "SHADER_COMPILATION_ERROR");

    // Existing scene continues rendering cleanly with zero corruption after failed WGSL!
    let after = renderer.render_to_rgba8(cam_key, 0.1).unwrap();
    assert_eq!(after.len(), (width * height * 4) as usize);
}
