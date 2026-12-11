//! Native Headless Golden Image test for Week 3 GPU-driven instancing, compute frustum culling,
//! indirect draw dispatch, and dynamic pool resizing.
//!
//! Verifies:
//! - `InstancedPool` capacity growth via `reserve_instanced_pool(5_000 -> 10_000)` preserves
//!   previously written TRS transforms and colors (`AC-003`).
//! - All `10_000` PBR instances render in exactly `1` `draw_indexed_indirect` call.
//! - Double-buffered non-blocking staging readback reports partial frustum culling
//!   (`0 < visible_instances < 10_000`) after priming the async pipeline.
//! - Pixel-level parity between GPU culling `ON` and `OFF` (`0` pixels differing by `> 1` channel
//!   step, `AC-005`), confirming zero false-positive frustum culls.
//! - Golden Image parity against `week3_10k_instanced_culling.png`.

use glam::{EulerRot, Quat, Vec3, Vec4};
use mojing_core::geometry::GeometryData;
use mojing_core::renderer::graph::{BloomConfig, RenderConfig, ToneMappingMode};
use mojing_core::resource::{AlphaMode, CullMode, PbrMaterialDesc};
use mojing_core::scene::instanced_pool::TransformMode;
use mojing_core::scene::light::{LightKind, LightRecord};
use mojing_core::scene::{BackgroundMode, CameraRecord};
use mojing_native::{GoldenTestConfig, HeadlessRenderer, assert_golden_image};

/// Exercises 10,000 GPU-culled PBR cubes across `reserve()`, indirect draw telemetry, culling
/// ON/OFF pixel equivalence, and Golden Image verification.
#[test]
fn golden_10k_gpu_driven_instancing_culling_parity_and_reserve() {
    let width = 512;
    let height = 512;
    let mut renderer = HeadlessRenderer::new(width, height).expect("headless GPU init failed");
    renderer.engine.set_render_config(RenderConfig {
        msaa_samples: 1,
        tone_mapping: ToneMappingMode::Aces,
        exposure: 1.0,
        bloom: BloomConfig {
            enabled: false,
            ..Default::default()
        },
    });
    renderer.engine.scene.background = BackgroundMode::Solid([0.05, 0.06, 0.09, 1.0]);

    renderer.engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.6, 0.9, 0.5),
            color: Vec3::new(1.0, 0.97, 0.92),
            intensity: 2.2,
            cast_shadow: false,
        },
    });

    // Zoomed-in camera so a substantial fraction of the 10,000 cubes fall outside the frustum!
    let mut cam = CameraRecord::new_perspective(45.0f32.to_radians(), 1.0, 0.1, 200.0);
    cam.look_at(Vec3::new(0.0, 8.0, 26.0), Vec3::ZERO, Vec3::Y);
    let cam_key = renderer.engine.scene.create_camera(cam);

    let cube_geo = renderer
        .engine
        .create_geometry(&GeometryData::box_mesh(0.5, 0.5, 0.5));
    let pbr_mat = renderer.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::ONE,
        metallic: 0.75,
        roughness: 0.25,
        alpha_mode: AlphaMode::Opaque,
        cull_mode: CullMode::Back,
        ..Default::default()
    });

    // Start with capacity 5,000 then test reserve(10_000) preserving first 5,000 instances (AC-003)
    let pool_key = renderer.engine.create_instanced_pool(
        100,
        cube_geo,
        pbr_mat,
        5_000,
        TransformMode::Trs,
        true,
    );

    let fill_range = |pool: &mut mojing_core::scene::instanced_pool::InstancedPoolRecord,
                      start: usize,
                      end: usize| {
        for i in start..end {
            let gx = (i % 100) as f32 - 49.5;
            let gz = (i / 100) as f32 - 49.5;
            let y = ((gx * 0.25).sin() + (gz * 0.25).cos()) * 1.6;
            let pos = Vec3::new(gx * 0.85, y, gz * 0.85);
            let rot = Quat::from_euler(EulerRot::YXZ, gx * 0.12, gz * 0.12, 0.0);
            let scale = Vec3::new(1.0, 1.0 + (i % 3) as f32 * 0.2, 1.0);
            pool.set_trs(i, pos, rot, scale).unwrap();
            let r = 0.25 + 0.75 * ((gx + 50.0) / 100.0);
            let g = 0.35 + 0.55 * ((gz + 50.0) / 100.0);
            let b = 0.85 - 0.5 * ((gx + 50.0) / 100.0);
            pool.set_color(i, [r, g, b, 1.0]).unwrap();
        }
    };

    {
        let pool = renderer.engine.instanced_pools.get_mut(pool_key).unwrap();
        fill_range(pool, 0, 5_000);
        pool.set_active_count(5_000).unwrap();
    }

    // Reserve to 10,000 and verify earlier data preserved
    renderer.engine.reserve_instanced_pool(pool_key, 10_000);
    {
        let pool = renderer.engine.instanced_pools.get_mut(pool_key).unwrap();
        assert_eq!(pool.capacity, 10_000);
        fill_range(pool, 5_000, 10_000);
        pool.set_active_count(10_000).unwrap();
    }

    // Render 2 frames with GPU culling ON so async double-buffered telemetry resolves cleanly
    let _ = renderer.render_to_rgba8(cam_key, 0.0).unwrap();
    let _ = renderer
        .engine
        .device()
        .poll(wgpu::PollType::wait_indefinitely());
    let rgba_culled = renderer.render_to_rgba8(cam_key, 0.0).unwrap();
    let stats_culled = renderer.engine.frame_stats();

    assert_eq!(stats_culled.total_instances, 10_000);
    assert_eq!(
        stats_culled.draw_calls, 1,
        "10,000 instances must render in 1 indirect draw call"
    );
    assert!(
        stats_culled.visible_instances > 0 && stats_culled.visible_instances < 10_000,
        "Expected partial frustum culling, got visible_instances={}",
        stats_culled.visible_instances
    );

    // Disable GPU culling and render again: inside-frustum image MUST be pixel-identical (AC-005)!
    renderer.engine.instanced_pools[pool_key].gpu_culling = false;
    let rgba_unculled = renderer.render_to_rgba8(cam_key, 0.0).unwrap();

    let mut diff_pixels = 0usize;
    for i in 0..(width * height) as usize {
        let o = i * 4;
        let max_d = rgba_culled[o]
            .abs_diff(rgba_unculled[o])
            .max(rgba_culled[o + 1].abs_diff(rgba_unculled[o + 1]))
            .max(rgba_culled[o + 2].abs_diff(rgba_unculled[o + 2]));
        if max_d > 1 {
            diff_pixels += 1;
        }
    }
    assert_eq!(
        diff_pixels, 0,
        "GPU Culling ON vs OFF must produce pixel-identical output inside frustum ({diff_pixels} pixels differed)"
    );

    assert_golden_image(
        "week3_10k_instanced_culling",
        width,
        height,
        &rgba_culled,
        GoldenTestConfig::default(),
    );
}
