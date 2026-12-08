//! Native Headless Golden Image test for Week 2 PBR Metallic-Roughness shading & Compute HDR IBL.
//!
//! Verifies:
//! - Fast device + Compute Shader IBL precomputation startup (`< 2000ms` budget).
//! - 5×5 metallic (`0.0..=1.0` rows) × roughness (`0.08..=1.0` columns) sphere calibration grid
//!   lit by directional, point, and spot analytical lights plus blurred HDR studio IBL skybox.
//! - Pipeline cache deduplication: all 25 distinct PBR material instances share exactly `1`
//!   compiled `wgpu::RenderPipeline` (`NFR-003`).
//! - Pixel-level Golden Image parity against `week2_pbr_grid_ibl.png`.

use std::time::Instant;

use glam::{Vec3, Vec4};
use mojing_core::geometry::GeometryData;
use mojing_core::renderer::graph::{BloomConfig, RenderConfig, ToneMappingMode};
use mojing_core::resource::{AlphaMode, CullMode, MeshAttachment, PbrMaterialDesc};
use mojing_core::scene::light::{LightKind, LightRecord};
use mojing_core::scene::{BackgroundMode, CameraRecord, Transform};
use mojing_native::{GoldenTestConfig, HeadlessRenderer, assert_golden_image};

/// Renders the 5×5 metallic-roughness PBR sphere matrix under studio HDR IBL + 3 analytical lights
/// and asserts init latency, single-pipeline caching, and Golden Image parity.
#[test]
fn golden_pbr_5x5_metallic_roughness_grid_with_hdr_ibl() {
    let width = 640;
    let height = 640;
    let t0 = Instant::now();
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
    let init_ms = t0.elapsed().as_millis();
    assert!(
        init_ms < 2000,
        "Device + Compute HDR IBL init unexpectedly slow: {init_ms}ms"
    );

    renderer.engine.scene.background = BackgroundMode::Skybox {
        blur: 0.35,
        intensity: 0.85,
    };
    renderer.engine.scene.environment_intensity = 1.1;

    let mut cam = CameraRecord::new_perspective(42.0f32.to_radians(), 1.0, 0.1, 100.0);
    cam.look_at(Vec3::new(0.0, 0.0, 11.2), Vec3::ZERO, Vec3::Y);
    let cam_key = renderer.engine.scene.create_camera(cam);

    // Key Directional + Cyan Point + Warm Spot light
    renderer.engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.6, 0.8, 0.5),
            color: Vec3::new(1.0, 0.96, 0.9),
            intensity: 2.2,
            cast_shadow: false,
        },
    });
    renderer.engine.scene.lights.insert(LightRecord {
        client_id: 2,
        enabled: true,
        kind: LightKind::Point {
            position: Vec3::new(-4.5, -2.5, 4.0),
            color: Vec3::new(0.25, 0.78, 1.0),
            intensity: 18.0,
            range: 16.0,
        },
    });
    renderer.engine.scene.lights.insert(LightRecord {
        client_id: 3,
        enabled: true,
        kind: LightKind::Spot {
            position: Vec3::new(4.5, 3.0, 5.0),
            direction: Vec3::new(-0.5, -0.35, -0.75),
            color: Vec3::new(1.0, 0.52, 0.28),
            intensity: 24.0,
            range: 20.0,
            inner_cone_cos: 18.0f32.to_radians().cos(),
            outer_cone_cos: 32.0f32.to_radians().cos(),
        },
    });

    let sphere_geo = renderer
        .engine
        .create_geometry(&GeometryData::sphere(0.62, 32, 24));

    let mut next_id = 10u32;
    for row in 0..5 {
        let metallic = row as f32 / 4.0;
        for col in 0..5 {
            let roughness = 0.08 + (col as f32 / 4.0) * 0.92;
            let mat = renderer.engine.create_pbr_material(PbrMaterialDesc {
                base_color: Vec4::new(0.92, 0.72, 0.34, 1.0), // Warm gold albedo
                metallic,
                roughness,
                alpha_mode: AlphaMode::Opaque,
                cull_mode: CullMode::Back,
                ..Default::default()
            });
            let node = renderer.engine.scene.create_node(next_id, 1, true);
            next_id += 1;
            let x = (col as f32 - 2.0) * 1.55;
            let y = (row as f32 - 2.0) * 1.55;
            renderer
                .engine
                .scene
                .set_transform(
                    node,
                    Transform {
                        position: Vec3::new(x, y, 0.0),
                        ..Default::default()
                    },
                )
                .unwrap();
            renderer
                .engine
                .scene
                .attach_mesh(
                    node,
                    Some(MeshAttachment {
                        geometry: sphere_geo,
                        material: mat,
                        cast_shadow: true,
                        receive_shadow: true,
                    }),
                )
                .unwrap();
        }
    }

    let rgba = renderer
        .render_to_rgba8(cam_key, 0.0)
        .expect("PBR grid render failed");

    // NFR-003: All 25 PBR spheres share exactly 1 cached RenderPipeline!
    assert_eq!(renderer.engine.cached_pipeline_count(), 1);

    assert_golden_image(
        "week2_pbr_grid_ibl",
        width,
        height,
        &rgba,
        GoldenTestConfig::default(),
    );
}
