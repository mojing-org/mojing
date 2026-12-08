//! Native Headless Golden Image test for Week 2 back-to-front transparency sorting and transparent
//! canvas backgrounds.
//!
//! Verifies:
//! - `BackgroundMode::Transparent` clears untouched pixels to `alpha == 0` for DOM compositing.
//! - Dynamic camera-dependent back-to-front sorting of `AlphaMode::Blend` double-sided glass
//!   panes (`CullMode::None`, depth write disabled): from `+Z` the green pane blends over red,
//!   while from `-Z` the red pane blends over green.
//! - Opaque Reverse-Z depth occlusion behind overlapping translucent panes and Golden Image parity
//!   against `week2_transparency_front.png`.

use glam::{Vec3, Vec4};
use mojing_core::geometry::GeometryData;
use mojing_core::renderer::graph::{BloomConfig, RenderConfig, ToneMappingMode};
use mojing_core::resource::{AlphaMode, CullMode, MeshAttachment, PbrMaterialDesc};
use mojing_core::scene::light::{LightKind, LightRecord};
use mojing_core::scene::{BackgroundMode, CameraRecord, Transform};
use mojing_native::{GoldenTestConfig, HeadlessRenderer, assert_golden_image};

/// Renders overlapping red and green translucent planes in front of an opaque cube from both
/// front (`+Z`) and back (`-Z`) viewpoints to verify transparent background alpha and painter order.
#[test]
fn golden_transparency_sorting_and_transparent_canvas() {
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
    renderer.engine.scene.background = BackgroundMode::Transparent;

    renderer.engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.4, 0.9, 0.5),
            color: Vec3::ONE,
            intensity: 2.0,
            cast_shadow: false,
        },
    });

    let box_geo = renderer
        .engine
        .create_geometry(&GeometryData::box_mesh(1.1, 1.1, 1.1));
    let plane_geo = renderer
        .engine
        .create_geometry(&GeometryData::plane(2.0, 2.0, 1, 1));

    let opaque_blue = renderer.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.18, 0.48, 0.92, 1.0),
        metallic: 0.2,
        roughness: 0.4,
        alpha_mode: AlphaMode::Opaque,
        cull_mode: CullMode::Back,
        ..Default::default()
    });
    let glass_red = renderer.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.95, 0.18, 0.22, 0.52),
        metallic: 0.0,
        roughness: 0.2,
        alpha_mode: AlphaMode::Blend,
        cull_mode: CullMode::None, // Double-sided
        ..Default::default()
    });
    let glass_green = renderer.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.14, 0.86, 0.42, 0.52),
        metallic: 0.0,
        roughness: 0.2,
        alpha_mode: AlphaMode::Blend,
        cull_mode: CullMode::None,
        ..Default::default()
    });

    // Opaque box at origin
    let n_box = renderer.engine.scene.create_node(1, 1, true);
    renderer
        .engine
        .scene
        .attach_mesh(
            n_box,
            Some(MeshAttachment {
                geometry: box_geo,
                material: opaque_blue,
                cast_shadow: true,
                receive_shadow: true,
            }),
        )
        .unwrap();

    // Transparent red pane at z = +1.0
    let n_red = renderer.engine.scene.create_node(2, 1, true);
    renderer
        .engine
        .scene
        .set_transform(
            n_red,
            Transform {
                position: Vec3::new(-0.35, 0.0, 1.0),
                ..Default::default()
            },
        )
        .unwrap();
    renderer
        .engine
        .scene
        .attach_mesh(
            n_red,
            Some(MeshAttachment {
                geometry: plane_geo,
                material: glass_red,
                cast_shadow: false,
                receive_shadow: false,
            }),
        )
        .unwrap();

    // Transparent green pane at z = +1.8 (closer to +Z camera, farther from -Z camera!)
    let n_green = renderer.engine.scene.create_node(3, 1, true);
    renderer
        .engine
        .scene
        .set_transform(
            n_green,
            Transform {
                position: Vec3::new(0.35, 0.0, 1.8),
                ..Default::default()
            },
        )
        .unwrap();
    renderer
        .engine
        .scene
        .attach_mesh(
            n_green,
            Some(MeshAttachment {
                geometry: plane_geo,
                material: glass_green,
                cast_shadow: false,
                receive_shadow: false,
            }),
        )
        .unwrap();

    // View 1: Front (+Z) -> green is in front of red
    let mut cam_front = CameraRecord::new_perspective(45.0f32.to_radians(), 1.0, 0.1, 100.0);
    cam_front.look_at(Vec3::new(0.0, 0.4, 5.5), Vec3::ZERO, Vec3::Y);
    let cam_front_key = renderer.engine.scene.create_camera(cam_front);

    let rgba_front = renderer
        .render_to_rgba8(cam_front_key, 0.0)
        .expect("front transparency render failed");

    // Verify transparent canvas background (corner pixel alpha == 0, AC-003)
    assert_eq!(rgba_front[3], 0, "expected transparent corner alpha == 0");

    // Center overlaps both panes: green on top of red -> green channel dominates red
    let center = ((height / 2) * width + (width / 2)) as usize * 4;
    assert!(
        rgba_front[center + 1] > rgba_front[center],
        "Front view should blend green over red at center, got RGBA={:?}",
        &rgba_front[center..center + 4]
    );

    assert_golden_image(
        "week2_transparency_front",
        width,
        height,
        &rgba_front,
        GoldenTestConfig::default(),
    );

    // View 2: Back (-Z) -> red (z=1.0) is in front of green (z=1.8) (AC-002 reverse viewing angle!)
    let mut cam_back = CameraRecord::new_perspective(45.0f32.to_radians(), 1.0, 0.1, 100.0);
    cam_back.look_at(Vec3::new(0.0, 1.3, -4.5), Vec3::new(0.0, 0.5, 1.4), Vec3::Y);
    let cam_back_key = renderer.engine.scene.create_camera(cam_back);
    let rgba_back = renderer
        .render_to_rgba8(cam_back_key, 0.0)
        .expect("back transparency render failed");

    // Screen center ray passes above the box (y=0.69 at z=0) directly through both overlapping panes!
    assert!(
        rgba_back[center] > rgba_back[center + 1],
        "Back view should blend red over green where panes overlap, got RGBA={:?}",
        &rgba_back[center..center + 4]
    );
}
