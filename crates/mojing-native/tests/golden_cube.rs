//! Native Headless Golden Image test for Week 1 core scene graph & Reverse-Z rendering.
//!
//! Verifies:
//! - Reverse-Z `Depth32Float` rendering across a wide clip range (`0.05..=50_000.0`).
//! - Parent-child world transform inheritance (rotating cobalt cube + orbiting coral sphere).
//! - Hierarchical visibility propagation: a visible child under a hidden parent must not render.
//! - Camera layer bitmask filtering: a layer-2 (`0b10`) mesh must not render for a layer-1 camera.
//! - Zero-size (`0×0`) resize/render graceful no-op handling and baseline PNG regression parity.

use glam::{EulerRot, Quat, Vec3, Vec4};
use mojing_core::geometry::GeometryData;
use mojing_core::renderer::graph::{BloomConfig, RenderConfig, ToneMappingMode};
use mojing_core::resource::{BasicMaterialData, CullMode, MeshAttachment};
use mojing_core::scene::{CameraRecord, Transform};
use mojing_native::{GoldenTestConfig, HeadlessRenderer, assert_golden_image};

/// Renders the Week 1 Reverse-Z hierarchy scene and validates visibility, layer masking,
/// zero-size resize safety, center pixel hue, and Golden Image parity (`week1_reverse_z_cube.png`).
#[test]
fn golden_week1_reverse_z_cube_hierarchy() {
    let width = 512;
    let height = 512;
    let mut renderer = HeadlessRenderer::new(width, height).expect("headless GPU init failed");
    renderer.engine.set_render_config(RenderConfig {
        msaa_samples: 1,
        tone_mapping: ToneMappingMode::None,
        exposure: 1.0,
        bloom: BloomConfig {
            enabled: false,
            ..Default::default()
        },
    });

    let mut cam = CameraRecord::new_perspective(50.0f32.to_radians(), 1.0, 0.05, 50_000.0);
    cam.look_at(Vec3::new(0.0, 1.8, 5.2), Vec3::ZERO, Vec3::Y);
    let cam_key = renderer.engine.scene.create_camera(cam);

    let box_geo = renderer
        .engine
        .create_geometry(&GeometryData::box_mesh(1.6, 1.6, 1.6));
    let sphere_geo = renderer
        .engine
        .create_geometry(&GeometryData::sphere(0.45, 24, 16));

    let cobalt = renderer.engine.create_basic_material(BasicMaterialData {
        base_color: Vec4::new(0.24, 0.56, 0.96, 1.0),
        cull_mode: CullMode::Back,
    });
    let coral = renderer.engine.create_basic_material(BasicMaterialData {
        base_color: Vec4::new(0.98, 0.44, 0.28, 1.0),
        cull_mode: CullMode::Back,
    });
    let hidden_red = renderer.engine.create_basic_material(BasicMaterialData {
        base_color: Vec4::new(1.0, 0.0, 0.0, 1.0),
        cull_mode: CullMode::Back,
    });

    // Root rotating cube (layer 1, visible)
    let root = renderer.engine.scene.create_node(1, 1, true);
    renderer
        .engine
        .scene
        .set_transform(
            root,
            Transform {
                position: Vec3::ZERO,
                rotation: Quat::from_euler(EulerRot::YXZ, 0.65, 0.35, 0.0),
                scale: Vec3::ONE,
            },
        )
        .unwrap();
    renderer
        .engine
        .scene
        .attach_mesh(
            root,
            Some(MeshAttachment {
                geometry: box_geo,
                material: cobalt,
                cast_shadow: true,
                receive_shadow: true,
            }),
        )
        .unwrap();

    // Child orbiting sphere (inherits root transform)
    let child = renderer.engine.scene.create_node(2, 1, true);
    renderer.engine.scene.set_parent(child, Some(root)).unwrap();
    renderer
        .engine
        .scene
        .set_transform(
            child,
            Transform {
                position: Vec3::new(1.65, 0.35, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
    renderer
        .engine
        .scene
        .attach_mesh(
            child,
            Some(MeshAttachment {
                geometry: sphere_geo,
                material: coral,
                cast_shadow: true,
                receive_shadow: true,
            }),
        )
        .unwrap();

    // Hidden parent + visible child -> must NOT render (AC-002)
    let hidden_parent = renderer.engine.scene.create_node(3, 1, false);
    let hidden_child = renderer.engine.scene.create_node(4, 1, true);
    renderer
        .engine
        .scene
        .set_parent(hidden_child, Some(hidden_parent))
        .unwrap();
    renderer
        .engine
        .scene
        .attach_mesh(
            hidden_child,
            Some(MeshAttachment {
                geometry: box_geo,
                material: hidden_red,
                cast_shadow: false,
                receive_shadow: false,
            }),
        )
        .unwrap();

    // Layer-2 mesh -> must NOT render for layer-1 camera (AC-003)
    let layer2_node = renderer.engine.scene.create_node(5, 0b10, true);
    renderer
        .engine
        .scene
        .set_transform(
            layer2_node,
            Transform {
                position: Vec3::new(0.0, 0.0, 3.0),
                ..Default::default()
            },
        )
        .unwrap();
    renderer
        .engine
        .scene
        .attach_mesh(
            layer2_node,
            Some(MeshAttachment {
                geometry: box_geo,
                material: hidden_red,
                cast_shadow: false,
                receive_shadow: false,
            }),
        )
        .unwrap();

    // Verify zero-size resize guard (spec 001 Edge Case)
    renderer.engine.resize(0, 0);
    renderer
        .render_only(cam_key, 0.0)
        .expect("zero-size render should no-op gracefully");
    renderer.engine.resize(width, height);

    let rgba = renderer
        .render_to_rgba8(cam_key, 0.0)
        .expect("headless render failed");

    // Verify center pixel is lit blue cube (not flat background or red hidden/layer2 mesh)
    let center = ((height / 2) * width + (width / 2)) as usize * 4;
    assert!(
        rgba[center + 2] > rgba[center] && rgba[center + 2] > 120,
        "expected cobalt blue cube at screen center, got RGBA={:?}",
        &rgba[center..center + 4]
    );

    assert_golden_image(
        "week1_reverse_z_cube",
        width,
        height,
        &rgba,
        GoldenTestConfig::default(),
    );
}
