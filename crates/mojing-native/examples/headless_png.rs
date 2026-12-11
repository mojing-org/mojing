//! Pure headless offscreen PBR + Reverse-Z soft shadow + HDR Bloom example.
//!
//! Renders a metallic gold sphere and glowing cyan orb onto a shadow-receiving plane
//! without opening any OS window, and saves `mojing_headless_output.png` to the current
//! working directory.
//!
//! Run with:
//! ```bash
//! cargo run -p mojing-native --example headless_png
//! ```

use std::path::Path;

use glam::{Quat, Vec3, Vec4};
use mojing_core::geometry::GeometryData;
use mojing_core::renderer::graph::{BloomConfig, RenderConfig, ToneMappingMode};
use mojing_core::renderer::shadow::DirectionalShadowConfig;
use mojing_core::resource::{CullMode, MeshAttachment, PbrMaterialDesc};
use mojing_core::scene::light::{LightKind, LightRecord};
use mojing_core::scene::{BackgroundMode, CameraRecord, Transform};
use mojing_native::{HeadlessRenderer, save_rgba_png};

fn main() -> mojing_core::MojingResult<()> {
    let width = 1280;
    let height = 720;

    // 1. Create a deterministic offscreen Metal / Vulkan / DX12 renderer.
    let mut renderer = HeadlessRenderer::new(width, height)?;
    renderer.engine.set_render_config(RenderConfig {
        msaa_samples: 4,
        tone_mapping: ToneMappingMode::Aces,
        exposure: 1.05,
        bloom: BloomConfig {
            enabled: true,
            threshold: 1.0,
            knee: 0.5,
            intensity: 0.42,
            radius: 1.0,
        },
    });
    renderer.engine.scene.background = BackgroundMode::Skybox {
        blur: 0.35,
        intensity: 0.75,
    };
    renderer.engine.scene.environment_intensity = 1.0;

    // 2. Configure a shadow-casting directional sun with texel-snapped Reverse-Z PCF shadows.
    let sun_key = renderer.engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.55, 0.85, 0.45).normalize(),
            color: Vec3::new(1.0, 0.96, 0.9),
            intensity: 3.0,
            cast_shadow: true,
        },
    });
    renderer.engine.scene.lights.set_shadow_config(
        sun_key,
        DirectionalShadowConfig {
            map_size: 2048,
            left: -10.0,
            right: 10.0,
            bottom: -10.0,
            top: 10.0,
            near: 0.5,
            far: 40.0,
            depth_bias: 0.0005,
            normal_bias: 1.5,
        },
    );

    // 3. Build ground plane, metallic gold hero sphere, and glowing emissive orb.
    let plane_geo = renderer
        .engine
        .create_geometry(&GeometryData::plane(24.0, 24.0, 1, 1));
    let ground_mat = renderer.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.45, 0.48, 0.54, 1.0),
        metallic: 0.1,
        roughness: 0.72,
        cull_mode: CullMode::None,
        ..Default::default()
    });
    let ground = renderer.engine.scene.create_node(10, 1, true);
    renderer.engine.scene.set_transform(
        ground,
        Transform {
            position: Vec3::new(0.0, -1.2, 0.0),
            rotation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
            scale: Vec3::ONE,
        },
    )?;
    renderer.engine.scene.attach_mesh(
        ground,
        Some(MeshAttachment {
            geometry: plane_geo,
            material: ground_mat,
            cast_shadow: false,
            receive_shadow: true,
        }),
    )?;

    let sphere_geo = renderer
        .engine
        .create_geometry(&GeometryData::sphere(1.1, 48, 32));
    let gold_mat = renderer.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.95, 0.72, 0.28, 1.0),
        metallic: 0.92,
        roughness: 0.18,
        ..Default::default()
    });
    let hero = renderer.engine.scene.create_node(11, 1, true);
    renderer.engine.scene.set_transform(
        hero,
        Transform {
            position: Vec3::new(-0.9, 0.3, 0.0),
            ..Default::default()
        },
    )?;
    renderer.engine.scene.attach_mesh(
        hero,
        Some(MeshAttachment {
            geometry: sphere_geo,
            material: gold_mat,
            cast_shadow: true,
            receive_shadow: true,
        }),
    )?;

    let orb_geo = renderer
        .engine
        .create_geometry(&GeometryData::sphere(0.48, 32, 24));
    let emissive_mat = renderer.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.2, 0.85, 1.0, 1.0),
        emissive: Vec3::new(0.6, 3.2, 4.8),
        metallic: 0.1,
        roughness: 0.2,
        ..Default::default()
    });
    let orb = renderer.engine.scene.create_node(12, 1, true);
    renderer.engine.scene.set_transform(
        orb,
        Transform {
            position: Vec3::new(1.5, 0.1, 0.6),
            ..Default::default()
        },
    )?;
    renderer.engine.scene.attach_mesh(
        orb,
        Some(MeshAttachment {
            geometry: orb_geo,
            material: emissive_mat,
            cast_shadow: true,
            receive_shadow: true,
        }),
    )?;

    // 4. Right-Handed Y-up Reverse-Z perspective camera.
    let mut cam = CameraRecord::new_perspective(
        45.0f32.to_radians(),
        width as f32 / height as f32,
        0.05,
        50_000.0,
    );
    cam.look_at(Vec3::new(0.0, 2.2, 6.2), Vec3::new(0.0, -0.1, 0.0), Vec3::Y);
    let cam_key = renderer.engine.scene.create_camera(cam);

    // 5. Render offscreen and write tightly packed RGBA8 pixels to PNG.
    let rgba = renderer.render_to_rgba8(cam_key, 0.0)?;
    let out_path = Path::new("mojing_headless_output.png");
    save_rgba_png(out_path, width, height, &rgba);
    println!("Saved {}x{} HDR PBR render to {}", width, height, out_path.display());
    Ok(())
}
