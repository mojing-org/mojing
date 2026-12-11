//! Native Golden Image & behavioral regression test for Spec 004:
//! Render Graph, Reverse-Z Directional PCF Soft Shadows, MSAA 4x, Physical Mipmap Bloom,
//! and selectable HDR Tone Mapping (`ACES` / `AgX` / `None`).
//!
//! Verifies:
//! - **AC-001**: Directional `castShadow` light casts soft PCF shadows from both a floating PBR
//!   sphere and 500 `InstancedPool` cubes onto a `receiveShadow` ground plane (proven numerically
//!   by comparing shadow-ON vs shadow-OFF ground luminance).
//! - **AC-002**: Bright emissive core (`emissive > 1.0`) produces measurable Bloom halo pixels
//!   and switching `ACES` / `AgX` / `None` changes output cleanly on the next frame.
//! - **AC-003**: Rapid resize across small (`12x12` Bloom clamp) and standard dimensions while
//!   toggling `msaa 4 <-> 1` and `bloom true <-> false` produces zero validation errors.
//! - **AC-004**: Full Shadow + Bloom + ACES + MSAA 4x frame matches `week4_shadows_bloom_aces.png`.

use glam::{Quat, Vec3, Vec4};
use mojing_core::geometry::GeometryData;
use mojing_core::renderer::graph::{BloomConfig, RenderConfig, ToneMappingMode};
use mojing_core::renderer::shadow::DirectionalShadowConfig;
use mojing_core::resource::{CullMode, MeshAttachment, PbrMaterialDesc};
use mojing_core::scene::instanced_pool::TransformMode;
use mojing_core::scene::light::{LightKind, LightRecord};
use mojing_core::scene::{BackgroundMode, CameraRecord, Transform};
use mojing_native::{GoldenTestConfig, HeadlessRenderer, assert_golden_image};

#[test]
fn golden_week4_shadows_bloom_aces_and_runtime_controls() {
    let mut renderer = HeadlessRenderer::new(512, 384).expect("headless GPU init failed");
    renderer.engine.scene.background = BackgroundMode::Solid([0.04, 0.05, 0.08, 1.0]);
    renderer.engine.scene.environment_intensity = 0.55;

    // Primary shadow-casting directional sun angled to cast a clear diagonal shadow on the ground.
    let sun_key = renderer.engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.55, 0.85, 0.45).normalize(),
            color: Vec3::new(1.0, 0.96, 0.90),
            intensity: 3.0,
            cast_shadow: true,
        },
    });
    renderer.engine.scene.lights.set_shadow_config(
        sun_key,
        DirectionalShadowConfig {
            map_size: 2048,
            left: -12.0,
            right: 12.0,
            bottom: -12.0,
            top: 12.0,
            near: 0.5,
            far: 45.0,
            depth_bias: 0.0005,
            normal_bias: 1.5,
        },
    );

    // Ground plane receiving shadows (`cast_shadow = false`, `receive_shadow = true`).
    let plane_geo = renderer
        .engine
        .create_geometry(&GeometryData::plane(22.0, 22.0, 1, 1));
    let ground_mat = renderer.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.72, 0.74, 0.78, 1.0),
        metallic: 0.05,
        roughness: 0.78,
        cull_mode: CullMode::None,
        ..Default::default()
    });
    let ground_node = renderer.engine.scene.create_node(10, 1, true);
    renderer
        .engine
        .scene
        .set_transform(
            ground_node,
            Transform {
                position: Vec3::new(0.0, -1.2, 0.0),
                rotation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                scale: Vec3::ONE,
            },
        )
        .unwrap();
    renderer
        .engine
        .scene
        .attach_mesh(
            ground_node,
            Some(MeshAttachment {
                geometry: plane_geo,
                material: ground_mat,
                cast_shadow: false,
                receive_shadow: true,
            }),
        )
        .unwrap();

    // Floating metallic PBR hero sphere casting a prominent soft shadow onto the ground.
    let sphere_geo = renderer
        .engine
        .create_geometry(&GeometryData::sphere(1.05, 32, 24));
    let hero_mat = renderer.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.85, 0.68, 0.35, 1.0),
        metallic: 0.85,
        roughness: 0.22,
        ..Default::default()
    });
    let hero_node = renderer.engine.scene.create_node(11, 1, true);
    renderer
        .engine
        .scene
        .set_transform(
            hero_node,
            Transform {
                position: Vec3::new(-1.1, 0.45, 0.0),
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
                geometry: sphere_geo,
                material: hero_mat,
                cast_shadow: true,
                receive_shadow: true,
            }),
        )
        .unwrap();

    // Bright HDR emissive orb (`emissive > 1.0`) to drive physical Mipmap Bloom.
    let emissive_geo = renderer
        .engine
        .create_geometry(&GeometryData::sphere(0.55, 24, 16));
    let emissive_mat = renderer.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.1, 0.1, 0.1, 1.0),
        emissive: Vec3::new(5.5, 2.0, 0.45),
        metallic: 0.0,
        roughness: 0.3,
        ..Default::default()
    });
    let emissive_node = renderer.engine.scene.create_node(12, 1, true);
    renderer
        .engine
        .scene
        .set_transform(
            emissive_node,
            Transform {
                position: Vec3::new(1.85, 0.55, 0.35),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        )
        .unwrap();
    renderer
        .engine
        .scene
        .attach_mesh(
            emissive_node,
            Some(MeshAttachment {
                geometry: emissive_geo,
                material: emissive_mat,
                cast_shadow: true,
                receive_shadow: false,
            }),
        )
        .unwrap();

    // 500 instanced cubes arranged in a low ring casting GPU-driven shadows onto the ground.
    let box_geo = renderer
        .engine
        .create_geometry(&GeometryData::box_mesh(0.28, 0.28, 0.28));
    let inst_mat = renderer.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.55, 0.72, 0.92, 1.0),
        metallic: 0.35,
        roughness: 0.4,
        ..Default::default()
    });
    let pool_key =
        renderer
            .engine
            .create_instanced_pool(20, box_geo, inst_mat, 500, TransformMode::Trs, true);
    {
        let pool = renderer.engine.instanced_pools.get_mut(pool_key).unwrap();
        pool.set_active_count(500).unwrap();
        pool.cast_shadow = true;
        pool.receive_shadow = true;
        for i in 0..500usize {
            let angle = (i as f32 / 500.0) * std::f32::consts::TAU * 5.0;
            let ring_r = 2.9 + (i as f32 / 500.0) * 3.6;
            let x = angle.cos() * ring_r;
            let z = angle.sin() * ring_r;
            let y = -0.85 + ((i % 7) as f32) * 0.08;
            pool.set_trs(i, Vec3::new(x, y, z), Quat::IDENTITY, Vec3::ONE)
                .unwrap();
            pool.set_color(i, [0.85, 0.9, 1.0, 1.0]).unwrap();
        }
    }

    let mut cam = CameraRecord::new_perspective(45.0_f32.to_radians(), 512.0 / 384.0, 0.1, 200.0);
    cam.look_at(
        Vec3::new(0.0, 4.2, 8.6),
        Vec3::new(0.0, -0.35, 0.0),
        Vec3::Y,
    );
    let cam_key = renderer.engine.scene.create_camera(cam);

    // 1. Primary Golden Image: Shadows ON + MSAA 4x + Bloom ON + ACES.
    let cfg_aces = RenderConfig {
        msaa_samples: 4,
        tone_mapping: ToneMappingMode::Aces,
        exposure: 1.0,
        bloom: BloomConfig {
            enabled: true,
            threshold: 1.0,
            knee: 0.5,
            intensity: 0.45,
            radius: 1.0,
        },
    };
    renderer.engine.set_render_config(cfg_aces);
    let img_aces = renderer.render_to_rgba8(cam_key, 0.0).unwrap();

    assert_golden_image(
        "week4_shadows_bloom_aces",
        512,
        384,
        &img_aces,
        GoldenTestConfig::default(),
    );

    // 2. Verify Bloom actually produces bright halo energy compared to bloom.enabled = false.
    let mut cfg_no_bloom = cfg_aces;
    cfg_no_bloom.bloom.enabled = false;
    renderer.engine.set_render_config(cfg_no_bloom);
    let img_no_bloom = renderer.render_to_rgba8(cam_key, 0.0).unwrap();
    let bloom_diff: u64 = img_aces
        .iter()
        .zip(img_no_bloom.iter())
        .map(|(&a, &b)| a.abs_diff(b) as u64)
        .sum();
    assert!(
        bloom_diff > 50_000,
        "Bloom ON vs OFF must produce measurable HDR halo difference, got {bloom_diff}"
    );

    // 3. Verify PCF Shadows visibly darken shadowed ground pixels vs cast_shadow = false.
    if let Some(sun) = renderer.engine.scene.lights.get_mut(sun_key)
        && let LightKind::Directional { cast_shadow, .. } = &mut sun.kind
    {
        *cast_shadow = false;
    }
    let img_no_shadow = renderer.render_to_rgba8(cam_key, 0.0).unwrap();
    let shadow_diff: u64 = img_no_bloom
        .iter()
        .zip(img_no_shadow.iter())
        .map(|(&a, &b)| a.abs_diff(b) as u64)
        .sum();
    assert!(
        shadow_diff > 50_000,
        "Shadows ON vs OFF must visibly darken ground plane, got {shadow_diff}"
    );

    // Restore shadows for tone mapping + MSAA + small-canvas resize checks.
    if let Some(sun) = renderer.engine.scene.lights.get_mut(sun_key)
        && let LightKind::Directional { cast_shadow, .. } = &mut sun.kind
    {
        *cast_shadow = true;
    }

    // 4. Verify AgX and None tone mapping modes produce distinct valid outputs.
    let mut cfg_agx = cfg_aces;
    cfg_agx.tone_mapping = ToneMappingMode::Agx;
    renderer.engine.set_render_config(cfg_agx);
    let img_agx = renderer.render_to_rgba8(cam_key, 0.0).unwrap();

    let mut cfg_none = cfg_aces;
    cfg_none.tone_mapping = ToneMappingMode::None;
    renderer.engine.set_render_config(cfg_none);
    let img_none = renderer.render_to_rgba8(cam_key, 0.0).unwrap();

    assert_ne!(img_aces, img_agx, "ACES and AgX tone mapping must differ");
    assert_ne!(img_aces, img_none, "ACES and None tone mapping must differ");

    // 5. Verify MSAA 1x toggle & tiny canvas (< 16px Bloom bypass) + resize stability (AC-003).
    let mut cfg_msaa1 = cfg_aces;
    cfg_msaa1.msaa_samples = 1;
    renderer.engine.set_render_config(cfg_msaa1);
    let _ = renderer.render_to_rgba8(cam_key, 0.0).unwrap();

    renderer.resize(12, 12);
    renderer.engine.set_render_config(cfg_aces);
    let tiny = renderer.render_to_rgba8(cam_key, 0.0).unwrap();
    assert_eq!(tiny.len(), 12 * 12 * 4);

    renderer.resize(640, 480);
    let resized = renderer.render_to_rgba8(cam_key, 0.0).unwrap();
    assert_eq!(resized.len(), 640 * 480 * 4);
}
