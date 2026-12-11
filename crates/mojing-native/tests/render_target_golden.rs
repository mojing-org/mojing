//! GPU integration & Golden Image tests for Phase 3 (`OffscreenTarget`, `ViewportRect`,
//! `ViewportTransients`, `render_to_target`, `render_to_view_with_viewport`,
//! `pick_pixel_sync_for_target`, and `readback_target_rgba8`).

use glam::{Quat, Vec3, Vec4};
use mojing_core::Engine;
use mojing_core::error::MojingError;
use mojing_core::geometry::GeometryData;
use mojing_core::renderer::graph::{BloomConfig, RenderConfig, ToneMappingMode};
use mojing_core::renderer::target::{OffscreenTarget, ViewportRect, ViewportTransients};
use mojing_core::resource::{AlphaMode, CullMode, MeshAttachment, PbrMaterialDesc};
use mojing_core::scene::light::{LightKind, LightRecord};
use mojing_core::scene::{BackgroundMode, CameraRecord, Transform};
use mojing_native::{
    GoldenTestConfig, HeadlessRenderer, assert_golden_image, readback_target_rgba8,
};

/// Creates a headless `Engine` with an explicit `color_format`, returning `None` (with a warning)
/// if no GPU adapter is available in a headless CI environment (Constitution §5).
fn try_create_engine(width: u32, height: u32, color_format: wgpu::TextureFormat) -> Option<Engine> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        ..Default::default()
    })) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("WARN: skipping GPU test (no adapter available): {e}");
            return None;
        }
    };

    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("mojing.test_offscreen_device"),
        ..Default::default()
    }))
    .expect("failed to request wgpu device");

    Some(Engine::new(device, queue, color_format, width, height))
}

#[test]
fn offscreen_target_rejects_zero_dimensions() {
    let Some(engine) = try_create_engine(64, 64, HeadlessRenderer::FORMAT) else {
        return;
    };

    let err_w = OffscreenTarget::new(&engine, 0, 128)
        .err()
        .expect("zero width must fail");
    assert!(matches!(err_w, MojingError::OutOfBounds(_)));
    assert_eq!(err_w.code(), "OUT_OF_BOUNDS");

    let err_h = OffscreenTarget::new(&engine, 128, 0)
        .err()
        .expect("zero height must fail");
    assert!(matches!(err_h, MojingError::OutOfBounds(_)));
    assert_eq!(err_h.code(), "OUT_OF_BOUNDS");

    let mut target = OffscreenTarget::new(&engine, 64, 64).expect("valid target");
    let err_rw = target.resize(engine.device(), 0, 64).unwrap_err();
    assert!(matches!(err_rw, MojingError::OutOfBounds(_)));
    assert_eq!(err_rw.code(), "OUT_OF_BOUNDS");

    let err_rh = target.resize(engine.device(), 64, 0).unwrap_err();
    assert!(matches!(err_rh, MojingError::OutOfBounds(_)));
    assert_eq!(err_rh.code(), "OUT_OF_BOUNDS");
    assert_eq!(target.dimensions(), (64, 64));
    assert_eq!(target.generation(), 1);
}

#[test]
fn offscreen_target_inherits_engine_format_and_rejects_mismatch() {
    let Some(mut rgba_engine) = try_create_engine(64, 64, wgpu::TextureFormat::Rgba8UnormSrgb)
    else {
        return;
    };
    let Some(bgra_engine) = try_create_engine(64, 64, wgpu::TextureFormat::Bgra8UnormSrgb) else {
        return;
    };

    let rgba_target = OffscreenTarget::new(&rgba_engine, 64, 64).expect("rgba target");
    assert_eq!(rgba_target.format(), wgpu::TextureFormat::Rgba8UnormSrgb);

    let mut bgra_target = OffscreenTarget::new(&bgra_engine, 64, 64).expect("bgra target");
    assert_eq!(bgra_target.format(), wgpu::TextureFormat::Bgra8UnormSrgb);

    let mut cam = CameraRecord::new_perspective(45.0_f32.to_radians(), 1.0, 0.1, 100.0);
    cam.look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
    let cam_key = rgba_engine.scene.create_camera(cam);

    let err = rgba_engine
        .render_to_target(&mut bgra_target, cam_key, 0.0)
        .unwrap_err();
    assert!(matches!(err, MojingError::BufferLayoutError(_)));
    assert_eq!(err.code(), "BUFFER_LAYOUT_ERROR");
}

#[test]
fn offscreen_target_resize_bumps_generation_and_noop_when_unchanged() {
    let Some(engine) = try_create_engine(64, 64, HeadlessRenderer::FORMAT) else {
        return;
    };

    let mut target = OffscreenTarget::new(&engine, 128, 96).expect("target");
    assert_eq!(target.generation(), 1);
    assert_eq!(target.dimensions(), (128, 96));

    // Same dimensions -> no-op, generation unchanged.
    assert!(!target.resize(engine.device(), 128, 96).unwrap());
    assert_eq!(target.generation(), 1);

    // Different dimensions -> reallocates and bumps generation.
    assert!(target.resize(engine.device(), 256, 192).unwrap());
    assert_eq!(target.generation(), 2);
    assert_eq!(target.dimensions(), (256, 192));

    // Same dimensions again -> no-op.
    assert!(!target.resize(engine.device(), 256, 192).unwrap());
    assert_eq!(target.generation(), 2);
}

#[test]
fn render_to_target_does_not_mutate_engine_dimensions_across_multiple_targets() {
    let Some(mut engine) = try_create_engine(320, 240, HeadlessRenderer::FORMAT) else {
        return;
    };
    engine.scene.background = BackgroundMode::Solid([0.1, 0.2, 0.3, 1.0]);

    let mut cam = CameraRecord::new_perspective(45.0_f32.to_radians(), 1.0, 0.1, 100.0);
    cam.look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
    let cam_key = engine.scene.create_camera(cam);

    let mut target_a = OffscreenTarget::new(&engine, 128, 96).expect("target_a");
    let mut target_b = OffscreenTarget::new(&engine, 400, 300).expect("target_b");

    engine
        .render_to_target(&mut target_a, cam_key, 0.0)
        .unwrap();
    assert_eq!(engine.dimensions(), (320, 240));

    engine
        .render_to_target(&mut target_b, cam_key, 0.0)
        .unwrap();
    assert_eq!(engine.dimensions(), (320, 240));

    let rgba_a = readback_target_rgba8(&engine, &target_a).unwrap();
    let rgba_b = readback_target_rgba8(&engine, &target_b).unwrap();
    assert_eq!(rgba_a.len(), 128 * 96 * 4);
    assert_eq!(rgba_b.len(), 400 * 300 * 4);
}

#[test]
fn pick_pixel_sync_for_target_returns_expected_gpu_pick_hit() {
    let Some(mut engine) = try_create_engine(64, 64, HeadlessRenderer::FORMAT) else {
        return;
    };
    engine.scene.background = BackgroundMode::Solid([0.05, 0.05, 0.08, 1.0]);

    let cube_geo = engine.create_geometry(&GeometryData::box_mesh(2.0, 2.0, 2.0));
    let mat = engine.create_pbr_material(PbrMaterialDesc::default());
    let node = engine.scene.create_node(77, 1, true);
    engine
        .scene
        .set_transform(
            node,
            Transform {
                position: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        )
        .unwrap();
    engine
        .scene
        .attach_mesh(
            node,
            Some(MeshAttachment {
                geometry: cube_geo,
                material: mat,
                cast_shadow: true,
                receive_shadow: true,
            }),
        )
        .unwrap();

    let mut cam = CameraRecord::new_perspective(45.0_f32.to_radians(), 1.0, 0.1, 100.0);
    cam.look_at(Vec3::new(0.0, 0.0, 6.0), Vec3::ZERO, Vec3::Y);
    let cam_key = engine.scene.create_camera(cam);

    let mut target = OffscreenTarget::new(&engine, 256, 256).expect("pick target");
    engine.render_to_target(&mut target, cam_key, 0.0).unwrap();

    // Center pixel hits the cube (`node_id = 77`) at front face z = +1.0.
    let hit = engine
        .pick_pixel_sync_for_target(&target, 128, 128, cam_key, 0.0)
        .unwrap()
        .expect("center pixel must hit cube 77");
    assert_eq!(hit.node_id, 77);
    assert_eq!(hit.instance_id, 0);
    assert!(
        (hit.world_position.z - 1.0).abs() < 0.08,
        "expected world_position.z ~ 1.0, got {}",
        hit.world_position.z
    );

    // Corner background & out-of-bounds return None cleanly.
    assert_eq!(
        engine
            .pick_pixel_sync_for_target(&target, 2, 2, cam_key, 0.0)
            .unwrap(),
        None
    );
    assert_eq!(
        engine
            .pick_pixel_sync_for_target(&target, 999, 999, cam_key, 0.0)
            .unwrap(),
        None
    );

    // Global engine dimensions remain untouched.
    assert_eq!(engine.dimensions(), (64, 64));
}

#[test]
fn readback_target_rgba8_handles_unaligned_widths_and_bgra_swizzle() {
    let width = 257;
    let height = 133;
    let Some(mut rgba_engine) = try_create_engine(64, 64, wgpu::TextureFormat::Rgba8UnormSrgb)
    else {
        return;
    };
    let Some(mut bgra_engine) = try_create_engine(64, 64, wgpu::TextureFormat::Bgra8UnormSrgb)
    else {
        return;
    };

    let render_cfg = RenderConfig {
        msaa_samples: 1,
        tone_mapping: ToneMappingMode::None,
        exposure: 1.0,
        bloom: BloomConfig {
            enabled: false,
            ..Default::default()
        },
    };
    // Distinct R != G != B channels so BGRA->RGBA swizzle bugs are immediately caught.
    let bg = BackgroundMode::Solid([0.8, 0.25, 0.05, 1.0]);

    rgba_engine.set_render_config(render_cfg);
    rgba_engine.scene.background = bg;
    let mut cam = CameraRecord::new_perspective(45.0_f32.to_radians(), 1.0, 0.1, 100.0);
    cam.look_at(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
    let rgba_cam = rgba_engine.scene.create_camera(cam);
    let mut rgba_target = OffscreenTarget::new(&rgba_engine, width, height).unwrap();
    rgba_engine
        .render_to_target(&mut rgba_target, rgba_cam, 0.0)
        .unwrap();
    let rgba_pixels = readback_target_rgba8(&rgba_engine, &rgba_target).unwrap();
    assert_eq!(rgba_pixels.len(), (width * height * 4) as usize);

    bgra_engine.set_render_config(render_cfg);
    bgra_engine.scene.background = bg;
    let bgra_cam = bgra_engine.scene.create_camera(cam);
    let mut bgra_target = OffscreenTarget::new(&bgra_engine, width, height).unwrap();
    bgra_engine
        .render_to_target(&mut bgra_target, bgra_cam, 0.0)
        .unwrap();
    let bgra_swizzled = readback_target_rgba8(&bgra_engine, &bgra_target).unwrap();
    assert_eq!(bgra_swizzled.len(), (width * height * 4) as usize);

    // Check first, middle, and last pixel to confirm row-padding stripping & BGRA->RGBA swizzle.
    for px in [
        0usize,
        (width * height / 2) as usize,
        (width * height - 1) as usize,
    ] {
        let base = px * 4;
        let r = rgba_pixels[base];
        let g = rgba_pixels[base + 1];
        let b = rgba_pixels[base + 2];
        assert!(r > g && g > b, "expected R > G > B, got ({r}, {g}, {b})");
        for c in 0..4 {
            assert!(
                rgba_pixels[base + c].abs_diff(bgra_swizzled[base + c]) <= 2,
                "BGRA->RGBA swizzle mismatch at pixel {px} channel {c}: rgba={} vs bgra_swizzled={}",
                rgba_pixels[base + c],
                bgra_swizzled[base + c]
            );
        }
    }

    // Unsupported format (`Rgba16Float`) returns BufferLayoutError.
    if let Some(hdr_engine) = try_create_engine(32, 32, wgpu::TextureFormat::Rgba16Float) {
        let hdr_target = OffscreenTarget::new(&hdr_engine, 32, 32).unwrap();
        let err = readback_target_rgba8(&hdr_engine, &hdr_target).unwrap_err();
        assert!(matches!(err, MojingError::BufferLayoutError(_)));
        assert_eq!(err.code(), "BUFFER_LAYOUT_ERROR");
    }
}

#[test]
fn offscreen_target_matches_committed_golden_baseline() {
    let Some(mut engine) = try_create_engine(128, 128, HeadlessRenderer::FORMAT) else {
        return;
    };
    engine.set_render_config(RenderConfig {
        msaa_samples: 1,
        tone_mapping: ToneMappingMode::Aces,
        exposure: 1.0,
        bloom: BloomConfig {
            enabled: false,
            ..Default::default()
        },
    });
    engine.scene.background = BackgroundMode::Skybox {
        blur: 0.35,
        intensity: 0.85,
    };
    engine.scene.environment_intensity = 1.1;

    let mut cam = CameraRecord::new_perspective(42.0_f32.to_radians(), 1.0, 0.1, 100.0);
    cam.look_at(Vec3::new(0.0, 0.0, 11.2), Vec3::ZERO, Vec3::Y);
    let cam_key = engine.scene.create_camera(cam);

    engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.6, 0.8, 0.5),
            color: Vec3::new(1.0, 0.96, 0.9),
            intensity: 2.2,
            cast_shadow: false,
        },
    });
    engine.scene.lights.insert(LightRecord {
        client_id: 2,
        enabled: true,
        kind: LightKind::Point {
            position: Vec3::new(-4.5, -2.5, 4.0),
            color: Vec3::new(0.25, 0.78, 1.0),
            intensity: 18.0,
            range: 16.0,
        },
    });
    engine.scene.lights.insert(LightRecord {
        client_id: 3,
        enabled: true,
        kind: LightKind::Spot {
            position: Vec3::new(4.5, 3.0, 5.0),
            direction: Vec3::new(-0.5, -0.35, -0.75),
            color: Vec3::new(1.0, 0.52, 0.28),
            intensity: 24.0,
            range: 20.0,
            inner_cone_cos: 18.0_f32.to_radians().cos(),
            outer_cone_cos: 32.0_f32.to_radians().cos(),
        },
    });

    let sphere_geo = engine.create_geometry(&GeometryData::sphere(0.62, 32, 24));
    let mut next_id = 10u32;
    for row in 0..5 {
        let metallic = row as f32 / 4.0;
        for col in 0..5 {
            let roughness = 0.08 + (col as f32 / 4.0) * 0.92;
            let mat = engine.create_pbr_material(PbrMaterialDesc {
                base_color: Vec4::new(0.92, 0.72, 0.34, 1.0),
                metallic,
                roughness,
                alpha_mode: AlphaMode::Opaque,
                cull_mode: CullMode::Back,
                ..Default::default()
            });
            let node = engine.scene.create_node(next_id, 1, true);
            next_id += 1;
            let x = (col as f32 - 2.0) * 1.55;
            let y = (row as f32 - 2.0) * 1.55;
            engine
                .scene
                .set_transform(
                    node,
                    Transform {
                        position: Vec3::new(x, y, 0.0),
                        ..Default::default()
                    },
                )
                .unwrap();
            engine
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

    // Start at 256x256, render once, then dynamically resize to 640x640 before Golden comparison.
    let mut target = OffscreenTarget::new(&engine, 256, 256).unwrap();
    engine.render_to_target(&mut target, cam_key, 0.0).unwrap();
    assert!(target.resize(engine.device(), 640, 640).unwrap());
    assert_eq!(target.generation(), 2);

    engine.render_to_target(&mut target, cam_key, 0.0).unwrap();
    assert_eq!(engine.dimensions(), (128, 128));

    let rgba = readback_target_rgba8(&engine, &target).unwrap();
    assert_golden_image(
        "week2_pbr_grid_ibl",
        640,
        640,
        &rgba,
        GoldenTestConfig {
            max_channel_diff: 2,
            max_mismatched_ratio: 0.001,
        },
    );
}

#[test]
fn render_to_view_with_viewport_split_screen_golden() {
    let width = 512;
    let height = 256;
    let Some(mut engine) = try_create_engine(64, 64, HeadlessRenderer::FORMAT) else {
        return;
    };
    engine.set_render_config(RenderConfig {
        msaa_samples: 1,
        tone_mapping: ToneMappingMode::Aces,
        exposure: 1.0,
        bloom: BloomConfig {
            enabled: false,
            ..Default::default()
        },
    });
    engine.scene.background = BackgroundMode::Solid([0.06, 0.08, 0.14, 1.0]);

    engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.5, 0.85, 0.6),
            color: Vec3::new(1.0, 0.96, 0.92),
            intensity: 2.5,
            cast_shadow: false,
        },
    });

    // Gold sphere on the left, cyan cube on the right.
    let sphere_geo = engine.create_geometry(&GeometryData::sphere(0.85, 32, 24));
    let sphere_mat = engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.95, 0.72, 0.22, 1.0),
        metallic: 0.85,
        roughness: 0.25,
        ..Default::default()
    });
    let n1 = engine.scene.create_node(10, 1, true);
    engine
        .scene
        .set_transform(
            n1,
            Transform {
                position: Vec3::new(-1.1, 0.0, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
    engine
        .scene
        .attach_mesh(
            n1,
            Some(MeshAttachment {
                geometry: sphere_geo,
                material: sphere_mat,
                cast_shadow: true,
                receive_shadow: true,
            }),
        )
        .unwrap();

    let box_geo = engine.create_geometry(&GeometryData::box_mesh(1.3, 1.3, 1.3));
    let box_mat = engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.18, 0.78, 0.92, 1.0),
        metallic: 0.15,
        roughness: 0.35,
        ..Default::default()
    });
    let n2 = engine.scene.create_node(11, 1, true);
    engine
        .scene
        .set_transform(
            n2,
            Transform {
                position: Vec3::new(1.1, 0.0, 0.0),
                rotation: Quat::from_euler(glam::EulerRot::YXZ, 0.55, 0.35, 0.0),
                scale: Vec3::ONE,
            },
        )
        .unwrap();
    engine
        .scene
        .attach_mesh(
            n2,
            Some(MeshAttachment {
                geometry: box_geo,
                material: box_mat,
                cast_shadow: true,
                receive_shadow: true,
            }),
        )
        .unwrap();

    let mut cam_left = CameraRecord::new_perspective(45.0_f32.to_radians(), 1.0, 0.1, 100.0);
    cam_left.look_at(Vec3::new(-2.0, 1.0, 4.8), Vec3::ZERO, Vec3::Y);
    let cam_left_key = engine.scene.create_camera(cam_left);

    let mut cam_right = CameraRecord::new_perspective(45.0_f32.to_radians(), 1.0, 0.1, 100.0);
    cam_right.look_at(Vec3::new(2.2, 2.4, 4.2), Vec3::ZERO, Vec3::Y);
    let cam_right_key = engine.scene.create_camera(cam_right);

    let target = OffscreenTarget::new(&engine, width, height).unwrap();
    let mut transients_left = ViewportTransients::default();
    let mut transients_right = ViewportTransients::default();

    // Zero-dimension viewport must fail with OutOfBounds.
    let zero_err = engine
        .render_to_view_with_viewport(
            target.view(),
            (width, height),
            ViewportRect {
                x: 0,
                y: 0,
                width: 0,
                height: 256,
            },
            &mut transients_left,
            cam_left_key,
            0.0,
        )
        .unwrap_err();
    assert!(matches!(zero_err, MojingError::OutOfBounds(_)));
    assert_eq!(zero_err.code(), "OUT_OF_BOUNDS");

    // Render left and right viewports separately onto the same target view.
    let vp_left = ViewportRect::new(0, 0, 256, 256).unwrap();
    let vp_right = ViewportRect::new(256, 0, 256, 256).unwrap();

    engine
        .render_to_view_with_viewport(
            target.view(),
            (width, height),
            vp_left,
            &mut transients_left,
            cam_left_key,
            0.0,
        )
        .unwrap();
    engine
        .render_to_view_with_viewport(
            target.view(),
            (width, height),
            vp_right,
            &mut transients_right,
            cam_right_key,
            0.0,
        )
        .unwrap();

    let rgba = readback_target_rgba8(&engine, &target).unwrap();
    assert_eq!(rgba.len(), (width * height * 4) as usize);

    // Verify neither half was wiped to black/transparent and the two halves differ visually.
    let mut left_non_bg = 0usize;
    let mut right_non_bg = 0usize;
    let mut diff_between_halves = 0usize;
    for y in 0..height as usize {
        for x in 0..256usize {
            let li = (y * width as usize + x) * 4;
            let ri = (y * width as usize + (x + 256)) * 4;
            if rgba[li] > 35 || rgba[li + 1] > 35 || rgba[li + 2] > 50 {
                left_non_bg += 1;
            }
            if rgba[ri] > 35 || rgba[ri + 1] > 35 || rgba[ri + 2] > 50 {
                right_non_bg += 1;
            }
            if rgba[li].abs_diff(rgba[ri]) > 10
                || rgba[li + 1].abs_diff(rgba[ri + 1]) > 10
                || rgba[li + 2].abs_diff(rgba[ri + 2]) > 10
            {
                diff_between_halves += 1;
            }
        }
    }
    assert!(
        left_non_bg > 500,
        "left viewport appears empty/cleared: only {left_non_bg} non-bg pixels"
    );
    assert!(
        right_non_bg > 500,
        "right viewport appears empty/cleared: only {right_non_bg} non-bg pixels"
    );
    assert!(
        diff_between_halves > 500,
        "left and right cameras should produce distinct split-screen views"
    );

    assert_golden_image(
        "split_viewport_golden",
        width,
        height,
        &rgba,
        GoldenTestConfig {
            max_channel_diff: 4,
            max_mismatched_ratio: 0.005,
        },
    );
}
