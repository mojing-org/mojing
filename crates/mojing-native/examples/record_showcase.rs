//! Offscreen 60 FPS showcase animation renderer using [`mojing_native::HeadlessRenderer`].
//!
//! Renders 4 seamless 3-second (180-frame) looping scenes directly on the native GPU
//! (Metal / Vulkan / DX12) and pipes raw RGBA8 frames into `ffmpeg` to produce
//! web-ready H.264 `.mp4`, VP9 `.webm`, and `.png` poster assets under `website/assets/media/`.
//!
//! Run with:
//! ```bash
//! cargo run --release -p mojing-native --example record_showcase
//! ```

use std::f32::consts::TAU;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use glam::{EulerRot, Quat, Vec3, Vec4};
use mojing_core::geometry::GeometryData;
use mojing_core::renderer::graph::{BloomConfig, RenderConfig, ToneMappingMode};
use mojing_core::renderer::shadow::DirectionalShadowConfig;
use mojing_core::resource::custom_material::{
    CustomMaterialMode, CustomShaderDesc, CustomUniformBlock,
};
use mojing_core::resource::{AlphaMode, CullMode, MeshAttachment, PbrMaterialDesc};
use mojing_core::scene::instanced_pool::TransformMode;
use mojing_core::scene::light::{LightKind, LightRecord};
use mojing_core::scene::{BackgroundMode, CameraRecord, Transform};
use mojing_native::{HeadlessRenderer, save_rgba_png};

const WIDTH: u32 = 800;
const HEIGHT: u32 = 500;
const FRAMES: usize = 180; // 3.0s @ 60fps seamless loop

fn encode_loop(out_dir: &Path, stem: &str, mut render_frame: impl FnMut(usize, f32) -> Vec<u8>) {
    let mp4_path = out_dir.join(format!("{stem}.mp4"));
    let poster_path = out_dir.join(format!("{stem}.png"));
    let size_arg = format!("{WIDTH}x{HEIGHT}");

    let mut mp4_child = Command::new("ffmpeg")
        .args([
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "rgba",
            "-video_size",
            &size_arg,
            "-framerate",
            "60",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "21",
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
            mp4_path.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .spawn()
        .expect("spawn ffmpeg mp4");

    let mut mp4_stdin = mp4_child.stdin.take().unwrap();
    for frame in 0..FRAMES {
        let phase = (frame as f32 / FRAMES as f32) * TAU;
        let rgba = render_frame(frame, phase);
        if frame == 0 {
            save_rgba_png(&poster_path, WIDTH, HEIGHT, &rgba);
        }
        mp4_stdin.write_all(&rgba).expect("write frame to ffmpeg");
    }
    drop(mp4_stdin);
    let status = mp4_child.wait().expect("wait ffmpeg mp4");
    assert!(status.success(), "ffmpeg mp4 failed for {stem}");

    let mp4_kb = std::fs::metadata(&mp4_path).unwrap().len() / 1024;
    println!("Recorded {stem}: {mp4_kb} KB mp4");
}

fn record_hero_custom_wgsl(out_dir: &Path) {
    const RAW_VS: &str = r#"
struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @builtin(instance_index) instance_index: u32,
};
struct VsOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};
@vertex
fn vs_main(in: VsIn) -> VsOut {
    let obj = objects[visible_indices[in.instance_index]];
    let wp = obj.model * vec4<f32>(in.position, 1.0);
    var out: VsOut;
    out.clip_position = frame.view_proj * wp;
    out.world_pos = wp.xyz;
    out.world_normal = normalize((obj.normal_matrix * vec4<f32>(in.normal, 0.0)).xyz);
    out.uv = in.uv;
    return out;
}
"#;
    const RAW_FS: &str = r#"
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    let fresnel = pow(1.0 - max(dot(n, v), 0.0), 2.4);
    let scan = 0.65 + 0.35 * sin(in.world_pos.y * 16.0 - frame.viewport_time.z * 2.0);
    let glow = custom[0].rgb * (0.45 + fresnel * 4.0) * scan;
    return vec4<f32>(glow, clamp(0.35 + fresnel * 0.65, 0.0, 1.0));
}
"#;
    const HOOK_VS: &str = r#"
fn hook_vertex(v: PbrHookVertexInput) -> vec3<f32> {
    let wave = sin(v.position.x * 2.2 + v.time) * cos(v.position.y * 2.2 - v.time);
    return vec3<f32>(0.0, 0.0, wave * custom[0].x);
}
"#;
    const HOOK_FS: &str = r#"
fn hook_fragment(f: PbrHookFragmentInput) -> PbrHookFragmentInput {
    var out = f;
    let crest = clamp((f.world_pos.y + 0.2) * 1.4, 0.0, 1.0);
    out.base_color = vec4<f32>(mix(f.base_color.rgb, custom[1].rgb, crest), f.base_color.a);
    out.emissive = custom[1].rgb * crest * custom[0].y;
    return out;
}
"#;

    let mut r = HeadlessRenderer::new(WIDTH, HEIGHT).unwrap();
    r.engine.scene.background = BackgroundMode::Solid([0.035, 0.045, 0.075, 1.0]);
    r.engine.scene.environment_intensity = 0.9;
    r.engine.set_render_config(RenderConfig {
        msaa_samples: 4,
        tone_mapping: ToneMappingMode::Aces,
        exposure: 1.05,
        bloom: BloomConfig {
            enabled: true,
            threshold: 1.0,
            knee: 0.5,
            intensity: 0.45,
            radius: 1.0,
        },
    });
    let sun = r.engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.5, 0.85, 0.4).normalize(),
            color: Vec3::new(1.0, 0.96, 0.9),
            intensity: 2.9,
            cast_shadow: true,
        },
    });
    r.engine.scene.lights.set_shadow_config(
        sun,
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

    let plane_geo = r
        .engine
        .create_geometry(&GeometryData::plane(22.0, 22.0, 1, 1));
    let ground_mat = r.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.42, 0.46, 0.54, 1.0),
        metallic: 0.08,
        roughness: 0.8,
        cull_mode: CullMode::None,
        ..Default::default()
    });
    let ground = r.engine.scene.create_node(10, 1, true);
    r.engine
        .scene
        .set_transform(
            ground,
            Transform {
                position: Vec3::new(0.0, -1.4, 0.0),
                rotation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                scale: Vec3::ONE,
            },
        )
        .unwrap();
    r.engine
        .scene
        .attach_mesh(
            ground,
            Some(MeshAttachment {
                geometry: plane_geo,
                material: ground_mat,
                cast_shadow: false,
                receive_shadow: true,
            }),
        )
        .unwrap();

    let mut raw_u = CustomUniformBlock::default();
    raw_u.set_slot(0, [0.18, 0.85, 1.0, 1.0]);
    let raw_mat = pollster::block_on(r.engine.create_custom_material_async(CustomShaderDesc {
        mode: CustomMaterialMode::Raw,
        vertex_wgsl: RAW_VS.into(),
        fragment_wgsl: RAW_FS.into(),
        base_pbr: PbrMaterialDesc {
            alpha_mode: AlphaMode::Blend,
            cull_mode: CullMode::Back,
            ..Default::default()
        },
        uniforms: raw_u,
    }))
    .unwrap();
    let sphere_geo = r
        .engine
        .create_geometry(&GeometryData::sphere(1.05, 40, 28));
    let holo = r.engine.scene.create_node(11, 1, true);
    r.engine
        .scene
        .set_transform(
            holo,
            Transform {
                position: Vec3::new(-2.0, 0.15, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
    r.engine
        .scene
        .attach_mesh(
            holo,
            Some(MeshAttachment {
                geometry: sphere_geo,
                material: raw_mat,
                cast_shadow: false,
                receive_shadow: false,
            }),
        )
        .unwrap();

    let mut hook_u = CustomUniformBlock::default();
    hook_u.set_slot(0, [0.48, 0.6, 0.0, 0.0]);
    hook_u.set_slot(1, [0.98, 0.62, 0.14, 1.0]);
    let hook_mat = pollster::block_on(r.engine.create_custom_material_async(CustomShaderDesc {
        mode: CustomMaterialMode::PbrHook,
        vertex_wgsl: HOOK_VS.into(),
        fragment_wgsl: HOOK_FS.into(),
        base_pbr: PbrMaterialDesc {
            base_color: Vec4::new(0.24, 0.34, 0.52, 1.0),
            metallic: 0.88,
            roughness: 0.2,
            cull_mode: CullMode::None,
            ..Default::default()
        },
        uniforms: hook_u,
    }))
    .unwrap();
    let wave_geo = r
        .engine
        .create_geometry(&GeometryData::plane(3.7, 3.7, 48, 48));
    let wave = r.engine.scene.create_node(12, 1, true);
    r.engine
        .scene
        .set_transform(
            wave,
            Transform {
                position: Vec3::new(1.45, 0.28, 0.0),
                rotation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                scale: Vec3::ONE,
            },
        )
        .unwrap();
    r.engine
        .scene
        .attach_mesh(
            wave,
            Some(MeshAttachment {
                geometry: wave_geo,
                material: hook_mat,
                cast_shadow: true,
                receive_shadow: true,
            }),
        )
        .unwrap();

    let cam = CameraRecord::new_perspective(
        45.0f32.to_radians(),
        WIDTH as f32 / HEIGHT as f32,
        0.05,
        200.0,
    );
    let cam_key = r.engine.scene.create_camera(cam);

    encode_loop(out_dir, "hero-custom-wgsl", |_frame, phase| {
        if let Some(c) = r.engine.scene.cameras.get_mut(cam_key) {
            let yaw = phase.sin() * 0.24;
            c.look_at(
                Vec3::new(
                    yaw.sin() * 7.4,
                    2.7 + (phase * 2.0).sin() * 0.18,
                    yaw.cos() * 7.4,
                ),
                Vec3::new(0.0, -0.25, 0.0),
                Vec3::Y,
            );
        }
        r.render_to_rgba8(cam_key, phase).unwrap()
    });
}

fn record_pbr_ibl(out_dir: &Path) {
    let mut r = HeadlessRenderer::new(WIDTH, HEIGHT).unwrap();
    r.engine.set_render_config(RenderConfig {
        msaa_samples: 4,
        tone_mapping: ToneMappingMode::Aces,
        exposure: 1.0,
        bloom: BloomConfig {
            enabled: true,
            intensity: 0.22,
            ..Default::default()
        },
    });
    r.engine.scene.background = BackgroundMode::Skybox {
        blur: 0.35,
        intensity: 0.85,
    };
    r.engine.scene.environment_intensity = 1.15;

    r.engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.6, 0.8, 0.5).normalize(),
            color: Vec3::new(1.0, 0.96, 0.9),
            intensity: 2.2,
            cast_shadow: false,
        },
    });
    r.engine.scene.lights.insert(LightRecord {
        client_id: 2,
        enabled: true,
        kind: LightKind::Point {
            position: Vec3::new(-4.5, -2.5, 4.0),
            color: Vec3::new(0.25, 0.78, 1.0),
            intensity: 20.0,
            range: 18.0,
        },
    });

    let sphere_geo = r
        .engine
        .create_geometry(&GeometryData::sphere(0.62, 32, 24));
    let mut next_id = 10u32;
    for row in 0..5 {
        let metallic = row as f32 / 4.0;
        for col in 0..5 {
            let roughness = 0.08 + (col as f32 / 4.0) * 0.92;
            let mat = r.engine.create_pbr_material(PbrMaterialDesc {
                base_color: Vec4::new(0.94, 0.70, 0.30, 1.0),
                metallic,
                roughness,
                alpha_mode: AlphaMode::Opaque,
                cull_mode: CullMode::Back,
                ..Default::default()
            });
            let node = r.engine.scene.create_node(next_id, 1, true);
            next_id += 1;
            r.engine
                .scene
                .set_transform(
                    node,
                    Transform {
                        position: Vec3::new(
                            (col as f32 - 2.0) * 1.55,
                            (row as f32 - 2.0) * 1.45,
                            0.0,
                        ),
                        ..Default::default()
                    },
                )
                .unwrap();
            r.engine
                .scene
                .attach_mesh(
                    node,
                    Some(MeshAttachment {
                        geometry: sphere_geo,
                        material: mat,
                        cast_shadow: false,
                        receive_shadow: false,
                    }),
                )
                .unwrap();
        }
    }

    let cam = CameraRecord::new_perspective(
        42.0f32.to_radians(),
        WIDTH as f32 / HEIGHT as f32,
        0.1,
        100.0,
    );
    let cam_key = r.engine.scene.create_camera(cam);

    encode_loop(out_dir, "pbr-ibl-orbit", |_frame, phase| {
        if let Some(c) = r.engine.scene.cameras.get_mut(cam_key) {
            let yaw = phase.sin() * 0.42;
            c.look_at(
                Vec3::new(yaw.sin() * 11.2, phase.cos() * 1.1, yaw.cos() * 11.2),
                Vec3::ZERO,
                Vec3::Y,
            );
        }
        r.render_to_rgba8(cam_key, phase).unwrap()
    });
}

fn record_instancing_wave(out_dir: &Path) {
    const SIDE: usize = 120; // 14,400 animated metallic cubes
    const COUNT: usize = SIDE * SIDE;

    let mut r = HeadlessRenderer::new(WIDTH, HEIGHT).unwrap();
    r.engine.set_render_config(RenderConfig {
        msaa_samples: 4,
        tone_mapping: ToneMappingMode::Aces,
        exposure: 1.05,
        bloom: BloomConfig {
            enabled: false,
            ..Default::default()
        },
    });
    r.engine.scene.background = BackgroundMode::Solid([0.035, 0.045, 0.075, 1.0]);
    r.engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.55, 0.88, 0.45).normalize(),
            color: Vec3::new(1.0, 0.96, 0.9),
            intensity: 2.5,
            cast_shadow: false,
        },
    });

    let cube_geo = r
        .engine
        .create_geometry(&GeometryData::box_mesh(0.52, 0.52, 0.52));
    let mat = r.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::ONE,
        metallic: 0.8,
        roughness: 0.22,
        ..Default::default()
    });
    let pool_key =
        r.engine
            .create_instanced_pool(100, cube_geo, mat, COUNT, TransformMode::Trs, true);
    if let Some(pool) = r.engine.instanced_pools.get_mut(pool_key) {
        pool.set_active_count(COUNT).unwrap();
        for i in 0..COUNT {
            let gx = (i % SIDE) as f32 / SIDE as f32;
            let gz = (i / SIDE) as f32 / SIDE as f32;
            let _ = pool.set_color(
                i,
                [0.96 - gx * 0.72, 0.48 + gz * 0.35, 0.18 + gx * 0.78, 1.0],
            );
        }
    }

    let cam = CameraRecord::new_perspective(
        46.0f32.to_radians(),
        WIDTH as f32 / HEIGHT as f32,
        0.1,
        400.0,
    );
    let cam_key = r.engine.scene.create_camera(cam);

    encode_loop(out_dir, "instancing-wave", |_frame, phase| {
        if let Some(pool) = r.engine.instanced_pools.get_mut(pool_key) {
            let half = SIDE as f32 * 0.5;
            for i in 0..COUNT {
                let gx = (i % SIDE) as f32 - half;
                let gz = (i / SIDE) as f32 - half;
                let y = ((gx * 0.18 + phase).sin() + (gz * 0.18 - phase).cos()) * 1.85;
                let rot = Quat::from_euler(EulerRot::YXZ, phase + gx * 0.05, gz * 0.05, 0.0);
                let _ = pool.set_trs(i, Vec3::new(gx * 0.85, y, gz * 0.85), rot, Vec3::ONE);
            }
        }
        if let Some(c) = r.engine.scene.cameras.get_mut(cam_key) {
            c.look_at(
                Vec3::new(phase.sin() * 6.0, 12.5, 32.0 + phase.cos() * 2.5),
                Vec3::new(0.0, -1.0, 0.0),
                Vec3::Y,
            );
        }
        r.render_to_rgba8(cam_key, phase).unwrap()
    });
}

fn record_shadows_bloom(out_dir: &Path) {
    let mut r = HeadlessRenderer::new(WIDTH, HEIGHT).unwrap();
    r.engine.scene.background = BackgroundMode::Solid([0.03, 0.04, 0.065, 1.0]);
    r.engine.scene.environment_intensity = 0.55;
    r.engine.set_render_config(RenderConfig {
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
    });
    let sun = r.engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.52, 0.86, 0.42).normalize(),
            color: Vec3::new(1.0, 0.95, 0.88),
            intensity: 2.8,
            cast_shadow: true,
        },
    });
    r.engine.scene.lights.set_shadow_config(
        sun,
        DirectionalShadowConfig {
            map_size: 2048,
            left: -9.0,
            right: 9.0,
            bottom: -9.0,
            top: 9.0,
            near: 0.5,
            far: 36.0,
            depth_bias: 0.0005,
            normal_bias: 1.4,
        },
    );
    let warm_point = r.engine.scene.lights.insert(LightRecord {
        client_id: 2,
        enabled: true,
        kind: LightKind::Point {
            position: Vec3::new(2.9, 1.45, 0.0),
            color: Vec3::new(1.0, 0.62, 0.16),
            intensity: 14.0,
            range: 18.0,
        },
    });
    let cyan_point = r.engine.scene.lights.insert(LightRecord {
        client_id: 3,
        enabled: true,
        kind: LightKind::Point {
            position: Vec3::new(-2.9, 1.45, 0.0),
            color: Vec3::new(0.22, 0.74, 1.0),
            intensity: 14.0,
            range: 18.0,
        },
    });

    let plane_geo = r
        .engine
        .create_geometry(&GeometryData::plane(24.0, 24.0, 1, 1));
    let ground_mat = r.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.16, 0.18, 0.23, 1.0),
        metallic: 0.08,
        roughness: 0.78,
        cull_mode: CullMode::None,
        ..Default::default()
    });
    let ground = r.engine.scene.create_node(10, 1, true);
    r.engine
        .scene
        .set_transform(
            ground,
            Transform {
                position: Vec3::new(0.0, -1.2, 0.0),
                rotation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                scale: Vec3::ONE,
            },
        )
        .unwrap();
    r.engine
        .scene
        .attach_mesh(
            ground,
            Some(MeshAttachment {
                geometry: plane_geo,
                material: ground_mat,
                cast_shadow: false,
                receive_shadow: true,
            }),
        )
        .unwrap();

    // Central obsidian plinth & brushed-gold sculptural torus
    let plinth_geo = r
        .engine
        .create_geometry(&GeometryData::box_mesh(2.6, 0.45, 2.6));
    let plinth_mat = r.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.1, 0.12, 0.17, 1.0),
        metallic: 0.35,
        roughness: 0.42,
        ..Default::default()
    });
    let plinth = r.engine.scene.create_node(11, 1, true);
    r.engine
        .scene
        .set_transform(
            plinth,
            Transform {
                position: Vec3::new(0.0, -0.975, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
    r.engine
        .scene
        .attach_mesh(
            plinth,
            Some(MeshAttachment {
                geometry: plinth_geo,
                material: plinth_mat,
                cast_shadow: true,
                receive_shadow: true,
            }),
        )
        .unwrap();

    let torus_geo = r
        .engine
        .create_geometry(&GeometryData::torus(1.05, 0.34, 28, 64));
    let gold_mat = r.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.95, 0.72, 0.28, 1.0),
        metallic: 0.92,
        roughness: 0.18,
        ..Default::default()
    });
    let center_torus = r.engine.scene.create_node(12, 1, true);
    r.engine
        .scene
        .attach_mesh(
            center_torus,
            Some(MeshAttachment {
                geometry: torus_geo,
                material: gold_mat,
                cast_shadow: true,
                receive_shadow: true,
            }),
        )
        .unwrap();

    // Flanking columns to highlight soft shadow penumbras
    let pillar_geo = r
        .engine
        .create_geometry(&GeometryData::box_mesh(0.75, 2.6, 0.75));
    let pillar_mat = r.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.76, 0.79, 0.85, 1.0),
        metallic: 0.18,
        roughness: 0.35,
        ..Default::default()
    });
    let pillar_positions = [
        Vec3::new(-3.2, 0.1, -2.2),
        Vec3::new(3.2, 0.1, -2.2),
        Vec3::new(-3.6, 0.1, 1.8),
        Vec3::new(3.6, 0.1, 1.8),
    ];
    for (idx, pos) in pillar_positions.iter().enumerate() {
        let p = r.engine.scene.create_node(20 + idx as u32, 1, true);
        r.engine
            .scene
            .set_transform(
                p,
                Transform {
                    position: *pos,
                    ..Default::default()
                },
            )
            .unwrap();
        r.engine
            .scene
            .attach_mesh(
                p,
                Some(MeshAttachment {
                    geometry: pillar_geo,
                    material: pillar_mat,
                    cast_shadow: true,
                    receive_shadow: true,
                }),
            )
            .unwrap();
    }

    // Orbiting HDR emissive orbs
    let orb_geo = r
        .engine
        .create_geometry(&GeometryData::sphere(0.38, 32, 24));
    let amber_mat = r.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(1.0, 0.72, 0.25, 1.0),
        emissive: Vec3::new(4.8, 2.5, 0.45),
        metallic: 0.1,
        roughness: 0.15,
        ..Default::default()
    });
    let orb1 = r.engine.scene.create_node(13, 1, true);
    r.engine
        .scene
        .attach_mesh(
            orb1,
            Some(MeshAttachment {
                geometry: orb_geo,
                material: amber_mat,
                cast_shadow: true,
                receive_shadow: false,
            }),
        )
        .unwrap();

    let cyan_mat = r.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.3, 0.82, 1.0, 1.0),
        emissive: Vec3::new(0.45, 3.0, 5.2),
        metallic: 0.1,
        roughness: 0.15,
        ..Default::default()
    });
    let orb2 = r.engine.scene.create_node(14, 1, true);
    r.engine
        .scene
        .attach_mesh(
            orb2,
            Some(MeshAttachment {
                geometry: orb_geo,
                material: cyan_mat,
                cast_shadow: true,
                receive_shadow: false,
            }),
        )
        .unwrap();

    let mut cam = CameraRecord::new_perspective(
        45.0f32.to_radians(),
        WIDTH as f32 / HEIGHT as f32,
        0.05,
        50_000.0,
    );
    cam.look_at(Vec3::new(0.0, 4.4, 9.6), Vec3::new(0.0, 0.55, 0.0), Vec3::Y);
    let cam_key = r.engine.scene.create_camera(cam);

    encode_loop(out_dir, "shadows-bloom", |_frame, phase| {
        let _ = r.engine.scene.set_transform(
            center_torus,
            Transform {
                position: Vec3::new(0.0, 0.95, 0.0),
                rotation: Quat::from_euler(EulerRot::YXZ, phase, phase * 0.5, 0.0),
                scale: Vec3::ONE,
            },
        );
        let p1 = Vec3::new(
            phase.cos() * 2.9,
            1.45 + (phase * 2.0).sin() * 0.45,
            phase.sin() * 2.9,
        );
        let p2 = Vec3::new(
            (phase + std::f32::consts::PI).cos() * 2.9,
            1.45 + (phase * 2.0).cos() * 0.45,
            (phase + std::f32::consts::PI).sin() * 2.9,
        );
        let _ = r.engine.scene.set_transform(
            orb1,
            Transform {
                position: p1,
                ..Default::default()
            },
        );
        let _ = r.engine.scene.set_transform(
            orb2,
            Transform {
                position: p2,
                ..Default::default()
            },
        );
        if let Some(l) = r.engine.scene.lights.get_mut(warm_point) {
            if let LightKind::Point { position, .. } = &mut l.kind {
                *position = p1;
            }
        }
        if let Some(l) = r.engine.scene.lights.get_mut(cyan_point) {
            if let LightKind::Point { position, .. } = &mut l.kind {
                *position = p2;
            }
        }
        r.render_to_rgba8(cam_key, phase).unwrap()
    });
}

fn record_headless_pbr(out_dir: &Path) {
    let mut r = HeadlessRenderer::new(WIDTH, HEIGHT).unwrap();
    r.engine.set_render_config(RenderConfig {
        msaa_samples: 4,
        tone_mapping: ToneMappingMode::Aces,
        exposure: 1.0,
        bloom: BloomConfig {
            enabled: true,
            threshold: 1.0,
            knee: 0.5,
            intensity: 0.35,
            radius: 1.0,
        },
    });
    r.engine.scene.background = BackgroundMode::Solid([0.032, 0.043, 0.068, 1.0]);
    r.engine.scene.environment_intensity = 0.85;

    let sun = r.engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.58, 0.85, 0.45).normalize(),
            color: Vec3::new(1.0, 0.96, 0.9),
            intensity: 3.1,
            cast_shadow: true,
        },
    });
    r.engine.scene.lights.set_shadow_config(
        sun,
        DirectionalShadowConfig {
            map_size: 2048,
            left: -6.0,
            right: 6.0,
            bottom: -6.0,
            top: 6.0,
            near: 0.5,
            far: 24.0,
            depth_bias: 0.0004,
            normal_bias: 1.2,
        },
    );
    r.engine.scene.lights.insert(LightRecord {
        client_id: 2,
        enabled: true,
        kind: LightKind::Point {
            position: Vec3::new(-3.8, 2.8, -2.5),
            color: Vec3::new(0.22, 0.74, 0.97),
            intensity: 16.0,
            range: 16.0,
        },
    });
    r.engine.scene.lights.insert(LightRecord {
        client_id: 3,
        enabled: true,
        kind: LightKind::Point {
            position: Vec3::new(3.5, 1.2, 3.0),
            color: Vec3::new(0.98, 0.65, 0.2),
            intensity: 9.0,
            range: 14.0,
        },
    });

    let plane_geo = r
        .engine
        .create_geometry(&GeometryData::plane(20.0, 20.0, 1, 1));
    let ground_mat = r.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.11, 0.13, 0.18, 1.0),
        metallic: 0.12,
        roughness: 0.62,
        cull_mode: CullMode::None,
        ..Default::default()
    });
    let ground = r.engine.scene.create_node(10, 1, true);
    r.engine
        .scene
        .set_transform(
            ground,
            Transform {
                position: Vec3::new(0.0, -1.15, 0.0),
                rotation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                scale: Vec3::ONE,
            },
        )
        .unwrap();
    r.engine
        .scene
        .attach_mesh(
            ground,
            Some(MeshAttachment {
                geometry: plane_geo,
                material: ground_mat,
                cast_shadow: false,
                receive_shadow: true,
            }),
        )
        .unwrap();

    let ped_geo = r
        .engine
        .create_geometry(&GeometryData::box_mesh(2.2, 0.32, 2.2));
    let ped_mat = r.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.08, 0.1, 0.14, 1.0),
        metallic: 0.45,
        roughness: 0.32,
        ..Default::default()
    });
    let pedestal = r.engine.scene.create_node(11, 1, true);
    r.engine
        .scene
        .set_transform(
            pedestal,
            Transform {
                position: Vec3::new(0.0, -0.99, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
    r.engine
        .scene
        .attach_mesh(
            pedestal,
            Some(MeshAttachment {
                geometry: ped_geo,
                material: ped_mat,
                cast_shadow: true,
                receive_shadow: true,
            }),
        )
        .unwrap();

    let sphere_geo = r
        .engine
        .create_geometry(&GeometryData::sphere(1.05, 48, 32));
    let gold_mat = r.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.95, 0.72, 0.28, 1.0),
        metallic: 0.92,
        roughness: 0.18,
        ..Default::default()
    });
    let hero = r.engine.scene.create_node(12, 1, true);
    r.engine
        .scene
        .set_transform(
            hero,
            Transform {
                position: Vec3::new(0.0, 0.38, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
    r.engine
        .scene
        .attach_mesh(
            hero,
            Some(MeshAttachment {
                geometry: sphere_geo,
                material: gold_mat,
                cast_shadow: true,
                receive_shadow: true,
            }),
        )
        .unwrap();

    let outer_geo = r
        .engine
        .create_geometry(&GeometryData::torus(1.62, 0.06, 20, 64));
    let outer_mat = r.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.92, 0.38, 0.08, 1.0),
        metallic: 0.88,
        roughness: 0.22,
        ..Default::default()
    });
    let outer_ring = r.engine.scene.create_node(13, 1, true);
    r.engine
        .scene
        .attach_mesh(
            outer_ring,
            Some(MeshAttachment {
                geometry: outer_geo,
                material: outer_mat,
                cast_shadow: true,
                receive_shadow: false,
            }),
        )
        .unwrap();

    let inner_geo = r
        .engine
        .create_geometry(&GeometryData::torus(1.34, 0.045, 20, 64));
    let inner_mat = r.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.22, 0.74, 0.97, 1.0),
        metallic: 0.65,
        roughness: 0.2,
        emissive: Vec3::new(0.25, 1.2, 2.1),
        ..Default::default()
    });
    let inner_ring = r.engine.scene.create_node(14, 1, true);
    r.engine
        .scene
        .attach_mesh(
            inner_ring,
            Some(MeshAttachment {
                geometry: inner_geo,
                material: inner_mat,
                cast_shadow: false,
                receive_shadow: false,
            }),
        )
        .unwrap();

    let mut cam = CameraRecord::new_perspective(
        42.0f32.to_radians(),
        WIDTH as f32 / HEIGHT as f32,
        0.05,
        50_000.0,
    );
    cam.look_at(Vec3::new(0.0, 2.2, 5.8), Vec3::new(0.0, 0.35, 0.0), Vec3::Y);
    let cam_key = r.engine.scene.create_camera(cam);

    encode_loop(out_dir, "headless-pbr", |_frame, phase| {
        let _ = r.engine.scene.set_transform(
            outer_ring,
            Transform {
                position: Vec3::new(0.0, 0.38, 0.0),
                rotation: Quat::from_euler(EulerRot::YXZ, phase, 0.55 + phase.sin() * 0.2, 0.35),
                scale: Vec3::ONE,
            },
        );
        let _ = r.engine.scene.set_transform(
            inner_ring,
            Transform {
                position: Vec3::new(0.0, 0.38, 0.0),
                rotation: Quat::from_euler(EulerRot::YXZ, -phase * 2.0, -0.65, 0.45),
                scale: Vec3::ONE,
            },
        );
        r.render_to_rgba8(cam_key, phase).unwrap()
    });
}

fn record_desktop_hierarchy(out_dir: &Path) {
    let mut r = HeadlessRenderer::new(WIDTH, HEIGHT).unwrap();
    r.engine.set_render_config(RenderConfig {
        msaa_samples: 4,
        tone_mapping: ToneMappingMode::Aces,
        exposure: 1.0,
        bloom: BloomConfig {
            enabled: true,
            intensity: 0.25,
            ..Default::default()
        },
    });
    r.engine.scene.background = BackgroundMode::Solid([0.04, 0.05, 0.085, 1.0]);
    r.engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.55, 0.85, 0.45).normalize(),
            color: Vec3::new(1.0, 0.96, 0.9),
            intensity: 2.6,
            cast_shadow: false,
        },
    });

    let box_geo = r
        .engine
        .create_geometry(&GeometryData::box_mesh(1.5, 1.5, 1.5));
    let torus_geo = r
        .engine
        .create_geometry(&GeometryData::torus(0.5, 0.17, 24, 36));
    let cube_mat = r.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.24, 0.62, 0.98, 1.0),
        metallic: 0.65,
        roughness: 0.28,
        ..Default::default()
    });
    let torus_mat = r.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.98, 0.56, 0.22, 1.0),
        metallic: 0.8,
        roughness: 0.22,
        ..Default::default()
    });

    let root = r.engine.scene.create_node(1, 1, true);
    r.engine
        .scene
        .attach_mesh(
            root,
            Some(MeshAttachment {
                geometry: box_geo,
                material: cube_mat,
                cast_shadow: false,
                receive_shadow: false,
            }),
        )
        .unwrap();

    let child = r.engine.scene.create_node(2, 1, true);
    r.engine
        .scene
        .attach_mesh(
            child,
            Some(MeshAttachment {
                geometry: torus_geo,
                material: torus_mat,
                cast_shadow: false,
                receive_shadow: false,
            }),
        )
        .unwrap();
    r.engine.scene.set_parent(child, Some(root)).unwrap();

    let mut cam = CameraRecord::new_perspective(
        48.0f32.to_radians(),
        WIDTH as f32 / HEIGHT as f32,
        0.05,
        50_000.0,
    );
    cam.look_at(Vec3::new(0.0, 2.0, 5.4), Vec3::ZERO, Vec3::Y);
    let cam_key = r.engine.scene.create_camera(cam);

    encode_loop(out_dir, "desktop-hierarchy", |_frame, phase| {
        let _ = r.engine.scene.set_transform(
            root,
            Transform {
                position: Vec3::ZERO,
                rotation: Quat::from_euler(EulerRot::YXZ, phase, phase * 0.5, 0.0),
                scale: Vec3::ONE,
            },
        );
        let _ = r.engine.scene.set_transform(
            child,
            Transform {
                position: Vec3::new(2.05, 0.35, 0.0),
                rotation: Quat::from_rotation_x(phase * 2.0),
                scale: Vec3::ONE,
            },
        );
        r.render_to_rgba8(cam_key, phase).unwrap()
    });
}

fn main() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let out_dir = manifest_dir.join("../../site/website/public/assets/media");
    std::fs::create_dir_all(&out_dir).expect("create media dir");

    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--only-sync") {
        record_shadows_bloom(&out_dir);
        record_headless_pbr(&out_dir);
    } else if args.iter().any(|a| a == "--only-extra") {
        record_headless_pbr(&out_dir);
        record_desktop_hierarchy(&out_dir);
    } else {
        record_hero_custom_wgsl(&out_dir);
        record_pbr_ibl(&out_dir);
        record_instancing_wave(&out_dir);
        record_shadows_bloom(&out_dir);
        record_headless_pbr(&out_dir);
        record_desktop_hierarchy(&out_dir);
    }
    println!("Showcase videos saved to {}", out_dir.display());
}
