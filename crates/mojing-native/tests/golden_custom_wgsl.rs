//! Native Headless Golden Image test for Spec 005 Dual-Mode Custom WGSL Materials:
//! - Left: Raw WGSL holographic energy sphere (`CustomMaterialMode::Raw`) with Fresnel rim,
//!   animated scanlines, and custom uniform color (`custom[0]`).
//! - Right: PBR-Hook animated vertex-wave metallic mesh (`CustomMaterialMode::PbrHook`)
//!   inheriting full HDR IBL, Bloom, and casting a matching displaced PCF shadow silhouette
//!   onto a ground plane (`AC-003`, `AC-005`).

use glam::{Quat, Vec3, Vec4};
use mojing_core::geometry::GeometryData;
use mojing_core::renderer::graph::{BloomConfig, RenderConfig, ToneMappingMode};
use mojing_core::renderer::shadow::DirectionalShadowConfig;
use mojing_core::resource::custom_material::{
    CustomMaterialMode, CustomShaderDesc, CustomUniformBlock,
};
use mojing_core::resource::{AlphaMode, CullMode, MeshAttachment, PbrMaterialDesc};
use mojing_core::scene::light::{LightKind, LightRecord};
use mojing_core::scene::{BackgroundMode, CameraRecord, Transform};
use mojing_native::{GoldenTestConfig, HeadlessRenderer, assert_golden_image};

const RAW_HOLOGRAM_VS: &str = r#"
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

const RAW_HOLOGRAM_FS: &str = r#"
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n = normalize(in.world_normal);
    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    let fresnel = pow(1.0 - max(dot(n, v), 0.0), 2.5);
    let scan = 0.65 + 0.35 * sin(in.world_pos.y * 18.0 - frame.viewport_time.z * 4.0);
    let glow = custom[0].rgb * (0.45 + fresnel * 3.8) * scan;
    return vec4<f32>(glow, clamp(0.35 + fresnel * 0.65, 0.0, 1.0));
}
"#;

const PBR_HOOK_WAVE_VS: &str = r#"
fn hook_vertex(v: PbrHookVertexInput) -> vec3<f32> {
    let wave = sin(v.position.x * 2.2 + v.time * 2.0) * cos(v.position.y * 2.2 - v.time * 1.5);
    return vec3<f32>(0.0, 0.0, wave * custom[0].x);
}
"#;

const PBR_HOOK_WAVE_FS: &str = r#"
fn hook_fragment(f: PbrHookFragmentInput) -> PbrHookFragmentInput {
    var out = f;
    let crest = clamp((f.world_pos.y + 0.2) * 1.4, 0.0, 1.0);
    out.base_color = vec4<f32>(mix(f.base_color.rgb, custom[1].rgb, crest), f.base_color.a);
    out.emissive = custom[1].rgb * crest * custom[0].y;
    return out;
}
"#;

#[test]
fn golden_week5_custom_wgsl_raw_and_pbr_hook() {
    let width = 512;
    let height = 384;
    let mut renderer = HeadlessRenderer::new(width, height).expect("headless GPU init failed");
    renderer.engine.scene.background = BackgroundMode::Solid([0.04, 0.05, 0.08, 1.0]);
    renderer.engine.scene.environment_intensity = 0.85;
    renderer.engine.set_render_config(RenderConfig {
        msaa_samples: 4,
        tone_mapping: ToneMappingMode::Aces,
        exposure: 1.0,
        bloom: BloomConfig {
            enabled: true,
            threshold: 1.0,
            knee: 0.5,
            intensity: 0.4,
            radius: 1.0,
        },
    });

    let sun_key = renderer.engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.5, 0.85, 0.4).normalize(),
            color: Vec3::new(1.0, 0.96, 0.9),
            intensity: 2.8,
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

    // Ground plane receiving shadows from the PBR-Hook displaced wave mesh.
    let ground_geo = renderer
        .engine
        .create_geometry(&GeometryData::plane(20.0, 20.0, 1, 1));
    let ground_mat = renderer.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.65, 0.68, 0.74, 1.0),
        metallic: 0.05,
        roughness: 0.82,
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
                position: Vec3::new(0.0, -1.4, 0.0),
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
                geometry: ground_geo,
                material: ground_mat,
                cast_shadow: false,
                receive_shadow: true,
            }),
        )
        .unwrap();

    // Left: Raw WGSL cyan holographic sphere.
    let mut raw_uniforms = CustomUniformBlock::default();
    raw_uniforms.set_slot(0, [0.15, 0.85, 1.0, 1.0]);
    let raw_mat = pollster::block_on(renderer.engine.create_custom_material_async(
        CustomShaderDesc {
            mode: CustomMaterialMode::Raw,
            vertex_wgsl: RAW_HOLOGRAM_VS.into(),
            fragment_wgsl: RAW_HOLOGRAM_FS.into(),
            base_pbr: PbrMaterialDesc {
                alpha_mode: AlphaMode::Blend,
                cull_mode: CullMode::Back,
                ..Default::default()
            },
            uniforms: raw_uniforms,
        },
    ))
    .expect("Raw WGSL hologram must compile cleanly");

    let sphere_geo = renderer
        .engine
        .create_geometry(&GeometryData::sphere(1.05, 36, 24));
    let raw_node = renderer.engine.scene.create_node(20, 1, true);
    renderer
        .engine
        .scene
        .set_transform(
            raw_node,
            Transform {
                position: Vec3::new(-1.85, 0.25, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        )
        .unwrap();
    renderer
        .engine
        .scene
        .attach_mesh(
            raw_node,
            Some(MeshAttachment {
                geometry: sphere_geo,
                material: raw_mat,
                cast_shadow: false,
                receive_shadow: false,
            }),
        )
        .unwrap();

    // Right: PBR-Hook animated vertex-wave metallic sheet casting a matching shadow.
    let mut hook_uniforms = CustomUniformBlock::default();
    hook_uniforms.set_slot(0, [0.42, 0.85, 0.0, 0.0]); // x = amplitude, y = crest emissive
    hook_uniforms.set_slot(1, [0.95, 0.52, 0.18, 1.0]); // crest gold/orange tint
    let hook_mat = pollster::block_on(renderer.engine.create_custom_material_async(
        CustomShaderDesc {
            mode: CustomMaterialMode::PbrHook,
            vertex_wgsl: PBR_HOOK_WAVE_VS.into(),
            fragment_wgsl: PBR_HOOK_WAVE_FS.into(),
            base_pbr: PbrMaterialDesc {
                base_color: Vec4::new(0.22, 0.45, 0.88, 1.0),
                metallic: 0.88,
                roughness: 0.22,
                cull_mode: CullMode::None,
                ..Default::default()
            },
            uniforms: hook_uniforms,
        },
    ))
    .expect("PBR-Hook wave shader must compile cleanly");

    // Build a horizontal wave grid in XZ so Y-axis vertex displacement ripples vertically.
    let wave_geo_xy = GeometryData::plane(3.2, 3.2, 48, 48);
    let wave_geo = renderer.engine.create_geometry(&wave_geo_xy);
    let hook_node = renderer.engine.scene.create_node(21, 1, true);
    renderer
        .engine
        .scene
        .set_transform(
            hook_node,
            Transform {
                position: Vec3::new(1.55, 0.35, 0.0),
                rotation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                scale: Vec3::ONE,
            },
        )
        .unwrap();
    renderer
        .engine
        .scene
        .attach_mesh(
            hook_node,
            Some(MeshAttachment {
                geometry: wave_geo,
                material: hook_mat,
                cast_shadow: true,
                receive_shadow: true,
            }),
        )
        .unwrap();

    let mut cam = CameraRecord::new_perspective(
        45.0_f32.to_radians(),
        width as f32 / height as f32,
        0.1,
        100.0,
    );
    cam.look_at(
        Vec3::new(0.0, 3.1, 6.8),
        Vec3::new(0.0, -0.25, 0.0),
        Vec3::Y,
    );
    let cam_key = renderer.engine.scene.create_camera(cam);

    let img_cyan = renderer.render_to_rgba8(cam_key, 1.25).unwrap();
    assert_golden_image(
        "week5_custom_wgsl_raw_and_pbr_hook",
        width,
        height,
        &img_cyan,
        GoldenTestConfig::default(),
    );

    // Dynamic uniform update (slot 0 -> magenta) must visibly update Raw hologram on next frame.
    renderer
        .engine
        .update_custom_uniform(raw_mat, 0, [1.0, 0.15, 0.75, 1.0])
        .unwrap();
    let img_magenta = renderer.render_to_rgba8(cam_key, 1.25).unwrap();
    assert_ne!(
        img_cyan, img_magenta,
        "Updating custom uniform slot 0 must visibly change rendered Raw WGSL hologram"
    );
}
