//! Dual-Mode Custom WGSL Materials: Raw WGSL Fresnel Hologram + PBR-Hook Animated Wave.
//!
//! Demonstrates both `CustomMaterialMode::Raw` (full custom vertex & fragment WGSL) and
//! `CustomMaterialMode::PbrHook` (splicing custom vertex wave displacement + fragment tint
//! directly into the engine's PBR, IBL, Bloom, and displaced Reverse-Z PCF shadow passes).
//!
//! Run with:
//! ```bash
//! cargo run -p mojing-native --example custom_wgsl_wave
//! ```

use std::sync::Arc;
use std::time::Instant;

use glam::{Quat, Vec3, Vec4};
use mojing_core::Engine;
use mojing_core::geometry::GeometryData;
use mojing_core::renderer::graph::{BloomConfig, RenderConfig, ToneMappingMode};
use mojing_core::renderer::shadow::DirectionalShadowConfig;
use mojing_core::resource::custom_material::{
    CustomMaterialMode, CustomShaderDesc, CustomUniformBlock,
};
use mojing_core::resource::{AlphaMode, CameraKey, CullMode, MeshAttachment, PbrMaterialDesc};
use mojing_core::scene::light::{LightKind, LightRecord};
use mojing_core::scene::{BackgroundMode, CameraRecord, Transform};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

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

struct CustomWgslState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    engine: Engine,
    camera_key: CameraKey,
    start_time: Instant,
}

impl CustomWgslState {
    fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(window.clone())
            .expect("create surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("find adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("mojing.custom_wgsl_device"),
            ..Default::default()
        }))
        .expect("create device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| {
                matches!(
                    f,
                    wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb
                )
            })
            .unwrap_or(caps.formats[0]);

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width,
            height,
            present_mode: wgpu::PresentMode::AutoVsync,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&device, &surface_config);

        let mut engine = Engine::new(device, queue, format, width, height);
        engine.scene.background = BackgroundMode::Solid([0.04, 0.05, 0.08, 1.0]);
        engine.scene.environment_intensity = 0.85;
        engine.set_render_config(RenderConfig {
            msaa_samples: 4,
            tone_mapping: ToneMappingMode::Aces,
            exposure: 1.0,
            bloom: BloomConfig {
                enabled: true,
                threshold: 1.0,
                knee: 0.5,
                intensity: 0.42,
                radius: 1.0,
            },
        });

        let sun = engine.scene.lights.insert(LightRecord {
            client_id: 1,
            enabled: true,
            kind: LightKind::Directional {
                direction: Vec3::new(0.5, 0.85, 0.4).normalize(),
                color: Vec3::new(1.0, 0.96, 0.9),
                intensity: 2.8,
                cast_shadow: true,
            },
        });
        engine.scene.lights.set_shadow_config(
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

        let ground_geo = engine.create_geometry(&GeometryData::plane(20.0, 20.0, 1, 1));
        let ground_mat = engine.create_pbr_material(PbrMaterialDesc {
            base_color: Vec4::new(0.55, 0.58, 0.64, 1.0),
            metallic: 0.05,
            roughness: 0.82,
            cull_mode: CullMode::None,
            ..Default::default()
        });
        let ground = engine.scene.create_node(10, 1, true);
        engine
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
        engine
            .scene
            .attach_mesh(
                ground,
                Some(MeshAttachment {
                    geometry: ground_geo,
                    material: ground_mat,
                    cast_shadow: false,
                    receive_shadow: true,
                }),
            )
            .unwrap();

        let mut raw_uniforms = CustomUniformBlock::default();
        raw_uniforms.set_slot(0, [0.15, 0.85, 1.0, 1.0]);
        let raw_mat = pollster::block_on(engine.create_custom_material_async(CustomShaderDesc {
            mode: CustomMaterialMode::Raw,
            vertex_wgsl: RAW_HOLOGRAM_VS.into(),
            fragment_wgsl: RAW_HOLOGRAM_FS.into(),
            base_pbr: PbrMaterialDesc {
                alpha_mode: AlphaMode::Blend,
                cull_mode: CullMode::Back,
                ..Default::default()
            },
            uniforms: raw_uniforms,
        }))
        .expect("compile raw hologram WGSL");

        let sphere_geo = engine.create_geometry(&GeometryData::sphere(1.0, 40, 28));
        let holo = engine.scene.create_node(11, 1, true);
        engine
            .scene
            .set_transform(
                holo,
                Transform {
                    position: Vec3::new(-2.1, 0.1, 0.0),
                    ..Default::default()
                },
            )
            .unwrap();
        engine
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

        let mut hook_uniforms = CustomUniformBlock::default();
        hook_uniforms.set_slot(0, [0.45, 0.55, 0.0, 0.0]);
        hook_uniforms.set_slot(1, [0.98, 0.62, 0.14, 1.0]);
        let hook_mat = pollster::block_on(engine.create_custom_material_async(CustomShaderDesc {
            mode: CustomMaterialMode::PbrHook,
            vertex_wgsl: PBR_HOOK_WAVE_VS.into(),
            fragment_wgsl: PBR_HOOK_WAVE_FS.into(),
            base_pbr: PbrMaterialDesc {
                base_color: Vec4::new(0.24, 0.36, 0.55, 1.0),
                metallic: 0.85,
                roughness: 0.22,
                cull_mode: CullMode::None,
                ..Default::default()
            },
            uniforms: hook_uniforms,
        }))
        .expect("compile PBR hook WGSL");

        let wave_geo = engine.create_geometry(&GeometryData::plane(3.6, 3.6, 48, 48));
        let wave = engine.scene.create_node(12, 1, true);
        engine
            .scene
            .set_transform(
                wave,
                Transform {
                    position: Vec3::new(1.5, 0.25, 0.0),
                    rotation: Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2),
                    scale: Vec3::ONE,
                },
            )
            .unwrap();
        engine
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

        let mut cam = CameraRecord::new_perspective(
            45.0f32.to_radians(),
            width as f32 / height as f32,
            0.05,
            500.0,
        );
        cam.look_at(Vec3::new(0.0, 2.8, 7.6), Vec3::new(0.0, -0.2, 0.0), Vec3::Y);
        let camera_key = engine.scene.create_camera(cam);

        Self {
            window,
            surface,
            surface_config,
            engine,
            camera_key,
            start_time: Instant::now(),
        }
    }

    fn resize(&mut self, size: PhysicalSize<u32>) {
        if size.width == 0 || size.height == 0 {
            return;
        }
        self.surface_config.width = size.width;
        self.surface_config.height = size.height;
        self.surface
            .configure(self.engine.device(), &self.surface_config);
        self.engine.resize(size.width, size.height);
        if let Some(cam) = self.engine.scene.cameras.get_mut(self.camera_key)
            && let mojing_core::scene::CameraKind::Perspective { aspect, .. } = &mut cam.kind
        {
            *aspect = size.width as f32 / size.height as f32;
        }
    }

    fn render(&mut self) {
        let t = self.start_time.elapsed().as_secs_f32();
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f)
            | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface
                    .configure(self.engine.device(), &self.surface_config);
                return;
            }
            _ => return,
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let _ = self.engine.render_to_view(&view, self.camera_key, t);
        self.window.pre_present_notify();
        self.engine.queue().present(frame);
    }
}

#[derive(Default)]
struct App {
    state: Option<CustomWgslState>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_none() {
            let attrs = Window::default_attributes()
                .with_title("Mojing — Raw WGSL Hologram & PBR-Hook Displaced Shadows")
                .with_inner_size(PhysicalSize::new(1120, 720));
            let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
            self.state = Some(CustomWgslState::new(window));
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(s) = self.state.as_mut() {
                    s.resize(size);
                }
            }
            WindowEvent::RedrawRequested => {
                if let Some(s) = self.state.as_mut() {
                    s.render();
                    s.window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() {
    let event_loop = EventLoop::new().expect("create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::default();
    event_loop.run_app(&mut app).expect("run app");
}
