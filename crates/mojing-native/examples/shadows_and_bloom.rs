//! Interactive Reverse-Z PCF soft shadows, 4× MSAA, 6-level Karis Bloom & ACES/AgX demo.
//!
//! Press `Space` inside the window to cycle tone mapping modes (`ACES` → `AgX` → `None`).
//!
//! Run with:
//! ```bash
//! cargo run -p mojing-native --example shadows_and_bloom
//! ```

use std::sync::Arc;
use std::time::Instant;

use glam::{Quat, Vec3, Vec4};
use mojing_core::Engine;
use mojing_core::geometry::GeometryData;
use mojing_core::renderer::graph::{BloomConfig, RenderConfig, ToneMappingMode};
use mojing_core::renderer::shadow::DirectionalShadowConfig;
use mojing_core::resource::{CameraKey, CullMode, MeshAttachment, NodeKey, PbrMaterialDesc};
use mojing_core::scene::light::{LightKind, LightRecord};
use mojing_core::scene::{BackgroundMode, CameraRecord, Transform};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

struct ShadowsBloomState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    engine: Engine,
    camera_key: CameraKey,
    orbit_orb: NodeKey,
    tone_mode: ToneMappingMode,
    start_time: Instant,
}

impl ShadowsBloomState {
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
            label: Some("mojing.shadows_bloom_device"),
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
        engine.set_render_config(RenderConfig {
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
        engine.scene.background = BackgroundMode::Solid([0.04, 0.05, 0.08, 1.0]);
        engine.scene.environment_intensity = 0.65;

        let sun = engine.scene.lights.insert(LightRecord {
            client_id: 1,
            enabled: true,
            kind: LightKind::Directional {
                direction: Vec3::new(0.55, 0.85, 0.45).normalize(),
                color: Vec3::new(1.0, 0.96, 0.9),
                intensity: 3.0,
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

        let plane_geo = engine.create_geometry(&GeometryData::plane(22.0, 22.0, 1, 1));
        let ground_mat = engine.create_pbr_material(PbrMaterialDesc {
            base_color: Vec4::new(0.52, 0.55, 0.62, 1.0),
            metallic: 0.08,
            roughness: 0.78,
            cull_mode: CullMode::None,
            ..Default::default()
        });
        let ground = engine.scene.create_node(10, 1, true);
        engine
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
        engine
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

        let sphere_geo = engine.create_geometry(&GeometryData::sphere(1.05, 48, 32));
        let gold_mat = engine.create_pbr_material(PbrMaterialDesc {
            base_color: Vec4::new(0.95, 0.72, 0.30, 1.0),
            metallic: 0.9,
            roughness: 0.2,
            ..Default::default()
        });
        let hero = engine.scene.create_node(11, 1, true);
        engine
            .scene
            .set_transform(
                hero,
                Transform {
                    position: Vec3::new(-0.8, 0.25, 0.0),
                    ..Default::default()
                },
            )
            .unwrap();
        engine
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

        let orb_geo = engine.create_geometry(&GeometryData::sphere(0.45, 32, 24));
        let emissive_mat = engine.create_pbr_material(PbrMaterialDesc {
            base_color: Vec4::new(1.0, 0.68, 0.2, 1.0),
            emissive: Vec3::new(4.2, 2.1, 0.4),
            metallic: 0.1,
            roughness: 0.25,
            ..Default::default()
        });
        let orbit_orb = engine.scene.create_node(12, 1, true);
        engine
            .scene
            .attach_mesh(
                orbit_orb,
                Some(MeshAttachment {
                    geometry: orb_geo,
                    material: emissive_mat,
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
        cam.look_at(Vec3::new(0.0, 2.8, 7.2), Vec3::new(0.0, -0.2, 0.0), Vec3::Y);
        let camera_key = engine.scene.create_camera(cam);

        Self {
            window,
            surface,
            surface_config,
            engine,
            camera_key,
            orbit_orb,
            tone_mode: ToneMappingMode::Aces,
            start_time: Instant::now(),
        }
    }

    fn cycle_tone_mapping(&mut self) {
        self.tone_mode = match self.tone_mode {
            ToneMappingMode::Aces => ToneMappingMode::Agx,
            ToneMappingMode::Agx => ToneMappingMode::None,
            ToneMappingMode::None => ToneMappingMode::Aces,
        };
        let mut cfg = self.engine.render_config();
        cfg.tone_mapping = self.tone_mode;
        self.engine.set_render_config(cfg);
        println!("Tone mapping switched to: {:?}", self.tone_mode);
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
        let _ = self.engine.scene.set_transform(
            self.orbit_orb,
            Transform {
                position: Vec3::new(t.cos() * 2.4, 0.4 + (t * 2.0).sin() * 0.45, t.sin() * 2.4),
                ..Default::default()
            },
        );
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(f) | wgpu::CurrentSurfaceTexture::Suboptimal(f) => f,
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
    state: Option<ShadowsBloomState>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_none() {
            let attrs = Window::default_attributes()
                .with_title("Mojing — Reverse-Z PCF Soft Shadows & Bloom (Space: ACES/AgX/None)")
                .with_inner_size(PhysicalSize::new(1120, 720));
            let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
            self.state = Some(ShadowsBloomState::new(window));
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
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(KeyCode::Space),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => {
                if let Some(s) = self.state.as_mut() {
                    s.cycle_tone_mapping();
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
