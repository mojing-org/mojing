//! Interactive 5×5 Cook-Torrance PBR & GPU Compute HDR IBL calibration studio.
//!
//! Opens a native Metal / Vulkan / DX12 window displaying 25 spheres spanning
//! `metallic: 0.0..=1.0` (rows) and `roughness: 0.08..=1.0` (columns) under
//! GPU-prefiltered HDR IBL and an orbiting analytical key light.
//!
//! Run with:
//! ```bash
//! cargo run -p mojing-native --example pbr_ibl_studio
//! ```

use std::sync::Arc;
use std::time::Instant;

use glam::{Vec3, Vec4};
use mojing_core::Engine;
use mojing_core::geometry::GeometryData;
use mojing_core::renderer::graph::{BloomConfig, RenderConfig, ToneMappingMode};
use mojing_core::resource::{AlphaMode, CameraKey, CullMode, MeshAttachment, PbrMaterialDesc};
use mojing_core::scene::light::{LightKind, LightRecord};
use mojing_core::scene::{BackgroundMode, CameraRecord, Transform};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

struct PbrStudioState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    engine: Engine,
    camera_key: CameraKey,
    start_time: Instant,
}

impl PbrStudioState {
    fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(window.clone())
            .expect("failed to create surface");
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("failed to find GPU adapter");
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("mojing.pbr_studio_device"),
            ..Default::default()
        }))
        .expect("failed to create GPU device");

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
            exposure: 1.0,
            bloom: BloomConfig {
                enabled: true,
                intensity: 0.25,
                ..Default::default()
            },
        });
        engine.scene.background = BackgroundMode::Skybox {
            blur: 0.32,
            intensity: 0.85,
        };
        engine.scene.environment_intensity = 1.15;

        engine.scene.lights.insert(LightRecord {
            client_id: 1,
            enabled: true,
            kind: LightKind::Directional {
                direction: Vec3::new(0.6, 0.8, 0.5).normalize(),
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
                intensity: 20.0,
                range: 18.0,
            },
        });

        let sphere_geo = engine.create_geometry(&GeometryData::sphere(0.62, 36, 24));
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
                engine
                    .scene
                    .set_transform(
                        node,
                        Transform {
                            position: Vec3::new(
                                (col as f32 - 2.0) * 1.55,
                                (row as f32 - 2.0) * 1.55,
                                0.0,
                            ),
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
                            cast_shadow: false,
                            receive_shadow: false,
                        }),
                    )
                    .unwrap();
            }
        }

        let mut cam = CameraRecord::new_perspective(
            42.0f32.to_radians(),
            width as f32 / height as f32,
            0.05,
            500.0,
        );
        cam.look_at(Vec3::new(0.0, 0.0, 11.4), Vec3::ZERO, Vec3::Y);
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
        if let Some(cam) = self.engine.scene.cameras.get_mut(self.camera_key) {
            let angle = (t * 0.45).sin() * 0.45;
            cam.look_at(
                Vec3::new(
                    angle.sin() * 11.4,
                    (t * 0.3).sin() * 1.4,
                    angle.cos() * 11.4,
                ),
                Vec3::ZERO,
                Vec3::Y,
            );
        }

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
    state: Option<PbrStudioState>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_none() {
            let attrs = Window::default_attributes()
                .with_title("Mojing — 5×5 Cook-Torrance PBR & Compute HDR IBL")
                .with_inner_size(PhysicalSize::new(1120, 760));
            let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
            self.state = Some(PbrStudioState::new(window));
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
