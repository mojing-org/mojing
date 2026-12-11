//! 100,000 dynamic PBR cubes with GPU Compute frustum culling and single indirect draw.
//!
//! Writes tightly packed 48-byte TRS transforms directly into an `InstancedPool` every frame
//! and lets `cull_instances.wgsl` perform 6-plane frustum culling + atomic stream compaction
//! into a single `draw_indexed_indirect` submission.
//!
//! Run in release mode for maximum CPU animation throughput:
//! ```bash
//! cargo run --release -p mojing-native --example instancing_100k
//! ```

use std::sync::Arc;
use std::time::Instant;

use glam::{EulerRot, Quat, Vec3, Vec4};
use mojing_core::Engine;
use mojing_core::geometry::GeometryData;
use mojing_core::renderer::graph::{BloomConfig, RenderConfig, ToneMappingMode};
use mojing_core::resource::{AlphaMode, CameraKey, CullMode, PbrMaterialDesc};
use mojing_core::scene::instanced_pool::{InstancedPoolKey, TransformMode};
use mojing_core::scene::light::{LightKind, LightRecord};
use mojing_core::scene::{BackgroundMode, CameraRecord};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

const INSTANCE_COUNT: usize = 100_000;
const GRID_SIDE: usize = 316; // 316 * 316 = 99,856 (~100k)

struct Instancing100kState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    engine: Engine,
    camera_key: CameraKey,
    pool_key: InstancedPoolKey,
    start_time: Instant,
    last_log: Instant,
}

impl Instancing100kState {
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
            label: Some("mojing.instancing_100k_device"),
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
            msaa_samples: 1,
            tone_mapping: ToneMappingMode::Aces,
            exposure: 1.0,
            bloom: BloomConfig {
                enabled: false,
                ..Default::default()
            },
        });
        engine.scene.background = BackgroundMode::Solid([0.04, 0.05, 0.08, 1.0]);
        engine.scene.lights.insert(LightRecord {
            client_id: 1,
            enabled: true,
            kind: LightKind::Directional {
                direction: Vec3::new(0.55, 0.88, 0.45).normalize(),
                color: Vec3::new(1.0, 0.96, 0.9),
                intensity: 2.4,
                cast_shadow: false,
            },
        });

        let cube_geo = engine.create_geometry(&GeometryData::box_mesh(0.5, 0.5, 0.5));
        let pbr_mat = engine.create_pbr_material(PbrMaterialDesc {
            base_color: Vec4::ONE,
            metallic: 0.78,
            roughness: 0.24,
            alpha_mode: AlphaMode::Opaque,
            cull_mode: CullMode::Back,
            ..Default::default()
        });

        let pool_key = engine.create_instanced_pool(
            100,
            cube_geo,
            pbr_mat,
            INSTANCE_COUNT,
            TransformMode::Trs,
            true,
        );
        if let Some(pool) = engine.instanced_pools.get_mut(pool_key) {
            pool.set_active_count(INSTANCE_COUNT).unwrap();
            for i in 0..INSTANCE_COUNT {
                let gx = (i % GRID_SIDE) as f32 / GRID_SIDE as f32;
                let gz = (i / GRID_SIDE) as f32 / GRID_SIDE as f32;
                let _ = pool.set_color(
                    i,
                    [0.95 - gx * 0.65, 0.42 + gz * 0.45, 0.25 + gx * 0.7, 1.0],
                );
            }
        }

        let mut cam = CameraRecord::new_perspective(
            48.0f32.to_radians(),
            width as f32 / height as f32,
            0.1,
            1200.0,
        );
        cam.look_at(Vec3::new(0.0, 18.0, 56.0), Vec3::ZERO, Vec3::Y);
        let camera_key = engine.scene.create_camera(cam);

        Self {
            window,
            surface,
            surface_config,
            engine,
            camera_key,
            pool_key,
            start_time: Instant::now(),
            last_log: Instant::now(),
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
        if let Some(pool) = self.engine.instanced_pools.get_mut(self.pool_key) {
            let half = GRID_SIDE as f32 * 0.5;
            for i in 0..INSTANCE_COUNT {
                let gx = (i % GRID_SIDE) as f32 - half;
                let gz = (i / GRID_SIDE) as f32 - half;
                let y = ((gx * 0.14 + t * 1.8).sin() + (gz * 0.14 - t * 1.4).cos()) * 2.2;
                let rot = Quat::from_euler(EulerRot::YXZ, t * 0.6 + gx * 0.04, gz * 0.04, 0.0);
                let _ = pool.set_trs(i, Vec3::new(gx * 0.9, y, gz * 0.9), rot, Vec3::ONE);
            }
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

        if self.last_log.elapsed().as_secs_f32() >= 1.0 {
            let s = self.engine.frame_stats();
            println!(
                "Instances: {} | Visible: {} (Culled {:.1}%) | Draws: {}",
                s.total_instances,
                s.visible_instances,
                s.culled_ratio * 100.0,
                s.draw_calls
            );
            self.last_log = Instant::now();
        }
    }
}

#[derive(Default)]
struct App {
    state: Option<Instancing100kState>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_none() {
            let attrs = Window::default_attributes()
                .with_title("Mojing — 100,000 GPU-Culled Dynamic PBR Cubes")
                .with_inner_size(PhysicalSize::new(1200, 760));
            let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
            self.state = Some(Instancing100kState::new(window));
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
