//! Offscreen PBR Studio & High-Res PNG Export example (Interactive Window + `--headless` CLI mode).
//!
//! Matches the Mojing website showcase and `gpujs` Playground `?demo=offscreen-png`:
//! a brushed-gold metallic centerpiece sphere on an obsidian pedestal surrounded by
//! rotating molten-copper and optical-cyan rings under three-point studio lighting.
//!
//! - **Interactive desktop window (default)**: opens a live 60 FPS window; press `S`
//!   at any time to export a `1280x720` offscreen PNG (`mojing_headless_output.png`).
//! - **Pure headless CLI mode (`--headless`)**: renders directly offscreen without
//!   opening any OS window (ideal for CI visual regression and servers).
//!
//! Run with:
//! ```bash
//! cargo run -p mojing-native --example headless_png
//! cargo run -p mojing-native --example headless_png -- --headless
//! ```

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use glam::{EulerRot, Quat, Vec3, Vec4};
use mojing_core::Engine;
use mojing_core::geometry::GeometryData;
use mojing_core::renderer::graph::{BloomConfig, RenderConfig, ToneMappingMode};
use mojing_core::renderer::shadow::DirectionalShadowConfig;
use mojing_core::resource::{CameraKey, CullMode, MeshAttachment, NodeKey, PbrMaterialDesc};
use mojing_core::scene::light::{LightKind, LightRecord};
use mojing_core::scene::{BackgroundMode, CameraRecord, Transform};
use mojing_native::{HeadlessRenderer, save_rgba_png};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Window, WindowId};

struct StudioNodes {
    camera_key: CameraKey,
    outer_ring: NodeKey,
    inner_ring: NodeKey,
}

/// Builds the shared brushed-gold PBR studio scene into any `Engine` (windowed or headless).
fn build_studio_scene(engine: &mut Engine, aspect: f32) -> StudioNodes {
    engine.set_render_config(RenderConfig {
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
    engine.scene.background = BackgroundMode::Solid([0.032, 0.043, 0.068, 1.0]);
    engine.scene.environment_intensity = 0.85;

    // Three-point studio lighting with texel-snapped Reverse-Z PCF soft shadows.
    let sun_key = engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.58, 0.85, 0.45).normalize(),
            color: Vec3::new(1.0, 0.96, 0.9),
            intensity: 3.1,
            cast_shadow: true,
        },
    });
    engine.scene.lights.set_shadow_config(
        sun_key,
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
    engine.scene.lights.insert(LightRecord {
        client_id: 2,
        enabled: true,
        kind: LightKind::Point {
            position: Vec3::new(-3.8, 2.8, -2.5),
            color: Vec3::new(0.22, 0.74, 0.97),
            intensity: 16.0,
            range: 16.0,
        },
    });
    engine.scene.lights.insert(LightRecord {
        client_id: 3,
        enabled: true,
        kind: LightKind::Point {
            position: Vec3::new(3.5, 1.2, 3.0),
            color: Vec3::new(0.98, 0.65, 0.2),
            intensity: 9.0,
            range: 14.0,
        },
    });

    // Studio cyclorama floor & obsidian pedestal.
    let plane_geo = engine.create_geometry(&GeometryData::plane(20.0, 20.0, 1, 1));
    let ground_mat = engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.11, 0.13, 0.18, 1.0),
        metallic: 0.12,
        roughness: 0.62,
        cull_mode: CullMode::None,
        ..Default::default()
    });
    let ground = engine.scene.create_node(10, 1, true);
    engine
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

    let ped_geo = engine.create_geometry(&GeometryData::box_mesh(2.2, 0.32, 2.2));
    let ped_mat = engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.08, 0.1, 0.14, 1.0),
        metallic: 0.45,
        roughness: 0.32,
        ..Default::default()
    });
    let pedestal = engine.scene.create_node(11, 1, true);
    engine
        .scene
        .set_transform(
            pedestal,
            Transform {
                position: Vec3::new(0.0, -0.99, 0.0),
                ..Default::default()
            },
        )
        .unwrap();
    engine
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

    // Brushed-gold centerpiece sphere + copper & optical-cyan accent rings.
    let sphere_geo = engine.create_geometry(&GeometryData::sphere(1.05, 48, 32));
    let gold_mat = engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.95, 0.72, 0.28, 1.0),
        metallic: 0.92,
        roughness: 0.18,
        ..Default::default()
    });
    let hero = engine.scene.create_node(12, 1, true);
    engine
        .scene
        .set_transform(
            hero,
            Transform {
                position: Vec3::new(0.0, 0.38, 0.0),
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

    let outer_geo = engine.create_geometry(&GeometryData::torus(1.62, 0.06, 20, 64));
    let outer_mat = engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.92, 0.38, 0.08, 1.0),
        metallic: 0.88,
        roughness: 0.22,
        ..Default::default()
    });
    let outer_ring = engine.scene.create_node(13, 1, true);
    engine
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

    let inner_geo = engine.create_geometry(&GeometryData::torus(1.34, 0.045, 20, 64));
    let inner_mat = engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.22, 0.74, 0.97, 1.0),
        metallic: 0.65,
        roughness: 0.2,
        emissive: Vec3::new(0.25, 1.2, 2.1),
        ..Default::default()
    });
    let inner_ring = engine.scene.create_node(14, 1, true);
    engine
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

    let mut cam = CameraRecord::new_perspective(42.0f32.to_radians(), aspect, 0.05, 50_000.0);
    cam.look_at(Vec3::new(0.0, 2.2, 5.8), Vec3::new(0.0, 0.35, 0.0), Vec3::Y);
    let camera_key = engine.scene.create_camera(cam);

    let nodes = StudioNodes {
        camera_key,
        outer_ring,
        inner_ring,
    };
    animate_rings(engine, &nodes, 0.45);
    nodes
}

fn animate_rings(engine: &mut Engine, nodes: &StudioNodes, t: f32) {
    let _ = engine.scene.set_transform(
        nodes.outer_ring,
        Transform {
            position: Vec3::new(0.0, 0.38, 0.0),
            rotation: Quat::from_euler(EulerRot::YXZ, t * 0.6, 0.55 + (t * 0.5).sin() * 0.2, 0.35),
            scale: Vec3::ONE,
        },
    );
    let _ = engine.scene.set_transform(
        nodes.inner_ring,
        Transform {
            position: Vec3::new(0.0, 0.38, 0.0),
            rotation: Quat::from_euler(EulerRot::YXZ, -t * 0.85, -0.65, 0.45),
            scale: Vec3::ONE,
        },
    );
}

fn export_offscreen_png(t: f32) -> mojing_core::MojingResult<()> {
    let width = 1280;
    let height = 720;
    let mut renderer = HeadlessRenderer::new(width, height)?;
    let nodes = build_studio_scene(&mut renderer.engine, width as f32 / height as f32);
    animate_rings(&mut renderer.engine, &nodes, t);
    let rgba = renderer.render_to_rgba8(nodes.camera_key, t)?;
    let out_path = Path::new("mojing_headless_output.png");
    save_rgba_png(out_path, width, height, &rgba);
    println!(
        "Saved {}x{} HDR PBR offscreen render to {}",
        width,
        height,
        out_path.display()
    );
    Ok(())
}

struct StudioWindowState {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    engine: Engine,
    nodes: StudioNodes,
    start_time: Instant,
}

impl StudioWindowState {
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
            label: Some("mojing.studio_png_device"),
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
        let nodes = build_studio_scene(&mut engine, width as f32 / height as f32);

        Self {
            window,
            surface,
            surface_config,
            engine,
            nodes,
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
        if let Some(cam) = self.engine.scene.cameras.get_mut(self.nodes.camera_key)
            && let mojing_core::scene::CameraKind::Perspective { aspect, .. } = &mut cam.kind
        {
            *aspect = size.width as f32 / size.height as f32;
        }
    }

    fn render(&mut self) {
        let t = self.start_time.elapsed().as_secs_f32();
        animate_rings(&mut self.engine, &self.nodes, t);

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
        let _ = self.engine.render_to_view(&view, self.nodes.camera_key, t);
        self.window.pre_present_notify();
        self.engine.queue().present(frame);
    }
}

#[derive(Default)]
struct App {
    state: Option<StudioWindowState>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_none() {
            let attrs = Window::default_attributes()
                .with_title(
                    "Mojing — PBR Studio & Offscreen PNG Export (Press S to Save 1280×720 PNG)",
                )
                .with_inner_size(PhysicalSize::new(1120, 720));
            let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
            self.state = Some(StudioWindowState::new(window));
            println!(
                "Interactive studio window opened. Press 'S' to export 1280x720 offscreen PNG."
            );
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
                        physical_key: PhysicalKey::Code(KeyCode::KeyS),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => {
                if let Some(s) = self.state.as_ref() {
                    let t = s.start_time.elapsed().as_secs_f32();
                    if let Err(err) = export_offscreen_png(t) {
                        eprintln!("Failed to export PNG: {err}");
                    }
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

fn main() -> mojing_core::MojingResult<()> {
    if std::env::args().any(|arg| arg == "--headless") {
        return export_offscreen_png(0.45);
    }

    let event_loop = EventLoop::new().expect("create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::default();
    event_loop.run_app(&mut app).expect("run app");
    Ok(())
}
