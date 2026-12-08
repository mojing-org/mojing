//! Interactive native desktop demo binary (`winit` + `wgpu`) showcasing [`mojing_core::Engine`].
//!
//! Opens a 960×640 window backed by a native Metal/Vulkan/DX12 swapchain and animates a rotating
//! parent cube with an orbiting child torus under Reverse-Z depth (`near = 0.05`, `far = 50_000.0`).
//! Serves as a quick native smoke test for swapchain lifecycle, resize handling, and scene graph
//! transform propagation.

use std::sync::Arc;
use std::time::Instant;

use glam::{Quat, Vec3, Vec4};
use mojing_core::Engine;
use mojing_core::geometry::GeometryData;
use mojing_core::resource::{BasicMaterialData, CameraKey, CullMode, MeshAttachment, NodeKey};
use mojing_core::scene::{CameraRecord, Transform};
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};

/// Live GPU swapchain and scene state bound to the active `winit` window.
struct NativeState {
    /// Reference-counted OS window handle (shared with `wgpu::Surface<'static>`).
    window: Arc<Window>,
    /// Native `wgpu` presentation surface created from `window`.
    surface: wgpu::Surface<'static>,
    /// Active swapchain configuration (re-applied on resize and `Outdated`/`Lost` surface recovery).
    surface_config: wgpu::SurfaceConfiguration,
    /// Platform-agnostic core rendering engine.
    engine: Engine,
    /// Active perspective camera key in `engine.scene`.
    camera_key: CameraKey,
    /// Rotating parent cube node at the world origin.
    root_node: NodeKey,
    /// Orbiting child torus node parented to `root_node`.
    child_node: NodeKey,
    /// Wall-clock start timestamp driving continuous rotation animation.
    start_time: Instant,
}

impl NativeState {
    /// Initializes the `wgpu` surface, adapter, device, and demo parent-child scene graph.
    fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(window.clone())
            .expect("failed to create native surface");

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .expect("failed to find GPU adapter");

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("mojing.native_device"),
            ..Default::default()
        }))
        .expect("failed to create GPU device");

        // Prefer an sRGB surface format so linear fragment output is hardware-encoded for display.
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

        let mut cam = CameraRecord::new_perspective(
            50.0f32.to_radians(),
            width as f32 / height as f32,
            0.05,
            50_000.0,
        );
        cam.look_at(Vec3::new(0.0, 2.0, 5.2), Vec3::ZERO, Vec3::Y);
        let camera_key = engine.scene.create_camera(cam);

        let box_geo = engine.create_geometry(&GeometryData::box_mesh(1.5, 1.5, 1.5));
        let torus_geo = engine.create_geometry(&GeometryData::torus(0.45, 0.16, 20, 32));
        let blue_mat = engine.create_basic_material(BasicMaterialData {
            base_color: Vec4::new(0.24, 0.56, 0.96, 1.0),
            cull_mode: CullMode::Back,
        });
        let coral_mat = engine.create_basic_material(BasicMaterialData {
            base_color: Vec4::new(0.98, 0.44, 0.28, 1.0),
            cull_mode: CullMode::Back,
        });

        let root_node = engine.scene.create_node(1, 1, true);
        engine
            .scene
            .attach_mesh(
                root_node,
                Some(MeshAttachment {
                    geometry: box_geo,
                    material: blue_mat,
                    cast_shadow: true,
                    receive_shadow: true,
                }),
            )
            .unwrap();

        let child_node = engine.scene.create_node(2, 1, true);
        engine.scene.set_parent(child_node, Some(root_node)).unwrap();
        engine
            .scene
            .attach_mesh(
                child_node,
                Some(MeshAttachment {
                    geometry: torus_geo,
                    material: coral_mat,
                    cast_shadow: true,
                    receive_shadow: true,
                }),
            )
            .unwrap();
        engine
            .scene
            .set_transform(
                child_node,
                Transform {
                    position: Vec3::new(2.0, 0.4, 0.0),
                    ..Default::default()
                },
            )
            .unwrap();

        Self {
            window,
            surface,
            surface_config,
            engine,
            camera_key,
            root_node,
            child_node,
            start_time: Instant::now(),
        }
    }

    /// Reconfigures the swapchain, Reverse-Z depth attachment, and camera aspect ratio on resize.
    ///
    /// Guards against `0×0` sizes (e.g., minimized windows) by skipping `surface.configure` while
    /// telling [`Engine::resize`] to drop its depth attachment cleanly.
    fn resize(&mut self, new_size: PhysicalSize<u32>) {
        if new_size.width == 0 || new_size.height == 0 {
            self.engine.resize(0, 0);
            return;
        }
        self.surface_config.width = new_size.width;
        self.surface_config.height = new_size.height;
        self.surface
            .configure(self.engine.device(), &self.surface_config);
        self.engine.resize(new_size.width, new_size.height);

        if let Some(cam) = self.engine.scene.cameras.get_mut(self.camera_key)
            && let mojing_core::scene::CameraKind::Perspective { aspect, .. } = &mut cam.kind
        {
            *aspect = new_size.width as f32 / new_size.height as f32;
        }
    }

    /// Updates node animations, acquires the next `wgpu` swapchain frame, renders, and presents.
    fn render(&mut self) {
        let t = self.start_time.elapsed().as_secs_f32();
        let _ = self.engine.scene.set_transform(
            self.root_node,
            Transform {
                position: Vec3::ZERO,
                rotation: Quat::from_euler(glam::EulerRot::YXZ, t * 0.8, t * 0.45, 0.0),
                scale: Vec3::ONE,
            },
        );
        let _ = self.engine.scene.set_transform(
            self.child_node,
            Transform {
                position: Vec3::new(2.0, 0.4, 0.0),
                rotation: Quat::from_rotation_x(t * 1.6),
                scale: Vec3::ONE,
            },
        );

        // `wgpu` returns `CurrentSurfaceTexture` directly instead of `Result<SurfaceTexture, _>`.
        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex)
            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => tex,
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

/// Top-level `winit` [`ApplicationHandler`] managing lazy window/GPU initialization on `resumed`.
#[derive(Default)]
struct App {
    /// Initialized once the OS event loop enters the active/resumed state.
    state: Option<NativeState>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_none() {
            let attrs = Window::default_attributes()
                .with_title("Mojing Native (Week 1 Reverse-Z Demo)")
                .with_inner_size(PhysicalSize::new(960, 640));
            let window = Arc::new(event_loop.create_window(attrs).unwrap());
            self.state = Some(NativeState::new(window));
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => {
                if let Some(state) = &mut self.state {
                    state.resize(size);
                }
            }
            WindowEvent::RedrawRequested => {
                if let Some(state) = &mut self.state {
                    state.render();
                    state.window.request_redraw();
                }
            }
            _ => {}
        }
    }
}

fn main() {
    let event_loop = EventLoop::new().expect("failed to create event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App::default();
    event_loop.run_app(&mut app).expect("event loop failed");
}
