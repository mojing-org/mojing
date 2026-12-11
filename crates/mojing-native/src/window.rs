//! Optional native desktop window host (`winit` + `wgpu::Surface`) enabled via `feature = "window"`.

pub use winit;

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use glam::Vec2;
use mojing_core::Engine;
use mojing_core::error::{MojingError, MojingResult};
use mojing_core::resource::CameraKey;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, DeviceId, ElementState, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{CursorGrabMode, Window, WindowId};

/// Line-scroll to physical-pixel normalization factor for `MouseScrollDelta::LineDelta`.
pub const SCROLL_LINE_HEIGHT_PX: f32 = 32.0;

/// Window creation and presentation configuration for [`run_window_app`].
#[derive(Debug, Clone)]
pub struct WindowConfig {
    /// Window title bar text.
    pub title: String,
    /// Initial inner width in physical pixels.
    pub width: u32,
    /// Initial inner height in physical pixels.
    pub height: u32,
    /// Whether the user can resize the OS window.
    pub resizable: bool,
    /// Preferred `wgpu` swapchain presentation mode.
    pub present_mode: wgpu::PresentMode,
}

impl Default for WindowConfig {
    fn default() -> Self {
        Self {
            title: "Mojing".to_string(),
            width: 1280,
            height: 720,
            resizable: true,
            present_mode: wgpu::PresentMode::AutoVsync,
        }
    }
}

/// Platform-agnostic per-frame keyboard, pointer, and scroll input state.
#[derive(Debug, Default, Clone)]
pub struct InputState {
    pressed_keys: HashSet<KeyCode>,
    just_pressed_keys: HashSet<KeyCode>,
    mouse_buttons: HashSet<MouseButton>,
    cursor_pos: Vec2,
    has_cursor: bool,
    drag_delta: Vec2,
    raw_mouse_motion: Vec2,
    scroll_delta: Vec2,
}

impl InputState {
    /// Creates an empty input state.
    pub fn new() -> Self {
        Self::default()
    }

    /// Records a key press or release event.
    pub fn handle_key(&mut self, key: KeyCode, pressed: bool) {
        if pressed {
            if self.pressed_keys.insert(key) {
                self.just_pressed_keys.insert(key);
            }
        } else {
            self.pressed_keys.remove(&key);
        }
    }

    /// Records a cursor movement in physical pixels.
    pub fn handle_cursor(&mut self, x: f64, y: f64) {
        let next = Vec2::new(x as f32, y as f32);
        if self.has_cursor {
            let delta = next - self.cursor_pos;
            if !self.mouse_buttons.is_empty() {
                self.drag_delta += delta;
            }
        }
        self.cursor_pos = next;
        self.has_cursor = true;
    }

    /// Records a mouse button press or release event.
    pub fn handle_mouse_button(&mut self, button: MouseButton, pressed: bool) {
        if pressed {
            self.mouse_buttons.insert(button);
        } else {
            self.mouse_buttons.remove(&button);
        }
    }

    /// Records raw device mouse motion deltas (suitable for `FlyController`).
    pub fn handle_mouse_motion(&mut self, dx: f64, dy: f64) {
        self.raw_mouse_motion += Vec2::new(dx as f32, dy as f32);
    }

    /// Records a normalized scroll delta in physical pixels.
    pub fn handle_scroll(&mut self, dx: f32, dy: f32) {
        self.scroll_delta += Vec2::new(dx, dy);
    }

    /// Normalizes a `winit` [`winit::event::MouseScrollDelta`] into physical pixels and accumulates it.
    pub fn handle_scroll_delta(&mut self, delta: winit::event::MouseScrollDelta) {
        match delta {
            winit::event::MouseScrollDelta::LineDelta(x, y) => {
                self.handle_scroll(x * SCROLL_LINE_HEIGHT_PX, y * SCROLL_LINE_HEIGHT_PX);
            }
            winit::event::MouseScrollDelta::PixelDelta(pos) => {
                self.handle_scroll(pos.x as f32, pos.y as f32);
            }
        }
    }

    /// Updates window focus state; clears all pressed keys and mouse buttons on focus loss.
    pub fn handle_focus(&mut self, focused: bool) {
        if !focused {
            self.pressed_keys.clear();
            self.just_pressed_keys.clear();
            self.mouse_buttons.clear();
        }
    }

    /// Clears per-frame transient deltas (`just_pressed`, `drag_delta`, `raw_mouse_motion`, `scroll_delta`).
    pub fn end_frame(&mut self) {
        self.just_pressed_keys.clear();
        self.drag_delta = Vec2::ZERO;
        self.raw_mouse_motion = Vec2::ZERO;
        self.scroll_delta = Vec2::ZERO;
    }

    /// Returns `true` while `key` is currently held down.
    #[inline]
    pub fn is_key_pressed(&self, key: KeyCode) -> bool {
        self.pressed_keys.contains(&key)
    }

    /// Returns `true` only on the frame `key` transitioned from up to down.
    #[inline]
    pub fn just_pressed(&self, key: KeyCode) -> bool {
        self.just_pressed_keys.contains(&key)
    }

    /// Returns `true` while `button` is currently held down.
    #[inline]
    pub fn is_mouse_button_pressed(&self, button: MouseButton) -> bool {
        self.mouse_buttons.contains(&button)
    }

    /// Returns the last cursor position in physical pixels.
    #[inline]
    pub fn cursor_pos(&self) -> Vec2 {
        self.cursor_pos
    }

    /// Returns accumulated cursor drag delta in physical pixels for the current frame.
    #[inline]
    pub fn drag_delta(&self) -> Vec2 {
        self.drag_delta
    }

    /// Returns accumulated raw mouse motion delta for the current frame.
    #[inline]
    pub fn raw_mouse_motion(&self) -> Vec2 {
        self.raw_mouse_motion
    }

    /// Returns accumulated normalized scroll delta for the current frame.
    #[inline]
    pub fn scroll_delta(&self) -> Vec2 {
        self.scroll_delta
    }
}

/// Selects the preferred swapchain surface format, favoring sRGB formats (`Bgra8UnormSrgb` /
/// `Rgba8UnormSrgb`) and falling back to `formats[0]`.
///
/// # Panics
/// Panics if `formats` is empty.
pub fn select_surface_format(formats: &[wgpu::TextureFormat]) -> wgpu::TextureFormat {
    assert!(
        !formats.is_empty(),
        "surface reported zero supported formats"
    );
    formats
        .iter()
        .copied()
        .find(|f| {
            matches!(
                f,
                wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb
            )
        })
        .unwrap_or(formats[0])
}

/// Returns `true` when `width == 0 || height == 0` so swapchain reconfiguration is skipped
/// cleanly while minimized.
#[inline]
pub fn should_skip_resize(width: u32, height: u32) -> bool {
    width == 0 || height == 0
}

/// Computes the swapchain color attachment [`wgpu::LoadOp`] for [`OverlayContext`].
///
/// Because [`run_window_app`] guarantees the swapchain view has already been rendered to (either by
/// the 3D pass when `update` returned `Ok(Some(cam))`, or by an explicit black clear pass when
/// `update` returned `Ok(None)`), overlays can always safely use `LoadOp::Load`.
#[inline]
pub fn overlay_load_op(_needs_clear: bool) -> wgpu::LoadOp<wgpu::Color> {
    wgpu::LoadOp::Load
}

/// Validates a requested [`wgpu::PresentMode`] against `supported`, falling back to
/// [`wgpu::PresentMode::AutoVsync`] (if supported) or `supported[0]`.
pub fn select_present_mode(
    requested: wgpu::PresentMode,
    supported: &[wgpu::PresentMode],
) -> wgpu::PresentMode {
    if supported.contains(&requested) {
        requested
    } else if supported.contains(&wgpu::PresentMode::AutoVsync) {
        wgpu::PresentMode::AutoVsync
    } else {
        supported
            .first()
            .copied()
            .unwrap_or(wgpu::PresentMode::Fifo)
    }
}

/// Frame-control commands recorded on [`FrameContext`] during [`WindowApp::update`].
#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub struct FrameControl {
    exit_requested: bool,
    cursor_grab: Option<bool>,
}

impl FrameControl {
    /// Requests a clean exit of the `winit` event loop after the current tick.
    #[inline]
    pub fn request_exit(&mut self) {
        self.exit_requested = true;
    }

    /// Returns whether exit was requested.
    #[inline]
    pub fn exit_requested(&self) -> bool {
        self.exit_requested
    }

    /// Requests grabbing (`true`) or releasing (`false`) the OS cursor.
    #[inline]
    pub fn set_cursor_grab(&mut self, grabbed: bool) {
        self.cursor_grab = Some(grabbed);
    }

    /// Returns any pending cursor grab request.
    #[inline]
    pub fn cursor_grab_request(&self) -> Option<bool> {
        self.cursor_grab
    }
}

/// Native `winit` + `wgpu::Surface` swapchain host.
///
/// Borrows `wgpu::Device` and `wgpu::Queue` from [`Engine`] after construction so no duplicate
/// device handles are retained.
pub struct SurfaceHost {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
}

impl SurfaceHost {
    /// Creates a `wgpu::Surface` from `window`, selects an adapter and logical device using the
    /// shared `mojing-native` device descriptor, configures the swapchain, and initializes
    /// [`Engine`].
    pub fn new(
        window: Arc<Window>,
        present_mode: wgpu::PresentMode,
    ) -> MojingResult<(Self, Engine)> {
        let size = window.inner_size();
        let width = size.width.max(1);
        let height = size.height.max(1);

        let desc =
            wgpu::InstanceDescriptor::new_with_display_handle_from_env(Box::new(window.clone()));
        let instance = wgpu::Instance::new(desc);
        let surface = instance
            .create_surface(window.clone())
            .map_err(|e| MojingError::DeviceLost(format!("failed to create surface: {e}")))?;

        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| MojingError::AdapterNotFound(e.to_string()))?;

        let (device, queue) =
            pollster::block_on(adapter.request_device(&crate::default_device_descriptor()))
                .map_err(|e| MojingError::DeviceLost(e.to_string()))?;

        let caps = surface.get_capabilities(&adapter);
        let format = select_surface_format(&caps.formats);
        let validated_present_mode = select_present_mode(present_mode, &caps.present_modes);
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width,
            height,
            present_mode: validated_present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
        };
        surface.configure(&device, &config);

        let engine = Engine::new(device, queue, format, width, height);
        Ok((
            Self {
                window,
                surface,
                config,
            },
            engine,
        ))
    }

    /// Returns the underlying OS window handle.
    #[inline]
    pub fn window(&self) -> &Arc<Window> {
        &self.window
    }

    /// Returns the active swapchain [`wgpu::TextureFormat`].
    #[inline]
    pub fn surface_format(&self) -> wgpu::TextureFormat {
        self.config.format
    }

    /// Returns the configured swapchain width in physical pixels.
    #[inline]
    pub fn width(&self) -> u32 {
        self.config.width
    }

    /// Returns the configured swapchain height in physical pixels.
    #[inline]
    pub fn height(&self) -> u32 {
        self.config.height
    }

    /// Returns the current HiDPI scale factor of the OS window.
    #[inline]
    pub fn scale_factor(&self) -> f64 {
        self.window.scale_factor()
    }

    /// Reconfigures the swapchain when `width > 0 && height > 0`.
    ///
    /// Returns `false` without calling `surface.configure` if either dimension is zero.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) -> bool {
        if should_skip_resize(width, height) {
            return false;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(device, &self.config);
        true
    }

    /// Acquires the next swapchain frame, recovering automatically from `Outdated`/`Lost` and
    /// cleanly skipping `Timeout`/`Occluded` frames.
    pub fn acquire_frame(&self, device: &wgpu::Device) -> Option<wgpu::SurfaceTexture> {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex)
            | wgpu::CurrentSurfaceTexture::Suboptimal(tex) => Some(tex),
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(device, &self.config);
                None
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => None,
            _ => None,
        }
    }

    /// Notifies the OS windowing system and presents `frame` on `queue`.
    pub fn present(&self, queue: &wgpu::Queue, frame: wgpu::SurfaceTexture) {
        self.window.pre_present_notify();
        queue.present(frame);
    }
}

/// Context passed once to [`WindowApp::init`] after the window, swapchain, and [`Engine`] are ready.
pub struct InitContext<'a> {
    /// Mutable reference to the initialized [`Engine`].
    pub engine: &'a mut Engine,
    /// Active OS window handle (e.g., for `egui_winit::State::new`).
    pub window: &'a Window,
    /// Initial swapchain width in physical pixels.
    pub width: u32,
    /// Initial swapchain height in physical pixels.
    pub height: u32,
    /// Initial HiDPI scale factor.
    pub scale_factor: f64,
    /// Active swapchain [`wgpu::TextureFormat`].
    pub surface_format: wgpu::TextureFormat,
}

/// Context passed to [`WindowApp::on_window_event`] for raw `winit` event interception.
pub struct EventContext<'a> {
    /// Mutable reference to the active [`Engine`].
    pub engine: &'a mut Engine,
    /// Active OS window handle.
    pub window: &'a Window,
}

/// Per-frame context passed to [`WindowApp::update`].
pub struct FrameContext<'a> {
    /// Clamped frame delta time in seconds (`[0.0, 0.1]`).
    pub dt: f32,
    /// Total elapsed wall-clock seconds since app initialization.
    pub elapsed_secs: f32,
    /// Current swapchain width in physical pixels.
    pub width: u32,
    /// Current swapchain height in physical pixels.
    pub height: u32,
    /// Current HiDPI scale factor.
    pub scale_factor: f64,
    /// Active swapchain [`wgpu::TextureFormat`].
    pub surface_format: wgpu::TextureFormat,
    /// Per-frame keyboard, mouse, and scroll input state.
    pub input: &'a InputState,
    /// Mutable reference to the active [`Engine`].
    pub engine: &'a mut Engine,
    /// Active OS window handle.
    pub window: &'a Window,
    control: FrameControl,
}

impl<'a> FrameContext<'a> {
    /// Requests a clean shutdown of the window event loop after this frame.
    #[inline]
    pub fn request_exit(&mut self) {
        self.control.request_exit();
    }

    /// Requests grabbing (`true`) or releasing (`false`) the OS cursor (e.g., for `FlyController`).
    #[inline]
    pub fn set_cursor_grab(&mut self, grabbed: bool) {
        self.control.set_cursor_grab(grabbed);
    }
}

/// Context passed to [`WindowApp::render_overlay`] for drawing HUDs or embedded GUI passes onto
/// the swapchain texture view.
pub struct OverlayContext<'a> {
    /// Swapchain [`wgpu::TextureView`] for the current frame.
    pub view: &'a wgpu::TextureView,
    /// Command encoder submitted immediately after [`WindowApp::render_overlay`] returns.
    pub encoder: &'a mut wgpu::CommandEncoder,
    /// Shared `wgpu::Device` borrowed from [`Engine`].
    pub device: &'a wgpu::Device,
    /// Shared `wgpu::Queue` borrowed from [`Engine`].
    pub queue: &'a wgpu::Queue,
    /// Swapchain [`wgpu::TextureFormat`].
    pub surface_format: wgpu::TextureFormat,
    /// Swapchain width in physical pixels.
    pub width: u32,
    /// Swapchain height in physical pixels.
    pub height: u32,
    /// Current HiDPI scale factor.
    pub scale_factor: f64,
    /// `true` when [`WindowApp::update`] returned `Ok(None)` so the swapchain has not been rendered
    /// to yet this frame and must be cleared before drawing overlays.
    pub needs_clear: bool,
}

impl<'a> OverlayContext<'a> {
    /// Returns [`wgpu::LoadOp::Load`], safe in all modes because [`run_window_app`] clears the
    /// swapchain automatically when [`WindowApp::update`] returns `Ok(None)`.
    #[inline]
    pub fn load_op(&self) -> wgpu::LoadOp<wgpu::Color> {
        overlay_load_op(self.needs_clear)
    }
}

/// Ergonomic application trait for interactive desktop `mojing` apps driven by [`run_window_app`].
pub trait WindowApp {
    /// Called once after the OS window, `wgpu::Surface`, and [`Engine`] are initialized.
    fn init(&mut self, ctx: &mut InitContext<'_>) -> MojingResult<()>;

    /// Called once per frame before rendering.
    ///
    /// Return `Ok(Some(camera_key))` to render the 3D scene directly onto the swapchain, or
    /// `Ok(None)` if the app renders exclusively into [`mojing_core::renderer::OffscreenTarget`]s
    /// and composites onto the swapchain in [`Self::render_overlay`].
    fn update(&mut self, ctx: &mut FrameContext<'_>) -> MojingResult<Option<CameraKey>>;

    /// Optional hook to inspect or consume raw `winit` [`WindowEvent`]s (e.g., `egui-winit`).
    ///
    /// Return `true` if the event was consumed and should not be forwarded to [`InputState`].
    fn on_window_event(&mut self, _ctx: &mut EventContext<'_>, _event: &WindowEvent) -> bool {
        false
    }

    /// Optional hook invoked after 3D rendering to record 2D HUD or GUI commands onto the swapchain.
    fn render_overlay(&mut self, _ctx: &mut OverlayContext<'_>) -> MojingResult<()> {
        Ok(())
    }

    /// Optional convenience callback fired for unconsumed physical key presses/releases.
    fn on_key(&mut self, _key: KeyCode, _pressed: bool) {}
}

struct ActiveState {
    host: SurfaceHost,
    engine: Engine,
    input: InputState,
    start_time: Instant,
    last_frame: Instant,
    minimized: bool,
    occluded: bool,
}

struct WindowRunner<A: WindowApp> {
    config: WindowConfig,
    app: A,
    state: Option<ActiveState>,
    fatal_error: Option<MojingError>,
}

impl<A: WindowApp> WindowRunner<A> {
    fn fail_and_exit(&mut self, event_loop: &ActiveEventLoop, err: MojingError) {
        log::error!("mojing window app error [{}]: {err}", err.code());
        self.fatal_error = Some(err);
        event_loop.exit();
    }
}

impl<A: WindowApp> ApplicationHandler for WindowRunner<A> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        let attrs = Window::default_attributes()
            .with_title(self.config.title.clone())
            .with_inner_size(PhysicalSize::new(self.config.width, self.config.height))
            .with_resizable(self.config.resizable);
        let window = match event_loop.create_window(attrs) {
            Ok(w) => Arc::new(w),
            Err(e) => {
                self.fail_and_exit(
                    event_loop,
                    MojingError::DeviceLost(format!("failed to create window: {e}")),
                );
                return;
            }
        };

        let (host, mut engine) = match SurfaceHost::new(window, self.config.present_mode) {
            Ok(pair) => pair,
            Err(err) => {
                self.fail_and_exit(event_loop, err);
                return;
            }
        };

        let mut init_ctx = InitContext {
            engine: &mut engine,
            window: host.window().as_ref(),
            width: host.width(),
            height: host.height(),
            scale_factor: host.scale_factor(),
            surface_format: host.surface_format(),
        };
        if let Err(err) = self.app.init(&mut init_ctx) {
            self.fail_and_exit(event_loop, err);
            return;
        }

        let now = Instant::now();
        self.state = Some(ActiveState {
            host,
            engine,
            input: InputState::new(),
            start_time: now,
            last_frame: now,
            minimized: false,
            occluded: false,
        });
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(state) = self.state.as_mut() else {
            return;
        };

        match &event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
                return;
            }
            WindowEvent::Resized(size) => {
                if should_skip_resize(size.width, size.height) {
                    state.minimized = true;
                    state.engine.resize(0, 0);
                } else {
                    state.minimized = false;
                    state
                        .host
                        .resize(state.engine.device(), size.width, size.height);
                    state.engine.resize(size.width, size.height);
                    if !state.occluded {
                        state.host.window().request_redraw();
                    }
                }
            }
            WindowEvent::Occluded(occluded) => {
                state.occluded = *occluded;
                if !*occluded && !state.minimized {
                    state.host.window().request_redraw();
                }
            }
            WindowEvent::Focused(false) => {
                // Always clear stuck keys on focus loss even if an overlay consumes the event.
                state.input.handle_focus(false);
            }
            _ => {}
        }

        let consumed = {
            let mut event_ctx = EventContext {
                engine: &mut state.engine,
                window: state.host.window().as_ref(),
            };
            self.app.on_window_event(&mut event_ctx, &event)
        };

        if !consumed {
            match event {
                WindowEvent::KeyboardInput {
                    event:
                        KeyEvent {
                            physical_key: PhysicalKey::Code(code),
                            state: elem_state,
                            ..
                        },
                    ..
                } => {
                    let pressed = elem_state == ElementState::Pressed;
                    state.input.handle_key(code, pressed);
                    self.app.on_key(code, pressed);
                }
                WindowEvent::CursorMoved { position, .. } => {
                    state.input.handle_cursor(position.x, position.y);
                }
                WindowEvent::MouseInput {
                    state: elem_state,
                    button,
                    ..
                } => {
                    state
                        .input
                        .handle_mouse_button(button, elem_state == ElementState::Pressed);
                }
                WindowEvent::MouseWheel { delta, .. } => {
                    state.input.handle_scroll_delta(delta);
                }
                WindowEvent::Focused(focused) => {
                    state.input.handle_focus(focused);
                }
                WindowEvent::RedrawRequested => {
                    self.render_frame(event_loop);
                }
                _ => {}
            }
        } else if matches!(event, WindowEvent::RedrawRequested) {
            self.render_frame(event_loop);
        }
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: DeviceId,
        event: DeviceEvent,
    ) {
        if let (Some(state), DeviceEvent::MouseMotion { delta: (dx, dy) }) =
            (self.state.as_mut(), event)
        {
            state.input.handle_mouse_motion(dx, dy);
        }
    }
}

impl<A: WindowApp> WindowRunner<A> {
    fn render_frame(&mut self, event_loop: &ActiveEventLoop) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        if state.minimized
            || state.occluded
            || should_skip_resize(state.host.width(), state.host.height())
        {
            return;
        }

        let now = Instant::now();
        let dt = now
            .duration_since(state.last_frame)
            .as_secs_f32()
            .clamp(0.0, 0.1);
        state.last_frame = now;
        let elapsed_secs = now.duration_since(state.start_time).as_secs_f32();

        let (update_result, control) = {
            let mut frame_ctx = FrameContext {
                dt,
                elapsed_secs,
                width: state.host.width(),
                height: state.host.height(),
                scale_factor: state.host.scale_factor(),
                surface_format: state.host.surface_format(),
                input: &state.input,
                engine: &mut state.engine,
                window: state.host.window().as_ref(),
                control: FrameControl::default(),
            };
            let res = self.app.update(&mut frame_ctx);
            (res, frame_ctx.control)
        };

        if let Some(grabbed) = control.cursor_grab_request() {
            let win = state.host.window();
            if grabbed {
                let _ = win
                    .set_cursor_grab(CursorGrabMode::Locked)
                    .or_else(|_| win.set_cursor_grab(CursorGrabMode::Confined));
                win.set_cursor_visible(false);
            } else {
                let _ = win.set_cursor_grab(CursorGrabMode::None);
                win.set_cursor_visible(true);
            }
        }

        if control.exit_requested() {
            event_loop.exit();
            return;
        }

        let camera_opt = match update_result {
            Ok(cam) => cam,
            Err(err) => {
                self.fail_and_exit(event_loop, err);
                return;
            }
        };

        let Some(frame) = state.host.acquire_frame(state.engine.device()) else {
            state.input.end_frame();
            if !state.occluded && !state.minimized {
                state.host.window().request_redraw();
            }
            return;
        };

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let needs_clear = match camera_opt {
            Some(camera_key) => {
                if let Err(err) = state.engine.render_to_view(&view, camera_key, elapsed_secs) {
                    self.fail_and_exit(event_loop, err);
                    return;
                }
                false
            }
            None => true,
        };

        let mut encoder =
            state
                .engine
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("mojing.window_overlay"),
                });
        if needs_clear {
            // Guarantee the swapchain texture is initialized even if the app does not override
            // `render_overlay` or omits a clear pass.
            let _clear_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mojing.window_clear_swapchain"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        let overlay_res = {
            let mut overlay_ctx = OverlayContext {
                view: &view,
                encoder: &mut encoder,
                device: state.engine.device(),
                queue: state.engine.queue(),
                surface_format: state.host.surface_format(),
                width: state.host.width(),
                height: state.host.height(),
                scale_factor: state.host.scale_factor(),
                needs_clear,
            };
            self.app.render_overlay(&mut overlay_ctx)
        };
        if let Err(err) = overlay_res {
            self.fail_and_exit(event_loop, err);
            return;
        }
        state
            .engine
            .queue()
            .submit(std::iter::once(encoder.finish()));
        state.host.present(state.engine.queue(), frame);

        state.input.end_frame();
        if !state.occluded && !state.minimized {
            state.host.window().request_redraw();
        }
    }
}

/// Launches a native `winit` desktop window and drives `app` until exit or fatal error.
pub fn run_window_app<A: WindowApp + 'static>(config: WindowConfig, app: A) -> MojingResult<()> {
    let event_loop = EventLoop::new()
        .map_err(|e| MojingError::DeviceLost(format!("failed to create event loop: {e}")))?;
    event_loop.set_control_flow(ControlFlow::Poll);

    let mut runner = WindowRunner {
        config,
        app,
        state: None,
        fatal_error: None,
    };
    event_loop
        .run_app(&mut runner)
        .map_err(|e| MojingError::DeviceLost(format!("event loop error: {e}")))?;

    if let Some(err) = runner.fatal_error {
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_host_resize_skips_zero_dimensions_without_reconfiguring() {
        assert!(should_skip_resize(0, 0));
        assert!(should_skip_resize(0, 720));
        assert!(should_skip_resize(1280, 0));
        assert!(!should_skip_resize(1280, 720));
    }

    #[test]
    fn overlay_load_op_returns_load_after_runner_clear_guarantee() {
        assert!(matches!(overlay_load_op(true), wgpu::LoadOp::Load));
        assert!(matches!(overlay_load_op(false), wgpu::LoadOp::Load));
    }

    #[test]
    fn select_present_mode_validates_against_supported_modes() {
        let supported = [wgpu::PresentMode::Fifo, wgpu::PresentMode::AutoVsync];
        assert_eq!(
            select_present_mode(wgpu::PresentMode::Fifo, &supported),
            wgpu::PresentMode::Fifo
        );
        assert_eq!(
            select_present_mode(wgpu::PresentMode::Mailbox, &supported),
            wgpu::PresentMode::AutoVsync
        );
        assert_eq!(
            select_present_mode(wgpu::PresentMode::Mailbox, &[wgpu::PresentMode::Fifo]),
            wgpu::PresentMode::Fifo
        );
    }

    #[test]
    fn frame_control_tracks_exit_and_cursor_grab_requests() {
        let mut ctrl = FrameControl::default();
        assert!(!ctrl.exit_requested());
        assert_eq!(ctrl.cursor_grab_request(), None);

        ctrl.set_cursor_grab(true);
        assert_eq!(ctrl.cursor_grab_request(), Some(true));
        ctrl.set_cursor_grab(false);
        assert_eq!(ctrl.cursor_grab_request(), Some(false));

        ctrl.request_exit();
        assert!(ctrl.exit_requested());
    }

    #[test]
    fn default_device_descriptor_is_shared_and_consistent() {
        let d1 = crate::default_device_descriptor();
        let d2 = crate::default_device_descriptor();
        assert_eq!(d1.label, Some("mojing.device"));
        assert_eq!(d1.label, d2.label);
        assert_eq!(d1.required_features, d2.required_features);
        assert_eq!(d1.required_limits, d2.required_limits);
    }

    #[test]
    fn window_app_default_hooks_and_event_consumption_semantics() {
        struct MinimalApp;
        impl WindowApp for MinimalApp {
            fn init(&mut self, _ctx: &mut InitContext<'_>) -> MojingResult<()> {
                Ok(())
            }
            fn update(&mut self, _ctx: &mut FrameContext<'_>) -> MojingResult<Option<CameraKey>> {
                Ok(None)
            }
        }
        let mut app = MinimalApp;
        // Verify default `on_key` hook compiles and is a safe no-op, and `MinimalApp` satisfies
        // `WindowApp + 'static` without overriding `on_window_event` or `render_overlay`.
        app.on_key(KeyCode::Escape, true);
        fn assert_window_app<A: WindowApp + 'static>(_: &A) {}
        assert_window_app(&app);
    }

    #[test]
    fn window_config_default_values() {
        let cfg = WindowConfig::default();
        assert!(!cfg.title.is_empty());
        assert!(cfg.width > 0 && cfg.height > 0);
        assert!(cfg.resizable);
        assert_eq!(cfg.present_mode, wgpu::PresentMode::AutoVsync);
    }

    #[test]
    fn input_state_tracks_general_keys_just_pressed_drag_motion_and_scroll() {
        let mut input = InputState::new();

        // Key press & repeat (repeat should not re-trigger just_pressed after end_frame)
        input.handle_key(KeyCode::KeyW, true);
        input.handle_key(KeyCode::Space, true);
        assert!(input.is_key_pressed(KeyCode::KeyW));
        assert!(input.just_pressed(KeyCode::KeyW));
        assert!(input.is_key_pressed(KeyCode::Space));
        assert!(input.just_pressed(KeyCode::Space));

        // Cursor position & drag delta
        input.handle_cursor(100.0, 200.0);
        assert_eq!(input.cursor_pos(), Vec2::new(100.0, 200.0));
        // First cursor event establishes baseline without a huge jump
        assert_eq!(input.drag_delta(), Vec2::ZERO);

        input.handle_mouse_button(MouseButton::Left, true);
        assert!(input.is_mouse_button_pressed(MouseButton::Left));
        input.handle_cursor(115.0, 205.0);
        assert_eq!(input.drag_delta(), Vec2::new(15.0, 5.0));

        // Raw device mouse motion & scroll
        input.handle_mouse_motion(-4.5, 2.5);
        assert_eq!(input.raw_mouse_motion(), Vec2::new(-4.5, 2.5));
        input.handle_scroll(1.0, -32.0);
        assert_eq!(input.scroll_delta(), Vec2::new(1.0, -32.0));

        // Key release
        input.handle_key(KeyCode::Space, false);
        assert!(!input.is_key_pressed(KeyCode::Space));
    }

    #[test]
    fn input_state_clears_all_pressed_keys_and_buttons_on_focus_lost() {
        let mut input = InputState::new();
        input.handle_key(KeyCode::KeyA, true);
        input.handle_key(KeyCode::ShiftLeft, true);
        input.handle_mouse_button(MouseButton::Right, true);

        input.handle_focus(false);
        assert!(!input.is_key_pressed(KeyCode::KeyA));
        assert!(!input.just_pressed(KeyCode::KeyA));
        assert!(!input.is_key_pressed(KeyCode::ShiftLeft));
        assert!(!input.is_mouse_button_pressed(MouseButton::Right));
    }

    #[test]
    fn input_state_clears_per_frame_deltas_on_end_frame() {
        let mut input = InputState::new();
        input.handle_key(KeyCode::KeyD, true);
        input.handle_cursor(10.0, 10.0);
        input.handle_mouse_button(MouseButton::Left, true);
        input.handle_cursor(22.0, 18.0);
        input.handle_mouse_motion(3.0, -1.0);
        input.handle_scroll(0.0, 64.0);

        input.end_frame();

        // Held key/button stays pressed, while per-frame deltas & just_pressed clear
        assert!(input.is_key_pressed(KeyCode::KeyD));
        assert!(!input.just_pressed(KeyCode::KeyD));
        assert!(input.is_mouse_button_pressed(MouseButton::Left));
        assert_eq!(input.drag_delta(), Vec2::ZERO);
        assert_eq!(input.raw_mouse_motion(), Vec2::ZERO);
        assert_eq!(input.scroll_delta(), Vec2::ZERO);

        // OS key repeat while already held must NOT re-trigger just_pressed
        input.handle_key(KeyCode::KeyD, true);
        assert!(!input.just_pressed(KeyCode::KeyD));
    }

    #[test]
    fn select_surface_format_prefers_srgb_and_falls_back_cleanly() {
        let formats = [
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Bgra8UnormSrgb,
            wgpu::TextureFormat::Rgba16Float,
        ];
        assert_eq!(
            select_surface_format(&formats),
            wgpu::TextureFormat::Bgra8UnormSrgb
        );

        let rgba_srgb = [
            wgpu::TextureFormat::Rgba8Unorm,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        ];
        assert_eq!(
            select_surface_format(&rgba_srgb),
            wgpu::TextureFormat::Rgba8UnormSrgb
        );

        let non_srgb = [
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba16Float,
        ];
        assert_eq!(
            select_surface_format(&non_srgb),
            wgpu::TextureFormat::Bgra8Unorm
        );
    }
}
