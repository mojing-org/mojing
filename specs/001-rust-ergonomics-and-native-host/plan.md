# Implementation Plan: `001-rust-ergonomics-and-native-host`

- **Spec**: [`spec.md`](./spec.md)
- **Target Version**: `v0.1.2`
- **Governance**: Strict TDD (`Red -> Green -> Refactor`) per [`specs/constitution.md`](../constitution.md) (v1.1)

---

## 1. Architecture & Module Map

```text
Cargo.toml                              # Workspace version = "0.1.2"
crates/
├── mojing/
│   ├── Cargo.toml                      # version 0.1.2; features: native, window (implies native); default = []
│   └── src/lib.rs                      # Re-exports + pub mod prelude + crate-level tutorials
├── mojing-core/
│   └── src/
│       ├── resource/
│       │   ├── material.rs             # Add #[derive(PartialEq)] on PbrMaterialDesc
│       │   ├── builder.rs              # NEW: PbrMaterialBuilder
│       │   └── mod.rs                  # Re-export PbrMaterialBuilder
│       ├── scene/
│       │   ├── mod.rs                  # Transform helpers, CameraRecord::set_aspect, hand-written Scene::default()
│       │   ├── light.rs                # Add LightBuilder, LightSpec
│       │   └── controller.rs           # NEW: OrbitController, FlyController, MAX_PITCH_RAD (pure glam, no Instant)
│       └── renderer/
│           ├── target.rs               # NEW: OffscreenTarget (owns Texture + View + generation + lazy graph::RenderTargets), ViewportRect
│           ├── postprocess.rs          # ToneMap pass supports LoadOp::Load + optional ViewportRect (set_viewport + set_scissor_rect)
│           └── mod.rs                  # Engine::alloc_client_id, spawn_mesh[_with], MeshOptions, spawn_camera_perspective,
│                                       # spawn_light, load_glb, render_internal, render_to_target,
│                                       # render_to_view_with_viewport, pick_pixel_sync_for_target
└── mojing-native/
    ├── Cargo.toml                      # version 0.1.2; optional dep: winit (feature = "window");
    │                                   # dev-deps: egui, egui-winit (NO egui-wgpu, keep wgpu 31!)
    ├── src/
    │   ├── lib.rs                      # Export shared device_descriptor helper, readback_target_rgba8,
    │   │                               # HeadlessRenderer (reuses OffscreenTarget), #[cfg(feature = "window")] pub mod window
    │   └── window.rs                   # NEW: pub use winit, WindowConfig, InputState, SurfaceHost,
    │                                   # InitContext, EventContext, FrameContext, OverlayContext, WindowApp, run_window_app
    ├── tests/
    │   ├── offscreen_target.rs         # NEW: OffscreenTarget unit/GPU tests, format mismatch, resize/generation, picking
    │   ├── offscreen_target_golden.rs  # NEW: OffscreenTarget parity Golden test + split-screen ViewportRect Golden test
    │   └── golden/                     # 6 existing PNG baselines + new split_viewport_golden.png
    └── examples/
        ├── desktop_demo.rs             # Refactored to concise WindowApp + OrbitController showcase (required-features = ["window"])
        └── egui_inspector.rs           # NEW: Route A pure egui + egui-winit + ~250-line EguiWgpuBridge on wgpu 31
                                        #      (required-features = ["window"])
```

---

## 2. Detailed Design Decisions

### 2.1 Ergonomic Builders, `Transform`, `MeshOptions` & Auto `client_id` (`mojing-core`)

#### Auto `client_id` Allocator & `Scene::default()`
- Replace `#[derive(Default)]` on `Scene` (`crates/mojing-core/src/scene/mod.rs`) with a hand-written `impl Default for Scene { fn default() -> Self { Self::new() } }`.
- Initialize `next_auto_client_id: u32 = 0x8000_0000` in `Scene::new()`.
- **ID Namespace Reservation**:
  - `0`: Reserved for GPU picking background (never allocated).
  - `1..=0x7FFF_FFFF`: External / `gpujs` binary command stream IDs.
  - `0x8000_0000..=0xFFFF_FFFE`: Native Rust auto-allocated IDs.
  - `u32::MAX` (`0xFFFF_FFFF`): Command-buffer sentinel (never allocated).
- `Engine::alloc_client_id(&mut self) -> MojingResult<u32>` loops starting from `self.scene.next_auto_client_id`:
  - Skips `0` and any ID currently registered in `self.id_table` (`nodes`, `cameras`, `lights`, and `instanced_pools`, since GPU picking's `.r` channel shares `client_id` across nodes and instanced pools).
  - If cursor reaches `u32::MAX`, returns `Err(MojingError::OutOfBounds("auto client_id space exhausted".into()))` (`code() == "OUT_OF_BOUNDS"`).
  - Advances cursor by 1 and returns `Ok(id)`.

#### `Transform` Helpers (`crates/mojing-core/src/scene/mod.rs`)
- Add to `impl Transform`:
  - `pub fn from_position(position: Vec3) -> Self`
  - `pub fn from_trs(position: Vec3, rotation: Quat, scale: Vec3) -> Self`
  - `pub fn with_position(mut self, position: Vec3) -> Self`
  - `pub fn with_rotation(mut self, rotation: Quat) -> Self`
  - `pub fn with_scale(mut self, scale: Vec3) -> Self`
- All compose identically with existing `Transform::to_mat4()`.

#### `PbrMaterialBuilder` (`crates/mojing-core/src/resource/builder.rs`)
- Add `#[derive(PartialEq)]` to `PbrMaterialDesc` (`crates/mojing-core/src/resource/material.rs`).
- Consuming builder (`mut self -> Self`) wrapping `PbrMaterialDesc::default()`:
  - `.base_color(c: impl Into<Vec4>)`
  - `.emissive(e: impl Into<Vec3>)`
  - `.metallic(v: f32)` → `if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }`
  - `.roughness(v: f32)` → `if v.is_finite() { v.clamp(0.04, 1.0) } else { 0.5 }`
  - `.normal_scale(v: f32)` → `if v.is_finite() { v } else { 1.0 }`
  - `.occlusion_strength(v: f32)` → `if v.is_finite() { v.clamp(0.0, 1.0) } else { 1.0 }`
  - `.alpha_cutoff(v: f32)` → `if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.5 }`
  - `.cull_mode(CullMode)`, `.alpha_mode(AlphaMode)`
  - `.base_color_tex(TextureKey)`, `.normal_tex(TextureKey)`, `.metallic_roughness_tex(TextureKey)`, `.occlusion_tex(TextureKey)`, `.emissive_tex(TextureKey)`
  - `.build(self) -> PbrMaterialDesc`

#### `LightBuilder` & `LightSpec` (`crates/mojing-core/src/scene/light.rs`)
- `pub struct LightSpec { pub kind: LightKind, pub enabled: bool, pub shadow_config: Option<DirectionalShadowConfig> }`
- Constructors with unambiguous direction semantics matching `LightKind`:
  - `LightBuilder::directional(direction_toward_light: impl Into<Vec3>)` (normalized; zero/non-finite fallback `Vec3::Y`)
  - `LightBuilder::point(position: impl Into<Vec3>)`
  - `LightBuilder::spot(position: impl Into<Vec3>, emission_direction: impl Into<Vec3>)` (normalized; zero/non-finite fallback `Vec3::NEG_Y`)
- Methods:
  - `.color(impl Into<Vec3>)`, `.intensity(f32)` (finite `max(0.0)`, NaN → `1.0`), `.enabled(bool)`
  - `.range(f32)`: sets `range` on `Point`/`Spot`; documented no-op on `Directional`.
  - `.cone(inner_rad: f32, outer_rad: f32)`: clamps `inner = inner_rad.clamp(0.0, FRAC_PI_2)`, `outer = outer_rad.clamp(inner, FRAC_PI_2)`, stores `inner.cos()` / `outer.cos()` on `Spot`; documented no-op on `Directional`/`Point`.
  - `.cast_shadow(bool)`: sets `cast_shadow` on `Directional`; documented no-op on `Point`/`Spot`.
  - `.shadow(cfg: DirectionalShadowConfig)`: stores `shadow_config = Some(cfg)` and enables `cast_shadow = true` on `Directional`; no-op on `Point`/`Spot`.
  - `.build(self) -> LightSpec` and `.build_record(self, client_id: u32) -> LightRecord`.

#### Unified `Engine` Spawn & Load Helpers (`crates/mojing-core/src/renderer/mod.rs`)
- `#[derive(Debug, Copy, Clone, PartialEq, Eq)] pub struct MeshOptions { pub cast_shadow: bool, pub receive_shadow: bool, pub layers: u32, pub visible: bool, pub parent: Option<NodeKey> }` (`Default`: `true, true, 1, true, None`).
- `Engine::spawn_mesh(geometry, material, transform)` → `spawn_mesh_with(..., MeshOptions::default())`.
- `Engine::spawn_mesh_with(geometry, material, transform, options)`:
  - Validates `geometry` in `self.geometries`, `material` in `self.materials`, and `options.parent` (if `Some`) in `self.scene.nodes`; returns `MojingError::InvalidHandle` on failure.
  - Allocates `client_id = self.alloc_client_id()?`, creates node, registers in `self.id_table.nodes`, sets transform/visibility/layers/parent, attaches mesh.
- `Engine::spawn_camera_perspective(fov_y_rad, aspect, near, far, eye, target) -> MojingResult<CameraKey>`:
  - Rejects degenerate `eye == target` or vertical collinear view direction (`|(target - eye).normalize().dot(Vec3::Y)| > 0.9999`) with `MojingError::OutOfBounds` (`code() == "OUT_OF_BOUNDS"`).
  - Allocates `client_id`, creates Reverse-Z perspective camera positioned at `eye` looking at `target`, registers in `self.id_table.cameras`.
- `Engine::spawn_light(spec: impl Into<LightSpec>) -> MojingResult<LightKey>`:
  - Allocates `client_id`, inserts `LightRecord`, registers in `self.id_table.lights`, and calls `self.scene.lights.set_shadow_config(light_key, cfg)` if `spec.shadow_config` is `Some(cfg)`.
- `Engine::load_glb(&mut self, bytes: &[u8]) -> MojingResult<GltfImportResult>`:
  - Uses an allocator closure backed by `alloc_client_id` (or validates post-load that all allocated IDs are `< u32::MAX` with zero `ClientIdTable` collisions) so glTF imports obey the exact same allocation rules without saturating at `u32::MAX`.
- `CameraRecord::set_aspect(&mut self, aspect: f32) -> bool` (`crates/mojing-core/src/scene/mod.rs`).

---

### 2.2 Pure-Rust `OrbitController` & `FlyController` (`mojing-core::scene::controller`)

- **No `std::time::Instant`**: All methods accept caller-supplied `dt: f32` for 100% `wasm32` compatibility.
- **Unified Pitch Constant**: `pub const MAX_PITCH_RAD: f32 = 1.553_343;` (`89.0°`).
- **Coordinate System**: Right-Handed Y-up (`+X` right, `+Y` up, `-Z` forward).
- **Damping Formula (P0-7 Fix)**:
  ```rust
  fn damping_alpha(damping: f32, dt: f32) -> f32 {
      if damping <= 0.0 || !damping.is_finite() || !dt.is_finite() {
          1.0 // Instant snap
      } else {
          let clamped_dt = dt.clamp(0.0, 0.1);
          1.0 - (-damping * clamped_dt).exp()
      }
  }
  ```
- **`OrbitController` Math Conventions**:
  - `yaw`: radians around `+Y` (positive = counter-clockwise when viewed from `+Y`).
  - `pitch`: elevation angle in `[-MAX_PITCH_RAD, +MAX_PITCH_RAD]` (positive = camera is **above** `target`, looking down toward `target`).
  - `eye = target + Vec3::new(distance * pitch.cos() * yaw.sin(), distance * pitch.sin(), distance * pitch.cos() * yaw.cos())` (at `yaw = 0, pitch = 0`, camera sits at `target + (0, 0, +distance)` looking along `-Z`).
  - `from_look_at(eye: Vec3, target: Vec3)`:
    - Computes `offset = eye - target`. If `!offset.is_finite() || offset.length_squared() < 1e-12`, falls back to `(distance = 1.0, yaw = 0.0, pitch = 0.0)`.
    - Otherwise `distance = offset.length()`, `pitch = (offset.y / distance).clamp(-1.0, 1.0).asin().clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD)`, `yaw = offset.x.atan2(offset.z)` (if horizontal length `< 1e-6`, `yaw = 0.0`).
  - `orbit(delta_yaw_rad, delta_pitch_rad)`: adjusts `desired_yaw` (NO wrapping during damping!) and `desired_pitch` (clamped to `[min_pitch, max_pitch]`).
  - `pan(delta_x_px, delta_y_px, fov_y_rad, viewport_height_px)`:
    - `world_per_px = 2.0 * desired_distance * (fov_y_rad * 0.5).tan() / viewport_height_px.max(1.0)`
    - Derives camera `right` and `true_up` from `Quat::from_euler(EulerRot::YXZ, yaw, -pitch, 0.0)` and shifts `desired_target`.
  - `zoom(delta_scroll)`: multiplicative `desired_distance = (desired_distance * (-delta_scroll * zoom_speed).exp()).clamp(min_distance, max_distance)`.
  - Defaults: `min_distance = 0.2`, `max_distance = 10_000.0`, `zoom_speed = 0.1`, `damping = 10.0`, `ortho_height_per_distance = 0.5`.
  - `apply_to_camera(&self, camera: &mut CameraRecord)`:
    - Sets `camera.position = self.eye()`, `camera.rotation = Quat::from_euler(EulerRot::YXZ, self.yaw, -self.pitch, 0.0)`.
    - Preserves `CameraKind` & `aspect`; if `CameraKind::Orthographic { left, right, bottom, top, .. }`, computes `aspect = ((right - left) / (top - bottom).max(1e-6)).abs()`, sets `half_h = self.distance * self.ortho_height_per_distance`, `half_w = half_h * aspect`, and writes `[-half_w, half_w, -half_h, half_h]` (avoiding cumulative per-frame drift).
- **`FlyController` Math Conventions**:
  - `yaw`: radians around `+Y` (positive = CCW left turn).
  - `pitch`: look elevation in `[-MAX_PITCH_RAD, +MAX_PITCH_RAD]` (positive = **looking up** / nose up).
  - `forward = Vec3::new(-yaw.sin() * pitch.cos(), pitch.sin(), -yaw.cos() * pitch.cos())` (pitch-inclusive; at `yaw = 0, pitch = 0`, `forward = (0, 0, -1)`).
  - `right = Vec3::new(yaw.cos(), 0.0, -yaw.sin())` (horizontal right).
  - `up = Vec3::Y` (world `+Y` so Q/E moves cleanly up/down).
  - `move_local(forward_axis, right_axis, up_axis, dt)`: moves `position` by `(forward * forward_axis + right * right_axis + up * up_axis) * move_speed * dt.clamp(0.0, 0.1)`.
  - `apply_to_camera(&self, camera: &mut CameraRecord)`: sets `camera.position = self.position`, `camera.rotation = Quat::from_euler(EulerRot::YXZ, self.yaw, self.pitch, 0.0)`.

---

### 2.3 `OffscreenTarget` & `ViewportRect` (`mojing-core::renderer::target`)

- **Naming (P1-10 Fix)**: Named `OffscreenTarget` to avoid collision with `mojing_core::renderer::graph::RenderTargets`.
- **Struct Definition**:
  ```rust
  pub struct OffscreenTarget {
      texture: wgpu::Texture,
      view: wgpu::TextureView,
      width: u32,
      height: u32,
      format: wgpu::TextureFormat,
      generation: u64,
      pub(crate) transient_targets: Option<graph::RenderTargets>, // Lazy HDR/MSAA/Depth/Bloom owned per target!
  }

  /// Opaque per-viewport transient attachment cache for `render_to_view_with_viewport`.
  #[derive(Default)]
  pub struct ViewportTransients {
      pub(crate) transient_targets: Option<graph::RenderTargets>,
  }
  ```
- **Format & Error Contract (P0-4 Fix)**:
  - `OffscreenTarget::new(engine: &Engine, width: u32, height: u32) -> MojingResult<Self>` rejects `width == 0 || height == 0` with `MojingError::OutOfBounds` (`code() == "OUT_OF_BOUNDS"`) and always inherits `engine.color_format()`.
  - `Engine::render_to_target` checks `target.format() == self.color_format()` and returns `Err(MojingError::BufferLayoutError(...))` (`code() == "BUFFER_LAYOUT_ERROR"`) on mismatch.
- **Internal Render Decomposition & Borrow Split (P0-3, P0-5 & #7-4 Fix)**:
  - Both `Engine::render_targets` and `OffscreenTarget::transient_targets` / `ViewportTransients::transient_targets` are stored as `Option<graph::RenderTargets>`. Before calling `render_internal`, the caller `.take()`s the `Option<graph::RenderTargets>` into a local variable (eliminating double `&mut self` / `&mut target` borrow conflicts!) and writes it back after `render_internal` returns (even on error, via a small guard or restore).
  - Signature:
    ```rust
    fn render_internal(
        &mut self,
        out_view: &wgpu::TextureView,
        render_extent: (u32, u32),
        viewport: Option<ViewportRect>,
        transient_targets: &mut Option<graph::RenderTargets>,
        camera_key: CameraKey,
        elapsed_secs: f32,
    ) -> MojingResult<()>
    ```
  - `render_to_view`: `let mut rt = self.render_targets.take(); let res = self.render_internal(view, (self.width, self.height), None, &mut rt, camera_key, elapsed_secs); self.render_targets = rt; res` (preserving `LoadOp::Clear(TRANSPARENT)` when `viewport.is_none()`).
  - `render_to_target`: `let mut rt = target.transient_targets.take(); let res = self.render_internal(target.view(), (target.width(), target.height()), None, &mut rt, camera_key, elapsed_secs); target.transient_targets = rt; res`. **Never** mutates `self.width` / `self.height` / `self.render_targets`!
  - `render_to_view_with_viewport`: takes `transients: &mut ViewportTransients`:
    1. Rejects `viewport.width == 0 || viewport.height == 0` with `MojingError::OutOfBounds` (`code() == "OUT_OF_BOUNDS"`).
    2. Clamps `viewport` against `surface_extent` via `viewport.clamped(surface_w, surface_h)` (returns `Ok(())` no-op if clipped area is empty).
    3. Renders the 3D scene at `(vp.width, vp.height)` into `&mut transients.transient_targets` (using `RenderTargetsKey` lazy ensure).
    4. Executes the ToneMap pass on `out_view` with `LoadOp::Load` (preserving previously rendered viewports), `render_pass.set_viewport(vp.x as f32, vp.y as f32, vp.width as f32, vp.height as f32, 0.0, 1.0)`, and `render_pass.set_scissor_rect(vp.x, vp.y, vp.width, vp.height)`. Because `tonemap.wgsl` generates full-screen UVs from `vertex_index`, the tone-mapped image maps 1:1 into the viewport rectangle.
    5. **Multi-Viewport Submit Contract (P2)**: Each viewport call submits its own `wgpu::CommandEncoder` via `queue.submit(...)` because `frame`, `light`, and `tonemap` uniform buffers use shared `queue.write_buffer(...)`; batching multiple viewports into a single encoder would cause uniform write races.
    6. **GPU Culling Readback Note (P2)**: Document in `render_internal` and `culling.rs` that when `culling.rs` skips readback copy on rapid multi-viewport calls, readback slot synchronization must remain consistent (addressed or guarded cleanly when multiple viewports render in one frame).
- **Target-Aware Picking**:
  - `Engine::pick_pixel_sync_for_target(&mut self, target: &OffscreenTarget, x: u32, y: u32, camera_key: CameraKey, elapsed_secs: f32) -> MojingResult<Option<GpuPickHit>>` clamps `(x, y)` against `(target.width(), target.height())` and renders the pick pass at target dimensions without mutating `self.width` / `self.height`.

---

### 2.4 Optional Window Host (`mojing-native::window`, `feature = "window"`) & Route A `egui`

- **Cargo Configuration**:
  - `crates/mojing-native/Cargo.toml`:
    ```toml
    [features]
    default = []
    window = ["dep:winit"]

    [dependencies]
    mojing-core = { version = "0.1.2", path = "../mojing-core" }
    winit = { workspace = true, optional = true }
    # ...

    [dev-dependencies]
    egui = "0.37"        # wgpu-agnostic, compatible with egui-winit 0.37
    egui-winit = "0.37"  # depends on winit ^0.30.13 (matches Cargo.lock); NO egui-wgpu, NO eframe!

    [[example]]
    name = "desktop_demo"
    required-features = ["window"]

    [[example]]
    name = "egui_inspector"
    required-features = ["window"]
    ```
  - `crates/mojing/Cargo.toml`:
    ```toml
    [features]
    default = []
    native = ["dep:mojing-native"]
    window = ["native", "mojing-native/window"]
    ```
- **`SurfaceHost` (P1-8 & P2 Fixes)**:
  - Uses `wgpu::Instance::new(wgpu::InstanceDescriptor::from_env_or_default())` (by value per `wgpu 31`, matching existing codebase) with proper display handle from `winit` window — **never** `new_without_display_handle`.
  - Shares `pub(crate) fn default_device_descriptor() -> wgpu::DeviceDescriptor<'static>` with `HeadlessRenderer`.
  - Does **not** retain duplicate `Device`/`Queue` after `Engine::new` consumes them; calls `surface.configure(engine.device(), &self.config)`.
  - Pure helper `pub fn select_surface_format(formats: &[wgpu::TextureFormat]) -> wgpu::TextureFormat` (prefers `Bgra8UnormSrgb` / `Rgba8UnormSrgb`, falls back to `formats[0]`) — unit-testable without a GPU!
  - Handles `CurrentSurfaceTexture::{Success, Suboptimal, Outdated, Lost, Timeout, Occluded}` cleanly; skips resize/present when `width == 0 || height == 0`.
- **`InputState` (P0-8 & P1-7 Fixes)**:
  - Stores `pressed_keys: HashSet<KeyCode>`, `just_pressed_keys: HashSet<KeyCode>`, `mouse_buttons: HashSet<MouseButton>`, `cursor_pos: Vec2`, `drag_delta: Vec2`, `raw_mouse_motion: Vec2` (from `DeviceEvent::MouseMotion`), `scroll_delta: Vec2` (normalizing `LineDelta * 32.0` and `PixelDelta` into physical pixels).
  - Platform-agnostic test hooks: `handle_key(key, pressed)`, `handle_cursor(x, y)`, `handle_mouse_button(btn, pressed)`, `handle_mouse_motion(dx, dy)`, `handle_scroll(dx, dy)`, `handle_focus(focused)` (clears all pressed keys & mouse buttons when `focused == false`), `end_frame()` (clears `just_pressed_keys`, `drag_delta`, `raw_mouse_motion`, `scroll_delta`).
- **`WindowApp` Trait (P1-6 Fix)**:
  ```rust
  pub use winit;

  pub trait WindowApp {
      fn init(&mut self, ctx: &mut InitContext<'_>) -> MojingResult<()>;
      fn update(&mut self, ctx: &mut FrameContext<'_>) -> MojingResult<Option<CameraKey>>;
      fn on_window_event(&mut self, _ctx: &mut EventContext<'_>, _event: &winit::event::WindowEvent) -> bool { false }
      fn render_overlay(&mut self, _ctx: &mut OverlayContext<'_>) -> MojingResult<()> { Ok(()) }
      fn on_key(&mut self, _key: winit::keyboard::KeyCode, _pressed: bool) {}
  }
  ```
  - When `update` returns `Ok(None)`, `OverlayContext::needs_clear` is `true` and `OverlayContext::load_op()` returns `wgpu::LoadOp::Clear(wgpu::Color::BLACK)` (ensuring the swapchain texture is never read uninitialized); when `update` returns `Ok(Some(cam))`, `needs_clear` is `false` and `load_op()` returns `wgpu::LoadOp::Load`.
  - If `update` or `render_overlay` returns `Err(e)`, the runner logs the error and calls `event_loop.exit()` cleanly.
- **`readback_target_rgba8` & `HeadlessRenderer` Reuse**:
  - `readback_target_rgba8(engine: &Engine, target: &OffscreenTarget) -> MojingResult<Vec<u8>>` strips 256-byte row alignment and swizzles `BGRA -> RGBA` for `Bgra8UnormSrgb` / `Bgra8Unorm` targets (returning `MojingError::BufferLayoutError` for unsupported formats).
  - `HeadlessRenderer` owns an `OffscreenTarget` internally while still calling `engine.resize` (so `pick_pixel_sync` / `gpu_picking` stay in sync) and keeping `0×0` resize as a no-op.
- **Route A `EguiWgpuBridge` in `examples/egui_inspector.rs` (P0-1 Fix)**:
  - ~250-line self-contained `wgpu 31` 2D UI renderer inside `examples/egui_inspector.rs` (using only `egui` + `egui-winit` from `[dev-dependencies]`, zero `egui-wgpu` / `eframe`).
  - Uploads `egui::TexturesDelta`, binds `OffscreenTarget::view()` as `egui::TextureId::User(0)` with `target.generation()` rebind detection, renders `egui::ClippedPrimitive` with physical-pixel scissor clamping, uses `viewport_response.drag_delta()` + `egui` scroll for `OrbitController`, applies resize hysteresis (`round(rect * pixels_per_point)`), calls `camera.set_aspect(...)`, and supports PNG export via `readback_target_rgba8`.

---

### 2.5 `mojing::prelude` Definition (P2 Fix)

```rust
pub mod prelude {
    pub use crate::error::{MojingError, MojingResult};
    pub use crate::renderer::gltf_loader::GltfImportResult;
    pub use crate::renderer::picking::GpuPickHit;
    pub use crate::renderer::target::{OffscreenTarget, ViewportRect, ViewportTransients};
    pub use crate::renderer::{Engine, MeshOptions};
    pub use crate::resource::{
        AlphaMode, CameraKey, CullMode, GeometryKey, MaterialKey, NodeKey, PbrMaterialBuilder,
        PbrMaterialDesc, TextureKey,
    };
    pub use crate::scene::controller::{FlyController, OrbitController, MAX_PITCH_RAD};
    pub use crate::scene::light::{LightBuilder, LightKey, LightKind, LightSpec};
    pub use crate::scene::{CameraKind, CameraRecord, Scene, Transform};

    #[cfg(feature = "native")]
    pub use crate::native::{readback_target_rgba8, HeadlessRenderer};

    #[cfg(feature = "window")]
    pub use crate::native::window::{
        run_window_app, EventContext, FrameContext, InitContext, InputState, OverlayContext,
        SurfaceHost, WindowApp, WindowConfig,
    };
}
```

---

## 3. Cargo Feature & Dependency Matrix

| Crate | Default Features | Optional Features | `winit` Included? | `egui` / `egui-winit` Included? | `egui-wgpu` Included? | `wasm32` Clean? |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `mojing-core` | `[]` | — | Never | Never | Never | Yes |
| `mojing` | `[]` | `native`, `window` | Only with `window` | Never | Never | Yes (default) |
| `mojing-native` | `[]` | `window` | Only with `window` | `[dev-dependencies]` only | **Never** (Route A) | N/A (native) |

---

## 4. Verification & Release Gates

1. `cargo test --workspace`
2. `cargo test --workspace --all-features`
3. `cargo check -p mojing --target wasm32-unknown-unknown`
4. `cargo check -p mojing-core --target wasm32-unknown-unknown`
5. `cargo check -p mojing --features native`
6. `cargo check -p mojing-native --features window --example desktop_demo`
7. `cargo check --workspace --examples --all-features`
8. `cargo tree -p mojing -e normal --target wasm32-unknown-unknown` (assert zero `winit` / `egui` occurrences)
9. `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`
10. `cargo test --doc --workspace`
11. `cargo package --list` across `mojing-core`, `mojing-native`, `mojing` (at version `0.1.2`)
