# Feature Specification: Rust Ergonomics, Camera Controllers, `OffscreenTarget` & Native Window Host

- **Spec ID**: `001-rust-ergonomics-and-native-host`
- **Target Release**: `v0.1.2` (Stage 1 of [`docs/roadmap.md`](../../docs/roadmap.md))
- **Status**: Revised (Ready for Final Sign-Off)
- **Author**: Leon Li (`mojing-org`)
- **Constitution Compliance**: Verified against [`specs/constitution.md`](../constitution.md) (v1.1)

---

## 1. Problem Statement & Motivation

`mojing v0.1.0` delivers a complete GPU-driven rendering core (`Reverse-Z PBR`, `Compute HDR IBL`, `100k GPU culling`, `5-Pass HDR Render Graph`, `Dual-Track Picking`, `Custom WGSL`), but standalone Rust developers currently face four ergonomic gaps:

1. **Verbose Scene Setup**: Creating a single mesh requires manually allocating `client_id` values, calling `create_node` → `set_transform` → `attach_mesh`, registering IDs in `ClientIdTable`, and filling out full struct literals for `PbrMaterialDesc` and `LightRecord`.
2. **No Built-In Camera Controllers**: Native Rust callers have no reusable `OrbitController` or `FlyController` (unlike `gpujs` on the web) and must reimplement spherical orbit math, exponential damping, and Right-Handed Y-up pitch clamping.
3. **No First-Class `OffscreenTarget` or Multi-Viewport API**: Embedding Mojing inside desktop GUI frameworks (`egui`, `iced`, `GPUI`) or rendering picture-in-picture / split-screen viewports requires an explicit offscreen target abstraction owning its own transient render-graph attachments, plus viewport/scissor control.
4. **Heavy Desktop Window Boilerplate**: Every interactive desktop example currently duplicates ~180–270 lines of `winit` event loop, `wgpu::Surface` setup, DPI resize, and swapchain `Outdated`/`Lost`/`Timeout`/`Occluded` recovery.

---

## 2. Goals & Functional Requirements

### FR-001: Idiomatic Rust Builders & Scene Ergonomics (`mojing-core`)
- **FR-001.1 (Auto `client_id` Allocator & Reserved Namespace)**:
  - `Scene` provides a hand-written `Default` implementation identical to `Scene::new()` (replacing `#[derive(Default)]`), initializing `next_auto_client_id = 0x8000_0000`.
  - **Namespace Contract**: IDs in `[1, 0x7FFF_FFFF]` are reserved for external / `gpujs` binary command streams. IDs in `[0x8000_0000, u32::MAX - 1]` are reserved for native Rust auto-allocation. `0` (picking background) and `u32::MAX` (command-buffer sentinel) are **never** allocated.
  - Allocation via `Engine::alloc_client_id()` skips any ID already occupied in `ClientIdTable` (`nodes`, `cameras`, `lights`, and `instanced_pools`, since GPU picking's `.r` channel shares `client_id` across nodes and instanced pools) and returns `Err(MojingError::OutOfBounds(...))` (`code() == "OUT_OF_BOUNDS"`) on range exhaustion (`>= u32::MAX`).
- **FR-001.2 (Ergonomic Builders & `Transform` Helpers)**:
  - **`Transform` (`crates/mojing-core/src/scene/mod.rs`)**: Add `Transform::from_position(Vec3)`, `Transform::from_trs(Vec3, Quat, Vec3)`, `.with_position(Vec3)`, `.with_rotation(Quat)`, and `.with_scale(Vec3)`, preserving existing `Transform::to_mat4()`.
  - **`PbrMaterialDesc` & `PbrMaterialBuilder` (`crates/mojing-core/src/resource/builder.rs`)**:
    - Derive `PartialEq` on `PbrMaterialDesc`.
    - `PbrMaterialBuilder` accepts `impl Into<Vec4>` for `.base_color(...)` and `impl Into<Vec3>` for `.emissive(...)`.
    - Supports `.metallic(f32)`, `.roughness(f32)`, `.normal_scale(f32)`, `.occlusion_strength(f32)`, `.alpha_cutoff(f32)`, `.cull_mode(CullMode)`, `.alpha_mode(AlphaMode)`, and texture setters `.base_color_tex(TextureKey)`, `.normal_tex(TextureKey)`, `.metallic_roughness_tex(TextureKey)`, `.occlusion_tex(TextureKey)`, `.emissive_tex(TextureKey)`.
    - Explicit clamping & NaN rules: `metallic` clamped to `[0.0, 1.0]` (NaN → `0.0`), `roughness` clamped to `[0.04, 1.0]` (NaN → `0.5`), `occlusion_strength` clamped to `[0.0, 1.0]` (NaN → `1.0`), `alpha_cutoff` clamped to `[0.0, 1.0]` (NaN → `0.5`), `normal_scale` finite or fallback `1.0`.
  - **`LightBuilder` (`crates/mojing-core/src/scene/light.rs`)**:
    - Placed in `scene/light.rs` to avoid `resource` → `scene` reverse dependency.
    - Explicit direction semantics:
      - `LightBuilder::directional(direction_toward_light: impl Into<Vec3>)` — vector pointing **toward** the light source (normalized on build, zero/non-finite fallback `+Y`).
      - `LightBuilder::point(position: impl Into<Vec3>)`
      - `LightBuilder::spot(position: impl Into<Vec3>, emission_direction: impl Into<Vec3>)` — emission direction the spotlight points toward (normalized on build, zero/non-finite fallback `-Y`).
    - Setters: `.color(impl Into<Vec3>)`, `.intensity(f32)` (clamped `>= 0.0`), `.range(f32)` (applies to `Point`/`Spot`; documented no-op on `Directional`), `.cone(inner_rad: f32, outer_rad: f32)` (applies to `Spot`, clamps `0 <= inner <= outer <= PI/2` and converts to cosines; no-op on `Directional`/`Point`), `.cast_shadow(bool)` (applies to `Directional`; no-op on `Point`/`Spot`), `.shadow(DirectionalShadowConfig)` (stores optional shadow config applied when spawned via `Engine::spawn_light`, and sets `cast_shadow = true` on `Directional`), `.enabled(bool)`.
    - `.build() -> LightSpec` (contains `kind: LightKind`, `enabled: bool`, `shadow_config: Option<DirectionalShadowConfig>`), plus `.build_record(client_id: u32) -> LightRecord` for callers inserting manually.
- **FR-001.3 (Unified `Engine` Spawn & Load Helpers)**:
  - All high-level spawn helpers live on `Engine` so they allocate via the auto `client_id` allocator **and** register in `ClientIdTable` (making `render_by_client_camera` and GPU picking reverse lookup work out of the box):
    - `MeshOptions { pub cast_shadow: bool, pub receive_shadow: bool, pub layers: u32, pub visible: bool, pub parent: Option<NodeKey> }` (`Default`: `cast_shadow: true`, `receive_shadow: true`, `layers: 1`, `visible: true`, `parent: None`).
    - `Engine::spawn_mesh(&mut self, geometry: GeometryKey, material: MaterialKey, transform: Transform) -> MojingResult<NodeKey>` (delegates to `spawn_mesh_with` with `MeshOptions::default()`).
    - `Engine::spawn_mesh_with(&mut self, geometry: GeometryKey, material: MaterialKey, transform: Transform, options: MeshOptions) -> MojingResult<NodeKey>` — validates `geometry`, `material`, and optional `parent` handles, returning `MojingError::InvalidHandle` (`code() == "INVALID_HANDLE"`) on invalid keys.
    - `Engine::spawn_camera_perspective(&mut self, fov_y_rad: f32, aspect: f32, near: f32, far: f32, eye: Vec3, target: Vec3) -> MojingResult<CameraKey>` — creates Reverse-Z perspective camera, registers in `ClientIdTable`; returns `MojingError::OutOfBounds` (`code() == "OUT_OF_BOUNDS"`) on degenerate `eye == target` or vertical collinear view direction (`|(target - eye).normalize().dot(Vec3::Y)| > 0.9999`).
    - `Engine::spawn_light(&mut self, spec: impl Into<LightSpec>) -> MojingResult<LightKey>` — inserts light, registers in `ClientIdTable`, and applies `shadow_config` via `self.scene.lights.set_shadow_config(light_key, cfg)` if present.
    - `Engine::load_glb(&mut self, bytes: &[u8]) -> MojingResult<GltfImportResult>` — reuses the same auto `client_id` allocator via an allocator closure (or post-validating `< u32::MAX` and zero collisions against `ClientIdTable`, while keeping `load_glb_bytes` backward-compatible).
  - **`CameraRecord::set_aspect(&mut self, aspect: f32) -> bool`**: Updates `aspect` on `CameraKind::Perspective` when `aspect.is_finite() && aspect > 0.0` (returns `false` / no-op on invalid values or `CameraKind::Orthographic`).
  - **`mojing::prelude`**: Re-exports the curated ergonomic surface (builders, controllers, `OffscreenTarget`, `ViewportRect`, `MeshOptions`, `Transform`, core keys, and `window` items when `feature = "window"` is enabled).

### FR-002: Pure-Rust Platform-Agnostic Camera Controllers (`mojing-core`)
- **FR-002.1 (`OrbitController`)**:
  - Implemented in `mojing-core::scene::controller` with pure `glam` math and **zero** OS/window dependencies and **zero** `std::time::Instant` calls (100% `wasm32-unknown-unknown` safe).
  - Right-Handed Y-up spherical coordinates `(target, distance, yaw, pitch)` with unified constant `MAX_PITCH_RAD: f32 = 1.553_343` (`89.0°`, clamped to `[-MAX_PITCH_RAD, +MAX_PITCH_RAD]`).
  - Constructors: `OrbitController::new(target, distance, yaw, pitch)` and `OrbitController::from_look_at(eye: Vec3, target: Vec3)` (handles degenerate `eye == target` by defaulting to `(distance = 1.0, yaw = 0.0, pitch = 0.0)` and near-polar eye positions by clamping `pitch`). Default tuning: `min_distance = 0.2`, `max_distance = 10_000.0`, `zoom_speed = 0.1`, `damping = 10.0`, `ortho_height_per_distance = 0.5`.
  - Input methods: `orbit(delta_yaw_rad, delta_pitch_rad)`, `pan(delta_x_px, delta_y_px, fov_y_rad, viewport_height_px)` (scales by `2.0 * distance * (fov_y_rad * 0.5).tan() / viewport_height_px`), `zoom(delta_scroll)` (multiplicative `distance *= (-delta_scroll * zoom_speed).exp()`), `set_target`, `set_distance_bounds`, `set_pitch_bounds`, `set_damping`.
  - **Damping & `dt` Contract**: `dt` is sanitized (`if !dt.is_finite()` → snap; else `dt = dt.clamp(0.0, 0.1)`). If `damping <= 0.0 || !dt.is_finite()`, smoothing factor `alpha = 1.0` (instant snap); otherwise `alpha = 1.0 - (-damping * dt).exp()`. Yaw is **never** wrapped during damping interpolation so shortest/continuous rotation never jumps across `±π`.
  - `apply_to_camera(&self, camera: &mut CameraRecord)`: computes orientation via `Quat::from_euler(EulerRot::YXZ, yaw, -pitch, 0.0)` (no `look_at` pole NaN), preserves `CameraKind` and `aspect`; for `CameraKind::Orthographic`, sets symmetric half-height `half_h = self.distance * self.ortho_height_per_distance` and `half_w = half_h * aspect` (preventing per-frame cumulative drift).
- **FR-002.2 (`FlyController`)**:
  - First-person WASD/QE movement (`move_local(forward, right, up, dt)`) + mouse look (`look(delta_yaw_rad, delta_pitch_rad)`), speed multiplier, pitch clamping to `[-MAX_PITCH_RAD, +MAX_PITCH_RAD]`, and `apply_to_camera(&self, camera: &mut CameraRecord)`.
  - Explicit conventions: positive `pitch` looks **up** (nose up); positive `yaw` rotates counter-clockwise around `+Y`; `forward` includes pitch (`(-yaw.sin() * pitch.cos(), pitch.sin(), -yaw.cos() * pitch.cos())`); `right` is horizontal `(yaw.cos(), 0.0, -yaw.sin())`; `up` is world `+Y` (`Vec3::Y`) so Q/E moves cleanly vertically like standard 3D editors.

### FR-003: Explicit `OffscreenTarget` & Multi-Viewport / Scissor (`mojing-core`)
- **FR-003.1 (`OffscreenTarget`)**:
  - Named `OffscreenTarget` (avoiding collision with existing `graph::RenderTargets` exported through `mojing::*`).
  - Constructed via `OffscreenTarget::new(engine: &Engine, width: u32, height: u32) -> MojingResult<Self>`, automatically inheriting `engine.color_format()` (no arbitrary mismatched format that would panic ToneMap's compiled pipeline).
  - Owns:
    - Output `wgpu::Texture` (`TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_SRC`) + `wgpu::TextureView`
    - `generation: u64` counter (starts at `1`, increments on every actual reallocation)
    - Its own lazy `graph::RenderTargets` transient attachment set (HDR `Rgba16Float`, MSAA color/depth, bloom mip chain) so rendering to an `OffscreenTarget` **never** mutates `Engine`'s global dimensions or forces reallocations across differently sized viewports.
  - Rejects zero dimensions (`width == 0 || height == 0`) with `MojingError::OutOfBounds` (`code() == "OUT_OF_BOUNDS"`).
- **FR-003.2 (`OffscreenTarget::resize`)**:
  - `OffscreenTarget::resize(&mut self, device: &wgpu::Device, width: u32, height: u32) -> MojingResult<bool>`: returns `Ok(false)` (no-op, `generation` unchanged) when dimensions match; returns `Err(MojingError::OutOfBounds)` (`code() == "OUT_OF_BOUNDS"`) when zero; reallocates texture/view, clears its `Option<graph::RenderTargets>` for lazy resize on next render, increments `generation`, and returns `Ok(true)`.
- **FR-003.3 (`ViewportRect`, `ViewportTransients`, Multi-Viewport Rendering & Target-Aware Picking)**:
  - `ViewportRect { pub x: u32, pub y: u32, pub width: u32, pub height: u32 }` in physical pixels, with `ViewportRect::clamped(self, surface_w: u32, surface_h: u32) -> Option<ViewportRect>` (returns `None` if clipped area is empty).
  - `ViewportTransients` (`#[derive(Default)]`): opaque wrapper around `Option<graph::RenderTargets>` so callers can own per-viewport transient attachments cleanly without constructing internal render-graph types.
  - `Engine::render_to_target(&mut self, target: &mut OffscreenTarget, camera_key: CameraKey, elapsed_secs: f32) -> MojingResult<()>`: validates `target.format() == self.color_format()` (returning `MojingError::BufferLayoutError`, `code() == "BUFFER_LAYOUT_ERROR"`, on mismatch), renders using `target`'s own transient `Option<graph::RenderTargets>`, without mutating global `Engine` dimensions.
  - `Engine::render_to_view_with_viewport(&mut self, view: &wgpu::TextureView, surface_extent: (u32, u32), viewport: ViewportRect, transients: &mut ViewportTransients, camera_key: CameraKey, elapsed_secs: f32) -> MojingResult<()>`:
    - Returns `MojingError::OutOfBounds` (`code() == "OUT_OF_BOUNDS"`) if `viewport.width == 0 || viewport.height == 0`.
    - Renders the scene at `viewport.width × viewport.height` into `transients`.
    - Executes ToneMap pass with `LoadOp::Load`, `set_viewport`, and `set_scissor_rect` onto `view` so multiple viewports composite cleanly without clearing each other.
    - Each viewport call submits its own command buffer (required because `frame`/`light`/`tonemap` uniform buffers use shared `queue.write_buffer`).
  - `Engine::pick_pixel_sync_for_target(&mut self, target: &OffscreenTarget, x: u32, y: u32, camera_key: CameraKey, elapsed_secs: f32) -> MojingResult<Option<GpuPickHit>>`: target-aware GPU picking using `target`'s dimensions.
- **FR-003.4 (Zero-Copy `egui` Integration — Route A)**:
  - `OffscreenTarget` integrates zero-copy with pure `egui` + `egui-winit` via a lightweight self-contained ~250-line `wgpu` 2D UI render bridge (`EguiWgpuBridge`) that stays on **`wgpu 31`** with **zero `egui-wgpu` or `eframe` dependency**.
  - The bridge binds `target.view()` directly into a `wgpu::BindGroup` for `egui::TextureId::User(id)` and rebinds automatically whenever `target.generation()` increments.

### FR-004: Optional Native Window Host (`mojing-native`, feature `window`)
- **FR-004.1 (Opt-In Feature Gate & Re-Exports)**:
  - Opt-in Cargo feature `window = ["dep:winit"]` on `mojing-native` (and `mojing` feature `window = ["native", "mojing-native/window"]`). **Default features remain `default = []`**.
  - When `feature = "window"` is enabled, `mojing_native::window` re-exports `pub use winit;` so callers never need a separate `winit` dependency to match `KeyCode` or `WindowEvent` types.
- **FR-004.2 (`SurfaceHost`, `InputState`, `WindowApp`, `run_window_app`)**:
  - **`SurfaceHost`**: Shares `wgpu::DeviceDescriptor` helper with `HeadlessRenderer`; uses proper window display handle (never `new_without_display_handle`); borrows `device`/`queue` from `engine.device()` / `engine.queue()` after `Engine::new` consumes them; handles DPI resize (skipping `0×0` minimized frames) and `CurrentSurfaceTexture::{Outdated, Lost, Timeout, Occluded}` recovery cleanly.
  - **`InputState`**: Tracks general `HashSet<KeyCode>` (`pressed` + `just_pressed`), mouse button states, physical-pixel drag deltas, raw `DeviceEvent::MouseMotion` delta (for `FlyController`), and normalized scroll delta (`LineDelta` scaled by line-height constant + `PixelDelta`). Exposes platform-agnostic methods `handle_key(KeyCode, bool)`, `handle_cursor(f64, f64)`, `handle_mouse_button(MouseButton, bool)`, `handle_mouse_motion(f64, f64)`, `handle_scroll(f32, f32)`, `handle_focus(bool)` (clears all pressed keys & mouse buttons on `Focused(false)`), and `end_frame()`.
  - **`WindowApp` trait**:
    - `init(&mut self, ctx: &mut InitContext<'_>) -> MojingResult<()>`
    - `update(&mut self, ctx: &mut FrameContext<'_>) -> MojingResult<Option<CameraKey>>` (returning `Ok(None)` lets apps like `egui_inspector` render exclusively to `OffscreenTarget`s and draw the swapchain in `render_overlay`; returning `Err(e)` logs the error via `log::error!` and exits the event loop cleanly).
    - `on_window_event(&mut self, _ctx: &mut EventContext<'_>, _event: &winit::event::WindowEvent) -> bool { false }` (returns `true` if consumed, e.g., by `egui_winit`).
    - `render_overlay(&mut self, _ctx: &mut OverlayContext<'_>) -> MojingResult<()> { Ok(()) }` (receives swapchain `view`, `encoder`, `device`, `queue`, `surface_format`, `width`, `height`, `scale_factor`, plus `needs_clear: bool` / `load_op()` — when `update` returns `Ok(None)`, `needs_clear` is `true` so `load_op()` returns `LoadOp::Clear(Color::BLACK)` instead of reading uninitialized swapchain contents; when `update` returns `Ok(Some(_))`, `load_op()` returns `LoadOp::Load`).
    - `on_key(&mut self, _key: winit::keyboard::KeyCode, _pressed: bool) {}`
  - **`FrameContext`**: Exposes `dt`, `elapsed_secs`, `width`, `height`, `scale_factor`, `surface_format`, `input: &InputState`, `engine: &mut Engine`, `request_exit()`, and `set_cursor_grab(bool)`.
- **FR-004.3 (Aligned Offscreen Readback & `HeadlessRenderer` Reuse)**:
  - `mojing-native` provides `readback_target_rgba8(engine: &Engine, target: &OffscreenTarget) -> MojingResult<Vec<u8>>` handling 256-byte `bytes_per_row` alignment and performing BGRA→RGBA channel swizzle when `target.format()` is `Bgra8UnormSrgb` or `Bgra8Unorm` (standard on macOS Metal swapchains), returning `MojingError::BufferLayoutError` (`code() == "BUFFER_LAYOUT_ERROR"`) for unsupported formats.
  - `HeadlessRenderer` internally reuses `OffscreenTarget` while continuing to call `engine.resize` (preserving `pick_pixel_sync` / `gpu_picking` dimensions) and keeping `0×0` resize as a no-op.
- **FR-004.4 (Reference Examples & Rustdoc)**:
  - Refactor `examples/desktop_demo.rs` (`required-features = ["window"]`) to showcase the concise `WindowApp` + `OrbitController` API (~35–50 lines).
  - Add `examples/egui_inspector.rs` (`required-features = ["window"]`, with `egui` and `egui-winit` strictly in `mojing-native` `[dev-dependencies]`, NO `egui-wgpu` / `eframe`) demonstrating Route A: self-contained ~250-line `EguiWgpuBridge` on `wgpu 31`, zero-copy `OffscreenTarget` viewport with `generation()` rebind + resize hysteresis, `camera.set_aspect`, `viewport_response.drag_delta()`, live PBR/Light/Bloom/Tonemap inspector, and PNG export.
  - Bump workspace and path dependency versions to `0.1.2`, update `CHANGELOG.md` and `README.md`, and verify `cargo test --doc --workspace`.

---

## 3. Non-Functional Requirements & Guardrails

1. **Zero Core Bloat**: `mojing-core` and default `mojing` (`default = []`) MUST NOT depend on `winit`, `egui`, or any OS windowing crate; `mojing-native` library `[dependencies]` MUST NOT depend on `egui`. Verified via `cargo tree -p mojing -e normal --target wasm32-unknown-unknown`.
2. **WASM32 Compatibility**: `cargo check -p mojing --target wasm32-unknown-unknown` and `cargo check -p mojing-core --target wasm32-unknown-unknown` MUST pass with zero warnings; zero `std::time::Instant` in `mojing-core`; downstream `gpujs` WASM footprint remains strictly `< 500 KB` gzip.
3. **Backward Compatibility**: All existing `v0.1.0` public APIs and binary command opcodes remain intact without breaking changes.
4. **Strict TDD & Visual Regression**:
   - Every task (including Phase 4 & Phase 5) has explicit Red tests written BEFORE implementation.
   - All 6 existing committed PNG Golden Image baselines + `gpu_picking` continue to pass, plus 2 new Golden Image tests (`OffscreenTarget` parity and split-screen `ViewportRect`).
5. **Zero-Warning Docs**: `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` and `cargo test --doc --workspace` pass 100%.

---

## 4. Out of Scope (Deferred to Stage 2+)

- Public `StorageBuffer` / `ComputePass` API (`specs/002-compute-api-and-extensible-graph`).
- 3D Gaussian Splatting & Point Clouds (`specs/003-3dgs-and-point-cloud`).
- Full standalone `Mojing Studio` desktop application crate (tracked separately in [`docs/egui-client-plan.md`](../../docs/egui-client-plan.md)).
