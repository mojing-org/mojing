# Changelog

All notable changes to **Mojing (`《墨经》`)** are documented in this file.

## [0.1.2] — 2026-12-11

### Added
- **Idiomatic Rust Scene & Builder Ergonomics (`mojing-core`)**:
  - `Transform` convenience constructors & fluent setters (`from_position`, `from_trs`, `with_position`, `with_rotation`, `with_scale`) and `CameraRecord::set_aspect`.
  - `PbrMaterialBuilder` (with range clamping, NaN fallbacks, `impl Into<Vec4>` / `impl Into<Vec3>`, and all 5 PBR texture slots) and `#[derive(PartialEq)]` on `PbrMaterialDesc`.
  - `LightBuilder` & `LightSpec` for Directional, Point, and Spot lights with explicit direction semantics and `.shadow(DirectionalShadowConfig)`.
  - Auto `client_id` allocator (`0x8000_0000..u32::MAX`) via `Engine::alloc_client_id()`, hand-written `Scene::default()`, and unified `Engine::spawn_mesh`, `spawn_mesh_with` (`MeshOptions`), `spawn_camera_perspective`, `spawn_light`, and `load_glb`.
  - Curated `mojing::prelude` facade module and compile-tested Rustdoc tutorials.
- **Pure-Rust Platform-Agnostic Camera Controllers (`mojing-core::scene::controller`)**:
  - `OrbitController` (Right-Handed Y-up spherical coordinates, `MAX_PITCH_RAD`, exponential damping with non-finite `dt` snap, continuous unwrapped yaw, perspective & orthographic support).
  - `FlyController` (first-person WASD/QE movement + mouse look, zero `std::time::Instant` for 100% `wasm32-unknown-unknown` compatibility).
- **Explicit `OffscreenTarget` & Multi-Viewport Rendering (`mojing-core` + `mojing-native`)**:
  - `OffscreenTarget` (inherits `engine.color_format()`, owns lazy per-target transient HDR/MSAA/Depth/Bloom attachments, tracks `generation()` across resizes).
  - `ViewportRect`, `ViewportTransients`, `Engine::render_to_target`, `Engine::render_to_view_with_viewport` (`LoadOp::Load` + viewport/scissor), and target-aware `Engine::pick_pixel_sync_for_target`.
  - `mojing_native::readback_target_rgba8` with 256-byte row alignment stripping and automatic `BGRA -> RGBA` swizzle, reused internally by `HeadlessRenderer`.
  - 2 new GPU Golden Image tests (`OffscreenTarget` parity and split-screen `ViewportRect`).
- **Optional Native Window Host (`mojing-native`, feature `window`, `default = []`)**:
  - `mojing_native::window` (`pub use winit`, `WindowConfig`, `InputState`, `SurfaceHost`, `InitContext`, `EventContext`, `FrameContext`, `OverlayContext`, `WindowApp`, `run_window_app`) with `mojing` feature `window = ["native", "mojing-native/window"]`.
  - Refactored `examples/desktop_demo.rs` to a concise `WindowApp` + `OrbitController` showcase.
  - Added standalone desktop studio app `apps/mojing-studio` (`cargo run -p mojing-studio`, `publish = false`) demonstrating Route A (`egui 0.37` + `egui-winit 0.37` + self-contained `EguiWgpuBridge` on `wgpu 31`, zero-copy `OffscreenTarget` viewport with `generation()` rebind & resize hysteresis, bilingual EN/ZH i18n with `settings.toml` persistence, OS system CJK font fallback, macOS native `muda` menu bar / Win & Linux dark `egui` menu bar, live PBR/Shadow/MSAA/ToneMap/Bloom Inspector, and 1280×720 PNG export).

## [0.1.0] — 2026-12-08

### Added
- Initial release of `mojing`, `mojing-core`, and `mojing-native`:
  - Right-Handed Y-up Reverse-Z (`Depth32Float`) GPU-driven 3D renderer on `wgpu 31`.
  - 5-Pass HDR Render Graph (`ShadowMapPass`, `ComputeCullingPass`, `MainHdrPass` 4×/1× MSAA, 6-level Karis Average `BloomPass`, `ToneMapCompositePass` with `ACES`/`AgX`/`None`).
  - Cook-Torrance GGX PBR + GPU Compute HDR IBL (`.hdr`), glTF 2.0 (`.glb`) loader, 100k+ GPU-culled indirect instancing, Dual-Track Picking (lazy SAH BVH + `Rgba32Uint` GPU ID-Buffer), and Dual-Mode Custom WGSL materials.
  - `HeadlessRenderer` and 6 committed PNG Golden Image visual regression baselines.
