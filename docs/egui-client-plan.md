# Mojing Studio (`egui` Native Client) — Architecture & Roadmap Plan

> **Status**: Architecture Blueprint (Updated for `wgpu 31` Route A)  
> **Target Stack**: Pure Rust + `mojing` (`wgpu 31`) + `egui` + `egui-winit` + Lightweight Self-Contained `wgpu` 2D UI Bridge (optional `egui_dock` in Phase 2)  
> **Author**: Leon Li (`mojing-org`)

---

## 1. Why `egui` + Route A (Self-Contained `wgpu` Bridge) for Mojing's Native Client?

1. **Zero `egui-wgpu` / `eframe` Version Lock-In (Route A)**:
   - Mojing tracks modern `wgpu` (`wgpu 31.x`), whereas `egui-wgpu` frequently lags behind upstream `wgpu` releases.
   - Instead of downgrading `wgpu` or depending on `egui-wgpu` / `eframe`, Mojing integrates **pure `egui` + `egui-winit`** (both 100% `wgpu`-agnostic) with a lightweight, self-contained **~250-line `wgpu` 2D UI render bridge** (`EguiWgpuBridge`).
   - This permanently decouples Mojing from `egui-wgpu` release cycles and gives full control over swapchain formats, sRGB blending, scissor rects, and zero-copy `OffscreenTarget` texture binding for games, 3D editors, and simulation workbenches.
2. **Zero-Copy Shared `wgpu` Pipeline**:
   - `EguiWgpuBridge` uses the exact same `wgpu::Device` and `wgpu::Queue` as `mojing-core` (`engine.device()` / `engine.queue()`).
   - Mojing renders into an `OffscreenTarget` (`wgpu::TextureView` with `RENDER_ATTACHMENT | TEXTURE_BINDING | COPY_SRC`), and `EguiWgpuBridge` binds that `wgpu::TextureView` directly as a user `egui::TextureId::User(id)` via a `wgpu::BindGroup` — **zero CPU readback and zero VRAM copy**.
3. **Immediate-Mode Velocity for 3D Inspectors**:
   - Scene hierarchy trees, PBR material sliders (`metallic`, `roughness`, `emissive`), directional shadow & HDR Bloom controls, `ACES`/`AgX` tone-mapping selectors, and live FPS/draw-call telemetry require minimal boilerplate.
4. **Clean Separation from Engine Core**:
   - Per [`specs/constitution.md`](../specs/constitution.md), `mojing-core`, default `mojing` (`default = []`), and `mojing-native` library `[dependencies]` NEVER depend on `egui`. All `egui` / `egui-winit` code stays strictly in `mojing-native` `[dev-dependencies]` (for `examples/egui_inspector.rs`) or a dedicated external application crate (`mojing-studio`).

---

## 2. Two-Mode Zero-Copy Integration Architecture

Mojing's `OffscreenTarget` (introduced in `specs/001`) enables two complementary `egui` integration patterns:

### Mode A: Embedded Viewport Panel (Recommended for Studio / Editors)
```text
┌──────────────────────────────────────────────────────────────────────┐
│  winit Window (Swapchain)                                            │
│                                                                      │
│  1. Mojing Engine ──► OffscreenTarget (Rgba8UnormSrgb, inheriting    │
│         │               engine.color_format(); resizes with          │
│         │               hysteresis & bumps target.generation())      │
│         ▼                                                            │
│  2. EguiWgpuBridge:                                                  │
│       - Applies egui::TexturesDelta (atlas upload/patch/free)        │
│       - Rebinds OffscreenTarget TextureView when generation() bumps  │
│         ▼                                                            │
│  3. EguiWgpuBridge RenderPass ──► Draws Dock Panels + 3D Image       │
│     (ClippedPrimitive vertex/index upload + scissor + premul alpha)  │
└──────────────────────────────────────────────────────────────────────┘
```
- **Color Format Contract**: `OffscreenTarget::new(&engine, w, h)` inherits `engine.color_format()` (recommended: `wgpu::TextureFormat::Rgba8UnormSrgb`). Because Mojing's ToneMap pipeline compiles against `engine.color_format()`, using an sRGB format lets the GPU perform hardware linear→sRGB encoding on write and sRGB→linear decoding on `egui` sampling without double-gamma artifacts.
- **Resize & `generation()` Rebind + Hysteresis**:
  - Target physical dimensions are computed as `w = (rect.width() * pixels_per_point).round().max(1.0) as u32` and `h = (rect.height() * pixels_per_point).round().max(1.0) as u32`.
  - To avoid reallocating GPU textures on every pixel while dragging a dock splitter, apply **resize hysteresis** (e.g., resize immediately when pointer is released or when `|new - cur| >= 8 px` / debounce window elapses, while scaling the existing texture smoothly in the interim).
  - Whenever `OffscreenTarget::resize` reallocates its underlying `wgpu::Texture`, it increments `target.generation(): u64`. `EguiWgpuBridge` compares the cached generation against `target.generation()` and rebuilds the `wgpu::BindGroup` for `egui::TextureId::User(viewport_id)` automatically.
  - Immediately after resize, call `camera.set_aspect(target.width() as f32 / target.height() as f32)` so the perspective projection never stretches.
- **Pros**: Supports multiple simultaneous viewports (Perspective + Top/Front CAD views, each with its own `OffscreenTarget` and lazy `graph::RenderTargets`), dockable split panes (`egui_dock`), and exact viewport-local mouse picking coordinates.

### Mode B: Fullscreen 3D + Floating HUD Overlay (Recommended for Viewers / Demos)
```text
1. Mojing Engine renders 3D scene:
     4x MSAA Color/Depth ──► Resolve to Rgba16Float HDR ──► Bloom ──► ToneMap writes to Swapchain TextureView
2. EguiWgpuBridge renders transparent floating HUD panels on top of the Swapchain TextureView (LoadOp::Load)
```
- **Pros**: Zero intermediate `OffscreenTarget` allocation; full swapchain resolution with Mojing's standard MSAA → `Rgba16Float` HDR → ToneMap pipeline, plus `WindowApp::render_overlay` hook for minimal boilerplate.

---

## 3. Lightweight `EguiWgpuBridge` Design (~250 Lines, `wgpu 31` Native)

The self-contained bridge handles the exact minimal surface area required by `egui`:
1. **WGSL Shader & Colorspace Contract (~45 lines)**:
   - `egui::epaint::Vertex` carries `pos: [f32; 2]` (logical points), `uv: [f32; 2]`, and `color: [u8; 4]` (premultiplied sRGB gamma-space RGBA).
   - Both `egui` managed textures (`Rgba8UnormSrgb`) and `OffscreenTarget` (`Rgba8UnormSrgb` / `Bgra8UnormSrgb`) are sampled by the GPU as **linear** RGB values in WGSL.
   - Fragment shader contract (exact, unambiguous):
     1. Convert sampled texture RGB from linear to sRGB (`linear_to_srgb(tex.rgb)`).
     2. Multiply in gamma space: `let out_srgb = vec4<f32>(tex_srgb * in.color.rgb, tex.a * in.color.a);`.
     3. When rendering to an `*Srgb` swapchain target, convert `out_srgb.rgb` back to linear via `srgb_to_linear(out_srgb.rgb)` before returning (the GPU hardware then encodes linear→sRGB on write); when rendering to a non-sRGB target, output `out_srgb` directly.
   - Blend state: `BlendState::PREMULTIPLIED_ALPHA_BLENDING` (`src_factor: One`, `dst_factor: OneMinusSrcAlpha`, `operation: Add`) for both color and alpha.
2. **Texture Management**:
   - `HashMap<egui::TextureId, TextureEntry>` storing `egui::TextureId::Managed(u64)` textures (updated via `TexturesDelta::set` full/partial `queue.write_texture` and removed via `TexturesDelta::free`) and `egui::TextureId::User(u64)` external `wgpu::TextureView` bind groups (e.g., `OffscreenTarget`, re-bound whenever `target.generation()` changes).
3. **Geometry Upload & Scissor Rendering**:
   - Flattens `egui::ClippedPrimitive` meshes into dynamic vertex/index buffers (grown on demand).
   - For each `ClippedPrimitive`, converts `clip_rect` to physical pixel scissor rect (`clamped` to `[0..surface_w, 0..surface_h]`), skips empty rects, binds the primitive's `TextureId` bind group, and issues `draw_indexed`.

---

## 4. Input Arbitration Protocol (Crucial UX Detail)

When embedding a 3D viewport inside `egui`, pointer and keyboard events must never fight between UI widgets and 3D camera controls:

1. **Single Event Entry Point**:
   - Forward every `winit::event::WindowEvent` first to `egui_winit::State::on_window_event(window, event)`.
   - Do **not** feed raw `winit` mouse drag/scroll events directly into `OrbitController` when using Mode A; this prevents double-routing when dragging sliders or the viewport.
2. **Viewport Hit-Testing via `egui::Response`**:
   - Inside `egui::CentralPanel`, allocate the viewport image with `egui::Sense::click_and_drag()`.
   - Route orbit/pan using `viewport_response.drag_delta()` (in logical points; convert to physical pixels via `pixels_per_point` or pass logical dimensions consistently):
     - Primary drag (`viewport_response.dragged_by(PointerButton::Primary)`) → `orbit.orbit(-dx * ORBIT_SENSITIVITY_RAD_PER_PX, dy * ORBIT_SENSITIVITY_RAD_PER_PX)` (with `ORBIT_SENSITIVITY_RAD_PER_PX = 0.005` rad/px; dragging right orbits camera clockwise around target, dragging down pitches camera up to look further down).
     - Middle/Secondary drag → `orbit.pan(dx, dy, fov_y, viewport_height)`.
   - Route zoom using `egui_ctx.input(|i| i.smooth_scroll_delta.y)` only when `viewport_response.hovered()`.
   - Route `W/A/S/D/Q/E` to `FlyController` only when `!egui_ctx.wants_keyboard_input()`.
3. **Viewport-Local Dual Picking**:
   - Convert pointer position `(pointer_pos.x - viewport_rect.min.x, pointer_pos.y - viewport_rect.min.y) * pixels_per_point` (clamped to target bounds) directly into `engine.pick_pixel_sync_for_target(&target, px, py, cam_key, elapsed_secs)` (or `engine.pick_pixel_sync(...)` in Mode B) or `engine.raycast(...)` for accurate selection inside any dock layout.

---

## 5. `Mojing Studio` Desktop Workspace Blueprint

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ [File: Open .glb / .hdr / Export PNG]  [Mode: Orbit | Fly]  [FPS · GPU] │
├──────────────────┬───────────────────────────────────┬──────────────────┤
│ Scene Hierarchy  │                                   │ Inspector        │
│                  │                                   │                  │
│ ▾ Root Scene     │         Live Mojing 3D            │ Transform        │
│   ▸ Hero Mesh    │      Reverse-Z PBR Viewport       │  Pos [0, 0, 0]   │
│   ▸ Floor        │    (Zero-Copy OffscreenTarget)    │  Rot [0, 0, 0]   │
│   ▸ Key Sun      │                                   │  Scl [1, 1, 1]   │
│   ▸ HDR Skybox   │                                   │                  │
│                  │   [Overlay: 60 FPS · 14 draws]    │ PBR Material     │
│                  │                                   │  Base Color [■]  │
│                  │                                   │  Metallic  ━━●─  │
│                  │                                   │  Roughness ━●──  │
│                  │                                   │  Emissive  ●───  │
│                  │                                   │                  │
│                  │                                   │ HDR & Post-FX    │
│                  │                                   │  MSAA: 4x        │
│                  │                                   │  Tonemap: ACES   │
│                  │                                   │  Bloom: ━━●───   │
├──────────────────┴───────────────────────────────────┴──────────────────┤
│ Console / Shader Diagnostics (WGSL live reload errors & export logs)    │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 6. Phased Delivery Roadmap

### Phase 1 (`v0.1.2` — Reference Example inside `mojing-native`)
- **Location**: `crates/mojing-native/examples/egui_inspector.rs` (`egui = "0.37"` and `egui-winit = "0.37"` strictly in `[dev-dependencies]`; compatible with `winit 0.30.13`; zero `egui-wgpu` / `eframe` dependency).
- **Scope**:
  - Self-contained ~250-line `EguiWgpuBridge` rendering `egui` on `wgpu 31`.
  - Zero-copy `OffscreenTarget` embedded inside `egui::CentralPanel` with resize hysteresis, `generation()` texture rebind, and `camera.set_aspect(...)` sync.
  - Right Inspector panel: live PBR material editing (`metallic`, `roughness`, `base_color`), directional shadow toggle, 4×/1× MSAA, `ACES`/`AgX`/`None` tone mapping, Exposure & Bloom intensity sliders.
  - Built-in `OrbitController` driven by `viewport_response.drag_delta()` + `egui` scroll + one-click `1280×720` PNG export using `mojing-native`'s aligned RGBA8 readback helper.
- **Purpose**: Validates `specs/001` (`OffscreenTarget` + `OrbitController` + `WindowApp::on_window_event` / `render_overlay`) end-to-end on `wgpu 31` and gives Rust users a copy-paste template.

### Phase 2 (`v0.2.0` — Standalone `Mojing Studio` Tool)
- **Location**: Dedicated binary crate (`apps/mojing-studio` or independent repo `mojing-org/mojing-studio`, consuming published `mojing` from crates.io).
- **Scope**:
  - Dockable multi-viewport workspace via `egui_dock` (Perspective + Orthographic split views, each backed by its own `OffscreenTarget`).
  - Drag-and-drop `.glb` / `.hdr` / `.ply` / `.splat` asset loading.
  - Click-to-select via Mojing Dual-Track Picking (`pick_pixel_sync_for_target` + `raycast`), highlighting selected node in Scene Hierarchy + Inspector.
  - Live WGSL shader editor tab with non-destructive `SHADER_COMPILATION_ERROR` diagnostics.
  - Compute Particle / 3D Gaussian Splatting / Point Cloud inspector panels (powered by `specs/002` & `specs/003`).

### Phase 3 (`v0.3.0+` — Production Asset & CAD Workbench)
- glTF 2.0 Animation timeline scrubber (`AnimationMixer` play/pause/crossfade).
- Multi-plane CAD section clipping gizmos, wireframe overlay toggle, and GPU frame-time profiler graph.

---

## 7. Consumer vs. Tooling GUI Positioning (`mojing-org` Ecosystem)

| Product Type | Recommended Stack | Rationale |
| :--- | :--- | :--- |
| **3D Editor, CAD/BIM Viewer, CV/Robotics Workbench, 3DGS Studio** | **Mojing (Rust) + `egui` (Route A bridge)** | Single native binary, instant startup, zero-copy `wgpu 31`, zero `egui-wgpu` lag, direct access to local filesystem & 100k+ GPU buffers. |
| **Consumer SaaS Desktop App / Rich Web UI** | **Tauri + `gpujs` (WebGPU/WASM)** | Full HTML/CSS/React/Vue UI polish & native CJK IME support while still powered by `mojing-core` underneath. |
