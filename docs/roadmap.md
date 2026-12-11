# Mojing (`《墨经》`) Roadmap & Feature Planning

> **Repository**: `https://github.com/mojing-org/mojing`  
> **Current Baseline**: `v0.1.0` (published on `crates.io`: `mojing`, `mojing-core`, `mojing-native`)  
> **Governance**: Strict SDD (`specs/constitution.md` → `spec.md` → `plan.md` → `tasks.md`) + TDD (Red → Green → Refactor) + Native Golden Image Visual Regression

---

## 1. Strategic Positioning

`Mojing` (`《墨经》`) is an independent, modern **GPU-Driven 3D Rendering Engine** written in pure Rust on top of `wgpu`, targeting:

- **Native Desktop & Embedded GUI Apps** (macOS Metal, Windows DX12/Vulkan, Linux Vulkan, `winit`, `egui` / `iced` / `GPUI` viewport embedding)
- **Headless / Server-Side Rendering & Visual Regression** (deterministic offscreen rendering, batch image synthesis, robotics/CV visualization)
- **Cross-Platform / WebGPU Downstream Hosts** (clean `wasm32-unknown-unknown` compilation consumed by downstream SDKs such as `mojing-org/gpujs`, Python/C++ bindings, etc.)

### Architectural Guardrails

1. **Strict Cargo Feature Gating**:
   - `mojing-core` default features remain minimal and platform-agnostic (zero `winit`, zero `wasm-bindgen`, zero WebGL2).
   - Heavy or domain-specific capabilities (`window`, `splat`, `point-cloud`, `animation`, `ktx2`) MUST be opt-in Cargo features or dedicated workspace crates so default `wasm32` downstream builds remain strictly `< 500 KB` gzip.
2. **Dual-Layer API Ergonomics**:
   - Maintain the 4-byte-aligned serializable **Binary Command Buffer** protocol for cross-language / WASM / worker hosts.
   - Provide idiomatic, strongly-typed **Rust Builder & Handle APIs** for native Rust developers (no manual `client_id` boilerplate).
3. **Independent Spec & Quality Gates**:
   - Maintain an independent SDD sequence under `mojing/specs/` (`001`, `002`, ...).
   - Every visual or compute milestone requires full unit tests, compile-time WGSL/struct layout assertions, `wasm32-unknown-unknown` compilation checks, zero-warning `cargo doc`, and `mojing-native` Golden Image pixel baselines.

---

## 2. Current Baseline (`v0.1.0` — Shipped)

- **Workspace Crates**:
  - `mojing`: Unified top-level facade crate (`default = []`, optional `features = ["native"]`).
  - `mojing-core`: Right-Handed Y-up + Reverse-Z (`[1, 0]` `Depth32Float`), flat depth-sorted `SlotMap` scene graph, 48B `VertexPbr` Mega-Buffer, 6 built-in primitives, Cook-Torrance GGX PBR, 4 Directional + 64 Point/Spot lights, GPU Compute HDR IBL, static `.glb` & `.hdr` loaders, `InstancedPool` (48B TRS / 64B Mat4) + Compute frustum culling + `draw_indexed_indirect`, 5-Pass HDR Render Graph (texel-snapped Reverse-Z PCF soft shadows, 4× MSAA, 6-level Karis Bloom, ACES/AgX tone mapping), dual-track picking (8-bin SAH CPU BVH + O(1) `Rgba32Uint` GPU ID-Buffer), dual-mode `CustomShaderMaterial` (Raw WGSL & PBR Hook with displaced shadows), compile-time WGSL minifier.
  - `mojing-native`: Pure offscreen library exposing `HeadlessRenderer` and Golden Image testing helpers (7 committed baselines), with interactive `winit` demo isolated in `examples/desktop_demo.rs` (`winit` as `dev-dependency`).

---

## 3. Four-Stage Feature & Task Plan

### Stage 1 (`v0.1.x` → `v0.1.2`): Rust Native DX & Embeddability Polish

**Goal**: Make `cargo add mojing` immediately ergonomic for Rust desktop, headless, and GUI-embedded applications (20 lines to a full PBR/glTF or 100k-instance window), closing the biggest gap of the standalone Rust release.

#### `specs/001-rust-ergonomics-and-native-host`
- **Idiomatic Rust Scene & Builder API (`mojing-core`)**:
  - High-level Rust scene helpers that hide internal `client_id` plumbing (`Scene::spawn_mesh`, `PbrMaterialBuilder`, `LightBuilder`, ergonomic transform/camera helpers).
  - Platform-agnostic pure-Rust **`OrbitController`** and **`FlyController`** (consuming abstract pointer/scroll/key deltas; works across `winit`, GUI panels, and deterministic headless animations).
  - Explicit **offscreen `RenderTarget` & Multi-Viewport / Scissor** support: render into caller-supplied or engine-managed `wgpu::Texture` targets for picture-in-picture, planar reflections, or embedding inside `egui` / `iced` / `GPUI`.
- **Optional Native Window Host (`mojing-native`, feature `window`)**:
  - Introduce opt-in `window` feature (default off, keeping `mojing-native` headless-lightweight) providing `SurfaceHost` / `WindowApp` (automatic `winit` event loop, DPI resize, swapchain `Outdated`/`Lost` recovery, frame telemetry).
  - Reduce `examples/desktop_demo.rs` boilerplate from ~270 lines to a crisp ~30-line showcase.
- **Rust Examples Gallery & `docs.rs` Guide**:
  - Ship 5 runnable native examples: `pbr_gltf_viewer`, `instancing_100k`, `dual_picking`, `custom_wgsl`, and `headless_batch_render`.
  - Expand crate-level Rustdoc tutorials and ensure `cargo test --doc` passes 100%.

---

### Stage 2 (`v0.2.0`): First-Class Compute Ecosystem, 3DGS & Million-Scale Point Clouds

**Goal**: Establish `Mojing`'s core technological moat in modern GPU compute, visual computing, and real-time large-scale particle/radiance rendering.

#### `specs/002-compute-api-and-extensible-graph` *(Core Foundation)*
- **First-Class Compute Primitives (`mojing-core`)**:
  - Public `StorageBuffer` (typed/raw creation, `read` / `read_write` / `indirect` usage flags, partial uploads, async readback).
  - Public `ComputeShader` (integrated with WGSL `#import`/`#ifdef` preprocessor and non-destructive `push_error_scope` compilation diagnostics) and `ComputePass` (`dispatch_workgroups` & `dispatch_workgroups_indirect`).
- **Zero-Copy Compute ↔ Render Interop**:
  - Allow user compute shaders to directly read/write **`InstancedPool` transform/color storage buffers** and **dynamic geometry vertex/index buffers** with zero CPU readback and zero per-frame bus upload.
- **Extensible `RenderGraph`**:
  - Expose declarative hooks to insert custom `ComputeNode` passes (pre-render simulation) and custom `PostProcessNode` passes (pre- or post-tonemap with automatic `Rgba16Float` ping-pong targets).
- **Binary Command Protocol Extension**:
  - Versioned command opcodes for compute buffers/passes so downstream hosts (`gpujs` v0.2) can expose the same capabilities seamlessly.
- **Acceptance**:
  - 500k–1M pure-GPU particle/flow-field/Boids native example running at 60 FPS + Golden Image regression test.

#### `specs/003-3dgs-and-point-cloud` *(Opt-in Features: `point-cloud`, `splat`)*
- **Million-Scale 3D Point Cloud Renderer (`point-cloud` feature)**:
  - Compact GPU point storage (position, color/intensity, optional normal/classification), screen-space pixel sizing & world-space oriented splat discs, GPU frustum culling, and `Rgba32Uint` ID-Buffer point/box picking integration.
  - Zero-dependency binary `.ply` parser.
- **Native 3D Gaussian Splatting (`splat` feature)**:
  - Full GPU pipeline built on `Spec 002`: `.ply` / `.splat` ingestion → Compute 3D covariance projection, spherical harmonics (SH) color evaluation & frustum culling → **WGSL Compute GPU Radix Sort** (back-to-front depth sort) → instanced alpha-blended quad rasterization.
  - Reverse-Z depth integration so 3DGS scenes composite cleanly with standard PBR meshes.
- **Acceptance**:
  - 1M point cloud & 500k–1M Gaussian splats at 60 FPS on Apple Silicon + deterministic Golden Image baselines.

---

### Stage 3 (`v0.3.0`): Production Asset Pipeline, Large-Scene Shadows & Occlusion

**Goal**: Close high-frequency production requirements for games, robotics/digital twins, and large dynamic scenes.

#### `specs/004-gltf-animation-and-ktx2` *(Opt-in Features: `animation`, `ktx2`)*
- **glTF 2.0 GPU Skinning & Keyframe Animation (`animation` feature)**:
  - Parse glTF `skins` (`inverseBindMatrices`, joint hierarchy) and `animations` (TRS & morph weight channels with `Linear` / `Step` / `CubicSpline` interpolation).
  - `AnimationClip` & `AnimationMixer` (playback control, looping, multi-clip crossfade blending).
  - GPU Skinning via joint matrix `StorageBuffer` consistently applied across Main PBR Pass, Shadow Depth Pass, and GPU Picking Pass.
- **KTX2 / Basis Universal GPU Compressed Textures (`ktx2` feature)**:
  - Adapter-aware transcoding/upload (`BC7` / `ASTC` / `ETC2`) reducing VRAM footprint by 4×–6×.

#### `specs/005-csm-hiz-and-ao`
- **Cascaded Shadow Maps (CSM, 3–4 Reverse-Z Cascades)**:
  - Practical Split Scheme (PSSM) frustum partitioning, per-cascade texel snapping, and smooth cascade blending for large outdoor/urban/CAD worlds; optional spot-light shadows.
- **Hi-Z Depth Pyramid Occlusion Culling**:
  - Generate a Min-Z mip pyramid from previous-frame Reverse-Z depth and integrate GPU occlusion culling into `cull_instances.wgsl` after frustum culling.
- **Screen-Space Ambient Occlusion (GTAO / SSAO)**:
  - Optional `RenderGraph` pass enhancing contact shadows and fine geometric depth.

---

### Stage 4 (`v0.4.0+`): CAD / Digital Twin Depth & Shader Graph Ecosystem

**Goal**: Expand into industrial visualization, BIM/CAD, and declarative material authoring.

#### `specs/006-cad-and-digital-twin`
- Real-time multi-plane section clipping (with cap/highlight options), crisp edge/wireframe overlay pass, and hierarchical LOD / Meshlet clustering foundation.

#### `specs/007-shader-graph-crate` *(Optional Workspace Crate: `mojing-shader-graph`)*
- Strongly-typed Rust declarative material/shader node IR compiling to modular WGSL (with extensible backend hooks for GLSL ES 3.00 to optionally serve downstream WebGL2 compatibility layers).

---

## 4. Recommended Execution Priority

| Priority | Stage / Target Release | Spec | Rationale |
| :---: | :--- | :--- | :--- |
| **P0** | Stage 1 (`v0.1.2`) | `001-rust-ergonomics-and-native-host` | Immediately elevates standalone Rust DX (`cargo add mojing`), adds `RenderTarget` embedding & 5 runnable examples with low risk. |
| **P1** | Stage 2 (`v0.2.0`) | `002-compute-api-and-extensible-graph` | Unlocks first-class WebGPU/wgpu compute value (1M GPU particles) and serves as the mandatory foundation for 3DGS, Hi-Z, and `gpujs v0.2`. |
| **P2** | Stage 2 / 3 | `003-3dgs-and-point-cloud` **or** `004-gltf-animation-and-ktx2` | Choose `003` first for AI/CV/community breakout momentum, or `004` first for general 3D/character/asset production workflows. |
| **P3** | Stage 3 (`v0.3.0`) | `005-csm-hiz-and-ao` | Large-scene visual fidelity & dense-scene occlusion performance. |
| **P4** | Stage 4 (`v0.4.0+`) | `006-cad-and-digital-twin` + `007-shader-graph` | Industrial CAD depth and declarative node-material compiler ecosystem. |

---

## 5. Release & Cross-Repo Coordination Discipline

- `mojing` follows its own independent SemVer (`0.1.0` → `0.1.2` → `0.2.0` → `0.3.0`) and publishes to `crates.io` in strict dependency order: `mojing-core` → `mojing-native` → `mojing`.
- Downstream consumers (such as `mojing-org/gpujs`) depend **strictly on published `crates.io` versions** of `mojing` (zero relative path dependencies).
- Every release verifies all 4 Constitutional Gates before tagging:
  1. `cargo test --workspace` (100% unit tests + all Native Golden Image baselines)
  2. `cargo check -p mojing --target wasm32-unknown-unknown` & `cargo check -p mojing --all-features`
  3. `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`
  4. `cargo package --list` & `cargo publish --dry-run`
