# Mojing (`《墨经》`) Project Constitution

> **Status**: Active (v1.1 — Amended for Optional Native Window Host)
> **Author**: Leon (`mojing-org`)
> **Authority**: Highest engineering law in this repository. Every `spec.md`, `plan.md`, `tasks.md`, and code change MUST comply with this document.

---

## 1. Core Principles (Non-Negotiable)
1. **Spec Before Code**: No implementation code may be written until the corresponding feature `spec.md` (zero unresolved clarifications), `plan.md`, and `tasks.md` are explicitly approved.
2. **GPU-Driven First**: Favor GPU compute shaders, storage buffers, and indirect draws over CPU per-object loops. Never introduce CPU-bound architectures that prevent scaling to 100,000+ dynamic instances.
3. **Pure Platform-Agnostic Core**: `mojing-core` and default `mojing` (`default = []`) MUST remain 100% pure Rust + `wgpu` with zero OS windowing (`winit`), zero GUI framework (`egui`), zero JS/WASM bindings (`wasm-bindgen`), and zero WebGL2 dependencies—compiling cleanly on native Metal/Vulkan/DX12 and `wasm32-unknown-unknown`.
4. **Dual-Target Parity**: Rendering output from `mojing-core` must stay visually consistent across native GPUs (`mojing-native`) and downstream WebGPU/WASM hosts (such as `mojing-org/gpujs`).
5. **Strict Test-Driven Development (TDD)**: Every feature and atomic task MUST follow **Red -> Green -> Refactor**. Write ALL unit tests, edge-case tests, compile-time layout assertions, and Golden Image test harnesses for a task BEFORE writing implementation code. A task is strictly incomplete until 100% of its test cases pass.

---

## 2. Locked Technology Stack & Conventions
- **Core Language**: Rust Edition 2024 (Workspace `resolver = "2"`, MSRV `1.85`), dual-licensed `MIT OR Apache-2.0` (Copyright Leon).
- **Workspace Crates**:
  - `mojing`: Unified top-level facade crate (`default = []`; optional `native` feature enables `mojing-native`; optional `window` feature implies `native` and enables `mojing-native/window`).
  - `mojing-core`: Platform-agnostic GPU-driven 3D rendering core (`wgpu`, `glam`, `bytemuck`, `slotmap`, `gltf`, `image`, compile-time WGSL minifier). Never depends on `winit`, `egui`, or `std::time::Instant`.
  - `mojing-native`: Native host crate (`default = []`) exposing `HeadlessRenderer`, offscreen RGBA readback, and Golden Image visual regression utilities by default. An opt-in `window` Cargo feature (`window = ["dep:winit"]`, disabled by default) enables `mojing_native::window` (`SurfaceHost`, `WindowApp`, `InputState`, `run_window_app`) for interactive desktop hosts and `examples/`. GUI crates (`egui`, `egui-winit`) are strictly restricted to `[dev-dependencies]` for reference examples and MUST NEVER appear in library `[dependencies]`.
- **Coordinate System & Depth**:
  - World space: **Right-Handed Y-up** (`+X` right, `+Y` up, `-Z` forward), matching glTF 2.0.
  - Depth buffer: **Reverse-Z** (`Depth32Float`, near=`1.0`, far=`0.0`, `CompareFunction::GreaterEqual`, clear=`0.0`).
- **Resource & Scene Architecture**: Generational `SlotMap` handles (`Copy`), flat topologically ordered scene arrays, Mega-Buffer geometry storage, and 4-byte-aligned serializable binary Command Buffer support.
- **Error Model**: Typed `MojingError` / `MojingResult<T>` with stable upper-snake-case machine codes via `MojingError::code()`.

---

## 3. Performance & Quality Budgets
- **Instancing Throughput**: `>= 60 FPS` for 100,000 dynamic PBR instances with GPU Compute frustum culling + `draw_indexed_indirect` on Apple Silicon class GPUs.
- **CPU Raycasting**: Lazy flat 32-byte 8-bin SAH BVH `< 0.5 ms` per ray on 50,000-triangle meshes.
- **GPU Picking**: O(1) `Rgba32Uint` ID-Buffer picking with Reverse-Z world-position reconstruction independent of instance count.
- **WASM Downstream Footprint Awareness**: Keep `mojing-core` dependency feature flags minimal (`image` limited to `png`/`jpeg`/`webp`; `gltf` minimal features; compile-time WGSL minification) so downstream WebGPU WASM builds (`gpujs`) remain strictly `< 500 KB` gzip.

---

## 4. Quality Gates & Testing Mandates
1. **Tests First (Mandatory TDD Gate)**: Author all tests before production code and verify Red before Green.
2. **Rust Unit & Integration Tests**: `cargo test --workspace` and `cargo test --workspace --all-features` must pass 100% (including all 6 committed PNG Golden Image visual regression baselines under `crates/mojing-native/tests/golden/`, the GPU picking integration test `gpu_picking`, and any feature-added Golden tests).
3. **Cross-Target & Dependency Isolation Gate**:
   - `cargo check -p mojing --target wasm32-unknown-unknown`
   - `cargo check -p mojing-core --target wasm32-unknown-unknown`
   - `cargo check -p mojing --features native`
   - `cargo check -p mojing-native --features window --example desktop_demo`
   - `cargo tree -p mojing -e normal --target wasm32-unknown-unknown` MUST NOT contain `winit` or `egui`.
4. **Documentation & Packaging Gate**: `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`, `cargo test --doc --workspace`, and `cargo package --list` must pass with zero warnings.

---

## 5. Forbidden Anti-Patterns
- **Banned**: `Rc<RefCell<T>>` or `Arc<Mutex<T>>` tree pointers for scene graph traversal.
- **Banned**: Unverified manual padding for WGSL `vec3<f32>` uniform/storage fields (MUST use 16-byte aligned `[f32; 4]` with compile-time `size_of`/`offset_of` assertions).
- **Banned**: OpenGL `[-1, 1]` NDC projection matrices inside `mojing-core`.
- **Banned**: Pulling OS windowing (`winit`), GUI crates (`egui`), or JS/WASM crates (`wasm-bindgen`, `web-sys`) into `mojing-core` or default `mojing` (`default = []`) dependencies, or pulling `egui` into `mojing-native` library `[dependencies]`.
- **Banned**: Using `std::time::Instant` inside `mojing-core` (panics on `wasm32-unknown-unknown`).
- **Banned**: Writing implementation code before authoring tests, or marking tasks complete with failing/skipped tests (exception: GPU integration tests in headless environments where `wgpu::Instance::request_adapter` returns `Err`, which must log a warning).

---

## 6. Amendment Protocol
Any change that contradicts this Constitution must be proposed explicitly, approved by the project owner, recorded in `specs/constitution.md`, and propagated to affected feature plans before implementation.

### Amendment Log
- **v1.1 (Stage 1 / `v0.1.2`)**: Amended §2, §4.2, §4.3, and §5 to permit an opt-in `window` Cargo feature (`default = []`, `window = ["dep:winit"]`) in `mojing-native` and `mojing` while keeping `mojing-core` and default `mojing` 100% `winit`-free and `egui`-free; updated §4.2 Golden baseline count to accurately reflect 6 committed PNG baselines + GPU picking test; updated §4.3 cross-target commands and added the `cargo tree` isolation guard.
