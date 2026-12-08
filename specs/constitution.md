# Mojing (`《墨经》`) Project Constitution

> **Status**: Active (v1.0 — Standalone Rust 3D Engine Core)
> **Author**: Leon (`mojing-org`)
> **Authority**: Highest engineering law in this repository. Every `spec.md`, `plan.md`, `tasks.md`, and code change MUST comply with this document.

---

## 1. Core Principles (Non-Negotiable)
1. **Spec Before Code**: No implementation code may be written until the corresponding feature `spec.md` (zero unresolved clarifications), `plan.md`, and `tasks.md` are explicitly approved.
2. **GPU-Driven First**: Favor GPU compute shaders, storage buffers, and indirect draws over CPU per-object loops. Never introduce CPU-bound architectures that prevent scaling to 100,000+ dynamic instances.
3. **Pure Platform-Agnostic Core**: `mojing-core` and default `mojing` (`default = []`) MUST remain 100% pure Rust + `wgpu` with zero OS windowing (`winit`), zero JS/WASM bindings (`wasm-bindgen`), and zero WebGL2 dependencies—compiling cleanly on native Metal/Vulkan/DX12 and `wasm32-unknown-unknown`.
4. **Dual-Target Parity**: Rendering output from `mojing-core` must stay visually consistent across native GPUs (`mojing-native`) and downstream WebGPU/WASM hosts (such as `mojing-org/gpujs`).
5. **Strict Test-Driven Development (TDD)**: Every feature and atomic task MUST follow **Red -> Green -> Refactor**. Write ALL unit tests, edge-case tests, compile-time layout assertions, and Golden Image test harnesses for a task BEFORE writing implementation code. A task is strictly incomplete until 100% of its test cases pass.

---

## 2. Locked Technology Stack & Conventions
- **Core Language**: Rust Edition 2024 (Workspace `resolver = "2"`, MSRV `1.85`), dual-licensed `MIT OR Apache-2.0` (Copyright Leon).
- **Workspace Crates**:
  - `mojing`: Unified top-level facade crate (`default = []`; optional `native` feature enables `mojing-native`).
  - `mojing-core`: Platform-agnostic GPU-driven 3D rendering core (`wgpu`, `glam`, `bytemuck`, `slotmap`, `gltf`, `image`, compile-time WGSL minifier).
  - `mojing-native`: Pure library crate exposing `HeadlessRenderer` and Golden Image visual regression utilities; interactive `winit` demos live in `examples/` with `winit` restricted to `[dev-dependencies]`.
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
2. **Rust Unit & Integration Tests**: `cargo test --workspace` must pass 100% (including all 7 Native Headless Golden Image visual regression tests against committed baselines under `crates/mojing-native/tests/golden/`).
3. **Cross-Target Compilation Gate**: `cargo check -p mojing --target wasm32-unknown-unknown`, `cargo check -p mojing --features native`, and `cargo check -p mojing-native --example desktop_demo` must always pass.
4. **Documentation & Packaging Gate**: `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` and `cargo package --list` must pass with zero warnings.

---

## 5. Forbidden Anti-Patterns
- **Banned**: `Rc<RefCell<T>>` or `Arc<Mutex<T>>` tree pointers for scene graph traversal.
- **Banned**: Unverified manual padding for WGSL `vec3<f32>` uniform/storage fields (MUST use 16-byte aligned `[f32; 4]` with compile-time `size_of`/`offset_of` assertions).
- **Banned**: OpenGL `[-1, 1]` NDC projection matrices inside `mojing-core`.
- **Banned**: Pulling OS windowing (`winit`) or JS/WASM crates (`wasm-bindgen`, `web-sys`) into `mojing-core` or default `mojing` dependencies.
- **Banned**: Writing implementation code before authoring tests, or marking tasks complete with failing/skipped tests.

---

## 6. Amendment Protocol
Any change that contradicts this Constitution must be proposed explicitly, approved by the project owner, recorded in `specs/constitution.md`, and propagated to affected feature plans before implementation.
