<p align="center">
  <img src="./docs/assets/logo.svg" alt="Mojing logo" width="96" height="96" />
</p>

# Mojing (`《墨经》`)

**Modern GPU-Driven 3D Rendering Engine in Rust & `wgpu`**

[![Website](https://img.shields.io/badge/website-mojing.gpujs.org-f59e0b.svg)](https://mojing.gpujs.org/)
[![Crates.io](https://img.shields.io/crates/v/mojing.svg)](https://crates.io/crates/mojing)
[![Docs.rs](https://docs.rs/mojing/badge.svg)](https://docs.rs/mojing)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

[Website](https://mojing.gpujs.org/) · [English](./README.md) · [简体中文](./README.zh-CN.md) · [Web / TypeScript SDK (`gpujs`)](https://gpujs.org/) · [Live Playground](https://gpujs.org/playground/)

---

**Mojing (`《墨经》`)** is a platform-agnostic, GPU-driven 3D rendering engine built from scratch in Rust on top of `wgpu`. It targets **Native GPUs (Metal, Vulkan, DX12)**, **Headless Offscreen Rendering**, and **WebGPU (`wasm32-unknown-unknown`)**—and serves as the Rust rendering core powering [`gpujs`](https://github.com/mojing-org/gpujs) (`@gpujs-org/core`).

## Why *Mojing* (`《墨经》`)?

In the 4th century BCE (Warring States period), the Mohist classic ***Mojing*** (*Mozi*, *Jing Xia* — the "Eight Optical Propositions") recorded humanity's earliest systematic treatise on geometric optics:

| *Mojing* (`《墨经·经下》`, ~400 BCE) | Optical Principle | Modern GPU Realization in `mojing` |
| --- | --- | --- |
| *“景到，在午有端，与景长，说在端”* | Rectilinear light propagation & pinhole camera projection | Right-Handed Y-up cameras & **Reverse-Z** (`[1, 0]` `Depth32Float`) |
| *“景不徙，说在改为” / “景二，说在重”* | Umbra & penumbra shadow geometry | Texel-snapped Reverse-Z **PCF soft shadows** |
| *“鉴位，量一小而易，一大而缶”* | Planar, concave & convex mirror reflection | **Cook-Torrance GGX PBR** & **GPU Compute HDR IBL** |
| Geometric ray & visibility reasoning | Ray intersections & occlusion | Lazy flat 8-bin **SAH BVH** (`< 0.5 ms`) & **GPU Compute frustum culling** |

## Core Capabilities

- **GPU-Driven Instancing**: 48-byte compact TRS transforms, 6-plane Compute Shader frustum culling, atomic stream compaction, and single-call `draw_indexed_indirect` (`100k+` dynamic instances at 60 FPS).
- **Declarative 5-Pass HDR Render Graph**: `ShadowMapPass` → `ComputeCullingPass` → `MainHdrPass` (`Rgba16Float`, dynamic `4×`/`1×` MSAA) → 6-level Karis Average Mipmap `BloomPass` → `ToneMapCompositePass` (`ACES` / `AgX` / `None` with zero double-gamma).
- **Physically Based Materials & HDR IBL**: Metallic-Roughness Cook-Torrance BRDF, 4 GPU Compute shaders for `.hdr` equirectangular-to-cubemap, diffuse irradiance, GGX specular prefilter, and BRDF LUT.
- **Native Asset Decoders**: Built-in Rust glTF 2.0 (`.glb`), Radiance HDR (`.hdr`), and PNG/JPEG/WebP loaders with GPU mipmap generation.
- **Dual-Track Picking**: Synchronous lazy 32-byte flat 8-bin SAH BVH raycasting (`< 0.5 ms` on 50k tris) + O(1) `Rgba32Uint` depth-bit-packed GPU ID-Buffer single-pixel and marquee picking.
- **Dual-Mode Custom WGSL**: Author full Raw WGSL shaders or concise PBR-Hook vertex/fragment overrides with automatic displaced shadow casting and non-destructive `push_error_scope` validation.
- **Zero OS / JS Bloat in Core**: `mojing` (`default = []`) compiles cleanly on both Native and `wasm32-unknown-unknown` with zero `winit` or `wasm-bindgen` dependencies.

## Workspace Crates

| Crate | Purpose | Platforms |
| --- | --- | --- |
| [`mojing`](./crates/mojing) | Unified top-level facade crate (`default = []`, optional `features = ["native"]`, `features = ["window"]`) | Native & `wasm32` |
| [`mojing-core`](./crates/mojing-core) | Platform-agnostic GPU-driven 3D engine core (`Engine`, `MojingError`, PBR, IBL, Render Graph, BVH, WGSL, `OrbitController`, `FlyController`, `OffscreenTarget`) | Native & `wasm32` |
| [`mojing-native`](./crates/mojing-native) | Offscreen headless Metal/Vulkan/DX12 renderer (`HeadlessRenderer`), Golden Image harness, and opt-in `window` host (`WindowApp` / `SurfaceHost`) | Native (Metal / Vulkan / DX12) |

## Quick Start

Add `mojing` to your `Cargo.toml`:

```toml
[dependencies]
# Lightweight default (platform-agnostic core, works on Native and wasm32)
mojing = "0.1.2"

# Optional: enable native offscreen HeadlessRenderer & Golden Image utilities
# mojing = { version = "0.1.2", features = ["native"] }

# Optional: enable interactive native desktop window host (winit + SurfaceHost + WindowApp)
# mojing = { version = "0.1.2", features = ["window"] }
```

### Headless Offscreen Render Example

```rust
use mojing::geometry::GeometryData;
use mojing::native::HeadlessRenderer;
use mojing::resource::{BasicMaterialData, CullMode, MeshAttachment};
use mojing::scene::{CameraRecord, Transform};

fn main() -> mojing::MojingResult<()> {
    let mut renderer = HeadlessRenderer::new(640, 480)?;
    let geo = renderer.engine.create_geometry(GeometryData::box_mesh(1.0, 1.0, 1.0))?;
    let mat = renderer.engine.create_basic_material(BasicMaterialData::default());
    let mesh = renderer.engine.scene.create_node(Transform::IDENTITY);
    renderer.engine.scene.attach_mesh(mesh, MeshAttachment::basic(geo, mat, CullMode::Back))?;

    let mut cam = CameraRecord::perspective(45.0_f32.to_radians(), 640.0 / 480.0, 0.05, 50_000.0);
    cam.transform.translation = glam::Vec3::new(0.0, 1.5, 4.0);
    cam.look_at(glam::Vec3::ZERO, glam::Vec3::Y);
    let cam_key = renderer.engine.scene.create_camera(cam);

    let rgba_pixels = renderer.render_to_rgba8(cam_key)?;
    println!("Rendered {} RGBA bytes on native GPU", rgba_pixels.len());
    Ok(())
}
```

### Run the Interactive Desktop Demos

```bash
# Concise WindowApp + OrbitController desktop showcase
cargo run -p mojing-native --features window --example desktop_demo

# Zero-copy OffscreenTarget + pure egui 0.37 Route A inspector on wgpu 31
cargo run -p mojing-studio
```

## Testing & Quality Gates

Mojing strictly follows **Spec-Driven Development (SDD)** (`specs/constitution.md`) and **Test-Driven Development (TDD)**:

```bash
# Run all unit tests + 7 Native Headless Golden Image visual regression tests
cargo test --workspace

# Verify wasm32 compatibility (zero OS windowing leakage)
cargo check -p mojing --target wasm32-unknown-unknown

# Verify zero Rustdoc warnings
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

## Ecosystem

- **Web / TypeScript SDK**: [`mojing-org/gpujs`](https://github.com/mojing-org/gpujs) (`npm install @gpujs-org/core`) — Zero-dependency TypeScript WebGPU 3D SDK powered by `mojing` via WASM, plus an isolated lazy WebGL2 mobile fallback, interactive Playground, and full bilingual documentation at [gpujs.org](https://gpujs.org/).

## License

Dual-licensed under either of:

- MIT License ([LICENSE-MIT](./LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](./LICENSE-APACHE))

Copyright (c) 2026 Leon.
