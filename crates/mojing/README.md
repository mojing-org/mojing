# mojing (`《墨经》`)

[![Crates.io](https://img.shields.io/crates/v/mojing.svg)](https://crates.io/crates/mojing)
[![Docs.rs](https://docs.rs/mojing/badge.svg)](https://docs.rs/mojing)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://github.com/mojing-org/mojing)

**Mojing (`《墨经》`)** is a modern, GPU-driven 3D rendering engine written in Rust on top of `wgpu`, built for native desktop GPUs (Metal, Vulkan, DX12), headless offscreen rendering, and WebGPU (`wasm32-unknown-unknown`).

It is the unified top-level facade crate for the `mojing` workspace and the Rust rendering core powering [`gpujs`](https://github.com/mojing-org/gpujs) (`@gpujs-org/core`).

## Why *Mojing* (`《墨经》`)?

In the 4th century BCE, the Mohist classic ***Mojing*** (*Mozi*, *Jing Xia*) recorded humanity's earliest systematic treatise on geometric optics—describing rectilinear light propagation, pinhole projection, umbra and penumbra shadows, and planar/curved mirror reflection.

More than two millennia later, `mojing` brings those exact optical principles onto modern programmable GPUs:

- **Pinhole projection & depth precision** → Right-Handed Y-up coordinates & Reverse-Z (`[1, 0]` `Depth32Float`, zero distant Z-fighting across `0.05..50,000`)
- **Umbra & penumbra shadows** → Texel-snapped Reverse-Z directional PCF soft shadows
- **Mirror & surface reflectance** → Cook-Torrance GGX Metallic-Roughness PBR + GPU Compute HDR IBL
- **Geometric ray reasoning** → Lazy 32-byte flat 8-bin SAH BVH raycasting (`< 0.5 ms` on 50k tris) & GPU compute frustum culling (`100k+` instances in 1 `draw_indexed_indirect` call)

## Installation

Add `mojing` to your `Cargo.toml`:

```toml
# Lightweight default (platform-agnostic core, works on Native and wasm32)
[dependencies]
mojing = "0.1.2"

# With native Metal/Vulkan/DX12 headless renderer & Golden Image testing helpers
# mojing = { version = "0.1.2", features = ["native"] }

# With optional native winit WindowApp host (implies native)
# mojing = { version = "0.1.2", features = ["window"] }
```

## Highlights

- **GPU-Driven Instancing**: Compact 48-byte TRS instance buffers, 6-plane Compute Shader frustum culling, atomic stream compaction, and `draw_indexed_indirect`.
- **5-Pass Declarative HDR Render Graph**: `ShadowMapPass` → `ComputeCullingPass` → `MainHdrPass` (`Rgba16Float`, dynamic `4×`/`1×` MSAA) → 6-level Karis Mipmap `BloomPass` → `ToneMapCompositePass` (ACES Filmic / AgX / Linear with zero double-gamma).
- **Native Asset Pipeline**: Built-in glTF 2.0 (`.glb`), Radiance HDR (`.hdr`), and PNG/JPEG/WebP decoding with GPU mipmap generation.
- **Dual-Track Picking**: Synchronous CPU SAH BVH raycasting + O(1) `Rgba32Uint` GPU ID-Buffer single-pixel & marquee picking.
- **Dual-Mode Custom WGSL**: Full Raw WGSL or concise PBR-Hook vertex/fragment overrides with automatic displaced shadow casting and non-destructive validation error scopes.

## Crate Architecture

- **`mojing`** (this crate): Unified top-level facade re-exporting `mojing-core` (and optionally `mojing-native` via `features = ["native"]`).
- **`mojing-core`**: Platform-agnostic Rust + `wgpu` rendering engine core (`MojingError`, scene graph, PBR, IBL, Render Graph, BVH, picking, WGSL pipeline).
- **`mojing-native`**: Offscreen headless Metal/Vulkan/DX12 renderer (`HeadlessRenderer`) and Golden Image visual regression utilities.

## License

Dual-licensed under either of:

- MIT License ([LICENSE-MIT](https://github.com/mojing-org/mojing/blob/main/LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](https://github.com/mojing-org/mojing/blob/main/LICENSE-APACHE))

Copyright (c) 2026 Leon.
