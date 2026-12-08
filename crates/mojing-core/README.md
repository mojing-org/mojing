# mojing-core

[![Crates.io](https://img.shields.io/crates/v/mojing-core.svg)](https://crates.io/crates/mojing-core)
[![Docs.rs](https://docs.rs/mojing-core/badge.svg)](https://docs.rs/mojing-core)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://github.com/mojing-org/mojing)

Platform-agnostic GPU-driven 3D rendering core for [**Mojing (`《墨经》`)**](https://github.com/mojing-org/mojing), built in pure Rust on top of `wgpu`.

> Most users should depend on the unified top-level facade crate [`mojing`](https://crates.io/crates/mojing), which re-exports `mojing-core` directly.

## What's Inside `mojing-core`

- **Coordinates & Depth**: Right-Handed Y-up world space + Reverse-Z (`[1, 0]` `Depth32Float`, `GreaterEqual`, `clear = 0.0`).
- **Scene Graph & Resources**: Generational `SlotMap` handles, flat topologically sorted transforms, Mega-Buffer geometry, and 4-byte-aligned binary Command Buffer decoding.
- **Physically Based Rendering & HDR IBL**: Cook-Torrance GGX/Smith/Fresnel BRDF, GPU Compute equirectangular-to-cubemap, diffuse irradiance, GGX specular prefilter, and BRDF LUT generation.
- **GPU-Driven Instancing**: 48-byte compact TRS transforms, 6-plane Compute frustum culling, atomic compaction, and `draw_indexed_indirect`.
- **Declarative 5-Pass HDR Render Graph**: Texel-snapped Reverse-Z PCF soft shadows, `4×`/`1×` MSAA `Rgba16Float`, 6-level Karis Average Mipmap Bloom, and ACES / AgX tone mapping.
- **Dual-Track Picking & Custom WGSL**: Lazy flat 32-byte 8-bin SAH BVH raycasting (`< 0.5 ms` on 50k tris), `Rgba32Uint` depth-bit-packed GPU ID-Buffer picking, and Raw + PBR-Hook custom WGSL compilation with `push_error_scope` isolation.
- **Zero OS / JS Dependencies**: Compiles cleanly for both native GPUs (Metal, Vulkan, DX12) and `wasm32-unknown-unknown` (WebGPU), with compile-time WGSL minification (`build.rs`).

## License

Dual-licensed under `MIT OR Apache-2.0`. Copyright (c) 2026 Leon.
