---
title: Mojing + gpujs Dual-Target Ecosystem
description: Understand how Mojing (Rust/Native) and gpujs (WebGPU/WASM + TypeScript) share the exact same mojing-core rendering engine for pixel-identical native and browser 3D graphics.
---

# Mojing + gpujs Dual-Target Ecosystem

Most 3D stacks force a painful choice: build a native C++/Rust renderer for desktop performance, or rewrite everything in JavaScript for browser reach. The **`mojing-org` ecosystem** eliminates that split by compiling **one pure-Rust rendering core (`mojing-core`)** to both Native GPUs and WebAssembly.

## Dual-Target Architecture

```
                ┌──────────────────────────────────────┐
                │   mojing-core (Pure Rust + wgpu)     │
                │   Reverse-Z PBR · Compute IBL        │
                │   100k GPU Culling · SAH BVH · WGSL  │
                └──────────┬────────────────┬──────────┘
                           │                │
         Native Rust Crate │                │ wasm32-unknown-unknown
                           ▼                ▼
        ┌─────────────────────────┐  ┌─────────────────────────────┐
        │ Mojing (mojing.gpujs.org)│  │ gpujs (gpujs.org)           │
        │ • crates.io: mojing     │  │ • npm: @gpujs-org/core      │
        │ • Metal / Vulkan / DX12 │  │ • 328 KB Brotli WASM Core   │
        │ • HeadlessRenderer + CI │  │ • Zero-Dep TypeScript SDK   │
        │ • winit / Desktop Apps  │  │ • 24 KB Lazy WebGL2 Fallback│
        └─────────────────────────┘  └─────────────────────────────┘
```

## When to Choose Mojing vs. gpujs

| Scenario | Recommended Project | Why |
| :--- | :--- | :--- |
| Native macOS / Windows / Linux desktop 3D apps | **Mojing (`mojing`)** | Direct Metal / Vulkan / DX12 execution, zero browser overhead |
| Headless server rendering, CI visual regression, synthetic data | **Mojing (`mojing` + `native`)** | Deterministic `HeadlessRenderer` with RGBA8 PNG export |
| Browser WebGPU apps, SaaS 3D viewers, React/Vue/Vite projects | **[`gpujs`](https://gpujs.org/)** | Familiar TypeScript API, automatic WebGPU + lazy 24 KB WebGL2 fallback |
| Hybrid Desktop + Web digital twin or CAD platform | **Both (`Mojing` + `gpujs`)** | 100% shared PBR shaders, coordinate system, glTF 2.0 loader, and lighting math |

## Explore the Ecosystem

- **Mojing Homepage:** <a href="/" target="_self">Mojing Home</a>
- **Mojing Rust API Reference:** [docs.rs/mojing](https://docs.rs/mojing)
- **Mojing on crates.io:** [crates.io/crates/mojing](https://crates.io/crates/mojing)
- **gpujs Web SDK & Playground:** [gpujs.org](https://gpujs.org/) · [Live Playground](https://gpujs.org/playground/)
- **Created by:** <a href="https://liyang.me" target="_blank">Leon Li</a> · Dual-licensed under MIT OR Apache-2.0
