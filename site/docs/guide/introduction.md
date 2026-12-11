---
title: Introduction & Positioning
description: Understand what Mojing is, which problems it solves, and how it compares to Bevy, raw wgpu, and Three.js.
---

# Introduction & Positioning

**Mojing** is a focused, modular **GPU-driven 3D rendering engine** written in pure Rust on top of `wgpu`. It is designed for developers who want a production-grade rendering core — PBR, HDR IBL, soft shadows, 100k+ instancing, raycasting, and headless rendering — without adopting an opinionated game framework or fighting raw graphics boilerplate.

## What Makes Mojing Different?

Many Rust graphics projects fall into one of two extremes:

- **Raw `wgpu`:** Maximum control, but you must spend months building scene graphs, Mega-Buffers, PBR shaders, shadow maps, IBL prefiltering, bloom, and BVH raycasting from scratch.
- **Full Game Engines (e.g., Bevy):** Great for building complete games with an ECS app loop, audio, input, and asset servers — but heavy when you only want to embed a clean 3D viewport into a CAD tool, digital twin, CLI renderer, or WebAssembly SDK.

Mojing sits deliberately in the **sweet spot between the two**:

| Capability | Raw `wgpu` | **Mojing** | Full Game Engine (Bevy) | Three.js (JS) |
| :--- | :--- | :--- | :--- | :--- |
| Primary Role | Low-level GPU API | **Embeddable 3D Rendering Core** | Full ECS Game Framework | Browser Scene Library |
| Windowing Required? | Optional | **No (`default = []`)** | Typically yes | Browser DOM |
| Reverse-Z Depth (`[1, 0]`) | DIY | **Built-in default** | Built-in | Optional / legacy |
| GPU Compute Frustum Culling | DIY | **Built-in (`InstancedPool`)** | Partial / plugin | Manual |
| Dual-Track Picking (BVH + GPU ID) | DIY | **Built-in (`< 0.5 ms` + `O(1)`)** | Plugin | CPU Raycaster |
| Deterministic Headless PNG + CI | DIY | **First-class (`mojing-native`)** | Complex | Puppeteer / Headless GL |
| WebAssembly + WebGPU Core | DIY | **100% shared via `gpujs`** | Large WASM bundle | Native JS |

## Ideal Use Cases

1. **Native Rust 3D Applications & Tools** — Embed `mojing-core` into desktop CAD viewers, robotics visualizers, simulation tools, or `winit` / GUI apps.
2. **Headless Server & CI Rendering** — Use `mojing-native::HeadlessRenderer` to generate deterministic PNGs, synthetic training datasets, or pixel-level visual regression tests in CI without a window system.
3. **High-Density Visualization (100k+ Objects)** — Leverage `InstancedPool` with 48-byte TRS transforms, GPU compute frustum culling, and `draw_indexed_indirect`.
4. **Cross-Platform Native + Web Products** — Write your rendering core once in Rust (`mojing`) and deliver the exact same shaders and visual output in browsers through [`gpujs`](https://gpujs.org/).

## Key Technical Guarantees

- **Zero windowing baggage in the core:** `mojing-core` compiles identically for native GPUs (Metal, Vulkan, DirectX 12) and `wasm32-unknown-unknown`.
- **Single-precision stability at scale:** Right-Handed Y-up coordinates with Reverse-Z `Depth32Float` eliminate Z-fighting from `0.05` meters to `50,000+` meters.
- **Predictable memory & zero-allocation hot loops:** Flat `SlotMap` storage, a unified 48-byte `VertexPbr` Mega-Buffer, and cached `RenderPipeline` keys keep frame times flat.

---

## Next Steps

- [5-Minute Quick Start](/guide/quick-start) — Add `mojing` to your Cargo project and render your first frame.
- [3D Math, Coordinates & Transforms](/fundamentals/3d-math-and-transforms) — New to 3D graphics? Start from the fundamentals.
