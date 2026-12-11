---
title: Crates, SlotMap & Mega-Buffer
description: Explore Mojing's 3-crate Rust workspace architecture, flat SlotMap scene graph, 48-byte VertexPbr Mega-Buffer, and PipelineKey caching.
---

# Crates, SlotMap & Mega-Buffer

Mojing is engineered around a simple rule: **keep the rendering core 100% platform-agnostic, data-oriented, and free of unwanted runtime dependencies.**

## Three-Crate Workspace Architecture

```
┌───────────────────────────────────────────────────────────┐
│  mojing (Facade Crate · default = [])                     │
│  Re-exports mojing-core; opt-in `features = ["native"]`   │
└───────────────────┬──────────────────────────┬────────────┘
                    │                          │
                    ▼                          ▼
┌───────────────────────────────┐  ┌────────────────────────┐
│  mojing-core (Native + wasm32)│  │ mojing-native (Desktop)│
│  • SlotMap Scene Graph        │  │ • HeadlessRenderer     │
│  • 48B VertexPbr Mega-Buffer  │  │ • 256B-aligned RGBA8   │
│  • 5-Pass HDR Render Graph    │  │ • Golden Image Harness │
│  • PBR / IBL / glTF 2.0       │  │ • examples/ (winit)    │
│  • SAH BVH + GPU ID Picking   │  └────────────────────────┘
│  • Compile-time WGSL Minifier │
└───────────────────────────────┘
```

- **`mojing`** — The unified facade crate on crates.io. With `default = []`, it pulls **zero windowing crates** (`winit` is strictly confined to `mojing-native/examples/`).
- **`mojing-core`** — Pure Rust + `wgpu` rendering core. Compiles identically for Metal, Vulkan, DirectX 12, and `wasm32-unknown-unknown` (powering `gpujs`).
- **`mojing-native`** — Native offscreen host providing `HeadlessRenderer`, automatic 256-byte row-aligned GPU texture readback, PNG export, and Golden Image pixel-diff regression tests.

## Why a Flat `SlotMap` Instead of `Rc<RefCell<Node>>`?

Traditional object-oriented scene graphs allocate every node separately on the heap and link them with smart pointers (`Rc<RefCell<Node>>` or `Arc<Mutex<Node>>`). That causes pointer chasing, borrow-checker friction, and CPU cache misses.

Mojing stores all nodes, cameras, lights, geometries, materials, and instanced pools in **dense, generational `SlotMap` arenas**:

- **Zero dangling pointers:** Every handle (`NodeKey`, `GeometryKey`, `MaterialKey`) carries a generation counter. Deleting a resource safely invalidates stale keys without crashes.
- **CPU cache locality:** Iterating active nodes or lights scans contiguous arrays in memory.
- **Clean Rust ownership:** Passing lightweight `Copy` keys (`NodeKey`) eliminates borrow-checker battles across systems.

## Unified 48-Byte `VertexPbr` Mega-Buffer

Switching vertex buffers between draw calls stalls GPU command processors. Mojing packs all static meshes into a **single unified Mega-Buffer** (`GeometryPool`) using a fixed 48-byte `VertexPbr` layout:

| Attribute | Type | Size | Offset |
| :--- | :--- | :--- | :--- |
| `position` | `[f32; 3]` | 12 B | `0` |
| `normal` | `[f32; 3]` | 12 B | `12` |
| `tangent` | `[f32; 4]` | 16 B | `24` |
| `uv` | `[f32; 2]` | 8 B | `40` |
| **Total** | **`VertexPbr`** | **48 B** | — |

Because every mesh shares the exact same vertex format, the GPU binds the Mega-Buffer **once per pass** and draws hundreds of meshes by simply shifting `base_vertex` and `first_index`.

## `PipelineKey` Caching & Compile-Time WGSL Minification

- **Zero redundant pipeline compilations:** Materials with identical render states (cull mode, blend mode, shadow/shader flags) hash to the same `PipelineKey` and reuse a single cached `wgpu::RenderPipeline`.
- **Compile-time WGSL minifier:** During `cargo build`, Mojing's build script strips comments and redundant whitespace from built-in WGSL shaders while preserving exact WGSL semantics — shrinking both native binaries and WebAssembly bundles.

---

## Next Steps

- [5-Pass HDR Render Graph & Shadows](/architecture/render-graph-and-shadows) — Follow a single frame through all five GPU passes.
