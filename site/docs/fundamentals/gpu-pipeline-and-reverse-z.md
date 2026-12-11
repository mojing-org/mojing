---
title: GPU Pipeline & Reverse-Z Depth
description: Understand how modern GPUs rasterize 3D triangles through vertex and fragment shaders, and why Reverse-Z floating-point depth eliminates Z-fighting across huge scenes.
---

# GPU Pipeline & Reverse-Z Depth

A CPU excels at running a few complex tasks sequentially. A **GPU** is a massively parallel math factory built to execute millions of tiny, identical programs — called **shaders** — at the same time.

## How a Triangle Becomes Pixels

When Mojing submits a mesh to `wgpu`, the GPU runs it through a fixed sequence of stages called the **Graphics Pipeline**:

```
Vertex Buffer (48B VertexPbr)
      │
      ▼
[1] Vertex Shader (WGSL)      ── Transforms each vertex to Clip Space
      │
      ▼
[2] Rasterizer (Fixed HW)     ── Discovers which screen pixels lie inside each triangle
      │
      ▼
[3] Depth Test (Reverse-Z)    ── Discards pixels hidden behind closer geometry
      │
      ▼
[4] Fragment Shader (WGSL)    ── Computes final PBR color & lighting for each visible pixel
      │
      ▼
HDR Color Target (Rgba16Float)
```

In Mojing, every shader is written in **WGSL (WebGPU Shading Language)** — compiled once by `wgpu` into Metal MSL on macOS, SPIR-V on Vulkan, DXIL on DirectX 12, or native WebGPU WGSL in browsers.

## What Is Z-Fighting and Why Does Standard Depth Fail?

To know which object is in front of another, the GPU maintains a **Depth Buffer** storing a distance value `z ∈ [0, 1]` for every pixel.

In classic OpenGL / WebGL engines, the near plane maps to `z = 0.0` and the far plane maps to `z = 1.0`. Because perspective projection is **hyperbolic** (`1 / distance`), almost **99% of the `[0, 1]` range is burned up right next to the camera**, leaving distant objects crammed into `0.9999`–`1.0000`.

When two distant surfaces (like a road and a painted lane marking 500 meters away) round to the same floating-point depth value, they flicker violently — an artifact known as **Z-fighting**.

## How Reverse-Z Solves It Completely

Mojing flips the depth mapping upside down — a technique called **Reverse-Z** paired with a 32-bit floating-point depth buffer (`Depth32Float`):

| Convention | Near Plane (`near`) | Far Plane (`far`) | Depth Clear Value | Depth Compare |
| :--- | :--- | :--- | :--- | :--- |
| Classic Depth | `0.0` | `1.0` | `1.0` | `Less` |
| **Mojing Reverse-Z** | **`1.0`** | **`0.0`** | **`0.0`** | **`GreaterEqual`** |

Why is flipping `[0, 1]` to `[1, 0]` so magical?

Because **IEEE 754 floating-point numbers have exponentially denser precision near `0.0`**! When the far plane sits at `0.0`, the hyperbolic compression of perspective projection and the exponential density of floating-point exponents **cancel each other out**.

The result: nearly **uniform millimeter-level precision across the entire view frustum**, whether an object is `0.05` units from the lens or `50,000` units away on the horizon.

<p align="center">
  <img src="/images/golden/hierarchy_depth.png" alt="Mojing Reverse-Z Hierarchy Golden Render" width="520" />
</p>

*(Actual `mojing-native` Metal headless render verifying Reverse-Z depth precision across near and far planes.)*

---

## Next Steps

- [Lighting, PBR, IBL & HDR](/fundamentals/lighting-pbr-and-hdr) — Discover how Mojing's fragment shader turns geometry into realistic metal, stone, and glowing HDR light.
