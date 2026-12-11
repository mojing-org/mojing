---
title: 5-Pass HDR Render Graph & Shadows
description: Follow a single Mojing frame through all five GPU passes — Compute Culling, Reverse-Z Shadow Map, HDR MSAA Main Pass, 6-Level Karis Bloom, and Filmic Tone Mapping.
---

# 5-Pass HDR Render Graph & Shadows

Every time you call `engine.render(...)` or `renderer.render_to_rgba8(...)`, Mojing executes a deterministic **5-Pass HDR Render Graph** engineered for clean visual quality and predictable GPU execution.

## Frame Execution Flow

```
[Pass 1] GPU Compute Frustum Culling
          ├─ Evaluates all enabled InstancedPools in parallel
          └─ Writes visible_indices & DrawIndexedIndirect args on GPU
             │
             ▼
[Pass 2] Reverse-Z Directional Shadow Map (Depth32Float)
          ├─ Texel-snapped orthographic light frustum (zero edge shimmer)
          └─ Runs custom PBR vertex hooks so displaced meshes cast accurate shadows
             │
             ▼
[Pass 3] HDR Main Pass (Rgba16Float + 4× MSAA + Reverse-Z Depth32Float)
          ├─ Skybox / HDR environment background
          ├─ Opaque PBR meshes + GPU-culled InstancedPools (sorted by PipelineKey)
          ├─ Transparent meshes (back-to-front depth sorted)
          └─ Resolves 4× MSAA into HDR color target
             │
             ▼
[Pass 4] 6-Level Karis Bloom Pyramid
          ├─ Extracts HDR luminance above bloom threshold
          ├─ Downsamples 6 mip levels with Karis anti-firefly weighting
          └─ Upsamples additively back to full resolution
             │
             ▼
[Pass 5] Post-Process & Filmic Tone Mapping
          ├─ Combines HDR scene + Bloom intensity
          ├─ Applies ACES / AgX / Reinhard tone mapping + exposure
          └─ Outputs crisp sRGB frame to swapchain or HeadlessRenderer buffer
```

## Shadow Engineering Details

Shadows are notoriously prone to artifacts like **shadow acne** (striped self-shadowing) and **shimmering edges** when the camera moves. Mojing prevents both by design:

1. **Texel Snapping:** The directional light's orthographic projection snaps its origin to exact shadow-map texel increments in light space, keeping shadow edges rock-steady during camera motion.
2. **Normal Offset & Reverse-Z Bias:** Combines slope-scaled depth bias with normal-direction offset to eliminate shadow acne without detaching shadows from object bases ("peter-panning").
3. **Rotated Poisson-Disk PCF:** Samples multiple offset points around each shadow texel using a per-pixel rotated Poisson kernel, turning harsh stair-stepped pixels into smooth penumbras.
4. **Synchronized Displaced Shadows:** If a material uses a custom PBR vertex hook (such as a sine-wave water surface), Mojing compiles the exact same vertex hook into the shadow pass so moving waves cast real-time moving shadows.

<p align="center">
  <img src="/images/golden/shadows_bloom_hdr.png" alt="Mojing Reverse-Z Soft Shadows and Karis Bloom Golden Render" width="520" />
</p>

*(Headless Metal verification of Reverse-Z PCF soft shadows, orbiting emissive spheres, 4× MSAA, and 6-level Karis Bloom.)*

---

## Next Steps

- [Dual-Track Picking & Custom WGSL](/architecture/picking-and-custom-wgsl) — Learn how Mojing handles sub-millisecond raycasting and custom shaders.
