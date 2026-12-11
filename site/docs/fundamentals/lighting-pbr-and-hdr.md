---
title: Lighting, PBR, IBL & HDR
description: Learn Cook-Torrance GGX physically based rendering (metallic/roughness), GPU Compute HDR Image-Based Lighting, 6-level Karis Bloom, and ACES/AgX tone mapping in Mojing.
---

# Lighting, PBR, IBL & HDR

Why does a brushed gold sphere look unmistakably metallic while a ceramic vase looks matte and soft? **Physically Based Rendering (PBR)** answers this by modeling how photons actually bounce off microscopic surface facets — instead of using ad-hoc "shininess" hacks.

## Cook-Torrance GGX Metallic-Roughness PBR

In Mojing's `PbrMaterialDesc`, two intuitive parameters control the vast majority of real-world materials:

- **`metallic` (`0.0` to `1.0`):**
  - `0.0` (**Dielectric / non-metal** like plastic, wood, stone, skin): scatters light into a diffuse color (`base_color`) with a subtle neutral white Fresnel reflection (`F0 ≈ 0.04`).
  - `1.0` (**Conductor / metal** like gold, copper, steel): absorbs diffuse light completely and tints its mirror reflection directly with `base_color`.
- **`roughness` (`0.0` to `1.0`):**
  - `0.0` (**Mirror smooth**): microscopic facets align neatly, producing razor-sharp highlights.
  - `1.0` (**Chalky rough**): facets point in random directions, spreading light softly across the surface.

<p align="center">
  <img src="/images/golden/pbr_5x5_grid.png" alt="Mojing 5x5 Metallic-Roughness PBR Grid" width="520" />
</p>

*(Mojing's `5×5` metallic-roughness matrix rendered on Metal: roughness sweeps left-to-right, metallic sweeps bottom-to-top — all 25 spheres share a single cached `RenderPipeline`.)*

Behind the scenes, Mojing evaluates the **Cook-Torrance Microfacet BRDF** with:
1. **GGX Normal Distribution (`D`)** — realistic long-tail specular highlights.
2. **Smith-GGX Geometry Masking (`G`)** — prevents micro-facets from over-brightening at grazing angles.
3. **Schlick Fresnel (`F`)** — every surface becomes more reflective when viewed at a shallow grazing angle.

## Image-Based Lighting (IBL) via GPU Compute

Direct lights (sunlight, point lamps, spotlights) only illuminate the side of an object facing the bulb. In the real world, **the entire sky and room reflect off every surface** — especially polished metals, which would look pitch-black without an environment to reflect!

Mojing solves this with **full GPU Compute HDR IBL**:
1. Takes an HDR equirectangular sky/studio panorama (`Rgba16Float`).
2. Runs **WGSL Compute Shaders** on the GPU to generate:
   - A **Diffuse Irradiance Cubemap** (soft ambient light from all directions).
   - A **Split-Sum Specular Prefilter Cubemap** with roughness mip levels (sharp reflections at mip 0, blurry reflections at higher mips).
   - A **BRDF Integration LUT** (`2D` lookup table).

Because all prefiltering happens directly on the GPU, loading a new studio HDR environment takes milliseconds without blocking the CPU.

## HDR, 6-Level Karis Bloom & Tone Mapping

A real sun or glowing neon core can be `10×` or `50×` brighter than white paper (`1.0`). If a renderer clamps colors to `[0.0, 1.0]` immediately, bright lights clip into flat white blobs.

Instead, Mojing renders the entire scene into a **`Rgba16Float` High Dynamic Range (HDR)** buffer where values freely exceed `1.0`:
- **6-Level Karis Bloom:** Extracts super-bright emissive pixels (`emissive > 1.0`) and runs a 6-level downsample/upsample pyramid with Karis average weighting to eliminate flickering fireflies, creating a soft optical glow.
- **Filmic Tone Mapping (`ACES` / `AgX` / `Reinhard`):** Smoothly compresses HDR intensities back into displayable sRGB `[0, 1]` while preserving natural highlight roll-off and color saturation.

---

## Next Steps

- [GPU-Driven Rendering & Compute](/fundamentals/gpu-driven-and-compute) — See how Mojing renders 100,000+ animated objects in a single indirect draw call.
