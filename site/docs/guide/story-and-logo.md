---
title: The Story of Mojing (《墨经》) & Logo Philosophy
description: Why our Rust 3D rendering engine is named Mojing after the 4th-century BCE Mohist Canon, and how the Pinhole Ray-M emblem distills ancient optical experiments into modern GPU geometry.
---

# The Story of Mojing (《墨经》) & Logo Philosophy

**Mojing** is a modern GPU-driven 3D rendering engine written in pure Rust, named after **《墨经》 (The Mohist Canon)** — the 4th-century BCE Chinese philosophical and scientific treatise that recorded humanity's earliest systematic experiments in geometrical optics.

## A Beam of Light in a Darkened Room

More than 2,400 years ago during the Warring States period, Mozi (墨子) and his disciples built an extraordinary instrument: a darkened wooden chamber with every crack sealed against the noon sun.

Into the southern wall, they carved a single tiny aperture — which they called **"Duan" (端, the pinhole)**. Sunlight streamed through that lone point, crossed in mid-air, and painted a crisp, inverted image of the outside world onto the northern wall.

For the first time in recorded history, human beings moved beyond poetic metaphor to write down repeatable, physical laws of light:

- **Rectilinear propagation** — light travels in straight lines like arrows from a bow.
- **Pinhole projection** — rays cross through an aperture to form an inverted image.
- **Umbra and penumbra** — overlapping light sources create sharp cores and soft shadow edges.
- **Mirror reflectance** — planar, concave, and convex bronze mirrors obey strict geometric focal rules.

## What the Two Characters Mean

| Character | Reading | Cultural & Engineering Meaning |
| :--- | :--- | :--- |
| **墨 (Mo)** | Mohist / Ink / Obsidian | Honors the Mohist spirit of empirical rigor, craftsmanship, and engineering discipline — and evokes the deep obsidian backdrop against which every photon becomes visible. |
| **经 (Jing)** | Warp Threads / Canon | Originally the taut longitudinal warp threads on a loom: structured, contiguous, predictable order. By extension, a canon of timeless physical laws — mirroring Mojing's data-oriented memory layout and physically based shading. |

## From Classical Verses to Modern GPU Pipelines

Every major subsystem inside `mojing-core` echoes a specific optical observation from *《墨经·经下》*:

1. **“景到，在午有端，与景长，说在端。”** *(An image is inverted because there is an aperture at the crossing point.)*
   → **Right-Handed Y-up Pinhole Camera & Reverse-Z Depth (`[1, 0]`):** Mojing projects 3D scenes through a mathematical pinhole camera and stores depth in `Depth32Float` Reverse-Z so scenes spanning `0.05` to `50,000+` units stay free of Z-fighting.
2. **“景二，说在重。”** *(Two shadows appear because light overlaps.)*
   → **Texel-Snapped Reverse-Z PCF Soft Shadows:** Directional shadow maps snap to world-space texels to eliminate shimmer, then apply rotated Poisson-disk PCF filtering for smooth penumbras.
3. **“鉴位，量一小而易，一大而缶。”** *(Reflection in curved mirrors shifts scale and inversion depending on focal position.)*
   → **Cook-Torrance GGX PBR & Compute HDR IBL:** Surfaces interact with light according to metallic/roughness microfacet physics, prefiltered into cubemap irradiance and specular radiance entirely on the GPU.
4. **“光之人，煦若射。”** *(Light illuminating a person travels straight like a shot arrow.)*
   → **SAH BVH Raycasting & GPU Frustum Culling:** Treating light and visibility as geometric rays powers our 8-bin SAH CPU BVH (`< 0.5 ms` on 50k triangles), `O(1)` GPU ID-buffer picking, and compute frustum culling for 100,000+ instances.

---

## Logo Design Philosophy: Pinhole Ray-M

<p align="center">
  <img src="/images/logo.svg" alt="Mojing Pinhole Ray-M Emblem" width="160" />
</p>

The **Mojing** emblem — **Pinhole Ray-M** — was designed alongside `gpujs` to belong to the same `mojing-org` visual family while telling《墨经》's own optical story in a single glance.

### Three Geometric Layers

1. **Dark-Room Walls (Bold Initial M)**
   Twin vertical pillars in **Rust Amber & Molten Copper (`#F59E0B → #EA580C`)** represent the architectural walls of the Mohist camera obscura while giving the emblem the unmistakable silhouette of the letter **M**.
2. **The Pinhole Aperture (“端”)**
   Two diagonal golden light beams converge at the exact center onto a **luminous white focal point** — symbolizing the pinhole aperture where incoming rays intersect.
3. **The Refracted Optical Core**
   Beneath the aperture sits a crisp **Optical Cyan (`#38BDF8`)** diamond. It represents both the inverted optical projection inside the chamber and the precision of modern GPU compute shaders.

### Color System

- **Obsidian Canvas (`#080B11`):** The darkened chamber where light is measured with precision.
- **Rust Amber → Copper (`#FDE68A → #F59E0B → #EA580C`):** Warm metallic sheen honoring both ancient Chinese bronze mirrors (*鉴*) and the Rust systems programming language.
- **Optical Cyan (`#38BDF8`):** Cool high-energy refraction representing `wgpu` compute pipelines and cross-platform GPU execution.

Because the emblem avoids fine hairlines and relies on three high-contrast geometric planes, it remains razor-sharp from a `16×16` browser favicon all the way up to a `512×512` application icon.

---

## Next Steps

- [Engine Positioning & Comparisons](/guide/introduction) — See how Mojing compares with Bevy, raw `wgpu`, and Three.js.
- [5-Minute Quick Start](/guide/quick-start) — Render your first PBR scene in Rust.
