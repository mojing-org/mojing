---
title: Dual-Track Picking & Custom WGSL
description: Master Mojing's dual-track picking (8-bin SAH CPU BVH + O(1) GPU ID-buffer) and two custom WGSL shader modes (PBR Vertex/Fragment Hooks and Raw WGSL).
---

# Dual-Track Picking & Custom WGSL

Interactive 3D apps constantly ask two questions: **"What did the user click?"** and **"How do I write my own custom visual effect?"** Mojing treats both as first-class engine capabilities.

## Dual-Track Picking Architecture

Different scenes need different picking strategies. Mojing provides **both** out of the box:

### Track 1: Synchronous CPU 8-Bin SAH BVH (`engine.raycast`)

- **How it works:** Automatically builds a Surface Area Heuristic (8-bin SAH) Bounding Volume Hierarchy over static triangles.
- **Performance:** **`< 0.5 ms`** on 50,000 triangles, completely synchronous (no GPU readback latency).
- **Best for:** Hover tooltips, exact surface normals, laser/physics ray intersections, and CAD snapping.

```rust
use mojing::math::Ray;

let ray = Ray::new(
    glam::Vec3::new(0.0, 2.0, 6.0),
    glam::Vec3::new(0.0, -0.3, -1.0).normalize(),
);
let hits = engine.raycast(ray, u32::MAX, f32::INFINITY);
if let Some(hit) = hits.first() {
    println!("BVH hit node={} dist={:.3} normal={:?}",
        hit.node_client_id, hit.distance, hit.world_normal);
}
```

### Track 2: `O(1)` GPU `Rgba32Uint` ID-Buffer (`engine.pick_pixel_async`)

- **How it works:** Renders a lightweight offscreen `Rgba32Uint` ID pass encoding `(node_client_id, instance_id, depth)` directly for the clicked pixel.
- **Performance:** **`O(1)` regardless of scene size** — works effortlessly even on 100,000 GPU-culled instances or vertex-displaced custom WGSL meshes!
- **Best for:** Clicking individual cubes in a 100k `InstancedPool` or picking GPU-deformed geometry.

```rust
let gpu_hit = pollster::block_on(engine.pick_pixel_async(640, 360, cam_key, 0.0))?;
if let Some(hit) = gpu_hit {
    println!("GPU hit node={} instance={} world={:?}",
        hit.node_client_id, hit.instance_id, hit.world_pos);
}
```

---

## Two-Tier Custom WGSL Shader System

When built-in PBR isn't enough, Mojing offers two clean extension levels:

1. **PBR Hook Mode (`CustomMaterialDesc` with vertex/fragment hooks):**
   Inject a few lines of WGSL into Mojing's existing PBR pipeline — for example, displacing vertices in a wave pattern or modulating roughness procedurally — while keeping **full Cook-Torrance PBR lighting, HDR IBL, Bloom, and synchronized displaced PCF shadows** automatically!
2. **Raw WGSL Mode:**
   Take total creative control over vertex and fragment shading for holograms, Fresnel energy shields, procedural SDFs, or stylized cel-shading, while Mojing still handles camera uniforms, Reverse-Z depth, and MSAA HDR integration.

<p align="center">
  <img src="/images/golden/custom_wgsl_wave.png" alt="Mojing Custom WGSL Hologram and PBR-Hook Wave" width="520" />
</p>

*(Left/Right: Raw WGSL Fresnel hologram orb alongside a PBR vertex-hook metallic wave casting real-time displaced soft shadows.)*

---

## Next Steps

- [6 Runnable Native Examples](/examples/native-examples) — See complete walkthroughs and cargo commands for every example.
