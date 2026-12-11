---
title: GPU-Driven Rendering & Compute Culling
description: Understand why traditional CPU draw-call loops bottleneck at scale, and how Mojing's InstancedPool uses 48-byte TRS buffers, WGSL Compute frustum culling, and draw_indexed_indirect for 100k+ objects.
---

# GPU-Driven Rendering & Compute Culling

If you render 100,000 trees, bolts, or city buildings by issuing 100,000 individual `draw()` calls from the CPU, your frame rate collapses — not because the GPU is slow, but because the **CPU spends the entire frame talking to the graphics driver**.

**GPU-Driven Rendering** flips this bottleneck on its head: upload compact object data once, let a **GPU Compute Shader** decide what is visible, and draw every surviving object in a **single `draw_indexed_indirect` submission**.

## Traditional CPU Loop vs. Mojing GPU-Driven Pipeline

```
Traditional CPU-Driven:
  for each of 100,000 objects on CPU:
      frustum_test(obj)           ── CPU bottleneck
      bind_uniforms(obj)          ── Driver overhead
      gpu.draw_indexed(...)       ── 100,000 draw calls!

Mojing GPU-Driven (InstancedPool):
  1. Upload compact 48-byte TRS + color buffer
  2. Dispatch 1 WGSL Compute Shader (64 threads / workgroup)
       ├─ Tests every instance's bounding sphere against 6 frustum planes
       ├─ Atomically compacts visible indices into visible_indices[]
       └─ Writes final instance_count into an IndirectArgs GPU buffer
  3. Issue ONE gpu.draw_indexed_indirect(indirect_args) call!
```

Even better: **the CPU never reads back the culling result**. The `IndirectArgs` buffer written by the compute pass is consumed directly by the graphics pass on the GPU — zero CPU-GPU pipeline stalls!

## Compact 48-Byte TRS Memory Layout

Memory bandwidth is king on modern GPUs. Storing a full `4×4` float matrix (`64 bytes`) plus a normal matrix (`48 bytes`) per instance wastes precious VRAM bandwidth.

In `TransformMode::Trs`, Mojing packs each instance transform into just **48 bytes**:
- `translation: [f32; 3]` + `padding` (`16 B`)
- `rotation: [f32; 4]` quaternion (`16 B`)
- `scale: [f32; 3]` + `padding` (`16 B`)

For `100,000` instances, the entire transform buffer fits in **4.8 MB** — easy to stream and fast for GPU L2 caches.

## Using `InstancedPool` in Rust

```rust
use glam::{Quat, Vec3, Vec4};
use mojing::geometry::GeometryData;
use mojing::resource::PbrMaterialDesc;
use mojing::scene::instanced_pool::TransformMode;

let cube = engine.create_geometry(&GeometryData::box_mesh(0.5, 0.5, 0.5));
let mat = engine.create_pbr_material(PbrMaterialDesc {
    base_color: Vec4::ONE,
    metallic: 0.78,
    roughness: 0.24,
    ..Default::default()
});

// Enable GPU Compute frustum culling with `true`
let pool_key = engine.create_instanced_pool(
    100,
    cube,
    mat,
    100_000,
    TransformMode::Trs,
    true,
);

if let Some(pool) = engine.instanced_pools.get_mut(pool_key) {
    pool.set_active_count(100_000)?;
    for i in 0..100_000 {
        let x = (i % 316) as f32 * 0.9 - 142.0;
        let z = (i / 316) as f32 * 0.9 - 142.0;
        pool.set_trs(i, Vec3::new(x, 0.0, z), Quat::IDENTITY, Vec3::ONE)?;
        pool.set_color(i, [0.95, 0.62, 0.20, 1.0])?;
    }
}
```

<p align="center">
  <img src="/images/golden/instancing_culled.png" alt="Mojing GPU Compute Frustum Culled Instancing" width="520" />
</p>

*(Headless Metal verification of `InstancedPool` with GPU compute frustum culling and per-instance color.)*

---

## Next Steps

- [Crates, SlotMap & Mega-Buffer](/architecture/core-and-slotmap) — Dive into how `mojing`, `mojing-core`, and `mojing-native` are structured under the hood.
