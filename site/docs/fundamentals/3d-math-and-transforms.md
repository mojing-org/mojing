---
title: 3D Math, Coordinates & Transforms
description: A beginner-friendly guide to Mojing's Right-Handed Y-up coordinate system, TRS transforms, quaternions, and parent-child scene hierarchies.
---

# 3D Math, Coordinates & Transforms

Every 3D engine begins with a shared language for **where things are**, **which way they face**, and **how big they are**. Mojing adopts the **Right-Handed Y-up** coordinate convention — the exact standard used by glTF 2.0, Three.js, and modern `glam` math.

## The Right-Handed Y-Up Coordinate System

<p align="center">
  <img src="/images/coordinate-system.jpg" alt="Right-Handed Y-Up Coordinate System" width="560" />
</p>

Hold out your right hand:

- **Thumb (`+X`)** points to the **right**.
- **Index finger (`+Y`)** points **up** toward the sky.
- **Middle finger (`+Z`)** points **out of the screen toward you** — meaning a default camera looks down the **`-Z`** axis into the scene.

Why does this convention matter? Because glTF 2.0 assets, Blender exports, and `gpujs` all share Right-Handed Y-up coordinates, models load into Mojing without awkward axis flips or mirrored textures.

## TRS: Position, Rotation, and Scale

Instead of storing raw 4×4 matrices on every object, Mojing stores each node's local transform as three intuitive components in `mojing::scene::Transform`:

1. **Translation (`Vec3`)** — `(x, y, z)` offset in meters (or your chosen world unit).
2. **Rotation (`Quat`)** — a **Quaternion** representing 3D orientation. Why quaternions instead of Euler angles `(pitch, yaw, roll)`? Quaternions avoid *gimbal lock* (where two rotation axes collapse onto each other) and interpolate smoothly with `Quat::slerp`.
3. **Scale (`Vec3`)** — non-uniform or uniform scaling `(sx, sy, sz)`.

When Mojing builds the 4×4 local matrix, it always applies operations in the standard **S → R → T** order:

```
LocalMatrix = Translation × Rotation × Scale
```

Scaling happens first in local space, then rotation spins the scaled object around its own origin, and finally translation moves it to its destination.

## Parent-Child Hierarchies (World Transforms)

Imagine a solar system: a moon orbits a planet, and the planet orbits the sun. You don't want to manually recalculate the moon's global coordinates every frame.

Instead, you link nodes in a parent-child tree:

```
Sun (world = T_sun)
 └── Planet (world = T_sun × T_planet)
      └── Moon (world = T_sun × T_planet × T_moon)
```

In Mojing, you express this with `set_parent`:

```rust
let sun = engine.scene.create_node(1, 1, true);
let planet = engine.scene.create_node(2, 1, true);
let moon = engine.scene.create_node(3, 1, true);

engine.scene.set_parent(planet, Some(sun))?;
engine.scene.set_parent(moon, Some(planet))?;
```

Whenever you move or rotate `sun`, Mojing marks the subtree dirty and propagates world matrices in a single cache-friendly pass before rendering — zero redundant recomputation for static branches.

## From Model Space to Screen Pixels

Every vertex travels through four coordinate spaces on its way to your monitor:

```
Local (Model) Space
  ──[ World Matrix ]──▶ World Space
  ──[ View Matrix (Camera) ]──▶ Camera (View) Space
  ──[ Reverse-Z Projection Matrix ]──▶ Clip Space (NDC)
  ──[ Viewport Transform ]──▶ Screen Pixels (x, y)
```

- **World Matrix** places the mesh into the shared 3D world.
- **View Matrix** is the inverse of the camera's transform — moving the world relative to the camera's eye (`cam.look_at(eye, target, Vec3::Y)`).
- **Projection Matrix** creates perspective (distant objects shrink) and maps depth into Mojing's Reverse-Z `[1, 0]` range.

---

## Next Steps

- [GPU Pipeline & Reverse-Z](/fundamentals/gpu-pipeline-and-reverse-z) — Learn how GPUs rasterize triangles and why Reverse-Z solves depth precision forever.
