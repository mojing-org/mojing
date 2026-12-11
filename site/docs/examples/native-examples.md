---
title: 6 Runnable Native Examples
description: Explore all six verified Rust examples in mojing-native — from zero-window headless PNG export to 5x5 PBR IBL, 100k GPU-culled instancing, soft shadows & bloom, and custom WGSL.
---

# 6 Runnable Native Examples

Every core feature in Mojing is backed by a standalone, self-contained Rust example inside `crates/mojing-native/examples/`. You can inspect or download any `.rs` file directly from the <a href="/#gallery" target="_self">Mojing Homepage Gallery</a>, or run them locally with a single `cargo` command.

```bash
git clone https://github.com/mojing-org/mojing.git
cd mojing
```

## Example Matrix

| Example | Command | Mode | Key Concepts Taught |
| :--- | :--- | :--- | :--- |
| `headless_png` | `cargo run -p mojing-native --example headless_png` | Offscreen CLI | `HeadlessRenderer`, Reverse-Z camera, directional PBR, `save_rgba_png` |
| `pbr_ibl_studio` | `cargo run -p mojing-native --example pbr_ibl_studio` | Desktop Window | `5×5` metallic-roughness matrix, Compute HDR IBL, single cached `RenderPipeline` |
| `shadows_and_bloom` | `cargo run -p mojing-native --example shadows_and_bloom` | Desktop Window | Reverse-Z PCF soft shadows, orbiting emissive orbs, 4× MSAA, 6-level Karis Bloom, ACES/AgX |
| `instancing_100k` | `cargo run --release -p mojing-native --example instancing_100k` | Desktop Window | `InstancedPool` (48B TRS), GPU Compute frustum culling, `draw_indexed_indirect` |
| `custom_wgsl_wave` | `cargo run -p mojing-native --example custom_wgsl_wave` | Desktop Window | Raw WGSL Fresnel hologram + PBR vertex-hook wave with synchronized displaced shadows |
| `desktop_demo` | `cargo run -p mojing-native --example desktop_demo` | Desktop Window | Minimal `winit` + `wgpu` swapchain host, parent-child hierarchy, `0.05–50,000` Reverse-Z |

## Recommended Learning Order

1. **Start with `headless_png`** — Under 90 lines of pure Rust, zero windowing boilerplate. Ideal for understanding `HeadlessRenderer`, `CameraRecord`, `GeometryData`, and `PbrMaterialDesc`.
2. **Explore `pbr_ibl_studio` & `shadows_and_bloom`** — See how material roughness/metallic values interact with GPU-prefiltered HDR IBL, directional shadow maps, and HDR Bloom.
3. **Benchmark `instancing_100k`** — Run with `--release` to watch 100,000 dynamic cubes animate smoothly under GPU compute frustum culling.
4. **Customize `custom_wgsl_wave`** — Edit the inline WGSL snippets to experiment with live vertex displacement and custom fragment effects.

## Try in Your Browser Without Installing Rust

Want to experiment interactively before cloning? Every visual showcase also runs live on WebGPU inside the [`gpujs` Interactive Playground](https://gpujs.org/playground/) — powered by the exact same `mojing-core` Rust engine compiled to WebAssembly!

---

## Next Steps

- [Mojing + gpujs Dual-Target Ecosystem](/ecosystem/mojing-and-gpujs) — Learn how one Rust core powers both native desktops and WebGPU browsers.
