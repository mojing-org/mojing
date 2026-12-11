---
title: 5-Minute Quick Start
description: Install Mojing from crates.io, render your first PBR sphere to a PNG file with HeadlessRenderer, or launch an interactive native window in under five minutes.
---

# 5-Minute Quick Start

In five minutes, you will install **Mojing**, build a lit metallic PBR sphere with a Reverse-Z perspective camera, and export a deterministic `1280×720` PNG image directly from your GPU — without opening a window.

## Prerequisites

- **Rust 1.85+** (`rustup update stable`)
- A GPU supporting **Metal** (macOS), **Vulkan** (Linux / Windows), or **DirectX 12** (Windows)

## Step 1: Add `mojing` to `Cargo.toml`

Create a new Rust binary crate and enable the `native` feature so you get `HeadlessRenderer` and PNG helpers:

```bash
cargo new hello-mojing
cd hello-mojing
```

Edit `Cargo.toml`:

```toml
[dependencies]
glam = "0.29"
mojing = { version = "0.1.0", features = ["native"] }
```

> **Tip:** If you are embedding Mojing inside a custom host or compiling to `wasm32-unknown-unknown`, omit `features = ["native"]` to depend only on the platform-agnostic `mojing-core`.

## Step 2: Render Your First PBR Scene to PNG

Replace `src/main.rs` with the following complete program:

```rust
use glam::{Vec3, Vec4};
use mojing::geometry::GeometryData;
use mojing::native::{HeadlessRenderer, save_rgba_png};
use mojing::resource::{CullMode, MeshAttachment, PbrMaterialDesc};
use mojing::scene::light::{LightKind, LightRecord};
use mojing::scene::{CameraRecord, Transform};

fn main() -> mojing::MojingResult<()> {
    // 1. Initialize an offscreen GPU renderer (Metal / Vulkan / DX12)
    let mut renderer = HeadlessRenderer::new(1280, 720)?;

    // 2. Create a Right-Handed Y-up Reverse-Z camera (near = 0.05, far = 50,000)
    let mut cam = CameraRecord::new_perspective(
        45f32.to_radians(),
        16.0 / 9.0,
        0.05,
        50_000.0,
    );
    cam.look_at(Vec3::new(0.0, 2.2, 5.5), Vec3::ZERO, Vec3::Y);
    let cam_key = renderer.engine.scene.create_camera(cam);

    // 3. Upload a procedural sphere geometry and a brushed-gold PBR material
    let sphere = renderer.engine.create_geometry(&GeometryData::sphere(1.0, 48, 32));
    let gold = renderer.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.95, 0.72, 0.28, 1.0),
        metallic: 0.92,
        roughness: 0.18,
        cull_mode: CullMode::Back,
        ..Default::default()
    });

    // 4. Create a scene node and attach the mesh
    let node = renderer.engine.scene.create_node(1, 1, true);
    renderer.engine.scene.set_transform(node, Transform::IDENTITY)?;
    renderer.engine.scene.attach_mesh(
        node,
        Some(MeshAttachment {
            geometry: sphere,
            material: gold,
            cast_shadow: true,
            receive_shadow: true,
        }),
    )?;

    // 5. Add a directional sunlight
    renderer.engine.scene.lights.insert(LightRecord {
        client_id: 1,
        enabled: true,
        kind: LightKind::Directional {
            direction: Vec3::new(0.55, 0.85, 0.45).normalize(),
            color: Vec3::ONE,
            intensity: 2.8,
            cast_shadow: false,
        },
    });

    // 6. Render to RGBA8 and write frame.png
    let rgba = renderer.render_to_rgba8(cam_key, 0.0)?;
    save_rgba_png(std::path::Path::new("frame.png"), 1280, 720, &rgba);
    println!("Saved frame.png (1280x720)");
    Ok(())
}
```

Run it:

```bash
cargo run --release
```

You now have a crisp, hardware-accelerated `frame.png` rendered with Cook-Torrance PBR and ACES tone mapping!

## Step 3: Run the Built-In Interactive Desktop Examples

Want to explore interactive windows, 5×5 PBR studios, 100k GPU-culled instancing, and custom WGSL shaders right away? Clone the repository and run any of the six verified examples:

```bash
git clone https://github.com/mojing-org/mojing.git
cd mojing

# Interactive 5x5 PBR + Compute HDR IBL studio
cargo run -p mojing-native --example pbr_ibl_studio

# 100,000 animated cubes with GPU Compute frustum culling
cargo run --release -p mojing-native --example instancing_100k

# Raw WGSL hologram + PBR vertex-hook wave with displaced soft shadows
cargo run -p mojing-native --example custom_wgsl_wave
```

---

## Next Steps

- New to 3D graphics? Read [3D Math, Coordinates & Transforms](/fundamentals/3d-math-and-transforms).
- Want to see all 6 examples? Jump to [6 Runnable Native Examples](/examples/native-examples).
