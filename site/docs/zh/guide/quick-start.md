---
title: 5 分钟快速上手
description: 从 crates.io 安装 Mojing，用纯 Rust 编写你的第一段 PBR 无头渲染代码并输出高清 PNG，或一键运行交互式原生桌面示例。
---

# 5 分钟快速上手

只需五分钟，你就能在本地引入 **Mojing**，搭建一个带 Reverse-Z 透视相机和 Cook-Torrance 金属材质的 3D 场景，并直接调用本机 GPU 渲染输出一张确定性的 `1280×720` PNG 图片——全程无需任何窗口依赖。

## 环境准备

- **Rust 1.85+**（可通过 `rustup update stable` 升级）
- 支持 **Metal**（macOS）、**Vulkan**（Linux / Windows）或 **DirectX 12**（Windows）的 GPU

## 第一步：在 `Cargo.toml` 中添加依赖

创建一个新的 Rust 二进制项目，并启用 `native` 特性以获得 `HeadlessRenderer` 与 PNG 保存工具：

```bash
cargo new hello-mojing
cd hello-mojing
```

编辑 `Cargo.toml`：

```toml
[dependencies]
glam = "0.34"
mojing = { version = "0.1.2", features = ["native"] }
```

> **提示：** 如果你要把 Mojing 嵌入自定义宿主，或编译到 `wasm32-unknown-unknown`，直接写 `mojing = "0.1.2"` 即可，默认只包含 100% 平台无关的 `mojing-core`。

## 第二步：渲染第一张原生 PBR 图像

将 `src/main.rs` 替换为以下完整代码：

```rust
use glam::{Vec3, Vec4};
use mojing::geometry::GeometryData;
use mojing::native::{HeadlessRenderer, save_rgba_png};
use mojing::resource::{CullMode, MeshAttachment, PbrMaterialDesc};
use mojing::scene::light::{LightKind, LightRecord};
use mojing::scene::{CameraRecord, Transform};

fn main() -> mojing::MojingResult<()> {
    // 1. 初始化离屏 GPU 渲染器（自动选择 Metal / Vulkan / DX12）
    let mut renderer = HeadlessRenderer::new(1280, 720)?;

    // 2. 创建右手 Y-up Reverse-Z 透视相机（近裁剪面 0.05，远裁剪面 50,000）
    let mut cam = CameraRecord::new_perspective(
        45f32.to_radians(),
        16.0 / 9.0,
        0.05,
        50_000.0,
    );
    cam.look_at(Vec3::new(0.0, 2.2, 5.5), Vec3::ZERO, Vec3::Y);
    let cam_key = renderer.engine.scene.create_camera(cam);

    // 3. 上传程序化球体几何体与拉丝金 PBR 材质
    let sphere = renderer.engine.create_geometry(&GeometryData::sphere(1.0, 48, 32));
    let gold = renderer.engine.create_pbr_material(PbrMaterialDesc {
        base_color: Vec4::new(0.95, 0.72, 0.28, 1.0),
        metallic: 0.92,
        roughness: 0.18,
        cull_mode: CullMode::Back,
        ..Default::default()
    });

    // 4. 创建场景节点并挂载网格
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

    // 5. 添加一盏方向光（太阳光）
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

    // 6. 执行 GPU 渲染并保存为 frame.png
    let rgba = renderer.render_to_rgba8(cam_key, 0.0)?;
    save_rgba_png(std::path::Path::new("frame.png"), 1280, 720, &rgba);
    println!("Saved frame.png (1280x720)");
    Ok(())
}
```

运行项目：

```bash
cargo run --release
```

几秒后，项目根目录就会生成一张由真实 GPU 渲染、自带物理高光与 ACES 色调映射的 `frame.png`！

## 第三步：运行仓库内置的交互式桌面示例

如果想立刻体验 5×5 PBR 工作室、10 万动态实例化波浪或自定义 WGSL 全息球，直接克隆仓库运行内置示例：

```bash
git clone https://github.com/mojing-org/mojing.git
cd mojing

# 5x5 PBR 与 Compute HDR IBL 展示室
cargo run -p mojing-native --example pbr_ibl_studio

# 10 万动态立方体 GPU Compute 视锥剔除
cargo run --release -p mojing-native --example instancing_100k

# Raw WGSL 全息球 + PBR 顶点钩子波浪（带同步形变软阴影）
cargo run -p mojing-native --example custom_wgsl_wave
```

---

## 下一步阅读

- 零基础入门 3D 图形学？继续阅读 [3D 数学、坐标系与层级变换](/zh/fundamentals/3d-math-and-transforms)。
- 想逐个拆解 6 个示例的源码？直接看 [6 个可运行原生示例详解](/zh/examples/native-examples)。
