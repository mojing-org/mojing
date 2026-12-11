---
title: 双轨拾取与自定义 WGSL 扩展
description: 掌握 Mojing 的双轨交互拾取（8-bin SAH CPU BVH 与 O(1) GPU ID-Buffer）以及两套自定义 WGSL 着色器模式（PBR 钩子模式与 Raw WGSL 模式）。
---

# 双轨拾取与自定义 WGSL 扩展

构建真实 3D 应用时，开发者最常遇到两个进阶问题：**“如何精确知道用户点中了哪个物体？”** 以及 **“如何写出自定义视觉特效？”** Mojing 将两者均打造成引擎一等公民。

## 双轨拾取架构（Dual-Track Picking）

不同规模的场景适合不同的拾取机制，Mojing 开箱同时提供两条互补轨道：

### 轨道一：同步 CPU 8-Bin SAH BVH 射线求交（`engine.raycast`）

- **工作原理：** 基于表面积启发式算法（8-bin SAH）为网格自动构建层次包围盒加速树。
- **性能特点：** 5 万三角形场景耗时 **`< 0.5 ms`**，纯 CPU 同步返回，零 GPU 回读延迟。
- **适用场景：** 鼠标悬停实时高亮、获取精确击中法线、激光测距与 CAD 顶点吸附。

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

### 轨道二：`O(1)` GPU `Rgba32Uint` 像素 ID 拾取（`engine.pick_pixel_async`）

- **工作原理：** 在离屏 `Rgba32Uint` ID 通道中直接将 `(node_client_id, instance_id, depth)` 写入点击像素。
- **性能特点：** 与场景实例总数无关的 **`O(1)` 复杂度**——即使面对 10 万个 GPU 剔除实例或经过自定义 WGSL 顶点形变的波浪，也能毫秒级精准命中！
- **适用场景：** 拾取 `InstancedPool` 中的单个实例，或拾取 GPU 动态形变网格。

```rust
let gpu_hit = pollster::block_on(engine.pick_pixel_async(640, 360, cam_key, 0.0))?;
if let Some(hit) = gpu_hit {
    println!("GPU hit node={} instance={} world={:?}",
        hit.node_client_id, hit.instance_id, hit.world_pos);
}
```

---

## 两级自定义 WGSL 着色器系统

当标准 PBR 材质不足以表达你的创意时，Mojing 提供两档优雅的 WGSL 扩展层级：

1. **PBR 钩子模式（Vertex / Fragment Hooks）：**
   只需向内置 PBR 管线注入寥寥数行 WGSL 代码（如正弦波顶点起伏、程序化粗糙度纹理），即可自动继承 **完整 Cook-Torrance 光照、Compute HDR IBL、Bloom 泛光，以及实时同步形变的 PCF 软阴影**！
2. **Raw WGSL 自由模式：**
   完全接管顶点与片元着色逻辑，自由编写菲涅尔全息护盾、能量场、程序化 SDF 或卡通渲染，同时仍由 Mojing 自动托管相机矩阵、Reverse-Z 深度与 HDR 4× MSAA 集成。

<p align="center">
  <img src="/images/golden/custom_wgsl_wave.png" alt="Mojing 自定义 WGSL 全息球与 PBR-Hook 形变波浪" width="520" />
</p>

*（Raw WGSL 菲涅尔全息球与 PBR 顶点钩子金属波浪同屏运行，波浪实时形变同步投射软阴影。）*

---

## 下一步阅读

- [6 个可运行原生示例详解](/zh/examples/native-examples) — 逐一查看 6 个精选 Rust 示例的运行命令与学习要点。
