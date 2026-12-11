---
title: GPU-Driven 渲染与 Compute 剔除
description: 深入浅出讲解传统 CPU Draw Call 瓶颈的根源，以及 Mojing 的 InstancedPool 如何利用 48 字节紧凑 TRS、WGSL Compute 视锥剔除与 draw_indexed_indirect 驾驭 10 万级物体。
---

# GPU-Driven 渲染与 Compute 剔除

如果你试图在 CPU 上写一个 `for` 循环，对 10 万棵树木、机械螺栓或城市建筑逐一发起 `draw()` 调用，帧率会立刻暴跌——这并不是因为 GPU 算力不够，而是因为 **CPU 整帧都耗死在向图形驱动提交海量微碎指令的开销上了**。

**GPU-Driven（GPU 驱动渲染）** 彻底扭转了这一瓶颈：将紧凑的数据一次性交由 GPU 托管，让 **GPU Compute Shader（计算着色器）** 并行判断哪些实例落在视野内，最后仅凭 **单次 `draw_indexed_indirect` 间接绘制指令** 把所有可见物体一口气画完。

## 传统 CPU 循环 vs. Mojing GPU-Driven 管线

```
传统 CPU 驱动模式：
  CPU 遍历 100,000 个物体：
      逐个做视锥体裁剪             ── CPU 串行瓶颈
      逐个绑定 Uniform 缓冲        ── 驱动状态切换开销巨大
      逐个调用 gpu.draw_indexed()  ── 10 万次 Draw Call！

Mojing GPU-Driven 模式（InstancedPool）：
  1. 批量上传紧凑的 48 字节 TRS 变换与实例颜色缓冲
  2. 调度 1 次 WGSL Compute Shader（每工作组 64 线程并行）
       ├─ 并行检测每个实例的包围球是否在相机 6 个视锥面内
       ├─ 原子累加，将可见实例索引紧密压缩写入 visible_indices[]
       └─ 直接把最终可见总数写入 GPU 端 IndirectArgs 缓冲
  3. 仅发起 1 次 gpu.draw_indexed_indirect(indirect_args) 绘制调用！
```

最关键的是：**CPU 全程不需要把剔除结果回读到内存**。Compute 阶段写出的 `IndirectArgs` 缓冲直接在 GPU 显存内无缝喂给下一阶段的绘制管线，实现零 CPU-GPU 同步停顿！

## 紧凑的 48 字节 TRS 内存布局

在现代 GPU 上，显存带宽比算力更稀缺。如果给每个实例存完整的 `4×4` 矩阵（`64 B`）再加法线矩阵（`48 B`），会白白浪费一半以上的带宽。

在 `TransformMode::Trs` 模式下，Mojing 将每个实例的变换严密压缩至 **48 字节**：
- `translation: [f32; 3]` + 对齐填充（`16 B`）
- `rotation: [f32; 4]` 四元数（`16 B`）
- `scale: [f32; 3]` + 对齐填充（`16 B`）

即便是 `100,000` 个动态实例，整份变换数据也仅占 **4.8 MB**，对显存带宽与 GPU L2 缓存极度友好。

## 在 Rust 中使用 `InstancedPool`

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

// 最后一个参数设为 true，开启 GPU Compute 视锥剔除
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
  <img src="/images/golden/instancing_culled.png" alt="Mojing GPU Compute 视锥剔除实例化基准图" width="520" />
</p>

*（`mojing-native` Metal 无头验证：`InstancedPool` 开启 GPU Compute 视锥剔除与逐实例着色。）*

---

## 下一步阅读

- [Crate 分层、SlotMap 与 Mega-Buffer](/zh/architecture/core-and-slotmap) — 正式进入 Mojing 核心源码架构拆解。
