---
title: 6 个可运行原生示例详解
description: 全面导览 mojing-native 内置的 6 个可一键编译运行的 Rust 示例，覆盖无头 PNG 导出、5x5 PBR IBL、软阴影与 Bloom、10 万 GPU 剔除实例化与自定义 WGSL。
---

# 6 个可运行原生示例详解

Mojing 的每一项核心能力都在 `crates/mojing-native/examples/` 中配备了独立、完整的 Rust 源码示例。你可以直接在 <a href="/?lang=zh#gallery" target="_self">Mojing 官网示例展厅</a> 在线阅读源码或下载 `.rs` 文件，也可以克隆仓库一键运行：

```bash
git clone https://github.com/mojing-org/mojing.git
cd mojing
```

## 6 个原生示例全景表

| 示例名称 | 一键运行命令 | 运行模式 | 核心学习知识点 |
| :--- | :--- | :--- | :--- |
| `headless_png` | `cargo run -p mojing-native --example headless_png` | 无头 CLI 出图 | `HeadlessRenderer`、Reverse-Z 相机、方向光 PBR、`save_rgba_png` |
| `pbr_ibl_studio` | `cargo run -p mojing-native --example pbr_ibl_studio` | 原生桌面窗口 | `5×5` 金属度-粗糙度矩阵、Compute HDR IBL、单管线缓存复用 |
| `shadows_and_bloom` | `cargo run -p mojing-native --example shadows_and_bloom` | 原生桌面窗口 | Reverse-Z PCF 软阴影、环绕发光球、4× MSAA、6 级 Karis Bloom、ACES/AgX |
| `instancing_100k` | `cargo run --release -p mojing-native --example instancing_100k` | 原生桌面窗口 | `InstancedPool`（48B TRS）、GPU Compute 视锥剔除、`draw_indexed_indirect` |
| `custom_wgsl_wave` | `cargo run -p mojing-native --example custom_wgsl_wave` | 原生桌面窗口 | Raw WGSL 菲涅尔全息球 + PBR 顶点钩子波浪（带同步形变软阴影） |
| `desktop_demo` | `cargo run -p mojing-native --example desktop_demo` | 原生桌面窗口 | 极简 `winit` + `wgpu` 交换链接入、父子层级变换、`0.05–50,000` Reverse-Z |

## 推荐学习路线

1. **从 `headless_png` 入手：** 不足 90 行纯 Rust 代码，零窗口样板，最快建立对 `HeadlessRenderer`、`CameraRecord`、`GeometryData` 与 `PbrMaterialDesc` 的直觉。
2. **对比 `pbr_ibl_studio` 与 `shadows_and_bloom`：** 观察金属度/粗糙度在 Compute HDR 环境光下的质感变化，以及方向光软阴影与 Bloom 泛光的协同效果。
3. **压测 `instancing_100k`：** 务必附带 `--release` 编译运行，亲眼见证 10 万个动态立方体在 GPU Compute 视锥剔除下的流畅波浪。
4. **动手魔改 `custom_wgsl_wave`：** 直接修改示例内联的 WGSL 着色器代码，体验自定义顶点形变与菲涅尔全息特效。

## 无需安装 Rust 即可在线试玩

如果想先在浏览器里实时体验同款渲染效果，欢迎直接打开 [`gpujs` 在线 WebGPU 演示台](https://gpujs.org/playground/?lang=zh)——底层驱动它的正是编译为 WebAssembly 的同一套 `mojing-core` Rust 渲染内核！

---

## 下一步阅读

- [Mojing 与 gpujs 双端同构生态](/zh/ecosystem/mojing-and-gpujs) — 了解一套 Rust 核心如何同时服务桌面原生与浏览器 WebGPU。
