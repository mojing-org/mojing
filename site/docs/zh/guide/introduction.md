---
title: 引擎定位与架构对比
description: 全面了解 Mojing 的工程定位、适用场景，以及它与原生 wgpu、Bevy 游戏引擎和 Three.js 的核心差异。
---

# 引擎定位与架构对比

**Mojing（《墨经》）** 是一款专注于核心渲染能力的 **纯 Rust + `wgpu` GPU-Driven 3D 渲染引擎**。它面向希望直接获得工业级 PBR、HDR IBL、软阴影、10 万级实例化、双轨拾取与无头渲染能力，却不愿被庞大游戏框架绑架、也不愿从零手写数万行底层图形样板的开发者。

## 为什么需要 Mojing？

在 Rust 与现代图形生态中，开发者通常面临两个极端：

- **直接手写原生 `wgpu`：** 自由度最高，但要自己从零搭建场景图、顶点大缓冲、PBR 着色器、阴影贴图、IBL 预滤波、Bloom 后处理和 BVH 射线求交，往往需要数月甚至一年投入。
- **使用完整游戏引擎（如 Bevy）：** 非常适合做完整游戏（内置 ECS 主循环、音频、输入、资产服务器），但如果你只想在 CAD 工具、数字孪生、机器人仿真、CLI 无头出图服务或 WebAssembly SDK 中嵌入一个干净轻量的 3D 渲染核，整套框架显得过重。

Mojing 精准卡位在两者之间的 **黄金甜点区**：

| 维度 | 原生 `wgpu` | **Mojing（《墨经》）** | 完整游戏引擎（Bevy） | Three.js（JS） |
| :--- | :--- | :--- | :--- | :--- |
| 核心定位 | 底层 GPU 硬件抽象 | **可嵌入的 3D 渲染内核** | 完整 ECS 游戏框架 | 浏览器 3D 场景库 |
| 是否强依赖窗口系统 | 否 | **否（`default = []`）** | 通常需要 | 强依赖浏览器 DOM |
| Reverse-Z 深度（`[1, 0]`） | 需自行实现 | **默认内置** | 内置 | 可选 / 传统 Z |
| GPU Compute 视锥剔除 | 需自行实现 | **内置（`InstancedPool`）** | 部分 / 插件 | 需手动实现 |
| 双轨拾取（BVH + GPU ID） | 需自行实现 | **内置（`< 0.5 ms` + `O(1)`）** | 插件 | CPU Raycaster |
| 确定性无头 PNG 与 CI 回归 | 需自行实现 | **一等公民（`mojing-native`）** | 配置较复杂 | 依赖无头浏览器 |
| 浏览器 WebGPU 同构复用 | 需自行封装 | **通过 `gpujs` 100% 共享内核** | WASM 体积较大 | 原生 JS |

## 典型适用场景

1. **原生 Rust 3D 桌面工具与可视化：** 轻松嵌入 CAD 查看器、工业数字孪生、科研仿真或 `winit` / GUI 桌面应用。
2. **服务端无头出图与自动化视觉测试：** 借助 `mojing-native::HeadlessRenderer`，在没有显示器的服务器或 CI 环境中稳定渲染高清 PNG、合成视觉数据集或执行 Golden Image 像素回归测试。
3. **超大规模实例场景（10 万+ 物体）：** 通过 48 字节紧凑 TRS 变换、GPU Compute 视锥剔除与 `draw_indexed_indirect`，单次提交绘制海量几何体。
4. **原生桌面 + 浏览器双端同构产品：** 在 Rust 层用 `mojing` 维护一套渲染核心与 WGSL 着色器，浏览器端直接通过 [`gpujs`](https://gpujs.org/?lang=zh) 交付完全一致的画质。

## 核心工程承诺

- **核心层零窗口依赖：** `mojing-core` 100% 平台无关，一套代码无缝编译至 Metal、Vulkan、DirectX 12 与 `wasm32-unknown-unknown`。
- **超大纵深单精度稳定：** 统一右手 Y-up 坐标系与 `Depth32Float` Reverse-Z 深度缓冲，在 `0.05` 米到 `50,000+` 米量级下告别远景闪烁。
- **热路径零多余分配：** 扁平 `SlotMap` 数据存储、统一 48 字节 `VertexPbr` Mega-Buffer 与状态键缓存管线，确保帧率曲线平滑稳定。

---

## 下一步阅读

- [5 分钟快速上手](/zh/guide/quick-start) — 在 Cargo 项目中引入 `mojing`，立刻渲染第一张图。
- [3D 数学、坐标系与层级变换](/zh/fundamentals/3d-math-and-transforms) — 如果你是 3D 图形新手，从这里零门槛起步。
