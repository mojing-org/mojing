<p align="center">
  <img src="./docs/assets/logo.svg" alt="Mojing Logo" width="96" height="96" />
</p>

# Mojing（《墨经》）

**基于 Rust 与 `wgpu` 的现代 GPU-Driven 3D 渲染引擎**

[![官网](https://img.shields.io/badge/website-mojing.gpujs.org-f59e0b.svg)](https://mojing.gpujs.org/?lang=zh)
[![Crates.io](https://img.shields.io/crates/v/mojing.svg)](https://crates.io/crates/mojing)
[![Docs.rs](https://docs.rs/mojing/badge.svg)](https://docs.rs/mojing)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#开源协议)

[官方网站](https://mojing.gpujs.org/?lang=zh) · [English](./README.md) · [简体中文](./README.zh-CN.md) · [Web / TypeScript SDK（`gpujs`）](https://gpujs.org/?lang=zh) · [在线交互演示台](https://gpujs.org/playground/?lang=zh)

---

**Mojing（《墨经》）** 是一套基于 Rust 与 `wgpu` 从零构建的平台无关、GPU-Driven 现代 3D 渲染引擎，同时面向 **桌面原生 GPU（Metal / Vulkan / DX12）**、**无头离屏渲染** 与 **WebGPU（`wasm32-unknown-unknown`）**，也是 Web 3D 引擎 [`gpujs`](https://github.com/mojing-org/gpujs)（`@gpujs-org/core`）的底层 Rust 核心。

## 为什么命名为《墨经》（Mojing）？

公元前 4 世纪战国时期的 **《墨经·经下》** 记载了人类历史上最早的系统几何光学理论（“光学八条”），跨越两千多年与现代可编程 GPU 渲染管线形成精准呼应：

| 《墨经·经下》（约公元前 400 年） | 经典光学规律 | `mojing` 现代 GPU 工程实现 |
| --- | --- | --- |
| **“景到，在午有端，与景长，说在端”** | 光沿直线传播与小孔成像透视原理 | 右手 Y-up 相机与 **Reverse-Z**（`[1, 0]` `Depth32Float`）高精度深度系统 |
| **“景不徙，说在改为” / “景二，说在重”** | 本影与半影的软阴影几何规律 | 纹素吸附防闪烁的 Reverse-Z **PCF 软阴影** |
| **“鉴位，量一小而易，一大而缶”** | 平面镜、凹面镜与凸面镜反射成像 | **Cook-Torrance GGX PBR** 与 **GPU Compute HDR IBL** |
| 光线传播与遮挡几何推演 | 空间光线求交与可见性判定 | 懒构建扁平 8-bin **SAH BVH**（`< 0.5 ms`）与 **GPU Compute 视锥剔除** |

## 核心特性

- **GPU-Driven 实例化渲染**：48 字节紧凑 TRS 实例缓冲、Compute Shader 6 平面视锥剔除、原子流压缩与单次 `draw_indexed_indirect` 绘制（10 万级动态实例稳定 60 FPS）。
- **声明式 5-Pass HDR Render Graph**：`ShadowMapPass` → `ComputeCullingPass` → `MainHdrPass`（`Rgba16Float`、动态 `4×`/`1×` MSAA）→ 6 级 Karis Average 防闪烁 `BloomPass` → `ToneMapCompositePass`（`ACES` / `AgX` / 线性直出，杜绝双重 Gamma）。
- **物理 PBR 与 Compute HDR IBL**：金属度-粗糙度 Cook-Torrance BRDF，4 个 GPU 计算着色器完成 `.hdr` 立方体转换、漫反射辐照度、GGX 预滤波高光与 BRDF LUT。
- **Rust 原生资产管线**：内置 glTF 2.0（`.glb`）、Radiance HDR（`.hdr`）与 PNG/JPEG/WebP 解码及 GPU Mipmap 生成。
- **双轨拾取系统**：按需懒构建的 32 字节扁平 8-bin SAH BVH 同步求交（5 万面 `< 0.5 ms`）+ `O(1)` `Rgba32Uint` 深度位打包 GPU ID-Buffer 单点/框选拾取。
- **双模式自定义 WGSL**：支持完整 Raw WGSL 与简洁 PBR 钩子（自动同步形变软阴影），内置 `push_error_scope` 非破坏性编译错误隔离。
- **零 OS 窗口 / JS 依赖污染**：默认 `mojing`（`default = []`）在桌面原生与 `wasm32-unknown-unknown` 上均开箱即编译。

## Workspace Crate 结构

| Crate | 职责定位 | 目标平台 |
| --- | --- | --- |
| [`mojing`](./crates/mojing) | 统一顶层 Facade 伞包（`default = []`，可选 `features = ["native"]`、`features = ["window"]`） | Native & `wasm32` |
| [`mojing-core`](./crates/mojing-core) | 平台无关纯 Rust + `wgpu` 渲染内核（`Engine`、`MojingError`、PBR、IBL、Render Graph、BVH、WGSL、`OrbitController`、`OffscreenTarget`） | Native & `wasm32` |
| [`mojing-native`](./crates/mojing-native) | Metal / Vulkan / DX12 无头离屏渲染器（`HeadlessRenderer`）、Golden Image 套件及可选 `window` 桌面窗口宿主（`WindowApp` / `SurfaceHost`） | Native（Metal / Vulkan / DX12） |

## 快速开始

在 `Cargo.toml` 中引入 `mojing`：

```toml
[dependencies]
# 默认最轻量配置（纯平台无关内核，原生与 wasm32 开箱即编）
mojing = "0.1.2"

# 可选：启用原生 Metal/Vulkan/DX12 无头渲染器与 Golden Image 工具
# mojing = { version = "0.1.2", features = ["native"] }

# 可选：启用原生桌面交互窗口宿主（winit + SurfaceHost + WindowApp）
# mojing = { version = "0.1.2", features = ["window"] }
```

### 运行原生桌面交互演示

```bash
# 极简 WindowApp + OrbitController 桌面演示
cargo run -p mojing-native --features window --example desktop_demo

# 零拷贝 OffscreenTarget + 纯 egui 0.37（Route A / wgpu 31）实时材质与后处理检视器
cargo run -p mojing-studio
```

## 测试与质量门禁

本项目严格遵循 **规格驱动开发（SDD）**（[`specs/constitution.md`](./specs/constitution.md)）与 **测试驱动开发（TDD）**：

```bash
# 运行全部单元测试 + 7 组无头 GPU Golden Image 像素级视觉回归测试
cargo test --workspace

# 校验 wasm32-unknown-unknown 零 OS 依赖纯净编译
cargo check -p mojing --target wasm32-unknown-unknown

# 校验全仓 Rustdoc 零警告
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
```

## 生态项目

- **Web / TypeScript SDK**：[`mojing-org/gpujs`](https://github.com/mojing-org/gpujs)（`npm install @gpujs-org/core`）—— 基于 `mojing` 编译为 WASM 的零运行时依赖 TypeScript WebGPU 3D 引擎，内置隔离式懒加载 WebGL2 移动端兼容层、交互式 Playground 与中英双语文档站（[gpujs.org](https://gpujs.org/)）。

## 开源协议

本项目采用以下任一协议双重授权，由使用者自行选择：

- MIT License（[LICENSE-MIT](./LICENSE-MIT)）
- Apache License, Version 2.0（[LICENSE-APACHE](./LICENSE-APACHE)）

Copyright (c) 2026 Leon.
