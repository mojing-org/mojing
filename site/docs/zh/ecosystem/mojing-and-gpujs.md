---
title: Mojing 与 gpujs 双端同构生态
description: 了解 Mojing（原生 Rust）与 gpujs（浏览器 WebGPU/WASM + TypeScript）如何共享同一套 mojing-core 渲染内核，实现桌面与浏览器像素级一致的 3D 画质。
---

# Mojing 与 gpujs 双端同构生态

传统 3D 技术栈常常迫使团队二选一：要么用 C++/Rust 写桌面原生渲染器却放弃浏览器触达，要么用 JavaScript 重写一套却牺牲性能与一致性。**`mojing-org` 生态** 通过将 **同一套纯 Rust 渲染内核（`mojing-core`）** 同时编译到原生 GPU 与 WebAssembly，彻底打破了这堵墙。

## 双端同构全景图

```
                ┌──────────────────────────────────────┐
                │   mojing-core（纯 Rust + wgpu 内核） │
                │   Reverse-Z PBR · Compute HDR IBL    │
                │   10 万 GPU 剔除 · SAH BVH · WGSL    │
                └──────────┬────────────────┬──────────┘
                           │                │
            原生 Rust Crate │                │ wasm32-unknown-unknown
                           ▼                ▼
        ┌─────────────────────────┐  ┌─────────────────────────────┐
        │ Mojing（mojing.gpujs.org）│ │ gpujs（gpujs.org）          │
        │ • crates.io: mojing     │  │ • npm: @gpujs-org/core      │
        │ • Metal / Vulkan / DX12 │  │ • 328 KB Brotli WASM 内核   │
        │ • 无头渲染与 CI 视觉回归 │  │ • 零依赖 TypeScript SDK     │
        │ • 桌面原生应用与工具链   │  │ • 24 KB 物理隔离 WebGL2 兜底│
        └─────────────────────────┘  └─────────────────────────────┘
```

## 如何选择 Mojing 还是 gpujs？

| 业务场景 | 推荐方案 | 核心原因 |
| :--- | :--- | :--- |
| macOS / Windows / Linux 桌面原生 3D 应用 | **Mojing（`mojing`）** | 直连 Metal / Vulkan / DX12 硬件，零浏览器开销 |
| 服务端无头批量出图、CI 像素回归、合成数据集 | **Mojing（`mojing` + `native`）** | 确定性 `HeadlessRenderer` 与 256B 对齐 RGBA8 PNG 导出 |
| 浏览器 WebGPU 应用、SaaS 3D 预览、前端工程 | **[`gpujs`](https://gpujs.org/?lang=zh)** | 熟悉的 TypeScript API，内置 WebGPU + 24 KB 懒加载 WebGL2 移动兼容 |
| 桌面端 + Web 端跨平台数字孪生或 CAD 产品 | **双端共用（`Mojing` + `gpujs`）** | 100% 共享 PBR 着色器、右手坐标系、glTF 2.0 解析与光照物理 |

## 生态快速入口

- **Mojing 官网：** <a href="/?lang=zh" target="_self">Mojing 官网首页</a>
- **Mojing Rust API 文档：** [docs.rs/mojing](https://docs.rs/mojing)
- **Mojing crates.io：** [crates.io/crates/mojing](https://crates.io/crates/mojing)
- **gpujs Web SDK 与在线演示台：** [gpujs.org](https://gpujs.org/?lang=zh) · [在线 WebGPU 演示台](https://gpujs.org/playground/?lang=zh)
- **项目作者：** <a href="https://liyang.me" target="_blank">Leon Li</a> · MIT OR Apache-2.0 双协议开源
