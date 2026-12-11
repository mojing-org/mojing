---
title: Crate 分层、SlotMap 与 Mega-Buffer
description: 深入拆解 Mojing 的三层 Rust 工作区架构、扁平化 SlotMap 场景图、统一 48 字节 VertexPbr Mega-Buffer 与管线缓存机制。
---

# Crate 分层、SlotMap 与 Mega-Buffer

Mojing 的底层架构只围绕一条核心铁律展开： **让渲染内核保持 100% 平台无关、面向数据布局，绝不引入任何多余的运行时重依赖。**

## 三层工作区 Crate 架构

```
┌───────────────────────────────────────────────────────────┐
│  mojing（顶层统一伞包 · default = []）                    │
│  默认重导出 mojing-core；按需开启 features = ["native"]   │
└───────────────────┬──────────────────────────┬────────────┘
                    │                          │
                    ▼                          ▼
┌───────────────────────────────┐  ┌────────────────────────┐
│  mojing-core（Native + wasm） │  │ mojing-native（桌面端）│
│  • 扁平 SlotMap 场景图        │  │ • HeadlessRenderer     │
│  • 48B VertexPbr Mega-Buffer  │  │ • 256B 行对齐 RGBA8    │
│  • 5-Pass HDR 帧图            │  │ • Golden Image 回归框架│
│  • PBR / IBL / glTF 2.0       │  │ • examples/（winit）   │
│  • SAH BVH + GPU ID 拾取      │  └────────────────────────┘
│  • 编译期 WGSL 压缩器         │
└───────────────────────────────┘
```

- **`mojing`：** crates.io 统一入口。默认 `default = []` 零窗口依赖（`winit` 严格隔离在 `mojing-native/examples/` 中，绝不污染下游库）。
- **`mojing-core`：** 纯 Rust + `wgpu` 渲染核，一套代码无缝编译至 Metal、Vulkan、DirectX 12 以及 `wasm32-unknown-unknown`（直接驱动 `gpujs`）。
- **`mojing-native`：** 原生离屏渲染宿主，提供 `HeadlessRenderer`、自动处理 256 字节行对齐的 GPU 纹理回读、PNG 导出与 Golden Image 像素回归比对。

## 为什么用扁平 `SlotMap` 取代 `Rc<RefCell<Node>>`？

传统的面向对象场景图习惯在堆上零散分配每个节点，并用智能指针（`Rc<RefCell<Node>>`）串成树状结构。在 Rust 中，这不仅会导致频繁的指针跳转和 CPU 缓存未命中，还会处处触发借用检查冲突。

Mojing 将所有场景节点、相机、光源、几何体、材质与实例化池统一存放在 **致密、带代数校验的 `SlotMap` 内存池** 中：

- **杜绝悬空引用：** 每个句柄（`NodeKey`、`GeometryKey`、`MaterialKey`）都内置代数版本号；资源释放后旧句柄自动安全失效，绝不崩溃。
- **极致的缓存局部性：** 遍历活跃节点或光源时，CPU 直接顺序扫描连续内存块。
- **优雅的 Rust 所有权：** 轻量可 `Copy` 的 Key 句柄让跨模块引用彻底告别借用检查噩梦。

## 统一 48 字节 `VertexPbr` Mega-Buffer

频繁在 Draw Call 之间切换顶点缓冲会打断 GPU 命令流水线。Mojing 将所有静态网格的顶点统一合入 **单一 Mega-Buffer（`GeometryPool`）**，所有几何体遵循统一的 48 字节 `VertexPbr` 内存布局：

| 顶点属性 | 类型 | 大小 | 偏移量 |
| :--- | :--- | :--- | :--- |
| `position`（位置） | `[f32; 3]` | 12 B | `0` |
| `normal`（法线） | `[f32; 3]` | 12 B | `12` |
| `tangent`（切线） | `[f32; 4]` | 16 B | `24` |
| `uv`（纹理坐标） | `[f32; 2]` | 8 B | `40` |
| **合计** | **`VertexPbr`** | **48 B** | — |

由于所有网格格式完全一致，GPU 每个渲染通道只需 **绑定一次 Mega-Buffer**，即可通过调整 `base_vertex` 和 `first_index` 连续绘制数百个不同模型。

## `PipelineKey` 状态缓存与编译期 WGSL 压缩

- **零重复管线编译：** 具备相同渲染状态（剔除模式、混合模式、阴影/着色器特性）的材质会映射到同一个 `PipelineKey`，直接复用已缓存的 `wgpu::RenderPipeline`。
- **编译期 WGSL 压缩器：** 在 `cargo build` 阶段，构建脚本自动剔除内置 WGSL 着色器中的注释与冗余空白，同时严格保留 WGSL 语法等价性，显著缩减原生二进制与 WebAssembly 包体积。

---

## 下一步阅读

- [5-Pass HDR 帧图与软阴影](/zh/architecture/render-graph-and-shadows) — 沿着一帧的生命周期，走遍 Mojing 的全部 5 个 GPU 渲染通道。
