---
title: 物理光照、PBR、IBL 与 HDR
description: 通俗拆解 Cook-Torrance GGX 物理材质（金属度与粗糙度）、全 GPU Compute HDR 环境光预滤波（IBL）、6 级 Karis Bloom 与 ACES/AgX 色调映射。
---

# 物理光照、PBR、IBL 与 HDR

为什么拉丝黄金球一看就是金属，而陶土花瓶却呈现出温润的哑光质感？**基于物理的渲染（PBR，Physically Based Rendering）** 用能量守恒的微表面光学模型回答了这个问题，告别了早期图形学里“靠经验调高光系数”的假塑料感。

## Cook-Torrance GGX 金属度-粗糙度模型

在 Mojing 的 `PbrMaterialDesc` 中，绝大多数真实世界的材质都可以通过两个极其直观的参数刻画：

- **金属度 `metallic`（`0.0` 到 `1.0`）：**
  - `0.0`（**非金属 / 电介质**，如塑料、木材、陶瓷、石材）：保留漫反射底色 `base_color`，表面附带约 `4%` 的中性白色菲涅尔反射。
  - `1.0`（**纯金属 / 导体**，如黄金、紫铜、不锈钢）：几乎没有漫反射，直接用 `base_color` 为镜面反射染色。
- **粗糙度 `roughness`（`0.0` 到 `1.0`）：**
  - `0.0`（**镜面光滑**）：微观表面整齐一致，产生针尖般锐利的高光。
  - `1.0`（**磨砂粗糙**）：微观表面杂乱散射，将光线柔和地铺展在整个物体上。

<p align="center">
  <img src="/images/golden/pbr_5x5_grid.png" alt="Mojing 5x5 PBR 金属度与粗糙度矩阵基准图" width="520" />
</p>

*（Mojing Metal 实拍 `5×5` 材质矩阵：横向粗糙度递增、纵向金属度递增——全部 25 颗球体仅复用 1 个缓存 `RenderPipeline`。）*

在着色器内部，Mojing 严格求解 **Cook-Torrance 微表面 BRDF**：
1. **GGX 法线分布（`D`）** —— 带来自然拖尾的真实高光。
2. **Smith-GGX 几何遮蔽（`G`）** —— 防止微表面在掠射角下出现违背能量守恒的过曝亮边。
3. **Schlick 菲涅尔项（`F`）** —— 真实还原“视线越贴近表面，反射越强烈”的物理现象。

## 全 GPU Compute HDR 环境光照（IBL）

方向光、点光源和聚光灯只能照亮朝向灯泡的那一面。而在真实世界里， **四面八方的天空、云层与室内灯光都会包裹并反射在物体表面**——尤其是光滑的金属，如果没有环境光，背光面会死黑一片。

Mojing 内置了 **全 GPU Compute HDR IBL** 管线：
1. 输入一张 HDR 全景环境图（`Rgba16Float`）。
2. 完全在 GPU 上调度 **WGSL Compute Shader** 生成三张核心贴图：
   - **漫反射辐照度立方体贴图（Irradiance Map）** —— 提供柔和的全向环境底光。
   - **镜面预滤波立方体贴图（Prefilter Specular Map）** —— 按粗糙度分级存储多级 Mipmap，光滑金属采样清晰倒影，粗糙金属采样模糊环境光。
   - **BRDF 积分查找表（BRDF LUT）** —— 预计算微表面积分，大幅降低实时片元开销。

整个预滤波流程完全运行在 GPU 上，切换 HDR 环境光只需几毫秒，绝不卡顿 CPU 主线程。

## HDR、6 级 Karis Bloom 与电影级色调映射

真实世界中的太阳、霓虹灯管或熔融金属，其亮度往往远超普通显示器能表达的白色上限 `1.0`。如果渲染器一上来就把颜色截断在 `[0.0, 1.0]`，明亮物体就会糊成一片死白。

因此，Mojing 的主场景全程渲染到 **`Rgba16Float` 高动态范围（HDR）** 浮点缓冲中：
- **6 级 Karis Bloom 泛光：** 自动提取亮度超标的发光区域（如 `emissive > 1.0`），通过带 Karis 均值加权的 6 级降采样/升采样金字塔彻底消除高光噪点闪烁，生成柔和的光学光晕。
- **电影级 Tone Mapping（`ACES` / `AgX` / `Reinhard`）：** 将 HDR 浮点亮度优雅地压缩回显示器 sRGB `[0, 1]` 范围，既保留高光层次，又维持自然饱满的色彩倾向。

---

## 下一步阅读

- [GPU-Driven 渲染与 Compute 剔除](/zh/fundamentals/gpu-driven-and-compute) — 了解 Mojing 如何靠单次间接绘制流畅驱动 10 万个动态物体。
