---
title: 5-Pass HDR 帧图与软阴影
description: 沿着一帧的完整生命周期，深入拆解 Mojing 的 5-Pass HDR 渲染帧图：Compute 剔除、纹素吸附 Reverse-Z 软阴影、4x MSAA HDR 主渲染、6 级 Karis Bloom 与色调映射。
---

# 5-Pass HDR 帧图与软阴影

每当你调用 `engine.render(...)` 或 `renderer.render_to_rgba8(...)`，Mojing 都会在 GPU 上按严格顺序执行一条确定性的 **5-Pass HDR 渲染帧图（Render Graph）**，兼顾电影级画质与稳定可预测的帧耗时。

## 单帧五通道执行流

```
[Pass 1] GPU Compute 视锥剔除通道
          ├─ 并行评估所有开启剔除的 InstancedPool 实例池
          └─ 在 GPU 端直接写出 visible_indices 与 DrawIndexedIndirect 参数
             │
             ▼
[Pass 2] Reverse-Z 方向光阴影贴图通道（Depth32Float）
          ├─ 世界空间纹素吸附正交光视锥（镜头移动零抖动）
          └─ 同步执行 PBR 顶点钩子，让动态形变物体投射实时形变阴影
             │
             ▼
[Pass 3] HDR 主渲染通道（Rgba16Float + 4× MSAA + Reverse-Z Depth32Float）
          ├─ 绘制天空盒 / HDR 环境背景
          ├─ 按 PipelineKey 批处理绘制不透明 PBR 网格与 GPU 剔除实例池
          ├─ 按深度从远到近绘制半透明物体
          └─ 将 4× MSAA 多重采样解析至 HDR 颜色目标
             │
             ▼
[Pass 4] 6 级 Karis Bloom 泛光金字塔
          ├─ 按阈值提取超高亮度发光像素
          ├─ 使用 Karis 加权均值完成 6 级降采样（彻底抑制萤火虫噪点闪烁）
          └─ 逐级叠加升采样还原至全分辨率光晕
             │
             ▼
[Pass 5] 后处理与电影级色调映射
          ├─ 混合 HDR 主画面与 Bloom 泛光强度
          ├─ 应用 ACES / AgX / Reinhard 色调映射与曝光控制
          └─ 输出精准 sRGB 图像至桌面交换链或 HeadlessRenderer 缓冲
```

## 软阴影防伪影核心技术

实时阴影向来是 3D 渲染中最容易出现瑕疵的环节（如表面条纹状“阴影痤疮”或相机移动时的锯齿边缘闪烁）。Mojing 通过四项工程细节从根源治理：

1. **纹素吸附（Texel Snapping）：** 方向光正交投影矩阵按光源空间的阴影贴图纹素步长对齐原点，确保相机平移时阴影边缘稳如磐石。
2. **法线偏移与 Reverse-Z 斜率偏置：** 综合法线方向偏移与深度斜率偏置，既消灭自阴影条纹，又避免阴影与物体底部脱离（“悬浮阴影”）。
3. **旋转泊松盘 PCF 软滤波：** 对每个像素施加基于屏幕坐标旋转的泊松圆盘多点采样，将生硬的锯齿边缘柔化为自然的半影过渡。
4. **形变顶点阴影同步：** 当材质挂载了自定义 PBR 顶点钩子（例如实时波动的水面或金属波浪）时，阴影通道会自动编译同一段顶点形变逻辑，确保阴影与网格轮廓严丝合缝。

<p align="center">
  <img src="/images/golden/shadows_bloom_hdr.png" alt="Mojing Reverse-Z 软阴影与 Karis Bloom 基准渲染图" width="520" />
</p>

*（`mojing-native` Metal 无头验证：Reverse-Z PCF 软阴影、环绕自发光球体、4× MSAA 与 6 级 Karis Bloom。）*

---

## 下一步阅读

- [双轨拾取与自定义 WGSL 扩展](/zh/architecture/picking-and-custom-wgsl) — 了解亚毫秒级双轨交互拾取与两套自定义着色器模式。
