---
title: 3D 数学、坐标系与层级变换
description: 面向 3D 图形零基础开发者的通俗指南：彻底讲清右手 Y-up 坐标系、TRS 变换、四元数与父子层级场景图。
---

# 3D 数学、坐标系与层级变换

学习任何 3D 引擎的第一步，都是建立一套关于 **“物体在哪里”**、**“朝向哪里”** 和 **“有多大”** 的空间直觉。Mojing 全链路统一采用 **右手 Y-up 坐标系**——这也是 glTF 2.0 国际标准、Three.js 与 `glam` 数学库的通用约定。

## 右手 Y-up 坐标系

<p align="center">
  <img src="/images/coordinate-system.jpg" alt="右手 Y-up 坐标系示意图" width="560" />
</p>

伸出你的右手，让三根手指两两垂直：

- **大拇指（`+X`）** 指向屏幕 **右侧**。
- **食指（`+Y`）** 指向正 **上方**（天空方向）。
- **中指（`+Z`）** 指向 **屏幕外（朝向你自己）**——这意味着默认相机正沿着 **`-Z`** 方向望向场景深处。

统一采用这套标准的好处非常直观：无论是从 Blender 导出的 glTF 2.0 模型，还是在 `gpujs` 与 `mojing` 之间共享的场景代码，都不会出现模型左右镜像或上下颠倒的烦恼。

## TRS：平移、旋转与缩放

为了兼顾人类可读性与数学稳定性，Mojing 在 `mojing::scene::Transform` 中用三个直观分量描述每个节点的局部变换，而不是让开发者手写 4×4 矩阵：

1. **平移 `translation: Vec3`** —— 物体在三维空间中的 `(x, y, z)` 位置坐标。
2. **旋转 `rotation: Quat`** —— 用 **四元数（Quaternion）** 表示 3D 朝向。为什么不用直观的欧拉角（俯仰/偏航/滚转）？因为欧拉角在特定角度会发生 *万向节死锁（Gimbal Lock）*，而四元数不仅彻底免疫死锁，还能通过 `Quat::slerp` 实现丝滑的球面插值动画。
3. **缩放 `scale: Vec3`** —— 沿 X/Y/Z 轴的缩放比例 `(sx, sy, sz)`。

在合成最终的 4×4 局部矩阵时，Mojing 严格遵循 **先缩放 → 再旋转 → 最后平移（S → R → T）** 的顺序：

```
LocalMatrix = Translation × Rotation × Scale
```

先在物体自身原点缩放尺寸，再绕自身中心旋转角度，最后整体平移到目标位置——完全符合直觉。

## 父子层级与世界矩阵传播

想象一个太阳系：月球绕着地球转，地球又绕着太阳转。如果每次太阳移动都要手工重算月球的绝对坐标，代码会瞬间失控。

通过 **父子层级（Scene Hierarchy）**，每个节点只需维护相对于父节点的局部变换：

```
Sun（世界矩阵 = T_sun）
 └── Planet（世界矩阵 = T_sun × T_planet）
      └── Moon（世界矩阵 = T_sun × T_planet × T_moon）
```

在 Mojing 中，只需调用 `set_parent` 即可建立父子关系：

```rust
let sun = engine.scene.create_node(1, 1, true);
let planet = engine.scene.create_node(2, 1, true);
let moon = engine.scene.create_node(3, 1, true);

engine.scene.set_parent(planet, Some(sun))?;
engine.scene.set_parent(moon, Some(planet))?;
```

当你旋转 `sun` 时，Mojing 会自动标记受影响的子树为脏节点，在渲染前以一次缓存友好的遍历批量更新所有世界矩阵，静止不动的分支则零开销跳过。

## 一个顶点如何从模型变成屏幕像素？

在每一帧中，模型上的每一个顶点都会依次穿越四重坐标空间：

```
局部空间（Model Space）
  ──[ 世界矩阵 World ]──▶ 世界空间（World Space）
  ──[ 视图矩阵 View（相机） ]──▶ 相机空间（View Space）
  ──[ Reverse-Z 投影矩阵 ]──▶ 裁剪空间（Clip Space / NDC）
  ──[ 视口映射 ]──▶ 屏幕像素（x, y）
```

- **世界矩阵** 把模型摆放到统一的三维世界里。
- **视图矩阵** 相当于把整个世界挪到相机镜头前方（通过 `cam.look_at(eye, target, Vec3::Y)` 生成）。
- **投影矩阵** 制造“近大远小”的透视效果，并将深度映射到 Mojing 的 Reverse-Z `[1, 0]` 区间。

---

## 下一步阅读

- [现代 GPU 管线与 Reverse-Z 深度](/zh/fundamentals/gpu-pipeline-and-reverse-z) — 深入浅出理解 GPU 如何把三角形变成像素，以及为什么 Reverse-Z 是大场景的救星。
