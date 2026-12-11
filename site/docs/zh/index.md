---
layout: home
title: Mojing（《墨经》）学习文档
description: 纯 Rust + wgpu 现代 GPU-Driven 3D 渲染引擎学习文档：从两千四百年前的《墨经》光学故事、零基础 3D 图形原理到核心架构拆解与 6 个可运行原生示例。

hero:
  name: Mojing 墨经
  text: 纯 Rust 现代 GPU-Driven 3D 渲染内核
  tagline: 从两千四百年前的《墨经》小孔光影出发，系统掌握 Reverse-Z PBR、Compute HDR IBL、10 万级视锥剔除与确定性无头渲染。
  image:
    src: /images/logo.svg
    alt: Mojing 小孔光束 M 徽标
  actions:
    - theme: brand
      text: 阅读《墨经》故事与徽标寓意
      link: /zh/guide/story-and-logo
    - theme: alt
      text: 5 分钟快速上手
      link: /zh/guide/quick-start
    - theme: alt
      text: 零基础 3D 图形原理
      link: /zh/fundamentals/3d-math-and-transforms

features:
  - title: 跨越 2,400 年的光影故事
    details: 走进墨家暗室小孔实验，读懂“墨”与“经”的文化意象，以及“小孔光束 M”徽标与现代 GPU 渲染管线的一一映射。
  - title: 面向普通开发者的 3D 启蒙
    details: 不假设任何图形学前置背景，把右手坐标系、矩阵变换、Reverse-Z 浮点深度、Cook-Torrance PBR 与 GPU 剔除讲透彻。
  - title: 现代 Rust 引擎架构拆解
    details: 深入理解三层 Crate 隔离、扁平 SlotMap 场景图、48 字节 Mega-Buffer、5-Pass HDR 帧图与双轨拾取设计。
  - title: 6 个可一键运行的原生示例
    details: 每个核心能力都配套完整可编译的 Rust 示例，从无头 PNG 导出到 10 万动态实例化与自定义 WGSL，一键 cargo run 本地验证。
---
