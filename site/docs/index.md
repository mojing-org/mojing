---
layout: home
title: Mojing Learning Docs
description: Learn Mojing (《墨经》), a pure Rust + wgpu GPU-driven 3D rendering engine — from the 2,400-year optical story and zero-background 3D fundamentals to core architecture and runnable native examples.

hero:
  name: Mojing
  text: GPU-Driven 3D Rendering in Pure Rust
  tagline: From the 2,400-year optical wisdom of《墨经》to Reverse-Z PBR, Compute HDR IBL, 100k frustum culling, and deterministic headless rendering.
  image:
    src: /images/logo.svg
    alt: Mojing Pinhole Ray-M Emblem
  actions:
    - theme: brand
      text: The Story of《墨经》& Logo
      link: /guide/story-and-logo
    - theme: alt
      text: 5-Minute Quick Start
      link: /guide/quick-start
    - theme: alt
      text: 3D Fundamentals
      link: /fundamentals/3d-math-and-transforms

features:
  - title: A 2,400-Year Optical Story
    details: Discover how the Mohist pinhole experiment, shadow observations, and bronze-mirror optics directly map to Mojing's Reverse-Z camera, PCF shadows, PBR, and ray casting.
  - title: Zero-Background 3D Fundamentals
    details: Clear, visual explanations of right-handed coordinates, matrices, Reverse-Z floating-point depth, Cook-Torrance PBR, HDR tone mapping, and GPU-driven compute culling.
  - title: Clean Modular Rust Core
    details: Understand Mojing's 3-crate workspace (mojing, mojing-core, mojing-native), flat SlotMap scene graph, 48-byte Mega-Buffer, and 5-pass HDR Render Graph.
  - title: 6 Runnable Native Examples
    details: Every concept pairs with a verified Rust example you can compile locally with one cargo command — from headless PNG export to 100k instancing and custom WGSL shaders.
---
