# mojing-native

[![Crates.io](https://img.shields.io/crates/v/mojing-native.svg)](https://crates.io/crates/mojing-native)
[![Docs.rs](https://docs.rs/mojing-native/badge.svg)](https://docs.rs/mojing-native)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://github.com/mojing-org/mojing)

Native Metal, Vulkan, and DX12 headless offscreen rendering host and Golden Image visual regression harness for [**Mojing (`《墨经》`)**](https://github.com/mojing-org/mojing).

> Most users can enable this crate via `mojing = { version = "0.1.2", features = ["native"] }` (or `features = ["window"]` for the optional native `winit` host).

## Capabilities

- **`HeadlessRenderer`**: Initializes a native `wgpu` adapter/device without requiring a display server or OS window, renders [`mojing_core::Engine`] scenes into an offscreen `Rgba8UnormSrgb` color target, and reads back tightly packed RGBA8 pixels synchronously.
- **`GoldenTestConfig` & `assert_golden_image`**: Deterministic pixel-tolerance visual regression assertions used by `mojing`'s 7 Golden Image integration test suites (`UPDATE_GOLDEN=1` refreshes baselines).
- **Zero Windowing Bloat**: OS windowing (`winit`) is kept strictly in `[dev-dependencies]` for `examples/desktop_demo.rs` (`cargo run -p mojing-native --example desktop_demo`), so server and headless consumers never compile X11/Wayland/AppKit crates.

## License

Dual-licensed under `MIT OR Apache-2.0`. Copyright (c) 2026 Leon.
