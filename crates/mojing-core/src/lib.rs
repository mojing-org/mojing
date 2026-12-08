//! Platform-agnostic core WebGPU rendering engine and scene graph for `mojing`.
//!
//! `mojing-core` is compiled identically for both native (`mojing-native`) and WebAssembly
//! (downstream WASM bindings) targets on top of `wgpu`. All rendering, scene management, GPU resource
//! lifetime tracking, and asset decoding live here so platform crates stay thin shells.
//!
//! # Architectural Conventions
//!
//! - **Coordinate System**: Right-Handed Y-up (`+X` right, `+Y` up, `-Z` forward in view space),
//!   matching glTF 2.0 and Three.js conventions.
//! - **Depth Range**: WebGPU Reverse-Z (`z_ndc = 1.0` at the near plane, `z_ndc = 0.0` at the far
//!   plane or infinity) with `CompareFunction::GreaterEqual` to preserve floating-point depth
//!   precision at large draw distances.
//! - **Bind Group Layout**:
//!   - `Group 0`: Per-frame camera/frustum uniforms, packed light storage buffer, and IBL maps.
//!   - `Group 1`: Per-material PBR uniform buffer, 5 texture slots, and shared linear sampler.
//!   - `Group 2`: Per-object `ObjectGpuData` storage array and indirect visible-index table.
//! - **Resource Handles**: Internal tables use generational `SlotMap` keys while external callers
//!   (JS/WASM or native clients) address resources through monotonic `u32` client IDs mapped via
//!   `command::ClientIdTable`.

/// Binary command stream decoder and client-to-engine ID mapping tables.
pub mod command;
/// Structured error types and machine-readable error codes shared across all crates.
pub mod error;
/// Unified 48-byte PBR vertex format, attribute validation, and built-in mesh primitives.
pub mod geometry;
/// Self-contained asset importers (currently binary glTF 2.0 `.glb`).
pub mod loader;
/// Right-Handed Y-up transforms, Reverse-Z projections, frustum extraction, and bounding volumes.
pub mod math;
/// Core `wgpu` rendering engine, pipeline cache, mega-buffer, IBL, and GPU culling passes.
pub mod renderer;
/// Generational resource handles, textures, mipmap generation, and PBR material records.
pub mod resource;
/// Flat depth-sorted scene graph, camera/light pools, and GPU-driven instanced object pools.
pub mod scene;
/// Zero-dependency WGSL module registry and `#import` / `#ifdef` preprocessor.
pub mod shader;

pub use error::{MojingError, MojingResult};
pub use renderer::Engine;
