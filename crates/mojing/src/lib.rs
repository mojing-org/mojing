//! # Mojing (`《墨经》`)
//!
//! Modern GPU-driven 3D rendering engine written in Rust on top of `wgpu`, targeting both native
//! GPUs (Metal, Vulkan, DX12) and WebGPU (`wasm32-unknown-unknown`).
//!
//! ## Why *Mojing* (`《墨经》`)?
//!
//! In the 4th century BCE, the Mohist classic ***Mojing*** (*Mozi*, Chapters *Jing Xia*) recorded
//! humanity's earliest systematic treatise on geometric optics—describing rectilinear light
//! propagation, pinhole projection, umbra/penumbra shadow formation, and planar/curved mirror
//! reflection. More than two millennia later, this engine carries the same optical principles onto
//! modern programmable GPUs:
//!
//! - **Pinhole projection & depth precision** → Right-Handed Y-up coordinates & Reverse-Z (`[1, 0]` `Depth32Float`)
//! - **Umbra & penumbra shadows** → Texel-snapped Reverse-Z directional PCF soft shadows
//! - **Mirror & surface reflectance** → Cook-Torrance GGX PBR + GPU Compute HDR IBL
//! - **Geometric ray reasoning** → Lazy 8-bin SAH BVH raycasting & GPU compute frustum culling
//!
//! ## Crate Organization & Features
//!
//! `mojing` is the unified top-level facade crate:
//! - By default (`default = []`), it re-exports [`mojing_core`] with zero OS windowing overhead,
//!   compiling cleanly on both native targets and `wasm32-unknown-unknown`.
//! - Enabling `features = ["native"]` additionally exposes `mojing::native` (`mojing-native`), providing
//!   offscreen Metal/Vulkan/DX12 rendering via `HeadlessRenderer`, `readback_target_rgba8`, and Golden
//!   Image testing helpers.
//! - Enabling `features = ["window"]` (implies `native`) enables `mojing::native::window` (`winit` +
//!   `wgpu::Surface` host via `WindowApp`, `SurfaceHost`, `InputState`, and `run_window_app`).
//!
//! ## Quick Start: Builders & Camera Controllers
//!
//! ```rust
//! use glam::Vec3;
//! use mojing::prelude::*;
//!
//! let material = PbrMaterialBuilder::new()
//!     .base_color([0.85, 0.28, 0.22, 1.0])
//!     .metallic(0.4)
//!     .roughness(0.25)
//!     .build();
//! assert!((material.metallic - 0.4).abs() < 1e-6);
//!
//! let sun = LightBuilder::directional([0.6, 1.0, 0.45])
//!     .color([1.0, 0.96, 0.9])
//!     .intensity(3.0)
//!     .cast_shadow(true)
//!     .build();
//! assert!(sun.enabled);
//!
//! let mut orbit = OrbitController::from_look_at(Vec3::new(0.0, 2.0, 5.0), Vec3::ZERO);
//! orbit.orbit(0.25, -0.1);
//! orbit.zoom(1.0);
//! orbit.update(0.016);
//!
//! let mut fly = FlyController::new(Vec3::new(0.0, 1.5, 4.0), 0.0, 0.0);
//! fly.move_local(1.0, 0.0, 0.0, 0.016);
//!
//! let vp = ViewportRect::new(0, 0, 640, 360).unwrap().clamped(1280, 720).unwrap();
//! assert_eq!((vp.width, vp.height), (640, 360));
//! ```
//!
//! ## Offscreen Rendering & Interactive Desktop Windows
//!
//! Enable `features = ["window"]` to run interactive desktop apps via [`prelude`]:
//!
//! ```rust,no_run
//! # #[cfg(feature = "window")]
//! # fn example() -> mojing::MojingResult<()> {
//! use glam::Vec3;
//! use mojing::prelude::*;
//!
//! struct Demo {
//!     cam: Option<CameraKey>,
//! }
//!
//! impl WindowApp for Demo {
//!     fn init(&mut self, ctx: &mut InitContext<'_>) -> MojingResult<()> {
//!         self.cam = Some(ctx.engine.spawn_camera_perspective(
//!             45f32.to_radians(),
//!             ctx.width as f32 / ctx.height.max(1) as f32,
//!             0.05,
//!             1000.0,
//!             Vec3::new(0.0, 2.0, 5.0),
//!             Vec3::ZERO,
//!         )?);
//!         Ok(())
//!     }
//!
//!     fn update(&mut self, _ctx: &mut FrameContext<'_>) -> MojingResult<Option<CameraKey>> {
//!         Ok(self.cam)
//!     }
//! }
//!
//! run_window_app(WindowConfig::default(), Demo { cam: None })
//! # }
//! ```

pub use mojing_core as core;
pub use mojing_core::*;

#[cfg(feature = "native")]
pub use mojing_native as native;

/// Curated ergonomic imports for typical `mojing` applications.
pub mod prelude {
    pub use crate::error::{MojingError, MojingResult};
    pub use crate::loader::gltf_loader::GltfImportResult;
    pub use crate::renderer::picking::GpuPickHit;
    pub use crate::renderer::target::{OffscreenTarget, ViewportRect, ViewportTransients};
    pub use crate::renderer::{Engine, MeshOptions};
    pub use crate::resource::{
        AlphaMode, CameraKey, CullMode, GeometryKey, MaterialKey, NodeKey, PbrMaterialBuilder,
        PbrMaterialDesc, TextureKey,
    };
    pub use crate::scene::controller::{FlyController, MAX_PITCH_RAD, OrbitController};
    pub use crate::scene::light::{LightBuilder, LightKey, LightKind, LightSpec};
    pub use crate::scene::{CameraKind, CameraRecord, Scene, Transform};

    #[cfg(feature = "native")]
    pub use crate::native::{HeadlessRenderer, readback_target_rgba8};

    #[cfg(feature = "window")]
    pub use crate::native::window::{
        EventContext, FrameContext, InitContext, InputState, OverlayContext, SurfaceHost,
        WindowApp, WindowConfig, run_window_app,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn facade_reexports_core_types_and_error_codes() {
        let err = MojingError::ShaderCompilationError {
            line: Some(12),
            message: "expected type".to_string(),
        };
        assert_eq!(err.code(), "SHADER_COMPILATION_ERROR");

        let ok: MojingResult<u32> = Ok(42);
        assert_eq!(ok.unwrap(), 42);

        // Verify math & geometry modules are accessible both at root and via `mojing::core`
        let box_geo = geometry::GeometryData::box_mesh(1.0, 1.0, 1.0);
        let box_geo_core = core::geometry::GeometryData::box_mesh(1.0, 1.0, 1.0);
        assert_eq!(box_geo.vertices.len(), box_geo_core.vertices.len());
        assert_eq!(box_geo.indices.len(), 36);
    }

    #[cfg(feature = "native")]
    #[test]
    fn native_feature_exposes_golden_config() {
        let cfg = native::GoldenTestConfig::default();
        assert_eq!(cfg.max_channel_diff, 2);
        assert!((cfg.max_mismatched_ratio - 0.001).abs() < f64::EPSILON);
    }
}
