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
//!   offscreen Metal/Vulkan/DX12 rendering via `HeadlessRenderer` and Golden Image testing helpers.

pub use mojing_core as core;
pub use mojing_core::*;

#[cfg(feature = "native")]
pub use mojing_native as native;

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
