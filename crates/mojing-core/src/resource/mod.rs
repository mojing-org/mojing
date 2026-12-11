//! Generational resource handles, material definitions, texture management, and mesh bindings.
//!
//! All GPU and scene resources owned by `Engine` and `Scene` are stored in `slotmap::SlotMap`
//! arenas addressed by strongly typed generational keys (`NodeKey`, `CameraKey`, `GeometryKey`,
//! `MaterialKey`, `TextureKey`). Generational keys prevent ABA / use-after-free bugs when slots
//! are recycled after resource destruction.

/// Fluent builders for CPU-side material descriptors.
pub mod builder;
/// Dual-mode Custom WGSL materials (Raw WGSL & PBR Hook) with non-destructive validation.
pub mod custom_material;
/// Metallic-Roughness PBR material descriptors, GPU uniforms, and bind-group management.
pub mod material;
/// GPU 2D texture registry, 1x1 PBR fallback textures, samplers, and hardware mipmap blitting.
pub mod texture;

use glam::Vec4;
use slotmap::new_key_type;

pub use builder::PbrMaterialBuilder;
pub use material::{AlphaMode, MaterialRecord, PbrMaterialDesc, PbrMaterialUniformGpu};
pub use texture::{TextureColorSpace, TextureManager, TextureRecord};

new_key_type! {
    /// Generational handle to a `NodeRecord` inside `Scene::nodes`.
    pub struct NodeKey;
    /// Generational handle to a `CameraRecord` inside `Scene::cameras`.
    pub struct CameraKey;
    /// Generational handle to a `GeometrySlice` inside `Engine`'s mega-buffer registry.
    pub struct GeometryKey;
    /// Generational handle to a `MaterialRecord` inside `Engine`.
    pub struct MaterialKey;
    /// Generational handle to a `TextureRecord` inside `TextureManager`.
    pub struct TextureKey;
}

/// Face culling mode matching WebGPU rasterizer conventions (with CCW front faces).
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub enum CullMode {
    /// Cull back-facing (clockwise) triangles. Default for closed opaque meshes.
    #[default]
    Back,
    /// Cull front-facing (counter-clockwise) triangles.
    Front,
    /// Disable face culling (double-sided rendering; triggers back-face normal flipping in PBR).
    None,
}

impl CullMode {
    /// Decodes a wire protocol `u32` tag into a `CullMode` (`1 => Front`, `2 => None`, `_ => Back`).
    pub fn from_u32(val: u32) -> Self {
        match val {
            1 => Self::Front,
            2 => Self::None,
            _ => Self::Back,
        }
    }

    /// Converts this mode into the `wgpu::PrimitiveState::cull_mode` representation.
    pub fn to_wgpu(self) -> Option<wgpu::Face> {
        match self {
            Self::Back => Some(wgpu::Face::Back),
            Self::Front => Some(wgpu::Face::Front),
            Self::None => None,
        }
    }
}

/// Unlit / baseline solid-color material record retained alongside full PBR for lightweight
/// diagnostic draws and backward compatibility.
#[derive(Debug, Copy, Clone)]
pub struct BasicMaterialData {
    /// Linear RGBA tint multiplied by per-object color in the basic shader.
    pub base_color: Vec4,
    /// Rasterizer face-culling mode.
    pub cull_mode: CullMode,
}

impl Default for BasicMaterialData {
    fn default() -> Self {
        Self {
            base_color: Vec4::ONE,
            cull_mode: CullMode::Back,
        }
    }
}

/// Mesh attachment binding a geometry slice and material to a scene node.
#[derive(Debug, Copy, Clone)]
pub struct MeshAttachment {
    /// Handle to the vertex/index slice uploaded in the geometry mega-buffer.
    pub geometry: GeometryKey,
    /// Handle to the material (Basic or PBR) used to shade this mesh.
    pub material: MaterialKey,
    /// Whether this mesh participates in shadow-casting passes (bit 0 in wire mesh flags).
    pub cast_shadow: bool,
    /// Whether this mesh receives shadows during shading (bit 1 in wire mesh flags).
    pub receive_shadow: bool,
}
