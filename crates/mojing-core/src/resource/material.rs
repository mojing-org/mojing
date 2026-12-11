//! glTF 2.0 Metallic-Roughness PBR material descriptors, GPU uniforms, and `Group 1` bind groups.
//!
//! # `Group 1` Binding Contract (`pbr.wgsl`)
//! Every PBR material binds a single `wgpu::BindGroup` at `@group(1)` with fixed slots:
//! - `@binding(0)`: `PbrMaterialUniformGpu` (`64` bytes, uniform buffer)
//! - `@binding(1)`: `base_color_tex` (sRGB, fallback `white_srgb`)
//! - `@binding(2)`: `normal_tex` (Linear tangent-space, fallback `flat_normal`)
//! - `@binding(3)`: `metallic_roughness_tex` (Linear, `G = roughness`, `B = metallic`, fallback `white_linear`)
//! - `@binding(4)`: `occlusion_tex` (Linear, `R = AO`, fallback `white_linear`)
//! - `@binding(5)`: `emissive_tex` (sRGB, fallback `white_srgb`)
//! - `@binding(6)`: shared anisotropic linear `wgpu::Sampler`
//!
//! Binding 1x1 identity fallback textures for absent maps avoids shader permutations and lets
//! `pbr.wgsl` execute all `textureSample` calls unconditionally in uniform control flow (required
//! by WebGPU / Tint WGSL uniformity analysis).

use bytemuck::{Pod, Zeroable};
use glam::{Vec3, Vec4};

use crate::resource::custom_material::{CustomMaterialMode, CustomUniformBlock};
use crate::resource::texture::TextureManager;
use crate::resource::{BasicMaterialData, CullMode, TextureKey};

/// Alpha blending mode matching the glTF 2.0 `alphaMode` specification.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub enum AlphaMode {
    /// Fully opaque: alpha channel is ignored (`out_alpha = 1.0`), depth writes enabled.
    #[default]
    Opaque = 0,
    /// Alpha-tested cutout: fragments with `base_color.a < alpha_cutoff` are discarded.
    Mask = 1,
    /// Standard alpha blending: rendered back-to-front after opaque geometry with depth writes disabled.
    Blend = 2,
}

impl AlphaMode {
    /// Decodes a wire protocol `u32` tag into an `AlphaMode` (`1 => Mask`, `2 => Blend`, `_ => Opaque`).
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Mask,
            2 => Self::Blend,
            _ => Self::Opaque,
        }
    }
}

/// CPU-side Metallic-Roughness PBR material descriptor matching glTF 2.0 conventions.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct PbrMaterialDesc {
    /// Linear RGBA base-color factor multiplied with `base_color_tex` and per-instance color.
    pub base_color: Vec4,
    /// Metallic factor in `[0.0, 1.0]` multiplied by `metallic_roughness_tex.b`.
    pub metallic: f32,
    /// Perceptual roughness factor in `[0.04, 1.0]` multiplied by `metallic_roughness_tex.g`.
    pub roughness: f32,
    /// Tangent-space XY perturbation multiplier applied to `normal_tex`.
    pub normal_scale: f32,
    /// Ambient occlusion blend strength in `[0.0, 1.0]` (`mix(1.0, ao_sample, occlusion_strength)`).
    pub occlusion_strength: f32,
    /// Linear RGB emissive radiance factor multiplied by `emissive_tex.rgb`.
    pub emissive: Vec3,
    /// Alpha threshold used when `alpha_mode == AlphaMode::Mask`.
    pub alpha_cutoff: f32,
    /// Alpha compositing mode (`Opaque`, `Mask`, or `Blend`).
    pub alpha_mode: AlphaMode,
    /// Rasterizer face-culling mode; `CullMode::None` enables double-sided normal flipping.
    pub cull_mode: CullMode,
    /// Optional sRGB base-color / albedo texture (`TEXCOORD_0`).
    pub base_color_tex: Option<TextureKey>,
    /// Optional linear tangent-space normal map (`XYZ` mapped from `[0, 1]` to `[-1, 1]`).
    pub normal_tex: Option<TextureKey>,
    /// Optional linear metallic-roughness map (`G = roughness`, `B = metallic` per glTF 2.0).
    pub metallic_roughness_tex: Option<TextureKey>,
    /// Optional linear ambient occlusion map (`R` channel).
    pub occlusion_tex: Option<TextureKey>,
    /// Optional sRGB emissive color map.
    pub emissive_tex: Option<TextureKey>,
}

impl Default for PbrMaterialDesc {
    fn default() -> Self {
        Self {
            base_color: Vec4::ONE,
            metallic: 0.0,
            roughness: 0.5,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            emissive: Vec3::ZERO,
            alpha_cutoff: 0.5,
            alpha_mode: AlphaMode::Opaque,
            cull_mode: CullMode::Back,
            base_color_tex: None,
            normal_tex: None,
            metallic_roughness_tex: None,
            occlusion_tex: None,
            emissive_tex: None,
        }
    }
}

/// `Group 1`, binding 0 — PBR material uniform (`64` bytes, 16-byte WGSL std140 aligned).
///
/// Exact `#[repr(C)]` byte layout matching `PbrMaterialUniform` in `pbr.wgsl`:
/// - `base_color`      (`vec4<f32>`): offset `0..16`  — linear RGBA base-color factor
/// - `emissive_cutoff` (`vec4<f32>`): offset `16..32` — `rgb = emissive`, `w = alpha_cutoff`
/// - `pbr_params`      (`vec4<f32>`): offset `32..48` — `[metallic, roughness, normal_scale, occlusion_strength]`
/// - `flags`           (`vec4<u32>`): offset `48..64` — `[tex_mask, alpha_mode, double_sided, 0]`
#[repr(C)]
#[derive(Debug, Copy, Clone, Pod, Zeroable)]
pub struct PbrMaterialUniformGpu {
    /// Linear RGBA base-color factor (offset `0`).
    pub base_color: [f32; 4],
    /// `xyz` = linear emissive radiance factor, `w` = alpha-mask cutoff threshold (offset `16`).
    pub emissive_cutoff: [f32; 4],
    /// `[metallic, roughness, normal_scale, occlusion_strength]` (offset `32`).
    pub pbr_params: [f32; 4],
    /// `[tex_mask, alpha_mode, double_sided, 0]` (offset `48`).
    ///
    /// `tex_mask` bit assignments:
    /// - bit 0 (`1`): `base_color_tex` bound
    /// - bit 1 (`2`): `normal_tex` bound (gates tangent-frame normal mapping in `pbr.wgsl`)
    /// - bit 2 (`4`): `metallic_roughness_tex` bound
    /// - bit 3 (`8`): `occlusion_tex` bound
    /// - bit 4 (`16`): `emissive_tex` bound
    pub flags: [u32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<PbrMaterialUniformGpu>() == 64);
    assert!(std::mem::offset_of!(PbrMaterialUniformGpu, flags) == 48);
};

impl PbrMaterialDesc {
    /// Packs this descriptor into the 64-byte GPU uniform layout.
    ///
    /// Clamps `metallic` and `occlusion_strength` to `[0.0, 1.0]` and `roughness` to `[0.04, 1.0]`
    /// to prevent GGX microfacet division-by-zero and highlight aliasing on mirror-smooth surfaces.
    pub fn to_uniform(&self) -> PbrMaterialUniformGpu {
        let mut tex_mask = 0u32;
        if self.base_color_tex.is_some() {
            tex_mask |= 1;
        }
        if self.normal_tex.is_some() {
            tex_mask |= 2;
        }
        if self.metallic_roughness_tex.is_some() {
            tex_mask |= 4;
        }
        if self.occlusion_tex.is_some() {
            tex_mask |= 8;
        }
        if self.emissive_tex.is_some() {
            tex_mask |= 16;
        }
        let double_sided = u32::from(self.cull_mode == CullMode::None);
        PbrMaterialUniformGpu {
            base_color: self.base_color.to_array(),
            emissive_cutoff: [
                self.emissive.x,
                self.emissive.y,
                self.emissive.z,
                self.alpha_cutoff,
            ],
            pbr_params: [
                self.metallic.clamp(0.0, 1.0),
                self.roughness.clamp(0.04, 1.0),
                self.normal_scale,
                self.occlusion_strength.clamp(0.0, 1.0),
            ],
            flags: [tex_mask, self.alpha_mode as u32, double_sided, 0],
        }
    }
}

/// GPU-resident material record supporting both baseline `Basic` materials and full
/// Metallic-Roughness `Pbr` materials.
pub enum MaterialRecord {
    /// Lightweight unlit solid-color material (no per-material GPU uniform buffer or textures).
    Basic(BasicMaterialData),
    /// Full glTF 2.0 Metallic-Roughness PBR material with dedicated GPU uniform buffer and
    /// `Group 1` bind group.
    Pbr {
        /// Current CPU-side descriptor (kept for live updates and pipeline-key inspection).
        desc: PbrMaterialDesc,
        /// 64-byte GPU uniform buffer (`@group(1) @binding(0)`).
        uniform_buf: wgpu::Buffer,
        /// Pre-built `@group(1)` bind group referencing `uniform_buf`, 5 texture views, and sampler.
        bind_group: wgpu::BindGroup,
    },
    /// Dual-mode Custom WGSL material (`Raw` or `PbrHook`) with per-material compiled pipelines
    /// (`1x` and `4x` MSAA) and optional displaced shadow-depth pipeline.
    Custom {
        /// Authoring mode (`Raw` or `PbrHook`).
        mode: CustomMaterialMode,
        /// Alpha blending mode (`Opaque`, `Mask`, or `Blend`).
        alpha_mode: AlphaMode,
        /// Face culling mode.
        cull_mode: CullMode,
        /// Current 256-byte user uniform payload (`custom[0..16]`).
        uniforms: CustomUniformBlock,
        /// GPU buffer holding `CustomUniformBlock`.
        custom_uniform_buf: wgpu::Buffer,
        /// Optional PBR uniform buffer (kept alive in `PbrHook` mode).
        pbr_uniform_buf: Option<wgpu::Buffer>,
        /// `@group(1)` bind group bound during `MainHdrPass`.
        bind_group: wgpu::BindGroup,
        /// `@group(2)` bind group binding `custom_uniform_buf` during displaced `ShadowMapPass`.
        shadow_custom_bind_group: Option<wgpu::BindGroup>,
        /// Compiled HDR render pipeline for `sample_count = 1`.
        pipeline_1x: wgpu::RenderPipeline,
        /// Compiled HDR render pipeline for `sample_count = 4`.
        pipeline_4x: wgpu::RenderPipeline,
        /// Optional displaced Reverse-Z shadow pipeline (populated when `PbrHook` has a vertex hook).
        shadow_pipeline: Option<wgpu::RenderPipeline>,
    },
}

impl MaterialRecord {
    /// Allocates a 64-byte uniform buffer, uploads `desc.to_uniform()`, and builds the `Group 1`
    /// bind group for a new PBR material.
    pub fn new_pbr(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        textures: &TextureManager,
        desc: PbrMaterialDesc,
    ) -> Self {
        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.pbr_material_uniform"),
            size: std::mem::size_of::<PbrMaterialUniformGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let u = desc.to_uniform();
        queue.write_buffer(&uniform_buf, 0, bytemuck::bytes_of(&u));

        let bind_group = Self::build_bind_group(device, layout, textures, &uniform_buf, &desc);
        Self::Pbr {
            desc,
            uniform_buf,
            bind_group,
        }
    }

    /// Creates (or rebuilds after a live material update) the `@group(1)` bind group, substituting
    /// 1x1 identity fallback textures from `textures` for any `None` or disposed texture keys.
    pub fn build_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        textures: &TextureManager,
        uniform_buf: &wgpu::Buffer,
        desc: &PbrMaterialDesc,
    ) -> wgpu::BindGroup {
        // Resolve each optional TextureKey safely, falling back if unset or previously destroyed.
        let resolve = |opt: Option<TextureKey>, fallback: TextureKey| -> &wgpu::TextureView {
            opt.and_then(|k| textures.get(k))
                .or_else(|| textures.get(fallback))
                .map(|r| &r.view)
                .expect("fallback texture must exist")
        };

        let base_view = resolve(desc.base_color_tex, textures.white_srgb);
        let norm_view = resolve(desc.normal_tex, textures.flat_normal);
        let mr_view = resolve(desc.metallic_roughness_tex, textures.white_linear);
        let ao_view = resolve(desc.occlusion_tex, textures.white_linear);
        // White fallback preserves `emissive_factor` when no emissive map is bound (`0 * 1 = 0`).
        let em_view = resolve(desc.emissive_tex, textures.white_srgb);

        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mojing.pbr_material_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(base_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(norm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(mr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(ao_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(em_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&textures.default_sampler),
                },
            ],
        })
    }

    /// Builds the `@group(1)` bind group for a `PbrHook` custom material (bindings `0..=6` matching
    /// standard PBR plus `binding 7` = 256-byte `CustomUniformBlock`).
    pub fn build_pbr_hook_bind_group(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        textures: &TextureManager,
        pbr_uniform_buf: &wgpu::Buffer,
        custom_uniform_buf: &wgpu::Buffer,
        desc: &PbrMaterialDesc,
    ) -> wgpu::BindGroup {
        let resolve = |opt: Option<TextureKey>, fallback: TextureKey| -> &wgpu::TextureView {
            opt.and_then(|k| textures.get(k))
                .or_else(|| textures.get(fallback))
                .map(|r| &r.view)
                .expect("fallback texture must exist")
        };
        let base_view = resolve(desc.base_color_tex, textures.white_srgb);
        let norm_view = resolve(desc.normal_tex, textures.flat_normal);
        let mr_view = resolve(desc.metallic_roughness_tex, textures.white_linear);
        let ao_view = resolve(desc.occlusion_tex, textures.white_linear);
        let em_view = resolve(desc.emissive_tex, textures.white_srgb);

        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mojing.pbr_hook_material_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pbr_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(base_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(norm_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(mr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(ao_view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(em_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Sampler(&textures.default_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: custom_uniform_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Returns the effective `AlphaMode` used for render-pass sorting and pipeline selection.
    pub fn alpha_mode(&self) -> AlphaMode {
        match self {
            Self::Basic(_) => AlphaMode::Opaque,
            Self::Pbr { desc, .. } => desc.alpha_mode,
            Self::Custom { alpha_mode, .. } => *alpha_mode,
        }
    }

    /// Returns the rasterizer `CullMode` used for pipeline cache lookup.
    pub fn cull_mode(&self) -> CullMode {
        match self {
            Self::Basic(b) => b.cull_mode,
            Self::Pbr { desc, .. } => desc.cull_mode,
            Self::Custom { cull_mode, .. } => *cull_mode,
        }
    }

    /// Returns `true` if this record uses the Metallic-Roughness PBR pipeline.
    pub fn is_pbr(&self) -> bool {
        matches!(self, Self::Pbr { .. })
    }

    /// Returns `true` if this record is a Custom WGSL material (uses its own compiled pipelines).
    pub fn is_custom(&self) -> bool {
        matches!(self, Self::Custom { .. })
    }
}
