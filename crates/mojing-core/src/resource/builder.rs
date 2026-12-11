//! Fluent builders for CPU-side material descriptors.

use glam::{Vec3, Vec4};

use crate::resource::{AlphaMode, CullMode, PbrMaterialDesc, TextureKey};

/// Consuming fluent builder for [`PbrMaterialDesc`] with explicit range clamping and `NaN` guards.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct PbrMaterialBuilder {
    desc: PbrMaterialDesc,
}

impl Default for PbrMaterialBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl PbrMaterialBuilder {
    /// Creates a new builder initialized from [`PbrMaterialDesc::default()`].
    #[inline]
    pub fn new() -> Self {
        Self {
            desc: PbrMaterialDesc::default(),
        }
    }

    /// Sets the linear RGBA base-color factor.
    #[inline]
    pub fn base_color(mut self, color: impl Into<Vec4>) -> Self {
        self.desc.base_color = color.into();
        self
    }

    /// Sets the linear RGB emissive radiance factor.
    #[inline]
    pub fn emissive(mut self, emissive: impl Into<Vec3>) -> Self {
        self.desc.emissive = emissive.into();
        self
    }

    /// Sets the metallic factor clamped to `[0.0, 1.0]` (non-finite inputs fall back to `0.0`).
    #[inline]
    pub fn metallic(mut self, v: f32) -> Self {
        self.desc.metallic = if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self
    }

    /// Sets the perceptual roughness factor clamped to `[0.04, 1.0]` (non-finite inputs fall back to `0.5`).
    #[inline]
    pub fn roughness(mut self, v: f32) -> Self {
        self.desc.roughness = if v.is_finite() {
            v.clamp(0.04, 1.0)
        } else {
            0.5
        };
        self
    }

    /// Sets the tangent-space normal map scale (non-finite inputs fall back to `1.0`).
    #[inline]
    pub fn normal_scale(mut self, v: f32) -> Self {
        self.desc.normal_scale = if v.is_finite() { v } else { 1.0 };
        self
    }

    /// Sets the ambient occlusion blend strength clamped to `[0.0, 1.0]` (non-finite inputs fall back to `1.0`).
    #[inline]
    pub fn occlusion_strength(mut self, v: f32) -> Self {
        self.desc.occlusion_strength = if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            1.0
        };
        self
    }

    /// Sets the alpha-mask cutoff threshold clamped to `[0.0, 1.0]` (non-finite inputs fall back to `0.5`).
    #[inline]
    pub fn alpha_cutoff(mut self, v: f32) -> Self {
        self.desc.alpha_cutoff = if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.5
        };
        self
    }

    /// Sets the rasterizer face-culling mode.
    #[inline]
    pub fn cull_mode(mut self, mode: CullMode) -> Self {
        self.desc.cull_mode = mode;
        self
    }

    /// Sets the alpha compositing mode (`Opaque`, `Mask`, or `Blend`).
    #[inline]
    pub fn alpha_mode(mut self, mode: AlphaMode) -> Self {
        self.desc.alpha_mode = mode;
        self
    }

    /// Binds an sRGB base-color texture.
    #[inline]
    pub fn base_color_tex(mut self, tex: TextureKey) -> Self {
        self.desc.base_color_tex = Some(tex);
        self
    }

    /// Binds a linear tangent-space normal map texture.
    #[inline]
    pub fn normal_tex(mut self, tex: TextureKey) -> Self {
        self.desc.normal_tex = Some(tex);
        self
    }

    /// Binds a linear metallic-roughness texture (`G = roughness`, `B = metallic`).
    #[inline]
    pub fn metallic_roughness_tex(mut self, tex: TextureKey) -> Self {
        self.desc.metallic_roughness_tex = Some(tex);
        self
    }

    /// Binds a linear ambient occlusion texture (`R` channel).
    #[inline]
    pub fn occlusion_tex(mut self, tex: TextureKey) -> Self {
        self.desc.occlusion_tex = Some(tex);
        self
    }

    /// Binds an sRGB emissive texture.
    #[inline]
    pub fn emissive_tex(mut self, tex: TextureKey) -> Self {
        self.desc.emissive_tex = Some(tex);
        self
    }

    /// Consumes the builder and returns the constructed [`PbrMaterialDesc`].
    #[inline]
    pub fn build(self) -> PbrMaterialDesc {
        self.desc
    }
}

impl From<PbrMaterialBuilder> for PbrMaterialDesc {
    #[inline]
    fn from(builder: PbrMaterialBuilder) -> Self {
        builder.build()
    }
}

#[cfg(test)]
mod tests {
    use glam::{Vec3, Vec4};
    use slotmap::SlotMap;

    use super::*;
    use crate::resource::{AlphaMode, CullMode, PbrMaterialDesc, TextureKey};

    #[test]
    fn pbr_material_builder_default_matches_desc_default() {
        assert_eq!(
            PbrMaterialBuilder::new().build(),
            PbrMaterialDesc::default()
        );
        assert_eq!(
            PbrMaterialBuilder::default().build(),
            PbrMaterialDesc::default()
        );
    }

    #[test]
    fn pbr_material_builder_clamps_ranges_and_handles_nan() {
        let mut tex_arena: SlotMap<TextureKey, u8> = SlotMap::with_key();
        let t_base = tex_arena.insert(1);
        let t_norm = tex_arena.insert(2);
        let t_mr = tex_arena.insert(3);
        let t_occ = tex_arena.insert(4);
        let t_em = tex_arena.insert(5);

        let desc = PbrMaterialBuilder::new()
            .base_color([0.2, 0.4, 0.6, 0.8])
            .emissive([1.0, 2.0, 3.0])
            .metallic(1.7)
            .roughness(0.001)
            .normal_scale(2.5)
            .occlusion_strength(-0.5)
            .alpha_cutoff(2.0)
            .cull_mode(CullMode::None)
            .alpha_mode(AlphaMode::Mask)
            .base_color_tex(t_base)
            .normal_tex(t_norm)
            .metallic_roughness_tex(t_mr)
            .occlusion_tex(t_occ)
            .emissive_tex(t_em)
            .build();

        assert_eq!(desc.base_color, Vec4::new(0.2, 0.4, 0.6, 0.8));
        assert_eq!(desc.emissive, Vec3::new(1.0, 2.0, 3.0));
        assert_eq!(desc.metallic, 1.0);
        assert_eq!(desc.roughness, 0.04);
        assert_eq!(desc.normal_scale, 2.5);
        assert_eq!(desc.occlusion_strength, 0.0);
        assert_eq!(desc.alpha_cutoff, 1.0);
        assert_eq!(desc.cull_mode, CullMode::None);
        assert_eq!(desc.alpha_mode, AlphaMode::Mask);
        assert_eq!(desc.base_color_tex, Some(t_base));
        assert_eq!(desc.normal_tex, Some(t_norm));
        assert_eq!(desc.metallic_roughness_tex, Some(t_mr));
        assert_eq!(desc.occlusion_tex, Some(t_occ));
        assert_eq!(desc.emissive_tex, Some(t_em));

        // NaN / non-finite fallbacks.
        let nan_desc = PbrMaterialBuilder::new()
            .metallic(f32::NAN)
            .roughness(f32::INFINITY)
            .normal_scale(f32::NAN)
            .occlusion_strength(f32::NEG_INFINITY)
            .alpha_cutoff(f32::NAN)
            .build();

        assert_eq!(nan_desc.metallic, 0.0);
        assert_eq!(nan_desc.roughness, 0.5);
        assert_eq!(nan_desc.normal_scale, 1.0);
        assert_eq!(nan_desc.occlusion_strength, 1.0);
        assert_eq!(nan_desc.alpha_cutoff, 0.5);
    }
}
