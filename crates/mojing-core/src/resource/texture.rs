//! GPU 2D texture registry, PBR identity fallback textures, and GPU mipmap generation.
//!
//! `TextureManager` owns all 2D `wgpu::Texture` allocations addressed by generational `TextureKey`s,
//! maintains four immortal 1x1 fallback textures used by `MaterialRecord::build_bind_group`, and
//! generates full mipmap chains on the GPU via fullscreen-triangle blit passes (`mipmap_blit.wgsl`).
//!
//! Using format-matched render targets (`Rgba8UnormSrgb` vs `Rgba8Unorm`) during mipmap blitting
//! guarantees hardware sRGB-to-linear decoding on sample and linear-to-sRGB encoding on write, so
//! sRGB albedo and emissive textures are filtered in physically linear light space without darken
//! artifacts.

use slotmap::SlotMap;

use crate::error::{MojingError, MojingResult};
use crate::resource::TextureKey;

/// Color-space interpretation of an 8-bit-per-channel RGBA texture.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum TextureColorSpace {
    /// Gamma-encoded sRGB color data (`Rgba8UnormSrgb`): used for base color and emissive maps.
    Srgb,
    /// Linear non-color data (`Rgba8Unorm`): used for normal, metallic-roughness, and occlusion maps.
    Linear,
}

impl TextureColorSpace {
    /// Converts a boolean `is_srgb` flag (e.g., from the JS/WASM API) into `TextureColorSpace`.
    pub fn from_bool(is_srgb: bool) -> Self {
        if is_srgb { Self::Srgb } else { Self::Linear }
    }

    /// Returns the corresponding `wgpu::TextureFormat`.
    pub fn format(self) -> wgpu::TextureFormat {
        match self {
            Self::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
            Self::Linear => wgpu::TextureFormat::Rgba8Unorm,
        }
    }
}

/// GPU-resident 2D texture paired with its default full-mip-chain `TextureView` and metadata.
pub struct TextureRecord {
    /// Underlying `wgpu::Texture` allocation.
    pub texture: wgpu::Texture,
    /// Default view covering all generated mip levels (`0..mip_levels`).
    pub view: wgpu::TextureView,
    /// Base mip width in texels.
    pub width: u32,
    /// Base mip height in texels.
    pub height: u32,
    /// Number of allocated mip levels (`1` when mipmapping is disabled).
    pub mip_levels: u32,
    /// Color space (`Srgb` or `Linear`) determining the texture's `wgpu::TextureFormat`.
    pub color_space: TextureColorSpace,
}

/// Manages 2D textures, 1x1 PBR fallback textures, default samplers, and hardware-linear GPU
/// mipmap generation.
pub struct TextureManager {
    textures: SlotMap<TextureKey, TextureRecord>,
    /// Shared trilinear + 4x anisotropic repeat sampler bound at `@group(1) @binding(6)`.
    pub default_sampler: wgpu::Sampler,
    /// Immortal 1x1 opaque white sRGB fallback (`[255, 255, 255, 255]`) for base color & emissive.
    pub white_srgb: TextureKey,
    /// Immortal 1x1 opaque white linear fallback (`[255, 255, 255, 255]`) for metallic-roughness & AO.
    pub white_linear: TextureKey,
    /// Immortal 1x1 tangent-space `+Z` normal fallback (`[128, 128, 255, 255] -> (0, 0, 1)`).
    pub flat_normal: TextureKey,
    /// Immortal 1x1 opaque black sRGB fallback (`[0, 0, 0, 255]`).
    pub black_srgb: TextureKey,

    mipmap_bgl: wgpu::BindGroupLayout,
    mipmap_srgb_pipeline: wgpu::RenderPipeline,
    mipmap_linear_pipeline: wgpu::RenderPipeline,
    mipmap_sampler: wgpu::Sampler,
}

impl TextureManager {
    /// Initializes the default samplers, sRGB/Linear mipmap blit pipelines, and four built-in
    /// 1x1 fallback textures.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let default_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mojing.default_pbr_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 4,
            ..Default::default()
        });

        // Clamp-to-edge prevents opposite border texels from bleeding across edges during downsampling.
        let mipmap_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mojing.mipmap_clamp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let mipmap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mojing.mipmap_blit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let mipmap_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mojing.mipmap_blit_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::include_wgsl!("mipmap_blit.wgsl").into()),
        });
        let mipmap_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mojing.mipmap_blit_pl"),
            bind_group_layouts: &[Some(&mipmap_bgl)],
            immediate_size: 0,
        });

        let create_blit_pipeline = |format: wgpu::TextureFormat, label: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&mipmap_pl),
                vertex: wgpu::VertexState {
                    module: &mipmap_shader,
                    entry_point: Some("vs_blit"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &mipmap_shader,
                    entry_point: Some("fs_blit"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };

        let mipmap_srgb_pipeline = create_blit_pipeline(
            wgpu::TextureFormat::Rgba8UnormSrgb,
            "mojing.mipmap_srgb_pipe",
        );
        let mipmap_linear_pipeline =
            create_blit_pipeline(wgpu::TextureFormat::Rgba8Unorm, "mojing.mipmap_linear_pipe");

        let mut mgr = Self {
            textures: SlotMap::with_key(),
            default_sampler,
            white_srgb: TextureKey::default(),
            white_linear: TextureKey::default(),
            flat_normal: TextureKey::default(),
            black_srgb: TextureKey::default(),
            mipmap_bgl,
            mipmap_srgb_pipeline,
            mipmap_linear_pipeline,
            mipmap_sampler,
        };

        mgr.white_srgb = mgr
            .create_rgba8(
                device,
                queue,
                1,
                1,
                TextureColorSpace::Srgb,
                false,
                &[255, 255, 255, 255],
            )
            .unwrap();
        mgr.white_linear = mgr
            .create_rgba8(
                device,
                queue,
                1,
                1,
                TextureColorSpace::Linear,
                false,
                &[255, 255, 255, 255],
            )
            .unwrap();
        mgr.flat_normal = mgr
            .create_rgba8(
                device,
                queue,
                1,
                1,
                TextureColorSpace::Linear,
                false,
                &[128, 128, 255, 255],
            )
            .unwrap();
        mgr.black_srgb = mgr
            .create_rgba8(
                device,
                queue,
                1,
                1,
                TextureColorSpace::Srgb,
                false,
                &[0, 0, 0, 255],
            )
            .unwrap();

        mgr
    }

    /// Computes the full mipmap chain level count `floor(log2(max(width, height))) + 1`
    /// for arbitrary (including non-power-of-two) texture dimensions.
    pub fn calc_mip_levels(width: u32, height: u32) -> u32 {
        let max_dim = width.max(height).max(1);
        32 - max_dim.leading_zeros()
    }

    /// Uploads tightly packed RGBA8 texels (`width * height * 4` bytes) to mip 0 and optionally
    /// generates the remaining mipmap chain on the GPU.
    ///
    /// # Errors
    /// Returns `MojingError::BufferLayoutError` if either dimension is zero, `width * height * 4`
    /// overflows `usize`, or `rgba.len()` does not match the exact byte size.
    pub fn create_rgba8(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        color_space: TextureColorSpace,
        generate_mipmaps: bool,
        rgba: &[u8],
    ) -> MojingResult<TextureKey> {
        if width == 0 || height == 0 {
            return Err(MojingError::BufferLayoutError(
                "Texture dimensions must be > 0".into(),
            ));
        }
        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| MojingError::BufferLayoutError("Texture size overflow".into()))?;
        if rgba.len() != expected_len {
            return Err(MojingError::BufferLayoutError(format!(
                "Expected {expected_len} RGBA8 bytes for {width}x{height}, got {}",
                rgba.len()
            )));
        }

        let mip_levels = if generate_mipmaps {
            Self::calc_mip_levels(width, height)
        } else {
            1
        };

        let format = color_space.format();
        // Mipmap generation renders into mip levels `1..mip_levels`, requiring `RENDER_ATTACHMENT`.
        let usage = wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | if mip_levels > 1 {
                wgpu::TextureUsages::RENDER_ATTACHMENT
            } else {
                wgpu::TextureUsages::empty()
            };

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mojing.texture_2d"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: mip_levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            texture_binding_view_dimension: None,
            format,
            usage,
            view_formats: &[],
        });

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );

        if mip_levels > 1 {
            self.generate_mipmaps_gpu(device, queue, &texture, mip_levels, color_space);
        }

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let key = self.textures.insert(TextureRecord {
            texture,
            view,
            width,
            height,
            mip_levels,
            color_space,
        });
        Ok(key)
    }

    /// Sequentially blits each mip level `mip - 1 -> mip` using a fullscreen triangle (`draw(0..3)`).
    fn generate_mipmaps_gpu(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        texture: &wgpu::Texture,
        mip_levels: u32,
        color_space: TextureColorSpace,
    ) {
        let pipeline = match color_space {
            TextureColorSpace::Srgb => &self.mipmap_srgb_pipeline,
            TextureColorSpace::Linear => &self.mipmap_linear_pipeline,
        };

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mojing.mipmap_blit_encoder"),
        });

        for mip in 1..mip_levels {
            let src_view = texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("mojing.mipmap_src_view"),
                base_mip_level: mip - 1,
                mip_level_count: Some(1),
                ..Default::default()
            });
            let dst_view = texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("mojing.mipmap_dst_view"),
                base_mip_level: mip,
                mip_level_count: Some(1),
                ..Default::default()
            });

            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mojing.mipmap_blit_bg"),
                layout: &self.mipmap_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.mipmap_sampler),
                    },
                ],
            });

            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mojing.mipmap_blit_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }

        queue.submit(std::iter::once(encoder.finish()));
    }

    /// Looks up a live texture record by its generational `TextureKey`.
    pub fn get(&self, key: TextureKey) -> Option<&TextureRecord> {
        self.textures.get(key)
    }

    /// Destroys a user-created texture and releases its GPU handle, returning `true` if removed.
    ///
    /// Built-in 1x1 PBR fallback textures (`white_srgb`, `white_linear`, `flat_normal`,
    /// `black_srgb`) are protected and always return `false`.
    pub fn remove(&mut self, key: TextureKey) -> bool {
        if key == self.white_srgb
            || key == self.white_linear
            || key == self.flat_normal
            || key == self.black_srgb
        {
            return false;
        }
        self.textures.remove(key).is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calc_mip_levels_handles_pot_and_npot() {
        assert_eq!(TextureManager::calc_mip_levels(1, 1), 1);
        assert_eq!(TextureManager::calc_mip_levels(256, 256), 9);
        assert_eq!(TextureManager::calc_mip_levels(300, 150), 9);
        assert_eq!(TextureManager::calc_mip_levels(3, 5), 3);
    }
}
