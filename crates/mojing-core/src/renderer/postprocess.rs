//! Physical Mipmap Bloom (`FR-004`) and HDR Tone Mapping Composite (`FR-005`).
//!
//! Executes two post-processing stages on top of `RenderTargets::hdr_resolved_view`:
//! 1. **BloomPass**: 13-tap dual-filter downsample chain (with soft quadratic threshold +
//!    Karis average on mip 0 to suppress specular fireflies) followed by a 9-tap tent-filter
//!    additive upsample chain back to mip 0.
//! 2. **ToneMapCompositePass**: Combines resolved HDR color + `bloom_mip[0] * intensity`,
//!    applies linear `exposure`, maps via selectable `ACES`, `AgX`, or `None`, preserves
//!    transparent canvas alpha cleanly without dark halos, and handles sRGB vs. non-sRGB
//!    swapchains automatically (zero double-gamma).

use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Vec3};

use crate::renderer::graph::{HDR_COLOR_FORMAT, MAX_BLOOM_MIPS, RenderConfig, RenderTargets};
use crate::renderer::target::ViewportRect;

/// Shared uniform payload for `bloom_downsample.wgsl`, `bloom_upsample.wgsl`, and `tonemap.wgsl`
/// (`48` bytes, strictly 16-byte WGSL aligned).
#[repr(C)]
#[derive(Debug, Copy, Clone, Pod, Zeroable)]
pub struct PostProcessUniformGpu {
    /// `x = threshold`, `y = knee`, `z = intensity`, `w = radius`.
    pub bloom_params: [f32; 4],
    /// `x = exposure`, `y = tone_map_mode (0=ACES, 1=AgX, 2=None)`,
    /// `z = manual_srgb (0.0 | 1.0)`, `w = bloom_enabled (0.0 | 1.0)`.
    pub tone_params: [f32; 4],
    /// `x = 1/src_width`, `y = 1/src_height`, `z = mip_level`, `w = is_first_mip (0.0 | 1.0)`.
    pub texel_size: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<PostProcessUniformGpu>() == 48);
    assert!(std::mem::offset_of!(PostProcessUniformGpu, bloom_params) == 0);
    assert!(std::mem::offset_of!(PostProcessUniformGpu, tone_params) == 16);
    assert!(std::mem::offset_of!(PostProcessUniformGpu, texel_size) == 32);
};

/// Returns `true` when the target swapchain format is linear (non-sRGB) so `tonemap.wgsl`
/// must apply piecewise linear-to-sRGB encoding manually to prevent double-gamma or washed output.
pub fn needs_manual_srgb(format: wgpu::TextureFormat) -> bool {
    !matches!(
        format,
        wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb
    )
}

/// Exact IEC 61966-2-1 linear-to-sRGB transfer function matching WGSL `tonemap.wgsl`.
pub fn linear_to_srgb_channel(c: f32) -> f32 {
    let clamped = c.clamp(0.0, 1.0);
    if clamped <= 0.003_130_8 {
        clamped * 12.92
    } else {
        1.055 * clamped.powf(1.0 / 2.4) - 0.055
    }
}

/// Krzysztof Narkowicz's analytical ACES Filmic tone mapping curve (matching WGSL `tonemap.wgsl`).
pub fn aces_filmic_rgb(x: Vec3) -> Vec3 {
    let x = x.max(Vec3::ZERO);
    let num = x * (2.51 * x + Vec3::splat(0.03));
    let den = x * (2.43 * x + Vec3::splat(0.59)) + Vec3::splat(0.14);
    (num / den).clamp(Vec3::ZERO, Vec3::ONE)
}

/// Troy Sobotka's AgX tone mapping curve with inset/outset chromaticity matrices and 6th-order
/// sigmoid approximation for natural bright-highlight desaturation (matching WGSL `tonemap.wgsl`).
pub fn agx_tonemap_rgb(x: Vec3) -> Vec3 {
    let agx_mat = Mat3::from_cols(
        Vec3::new(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        Vec3::new(0.0784335999999992, 0.878468636469772, 0.0784336),
        Vec3::new(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let agx_mat_inv = Mat3::from_cols(
        Vec3::new(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        Vec3::new(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        Vec3::new(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    let min_ev = -12.47393_f32;
    let max_ev = 4.026069_f32;

    let mut v = agx_mat * x.max(Vec3::ZERO);
    v = Vec3::new(
        v.x.max(1e-10).log2().clamp(min_ev, max_ev),
        v.y.max(1e-10).log2().clamp(min_ev, max_ev),
        v.z.max(1e-10).log2().clamp(min_ev, max_ev),
    );
    v = (v - Vec3::splat(min_ev)) / (max_ev - min_ev);
    let v2 = v * v;
    let v4 = v2 * v2;
    v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v
        - Vec3::splat(0.00232);
    v = (agx_mat_inv * v).clamp(Vec3::ZERO, Vec3::ONE);
    Vec3::new(v.x.powf(2.2), v.y.powf(2.2), v.z.powf(2.2))
}

/// Computes the soft quadratic Bloom prefilter multiplier in `[0, 1]` for pixel luminance `luma`.
pub fn bloom_prefilter_weight(luma: f32, threshold: f32, knee: f32) -> f32 {
    let br = luma.max(0.0);
    if br <= 1e-5 {
        return 0.0;
    }
    let k = knee.max(1e-5);
    let soft = (br - threshold + k).clamp(0.0, 2.0 * k);
    let soft_quad = (soft * soft) / (4.0 * k + 1e-5);
    let contrib = soft_quad.max(br - threshold);
    (contrib / br).max(0.0)
}

/// Computes the Karis average inverse-luminance weight `1 / (1 + luma(rgb))` used on mip 0
/// to suppress single-pixel specular firefly flickering.
pub fn karis_average_weight(rgb: Vec3) -> f32 {
    let luma = rgb.max(Vec3::ZERO).dot(Vec3::new(0.2126, 0.7152, 0.0722));
    1.0 / (1.0 + luma)
}

/// Owns GPU pipelines, linear sampler, dummy black bloom texture, and uniform staging buffers
/// for `BloomPass` and `ToneMapCompositePass`.
pub struct PostProcessSystem {
    linear_sampler: wgpu::Sampler,
    _dummy_black_texture: wgpu::Texture,
    dummy_black_view: wgpu::TextureView,
    bloom_bgl: wgpu::BindGroupLayout,
    tonemap_bgl: wgpu::BindGroupLayout,
    downsample_pipeline: wgpu::RenderPipeline,
    upsample_pipeline: wgpu::RenderPipeline,
    tonemap_pipeline: wgpu::RenderPipeline,
    tonemap_format: wgpu::TextureFormat,
    /// Dedicated uniform buffer per downsample step (`0..MAX_BLOOM_MIPS`) so all steps can be
    /// encoded into a single `CommandEncoder` without overwriting each other's uniforms.
    downsample_uniforms: Vec<wgpu::Buffer>,
    /// Dedicated uniform buffer per upsample step (`0..MAX_BLOOM_MIPS`).
    upsample_uniforms: Vec<wgpu::Buffer>,
    /// Dedicated uniform buffer for the final ToneMap composite pass.
    tonemap_uniform_buf: wgpu::Buffer,
}

impl PostProcessSystem {
    /// Initializes Bloom downsample/upsample pipelines, ToneMap composite pipeline, and uniform buffers.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        output_format: wgpu::TextureFormat,
    ) -> Self {
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mojing.postprocess_linear_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // 1x1 black Rgba16Float fallback bound when Bloom is disabled or canvas < 16px.
        let dummy_black_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mojing.bloom_dummy_black_1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_COLOR_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let zero_f16 = [0u8; 8];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &dummy_black_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &zero_f16,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let dummy_black_view =
            dummy_black_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let uniform_size = NonZeroU64::new(std::mem::size_of::<PostProcessUniformGpu>() as u64);

        let bloom_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mojing.bloom_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: uniform_size,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let tonemap_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mojing.tonemap_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: uniform_size,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let bloom_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mojing.bloom_pipeline_layout"),
            bind_group_layouts: &[Some(&bloom_bgl)],
            immediate_size: 0,
        });
        let tonemap_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mojing.tonemap_pipeline_layout"),
            bind_group_layouts: &[Some(&tonemap_bgl)],
            immediate_size: 0,
        });

        let ds_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mojing.bloom_downsample_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                crate::include_wgsl!("post/bloom_downsample.wgsl").into(),
            ),
        });
        let us_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mojing.bloom_upsample_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                crate::include_wgsl!("post/bloom_upsample.wgsl").into(),
            ),
        });
        let tm_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mojing.tonemap_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::include_wgsl!("post/tonemap.wgsl").into()),
        });

        let downsample_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mojing.bloom_downsample_pipeline"),
            layout: Some(&bloom_pl),
            vertex: wgpu::VertexState {
                module: &ds_mod,
                entry_point: Some("vs_fullscreen"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &ds_mod,
                entry_point: Some("fs_downsample"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_COLOR_FORMAT,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        // Additive blending accumulates upsampled lower mip energy onto the sharper mip level.
        let additive_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::Zero,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let upsample_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mojing.bloom_upsample_pipeline"),
            layout: Some(&bloom_pl),
            vertex: wgpu::VertexState {
                module: &us_mod,
                entry_point: Some("vs_fullscreen"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &us_mod,
                entry_point: Some("fs_upsample"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: HDR_COLOR_FORMAT,
                    blend: Some(additive_blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let tonemap_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mojing.tonemap_composite_pipeline"),
            layout: Some(&tonemap_pl),
            vertex: wgpu::VertexState {
                module: &tm_mod,
                entry_point: Some("vs_fullscreen"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &tm_mod,
                entry_point: Some("fs_tonemap"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: output_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        let make_ubuf = |label: &str| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: std::mem::size_of::<PostProcessUniformGpu>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let downsample_uniforms = (0..MAX_BLOOM_MIPS)
            .map(|i| make_ubuf(&format!("mojing.bloom_ds_ubuf_{i}")))
            .collect();
        let upsample_uniforms = (0..MAX_BLOOM_MIPS)
            .map(|i| make_ubuf(&format!("mojing.bloom_us_ubuf_{i}")))
            .collect();
        let tonemap_uniform_buf = make_ubuf("mojing.tonemap_ubuf");

        Self {
            linear_sampler,
            _dummy_black_texture: dummy_black_texture,
            dummy_black_view,
            bloom_bgl,
            tonemap_bgl,
            downsample_pipeline,
            upsample_pipeline,
            tonemap_pipeline,
            tonemap_format: output_format,
            downsample_uniforms,
            upsample_uniforms,
            tonemap_uniform_buf,
        }
    }

    /// Encodes the physical Mipmap Bloom downsample + additive upsample chain into `encoder`.
    /// Returns `true` if Bloom executed (at least 1 mip level), `false` if bypassed.
    pub fn encode_bloom(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        targets: &RenderTargets,
        config: &RenderConfig,
    ) -> bool {
        let cfg = config.sanitized();
        if !cfg.bloom.enabled || targets.bloom_mips.is_empty() || cfg.bloom.intensity <= 0.0 {
            return false;
        }

        let mip_count = targets.bloom_mips.len();

        // 1. Progressive 13-tap Downsample chain: hdr_resolved -> mip[0] -> mip[1] -> ... -> mip[N-1]
        for mip_idx in 0..mip_count {
            let (src_view, src_w, src_h) = if mip_idx == 0 {
                (
                    &targets.hdr_resolved_view,
                    targets.key.width,
                    targets.key.height,
                )
            } else {
                let prev = &targets.bloom_mips[mip_idx - 1];
                (&prev.view, prev.width, prev.height)
            };

            let u = PostProcessUniformGpu {
                bloom_params: [
                    cfg.bloom.threshold,
                    cfg.bloom.knee,
                    cfg.bloom.intensity,
                    cfg.bloom.radius,
                ],
                tone_params: [cfg.exposure, cfg.tone_mapping as u32 as f32, 0.0, 1.0],
                texel_size: [
                    1.0 / src_w.max(1) as f32,
                    1.0 / src_h.max(1) as f32,
                    mip_idx as f32,
                    if mip_idx == 0 { 1.0 } else { 0.0 },
                ],
            };
            queue.write_buffer(
                &self.downsample_uniforms[mip_idx],
                0,
                bytemuck::bytes_of(&u),
            );

            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mojing.bloom_ds_bg"),
                layout: &self.bloom_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.downsample_uniforms[mip_idx].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                ],
            });

            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mojing.bloom_downsample_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.bloom_mips[mip_idx].view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.downsample_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }

        // 2. Progressive 9-tap Tent Additive Upsample chain: mip[N-1] -> mip[N-2] -> ... -> mip[0]
        for dst_idx in (0..mip_count.saturating_sub(1)).rev() {
            let src = &targets.bloom_mips[dst_idx + 1];
            let dst = &targets.bloom_mips[dst_idx];

            let u = PostProcessUniformGpu {
                bloom_params: [
                    cfg.bloom.threshold,
                    cfg.bloom.knee,
                    cfg.bloom.intensity,
                    cfg.bloom.radius,
                ],
                tone_params: [cfg.exposure, cfg.tone_mapping as u32 as f32, 0.0, 1.0],
                texel_size: [
                    1.0 / src.width.max(1) as f32,
                    1.0 / src.height.max(1) as f32,
                    (dst_idx + 1) as f32,
                    0.0,
                ],
            };
            queue.write_buffer(&self.upsample_uniforms[dst_idx], 0, bytemuck::bytes_of(&u));

            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mojing.bloom_us_bg"),
                layout: &self.bloom_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.upsample_uniforms[dst_idx].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&src.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                    },
                ],
            });

            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mojing.bloom_upsample_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &dst.view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&self.upsample_pipeline);
            pass.set_bind_group(0, &bg, &[]);
            pass.draw(0..3, 0..1);
        }

        true
    }

    /// Encodes `ToneMapCompositePass` from `targets.hdr_resolved_view` (+ optional `bloom_mips[0]`)
    /// into the display/headless `output_view` using `LoadOp::Clear(TRANSPARENT)` across the full target.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tonemap(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        targets: &RenderTargets,
        output_view: &wgpu::TextureView,
        config: &RenderConfig,
        bloom_active: bool,
    ) {
        self.encode_tonemap_with_options(
            device,
            queue,
            encoder,
            targets,
            output_view,
            config,
            bloom_active,
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            None,
        );
    }

    /// Encodes `ToneMapCompositePass` with configurable `load_op` (`Clear` vs `Load`) and optional
    /// physical-pixel [`ViewportRect`] (`set_viewport` + `set_scissor_rect`) for multi-viewport
    /// compositing without wiping earlier viewports.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_tonemap_with_options(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        targets: &RenderTargets,
        output_view: &wgpu::TextureView,
        config: &RenderConfig,
        bloom_active: bool,
        load_op: wgpu::LoadOp<wgpu::Color>,
        viewport: Option<ViewportRect>,
    ) {
        let cfg = config.sanitized();
        let bloom_view = if bloom_active && !targets.bloom_mips.is_empty() {
            &targets.bloom_mips[0].view
        } else {
            &self.dummy_black_view
        };

        let u = PostProcessUniformGpu {
            bloom_params: [
                cfg.bloom.threshold,
                cfg.bloom.knee,
                cfg.bloom.intensity,
                cfg.bloom.radius,
            ],
            tone_params: [
                cfg.exposure,
                cfg.tone_mapping as u32 as f32,
                if needs_manual_srgb(self.tonemap_format) {
                    1.0
                } else {
                    0.0
                },
                if bloom_active { 1.0 } else { 0.0 },
            ],
            texel_size: [
                1.0 / targets.key.width.max(1) as f32,
                1.0 / targets.key.height.max(1) as f32,
                0.0,
                0.0,
            ],
        };
        queue.write_buffer(&self.tonemap_uniform_buf, 0, bytemuck::bytes_of(&u));

        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mojing.tonemap_bg"),
            layout: &self.tonemap_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.tonemap_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&targets.hdr_resolved_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(bloom_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
            ],
        });

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mojing.tonemap_composite_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: output_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: load_op,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(vp) = viewport {
            pass.set_viewport(
                vp.x as f32,
                vp.y as f32,
                vp.width as f32,
                vp.height as f32,
                0.0,
                1.0,
            );
            pass.set_scissor_rect(vp.x, vp.y, vp.width, vp.height);
        }
        pass.set_pipeline(&self.tonemap_pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn postprocess_uniform_layout_matches_wgsl() {
        assert_eq!(std::mem::size_of::<PostProcessUniformGpu>(), 48);
        assert_eq!(std::mem::offset_of!(PostProcessUniformGpu, bloom_params), 0);
        assert_eq!(std::mem::offset_of!(PostProcessUniformGpu, tone_params), 16);
        assert_eq!(std::mem::offset_of!(PostProcessUniformGpu, texel_size), 32);
    }

    #[test]
    fn aces_and_agx_tone_mapping_are_bounded_and_monotonic() {
        let samples = [0.0_f32, 0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0];
        let mut prev_aces = -1.0_f32;
        let mut prev_agx = -1.0_f32;

        for &v in &samples {
            let a = aces_filmic_rgb(Vec3::splat(v));
            let g = agx_tonemap_rgb(Vec3::splat(v));

            assert!(a.x >= 0.0 && a.x <= 1.0 && a.is_finite());
            assert!(g.x >= 0.0 && g.x <= 1.0 && g.is_finite());
            assert!(
                a.x >= prev_aces - 1e-6,
                "ACES must be monotonic: {} < {}",
                a.x,
                prev_aces
            );
            assert!(
                g.x >= prev_agx - 1e-6,
                "AgX must be monotonic: {} < {}",
                g.x,
                prev_agx
            );
            prev_aces = a.x;
            prev_agx = g.x;
        }

        // Pure black stays near zero.
        assert!(aces_filmic_rgb(Vec3::ZERO).length() < 1e-5);
        assert!(agx_tonemap_rgb(Vec3::ZERO).length() < 1e-2);

        // Bright saturated red under AgX naturally desaturates toward white (G & B lift > 0.25).
        let bright_red = agx_tonemap_rgb(Vec3::new(20.0, 0.2, 0.2));
        assert!(bright_red.x > bright_red.y && bright_red.y > 0.25);
        assert!(bright_red.x <= 1.0 && bright_red.y <= 1.0 && bright_red.z <= 1.0);
    }

    #[test]
    fn linear_to_srgb_matches_iec_reference_and_swapchain_flag() {
        assert!((linear_to_srgb_channel(0.0) - 0.0).abs() < 1e-6);
        assert!((linear_to_srgb_channel(1.0) - 1.0).abs() < 1e-6);
        assert!((linear_to_srgb_channel(0.001) - 0.01292).abs() < 1e-5);
        assert!((linear_to_srgb_channel(0.21404114) - 0.5).abs() < 1e-3);

        // Hardware sRGB targets must NOT apply manual sRGB (zero double-gamma).
        assert!(!needs_manual_srgb(wgpu::TextureFormat::Bgra8UnormSrgb));
        assert!(!needs_manual_srgb(wgpu::TextureFormat::Rgba8UnormSrgb));
        // Linear UNORM swapchains MUST apply manual sRGB in tonemap.wgsl.
        assert!(needs_manual_srgb(wgpu::TextureFormat::Bgra8Unorm));
        assert!(needs_manual_srgb(wgpu::TextureFormat::Rgba8Unorm));
    }

    #[test]
    fn bloom_soft_threshold_and_karis_weight_prevent_fireflies() {
        let threshold = 1.0;
        let knee = 0.5;

        // Completely below soft knee -> zero contribution.
        assert_eq!(bloom_prefilter_weight(0.0, threshold, knee), 0.0);
        assert_eq!(bloom_prefilter_weight(0.49, threshold, knee), 0.0);

        // Strictly inside knee -> smooth non-zero transition.
        let w_mid = bloom_prefilter_weight(1.0, threshold, knee);
        assert!(w_mid > 0.0 && w_mid < 0.5);

        // Well above threshold + knee -> exact linear excess `(luma - threshold) / luma`.
        let luma = 3.0;
        let w_high = bloom_prefilter_weight(luma, threshold, knee);
        assert!((luma * w_high - (luma - threshold)).abs() < 1e-4);

        // Karis average suppresses extreme specular fireflies cleanly.
        let w_normal = karis_average_weight(Vec3::splat(1.0));
        let w_spike = karis_average_weight(Vec3::splat(1000.0));
        assert!((w_normal - 0.5).abs() < 1e-4);
        assert!(w_spike < 0.002 && w_spike > 0.0);
    }
}
