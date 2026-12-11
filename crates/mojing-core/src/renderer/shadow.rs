//! Directional Reverse-Z PCF soft shadow mapping (`FR-002`).
//!
//! Manages the primary directional light's `Depth32Float` Reverse-Z shadow map (`512..=4096`),
//! a `1x1` neutral fallback shadow texture (`depth = 0.0`, always lit under `GreaterEqual`),
//! texel-snapped orthographic light-space matrix construction, and depth-only render pipelines.

use std::num::NonZeroU64;

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::geometry::VertexPbr;
use crate::math::{look_at_rh, orthographic_reverse_z_rh};
use crate::resource::custom_material::CustomUniformBlock;

/// Configurable directional shadow map bounds, resolution, and Reverse-Z biases.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct DirectionalShadowConfig {
    /// Shadow map resolution in texels (`512`, `1024`, `2048`, or `4096`; default `2048`).
    pub map_size: u32,
    /// Left orthographic frustum bound in light space.
    pub left: f32,
    /// Right orthographic frustum bound in light space.
    pub right: f32,
    /// Bottom orthographic frustum bound in light space.
    pub bottom: f32,
    /// Top orthographic frustum bound in light space.
    pub top: f32,
    /// Near clip distance along light view ray (`> 0`).
    pub near: f32,
    /// Far clip distance along light view ray (`> near`).
    pub far: f32,
    /// Constant Reverse-Z depth bias added to the receiver reference depth to prevent acne.
    pub depth_bias: f32,
    /// Normal-offset bias expressed in shadow-map texels (scaled to world space on CPU).
    pub normal_bias: f32,
}

impl Default for DirectionalShadowConfig {
    fn default() -> Self {
        Self {
            map_size: 2048,
            left: -15.0,
            right: 15.0,
            bottom: -15.0,
            top: 15.0,
            near: 0.1,
            far: 60.0,
            depth_bias: 0.0005,
            normal_bias: 1.5,
        }
    }
}

impl DirectionalShadowConfig {
    /// Sanitizes `map_size` to `{512, 1024, 2048, 4096}`, ensures valid ordered ortho bounds,
    /// and clamps biases to finite non-negative numbers.
    pub fn sanitized(self) -> Self {
        let map_size = if self.map_size <= 512 {
            512
        } else if self.map_size <= 1024 {
            1024
        } else if self.map_size <= 2048 {
            2048
        } else {
            4096
        };
        let near = if self.near.is_finite() {
            self.near.max(0.01)
        } else {
            0.1
        };
        let far = if self.far.is_finite() {
            self.far.max(near + 1.0)
        } else {
            60.0_f32.max(near + 1.0)
        };
        let (left, right) =
            if self.left.is_finite() && self.right.is_finite() && self.right > self.left {
                (self.left, self.right)
            } else {
                (-15.0, 15.0)
            };
        let (bottom, top) =
            if self.bottom.is_finite() && self.top.is_finite() && self.top > self.bottom {
                (self.bottom, self.top)
            } else {
                (-15.0, 15.0)
            };
        let depth_bias = if self.depth_bias.is_finite() {
            self.depth_bias.max(0.0)
        } else {
            0.0005
        };
        let normal_bias = if self.normal_bias.is_finite() {
            self.normal_bias.max(0.0)
        } else {
            1.5
        };
        Self {
            map_size,
            left,
            right,
            bottom,
            top,
            near,
            far,
            depth_bias,
            normal_bias,
        }
    }
}

/// `@group(0) @binding(6)` — Directional shadow uniform buffer (`80` bytes, 16-byte WGSL aligned).
///
/// Matches `ShadowUniform` in `shaders/common/frame.wgsl`:
/// - `light_view_proj`: offset `0..64`
/// - `bias_params`:     offset `64..80` (`x = depth_bias`, `y = normal_bias_world`,
///                      `z = texel_size`, `w = shadow_enabled (0.0 | 1.0)`)
#[repr(C)]
#[derive(Debug, Copy, Clone, Pod, Zeroable)]
pub struct ShadowUniformGpu {
    /// Column-major Reverse-Z orthographic light-space view-projection matrix.
    pub light_view_proj: [[f32; 4]; 4],
    /// `x = depth_bias`, `y = world-space normal bias`, `z = 1.0 / map_size`, `w = enabled (0/1)`.
    pub bias_params: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<ShadowUniformGpu>() == 80);
    assert!(std::mem::offset_of!(ShadowUniformGpu, bias_params) == 64);
};

impl ShadowUniformGpu {
    /// Returns a neutral uniform with `shadow_enabled = 0.0` for unshadowed frames.
    pub fn disabled() -> Self {
        Self {
            light_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
            bias_params: [0.0, 0.0, 1.0, 0.0],
        }
    }
}

/// Computes a texel-snapped Reverse-Z orthographic `light_view_proj` matrix and world-space
/// texel size for a directional light pointing *toward* `direction_toward_light`.
///
/// Texel snapping aligns the light-space XY translation to integer multiples of the shadow-map
/// texel dimensions so moving `focus_center` never causes shadow edges to crawl or shimmer.
pub fn compute_directional_light_view_proj(
    direction_toward_light: Vec3,
    focus_center: Vec3,
    config: &DirectionalShadowConfig,
) -> (Mat4, f32) {
    let cfg = config.sanitized();
    let dir = direction_toward_light.normalize_or(Vec3::Y);
    // Avoid collinear `up` vector when the sun shines straight down (+Y / -Y).
    let up = if dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };

    let half_depth = 0.5 * (cfg.near + cfg.far);
    let eye = focus_center + dir * half_depth;
    let view = look_at_rh(eye, focus_center, up);
    let proj =
        orthographic_reverse_z_rh(cfg.left, cfg.right, cfg.bottom, cfg.top, cfg.near, cfg.far);

    let mut vp = proj * view;

    // Snap world origin in light NDC space to exact shadow-map texel centers so sub-texel
    // camera / focus movement only translates by whole texels (eliminating edge shimmer).
    let half_res = 0.5 * cfg.map_size as f32;
    let origin_ndc = vp * glam::Vec4::new(0.0, 0.0, 0.0, 1.0);
    let tx = origin_ndc.x * half_res;
    let ty = origin_ndc.y * half_res;
    let snap_dx = (tx.round() - tx) / half_res;
    let snap_dy = (ty.round() - ty) / half_res;
    vp = Mat4::from_translation(Vec3::new(snap_dx, snap_dy, 0.0)) * vp;

    let world_w = (cfg.right - cfg.left).abs();
    let world_h = (cfg.top - cfg.bottom).abs();
    let texel_world_size = world_w.max(world_h) / cfg.map_size as f32;
    (vp, texel_world_size)
}

/// GPU resource owner for directional Reverse-Z PCF shadow mapping.
pub struct ShadowSystem {
    /// Active shadow map resolution (`512 | 1024 | 2048 | 4096`).
    pub map_size: u32,
    /// Active `Depth32Float` shadow map texture.
    pub shadow_texture: wgpu::Texture,
    /// Depth view over `shadow_texture` (both `RENDER_ATTACHMENT` and `TEXTURE_BINDING`).
    pub shadow_view: wgpu::TextureView,
    /// `1x1` neutral `Depth32Float` texture cleared to `0.0` (always lit under `GreaterEqual`).
    pub dummy_shadow_texture: wgpu::Texture,
    /// View over `dummy_shadow_texture` bound when no shadow-casting light is active.
    pub dummy_shadow_view: wgpu::TextureView,
    /// Hardware comparison sampler (`CompareFunction::GreaterEqual`, linear filtering for PCF).
    pub comparison_sampler: wgpu::Sampler,
    /// `@group(0) @binding(6)` uniform buffer storing [`ShadowUniformGpu`].
    pub shadow_uniform_buf: wgpu::Buffer,
    /// Dedicated `@group(0)` bind group layout for `shadow_depth.wgsl` (`ShadowUniform` only).
    pub depth_group0_layout: wgpu::BindGroupLayout,
    /// `@group(0)` bind group binding `shadow_uniform_buf` for the shadow pass.
    pub depth_group0_bind_group: wgpu::BindGroup,
    /// `@group(0)` bind group for displaced PBR-Hook shadow pipelines (`shadow` + `frame` uniforms).
    pub depth_frame_group0_bind_group: wgpu::BindGroup,
    /// `@group(2)` bind group layout for PBR-Hook shadow pipelines (`CustomUniformBlock`).
    pub custom_shadow_group2_layout: wgpu::BindGroupLayout,
    /// Pipeline layout for displaced PBR-Hook shadow-depth shaders.
    pub custom_shadow_pipeline_layout: wgpu::PipelineLayout,
    /// Depth-only render pipeline for opaque meshes and instanced pools.
    pub opaque_pipeline: wgpu::RenderPipeline,
}

impl ShadowSystem {
    /// Depth attachment format shared by the shadow map and main scene Reverse-Z depth target.
    pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

    /// Helper creating a `size x size` `Depth32Float` shadow texture + view.
    fn create_depth_texture(
        device: &wgpu::Device,
        size: u32,
        label: &str,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Self::DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    }

    /// Initializes the shadow pipelines, `1x1` neutral fallback texture, comparison sampler, and
    /// initial `2048x2048` shadow map.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame_uniform_buf: &wgpu::Buffer,
        group2_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let initial_size = DirectionalShadowConfig::default().map_size;
        let (shadow_texture, shadow_view) =
            Self::create_depth_texture(device, initial_size, "mojing.directional_shadow_map");
        let (dummy_shadow_texture, dummy_shadow_view) =
            Self::create_depth_texture(device, 1, "mojing.dummy_shadow_map_1x1");

        // Clear the 1x1 fallback shadow texture to Reverse-Z far depth `0.0` so any comparison
        // (`depth_ref >= 0.0`) always evaluates to 1.0 (unshadowed).
        let mut init_encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mojing.dummy_shadow_init_encoder"),
        });
        {
            let _pass = init_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("mojing.dummy_shadow_clear_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &dummy_shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }
        queue.submit(std::iter::once(init_encoder.finish()));

        // Hardware comparison PCF sampler: in Reverse-Z, a receiver is lit when
        // `receiver_depth >= stored_occluder_depth` (closer to light = larger depth).
        let comparison_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mojing.shadow_comparison_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::GreaterEqual),
            ..Default::default()
        });

        let shadow_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.shadow_uniform_buf"),
            size: std::mem::size_of::<ShadowUniformGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &shadow_uniform_buf,
            0,
            bytemuck::bytes_of(&ShadowUniformGpu::disabled()),
        );

        let depth_group0_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mojing.shadow_depth_group0_layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<ShadowUniformGpu>() as u64
                        ),
                    },
                    count: None,
                }],
            });

        let depth_group0_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mojing.shadow_depth_group0_bg"),
            layout: &depth_group0_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: shadow_uniform_buf.as_entire_binding(),
            }],
        });

        let depth_frame_group0_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mojing.shadow_depth_frame_group0_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<ShadowUniformGpu>() as u64,
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::VERTEX,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });
        let depth_frame_group0_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mojing.shadow_depth_frame_group0_bg"),
            layout: &depth_frame_group0_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: shadow_uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: frame_uniform_buf.as_entire_binding(),
                },
            ],
        });
        let custom_shadow_group2_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("mojing.shadow_custom_group2_layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<CustomUniformBlock>() as u64,
                        ),
                    },
                    count: None,
                }],
            });
        let custom_shadow_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("mojing.shadow_custom_pipeline_layout"),
                bind_group_layouts: &[
                    Some(&depth_frame_group0_layout),
                    Some(group2_layout),
                    Some(&custom_shadow_group2_layout),
                ],
                immediate_size: 0,
            });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mojing.shadow_depth_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::include_wgsl!("shadow_depth.wgsl").into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mojing.shadow_depth_pipeline_layout"),
            bind_group_layouts: &[Some(&depth_group0_layout), Some(group2_layout)],
            immediate_size: 0,
        });

        let opaque_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mojing.shadow_depth_opaque_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(VertexPbr::buffer_layout())],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: Self::DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });

        Self {
            map_size: initial_size,
            shadow_texture,
            shadow_view,
            dummy_shadow_texture,
            dummy_shadow_view,
            comparison_sampler,
            shadow_uniform_buf,
            depth_group0_layout,
            depth_group0_bind_group,
            depth_frame_group0_bind_group,
            custom_shadow_group2_layout,
            custom_shadow_pipeline_layout,
            opaque_pipeline,
        }
    }

    /// Resizes the shadow map texture if `new_size` (after sanitization) differs from `self.map_size`.
    /// Returns `true` when recreated so `@group(0)` can rebind the new `shadow_view`.
    pub fn ensure_size(&mut self, device: &wgpu::Device, new_size: u32) -> bool {
        let sanitized = DirectionalShadowConfig {
            map_size: new_size,
            ..Default::default()
        }
        .sanitized()
        .map_size;
        if sanitized == self.map_size {
            return false;
        }
        let (tex, view) =
            Self::create_depth_texture(device, sanitized, "mojing.directional_shadow_map");
        self.map_size = sanitized;
        self.shadow_texture = tex;
        self.shadow_view = view;
        true
    }

    /// Uploads [`ShadowUniformGpu`] to the GPU uniform buffer.
    pub fn write_uniform(&self, queue: &wgpu::Queue, uniform: &ShadowUniformGpu) {
        queue.write_buffer(&self.shadow_uniform_buf, 0, bytemuck::bytes_of(uniform));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec4;

    #[test]
    fn shadow_config_sanitizes_map_size_and_bias() {
        let low = DirectionalShadowConfig {
            map_size: 128,
            depth_bias: -0.01,
            normal_bias: f32::NAN,
            near: -5.0,
            far: 0.0,
            ..Default::default()
        }
        .sanitized();
        assert_eq!(low.map_size, 512);
        assert_eq!(low.depth_bias, 0.0);
        assert!(low.normal_bias.is_finite() && low.normal_bias >= 0.0);
        assert!(low.near > 0.0 && low.far > low.near);

        assert_eq!(
            DirectionalShadowConfig {
                map_size: 1000,
                ..Default::default()
            }
            .sanitized()
            .map_size,
            1024
        );
        assert_eq!(
            DirectionalShadowConfig {
                map_size: 2048,
                ..Default::default()
            }
            .sanitized()
            .map_size,
            2048
        );
        assert_eq!(
            DirectionalShadowConfig {
                map_size: 8192,
                ..Default::default()
            }
            .sanitized()
            .map_size,
            4096
        );
    }

    #[test]
    fn directional_light_view_proj_maps_reverse_z_and_handles_vertical_sun() {
        let cfg = DirectionalShadowConfig {
            map_size: 2048,
            left: -10.0,
            right: 10.0,
            bottom: -10.0,
            top: 10.0,
            near: 1.0,
            far: 41.0,
            ..Default::default()
        };

        // Diagonal sun direction pointing toward light (+Y, +Z).
        let dir = Vec3::new(0.0, 1.0, 1.0).normalize();
        let (vp, texel_world) = compute_directional_light_view_proj(dir, Vec3::ZERO, &cfg);
        assert!((texel_world - (20.0 / 2048.0)).abs() < 1e-6);

        // Origin sits at midpoint of [near=1, far=41] -> z_ndc == 0.5.
        let center_clip = vp * Vec4::new(0.0, 0.0, 0.0, 1.0);
        let center_ndc = center_clip.truncate() / center_clip.w;
        assert!(
            (center_ndc.z - 0.5).abs() < 1e-4,
            "expected center z_ndc ~ 0.5, got {}",
            center_ndc.z
        );

        // Point closer to the sun (+dir * 20 -> at near plane) maps to Reverse-Z z_ndc == 1.0.
        let near_pt = dir * 20.0;
        let near_clip = vp * near_pt.extend(1.0);
        assert!((near_clip.z / near_clip.w - 1.0).abs() < 1e-4);

        // Point farther from the sun (-dir * 20 -> at far plane) maps to Reverse-Z z_ndc == 0.0.
        let far_pt = -dir * 20.0;
        let far_clip = vp * far_pt.extend(1.0);
        assert!((far_clip.z / far_clip.w - 0.0).abs() < 1e-4);

        // Strictly vertical sun (+Y and -Y) must not produce NaN or singular matrices.
        for vertical in [Vec3::Y, Vec3::NEG_Y] {
            let (v_vp, _) = compute_directional_light_view_proj(vertical, Vec3::ZERO, &cfg);
            assert!(v_vp.is_finite());
            assert!(v_vp.determinant().abs() > 1e-9);
        }
    }

    #[test]
    fn directional_light_view_proj_texel_snapping_stabilizes_subtexel_shifts() {
        let cfg = DirectionalShadowConfig {
            map_size: 1024,
            left: -16.0,
            right: 16.0,
            bottom: -16.0,
            top: 16.0,
            near: 0.5,
            far: 50.0,
            ..Default::default()
        };
        let dir = Vec3::new(0.4, 0.85, 0.35).normalize();
        let (vp0, texel_w) = compute_directional_light_view_proj(dir, Vec3::ZERO, &cfg);

        // Shift focus center by a tiny sub-texel offset; snapping keeps the shadow grid locked!
        let (vp1, _) = compute_directional_light_view_proj(
            dir,
            Vec3::new(0.25 * texel_w, 0.0, 0.15 * texel_w),
            &cfg,
        );

        let probe = Vec4::new(2.3, 1.1, -3.7, 1.0);
        let p0 = vp0 * probe;
        let p1 = vp1 * probe;
        let texel_x0 = (p0.x * 0.5 + 0.5) * cfg.map_size as f32;
        let texel_x1 = (p1.x * 0.5 + 0.5) * cfg.map_size as f32;
        let texel_y0 = (p0.y * 0.5 + 0.5) * cfg.map_size as f32;
        let texel_y1 = (p1.y * 0.5 + 0.5) * cfg.map_size as f32;

        // Fractional texel offsets must match (difference is an exact integer texel shift).
        let dx = (texel_x1 - texel_x0).round() - (texel_x1 - texel_x0);
        let dy = (texel_y1 - texel_y0).round() - (texel_y1 - texel_y0);
        assert!(dx.abs() < 1e-3, "sub-texel X crawl detected: {dx}");
        assert!(dy.abs() < 1e-3, "sub-texel Y crawl detected: {dy}");
    }

    #[test]
    fn shadow_uniform_layout_and_disabled_state() {
        let u = ShadowUniformGpu::disabled();
        assert_eq!(u.bias_params[3], 0.0);
        assert_eq!(std::mem::size_of::<ShadowUniformGpu>(), 80);
    }
}
