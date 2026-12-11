//! Lightweight, self-contained `wgpu 31` 2D UI render bridge for pure `egui 0.37` (Route A).
//!
//! Zero dependency on `egui-wgpu` or `eframe`: renders `egui::ClippedPrimitive` directly on
//! Mojing's `wgpu 31` device and binds Mojing's [`OffscreenTarget`] zero-copy.

use std::collections::HashMap;

use mojing::native::window::OverlayContext;

const EGUI_WGSL: &str = r#"
struct ScreenUniform {
    screen_size_in_points: vec2<f32>,
    is_srgb_target: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> u_screen: ScreenUniform;
@group(1) @binding(0) var t_tex: texture_2d<f32>;
@group(1) @binding(1) var s_tex: sampler;

struct VsIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

fn linear_to_srgb_channel(c: f32) -> f32 {
    if (c <= 0.0031308) {
        return c * 12.92;
    }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_channel(clamp(rgb.r, 0.0, 1.0)),
        linear_to_srgb_channel(clamp(rgb.g, 0.0, 1.0)),
        linear_to_srgb_channel(clamp(rgb.b, 0.0, 1.0)),
    );
}

fn srgb_to_linear_channel(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_channel(clamp(rgb.r, 0.0, 1.0)),
        srgb_to_linear_channel(clamp(rgb.g, 0.0, 1.0)),
        srgb_to_linear_channel(clamp(rgb.b, 0.0, 1.0)),
    );
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let x = 2.0 * in.pos.x / u_screen.screen_size_in_points.x - 1.0;
    let y = 1.0 - 2.0 * in.pos.y / u_screen.screen_size_in_points.y;
    out.clip_pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let tex = textureSample(t_tex, s_tex, in.uv);
    let tex_srgb = linear_to_srgb(tex.rgb);
    let out_srgb = vec4<f32>(tex_srgb * in.color.rgb, tex.a * in.color.a);
    if (u_screen.is_srgb_target != 0u) {
        return vec4<f32>(srgb_to_linear(out_srgb.rgb), out_srgb.a);
    }
    return out_srgb;
}
"#;

/// Converts an `egui` logical-point `clip_rect` into a clamped physical-pixel scissor rect.
pub fn compute_egui_scissor_rect(
    clip_rect: egui::Rect,
    pixels_per_point: f32,
    surface_w: u32,
    surface_h: u32,
) -> Option<[u32; 4]> {
    if surface_w == 0 || surface_h == 0 || !pixels_per_point.is_finite() || pixels_per_point <= 0.0
    {
        return None;
    }
    let min_x = (clip_rect.min.x * pixels_per_point)
        .round()
        .clamp(0.0, surface_w as f32) as u32;
    let min_y = (clip_rect.min.y * pixels_per_point)
        .round()
        .clamp(0.0, surface_h as f32) as u32;
    let max_x = (clip_rect.max.x * pixels_per_point)
        .round()
        .clamp(0.0, surface_w as f32) as u32;
    let max_y = (clip_rect.max.y * pixels_per_point)
        .round()
        .clamp(0.0, surface_h as f32) as u32;
    if max_x <= min_x || max_y <= min_y {
        return None;
    }
    Some([min_x, min_y, max_x - min_x, max_y - min_y])
}

/// Suppresses per-pixel offscreen texture reallocations during interactive splitter drags and
/// commits exact dimensions immediately on pointer release.
pub struct ResizeHysteresis {
    pub threshold_px: u32,
}

impl ResizeHysteresis {
    pub fn desired_resize(
        &self,
        current: (u32, u32),
        desired: (u32, u32),
        pointer_down: bool,
    ) -> Option<(u32, u32)> {
        let desired = (desired.0.max(1), desired.1.max(1));
        if desired == current {
            return None;
        }
        if !pointer_down
            || desired.0.abs_diff(current.0) >= self.threshold_px
            || desired.1.abs_diff(current.1) >= self.threshold_px
        {
            Some(desired)
        } else {
            None
        }
    }
}

/// Returns `true` when the cached `OffscreenTarget` generation differs from the live target.
#[inline]
pub fn needs_viewport_rebind(cached_generation: Option<u64>, target_generation: u64) -> bool {
    cached_generation != Some(target_generation)
}

#[repr(C)]
#[derive(Copy, Clone)]
struct ScreenUniform {
    screen_size_in_points: [f32; 2],
    is_srgb_target: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone)]
struct EguiVertexGpu {
    pos: [f32; 2],
    uv: [f32; 2],
    color: [u8; 4],
}

fn as_bytes<T>(slice: &[T]) -> &[u8] {
    // SAFETY: `ScreenUniform`, `EguiVertexGpu`, and `u32` are tightly packed `#[repr(C)]` PODs.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<u8>(), std::mem::size_of_val(slice)) }
}

struct TextureEntry {
    _texture: Option<wgpu::Texture>,
    bind_group: wgpu::BindGroup,
}

pub struct EguiWgpuBridge {
    pipeline: wgpu::RenderPipeline,
    screen_buffer: wgpu::Buffer,
    screen_bind_group: wgpu::BindGroup,
    texture_bgl: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    textures: HashMap<egui::TextureId, TextureEntry>,
    vertex_buffer: wgpu::Buffer,
    vertex_capacity: usize,
    index_buffer: wgpu::Buffer,
    index_capacity: usize,
    is_srgb_target: bool,
    pending_free: Vec<egui::TextureId>,
}

impl EguiWgpuBridge {
    pub fn new(device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mojing.egui_bridge_shader"),
            source: wgpu::ShaderSource::Wgsl(EGUI_WGSL.into()),
        });

        let screen_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mojing.egui_screen_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let texture_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mojing.egui_texture_bgl"),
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

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mojing.egui_pipeline_layout"),
            bind_group_layouts: &[Some(&screen_bgl), Some(&texture_bgl)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mojing.egui_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: std::mem::size_of::<EguiVertexGpu>() as u64,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 0,
                            shader_location: 0,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x2,
                            offset: 8,
                            shader_location: 1,
                        },
                        wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Unorm8x4,
                            offset: 16,
                            shader_location: 2,
                        },
                    ],
                })],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let screen_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.egui_screen_uniform"),
            size: std::mem::size_of::<ScreenUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let screen_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mojing.egui_screen_bg"),
            layout: &screen_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: screen_buffer.as_entire_binding(),
            }],
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mojing.egui_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let vertex_capacity = 4096;
        let index_capacity = 8192;
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.egui_vb"),
            size: (vertex_capacity * std::mem::size_of::<EguiVertexGpu>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.egui_ib"),
            size: (index_capacity * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            pipeline,
            screen_buffer,
            screen_bind_group,
            texture_bgl,
            sampler,
            textures: HashMap::new(),
            vertex_buffer,
            vertex_capacity,
            index_buffer,
            index_capacity,
            is_srgb_target: surface_format.remove_srgb_suffix() != surface_format,
            pending_free: Vec::new(),
        }
    }

    pub fn bind_user_texture(
        &mut self,
        device: &wgpu::Device,
        id: egui::TextureId,
        view: &wgpu::TextureView,
    ) {
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mojing.egui_user_tex_bg"),
            layout: &self.texture_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });
        self.textures.insert(
            id,
            TextureEntry {
                _texture: None,
                bind_group,
            },
        );
    }

    pub fn apply_textures_delta(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut delta: egui::TexturesDelta,
    ) {
        for (id, image_deltas) in &delta.set {
            for image_delta in image_deltas {
                let egui::ImageData::Color(color_img) = &image_delta.image;
                let [w, h] = color_img.size;
                let rgba: Vec<u8> = color_img.pixels.iter().flat_map(|c| c.to_array()).collect();

                if let Some([x, y]) = image_delta.pos
                    && let Some(entry) = self.textures.get(id)
                    && let Some(tex) = &entry._texture
                {
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d {
                                x: x as u32,
                                y: y as u32,
                                z: 0,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        &rgba,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(4 * w as u32),
                            rows_per_image: Some(h as u32),
                        },
                        wgpu::Extent3d {
                            width: w as u32,
                            height: h as u32,
                            depth_or_array_layers: 1,
                        },
                    );
                    continue;
                }

                let tex = device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("mojing.egui_managed_tex"),
                    size: wgpu::Extent3d {
                        width: w as u32,
                        height: h as u32,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8UnormSrgb,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    &rgba,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(4 * w as u32),
                        rows_per_image: Some(h as u32),
                    },
                    wgpu::Extent3d {
                        width: w as u32,
                        height: h as u32,
                        depth_or_array_layers: 1,
                    },
                );
                let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
                let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("mojing.egui_managed_tex_bg"),
                    layout: &self.texture_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&view),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::Sampler(&self.sampler),
                        },
                    ],
                });
                self.textures.insert(
                    *id,
                    TextureEntry {
                        _texture: Some(tex),
                        bind_group,
                    },
                );
            }
        }

        // Defer freeing textures until after this frame's `render()` records draw commands.
        self.pending_free.extend(delta.free.drain());
        delta.clear();
    }

    pub fn free_pending_textures(&mut self) {
        for id in self.pending_free.drain(..) {
            self.textures.remove(&id);
        }
    }

    pub fn render(
        &mut self,
        ctx: &mut OverlayContext<'_>,
        primitives: &[egui::ClippedPrimitive],
        pixels_per_point: f32,
    ) {
        let mut vertices = Vec::<EguiVertexGpu>::new();
        let mut indices = Vec::<u32>::new();
        struct DrawCmd {
            scissor: [u32; 4],
            texture_id: egui::TextureId,
            index_start: u32,
            index_end: u32,
            base_vertex: i32,
        }
        let mut draws = Vec::<DrawCmd>::new();

        for prim in primitives {
            let egui::epaint::Primitive::Mesh(mesh) = &prim.primitive else {
                continue;
            };
            if mesh.vertices.is_empty() || mesh.indices.is_empty() {
                continue;
            }
            let Some(scissor) =
                compute_egui_scissor_rect(prim.clip_rect, pixels_per_point, ctx.width, ctx.height)
            else {
                continue;
            };
            let base_vertex = vertices.len() as i32;
            let index_start = indices.len() as u32;
            vertices.extend(mesh.vertices.iter().map(|v| EguiVertexGpu {
                pos: [v.pos.x, v.pos.y],
                uv: [v.uv.x, v.uv.y],
                color: v.color.to_array(),
            }));
            indices.extend_from_slice(&mesh.indices);
            let index_end = indices.len() as u32;
            draws.push(DrawCmd {
                scissor,
                texture_id: mesh.texture_id,
                index_start,
                index_end,
                base_vertex,
            });
        }

        if vertices.len() > self.vertex_capacity {
            self.vertex_capacity = vertices.len().next_power_of_two();
            self.vertex_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mojing.egui_vb"),
                size: (self.vertex_capacity * std::mem::size_of::<EguiVertexGpu>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if indices.len() > self.index_capacity {
            self.index_capacity = indices.len().next_power_of_two();
            self.index_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mojing.egui_ib"),
                size: (self.index_capacity * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }

        let uniform = ScreenUniform {
            screen_size_in_points: [
                ctx.width as f32 / pixels_per_point,
                ctx.height as f32 / pixels_per_point,
            ],
            is_srgb_target: u32::from(self.is_srgb_target),
            _pad: 0,
        };
        ctx.queue
            .write_buffer(&self.screen_buffer, 0, as_bytes(&[uniform]));
        if !vertices.is_empty() {
            ctx.queue
                .write_buffer(&self.vertex_buffer, 0, as_bytes(&vertices));
        }
        if !indices.is_empty() {
            ctx.queue
                .write_buffer(&self.index_buffer, 0, as_bytes(&indices));
        }

        let mut pass = ctx.encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("mojing.egui_render_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: ctx.view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: ctx.load_op(),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.screen_bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint32);

        for draw in draws {
            if let Some(tex) = self.textures.get(&draw.texture_id) {
                pass.set_scissor_rect(
                    draw.scissor[0],
                    draw.scissor[1],
                    draw.scissor[2],
                    draw.scissor[3],
                );
                pass.set_bind_group(1, &tex.bind_group, &[]);
                pass.draw_indexed(draw.index_start..draw.index_end, draw.base_vertex, 0..1);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn egui_scissor_rect_clamps_to_surface_and_skips_empty_clips() {
        let rect = egui::Rect::from_min_max(egui::pos2(-10.0, 5.0), egui::pos2(600.0, 100.0));
        assert_eq!(
            compute_egui_scissor_rect(rect, 2.0, 1000, 500),
            Some([0, 10, 1000, 190])
        );
        let outside = egui::Rect::from_min_max(egui::pos2(600.0, 0.0), egui::pos2(700.0, 50.0));
        assert_eq!(compute_egui_scissor_rect(outside, 2.0, 1000, 500), None);
    }

    #[test]
    fn viewport_resize_hysteresis_avoids_jitter_and_commits_on_release() {
        let h = ResizeHysteresis { threshold_px: 16 };
        assert_eq!(h.desired_resize((800, 600), (806, 604), true), None);
        assert_eq!(
            h.desired_resize((800, 600), (824, 604), true),
            Some((824, 604))
        );
        assert_eq!(
            h.desired_resize((800, 600), (806, 604), false),
            Some((806, 604))
        );
    }

    #[test]
    fn viewport_texture_rebinds_when_target_generation_increments() {
        assert!(needs_viewport_rebind(None, 0));
        assert!(!needs_viewport_rebind(Some(0), 0));
        assert!(needs_viewport_rebind(Some(0), 1));
    }
}
