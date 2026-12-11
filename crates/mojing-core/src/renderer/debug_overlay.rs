//! Frozen-frustum wireframe debug overlay for visual verification of GPU frustum culling.
//!
//! When `Engine::set_freeze_culling_frustum(true)` is enabled, the engine freezes the active
//! camera's Reverse-Z frustum planes and `inv_view_proj` matrix so the user can move the camera
//! freely and observe culled vs. surviving instances from outside the frozen view volume.
//! [`DebugOverlay`] unprojects the 8 corners of that frozen NDC cube into world space and draws
//! its 12 edges (`LineList`, 24 vertices) with depth testing enabled against the Reverse-Z depth
//! buffer (`CompareFunction::GreaterEqual`, depth writes disabled).

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec4};

use crate::shader::ShaderRegistry;

/// Interleaved vertex layout consumed by `debug_lines.wgsl` (`@location(0)` pos, `@location(1)` color).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct LineVertexGpu {
    /// World-space 3D endpoint position.
    position: [f32; 3],
    /// Linear RGBA line color (alpha-blended over the scene).
    color: [f32; 4],
}

/// Lightweight wireframe debug overlay rendering the frozen culling frustum (12 edges = 24 vertices).
///
/// Shares the engine's `@group(0)` frame uniform bind group layout so line endpoints are projected
/// with the live camera's `view_proj` matrix while testing against the scene's Reverse-Z depth.
pub struct DebugOverlay {
    /// `LineList` pipeline for `sample_count = 1` HDR passes.
    pipeline_1x: wgpu::RenderPipeline,
    /// `LineList` pipeline for `sample_count = 4` MSAA HDR passes.
    pipeline_4x: wgpu::RenderPipeline,
    /// Fixed-size GPU vertex buffer holding up to [`Self::MAX_VERTICES`] line endpoints.
    vertex_buf: wgpu::Buffer,
}

impl DebugOverlay {
    /// 12 frustum edges (4 near + 4 far + 4 connecting rays) × 2 vertices per `LineList` segment.
    const MAX_VERTICES: usize = 24;

    /// Compiles `debug_lines.wgsl`, creates the `LineList` pipeline matching `color_format` and
    /// Reverse-Z `depth_format`, and allocates the 24-vertex GPU buffer.
    pub fn new(
        device: &wgpu::Device,
        shaders: &ShaderRegistry,
        group0_layout: &wgpu::BindGroupLayout,
        color_format: wgpu::TextureFormat,
        depth_format: wgpu::TextureFormat,
    ) -> Self {
        let wgsl = shaders
            .preprocess_source(
                "debug_lines.wgsl",
                crate::include_wgsl!("debug_lines.wgsl"),
                &[],
            )
            .expect("debug_lines.wgsl must preprocess cleanly");
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mojing.debug_lines_wgsl"),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mojing.debug_lines_pl"),
            bind_group_layouts: &[Some(group0_layout)],
            immediate_size: 0,
        });

        let attrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x4];
        let vlayout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<LineVertexGpu>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &attrs,
        };

        let make_pipeline = |sample_count: u32, label: &str| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &module,
                    entry_point: Some("vs_line"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    buffers: &[Some(vlayout.clone())],
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::LineList,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: depth_format,
                    // Do not pollute scene depth; test against existing Reverse-Z depth (`GreaterEqual`).
                    depth_write_enabled: Some(false),
                    depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: sample_count,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &module,
                    entry_point: Some("fs_line"),
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        let pipeline_1x = make_pipeline(1, "mojing.debug_lines_pipeline_1x");
        let pipeline_4x = make_pipeline(4, "mojing.debug_lines_pipeline_4x");

        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.debug_frustum_lines"),
            size: (Self::MAX_VERTICES * std::mem::size_of::<LineVertexGpu>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            pipeline_1x,
            pipeline_4x,
            vertex_buf,
        }
    }

    /// Recomputes and uploads the 12 frustum wireframe edges from a frozen Reverse-Z
    /// `inv_view_proj` matrix.
    ///
    /// Unprojects the 4 near-plane corners at Reverse-Z `z = 1.0` (cyan) and 4 far-plane corners
    /// clamped to `z = 0.002` (amber), linked by 4 sky-blue frustum rays. Clamping `z_far` slightly
    /// above `0.0` keeps the far rectangle finite and visually legible even for very large far
    /// clip distances (e.g., `50_000.0`).
    pub fn update_frustum(&self, queue: &wgpu::Queue, inv_view_proj: Mat4) {
        // Homogeneous inverse projection from WebGPU NDC ([-1, 1] x [-1, 1] x [0, 1]) to world space.
        let unproject = |x: f32, y: f32, z: f32| -> [f32; 3] {
            let p = inv_view_proj * Vec4::new(x, y, z, 1.0);
            let w = if p.w.abs() > 1e-6 { p.w } else { 1.0 };
            [p.x / w, p.y / w, p.z / w]
        };

        // Reverse-Z: near = 1.0, far clamp = 0.002 (visible frustum box even for huge far planes)
        let z_near = 1.0;
        let z_far = 0.002;
        let n0 = unproject(-1.0, -1.0, z_near);
        let n1 = unproject(1.0, -1.0, z_near);
        let n2 = unproject(1.0, 1.0, z_near);
        let n3 = unproject(-1.0, 1.0, z_near);

        let f0 = unproject(-1.0, -1.0, z_far);
        let f1 = unproject(1.0, -1.0, z_far);
        let f2 = unproject(1.0, 1.0, z_far);
        let f3 = unproject(-1.0, 1.0, z_far);

        // Color-code near plane (cyan), far plane (amber), and side rays (sky blue) for orientation clarity.
        let near_col = [0.2, 0.95, 0.85, 1.0];
        let far_col = [1.0, 0.65, 0.15, 0.95];
        let edge_col = [0.35, 0.85, 1.0, 0.95];

        let verts = [
            // Near plane (4 edges)
            LineVertexGpu {
                position: n0,
                color: near_col,
            },
            LineVertexGpu {
                position: n1,
                color: near_col,
            },
            LineVertexGpu {
                position: n1,
                color: near_col,
            },
            LineVertexGpu {
                position: n2,
                color: near_col,
            },
            LineVertexGpu {
                position: n2,
                color: near_col,
            },
            LineVertexGpu {
                position: n3,
                color: near_col,
            },
            LineVertexGpu {
                position: n3,
                color: near_col,
            },
            LineVertexGpu {
                position: n0,
                color: near_col,
            },
            // Far plane (4 edges)
            LineVertexGpu {
                position: f0,
                color: far_col,
            },
            LineVertexGpu {
                position: f1,
                color: far_col,
            },
            LineVertexGpu {
                position: f1,
                color: far_col,
            },
            LineVertexGpu {
                position: f2,
                color: far_col,
            },
            LineVertexGpu {
                position: f2,
                color: far_col,
            },
            LineVertexGpu {
                position: f3,
                color: far_col,
            },
            LineVertexGpu {
                position: f3,
                color: far_col,
            },
            LineVertexGpu {
                position: f0,
                color: far_col,
            },
            // Connecting rays (4 edges)
            LineVertexGpu {
                position: n0,
                color: edge_col,
            },
            LineVertexGpu {
                position: f0,
                color: edge_col,
            },
            LineVertexGpu {
                position: n1,
                color: edge_col,
            },
            LineVertexGpu {
                position: f1,
                color: edge_col,
            },
            LineVertexGpu {
                position: n2,
                color: edge_col,
            },
            LineVertexGpu {
                position: f2,
                color: edge_col,
            },
            LineVertexGpu {
                position: n3,
                color: edge_col,
            },
            LineVertexGpu {
                position: f3,
                color: edge_col,
            },
        ];
        queue.write_buffer(&self.vertex_buf, 0, bytemuck::cast_slice(&verts));
    }

    /// Records the non-indexed 24-vertex `LineList` draw call into the active `RenderPass`.
    pub fn draw<'a>(
        &'a self,
        pass: &mut wgpu::RenderPass<'a>,
        group0_bind_group: &'a wgpu::BindGroup,
        sample_count: u32,
    ) {
        let pipe = if sample_count >= 4 {
            &self.pipeline_4x
        } else {
            &self.pipeline_1x
        };
        pass.set_pipeline(pipe);
        pass.set_bind_group(0, group0_bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.draw(0..Self::MAX_VERTICES as u32, 0..1);
    }
}
