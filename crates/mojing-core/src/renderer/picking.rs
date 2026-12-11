//! On-demand O(1) GPU ID-Buffer single-pixel & marquee picking (`FR-002`, `NFR-001`).
//!
//! Renders visible pickable standard meshes and GPU-culled `InstancedPool`s into an offscreen
//! `Rg32Uint` (`r = node_id`, `g = instance_id`; `[0, 0]` = background) + Reverse-Z `Depth32Float`
//! picking target, copies only the requested `1×1` pixel or clamped `w × h` marquee region to a
//! 256-byte row-aligned `MAP_READ` staging buffer, reconstructs world-space hit positions from
//! Reverse-Z depth, and deduplicates marquee `(node_id, instance_id)` hits in Rust.

use std::collections::HashSet;

use glam::{Mat4, Vec3, Vec4};

use crate::geometry::VertexPbr;

/// WebGPU mandatory row alignment for `copy_texture_to_buffer` (`256` bytes).
pub const COPY_BYTES_PER_ROW_ALIGNMENT: u32 = 256;

/// Pixel stride of the `Rgba32Uint` GPU picking buffer (`16` bytes: `[node_id, instance_id, depth_bits, 0]`).
pub const PICK_BYTES_PER_PIXEL: u32 = 16;

/// Single-pixel GPU picking result returned by `Engine::pick_pixel`.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct GpuPickHit {
    /// Client node ID (for standard meshes) or pool client ID (for `InstancedPool` instances).
    pub node_id: u32,
    /// `0` for standard meshes, or the `0`-based instance index inside an `InstancedPool`.
    pub instance_id: u32,
    /// World-space 3D position reconstructed from the Reverse-Z picking depth buffer.
    pub world_position: Vec3,
}

/// Unique `(node_id, instance_id)` pair returned by marquee `pick_rect`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct GpuPickId {
    /// Client node ID or `InstancedPool` client ID.
    pub node_id: u32,
    /// `0` for standard meshes or instance index for `InstancedPool`.
    pub instance_id: u32,
}

/// Computes the 256-byte-aligned row stride required by `wgpu::CommandEncoder::copy_texture_to_buffer`.
#[inline]
pub fn aligned_bytes_per_row(width: u32, bytes_per_pixel: u32) -> u32 {
    let unaligned = width.saturating_mul(bytes_per_pixel);
    (unaligned + COPY_BYTES_PER_ROW_ALIGNMENT - 1) & !(COPY_BYTES_PER_ROW_ALIGNMENT - 1)
}

/// Clamps a requested picking rectangle `(x, y, w, h)` strictly inside `[0, vw) × [0, vh)`.
/// Returns `None` if the clamped region is empty or out of bounds.
#[inline]
pub fn clamp_pick_rect(
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    viewport_w: u32,
    viewport_h: u32,
) -> Option<(u32, u32, u32, u32)> {
    if w == 0 || h == 0 || x >= viewport_w || y >= viewport_h {
        return None;
    }
    let cw = w.min(viewport_w - x);
    let ch = h.min(viewport_h - y);
    if cw == 0 || ch == 0 {
        None
    } else {
        Some((x, y, cw, ch))
    }
}

/// Strips 256-byte row padding from a mapped `Rgba32Uint` (`16` B/pixel) or `Rg32Uint` (`8` B/pixel)
/// picking buffer, filters out background pixels (`node_id == 0`), and returns deduplicated sorted [`GpuPickId`]s.
pub fn extract_unique_ids_from_padded_rows(
    padded_bytes: &[u8],
    width: u32,
    height: u32,
    bytes_per_row: u32,
    bytes_per_pixel: u32,
) -> Vec<GpuPickId> {
    let bpp = bytes_per_pixel.max(8) as usize;
    let bpr = bytes_per_row as usize;
    let mut unique = HashSet::new();
    for row in 0..height as usize {
        let row_start = row * bpr;
        for col in 0..width as usize {
            let off = row_start + col * bpp;
            if off + 8 > padded_bytes.len() {
                break;
            }
            let node_id = u32::from_le_bytes(padded_bytes[off..off + 4].try_into().unwrap());
            if node_id == 0 {
                continue;
            }
            let instance_id =
                u32::from_le_bytes(padded_bytes[off + 4..off + 8].try_into().unwrap());
            unique.insert(GpuPickId {
                node_id,
                instance_id,
            });
        }
    }
    let mut out: Vec<GpuPickId> = unique.into_iter().collect();
    out.sort_unstable();
    out
}

/// Reconstructs a world-space 3D position from screen pixel `(px, py)` (top-left origin),
/// viewport `(width, height)`, Reverse-Z depth `depth_z` (`1.0` near, `0.0` far), and camera `inv_view_proj`.
pub fn reconstruct_world_position(
    px: u32,
    py: u32,
    width: u32,
    height: u32,
    depth_z: f32,
    inv_view_proj: Mat4,
) -> Vec3 {
    let w = width.max(1) as f32;
    let h = height.max(1) as f32;
    let ndc_x = ((px as f32 + 0.5) / w) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((py as f32 + 0.5) / h) * 2.0;
    let clip = Vec4::new(ndc_x, ndc_y, depth_z, 1.0);
    let world_h = inv_view_proj * clip;
    if world_h.w.abs() > 1e-7 {
        world_h.truncate() / world_h.w
    } else {
        world_h.truncate()
    }
}

/// Owns offscreen `Rgba32Uint` + `Depth32Float` picking targets and the minimal ID-writing pipeline.
pub struct GpuPickingSystem {
    /// `Rgba32Uint` + `Depth32Float` Reverse-Z render pipeline sharing `@group(0)` and `@group(2)`.
    pub pipeline: wgpu::RenderPipeline,
    width: u32,
    height: u32,
    id_texture: Option<wgpu::Texture>,
    id_view: Option<wgpu::TextureView>,
    depth_texture: Option<wgpu::Texture>,
    depth_view: Option<wgpu::TextureView>,
}

impl GpuPickingSystem {
    /// Color attachment format storing `[node_id, instance_id, depth_bits, 0]` (`16` bytes/pixel).
    pub const ID_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Uint;
    /// Reverse-Z depth attachment format (`Depth32Float`, `GreaterEqual`).
    pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

    /// Compiles `picking.wgsl` and creates the `Rgba32Uint` + Reverse-Z `Depth32Float` pipeline.
    pub fn new(
        device: &wgpu::Device,
        group0_layout: &wgpu::BindGroupLayout,
        group2_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mojing.picking_wgsl"),
            source: wgpu::ShaderSource::Wgsl(crate::include_wgsl!("picking.wgsl").into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mojing.picking_pipeline_layout"),
            bind_group_layouts: &[Some(group0_layout), Some(group2_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("mojing.picking_pipeline"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_pick"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(VertexPbr::buffer_layout())],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None, // Allow picking double-sided meshes cleanly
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
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_pick"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: Self::ID_FORMAT,
                    blend: None, // Integer textures do not support blending
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });

        Self {
            pipeline,
            width: 0,
            height: 0,
            id_texture: None,
            id_view: None,
            depth_texture: None,
            depth_view: None,
        }
    }

    /// Lazily allocates or resizes the offscreen picking textures to `(width, height)`.
    pub fn ensure_targets(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        if width == 0 || height == 0 {
            self.width = 0;
            self.height = 0;
            self.id_texture = None;
            self.id_view = None;
            self.depth_texture = None;
            self.depth_view = None;
            return;
        }
        if self.width == width && self.height == height && self.id_texture.is_some() {
            return;
        }
        let id_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mojing.picking_id_rgba32uint"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Self::ID_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let id_view = id_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mojing.picking_depth_reverse_z"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Self::DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        self.width = width;
        self.height = height;
        self.id_texture = Some(id_tex);
        self.id_view = Some(id_view);
        self.depth_texture = Some(depth_tex);
        self.depth_view = Some(depth_view);
    }

    /// Returns references to `(id_texture, id_view, depth_texture, depth_view)` if allocated.
    pub fn targets(
        &self,
    ) -> Option<(
        &wgpu::Texture,
        &wgpu::TextureView,
        &wgpu::Texture,
        &wgpu::TextureView,
    )> {
        Some((
            self.id_texture.as_ref()?,
            self.id_view.as_ref()?,
            self.depth_texture.as_ref()?,
            self.depth_view.as_ref()?,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{look_at_rh, perspective_reverse_z_rh};

    #[test]
    fn aligned_bytes_per_row_and_clamp_rect_handle_edge_cases() {
        assert_eq!(aligned_bytes_per_row(1, 8), 256);
        assert_eq!(aligned_bytes_per_row(32, 8), 256);
        assert_eq!(aligned_bytes_per_row(33, 8), 512);
        assert_eq!(aligned_bytes_per_row(1, 4), 256);

        assert_eq!(clamp_pick_rect(100, 10, 5, 5, 100, 100), None);
        assert_eq!(clamp_pick_rect(10, 100, 5, 5, 100, 100), None);
        assert_eq!(clamp_pick_rect(10, 10, 0, 5, 100, 100), None);
        assert_eq!(clamp_pick_rect(10, 10, 5, 0, 100, 100), None);
        assert_eq!(
            clamp_pick_rect(90, 85, 50, 40, 100, 100),
            Some((90, 85, 10, 15))
        );
        assert_eq!(
            clamp_pick_rect(10, 20, 30, 40, 100, 100),
            Some((10, 20, 30, 40))
        );
    }

    #[test]
    fn extract_unique_ids_from_padded_rows_strips_padding_and_deduplicates() {
        let w = 3u32;
        let h = 2u32;
        let bpr = aligned_bytes_per_row(w, 8);
        assert_eq!(bpr, 256);
        // Fill with 0xFF garbage so any padding read-through would pollute results!
        let mut buf = vec![0xFFu8; (bpr * h) as usize];

        let write_px = |buf: &mut [u8], x: u32, y: u32, node: u32, inst: u32| {
            let off = (y * bpr + x * 8) as usize;
            buf[off..off + 4].copy_from_slice(&node.to_le_bytes());
            buf[off + 4..off + 8].copy_from_slice(&inst.to_le_bytes());
        };
        // Row 0: background, (10, 42), (10, 42) duplicate
        write_px(&mut buf, 0, 0, 0, 0);
        write_px(&mut buf, 1, 0, 10, 42);
        write_px(&mut buf, 2, 0, 10, 42);
        // Row 1: (10, 99), (7, 0), background
        write_px(&mut buf, 0, 1, 10, 99);
        write_px(&mut buf, 1, 1, 7, 0);
        write_px(&mut buf, 2, 1, 0, 0);

        let ids = extract_unique_ids_from_padded_rows(&buf, w, h, bpr, 8);
        assert_eq!(
            ids,
            vec![
                GpuPickId {
                    node_id: 7,
                    instance_id: 0
                },
                GpuPickId {
                    node_id: 10,
                    instance_id: 42
                },
                GpuPickId {
                    node_id: 10,
                    instance_id: 99
                },
            ]
        );
    }

    #[test]
    fn reconstruct_world_pos_from_reverse_z_depth_is_accurate() {
        let w = 800u32;
        let h = 600u32;
        let view = look_at_rh(Vec3::new(0.0, 2.0, 8.0), Vec3::ZERO, Vec3::Y);
        let proj = perspective_reverse_z_rh(45.0_f32.to_radians(), w as f32 / h as f32, 0.1, 200.0);
        let vp = proj * view;
        let inv_vp = vp.inverse();

        let world_in = Vec3::new(1.5, -0.75, -2.2);
        let clip = vp * world_in.extend(1.0);
        let ndc = clip.truncate() / clip.w;
        let px = ((ndc.x * 0.5 + 0.5) * w as f32).floor() as u32;
        let py = ((0.5 - ndc.y * 0.5) * h as f32).floor() as u32;

        // Re-project the exact pixel center at the same Reverse-Z depth to verify round-trip.
        let center_ndc_x = (px as f32 + 0.5) / w as f32 * 2.0 - 1.0;
        let center_ndc_y = 1.0 - (py as f32 + 0.5) / h as f32 * 2.0;
        let expected_h = inv_vp * Vec4::new(center_ndc_x, center_ndc_y, ndc.z, 1.0);
        let expected = expected_h.truncate() / expected_h.w;

        let got = reconstruct_world_position(px, py, w, h, ndc.z, inv_vp);
        assert!(
            (got - expected).length() < 1e-5,
            "reconstructed {got:?} != expected {expected:?}"
        );
        // Should also be very close (within 1 pixel footprint) to `world_in`.
        assert!((got - world_in).length() < 0.05);
    }
}
