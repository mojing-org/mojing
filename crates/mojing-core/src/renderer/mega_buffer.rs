//! Unified GPU geometry pool (`MegaBuffer`) for zero-rebind vertex and index sub-allocation.
//!
//! Rather than allocating a separate vertex and index `wgpu::Buffer` per mesh, every geometry
//! uploaded to the engine is bump-allocated into two contiguous GPU buffers: one for packed
//! [`VertexPbr`] vertices and one for `u32` indices.
//!
//! # Benefits
//! - **Single buffer bind per pass**: The render pass binds `vertex_buffer()` and `index_buffer()`
//!   once and draws arbitrary standard meshes or GPU-driven `InstancedPool`s by varying
//!   `first_index` and `base_vertex`.
//! - **Indirect-draw compatibility**: Each [`GeometrySlice`] maps directly onto
//!   `DrawIndexedIndirectArgs` (`index_count`, `first_index`, `base_vertex`, with `first_instance`
//!   supplied per draw), enabling compute shaders to emit indirect draw commands without touching
//!   vertex/index bindings.
//! - **Stable offsets across growth**: When capacity is exceeded, buffers grow geometrically (2×)
//!   and existing data is copied GPU-side via `copy_buffer_to_buffer`, preserving every previously
//!   issued [`GeometrySlice`].

use crate::geometry::{GeometryData, VertexPbr};
use crate::math::{Aabb, BoundingSphere};

/// Sub-allocated geometry range inside [`MegaBuffer`], directly compatible with
/// `DrawIndexedIndirectArgs`.
///
/// Offsets remain valid across [`MegaBuffer`] growth because existing vertex and index data is
/// preserved verbatim at offset `0` during GPU-side buffer reallocation.
#[derive(Debug, Copy, Clone)]
pub struct GeometrySlice {
    /// Signed vertex offset added to each fetched index (`DrawIndexedIndirectArgs::base_vertex`).
    pub base_vertex: i32,
    /// Number of [`VertexPbr`] vertices belonging to this mesh.
    pub vertex_count: u32,
    /// Starting index offset into the unified `u32` index buffer (`DrawIndexedIndirectArgs::first_index`).
    pub first_index: u32,
    /// Number of indices to draw (`DrawIndexedIndirectArgs::index_count`).
    pub index_count: u32,
    /// Local-space axis-aligned bounding box computed from vertex positions.
    pub aabb: Aabb,
    /// Local-space bounding sphere used for transparent depth sorting and GPU frustum culling.
    pub bounding_sphere: BoundingSphere,
}

/// Unified GPU vertex and index pool backing all standard meshes and GPU-driven instanced pools.
///
/// Uses bump-pointer sub-allocation (`vertex_cursor` / `index_cursor`) with geometric doubling
/// on overflow. Both buffers include `COPY_SRC | COPY_DST` usages so growth happens purely on the
/// GPU without retaining CPU-side shadow copies of uploaded geometry.
pub struct MegaBuffer {
    /// Unified [`VertexPbr`] vertex buffer (`VERTEX | COPY_DST | COPY_SRC`).
    vertex_buffer: wgpu::Buffer,
    /// Unified `u32` index buffer (`INDEX | COPY_DST | COPY_SRC`).
    index_buffer: wgpu::Buffer,
    /// Allocated capacity in number of vertices.
    vertex_capacity: u32,
    /// Allocated capacity in number of `u32` indices.
    index_capacity: u32,
    /// Next free vertex slot (monotonic bump cursor).
    vertex_cursor: u32,
    /// Next free index slot (monotonic bump cursor).
    index_cursor: u32,
}

impl MegaBuffer {
    /// Initial vertex pool capacity (~1 MiB for 64-byte [`VertexPbr`] vertices).
    const INITIAL_VERTICES: u32 = 16_384;
    /// Initial index pool capacity (256 KiB of `u32` indices).
    const INITIAL_INDICES: u32 = 65_536;

    /// Allocates a new `MegaBuffer` pre-sized to `Self::INITIAL_VERTICES` (`16_384`) and
    /// `Self::INITIAL_INDICES` (`65_536`).
    pub fn new(device: &wgpu::Device) -> Self {
        let vertex_buffer = Self::alloc_vertex_buffer(device, Self::INITIAL_VERTICES);
        let index_buffer = Self::alloc_index_buffer(device, Self::INITIAL_INDICES);
        Self {
            vertex_buffer,
            index_buffer,
            vertex_capacity: Self::INITIAL_VERTICES,
            index_capacity: Self::INITIAL_INDICES,
            vertex_cursor: 0,
            index_cursor: 0,
        }
    }

    /// Creates a GPU vertex buffer sized for `capacity` [`VertexPbr`] elements.
    ///
    /// Includes `COPY_SRC` so future reallocations can copy existing vertices GPU-to-GPU.
    fn alloc_vertex_buffer(device: &wgpu::Device, capacity: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.mega_vertex_buffer"),
            size: (capacity as u64) * (std::mem::size_of::<VertexPbr>() as u64),
            usage: wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Creates a GPU index buffer sized for `capacity` `u32` indices.
    ///
    /// Includes `COPY_SRC` so future reallocations can copy existing indices GPU-to-GPU.
    fn alloc_index_buffer(device: &wgpu::Device, capacity: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.mega_index_buffer"),
            size: (capacity as u64) * (std::mem::size_of::<u32>() as u64),
            usage: wgpu::BufferUsages::INDEX
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Ensures the vertex and index pools can accommodate `extra_verts` and `extra_indices`.
    ///
    /// When either pool overflows, allocates a new buffer with power-of-two growth, records a
    /// GPU-side `copy_buffer_to_buffer` of the live `[0..cursor)` prefix, and submits immediately
    /// so subsequent `queue.write_buffer` uploads land in the new backing buffers in order.
    fn ensure_capacity(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        extra_verts: u32,
        extra_indices: u32,
    ) {
        let needed_verts = self.vertex_cursor.saturating_add(extra_verts);
        let needed_indices = self.index_cursor.saturating_add(extra_indices);

        let grow_verts = needed_verts > self.vertex_capacity;
        let grow_indices = needed_indices > self.index_capacity;
        if !grow_verts && !grow_indices {
            return;
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mojing.mega_buffer_grow"),
        });

        if grow_verts {
            let mut new_cap = self.vertex_capacity.max(1);
            while new_cap < needed_verts {
                new_cap = new_cap.saturating_mul(2);
            }
            let new_buf = Self::alloc_vertex_buffer(device, new_cap);
            let copy_bytes =
                (self.vertex_cursor as u64) * (std::mem::size_of::<VertexPbr>() as u64);
            if copy_bytes > 0 {
                // Preserve [0..vertex_cursor) at offset 0 so all issued `base_vertex` slices remain valid.
                encoder.copy_buffer_to_buffer(&self.vertex_buffer, 0, &new_buf, 0, copy_bytes);
            }
            self.vertex_buffer = new_buf;
            self.vertex_capacity = new_cap;
        }

        if grow_indices {
            let mut new_cap = self.index_capacity.max(1);
            while new_cap < needed_indices {
                new_cap = new_cap.saturating_mul(2);
            }
            let new_buf = Self::alloc_index_buffer(device, new_cap);
            let copy_bytes = (self.index_cursor as u64) * (std::mem::size_of::<u32>() as u64);
            if copy_bytes > 0 {
                // Preserve [0..index_cursor) at offset 0 so all issued `first_index` slices remain valid.
                encoder.copy_buffer_to_buffer(&self.index_buffer, 0, &new_buf, 0, copy_bytes);
            }
            self.index_buffer = new_buf;
            self.index_capacity = new_cap;
        }

        // Submit the copy before returning so the caller's `queue.write_buffer` writes to the
        // grown buffer strictly after the prefix copy has been scheduled.
        queue.submit(std::iter::once(encoder.finish()));
    }

    /// Appends mesh `data` into the unified GPU vertex/index pools and returns its [`GeometrySlice`].
    ///
    /// Automatically grows either pool on demand via GPU-side copy before streaming the new
    /// vertices and `u32` indices at the current cursor byte offsets.
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        data: &GeometryData,
    ) -> GeometrySlice {
        let vert_count = data.vertices.len() as u32;
        let idx_count = data.indices.len() as u32;
        self.ensure_capacity(device, queue, vert_count, idx_count);

        // Record slice offsets before advancing cursors; `base_vertex` lets indices stay 0-based.
        let base_vertex = self.vertex_cursor as i32;
        let first_index = self.index_cursor;

        let vert_offset_bytes =
            (self.vertex_cursor as u64) * (std::mem::size_of::<VertexPbr>() as u64);
        let idx_offset_bytes = (self.index_cursor as u64) * (std::mem::size_of::<u32>() as u64);

        queue.write_buffer(
            &self.vertex_buffer,
            vert_offset_bytes,
            bytemuck::cast_slice(&data.vertices),
        );
        queue.write_buffer(
            &self.index_buffer,
            idx_offset_bytes,
            bytemuck::cast_slice(&data.indices),
        );

        self.vertex_cursor += vert_count;
        self.index_cursor += idx_count;

        GeometrySlice {
            base_vertex,
            vertex_count: vert_count,
            first_index,
            index_count: idx_count,
            aabb: data.aabb,
            bounding_sphere: data.bounding_sphere,
        }
    }

    /// Returns the unified GPU vertex buffer for binding at vertex slot `0`.
    #[inline]
    pub fn vertex_buffer(&self) -> &wgpu::Buffer {
        &self.vertex_buffer
    }

    /// Returns the unified GPU `u32` index buffer for binding with `wgpu::IndexFormat::Uint32`.
    #[inline]
    pub fn index_buffer(&self) -> &wgpu::Buffer {
        &self.index_buffer
    }
}
