//! High-throughput GPU-driven instanced object pools with zero-copy WASM backing arrays,
//! dirty-range upload coalescing, and indirect compute frustum culling.
//!
//! # Architecture Overview
//! Each `InstancedPoolRecord` represents up to `capacity` instances sharing one `GeometryKey` and
//! one `MaterialKey`, rendered in a **single** `draw_indexed_indirect` call:
//!
//! 1. **Zero-Copy CPU Backing Buffers**: `transforms`, `colors`, `user_data`, and `flags` live in
//!    contiguous Rust `Vec` allocations whose raw pointers are exposed directly to JavaScript as
//!    `Float32Array` / `Uint32Array` views over WASM linear memory (re-fetched after `reserve()`).
//! 2. **Partial Dirty-Range Uploads**: Callers mark modified spans `[start, start + count)` via
//!    `mark_dirty_range`. `DirtyRangeTracker::take_coalesced` merges overlapping/adjacent ranges
//!    and collapses scattered updates covering `>= 75%` of `active_count` into one bulk write.
//! 3. **GPU Compute Assembly & Frustum Culling**: The compute shader (`cull_instances.wgsl`) reads
//!    raw transforms + colors + flags, constructs `ObjectGpuData` (`176` bytes per instance,
//!    including exact inverse-transpose `normal_matrix`), tests each world bounding sphere against
//!    the 6 Reverse-Z frustum planes, compacts surviving indices into `visible_indices_buf`, and
//!    atomically increments `indirect_args_buf.instance_count`.
//! 4. **Non-Blocking Telemetry Readback**: Two 4-byte `MAP_READ` buffers (`readback_bufs`) rotate
//!    with lock-free `AtomicU8` state machines so `Engine::frame_stats()` reports live visible
//!    instance counts without stalling the GPU queue.

use std::sync::Arc;
use std::sync::atomic::AtomicU8;

use bytemuck::{Pod, Zeroable};
use slotmap::new_key_type;

use crate::error::{MojingError, MojingResult};
use crate::renderer::ObjectGpuData;
use crate::resource::{GeometryKey, MaterialKey};

new_key_type! {
    /// Generational handle to an `InstancedPoolRecord` inside `Engine::instanced_pools`.
    pub struct InstancedPoolKey;
}

/// Per-instance raw transform storage layout uploaded into `raw_transform_buf`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
pub enum TransformMode {
    /// 12 floats / 48 bytes per instance (three 16-byte `vec4<f32>` words):
    /// `[px, py, pz, 0, qx, qy, qz, qw, sx, sy, sz, 0]`.
    /// Assembled into `mat4x4<f32>` + exact inverse-transpose `normal_matrix` on the GPU.
    #[default]
    Trs = 0,
    /// 16 floats / 64 bytes per instance: column-major `mat4x4<f32>`.
    Mat4 = 1,
}

impl TransformMode {
    /// Decodes a wire protocol `u32` tag (`1 => Mat4`, `_ => Trs`).
    pub fn from_u32(v: u32) -> Self {
        if v == 1 { Self::Mat4 } else { Self::Trs }
    }

    /// Returns the number of `f32` scalars stored per instance (`12` for `Trs`, `16` for `Mat4`).
    #[inline]
    pub fn floats_per_instance(self) -> usize {
        match self {
            Self::Trs => 12,
            Self::Mat4 => 16,
        }
    }
}

/// WebGPU `DrawIndexedIndirectArgs` layout (`20` bytes exact, five 32-bit fields).
///
/// Reset before each compute culling dispatch with `instance_count = 0`; the compute shader
/// atomically increments `instance_count` for each visible instance before `draw_indexed_indirect`
/// consumes the buffer.
#[repr(C)]
#[derive(Debug, Copy, Clone, Pod, Zeroable)]
pub struct DrawIndexedIndirectArgs {
    /// Number of indices in the geometry slice (`GeometrySlice::index_count`).
    pub index_count: u32,
    /// Surviving visible instance count written atomically by the GPU culling pass.
    pub instance_count: u32,
    /// Starting index offset inside the global geometry mega-buffer (`GeometrySlice::first_index`).
    pub first_index: u32,
    /// Signed base vertex offset added to each fetched index (`GeometrySlice::base_vertex`).
    pub base_vertex: i32,
    /// First instance index (always `0` for pool-local compacted `visible_indices_buf`).
    pub first_instance: u32,
}

const _: () = assert!(std::mem::size_of::<DrawIndexedIndirectArgs>() == 20);

/// `cull_instances.wgsl` uniform parameters (`144` bytes, 16-byte WGSL std140 aligned).
///
/// Exact `#[repr(C)]` byte layout:
/// - `frustum_planes`:        offset `0..96`   (`[[f32; 4]; 6]`, normalized Reverse-Z planes)
/// - `local_bounding_sphere`: offset `96..112` (`[cx, cy, cz, radius]`)
/// - `counts_and_flags`:      offset `112..128` (`[active_count, culling_enabled, transform_mode, pool_client_id]`)
/// - `material_and_flags`:    offset `128..144` (`[mesh_flags, material_id, 0, 0]`)
#[repr(C)]
#[derive(Debug, Copy, Clone, Pod, Zeroable)]
pub struct CullParamsGpu {
    /// 6 normalized inward-pointing Reverse-Z frustum planes `[L, R, B, T, F, N]` (offset `0`).
    pub frustum_planes: [[f32; 4]; 6],
    /// Local-space geometry bounding sphere: `xyz = center`, `w = radius` (offset `96`).
    pub local_bounding_sphere: [f32; 4], // xyz = center, w = radius
    /// `x = active_count`, `y = culling_enabled (0/1)`, `z = transform_mode (0=TRS, 1=Mat4)`,
    /// `w = pool_client_id` (offset `112`).
    pub counts_and_flags: [u32; 4],      // x = active_count, y = culling_enabled, z = transform_mode, w = pool_client_id
    /// `x = mesh_flags` (bit 0 = cast_shadow, bit 1 = receive_shadow), `y = material_id`,
    /// `z = 0`, `w = 0` (offset `128`).
    pub material_and_flags: [u32; 4],    // x = mesh_flags (cast/receive shadow), y = material_id, z = 0, w = 0
}

const _: () = assert!(std::mem::size_of::<CullParamsGpu>() == 144);

/// Tracks and coalesces dirty instance index intervals `[start, end)` to minimize `queue.write_buffer`
/// calls during per-frame partial pool uploads.
#[derive(Debug, Default, Clone)]
pub struct DirtyRangeTracker {
    ranges: Vec<(usize, usize)>,
}

impl DirtyRangeTracker {
    /// Creates an empty tracker with no pending dirty spans.
    pub fn new() -> Self {
        Self { ranges: Vec::new() }
    }

    /// Records the half-open dirty span `[start, start + count)`, validating against `capacity`.
    ///
    /// A `count` of `0` is a no-op. Returns `MojingError::OutOfBounds` on arithmetic overflow or
    /// if `start + count > capacity`.
    pub fn mark(&mut self, start: usize, count: usize, capacity: usize) -> MojingResult<()> {
        if count == 0 {
            return Ok(());
        }
        let end = start.checked_add(count).ok_or_else(|| {
            MojingError::OutOfBounds(format!("Dirty range overflow: start={start}, count={count}"))
        })?;
        if end > capacity {
            return Err(MojingError::OutOfBounds(format!(
                "Dirty range [{start}..{end}) exceeds pool capacity {capacity}"
            )));
        }
        self.ranges.push((start, end));
        Ok(())
    }

    /// Replaces any tracked ranges with a single full span `[0, count)` (used after allocation or resize).
    pub fn mark_all(&mut self, count: usize) {
        self.ranges.clear();
        if count > 0 {
            self.ranges.push((0, count));
        }
    }

    /// Returns `true` if no dirty ranges are pending upload.
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Drains all recorded spans, sorts and merges overlapping or adjacent intervals, clamps every
    /// span to `[0, active_count)`, and collapses fragmented uploads into `vec![(0, active_count)]`
    /// whenever `>= 75%` of active instances are dirty.
    pub fn take_coalesced(&mut self, active_count: usize) -> Vec<(usize, usize)> {
        if self.ranges.is_empty() || active_count == 0 {
            self.ranges.clear();
            return Vec::new();
        }
        self.ranges.sort_unstable_by_key(|&(s, e)| (s, e));
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(self.ranges.len());
        let mut total_dirty = 0usize;

        for (raw_s, raw_e) in self.ranges.drain(..) {
            if raw_s >= active_count {
                continue;
            }
            let s = raw_s;
            let e = raw_e.min(active_count);
            if s >= e {
                continue;
            }
            // Merge overlapping (`s < last.1`) and immediately adjacent (`s == last.1`) spans.
            if let Some(last) = merged.last_mut()
                && s <= last.1
            {
                if e > last.1 {
                    total_dirty += e - last.1;
                    last.1 = e;
                }
            } else {
                total_dirty += e - s;
                merged.push((s, e));
            }
        }

        // Heuristic: avoid many tiny `write_buffer` calls when >= 75% of active data changed.
        if total_dirty * 4 >= active_count * 3 && merged.len() > 1 {
            return vec![(0, active_count)];
        }
        merged
    }
}

/// Readback slot is unmapped and ready to accept a `copy_buffer_to_buffer` from `indirect_args_buf`.
pub const READBACK_IDLE: u8 = 0;
/// `map_async(Read)` has been requested on this slot and the GPU callback has not fired yet.
pub const READBACK_PENDING: u8 = 1;
/// `map_async(Read)` succeeded; the 4-byte visible `instance_count` is ready to read and unmap.
pub const READBACK_READY: u8 = 2;
/// `map_async(Read)` failed (e.g., device lost); slot will be reset back to `READBACK_IDLE`.
pub const READBACK_ERROR: u8 = 3;

/// High-throughput GPU-driven instanced object pool backed by contiguous CPU arrays (exposed
/// zero-copy to JS over WASM linear memory) and GPU storage/indirect buffers.
pub struct InstancedPoolRecord {
    /// External monotonic client ID mapped via `ClientIdTable::instanced_pools`.
    pub client_id: u32,
    /// Shared mesh geometry slice rendered for every visible instance in this pool.
    pub geometry: GeometryKey,
    /// Shared material (Basic or PBR) applied to all instances in this pool.
    pub material: MaterialKey,
    /// Raw transform encoding (`Trs` = 12 floats/instance, `Mat4` = 16 floats/instance).
    pub transform_mode: TransformMode,
    /// Maximum allocated instance slots (always `>= 1`).
    pub capacity: usize,
    /// Number of currently active instances `[0..active_count)` processed by uploads and culling.
    pub active_count: usize,
    /// Enables per-instance frustum sphere culling inside `cull_instances.wgsl` (when `false`,
    /// instances are still assembled on the GPU and filtered only by per-instance visibility bit).
    pub gpu_culling: bool,
    /// Pool-level visibility toggle; when `false`, the entire pool is skipped during rendering.
    pub visible: bool,
    /// 32-bit visibility layer bitmask matched against `CameraRecord::layers`.
    pub layers: u32,
    /// Pool-level shadow casting flag forwarded into `CullParamsGpu::material_and_flags`.
    pub cast_shadow: bool,
    /// Pool-level shadow receiving flag forwarded into `CullParamsGpu::material_and_flags`.
    pub receive_shadow: bool,

    // Contiguous CPU buffers (exposed directly to WASM linear memory views)
    /// Per-instance raw transforms (`capacity * transform_mode.floats_per_instance()` floats).
    pub transforms: Vec<f32>,
    /// Per-instance linear RGBA tint multipliers (`capacity * 4` floats, default `[1, 1, 1, 1]`).
    pub colors: Vec<f32>,
    /// Per-instance custom `vec4<f32>` payload forwarded to `ObjectGpuData::user_data` (`capacity * 4` floats).
    pub user_data: Vec<f32>,
    /// Per-instance `u32` bitflags (`capacity` elements; bit `0` = instance visible, default `1`).
    pub flags: Vec<u32>,

    /// Pending dirty instance spans for `transforms` (bit `1` in `mark_dirty_range` mask).
    pub dirty_transforms: DirtyRangeTracker,
    /// Pending dirty instance spans for `colors` (bit `2` in `mark_dirty_range` mask).
    pub dirty_colors: DirtyRangeTracker,
    /// Pending dirty instance spans for `user_data` (bit `4` in `mark_dirty_range` mask).
    pub dirty_user_data: DirtyRangeTracker,
    /// Pending dirty instance spans for `flags` (bit `8` in `mark_dirty_range` mask).
    pub dirty_flags: DirtyRangeTracker,

    // GPU Buffers
    /// Storage buffer (`@binding(1)` in cull pass) holding raw `Trs` or `Mat4` instance transforms.
    pub raw_transform_buf: wgpu::Buffer,
    /// Storage buffer (`@binding(2)` in cull pass) holding per-instance RGBA `vec4<f32>` colors.
    pub color_buf: wgpu::Buffer,
    /// Storage buffer (`@binding(3)` in cull pass) holding per-instance `vec4<f32>` user data.
    pub user_data_buf: wgpu::Buffer,
    /// Storage buffer (`@binding(4)` in cull pass) holding per-instance `u32` flags.
    pub flags_buf: wgpu::Buffer,
    /// Storage buffer (`@binding(5)` write in cull pass, `@group(2) @binding(0)` read in render pass)
    /// holding assembled 176-byte `ObjectGpuData` structs.
    pub assembled_gpu_data_buf: wgpu::Buffer,
    /// Compacted array of surviving instance indices (`@binding(6)` write in cull pass,
    /// `@group(2) @binding(1)` read in render pass).
    pub visible_indices_buf: wgpu::Buffer,
    /// 20-byte `DrawIndexedIndirectArgs` buffer updated atomically by the cull shader and consumed
    /// by `RenderPass::draw_indexed_indirect`.
    pub indirect_args_buf: wgpu::Buffer,
    /// 144-byte `CullParamsGpu` uniform buffer (`@binding(0)` in cull pass).
    pub cull_params_buf: wgpu::Buffer,
    /// Dedicated 20-byte `DrawIndexedIndirectArgs` buffer for `ShadowMapPass` light-frustum culling
    /// so `queue.write_buffer` never races with main-camera culling inside the same command encoder.
    pub shadow_indirect_args_buf: wgpu::Buffer,
    /// Dedicated 144-byte `CullParamsGpu` uniform buffer for `ShadowMapPass` light-frustum culling.
    pub shadow_cull_params_buf: wgpu::Buffer,

    /// Pre-built compute-pass bind group covering bindings `0..=7` of `cull_instances.wgsl`.
    pub cull_bind_group: wgpu::BindGroup,
    /// Pre-built compute-pass bind group for shadow-pass light-frustum culling.
    pub shadow_cull_bind_group: wgpu::BindGroup,
    /// Pre-built render-pass `@group(2)` bind group binding `assembled_gpu_data_buf` and `visible_indices_buf`.
    pub render_group2_bind_group: wgpu::BindGroup,

    // Double-buffered non-blocking visible count readback
    /// Ping-pong 4-byte `MAP_READ` buffers receiving `indirect_args_buf.instance_count` (offset `4`).
    pub readback_bufs: [wgpu::Buffer; 2],
    /// Atomic readback lifecycle states (`READBACK_IDLE` / `PENDING` / `READY` / `ERROR`) per slot.
    pub readback_states: [Arc<AtomicU8>; 2],
    /// Current readback ping-pong slot index (`0` or `1`).
    pub readback_slot: usize,
    /// Most recently read-back visible instance count reported in `FrameStats`.
    pub last_visible_count: u32,
}

impl InstancedPoolRecord {
    /// Allocates CPU backing arrays (initialized to identity transforms, white colors, visible
    /// flags) and matching GPU storage/indirect/readback buffers for `capacity.max(1)` instances.
    ///
    /// Starts with `active_count = 0`; callers populate instances and invoke `set_active_count`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        cull_bgl: &wgpu::BindGroupLayout,
        group2_bgl: &wgpu::BindGroupLayout,
        client_id: u32,
        geometry: GeometryKey,
        material: MaterialKey,
        capacity: usize,
        transform_mode: TransformMode,
        gpu_culling: bool,
    ) -> Self {
        let cap = capacity.max(1);
        let stride = transform_mode.floats_per_instance();

        let mut transforms = vec![0.0f32; cap * stride];
        Self::init_default_transforms(&mut transforms, 0, cap, transform_mode);
        let colors = vec![1.0f32; cap * 4];
        let user_data = vec![0.0f32; cap * 4];
        let flags = vec![1u32; cap]; // bit 0 = visible

        let buffers = Self::alloc_gpu_buffers(device, cull_bgl, group2_bgl, cap, transform_mode);

        let mut dirty_transforms = DirtyRangeTracker::new();
        let mut dirty_colors = DirtyRangeTracker::new();
        let mut dirty_user_data = DirtyRangeTracker::new();
        let mut dirty_flags = DirtyRangeTracker::new();
        dirty_transforms.mark_all(cap);
        dirty_colors.mark_all(cap);
        dirty_user_data.mark_all(cap);
        dirty_flags.mark_all(cap);

        let readback_bufs = [
            Self::alloc_readback_buf(device, "mojing.pool_readback_0"),
            Self::alloc_readback_buf(device, "mojing.pool_readback_1"),
        ];
        let readback_states = [
            Arc::new(AtomicU8::new(READBACK_IDLE)),
            Arc::new(AtomicU8::new(READBACK_IDLE)),
        ];

        Self {
            client_id,
            geometry,
            material,
            transform_mode,
            capacity: cap,
            active_count: 0,
            gpu_culling,
            visible: true,
            layers: 1,
            cast_shadow: true,
            receive_shadow: true,
            transforms,
            colors,
            user_data,
            flags,
            dirty_transforms,
            dirty_colors,
            dirty_user_data,
            dirty_flags,
            raw_transform_buf: buffers.raw_transform_buf,
            color_buf: buffers.color_buf,
            user_data_buf: buffers.user_data_buf,
            flags_buf: buffers.flags_buf,
            assembled_gpu_data_buf: buffers.assembled_gpu_data_buf,
            visible_indices_buf: buffers.visible_indices_buf,
            indirect_args_buf: buffers.indirect_args_buf,
            cull_params_buf: buffers.cull_params_buf,
            shadow_indirect_args_buf: buffers.shadow_indirect_args_buf,
            shadow_cull_params_buf: buffers.shadow_cull_params_buf,
            cull_bind_group: buffers.cull_bind_group,
            shadow_cull_bind_group: buffers.shadow_cull_bind_group,
            render_group2_bind_group: buffers.render_group2_bind_group,
            readback_bufs,
            readback_states,
            readback_slot: 0,
            last_visible_count: 0,
        }
    }

    /// Initializes instance slots `[start..end)` to identity transforms (unit quaternion & unit
    /// scale for `Trs`, or identity diagonal for `Mat4`) assuming the slice is zero-initialized.
    fn init_default_transforms(buf: &mut [f32], start: usize, end: usize, mode: TransformMode) {
        match mode {
            TransformMode::Trs => {
                for i in start..end {
                    let o = i * 12;
                    buf[o + 7] = 1.0; // quat.w = 1
                    buf[o + 8] = 1.0; // scale.x = 1
                    buf[o + 9] = 1.0; // scale.y = 1
                    buf[o + 10] = 1.0; // scale.z = 1
                }
            }
            TransformMode::Mat4 => {
                for i in start..end {
                    let o = i * 16;
                    buf[o] = 1.0;
                    buf[o + 5] = 1.0;
                    buf[o + 10] = 1.0;
                    buf[o + 15] = 1.0;
                }
            }
        }
    }

    /// Creates a 4-byte `COPY_DST | MAP_READ` staging buffer for reading back `instance_count`.
    fn alloc_readback_buf(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })
    }

    /// Allocates the full set of GPU storage, indirect, and uniform buffers plus their compute
    /// and render bind groups for `capacity` instances.
    fn alloc_gpu_buffers(
        device: &wgpu::Device,
        cull_bgl: &wgpu::BindGroupLayout,
        group2_bgl: &wgpu::BindGroupLayout,
        capacity: usize,
        mode: TransformMode,
    ) -> PoolGpuBuffers {
        let cap = capacity.max(1) as u64;
        let transform_stride_bytes = (mode.floats_per_instance() * 4) as u64;

        let raw_transform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.pool_raw_transforms"),
            size: cap * transform_stride_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let color_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.pool_colors"),
            size: cap * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let user_data_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.pool_user_data"),
            size: cap * 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let flags_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.pool_flags"),
            size: cap * 4,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let assembled_gpu_data_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.pool_assembled_objects"),
            size: cap * (std::mem::size_of::<ObjectGpuData>() as u64),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let visible_indices_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.pool_visible_indices"),
            size: cap * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let indirect_args_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.pool_indirect_args"),
            size: std::mem::size_of::<DrawIndexedIndirectArgs>() as u64,
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let cull_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.pool_cull_params"),
            size: std::mem::size_of::<CullParamsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_indirect_args_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.pool_shadow_indirect_args"),
            size: std::mem::size_of::<DrawIndexedIndirectArgs>() as u64,
            usage: wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_cull_params_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.pool_shadow_cull_params"),
            size: std::mem::size_of::<CullParamsGpu>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let make_cull_bg =
            |label: &str, params: &wgpu::Buffer, indirect: &wgpu::Buffer| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(label),
                    layout: cull_bgl,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: params.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: raw_transform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: color_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: user_data_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: flags_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: assembled_gpu_data_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: visible_indices_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 7,
                            resource: indirect.as_entire_binding(),
                        },
                    ],
                })
            };
        let cull_bind_group =
            make_cull_bg("mojing.pool_cull_bg", &cull_params_buf, &indirect_args_buf);
        let shadow_cull_bind_group = make_cull_bg(
            "mojing.pool_shadow_cull_bg",
            &shadow_cull_params_buf,
            &shadow_indirect_args_buf,
        );

        let render_group2_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mojing.pool_group2_render_bg"),
            layout: group2_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: assembled_gpu_data_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: visible_indices_buf.as_entire_binding(),
                },
            ],
        });

        PoolGpuBuffers {
            raw_transform_buf,
            color_buf,
            user_data_buf,
            flags_buf,
            assembled_gpu_data_buf,
            visible_indices_buf,
            indirect_args_buf,
            cull_params_buf,
            shadow_indirect_args_buf,
            shadow_cull_params_buf,
            cull_bind_group,
            shadow_cull_bind_group,
            render_group2_bind_group,
        }
    }

    /// Grows pool capacity to `new_capacity` while preserving all existing instance data in
    /// `[0..old_capacity)` and initializing newly appended slots to identity defaults.
    ///
    /// Reallocates all GPU buffers and marks the entire range dirty so existing CPU data is
    /// re-uploaded on the next `upload_dirty` call. Under WASM, JS callers must refresh their
    /// linear-memory TypedArray views after calling `reserve`, as `Vec::resize` may reallocate.
    pub fn reserve(
        &mut self,
        device: &wgpu::Device,
        cull_bgl: &wgpu::BindGroupLayout,
        group2_bgl: &wgpu::BindGroupLayout,
        new_capacity: usize,
    ) {
        if new_capacity <= self.capacity {
            return;
        }
        let old_cap = self.capacity;
        let stride = self.transform_mode.floats_per_instance();

        self.transforms.resize(new_capacity * stride, 0.0);
        Self::init_default_transforms(&mut self.transforms, old_cap, new_capacity, self.transform_mode);
        self.colors.resize(new_capacity * 4, 1.0);
        self.user_data.resize(new_capacity * 4, 0.0);
        self.flags.resize(new_capacity, 1);

        let buffers =
            Self::alloc_gpu_buffers(device, cull_bgl, group2_bgl, new_capacity, self.transform_mode);
        self.raw_transform_buf = buffers.raw_transform_buf;
        self.color_buf = buffers.color_buf;
        self.user_data_buf = buffers.user_data_buf;
        self.flags_buf = buffers.flags_buf;
        self.assembled_gpu_data_buf = buffers.assembled_gpu_data_buf;
        self.visible_indices_buf = buffers.visible_indices_buf;
        self.indirect_args_buf = buffers.indirect_args_buf;
        self.cull_params_buf = buffers.cull_params_buf;
        self.shadow_indirect_args_buf = buffers.shadow_indirect_args_buf;
        self.shadow_cull_params_buf = buffers.shadow_cull_params_buf;
        self.cull_bind_group = buffers.cull_bind_group;
        self.shadow_cull_bind_group = buffers.shadow_cull_bind_group;
        self.render_group2_bind_group = buffers.render_group2_bind_group;
        self.capacity = new_capacity;

        // Re-upload all existing data into the freshly allocated GPU buffers
        self.dirty_transforms.mark_all(new_capacity);
        self.dirty_colors.mark_all(new_capacity);
        self.dirty_user_data.mark_all(new_capacity);
        self.dirty_flags.mark_all(new_capacity);
    }

    /// Sets the number of active instances `[0..count)` to upload, cull, and draw.
    ///
    /// Returns `MojingError::OutOfBounds` if `count > self.capacity`.
    pub fn set_active_count(&mut self, count: usize) -> MojingResult<()> {
        if count > self.capacity {
            return Err(MojingError::OutOfBounds(format!(
                "Active instance count {count} exceeds pool capacity {}",
                self.capacity
            )));
        }
        self.active_count = count;
        if count == 0 {
            self.last_visible_count = 0;
        }
        Ok(())
    }

    /// Marks instance span `[start, start + count)` dirty across the channels selected by `mask`:
    /// - bit 0 (`1`): `transforms`
    /// - bit 1 (`2`): `colors`
    /// - bit 2 (`4`): `user_data`
    /// - bit 3 (`8`): `flags`
    ///
    /// Called by JS/WASM after mutating zero-copy linear memory views directly.
    pub fn mark_dirty_range(&mut self, start: usize, count: usize, mask: u32) -> MojingResult<()> {
        if (mask & 1) != 0 {
            self.dirty_transforms.mark(start, count, self.capacity)?;
        }
        if (mask & 2) != 0 {
            self.dirty_colors.mark(start, count, self.capacity)?;
        }
        if (mask & 4) != 0 {
            self.dirty_user_data.mark(start, count, self.capacity)?;
        }
        if (mask & 8) != 0 {
            self.dirty_flags.mark(start, count, self.capacity)?;
        }
        Ok(())
    }

    /// Uploads only coalesced dirty spans within `[0..active_count)` into GPU storage buffers.
    pub fn upload_dirty(&mut self, queue: &wgpu::Queue) {
        let active = self.active_count;
        if active == 0 {
            return;
        }

        let t_stride = self.transform_mode.floats_per_instance();
        for (s, e) in self.dirty_transforms.take_coalesced(active) {
            let offset = (s * t_stride * 4) as u64;
            queue.write_buffer(
                &self.raw_transform_buf,
                offset,
                bytemuck::cast_slice(&self.transforms[s * t_stride..e * t_stride]),
            );
        }
        for (s, e) in self.dirty_colors.take_coalesced(active) {
            let offset = (s * 16) as u64;
            queue.write_buffer(
                &self.color_buf,
                offset,
                bytemuck::cast_slice(&self.colors[s * 4..e * 4]),
            );
        }
        for (s, e) in self.dirty_user_data.take_coalesced(active) {
            let offset = (s * 16) as u64;
            queue.write_buffer(
                &self.user_data_buf,
                offset,
                bytemuck::cast_slice(&self.user_data[s * 4..e * 4]),
            );
        }
        for (s, e) in self.dirty_flags.take_coalesced(active) {
            let offset = (s * 4) as u64;
            queue.write_buffer(
                &self.flags_buf,
                offset,
                bytemuck::cast_slice(&self.flags[s..e]),
            );
        }
    }

    /// Convenience helper for Rust / native callers to write a single `TransformMode::Trs`
    /// instance slot (12 floats: `[pos.xyz, 0, rot.xyzw, scale.xyz, 0]`) and mark it dirty.
    pub fn set_trs(
        &mut self,
        index: usize,
        pos: glam::Vec3,
        rot: glam::Quat,
        scale: glam::Vec3,
    ) -> MojingResult<()> {
        if self.transform_mode != TransformMode::Trs || index >= self.capacity {
            return Err(MojingError::OutOfBounds(format!(
                "Invalid TRS write at index {index} (cap={})",
                self.capacity
            )));
        }
        let o = index * 12;
        self.transforms[o] = pos.x;
        self.transforms[o + 1] = pos.y;
        self.transforms[o + 2] = pos.z;
        self.transforms[o + 3] = 0.0;
        let q = rot.normalize();
        self.transforms[o + 4] = q.x;
        self.transforms[o + 5] = q.y;
        self.transforms[o + 6] = q.z;
        self.transforms[o + 7] = q.w;
        self.transforms[o + 8] = scale.x;
        self.transforms[o + 9] = scale.y;
        self.transforms[o + 10] = scale.z;
        self.transforms[o + 11] = 0.0;
        self.dirty_transforms.mark(index, 1, self.capacity)
    }

    /// Writes a linear RGBA tint for instance `index` and marks its color slot dirty.
    pub fn set_color(&mut self, index: usize, rgba: [f32; 4]) -> MojingResult<()> {
        if index >= self.capacity {
            return Err(MojingError::OutOfBounds(format!(
                "Invalid color write at index {index}"
            )));
        }
        let o = index * 4;
        self.colors[o..o + 4].copy_from_slice(&rgba);
        self.dirty_colors.mark(index, 1, self.capacity)
    }
}

/// Internal bundle returned by `InstancedPoolRecord::alloc_gpu_buffers` to keep creation and
/// `reserve()` buffer allocation synchronized.
struct PoolGpuBuffers {
    raw_transform_buf: wgpu::Buffer,
    color_buf: wgpu::Buffer,
    user_data_buf: wgpu::Buffer,
    flags_buf: wgpu::Buffer,
    assembled_gpu_data_buf: wgpu::Buffer,
    visible_indices_buf: wgpu::Buffer,
    indirect_args_buf: wgpu::Buffer,
    cull_params_buf: wgpu::Buffer,
    shadow_indirect_args_buf: wgpu::Buffer,
    shadow_cull_params_buf: wgpu::Buffer,
    cull_bind_group: wgpu::BindGroup,
    shadow_cull_bind_group: wgpu::BindGroup,
    render_group2_bind_group: wgpu::BindGroup,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_range_tracker_coalesces_overlapping_and_rejects_oob() {
        let mut tracker = DirtyRangeTracker::new();
        tracker.mark(10, 5, 100).unwrap(); // [10..15)
        tracker.mark(14, 6, 100).unwrap(); // [14..20) -> merges to [10..20)
        tracker.mark(50, 2, 100).unwrap(); // [50..52)
        tracker.mark(20, 3, 100).unwrap(); // adjacent [20..23) -> merges to [10..23)

        let ranges = tracker.take_coalesced(100);
        assert_eq!(ranges, vec![(10, 23), (50, 52)]);
        assert!(tracker.is_empty());

        let oob = tracker.mark(95, 10, 100).unwrap_err();
        assert_eq!(oob.code(), "OUT_OF_BOUNDS");
    }

    #[test]
    fn dirty_range_tracker_merges_full_buffer_above_75_percent() {
        let mut tracker = DirtyRangeTracker::new();
        tracker.mark(0, 40, 100).unwrap();
        tracker.mark(50, 40, 100).unwrap(); // 80/100 = 80% dirty
        let ranges = tracker.take_coalesced(100);
        assert_eq!(ranges, vec![(0, 100)]);
    }
}
