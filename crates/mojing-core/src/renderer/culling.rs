//! GPU-driven Compute Shader frustum culling, transform assembly, and non-blocking visibility
//! telemetry readback for [`InstancedPoolRecord`].
//!
//! # Per-Frame Execution Flow
//! 1. **Dirty Upload & Reset**: [`CullingSystem::prepare_and_dispatch`] polls any previously
//!    completed async readback, streams dirty SoA ranges (`transforms`, `colors`, `user_data`,
//!    `flags`) to the GPU, and resets `DrawIndexedIndirectArgs` (`instance_count = 0`, while
//!    preserving the mesh's [`GeometrySlice`] `index_count`, `first_index`, and `base_vertex`).
//! 2. **Compute Dispatch**: `cull_instances.wgsl` runs 1 thread per active instance
//!    (`@workgroup_size(64)`), reconstructs world/normal matrices (from either TRS or Mat4 input),
//!    tests the transformed bounding sphere against the 6 Reverse-Z frustum planes, and atomically
//!    increments `indirect_args.instance_count` to append surviving instance IDs into
//!    `visible_indices` and write assembled [`ObjectGpuData`] records.
//! 3. **Double-Buffered Non-Blocking Readback**: To report `visible_instances` and `culled_ratio`
//!    without stalling the GPU pipeline, two `MAP_READ` staging buffers ping-pong across frames:
//!    - `READBACK_IDLE`: `prepare_and_dispatch` records a 4-byte `copy_buffer_to_buffer` of
//!      `indirect_args.instance_count` (byte offset `4`) into `readback_bufs[slot]` and flips
//!      `readback_slot = 1 - slot`.
//!    - `READBACK_PENDING`: after `queue.submit()`, [`CullingSystem::schedule_readback_map`]
//!      transitions the just-copied slot (`1 - readback_slot`) via atomic CAS and invokes
//!      `map_async(MapMode::Read)`.
//!    - `READBACK_READY` / `READBACK_ERROR`: the `map_async` callback stores the terminal state.
//!    - Next frame's [`CullingSystem::poll_readback`] reads the `u32` count (if ready), unmaps the
//!      buffer, updates `pool.last_visible_count`, and resets the slot to `READBACK_IDLE`.

use std::num::NonZeroU64;
use std::sync::atomic::Ordering;

use glam::Vec4;

use crate::renderer::ObjectGpuData;
use crate::renderer::mega_buffer::GeometrySlice;
use crate::scene::instanced_pool::{
    CullParamsGpu, DrawIndexedIndirectArgs, InstancedPoolRecord, READBACK_ERROR, READBACK_IDLE,
    READBACK_PENDING, READBACK_READY,
};

/// GPU Compute Shader culling & indirect draw dispatch pipeline.
///
/// Owns the `@group(0)` compute [`wgpu::BindGroupLayout`] shared by every [`InstancedPoolRecord`]
/// and the compiled `cs_cull_instances` compute pipeline.
pub struct CullingSystem {
    /// `@group(0)` layout for `cull_instances.wgsl`:
    /// - `binding 0`: uniform [`CullParamsGpu`] (frustum planes, bounding sphere, counts/flags)
    /// - `binding 1..=4`: read-only storage buffers (`raw_transforms`, `colors`, `user_data`, `flags`)
    /// - `binding 5..=7`: read-write storage buffers (`assembled_objects`, `visible_indices`, `indirect_args`)
    pub bgl: wgpu::BindGroupLayout,
    /// Compiled `cull_instances.wgsl` compute pipeline (`cs_cull_instances`).
    pipeline: wgpu::ComputePipeline,
}

impl CullingSystem {
    /// Creates the compute bind group layout and compiles `cull_instances.wgsl`.
    pub fn new(device: &wgpu::Device) -> Self {
        let storage_ro = |binding: u32, min_size: u64| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(min_size),
            },
            count: None,
        };
        let storage_rw = |binding: u32, min_size: u64| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(min_size),
            },
            count: None,
        };

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mojing.cull_instances_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(
                            std::mem::size_of::<CullParamsGpu>() as u64,
                        ),
                    },
                    count: None,
                },
                storage_ro(1, 16),                                               // raw_transforms
                storage_ro(2, 16),                                               // colors
                storage_ro(3, 16),                                               // user_data
                storage_ro(4, 4),                                                // flags
                storage_rw(5, std::mem::size_of::<ObjectGpuData>() as u64),      // assembled_objects
                storage_rw(6, 4),                                                // visible_indices
                storage_rw(7, std::mem::size_of::<DrawIndexedIndirectArgs>() as u64), // indirect_args
            ],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mojing.cull_instances_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                crate::include_wgsl!("compute/cull_instances.wgsl").into(),
            ),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mojing.cull_instances_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("mojing.cull_instances_pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("cs_cull_instances"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        Self { bgl, pipeline }
    }

    /// Uploads dirty ranges, resets [`DrawIndexedIndirectArgs`], dispatches GPU Compute culling,
    /// and copies the atomic visible count into an idle staging buffer for non-blocking telemetry.
    ///
    /// Must be called before the main render pass on the same `encoder` so `wgpu` inserts the
    /// storage-write → indirect/vertex-read memory barrier automatically. Call
    /// [`Self::schedule_readback_map`] immediately after `queue.submit()`.
    pub fn prepare_and_dispatch(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pool: &mut InstancedPoolRecord,
        geo_slice: &GeometrySlice,
        frustum_planes: &[Vec4; 6],
    ) {
        // Poll any completed non-blocking readback from prior frames
        Self::poll_readback(pool);

        if pool.active_count == 0 {
            return;
        }

        pool.upload_dirty(queue);

        // Seed `DrawIndexedIndirectArgs` from the mesh's MegaBuffer slice with `instance_count = 0`;
        // the compute shader atomically increments `instance_count` for each surviving instance.
        let reset_args = DrawIndexedIndirectArgs {
            index_count: geo_slice.index_count,
            instance_count: 0,
            first_index: geo_slice.first_index,
            base_vertex: geo_slice.base_vertex,
            first_instance: 0,
        };
        queue.write_buffer(&pool.indirect_args_buf, 0, bytemuck::bytes_of(&reset_args));

        let mesh_flags = u32::from(pool.cast_shadow) | (u32::from(pool.receive_shadow) << 1);
        let cull_params = CullParamsGpu {
            frustum_planes: frustum_planes.map(|v| v.to_array()),
            local_bounding_sphere: [
                geo_slice.bounding_sphere.center.x,
                geo_slice.bounding_sphere.center.y,
                geo_slice.bounding_sphere.center.z,
                geo_slice.bounding_sphere.radius,
            ],
            counts_and_flags: [
                pool.active_count as u32,
                u32::from(pool.gpu_culling),
                pool.transform_mode as u32,
                pool.client_id,
            ],
            material_and_flags: [mesh_flags, 0, 0, 0],
        };
        queue.write_buffer(&pool.cull_params_buf, 0, bytemuck::bytes_of(&cull_params));

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mojing.cull_instances_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &pool.cull_bind_group, &[]);
            // Dispatch 1 workgroup per 64 active instances (`@workgroup_size(64)` in WGSL).
            let groups = (pool.active_count as u32).div_ceil(64);
            pass.dispatch_workgroups(groups, 1, 1);
        }

        // Copy atomic `instance_count` (offset 4..8 in DrawIndexedIndirectArgs) to an idle staging
        // buffer for non-blocking telemetry. If the current slot is still mapped/pending, skip this
        // frame's copy rather than blocking the CPU.
        let slot = pool.readback_slot;
        if pool.readback_states[slot].load(Ordering::Acquire) == READBACK_IDLE {
            encoder.copy_buffer_to_buffer(&pool.indirect_args_buf, 4, &pool.readback_bufs[slot], 0, 4);
            pool.readback_slot = 1 - slot;
        }
    }

    /// Dispatches light-frustum compute culling for `ShadowMapPass` using the pool's dedicated
    /// shadow cull uniforms and indirect args buffer (`shadow_cull_params_buf` /
    /// `shadow_indirect_args_buf`), avoiding `queue.write_buffer` overwrite hazards with the
    /// subsequent main-camera culling pass.
    pub fn prepare_and_dispatch_shadow(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pool: &mut InstancedPoolRecord,
        geo_slice: &GeometrySlice,
        light_frustum_planes: &[Vec4; 6],
    ) {
        if pool.active_count == 0 {
            return;
        }

        // Ensure dirty instance data is uploaded before the shadow pass executes.
        pool.upload_dirty(queue);

        let reset_args = DrawIndexedIndirectArgs {
            index_count: geo_slice.index_count,
            instance_count: 0,
            first_index: geo_slice.first_index,
            base_vertex: geo_slice.base_vertex,
            first_instance: 0,
        };
        queue.write_buffer(
            &pool.shadow_indirect_args_buf,
            0,
            bytemuck::bytes_of(&reset_args),
        );

        let mesh_flags = u32::from(pool.cast_shadow) | (u32::from(pool.receive_shadow) << 1);
        let cull_params = CullParamsGpu {
            frustum_planes: light_frustum_planes.map(|v| v.to_array()),
            local_bounding_sphere: [
                geo_slice.bounding_sphere.center.x,
                geo_slice.bounding_sphere.center.y,
                geo_slice.bounding_sphere.center.z,
                geo_slice.bounding_sphere.radius,
            ],
            counts_and_flags: [
                pool.active_count as u32,
                u32::from(pool.gpu_culling),
                pool.transform_mode as u32,
                pool.client_id,
            ],
            material_and_flags: [mesh_flags, 0, 0, 0],
        };
        queue.write_buffer(
            &pool.shadow_cull_params_buf,
            0,
            bytemuck::bytes_of(&cull_params),
        );

        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("mojing.shadow_cull_instances_pass"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &pool.shadow_cull_bind_group, &[]);
        let groups = (pool.active_count as u32).div_ceil(64);
        pass.dispatch_workgroups(groups, 1, 1);
    }

    /// Initiates non-blocking `map_async(MapMode::Read)` on the staging slot copied during this
    /// frame's [`Self::prepare_and_dispatch`].
    ///
    /// Must be invoked **after** `queue.submit()` so the GPU copy into the staging buffer has been
    /// enqueued. Uses `compare_exchange(READBACK_IDLE -> READBACK_PENDING)` so a skipped copy (when
    /// both slots were busy) is never double-mapped.
    pub fn schedule_readback_map(pool: &mut InstancedPoolRecord) {
        if pool.active_count == 0 {
            return;
        }
        // `prepare_and_dispatch` toggled `readback_slot` after recording the copy, so the newly
        // written staging buffer resides at `1 - pool.readback_slot`.
        let written_slot = 1 - pool.readback_slot;
        let state = &pool.readback_states[written_slot];
        if state
            .compare_exchange(
                READBACK_IDLE,
                READBACK_PENDING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            let state_clone = state.clone();
            pool.readback_bufs[written_slot]
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    state_clone.store(
                        if res.is_ok() {
                            READBACK_READY
                        } else {
                            READBACK_ERROR
                        },
                        Ordering::Release,
                    );
                });
        }
    }

    /// Non-blockingly harvests any finished staging readback from either double-buffer slot.
    ///
    /// When a slot reaches `READBACK_READY`, copies the 4-byte little-endian `u32` visible instance
    /// count into `pool.last_visible_count`, unmaps the buffer, and returns the slot to
    /// `READBACK_IDLE` for reuse. On `READBACK_ERROR`, silently recycles the slot to `READBACK_IDLE`.
    pub fn poll_readback(pool: &mut InstancedPoolRecord) {
        for slot in 0..2 {
            let st = pool.readback_states[slot].load(Ordering::Acquire);
            if st == READBACK_READY {
                if let Ok(view) = pool.readback_bufs[slot].slice(..).get_mapped_range()
                    && view.len() >= 4
                {
                    let count = u32::from_le_bytes(view[0..4].try_into().unwrap());
                    pool.last_visible_count = count;
                }
                pool.readback_bufs[slot].unmap();
                pool.readback_states[slot].store(READBACK_IDLE, Ordering::Release);
            } else if st == READBACK_ERROR {
                pool.readback_states[slot].store(READBACK_IDLE, Ordering::Release);
            }
        }
    }
}
