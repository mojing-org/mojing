// =============================================================================
// picking.wgsl — On-Demand O(1) GPU ID-Buffer + Reverse-Z Depth Picking Shader
// =============================================================================
//
// Pipeline role:
//   Minimal vertex + fragment shader used by `GpuPickingSystem` (`picking.rs`)
//   to render visible pickable standard meshes and GPU-culled `InstancedPool`s
//   into an offscreen `Rgba32Uint` target + Reverse-Z `Depth32Float` attachment:
//     - `.r` = `obj.ids.x` (`client_id`: node ID or InstancedPool ID; 0 = background)
//     - `.g` = `obj.ids.y` (`instance_id`: 0 for meshes, 0..N-1 for InstancedPools)
//     - `.b` = `bitcast<u32>(frag_pos.z)` (exact Reverse-Z depth bit pattern so
//              worldPosition reconstructs in 1 single buffer readback without
//              disallowed WebGPU `Depth32Float -> Buffer` copies!)
//     - `.a` = `0u`
//
// Bind group layout (`gpujs.picking_pipeline_layout`):
//   - @group(0) @binding(0) : `frame` (`FrameUniform`, uniform, 384 B)
//   - @group(1) @binding(0) : `objects` (`array<ObjectGpuData>`, storage read, 176 B)
//   - @group(1) @binding(1) : `visible_indices` (`array<u32>`, storage read)
// =============================================================================

struct FrameUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    viewport_time: vec4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
};

struct ObjectGpuData {
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    base_color: vec4<f32>,
    user_data: vec4<f32>,
    ids: vec4<u32>,
};

@group(0) @binding(0)
var<uniform> frame: FrameUniform;

@group(1) @binding(0)
var<storage, read> objects: array<ObjectGpuData>;

@group(1) @binding(1)
var<storage, read> visible_indices: array<u32>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @builtin(instance_index) instance_index: u32,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) @interpolate(flat) pick_ids: vec2<u32>,
};

@vertex
fn vs_pick(in: VertexInput) -> VertexOutput {
    let obj_idx = visible_indices[in.instance_index];
    let obj = objects[obj_idx];
    let world_pos = obj.model * vec4<f32>(in.position, 1.0);
    var out: VertexOutput;
    out.clip_position = frame.view_proj * world_pos;
    out.pick_ids = vec2<u32>(obj.ids.x, obj.ids.y);
    return out;
}

@fragment
fn fs_pick(in: VertexOutput) -> @location(0) vec4<u32> {
    // Store exact Reverse-Z depth bits in `.z` so a single `Rgba32Uint` readback
    // provides `(node_id, instance_id, depth_z)` with 100% WebGPU Dawn compliance.
    return vec4<u32>(in.pick_ids.x, in.pick_ids.y, bitcast<u32>(in.clip_position.z), 0u);
}
