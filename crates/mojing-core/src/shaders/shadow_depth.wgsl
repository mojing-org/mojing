// =============================================================================
// shadow_depth.wgsl — Reverse-Z Directional Shadow Map Depth-Only Shader
// =============================================================================
//
// Pipeline role:
//   Minimal vertex-only shader used by `ShadowMapPass` (`ShadowSystem` in
//   `crates/mojing-core/src/renderer/shadow.rs`) to populate the `Depth32Float`
//   Reverse-Z directional shadow map (near = 1.0, far = 0.0, GreaterEqual).
//   Supports both standard meshes and GPU-driven `InstancedPool`s via the
//   shared `objects[]` + `visible_indices[]` indirection layout.
//
// Bind group layout (`gpujs.shadow_depth_pipeline_layout`):
//   - @group(0) @binding(0) : `shadow` (`ShadowUniform`, uniform, 80 B)
//   - @group(1) @binding(0) : `objects` (`array<ObjectGpuData>`, storage read, 176 B stride)
//   - @group(1) @binding(1) : `visible_indices` (`array<u32>`, storage read)
// =============================================================================

struct ShadowUniform {
    light_view_proj: mat4x4<f32>,
    bias_params: vec4<f32>,
};

struct ObjectGpuData {
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    base_color: vec4<f32>,
    user_data: vec4<f32>,
    ids: vec4<u32>,
};

@group(0) @binding(0)
var<uniform> shadow: ShadowUniform;

@group(1) @binding(0)
var<storage, read> objects: array<ObjectGpuData>;

@group(1) @binding(1)
var<storage, read> visible_indices: array<u32>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @builtin(instance_index) instance_index: u32,
};

@vertex
fn vs_shadow(in: VertexInput) -> @builtin(position) vec4<f32> {
    // Indirection through `visible_indices` allows both standard meshes
    // (identity indices) and compute-culled `InstancedPool`s to share one pipeline.
    let obj_idx = visible_indices[in.instance_index];
    let obj = objects[obj_idx];
    let world_pos = obj.model * vec4<f32>(in.position, 1.0);
    return shadow.light_view_proj * world_pos;
}
