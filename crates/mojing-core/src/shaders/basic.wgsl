// =============================================================================
// basic.wgsl — Lightweight Baseline Forward Shader (Vertex + Fragment)
// =============================================================================
//
// Pipeline role:
//   Fallback / unlit-style baseline forward material shader used for simple
//   non-PBR meshes and quick visual verification (hemisphere ambient + single
//   directional key light + Blinn-Phong specular + Fresnel rim highlight).
//   Compiled directly as standalone WGSL (does not use `#import`).
//
// Shader stages:
//   - `vs_main` (@vertex): Transforms vertices through the per-instance model
//     and normal matrices fetched via the GPU-compacted `visible_indices`
//     indirection buffer.
//   - `fs_main` (@fragment): Evaluates a lightweight analytical shading model
//     directly in linear/display color without PBR textures or IBL sampling.
//
// Bind group layout:
//   - @group(0) @binding(0) : `frame` (`FrameUniform`, uniform buffer, 384 B)
//       Shared per-frame camera matrices and viewport metadata.
//   - @group(1)             : Empty (`gpujs.group1_empty_layout`) — no material
//       textures or uniform buffer needed for the basic pipeline.
//   - @group(2) @binding(0) : `objects` (`array<ObjectGpuData>`, storage read)
//       Per-object transforms and colors (176 B stride).
//   - @group(2) @binding(1) : `visible_indices` (`array<u32>`, storage read)
//       Compacted instance-to-object index table produced either on the CPU
//       (standard meshes) or by `cull_instances.wgsl` (instanced pools).
// =============================================================================

// Per-frame camera, projection, and frustum uniform buffer.
// Rust correspondence: `FrameUniformGpu` in `crates/mojing-core/src/renderer/mod.rs`.
// Layout: 384 bytes total, strictly 16-byte aligned (WGSL uniform/std140 rules):
//   offset   0.. 64 : view            (mat4x4<f32>, column-major world -> view)
//   offset  64..128 : proj            (mat4x4<f32>, column-major Reverse-Z projection)
//   offset 128..192 : view_proj       (mat4x4<f32>, proj * view)
//   offset 192..256 : inv_view_proj   (mat4x4<f32>, inverse(view_proj) for unprojection)
//   offset 256..272 : camera_pos      (vec4<f32>: xyz = world camera pos, w = near clip)
//   offset 272..288 : viewport_time   (vec4<f32>: xy = width/height px, z = time s, w = far clip)
//   offset 288..384 : frustum_planes  (array<vec4<f32>, 6>: inward-facing Reverse-Z planes)
struct FrameUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    viewport_time: vec4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
};

// Per-object / per-instance transform and attribute record.
// Rust correspondence: `ObjectGpuData` in `crates/mojing-core/src/renderer/mod.rs`.
// Layout: 176 bytes total, 16-byte aligned:
//   offset   0.. 64 : model           (mat4x4<f32>, local -> world affine transform)
//   offset  64..128 : normal_matrix   (mat4x4<f32>, upper-left 3x3 = transpose(inverse(model_3x3));
//                                      stored as mat4x4 instead of mat3x3 to avoid WGSL's 16-byte
//                                      column-stride padding mismatch with packed Rust arrays)
//   offset 128..144 : base_color      (vec4<f32>, linear RGBA per-object/instance tint)
//   offset 144..160 : user_data       (vec4<f32>, application-defined payload)
//   offset 160..176 : ids             (vec4<u32>: x=client/pool ID, y=instance idx,
//                                      z=mesh flags, w=material ID)
struct ObjectGpuData {
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    base_color: vec4<f32>,
    user_data: vec4<f32>,
    ids: vec4<u32>,
};

@group(0) @binding(0)
var<uniform> frame: FrameUniform;

@group(2) @binding(0)
var<storage, read> objects: array<ObjectGpuData>;

@group(2) @binding(1)
var<storage, read> visible_indices: array<u32>;

// Interleaved mesh vertex attributes matching the engine's standard vertex buffer
// layout (position, normal, uv, tangent) plus hardware `@builtin(instance_index)`.
struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>, // xyz = tangent dir, w = bitangent handedness (+1/-1); unused in basic shading
    @builtin(instance_index) instance_index: u32,
};

// Interpolated vertex-to-fragment payload.
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) base_color: vec4<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    // Indirect lookup through `visible_indices` enables GPU frustum-culling
    // compaction without rewriting the entire `objects` storage buffer.
    let obj_idx = visible_indices[in.instance_index];
    let obj = objects[obj_idx];

    // Transform vertex position into world space, and transform normal by the
    // precomputed inverse-transpose (`normal_matrix`) so non-uniform / mirrored
    // scales preserve orthogonality to the surface tangent plane.
    let world_pos4 = obj.model * vec4<f32>(in.position, 1.0);
    let world_normal = normalize((obj.normal_matrix * vec4<f32>(in.normal, 0.0)).xyz);

    var out: VertexOutput;
    out.clip_position = frame.view_proj * world_pos4;
    out.world_pos = world_pos4.xyz;
    out.world_normal = world_normal;
    out.uv = in.uv;
    out.base_color = obj.base_color;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Re-normalize interpolated world normal (linear interpolation across triangles
    // shortens unit vectors) and compute unit view vector toward the camera.
    let n = normalize(in.world_normal);
    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    // Fixed studio-style three-quarter key light direction.
    let light_dir = normalize(vec3<f32>(0.55, 0.85, 0.65));

    // Hemisphere + key directional + crisp Fresnel rim for Week 1 baseline visibility:
    // - `ndotl`: Lambertian cosine falloff for the key directional light.
    // - `hemi`: Vertical sky/ground ambient gradient remapping n.y from [-1, 1] to [0, 1].
    // - `spec`: Blinn-Phong half-vector specular highlight (shininess exponent 48).
    // - `rim`: Grazing-angle Schlick-like Fresnel edge highlight to separate silhouettes.
    let ndotl = max(dot(n, light_dir), 0.0);
    let hemi = mix(vec3<f32>(0.12, 0.14, 0.18), vec3<f32>(0.32, 0.36, 0.44), n.y * 0.5 + 0.5);
    let half_vec = normalize(light_dir + v);
    let spec = pow(max(dot(n, half_vec), 0.0), 48.0) * 0.35;
    let rim = pow(1.0 - max(dot(n, v), 0.0), 3.0) * 0.18;

    let lit = in.base_color.rgb * (hemi + vec3<f32>(0.88, 0.86, 0.82) * ndotl) + vec3<f32>(spec + rim);
    return vec4<f32>(lit, in.base_color.a);
}
