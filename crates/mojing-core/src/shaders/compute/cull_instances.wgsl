// =============================================================================
// compute/cull_instances.wgsl — GPU-Driven Instance Transform Assembly & Frustum Culling
// =============================================================================
//
// Pipeline role:
//   Executed once per active `InstancedPool` before the main render pass
//   (`crates/mojing-core/src/renderer/culling.rs`). Each GPU thread processes
//   one instance `idx = gid.x` in a 64-thread workgroup (`@workgroup_size(64, 1, 1)`):
//     1. Filters out out-of-range slots and instances with visibility bit 0 cleared.
//     2. Assembles the 4x4 `model` matrix and exact inverse-transpose `normal_matrix`
//        from either compact TRS (3 x vec4 = 48 B/instance) or raw Mat4
//        (4 x vec4 = 64 B/instance) input buffers.
//     3. Runs a 6-plane Reverse-Z world-space bounding-sphere frustum test
//        (when culling is enabled).
//     4. Writes surviving `ObjectGpuData` into `assembled_objects[idx]` and
//        performs atomic stream compaction into `visible_indices[slot]` while
//        incrementing `indirect_args.instance_count` for `drawIndexedIndirect`.
//
// Shader stage:
//   - `cs_cull_instances` (@compute, workgroup_size = 64 x 1 x 1):
//     Dispatched with `ceil(active_count / 64)` workgroups along X.
//     Workgroup size 64 matches both AMD 64-lane wavefronts and 2x NVIDIA
//     32-lane warps (as well as Apple Silicon / WebGPU mobile sub-groups) for
//     high ALU occupancy with minimal tail waste.
//
// Bind group layout (`gpujs.cull_instances_bgl` in `renderer/culling.rs`):
//   - @group(0) @binding(0) : `params`            (`CullParams`, uniform, 144 B)
//   - @group(0) @binding(1) : `raw_transforms`    (`array<vec4<f32>>`, storage read)
//       TRS mode: 3 vec4s per instance = [pos.xyz, quat.xyzw, scale.xyz].
//       Mat4 mode: 4 vec4s per instance = [col0, col1, col2, col3].
//   - @group(0) @binding(2) : `colors`            (`array<vec4<f32>>`, storage read)
//   - @group(0) @binding(3) : `user_data_arr`     (`array<vec4<f32>>`, storage read)
//   - @group(0) @binding(4) : `flags_arr`         (`array<u32>`, storage read; bit 0 = visible)
//   - @group(0) @binding(5) : `assembled_objects` (`array<ObjectGpuData>`, storage read_write)
//       Subsequently bound as `@group(2) @binding(0)` in `pbr.wgsl` / `basic.wgsl`.
//   - @group(0) @binding(6) : `visible_indices`   (`array<u32>`, storage read_write)
//       Compacted dense list of surviving instance indices; bound as `@group(2) @binding(1)`.
//   - @group(0) @binding(7) : `indirect_args`     (`DrawIndexedIndirectArgs`, storage read_write)
//       20-byte WebGPU indirect draw buffer consumed directly by `draw_indexed_indirect`.
// =============================================================================

// Per-pool culling parameters uploaded before each dispatch.
// Rust correspondence: `CullParamsGpu` in `crates/mojing-core/src/scene/instanced_pool.rs`.
// Size: 144 bytes (9 x 16-byte vectors; compile-time asserted in Rust):
//   offset   0.. 96 : frustum_planes        — 6 inward-facing Reverse-Z planes (nx, ny, nz, d)
//   offset  96..112 : local_bounding_sphere — xyz = local-space center, w = radius
//   offset 112..128 : counts_and_flags      — x = active_count, y = culling_enabled (0/1),
//                                             z = transform_mode (0=TRS, 1=Mat4),
//                                             w = pool_client_id
//   offset 128..144 : material_and_flags    — x = mesh_flags (cast/receive shadow),
//                                             y = material_id, z = 0, w = 0
struct CullParams {
    frustum_planes: array<vec4<f32>, 6>,
    local_bounding_sphere: vec4<f32>,  // xyz = center, w = radius
    counts_and_flags: vec4<u32>,       // x = active_count, y = culling_enabled, z = transform_mode (0=TRS, 1=Mat4), w = pool_client_id
    material_and_flags: vec4<u32>,     // x = mesh_flags, y = material_id
};

// Assembled per-instance render record shared with vertex shaders (`@group(2) @binding(0)`).
// Rust correspondence: `ObjectGpuData` in `crates/mojing-core/src/renderer/mod.rs`.
// Size: 176 bytes (16-byte aligned):
//   offset   0.. 64 : model         (mat4x4<f32>)
//   offset  64..128 : normal_matrix (mat4x4<f32>, upper-left 3x3 = transpose(inverse(model_3x3)))
//   offset 128..144 : base_color    (vec4<f32>)
//   offset 144..160 : user_data     (vec4<f32>)
//   offset 160..176 : ids           (vec4<u32>: pool_client_id, instance_idx, mesh_flags, material_id)
struct ObjectGpuData {
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    base_color: vec4<f32>,
    user_data: vec4<f32>,
    ids: vec4<u32>,
};

// Exact 20-byte WebGPU `DrawIndexedIndirectArgs` structure.
// Rust correspondence: `DrawIndexedIndirectArgs` in `crates/mojing-core/src/scene/instanced_pool.rs`.
//   offset  0.. 4 : index_count    — mesh index count (populated by host)
//   offset  4.. 8 : instance_count — reset to 0 by host before dispatch; atomically
//                                    incremented here for every surviving instance
//   offset  8..12 : first_index    — starting index offset in index buffer
//   offset 12..16 : base_vertex    — signed vertex offset added to each index
//   offset 16..20 : first_instance — starting instance index (0)
struct DrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: atomic<u32>,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

@group(0) @binding(0)
var<uniform> params: CullParams;

@group(0) @binding(1)
var<storage, read> raw_transforms: array<vec4<f32>>;

@group(0) @binding(2)
var<storage, read> colors: array<vec4<f32>>;

@group(0) @binding(3)
var<storage, read> user_data_arr: array<vec4<f32>>;

@group(0) @binding(4)
var<storage, read> flags_arr: array<u32>;

@group(0) @binding(5)
var<storage, read_write> assembled_objects: array<ObjectGpuData>;

@group(0) @binding(6)
var<storage, read_write> visible_indices: array<u32>;

@group(0) @binding(7)
var<storage, read_write> indirect_args: DrawIndexedIndirectArgs;

// Converts a quaternion `(x, y, z, w)` into a right-handed column-major 3x3
// orthonormal rotation matrix `R` (`R^T = R^-1`, `det(R) = +1`).
// Normalizes `q_in` defensively so interpolated or slightly denormalized host
// quaternions still yield pure rotations without unintended shear or scaling.
// Note: WGSL `mat3x3(c0, c1, c2)` constructs matrices by COLUMN vectors.
fn quat_to_mat3(q_in: vec4<f32>) -> mat3x3<f32> {
    let q = normalize(q_in);
    let x2 = q.x + q.x;
    let y2 = q.y + q.y;
    let z2 = q.z + q.z;

    let xx = q.x * x2;
    let xy = q.x * y2;
    let xz = q.x * z2;
    let yy = q.y * y2;
    let yz = q.y * z2;
    let zz = q.z * z2;
    let wx = q.w * x2;
    let wy = q.w * y2;
    let wz = q.w * z2;

    return mat3x3<f32>(
        vec3<f32>(1.0 - (yy + zz), xy + wz, xz - wy),
        vec3<f32>(xy - wz, 1.0 - (xx + zz), yz + wx),
        vec3<f32>(xz + wy, yz - wx, 1.0 - (xx + yy)),
    );
}

// Guarded scalar reciprocal used for TRS inverse scale `(1/sx, 1/sy, 1/sz)`.
// Returns `0.0` instead of `Inf`/`NaN` if a degenerate axis has `|scale| < 1e-6`,
// while preserving the exact sign for negative/mirrored scales!
fn safe_inv(v: f32) -> f32 {
    if (abs(v) < 1e-6) {
        return 0.0;
    }
    return 1.0 / v;
}

// General 3x3 inverse-transpose via the cofactor matrix (`cof(m) / det(m)`):
//   - Column `i` of `cof(m)` is the cross product of the other two columns in
//     cyclic order (`c0 = m1 x m2`, `c1 = m2 x m0`, `c2 = m0 x m1`).
//   - Since `inv(m) = transpose(cof(m)) / det(m)`, taking the transpose cancels:
//       `transpose(inv(m)) = cof(m) / det(m)`.
//   - Used for arbitrary `Mat4` mode instances (which may contain shear or
//     negative-determinant reflections); falls back to identity if singular.
fn mat3_inverse_transpose(m: mat3x3<f32>) -> mat3x3<f32> {
    let c0 = cross(m[1], m[2]);
    let c1 = cross(m[2], m[0]);
    let c2 = cross(m[0], m[1]);
    let det = dot(m[0], c0);
    if (abs(det) < 1e-8) {
        return mat3x3<f32>(
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
        );
    }
    let inv_det = 1.0 / det;
    return mat3x3<f32>(c0 * inv_det, c1 * inv_det, c2 * inv_det);
}

@compute @workgroup_size(64, 1, 1)
fn cs_cull_instances(@builtin(global_invocation_id) gid: vec3<u32>) {
    // Bounds check for the trailing partially-filled workgroup.
    let idx = gid.x;
    if (idx >= params.counts_and_flags.x) {
        return;
    }

    // Per-instance visibility mask: bit 0 == 0 disables the instance completely.
    let inst_flags = flags_arr[idx];
    if ((inst_flags & 1u) == 0u) {
        return;
    }

    var model: mat4x4<f32>;
    var normal_mat: mat4x4<f32>;
    var max_scale: f32 = 1.0;

    if (params.counts_and_flags.z == 0u) {
        // ---------------------------------------------------------------------
        // Compact TRS mode: 3 vec4s per instance = [pos.xyz, quat.xyzw, scale.xyz]
        // ---------------------------------------------------------------------
        let base = idx * 3u;
        let pos = raw_transforms[base].xyz;
        let quat = raw_transforms[base + 1u];
        let scale = raw_transforms[base + 2u].xyz;

        // Model linear part M = R * S, where S = diag(sx, sy, sz).
        let rot = quat_to_mat3(quat);
        model = mat4x4<f32>(
            vec4<f32>(rot[0] * scale.x, 0.0),
            vec4<f32>(rot[1] * scale.y, 0.0),
            vec4<f32>(rot[2] * scale.z, 0.0),
            vec4<f32>(pos, 1.0),
        );

        // Exact TRS inverse-transpose normal matrix derivation:
        //   M = R * S  ==>  M^-1 = S^-1 * R^-1 = S^-1 * R^T
        //   (M^-1)^T = (S^-1 * R^T)^T = R * (S^-1)^T = R * diag(1/sx, 1/sy, 1/sz)
        // Because `safe_inv` preserves the sign of `sx, sy, sz`, this closed-form
        // formula is exact for non-uniform AND negative (mirrored) scales without
        // computing a 3x3 determinant or cofactors.
        let inv_s = vec3<f32>(safe_inv(scale.x), safe_inv(scale.y), safe_inv(scale.z));
        normal_mat = mat4x4<f32>(
            vec4<f32>(rot[0] * inv_s.x, 0.0),
            vec4<f32>(rot[1] * inv_s.y, 0.0),
            vec4<f32>(rot[2] * inv_s.z, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        );
        // Conservative uniform radius multiplier for non-uniform / negative scales:
        // any ellipsoid produced by scaling a sphere by (sx, sy, sz) is bounded
        // by a sphere of radius `r * max(|sx|, |sy|, |sz|)`.
        max_scale = max(abs(scale.x), max(abs(scale.y), abs(scale.z)));
    } else {
        // ---------------------------------------------------------------------
        // Direct Mat4 mode: 4 vec4s per instance = [col0, col1, col2, col3]
        // ---------------------------------------------------------------------
        let base = idx * 4u;
        let c0 = raw_transforms[base];
        let c1 = raw_transforms[base + 1u];
        let c2 = raw_transforms[base + 2u];
        let c3 = raw_transforms[base + 3u];
        model = mat4x4<f32>(c0, c1, c2, c3);

        let m3 = mat3x3<f32>(c0.xyz, c1.xyz, c2.xyz);
        let n3 = mat3_inverse_transpose(m3);
        normal_mat = mat4x4<f32>(
            vec4<f32>(n3[0], 0.0),
            vec4<f32>(n3[1], 0.0),
            vec4<f32>(n3[2], 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        );
        // Upper bound on linear scale from the longest basis column vector.
        max_scale = max(length(c0.xyz), max(length(c1.xyz), length(c2.xyz)));
    }

    // -------------------------------------------------------------------------
    // 6-Plane Reverse-Z Bounding-Sphere Frustum Test:
    //   Each normalized plane `P = (nx, ny, nz, d)` has its normal pointing
    //   INWARD into the view frustum (extracted via Gribb-Hartmann from the
    //   Reverse-Z `view_proj` matrix: Left, Right, Bottom, Top, Near, Far).
    //   The signed distance from `world_center` to plane `p` is
    //   `dot(plane.xyz, world_center) + plane.w`.
    //   If this distance is `< -world_radius` for ANY plane, the entire sphere
    //   lies strictly outside that plane and the instance is culled immediately.
    // -------------------------------------------------------------------------
    if (params.counts_and_flags.y != 0u) {
        let world_center = (model * vec4<f32>(params.local_bounding_sphere.xyz, 1.0)).xyz;
        let world_radius = params.local_bounding_sphere.w * max_scale;

        for (var p = 0u; p < 6u; p = p + 1u) {
            let plane = params.frustum_planes[p];
            if (dot(plane.xyz, world_center) + plane.w < -world_radius) {
                return;
            }
        }
    }

    // Store the assembled transform/material payload at the stable slot `idx`
    // (avoiding data races and allowing O(1) indexed access from `vs_main`).
    assembled_objects[idx] = ObjectGpuData(
        model,
        normal_mat,
        colors[idx],
        user_data_arr[idx],
        vec4<u32>(params.counts_and_flags.w, idx, params.material_and_flags.x, params.material_and_flags.y),
    );

    // Atomic stream compaction: claim the next contiguous output slot in
    // `visible_indices` and simultaneously accumulate the exact `instance_count`
    // read by the subsequent `pass.draw_indexed_indirect()` command.
    let slot = atomicAdd(&indirect_args.instance_count, 1u);
    visible_indices[slot] = idx;
}
