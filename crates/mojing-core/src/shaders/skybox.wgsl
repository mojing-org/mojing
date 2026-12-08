// =============================================================================
// skybox.wgsl — Reverse-Z Environment Skybox Shader (Vertex + Fragment)
// =============================================================================
//
// Pipeline role:
//   Draws the HDR environment cubemap behind all opaque scene geometry in a
//   single bufferless draw call (`pass.draw(0..3, 0..1)`). Rendered AFTER
//   opaque geometry so hardware early-Z rejects every pixel already covered by
//   foreground meshes.
//
// Reverse-Z depth strategy (`gpujs.skybox_pipeline` in `renderer/mod.rs`):
//   - The depth buffer is cleared to `0.0` (the Reverse-Z far plane) and opaque
//     geometry writes depths in `(0.0, 1.0]` (near = 1.0, far = 0.0).
//   - `vs_skybox` places the full-screen triangle at `clip_position.z = 0.0`
//     (exact far plane).
//   - Pipeline depth state uses `depth_compare = GreaterEqual` and
//     `depth_write_enabled = false`.
//   - Result: Any pixel with opaque depth `> 0.0` fails `0.0 >= depth` and is
//     discarded by early-Z without running `fs_skybox`; untouched background
//     pixels (`depth == 0.0`) pass `0.0 >= 0.0` and shade the skybox.
//
// Preprocessor imports & defines:
//   - `#import "common/frame.wgsl"` — `@group(0)` bindings (`frame`, `lights`,
//     `ibl_prefilter`, `ibl_sampler`), `rotate_y()`, and `aces_filmic()`.
//   - `#ifndef HDR_OUTPUT` — applies ACES Filmic tone mapping for LDR targets.
//
// Bind group layout:
//   - @group(0) : Shared `gpujs.group0_frame_ibl_layout` (`common/frame.wgsl`).
//     No `@group(1)` or `@group(2)` bindings, and no vertex buffers.
// =============================================================================

#import "common/frame.wgsl"

// Vertex-to-fragment payload carrying clip position and 2D NDC coordinates.
struct SkyboxVertexOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_skybox(@builtin(vertex_index) vid: u32) -> SkyboxVertexOut {
    // Oversized full-screen triangle covering the entire [-1, 1] x [-1, 1] NDC
    // viewport using 3 procedural vertices (no vertex/index buffers needed, and
    // eliminates the diagonal quad seam that reduces 2x2 quad helper efficiency).
    // Placed on the Reverse-Z far plane (`z = 0.0`) so `GreaterEqual` depth test
    // shades ONLY pixels untouched by foreground opaque geometry.
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = pos[vid];
    var out: SkyboxVertexOut;
    out.clip_position = vec4<f32>(p, 0.0, 1.0);
    out.ndc = p;
    return out;
}

@fragment
fn fs_skybox(in: SkyboxVertexOut) -> @location(0) vec4<f32> {
    // Reconstruct the world-space view ray for this pixel by unprojecting two
    // Reverse-Z NDC depths through `frame.inv_view_proj`:
    //   - `z = 1.0` maps to the near plane (always finite);
    //   - `z = 0.5` maps to a finite mid-frustum point (safe even with infinite
    //     Reverse-Z far planes where `z = 0.0` produces `w = 0.0`).
    // Taking the difference after perspective divide yields an exact world ray
    // for both perspective and orthographic projections.
    let world_near = frame.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let world_far = frame.inv_view_proj * vec4<f32>(in.ndc, 0.5, 1.0);
    let dir = normalize((world_far.xyz / world_far.w) - (world_near.xyz / world_near.w));
    // Apply the same Y-axis environment rotation (`lights.env_params.y`) used by
    // `pbr.wgsl` so reflections and skybox orientation stay locked together.
    let rot_dir = rotate_y(dir, lights.env_params.y);

    // Sample the GGX prefiltered cubemap (`PREFILTER_MIPS = 5`, mip indices 0..4)
    // using `env_params.z` (background blur in [0, 1]) scaled to [0, 4], and
    // scale HDR radiance by `env_params.w` (background intensity).
    let lod = lights.env_params.z * 4.0;
    var color = textureSampleLevel(ibl_prefilter, ibl_sampler, rot_dir, lod).rgb * lights.env_params.w;
#ifndef HDR_OUTPUT
    color = aces_filmic(color);
#endif
    return vec4<f32>(color, 1.0);
}
