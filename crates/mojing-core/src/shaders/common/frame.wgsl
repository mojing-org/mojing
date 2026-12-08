// =============================================================================
// common/frame.wgsl — Shared Per-Frame Uniforms, Lights, IBL Bindings & Helpers
// =============================================================================
//
// Pipeline role:
//   Included via `#import "common/frame.wgsl"` (expanded by `ShaderRegistry` in
//   `crates/mojing-core/src/shader/mod.rs`) into `pbr.wgsl`, `skybox.wgsl`, and
//   `debug_lines.wgsl`. Defines the universal `@group(0)` bind group shared
//   across all scene-rendering passes plus common per-object struct definitions
//   and color/direction utility functions.
//
// Bind group layout (`gpujs.group0_frame_ibl_layout` in `renderer/mod.rs`):
//   - @group(0) @binding(0) : `frame` (`FrameUniform`, uniform, 384 B)
//       Camera matrices, viewport dimensions, elapsed time, and 6 frustum planes.
//   - @group(0) @binding(1) : `lights` (`LightUniformBuffer`, storage read, 4272 B)
//       Directional + punctual lights, IBL intensity/rotation, and background config.
//       Bound as a read-only storage buffer so the 64-light array is free from
//       conservative WebGPU uniform buffer size limits while preserving std140
//       16-byte struct alignment.
//   - @group(0) @binding(2) : `ibl_irradiance` (`texture_cube<f32>`)
//       Diffuse irradiance cubemap (32x32/face, Rgba16Float) from `ibl_irradiance.wgsl`.
//   - @group(0) @binding(3) : `ibl_prefilter` (`texture_cube<f32>`)
//       GGX prefiltered specular cubemap (128x128/face, 5 mip levels, Rgba16Float)
//       from `ibl_prefilter.wgsl`. Also sampled by `skybox.wgsl` with blur LOD.
//   - @group(0) @binding(4) : `ibl_brdf_lut` (`texture_2d<f32>`)
//       Split-sum environment BRDF integration LUT (256x256, Rgba16Float; RG = scale/bias)
//       from `ibl_brdf_lut.wgsl`.
//   - @group(0) @binding(5) : `ibl_sampler` (`sampler`)
//       Trilinear clamp-to-edge filtering sampler shared across all IBL lookups.
//   - @group(0) @binding(6) : `shadow` (`ShadowUniform`, uniform, 80 B)
//       Directional light Reverse-Z orthographic matrix & bias parameters.
//   - @group(0) @binding(7) : `shadow_map` (`texture_depth_2d`)
//       Active directional `Depth32Float` shadow map (or 1x1 neutral fallback).
//   - @group(0) @binding(8) : `shadow_sampler` (`sampler_comparison`)
//       Hardware `GreaterEqual` linear PCF comparison sampler.
//
// Alignment rationale:
//   Every struct packs scalar fields into `vec4<f32>` / `vec4<u32>` slots and
//   uses `mat4x4<f32>` (never `mat3x3<f32>` or `vec3<f32>` fields). This makes
//   WGSL's uniform/storage layout 100% byte-identical to Rust `#[repr(C)]`
//   `bytemuck::Pod` structs with zero implicit compiler padding.
// =============================================================================

// Per-frame camera, Reverse-Z projection, and frustum plane uniform.
// Rust correspondence: `FrameUniformGpu` in `crates/mojing-core/src/renderer/mod.rs`.
// Size: 384 bytes (16-byte aligned; compile-time asserted in Rust):
//   offset   0.. 64 : view            — world-to-view matrix (column-major)
//   offset  64..128 : proj            — Reverse-Z projection (near -> 1.0, far -> 0.0)
//   offset 128..192 : view_proj       — precomputed `proj * view`
//   offset 192..256 : inv_view_proj   — `inverse(view_proj)` for NDC-to-world unprojection
//   offset 256..272 : camera_pos      — xyz = world camera position, w = near clip distance
//   offset 272..288 : viewport_time   — x = width (px), y = height (px), z = time (s), w = far clip
//   offset 288..384 : frustum_planes  — 6 normalized inward-facing planes (nx, ny, nz, d)
struct FrameUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    viewport_time: vec4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
};

// Analytical directional (sun / key) light record.
// Rust correspondence: `DirectionalLightGpu` in `crates/mojing-core/src/scene/light.rs`.
// Size: 32 bytes (2 x vec4<f32>, 16-byte aligned):
//   offset  0..16 : direction_intensity — xyz = normalized vector TOWARD light, w = intensity
//   offset 16..32 : color_shadow_idx    — rgb = linear RGB color, w = shadow map index (-1.0 = none)
struct DirectionalLightGpu {
    direction_intensity: vec4<f32>,
    color_shadow_idx: vec4<f32>,
};

// Analytical punctual (point or spot) light record.
// Rust correspondence: `PunctualLightGpu` in `crates/mojing-core/src/scene/light.rs`.
// Size: 64 bytes (4 x vec4<f32>, 16-byte aligned):
//   offset  0..16 : position_range  — xyz = world position, w = max range (<= 0.0 means infinite)
//   offset 16..32 : color_intensity — rgb = linear RGB color, w = intensity
//   offset 32..48 : direction_type  — xyz = normalized spot emission direction,
//                                     w = 0.0 (point light) or 1.0 (spot light)
//   offset 48..64 : cone_params     — x = cos(inner_angle), y = cos(outer_angle),
//                                     z = 1.0 / max(cos_inner - cos_outer, 1e-4) (precomputed
//                                         reciprocal slope for fast linear cone remap), w = 0.0
struct PunctualLightGpu {
    position_range: vec4<f32>,
    color_intensity: vec4<f32>,
    direction_type: vec4<f32>,
    cone_params: vec4<f32>,
};

// Scene-wide lighting and environment buffer.
// Rust correspondence: `LightUniformBufferGpu` in `crates/mojing-core/src/scene/light.rs`.
// Size: 4272 bytes = 48 + 4*32 + 64*64 (16-byte aligned; compile-time asserted in Rust):
//   offset    0..  16 : counts           — x = active directional lights (<= 4),
//                                          y = active punctual lights (<= 64),
//                                          z = IBL enabled flag (0 = off, 1 = on),
//                                          w = background mode (0 = solid, 1 = skybox, 2 = transparent)
//   offset   16..  32 : env_params       — x = IBL irradiance/specular intensity multiplier,
//                                          y = Y-axis environment rotation (radians),
//                                          z = skybox background blur factor in [0, 1],
//                                          w = skybox background brightness multiplier
//   offset   32..  48 : background_color — linear RGBA color used in solid background mode
//   offset   48.. 176 : dir_lights       — fixed array of up to 4 directional lights
//   offset  176..4272 : punctual_lights  — fixed array of up to 64 point/spot lights
struct LightUniformBuffer {
    counts: vec4<u32>,
    env_params: vec4<f32>,
    background_color: vec4<f32>,
    dir_lights: array<DirectionalLightGpu, 4>,
    punctual_lights: array<PunctualLightGpu, 64>,
};

// Per-object / per-instance GPU data entry read from `@group(2) @binding(0)`.
// Rust correspondence: `ObjectGpuData` in `crates/mojing-core/src/renderer/mod.rs`.
// Size: 176 bytes (16-byte aligned; compile-time asserted in Rust):
//   offset   0.. 64 : model         — column-major local-to-world transform
//   offset  64..128 : normal_matrix — upper-left 3x3 stores transpose(inverse(model_3x3));
//                                     padded to mat4x4<f32> to avoid WGSL mat3x3 stride rules
//   offset 128..144 : base_color    — linear RGBA per-instance tint multiplied with material color
//   offset 144..160 : user_data     — custom per-instance vec4 payload
//   offset 160..176 : ids           — x = client/pool ID, y = instance index,
//                                     z = mesh flags (cast/receive shadow), w = material ID
struct ObjectGpuData {
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    base_color: vec4<f32>,
    user_data: vec4<f32>,
    ids: vec4<u32>,
};

// Directional shadow map projection and Reverse-Z bias uniform.
// Rust correspondence: `ShadowUniformGpu` in `crates/mojing-core/src/renderer/shadow.rs`.
// Size: 80 bytes (16-byte aligned; compile-time asserted in Rust):
//   offset  0..64 : light_view_proj — Reverse-Z orthographic light-space matrix
//   offset 64..80 : bias_params     — x = depth_bias, y = world normal bias,
//                                     z = 1 / shadow_map_size, w = enabled (0 or 1)
struct ShadowUniform {
    light_view_proj: mat4x4<f32>,
    bias_params: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> frame: FrameUniform;

@group(0) @binding(1)
var<storage, read> lights: LightUniformBuffer;

@group(0) @binding(2)
var ibl_irradiance: texture_cube<f32>;

@group(0) @binding(3)
var ibl_prefilter: texture_cube<f32>;

@group(0) @binding(4)
var ibl_brdf_lut: texture_2d<f32>;

@group(0) @binding(5)
var ibl_sampler: sampler;

@group(0) @binding(6)
var<uniform> shadow: ShadowUniform;

@group(0) @binding(7)
var shadow_map: texture_depth_2d;

@group(0) @binding(8)
var shadow_sampler: sampler_comparison;

// Rotates a 3D direction vector around the world +Y axis by `angle` radians.
// Used by `pbr.wgsl` and `skybox.wgsl` to rotate the IBL environment map and
// skybox background identically without regenerating cubemaps on the GPU.
fn rotate_y(dir: vec3<f32>, angle: f32) -> vec3<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return vec3<f32>(dir.x * c - dir.z * s, dir.y, dir.x * s + dir.z * c);
}

// Krzysztof Narkowicz's analytical fit to the ACES Filmic tone-mapping curve:
//   f(x) = clamp( (x * (2.51x + 0.03)) / (x * (2.43x + 0.59) + 0.14), 0, 1 )
// Maps unbounded linear HDR radiance [0, +inf) into display-referred linear
// [0, 1] with smooth shoulder highlight roll-off and rich midtone contrast
// (sRGB gamma encoding is subsequently applied by the sRGB render target format).
fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}
