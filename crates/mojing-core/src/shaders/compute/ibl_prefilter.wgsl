// =============================================================================
// compute/ibl_prefilter.wgsl — IBL Stage 3: GGX Prefiltered Specular Cubemap
// =============================================================================
//
// Pipeline role:
//   Stage 3 of `IblGenerator` (`crates/mojing-core/src/renderer/ibl.rs`).
//   Generates the first half of Brian Karis's Epic Games Split-Sum IBL
//   approximation: a mipmapped specular radiance cubemap (`128 x 128 x 6`,
//   `PREFILTER_MIPS = 5` levels, `Rgba16Float`), where each mip level `m in 0..4`
//   stores the environment convolved with a GGX specular lobe of perceptual
//   roughness `m / 4.0` (0.00, 0.25, 0.50, 0.75, 1.00).
//   Sampled at `@group(0) @binding(3)` by both `pbr.wgsl` (with `lod = roughness * 4.0`)
//   and `skybox.wgsl` (with `lod = background_blur * 4.0`).
//
// Mathematical basis (Epic Games Split-Sum Part 1):
//   Under the isotropic approximation `N = V = R` (assuming view direction equals
//   reflection direction, eliminating view-dependent lobe elongation so the result
//   can be tabulated purely by 3D direction `R` and scalar `roughness`), the
//   prefiltered radiance is estimated via GGX importance sampling with a
//   low-discrepancy 2D Hammersley quasi-Monte-Carlo sequence and `n.l` weighting:
//
//     L_prefilter(R, roughness) = sum_i( L_env(L_i) * max(N . L_i, 0) )
//                               / sum_i( max(N . L_i, 0) )
//
// Shader stage:
//   - `cs_prefilter` (@compute, workgroup_size = 8 x 8 x 1):
//     Dispatched once per mip level `0..4` with `(ceil(mip_size / 8), ceil(mip_size / 8), 6)`.
//
// Bind group layout (`gpujs.ibl_prefilter_bgl` in `renderer/ibl.rs`):
//   - @group(0) @binding(0) : `env_cube` (`texture_cube<f32>`) — Stage 1 HDR cubemap
//   - @group(0) @binding(1) : `env_sampler` (`sampler`) — linear cubemap sampler
//   - @group(0) @binding(2) : `prefilter_out` (`texture_storage_2d_array<rgba16float, write>`)
//       Single-mip 6-layer `D2Array` storage view targeting the current mip level.
//   - @group(0) @binding(3) : `params` (`PrefilterParams`, uniform, 16 B)
// =============================================================================

const PI: f32 = 3.14159265359;

// Per-mip dispatch parameters.
// Rust correspondence: `PrefilterParamsGpu` in `crates/mojing-core/src/renderer/ibl.rs`.
// Size: 16 bytes (explicitly padded with `_pad0`/`_pad1` to satisfy WebGPU's
// 16-byte uniform struct alignment):
//   offset  0.. 4 : roughness    — perceptual roughness for this mip (`mip / 4.0`)
//   offset  4.. 8 : sample_count — QMC sample budget (32 for sharp mip 0; 128 for mips 1..4)
//   offset  8..16 : _pad0, _pad1 — explicit 16-byte alignment padding
struct PrefilterParams {
    roughness: f32,
    sample_count: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0)
var env_cube: texture_cube<f32>;

@group(0) @binding(1)
var env_sampler: sampler;

@group(0) @binding(2)
var prefilter_out: texture_storage_2d_array<rgba16float, write>;

@group(0) @binding(3)
var<uniform> params: PrefilterParams;

// Maps cubemap face index (0..5: +X, -X, +Y, -Y, +Z, -Z) and face UV [0, 1]^2
// to a normalized 3D world direction (WebGPU top-left v=0 cubemap convention).
fn cube_face_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let a = uv.x * 2.0 - 1.0;
    let b = 1.0 - uv.y * 2.0;
    switch face {
        case 0u: { return normalize(vec3<f32>( 1.0,  b, -a)); }
        case 1u: { return normalize(vec3<f32>(-1.0,  b,  a)); }
        case 2u: { return normalize(vec3<f32>( a,  1.0, -b)); }
        case 3u: { return normalize(vec3<f32>( a, -1.0,  b)); }
        case 4u: { return normalize(vec3<f32>( a,  b,  1.0)); }
        default: { return normalize(vec3<f32>(-a,  b, -1.0)); }
    }
}

// Base-2 Van der Corput radical inverse via SWAR 32-bit bit-reversal:
// reflects the binary bits of `bits_in` about the radix point to produce a
// low-discrepancy scalar in `[0, 1)`. The multiplier `2.3283064365386963e-10`
// is exact `2^-32 = 1.0 / 4294967296.0`.
fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = bits_in;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

// Generates the `i`-th point of a 2D Hammersley quasi-Monte-Carlo sequence of
// size `n`: `(i / n, Phi_2(i))` in `[0, 1)^2`. Converges substantially faster
// (~O(log(n)/n)) than pseudo-random white noise (~O(1/sqrt(n))) with zero
// spatial clumping artifacts.
fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radical_inverse_vdc(i));
}

// Draws a world-space microfacet half-vector `H` distributed according to the
// Trowbridge-Reitz GGX PDF `p(H) = D_GGX(N.H) * (N.H)` by inverting its CDF:
//   phi       = 2 * PI * xi.x
//   cos_theta = sqrt( (1 - xi.y) / (1 + (alpha^2 - 1) * xi.y) )
//   where `alpha = roughness^2` (Disney perceptual roughness remapping).
// Transforms the tangent-space `H` into world space using an orthonormal basis
// around `n` (switching the reference up vector near `|n.z| >= 0.999`).
fn importance_sample_ggx(xi: vec2<f32>, n: vec3<f32>, roughness: f32) -> vec3<f32> {
    let a = roughness * roughness;
    let phi = 2.0 * PI * xi.x;
    let cos_theta = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));

    let h = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    return normalize(tangent * h.x + bitangent * h.y + n * h.z);
}

@compute @workgroup_size(8, 8, 1)
fn cs_prefilter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(prefilter_out);
    if (gid.x >= dims.x || gid.y >= dims.y || gid.z >= 6u) {
        return;
    }

    // Epic Split-Sum isotropic assumption: N = R = V = cubemap texel direction.
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(dims.x), f32(dims.y));
    let n = cube_face_dir(gid.z, uv);
    let r = n;
    let v = r;

    var prefiltered = vec3<f32>(0.0);
    var total_weight = 0.0;
    let count = max(params.sample_count, 1u);

    for (var i = 0u; i < count; i = i + 1u) {
        let xi = hammersley(i, count);
        let h = importance_sample_ggx(xi, n, params.roughness);
        // Reflect view vector `v` across sampled microfacet normal `h` -> light dir `l`.
        let l = normalize(2.0 * dot(v, h) * h - v);
        let ndotl = max(dot(n, l), 0.0);
        if (ndotl > 0.0) {
            // Weight each upper-hemisphere sample by `N . L` (Karis heuristic),
            // which suppresses noisy grazing samples and matches energy closely.
            prefiltered += textureSampleLevel(env_cube, env_sampler, l, 0.0).rgb * ndotl;
            total_weight += ndotl;
        }
    }

    prefiltered = prefiltered / max(total_weight, 1e-4);
    textureStore(prefilter_out, vec2<i32>(i32(gid.x), i32(gid.y)), i32(gid.z), vec4<f32>(prefiltered, 1.0));
}
