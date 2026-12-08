// =============================================================================
// compute/ibl_brdf_lut.wgsl — IBL Split-Sum Environment BRDF Integration LUT
// =============================================================================
//
// Pipeline role:
//   Executed ONCE at engine startup inside `IblGenerator::new`
//   (`crates/mojing-core/src/renderer/ibl.rs`) to pre-integrate the environment-
//   independent second half of Epic Games' Split-Sum IBL approximation into a
//   2D `256 x 256` `Rgba16Float` lookup table (`gpujs.ibl_brdf_lut`), sampled at
//   `@group(0) @binding(4)` in `pbr.wgsl`.
//
// Mathematical derivation (Split-Sum Part 2):
//   The directional albedo of the Cook-Torrance specular BRDF under uniform
//   white incident radiance `L_i = 1` is:
//
//     integral_{Omega} f_spec(v, l) * (n . l) dl
//       = integral_{Omega} [ (D * G * F) / (4 * (n.v) * (n.l)) ] * (n.l) dl
//
//   Factoring Schlick Fresnel `F(v, h) = F0 + (1 - F0) * Fc` where
//   `Fc = (1 - (v.h))^5` splits the integral cleanly into an affine function of `F0`:
//
//     = F0 * A(n.v, roughness) + B(n.v, roughness)
//
//   Importance sampling `H` from the GGX PDF `p(H) = D * (n.h)` with reflection
//   Jacobian `dL / dH = 4 * (v.h)` gives the exact Monte-Carlo estimator weight:
//
//     [ (D * G) / (4 * (n.v) * (n.l)) * (n.l) ] / [ D * (n.h) / (4 * (v.h)) ]
//       = (G * (v.h)) / ((n.h) * (n.v))   == `g_vis`
//
//   Hence:
//     - Red channel   `scale = A = (1 / N) * sum_i (1 - Fc) * g_vis`
//     - Green channel `bias  = B = (1 / N) * sum_i      Fc  * g_vis`
//   In `pbr.wgsl`, specular IBL is reconstructed in two ALU ops as:
//     `prefiltered * (f_ibl * brdf.x + brdf.y)`
//
// Coordinate mapping:
//   - X axis (`gid.x`) -> `n.v` in `(0, 1]`
//   - Y axis (`gid.y`) -> perceptual `roughness` in `(0, 1]`
//
// Shader stage:
//   - `cs_brdf_lut` (@compute, workgroup_size = 8 x 8 x 1):
//     Dispatched once with `(ceil(256 / 8), ceil(256 / 8), 1)` workgroups.
//
// Bind group layout (`gpujs.ibl_brdf_bgl` in `renderer/ibl.rs`):
//   - @group(0) @binding(0) : `brdf_lut_out` (`texture_storage_2d<rgba16float, write>`)
// =============================================================================

const PI: f32 = 3.14159265359;

@group(0) @binding(0)
var brdf_lut_out: texture_storage_2d<rgba16float, write>;

// Base-2 Van der Corput radical inverse via 32-bit SWAR bit reversal (`bits * 2^-32`).
fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = bits_in;
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

// 2D Hammersley quasi-Monte-Carlo sample `(i / n, Phi_2(i))` in `[0, 1)^2`.
fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), radical_inverse_vdc(i));
}

// GGX importance sampling directly in local tangent space where `N = (0, 0, 1)`
// (no tangent-to-world transform needed since the LUT is rotationally symmetric
// around `N` and depends solely on `(n.v, roughness)`).
fn importance_sample_ggx(xi: vec2<f32>, roughness: f32) -> vec3<f32> {
    let a = roughness * roughness;
    let phi = 2.0 * PI * xi.x;
    let cos_theta = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    return vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
}

// Schlick-GGX geometry obstruction term for IBL (`k_IBL = roughness^2 / 2`).
// Note: IBL deliberately uses `k = a / 2 = roughness^2 / 2` (different from
// direct-lighting `k = (roughness + 1)^2 / 8` in `common/brdf.wgsl`), following
// Brian Karis's Epic UE4 PBR formulation so smooth mirrors preserve full energy.
fn geom_schlick_ggx_ibl(ndotv: f32, roughness: f32) -> f32 {
    let k = (roughness * roughness) * 0.5;
    return ndotv / max(ndotv * (1.0 - k) + k, 1e-5);
}

// Separable Smith masking-shadowing term for IBL: `G = G1(n.v) * G1(n.l)`.
fn geom_smith_ibl(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    return geom_schlick_ggx_ibl(ndotv, roughness) * geom_schlick_ggx_ibl(ndotl, roughness);
}

@compute @workgroup_size(8, 8, 1)
fn cs_brdf_lut(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(brdf_lut_out);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }

    // Map texel centers to `(ndotv, roughness)` with a `1e-3` lower floor to
    // avoid grazing-angle / zero-roughness division singularities.
    let ndotv = max((f32(gid.x) + 0.5) / f32(dims.x), 1e-3);
    let roughness = max((f32(gid.y) + 0.5) / f32(dims.y), 1e-3);

    // Canonical view vector in the XZ plane for tangent-space normal N = (0, 0, 1):
    // `v = (sin(theta_v), 0, cos(theta_v))` with `n.v = v.z = ndotv`.
    let v = vec3<f32>(sqrt(max(1.0 - ndotv * ndotv, 0.0)), 0.0, ndotv);
    var a_acc = 0.0;
    var b_acc = 0.0;
    let sample_count = 128u;

    for (var i = 0u; i < sample_count; i = i + 1u) {
        let xi = hammersley(i, sample_count);
        let h = importance_sample_ggx(xi, roughness);
        let l = normalize(2.0 * dot(v, h) * h - v);

        // In tangent space where N = (0, 0, 1), dot(N, X) simplifies to `X.z`.
        let ndotl = max(l.z, 0.0);
        let ndoth = max(h.z, 0.0);
        let vdoth = max(dot(v, h), 0.0);

        if (ndotl > 0.0) {
            let g = geom_smith_ibl(ndotv, ndotl, roughness);
            // Importance-sampled Cook-Torrance visibility weight:
            //   g_vis = (G * (v.h)) / ((n.h) * (n.v))
            let g_vis = (g * vdoth) / max(ndoth * ndotv, 1e-5);
            let fc = pow(1.0 - vdoth, 5.0);
            a_acc += (1.0 - fc) * g_vis;
            b_acc += fc * g_vis;
        }
    }

    // Store (scale, bias) in RG channels; B=0.0, A=1.0 for Rgba16Float compatibility
    // (WebGPU `texture_storage_2d` universally supports `rgba16float`, whereas
    // `rg16float` is not a core storage texture format).
    let scale = a_acc / f32(sample_count);
    let bias = b_acc / f32(sample_count);
    textureStore(brdf_lut_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(scale, bias, 0.0, 1.0));
}
