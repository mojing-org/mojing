// =============================================================================
// compute/ibl_irradiance.wgsl — IBL Stage 2: Diffuse Irradiance Convolution
// =============================================================================
//
// Pipeline role:
//   Stage 2 of `IblGenerator` (`crates/mojing-core/src/renderer/ibl.rs`).
//   Convolves the Stage 1 environment cubemap over the upper hemisphere around
//   each surface normal `N` to produce a low-frequency diffuse irradiance
//   cubemap (`32 x 32 x 6`, `Rgba16Float`), sampled at `@group(0) @binding(2)`
//   in `pbr.wgsl`.
//
// Integral being approximated (Lambertian diffuse pre-divided by PI):
//
//   L_diffuse(N) = (1 / PI) * integral_{Omega} L_i(w) * (N . w) dw
//                = (1 / PI) * integral_{0}^{2*PI} integral_{0}^{PI/2}
//                      L_i(theta, phi) * cos(theta) * sin(theta) d(theta) d(phi)
//
//   Using a uniform Riemann grid of `N_phi x N_theta` midpoint samples over
//   `phi in [0, 2*PI]` and `theta in [0, PI/2]`:
//     d(phi)   = (2*PI) / N_phi
//     d(theta) = (PI/2) / N_theta
//     (1 / PI) * d(phi) * d(theta) = (1 / PI) * (PI^2 / (N_phi * N_theta))
//                                  = PI / sample_count
//   Hence multiplying the accumulated `L_i * cos(theta) * sin(theta)` sum by
//   `PI / sample_count` yields exact PI-normalized diffuse irradiance, so
//   `pbr.wgsl` simply evaluates `irradiance * base_color.rgb` without another `/ PI`.
//
// Shader stage:
//   - `cs_irradiance` (@compute, workgroup_size = 8 x 8 x 1):
//     Dispatched with `(ceil(32 / 8), ceil(32 / 8), 6)` workgroups.
//
// Bind group layout (`gpujs.ibl_irradiance_bgl` in `renderer/ibl.rs`):
//   - @group(0) @binding(0) : `env_cube` (`texture_cube<f32>`) — Stage 1 HDR cubemap
//   - @group(0) @binding(1) : `env_sampler` (`sampler`) — linear cubemap sampler
//   - @group(0) @binding(2) : `irradiance_out` (`texture_storage_2d_array<rgba16float, write>`)
// =============================================================================

const PI: f32 = 3.14159265359;

@group(0) @binding(0)
var env_cube: texture_cube<f32>;

@group(0) @binding(1)
var env_sampler: sampler;

@group(0) @binding(2)
var irradiance_out: texture_storage_2d_array<rgba16float, write>;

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

@compute @workgroup_size(8, 8, 1)
fn cs_irradiance(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(irradiance_out);
    if (gid.x >= dims.x || gid.y >= dims.y || gid.z >= 6u) {
        return;
    }

    // Center-of-texel UV -> target hemisphere normal `normal` for this cubemap texel.
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(dims.x), f32(dims.y));
    let normal = cube_face_dir(gid.z, uv);

    // Construct an orthonormal tangent frame (right, up, normal) around `normal`.
    // Switch reference up-vector away from +Y near the poles (`|normal.y| >= 0.999`)
    // to prevent a degenerate zero-length cross product.
    let up_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(normal.y) < 0.999);
    let right = normalize(cross(up_ref, normal));
    let up = cross(normal, right);

    // Midpoint-rule hemispherical Riemann integration: 32 azimuth x 12 elevation
    // = 384 samples per texel (fast startup convolution on 32x32x6 faces).
    var irradiance = vec3<f32>(0.0);
    let phi_steps = 32u;
    let theta_steps = 12u;
    var sample_count = 0.0;

    for (var ip = 0u; ip < phi_steps; ip = ip + 1u) {
        let phi = (f32(ip) + 0.5) / f32(phi_steps) * 2.0 * PI;
        let cos_p = cos(phi);
        let sin_p = sin(phi);
        for (var it = 0u; it < theta_steps; it = it + 1u) {
            let theta = (f32(it) + 0.5) / f32(theta_steps) * (0.5 * PI);
            let sin_t = sin(theta);
            let cos_t = cos(theta);

            // Spherical -> tangent-space unit vector -> world-space sample ray.
            let tangent_sample = vec3<f32>(sin_t * cos_p, sin_t * sin_p, cos_t);
            let sample_dir = tangent_sample.x * right + tangent_sample.y * up + tangent_sample.z * normal;
            let radiance = textureSampleLevel(env_cube, env_sampler, sample_dir, 0.0).rgb;
            // Weight by Lambertian foreshortening `cos(theta)` AND spherical
            // solid-angle Jacobian `sin(theta)` (`dw = sin(theta) d(theta) d(phi)`).
            irradiance += radiance * cos_t * sin_t;
            sample_count += 1.0;
        }
    }

    // Apply Riemann normalization factor `(1/PI) * (2*PI) * (PI/2) / N = PI / N`.
    irradiance = PI * irradiance / max(sample_count, 1.0);
    textureStore(irradiance_out, vec2<i32>(i32(gid.x), i32(gid.y)), i32(gid.z), vec4<f32>(irradiance, 1.0));
}
