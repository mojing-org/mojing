// =============================================================================
// common/brdf.wgsl — Physically Based Cook-Torrance Microfacet BRDF Library
// =============================================================================
//
// Pipeline role:
//   Pure math module imported by `pbr.wgsl` via `#import "common/brdf.wgsl"`.
//   Declares no bind groups or entry points. Implements the metallic-roughness
//   glTF 2.0 / Epic UE4 Cook-Torrance microfacet reflectance model:
//
//     f(l, v) = f_diffuse + f_specular
//             = k_d * (albedo / PI) + (D(h) * G(l, v) * F(v, h)) / (4 * (n.v) * (n.l))
//
//   where:
//     - D : Trowbridge-Reitz GGX Normal Distribution Function (`distribution_ggx`)
//     - G : Smith separable masking-shadowing using Schlick-GGX (`geometry_smith`)
//     - F : Schlick Fresnel approximation (`fresnel_schlick` / `fresnel_schlick_roughness`)
//     - k_d = (1 - F) * (1 - metallic) guarantees energy conservation between
//       specular reflection and subsurface diffuse scattering, and forces
//       pure conductors (`metallic = 1.0`) to have zero diffuse reflectance.
// =============================================================================

const PI: f32 = 3.14159265359;

// Trowbridge-Reitz GGX Normal Distribution Function D(n, h, alpha):
//
//   D(h) = alpha^2 / ( PI * ( (n.h)^2 * (alpha^2 - 1) + 1 )^2 )
//
// Uses Disney/Burley perceptual roughness remapping `alpha = roughness^2` so
// linear artist sliders produce perceptually uniform highlight widths.
// The `max(..., 1e-6)` floor prevents division-by-zero NaNs on mirror surfaces
// (`roughness -> 0` when `n.h == 1`).
fn distribution_ggx(ndoth: f32, roughness: f32) -> f32 {
    let a = roughness * roughness;
    let a2 = a * a;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * denom * denom, 1e-6);
}

// Single-direction Schlick-GGX microfacet obstruction term G1(n.x):
//
//   G1(n.x) = (n.x) / ( (n.x) * (1 - k) + k )
//
// For direct analytical lights, Disney/UE4 remaps roughness to reduce overly
// "hot" grazing specular edges: `k = (roughness + 1)^2 / 8`.
// (Contrast with `ibl_brdf_lut.wgsl`, which uses `k_IBL = roughness^2 / 2`.)
fn geometry_schlick_ggx(ndotx: f32, roughness: f32) -> f32 {
    let r = roughness + 1.0;
    let k = (r * r) / 8.0;
    return ndotx / max(ndotx * (1.0 - k) + k, 1e-6);
}

// Separable Smith masking-shadowing function:
//   G(n, v, l) = G1(n.v) * G1(n.l)
// Models both geometric masking (microfacets occluding the view ray `v`) and
// geometric shadowing (microfacets occluding the light ray `l`).
fn geometry_smith(ndotv: f32, ndotl: f32, roughness: f32) -> f32 {
    return geometry_schlick_ggx(ndotv, roughness) * geometry_schlick_ggx(ndotl, roughness);
}

// Schlick Fresnel approximation for direct lighting:
//   F(v, h) = F0 + (1 - F0) * (1 - cos_theta)^5
// `f0` is reflectance at normal incidence (~0.04 for dielectrics, tinted by
// `albedo` for metals). As grazing angle approaches 90 deg (`cos_theta -> 0`),
// reflectance smoothly approaches 1.0 regardless of base material.
fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// Sebastien Lagarde's roughness-attenuated Schlick Fresnel for IBL diffuse/specular split:
//   F_rough(n, v) = F0 + (max(1 - roughness, F0) - F0) * (1 - cos_theta)^5
// Because indirect irradiance integrates over the entire hemisphere (there is no
// single half-vector `h`), unattenuated Fresnel produces overly bright grazing
// reflections on rough matte surfaces. Capping the grazing asymptote by
// `max(1 - roughness, F0)` keeps rough dielectric silhouettes physically grounded.
fn fresnel_schlick_roughness(cos_theta: f32, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let max_f = max(vec3<f32>(1.0 - roughness), f0);
    return f0 + (max_f - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

// Evaluates the full Cook-Torrance BRDF multiplied by the foreshortening factor
// `max(dot(n, l), 0.0)`, ready to be multiplied directly by incoming light radiance.
//
// Parameters:
//   - n         : unit surface shading normal (world space)
//   - v         : unit vector from fragment toward camera (world space)
//   - l         : unit vector from fragment toward light (world space)
//   - albedo    : linear RGB base color
//   - metallic  : conductor factor in [0, 1]
//   - roughness : perceptual roughness clamped to [0.04, 1]
//   - f0        : normal-incidence Fresnel reflectance = mix(0.04, albedo, metallic)
fn evaluate_brdf(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ndotv = max(dot(n, v), 1e-4);
    let h = normalize(v + l);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    let ndf = distribution_ggx(ndoth, roughness);
    let geom = geometry_smith(ndotv, ndotl, roughness);
    let fresnel = fresnel_schlick(vdoth, f0);

    // Cook-Torrance specular lobe: (D * G * F) / (4 * (n.v) * (n.l)).
    let specular = (ndf * geom * fresnel) / max(4.0 * ndotv * ndotl, 1e-5);

    // Energy-conserving diffuse/specular split:
    //   1. `(1 - fresnel)` is the fraction of light NOT reflected specularly
    //      (available to refract into the substrate).
    //   2. `(1 - metallic)` eliminates diffuse scattering for metals, whose free
    //      electrons absorb refracted energy rather than re-emitting diffusely.
    let kd = (vec3<f32>(1.0) - fresnel) * (1.0 - metallic);
    let diffuse = kd * albedo / PI;

    return (diffuse + specular) * ndotl;
}

// glTF 2.0 KHR_lights_punctual physical inverse-square attenuation with smooth
// finite-range windowing (Karis / UE4):
//
//   atten(d, R) = (1 / max(d^2, 0.01)) * clamp(1 - (d / R)^4, 0, 1)^2
//
// - Clamping `d^2 >= 0.01` prevents infinite brightness spikes when a light
//   approaches or intersects a surface.
// - When `range <= 0.0`, the light has unbounded inverse-square falloff.
// - Otherwise, the quartic window smoothly drives both value and derivative to
//   zero at `dist == range` so finite-range lights never exhibit hard pop-in rings.
fn evaluate_range_attenuation(dist: f32, range: f32) -> f32 {
    let inv_sq = 1.0 / max(dist * dist, 0.01);
    if (range <= 0.0) {
        return inv_sq;
    }
    let ratio = dist / range;
    let r2 = ratio * ratio;
    let smooth_window = clamp(1.0 - r2 * r2, 0.0, 1.0);
    return inv_sq * smooth_window * smooth_window;
}
