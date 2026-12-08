// =============================================================================
// common/shadow.wgsl — Reverse-Z Hardware Comparison PCF Soft Shadow Sampling
// =============================================================================
//
// Pipeline role:
//   Included into `pbr.wgsl` via `#import "common/shadow.wgsl"`. Evaluates
//   directional soft shadow visibility in `[0.0, 1.0]` using WebGPU hardware
//   comparison PCF (`textureSampleCompareLevel` with `CompareFunction::GreaterEqual`)
//   against the Reverse-Z `Depth32Float` shadow map (`@group(0) @binding(7)`).
//
// Chrome Dawn / Tint Uniformity Note:
//   Uses `textureSampleCompareLevel(..., 0.0)` instead of `textureSampleCompare(...)`
//   so shadow sampling is 100% valid inside non-uniform control flow (after
//   alpha-mask `discard`, inside `receive_shadow` branches, and inside loops).
// =============================================================================

// 9-tap Vogel/Poisson disk offsets in texel units for smooth penumbra edges.
const SHADOW_POISSON_9: array<vec2<f32>, 9> = array<vec2<f32>, 9>(
    vec2<f32>( 0.0000,  0.0000),
    vec2<f32>( 0.9558, -0.1816),
    vec2<f32>( 0.5015, -0.3581),
    vec2<f32>( 0.6961,  0.3555),
    vec2<f32>(-0.0037, -0.5915),
    vec2<f32>( 0.1593,  0.0898),
    vec2<f32>(-0.6503,  0.0582),
    vec2<f32>( 0.1192,  0.9644),
    vec2<f32>(-0.5542, -0.7131),
);

// Bit 1 of `ObjectGpuData.ids.z`: set when the mesh/pool opts into receiving shadows.
const FLAG_RECEIVE_SHADOW: u32 = 2u;

// Evaluates directional soft shadow visibility in [0.0 (shadowed), 1.0 (fully lit)].
fn evaluate_directional_shadow(
    world_pos: vec3<f32>,
    geom_normal: vec3<f32>,
    mesh_flags: u32,
) -> f32 {
    if (shadow.bias_params.w < 0.5 || (mesh_flags & FLAG_RECEIVE_SHADOW) == 0u) {
        return 1.0;
    }

    // Offset receiver along geometric normal in world space (`bias_params.y` is pre-scaled
    // by `texel_world_size` on CPU) to eliminate shadow acne on grazing slopes.
    let biased_pos = world_pos + geom_normal * shadow.bias_params.y;
    let light_clip = shadow.light_view_proj * vec4<f32>(biased_pos, 1.0);
    let ndc = light_clip.xyz / max(light_clip.w, 1e-6);

    // WebGPU NDC [-1, 1] x [-1, 1] -> texture UV [0, 1] x [0, 1] with top-left Y flip.
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);

    // Outside the orthographic shadow frustum -> smoothly unshadowed.
    if (uv.x <= 0.0 || uv.x >= 1.0 || uv.y <= 0.0 || uv.y >= 1.0 || ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }

    // Reverse-Z depth comparison: closer surfaces have LARGER depth values.
    // Adding `depth_bias` nudges the receiver slightly closer to the light so self-shadowing
    // passes `receiver_depth >= occluder_depth` cleanly.
    let depth_ref = clamp(ndc.z + shadow.bias_params.x, 0.0, 1.0);
    let texel = shadow.bias_params.z;

    // Interleaved per-pixel rotation breaks up structured PCF banding into soft noise.
    let hash = fract(sin(dot(world_pos.xz, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    let angle = hash * 6.2831853;
    let c = cos(angle);
    let s = sin(angle);
    let rot = mat2x2<f32>(vec2<f32>(c, s), vec2<f32>(-s, c));
    let spread = texel * 1.75;

    var visibility = 0.0;
    for (var i = 0u; i < 9u; i = i + 1u) {
        let offset = (rot * SHADOW_POISSON_9[i]) * spread;
        visibility += textureSampleCompareLevel(
            shadow_map,
            shadow_sampler,
            clamp(uv + offset, vec2<f32>(0.001), vec2<f32>(0.999)),
            depth_ref,
        );
    }
    return visibility * (1.0 / 9.0);
}
