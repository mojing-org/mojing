// =============================================================================
// pbr.wgsl — Primary Metallic-Roughness PBR Forward Shader (Vertex + Fragment)
// =============================================================================
//
// Pipeline role:
//   Main physically-based rendering shader for opaque, alpha-masked, and
//   alpha-blended meshes (both standard draws and GPU-culled instanced pools).
//   Combines glTF 2.0 metallic-roughness texture channels, tangent-space normal
//   mapping (with cotangent-frame derivative fallback), multi-light Cook-Torrance
//   direct illumination (up to 4 directional + 64 point/spot lights), split-sum
//   Image-Based Lighting (IBL), emissive radiance, and ACES Filmic tone mapping.
//
// Preprocessor imports & conditional compilation (`crates/mojing-core/src/shader/mod.rs`):
//   - `#import "common/frame.wgsl"` — `@group(0)` frame/light/IBL bindings, `ObjectGpuData`,
//     `rotate_y()`, and `aces_filmic()`.
//   - `#import "common/brdf.wgsl"`  — GGX / Smith-Schlick / Schlick-Fresnel BRDF & attenuation.
//   - `#ifndef HDR_OUTPUT`          — applies ACES Filmic tone mapping for LDR swapchains;
//     define `HDR_OUTPUT` when rendering into a floating-point HDR post-processing target.
//
// Shader stages:
//   - `vs_main` (@vertex)   : Fetches `ObjectGpuData` via `visible_indices[instance_index]`,
//     transforms position/normal/tangent into world space, and projects to Reverse-Z clip space.
//   - `fs_main` (@fragment) : Evaluates material textures, normal mapping, direct lights,
//     split-sum IBL, emissive, and tone mapping while strictly obeying WebGPU / Dawn-Tint
//     uniformity analysis rules.
//
// Bind group layout:
//   - @group(0)             : Defined by `common/frame.wgsl` (`frame`, `lights`,
//       `ibl_irradiance`, `ibl_prefilter`, `ibl_brdf_lut`, `ibl_sampler`).
//   - @group(1) @binding(0) : `material` (`PbrMaterialUniform`, uniform, 64 B)
//   - @group(1) @binding(1) : `base_color_tex` (`texture_2d<f32>`, sRGB -> linear on sample)
//   - @group(1) @binding(2) : `normal_tex` (`texture_2d<f32>`, linear tangent-space XYZ)
//   - @group(1) @binding(3) : `metallic_roughness_tex` (`texture_2d<f32>`, linear G=rough, B=metal)
//   - @group(1) @binding(4) : `occlusion_tex` (`texture_2d<f32>`, linear R=ambient occlusion)
//   - @group(1) @binding(5) : `emissive_tex` (`texture_2d<f32>`, sRGB -> linear on sample)
//   - @group(1) @binding(6) : `material_sampler` (`sampler`, filtering)
//   - @group(2) @binding(0) : `objects` (`array<ObjectGpuData>`, storage read, 176 B stride)
//   - @group(2) @binding(1) : `visible_indices` (`array<u32>`, storage read)
//
//   Note: Unassigned material texture slots are bound to 1x1 neutral fallback
//   textures on the host (white for baseColor/MR/AO/emissive, flat (0.5,0.5,1.0)
//   for normal) so the fragment shader can sample every map unconditionally in
//   uniform control flow without branching on texture presence.
// =============================================================================

#import "common/frame.wgsl"
#import "common/brdf.wgsl"
#import "common/shadow.wgsl"

// Per-material PBR parameters and mode flags.
// Rust correspondence: `PbrMaterialUniformGpu` in `crates/mojing-core/src/resource/material.rs`.
// Size: 64 bytes (4 x 16-byte vectors; compile-time asserted in Rust):
//   offset  0..16 : base_color      — linear RGBA albedo and opacity multiplier
//   offset 16..32 : emissive_cutoff — rgb = linear emissive multiplier, w = alpha mask cutoff
//   offset 32..48 : pbr_params      — x = metallic [0..1], y = roughness [0.04..1],
//                                     z = normal map XY scale, w = occlusion strength [0..1]
//   offset 48..64 : flags           — x = texture presence bitmask (bit0=base, bit1=normal,
//                                         bit2=MR, bit3=AO, bit4=emissive),
//                                     y = alpha_mode (0=Opaque, 1=Mask, 2=Blend),
//                                     z = double_sided (0=back-face culled, 1=double-sided),
//                                     w = unused padding
struct PbrMaterialUniform {
    base_color: vec4<f32>,
    emissive_cutoff: vec4<f32>,
    pbr_params: vec4<f32>,       // x=metallic, y=roughness, z=normal_scale, w=ao_strength
    flags: vec4<u32>,            // x=tex_mask, y=alpha_mode (0=opaque,1=mask,2=blend), z=double_sided, w=unused
};

@group(1) @binding(0)
var<uniform> material: PbrMaterialUniform;

@group(1) @binding(1)
var base_color_tex: texture_2d<f32>;

@group(1) @binding(2)
var normal_tex: texture_2d<f32>;

@group(1) @binding(3)
var metallic_roughness_tex: texture_2d<f32>;

@group(1) @binding(4)
var occlusion_tex: texture_2d<f32>;

@group(1) @binding(5)
var emissive_tex: texture_2d<f32>;

@group(1) @binding(6)
var material_sampler: sampler;

#ifdef PBR_HOOKS
@group(1) @binding(7)
var<uniform> custom: array<vec4<f32>, 16>;

struct PbrHookVertexInput {
    position: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
    instance_id: u32,
    time: f32,
};

struct PbrHookFragmentInput {
    base_color: vec4<f32>,
    metallic: f32,
    roughness: f32,
    emissive: vec3<f32>,
    world_pos: vec3<f32>,
    world_normal: vec3<f32>,
    uv: vec2<f32>,
    time: f32,
};

// __GPUJS_PBR_HOOK_FUNCTIONS__
#endif

@group(2) @binding(0)
var<storage, read> objects: array<ObjectGpuData>;

@group(2) @binding(1)
var<storage, read> visible_indices: array<u32>;

// Bit 1 of `material.flags.x`: set when a user normal map is bound at `@binding(2)`.
const FLAG_HAS_NORMAL_MAP: u32 = 2u;

// Interleaved mesh vertex attributes plus hardware instance index.
// `tangent.w` stores the MikkTSpace handedness sign (+1.0 or -1.0) so the
// bitangent can be reconstructed as `cross(N, T) * tangent.w`.
struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) tangent: vec4<f32>,
    @builtin(instance_index) instance_index: u32,
};

// Interpolated vertex-to-fragment attributes.
struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) instance_color: vec4<f32>,
    @location(5) @interpolate(flat) mesh_flags: u32,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    // Map compacted draw instance index -> source object slot in `objects[]`.
    let obj_idx = visible_indices[in.instance_index];
    let obj = objects[obj_idx];

    // Transform position by `model`, normal by inverse-transpose `normal_matrix`,
    // and tangent direction by `model` (tangents lie within the surface plane,
    // so they transform like displacement vectors rather than covectors).
    var local_pos = in.position;
#ifdef PBR_HOOKS
    let hook_v_in = PbrHookVertexInput(
        in.position,
        in.normal,
        in.uv,
        obj.ids.y,
        frame.viewport_time.z,
    );
    local_pos += hook_vertex(hook_v_in);
#endif
    let world_pos4 = obj.model * vec4<f32>(local_pos, 1.0);
    let world_normal = normalize((obj.normal_matrix * vec4<f32>(in.normal, 0.0)).xyz);
    let world_tangent_xyz = normalize((obj.model * vec4<f32>(in.tangent.xyz, 0.0)).xyz);

    var out: VertexOutput;
    out.clip_position = frame.view_proj * world_pos4;
    out.world_pos = world_pos4.xyz;
    out.world_normal = world_normal;
    out.world_tangent = vec4<f32>(world_tangent_xyz, in.tangent.w);
    out.uv = in.uv;
    out.instance_color = obj.base_color;
    out.mesh_flags = obj.ids.z;
    return out;
}

@fragment
fn fs_main(in: VertexOutput, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {
    // =========================================================================
    // WebGPU / Chrome Dawn-Tint Uniformity Analysis Requirement:
    //   `textureSample()` and explicit screen-space derivatives (`dpdx`/`dpdy`)
    //   rely on hardware 2x2 pixel quad helper-lane finite differences to
    //   compute mip-level gradients and tangent frames. The WGSL specification
    //   (strictly enforced at pipeline creation by Dawn's Tint compiler) REJECTS
    //   any shader that invokes `textureSample`, `dpdx`, or `dpdy` inside
    //   non-uniform control flow — including:
    //     1. Anywhere *after* a conditional `discard` driven by a non-uniform
    //        value (like per-pixel `base_color.a`), because helper lanes may
    //        diverge across the 2x2 quad;
    //     2. Inside any `if` whose condition depends on interpolated vertex
    //        attributes (`length(in.world_tangent.xyz) > 1e-4`), `@builtin(front_facing)`,
    //        or storage buffer values indexed by non-uniform data.
    //
    //   Therefore, ALL 5 implicit-LOD material texture samples AND ALL 4
    //   screen-space derivatives (`dpdx`/`dpdy` for the cotangent fallback) are
    //   hoisted unconditionally to the top of `fs_main` in provably uniform
    //   control flow BEFORE alpha-mask `discard` or any per-fragment branch.
    // =========================================================================
    let base_sample = textureSample(base_color_tex, material_sampler, in.uv);
    let normal_sample = textureSample(normal_tex, material_sampler, in.uv);
    let mr_sample = textureSample(metallic_roughness_tex, material_sampler, in.uv);
    let ao_sample = textureSample(occlusion_tex, material_sampler, in.uv).r;
    let emissive_sample = textureSample(emissive_tex, material_sampler, in.uv).rgb;

    // Precomputed screen-space partial derivatives of world position and UV
    // across the 2x2 pixel quad, used below if the mesh lacks vertex tangents.
    let dp1 = dpdx(in.world_pos);
    let dp2 = dpdy(in.world_pos);
    let duv1 = dpdx(in.uv);
    let duv2 = dpdy(in.uv);

    // Combine texture albedo (decoded sRGB->linear by GPU), material factor, and
    // per-instance color tint.
    var base_color = base_sample * material.base_color * in.instance_color;

    // Alpha Mode: 1 = Mask (glTF alphaCutoff discard).
    // Safe to discard here because all derivative-dependent ops have already run.
    if (material.flags.y == 1u && base_color.a < material.emissive_cutoff.w) {
        discard;
    }

    // glTF 2.0 channel packing: metallicRoughnessTexture stores roughness in G
    // and metallic in B. Roughness is clamped to >= 0.04 to prevent GGX NDF
    // highlight aliasing and division singularities on mirror surfaces.
    var roughness = clamp(mr_sample.g * material.pbr_params.y, 0.04, 1.0);
    var metallic = clamp(mr_sample.b * material.pbr_params.x, 0.0, 1.0);
    // Blend between unoccluded (1.0) and sampled AO by `occlusion_strength`.
    let ao = mix(1.0, ao_sample, material.pbr_params.w);
    var emissive = emissive_sample * material.emissive_cutoff.rgb;

    // Flip geometric normal on back-facing triangles when the material is double-sided.
    var geom_n = normalize(in.world_normal);
    if (!is_front && material.flags.z != 0u) {
        geom_n = -geom_n;
    }

#ifdef PBR_HOOKS
    let hook_f_in = PbrHookFragmentInput(
        base_color,
        metallic,
        roughness,
        emissive,
        in.world_pos,
        geom_n,
        in.uv,
        frame.viewport_time.z,
    );
    let hook_f_out = hook_fragment(hook_f_in);
    base_color = hook_f_out.base_color;
    metallic = clamp(hook_f_out.metallic, 0.0, 1.0);
    roughness = clamp(hook_f_out.roughness, 0.04, 1.0);
    emissive = hook_f_out.emissive;
    geom_n = normalize(hook_f_out.world_normal);
#endif

    // Tangent-space normal mapping.
    var n = geom_n;
    if ((material.flags.x & FLAG_HAS_NORMAL_MAP) != 0u) {
        // Unpack [0, 1] RGB texel into [-1, 1] tangent-space normal and apply XY scale.
        let map_n = normal_sample.xyz * 2.0 - vec3<f32>(1.0);
        let scaled_n = normalize(vec3<f32>(
            map_n.x * material.pbr_params.z,
            map_n.y * material.pbr_params.z,
            map_n.z
        ));

        let t_len = length(in.world_tangent.xyz);
        if (t_len > 1e-4) {
            // Gram-Schmidt re-orthogonalization of interpolated vertex tangent
            // against `geom_n`, then reconstruct handed bitangent via `tangent.w`.
            let t = normalize(in.world_tangent.xyz - geom_n * dot(geom_n, in.world_tangent.xyz));
            let b = cross(geom_n, t) * in.world_tangent.w;
            n = normalize(t * scaled_n.x + b * scaled_n.y + geom_n * scaled_n.z);
        } else {
            // Christian Schuler's derivative-based cotangent frame fallback for
            // meshes authored without vertex tangents (uses the `dp1/dp2/duv1/duv2`
            // derivatives precomputed in uniform control flow above).
            let dp2perp = cross(dp2, geom_n);
            let dp1perp = cross(geom_n, dp1);
            let t_raw = dp2perp * duv1.x + dp1perp * duv2.x;
            let b_raw = dp2perp * duv1.y + dp1perp * duv2.y;
            let inv_max = inverseSqrt(max(dot(t_raw, t_raw), dot(b_raw, b_raw)) + 1e-8);
            n = normalize(t_raw * inv_max * scaled_n.x + b_raw * inv_max * scaled_n.y + geom_n * scaled_n.z);
        }
    }

    let v = normalize(frame.camera_pos.xyz - in.world_pos);
    let ndotv = max(dot(n, v), 1e-4);
    // Dielectric base reflectance F0 = 4% (IOR ~ 1.5); metals tint F0 by albedo.
    let f0 = mix(vec3<f32>(0.04), base_color.rgb, metallic);

    // Accumulator for direct outgoing radiance L_o from all analytical lights.
    var lo = vec3<f32>(0.0);

    // Directional Lights (up to 4): infinite-distance parallel rays, no distance attenuation.
    // Primary shadow-casting directional light (`color_shadow_idx.w >= 0.0`) modulates radiance
    // by Reverse-Z hardware PCF shadow visibility.
    let dir_count = min(lights.counts.x, 4u);
    for (var i = 0u; i < dir_count; i = i + 1u) {
        let dl = lights.dir_lights[i];
        let l = normalize(dl.direction_intensity.xyz);
        var shadow_vis = 1.0;
        if (dl.color_shadow_idx.w >= 0.0) {
            shadow_vis = evaluate_directional_shadow(in.world_pos, geom_n, in.mesh_flags);
        }
        let radiance = dl.color_shadow_idx.rgb * dl.direction_intensity.w * shadow_vis;
        lo += evaluate_brdf(n, v, l, base_color.rgb, metallic, roughness, f0) * radiance;
    }

    // Point & Spot Lights (up to 64): physical inverse-square + range-windowed attenuation.
    let punctual_count = min(lights.counts.y, 64u);
    for (var i = 0u; i < punctual_count; i = i + 1u) {
        let pl = lights.punctual_lights[i];
        let to_light = pl.position_range.xyz - in.world_pos;
        let dist = length(to_light);
        if (pl.position_range.w > 0.0 && dist >= pl.position_range.w) {
            continue;
        }
        let l = to_light / max(dist, 1e-4);
        var atten = evaluate_range_attenuation(dist, pl.position_range.w);

        // Spot light angular cone attenuation (`direction_type.w == 1.0`).
        // `cone_params.z` precomputes `1 / max(cos_inner - cos_outer, 1e-4)`.
        if (pl.direction_type.w > 0.5) {
            let cos_angle = dot(-l, normalize(pl.direction_type.xyz));
            let spot_factor = clamp((cos_angle - pl.cone_params.y) * pl.cone_params.z, 0.0, 1.0);
            atten *= spot_factor * spot_factor;
        }

        if (atten > 1e-5) {
            let radiance = pl.color_intensity.rgb * pl.color_intensity.w * atten;
            lo += evaluate_brdf(n, v, l, base_color.rgb, metallic, roughness, f0) * radiance;
        }
    }

    // =========================================================================
    // Image-Based Lighting (Epic Games Split-Sum Approximation)
    //
    // Why `textureSampleLevel` instead of `textureSample` here:
    //   1. Uniformity safety: This block executes *after* the alpha-mask `discard`
    //      and inside a branch (`lights.counts.z != 0u`, read from a storage
    //      buffer, which Tint treats as non-uniform). `textureSampleLevel` uses
    //      an explicit mip level and does NOT require implicit quad derivatives,
    //      so it is valid in ANY control flow!
    //   2. Physical correctness: The specular prefilter mip level is governed by
    //      material `roughness`, NOT by screen-space UV footprints.
    //
    // Split-sum equation:
    //   L_IBL = ( k_d * E(n) * albedo + L_prefilter(r, rough) * (F * A + B) ) * AO * env_intensity
    //   where (A, B) = BRDF_LUT(n.v, roughness) encodes the pre-integrated GGX
    //   Fresnel scale and bias terms generated by `ibl_brdf_lut.wgsl`.
    // =========================================================================
    var ambient = vec3<f32>(0.03) * base_color.rgb * ao;
    if (lights.counts.z != 0u) {
        let env_rot = lights.env_params.y;
        let n_env = rotate_y(n, env_rot);
        let r_env = rotate_y(reflect(-v, n), env_rot);

        let f_ibl = fresnel_schlick_roughness(ndotv, f0, roughness);
        let kd_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - metallic);

        // Diffuse IBL: cosine-weighted hemisphere irradiance pre-divided by PI.
        let irradiance = textureSampleLevel(ibl_irradiance, ibl_sampler, n_env, 0.0).rgb;
        let diffuse_ibl = irradiance * base_color.rgb;

        // Specular IBL: `ibl_prefilter` has 5 mip levels (indices 0..4 = PREFILTER_MIPS - 1).
        let max_prefilter_lod = 4.0;
        let prefiltered = textureSampleLevel(ibl_prefilter, ibl_sampler, r_env, roughness * max_prefilter_lod).rgb;
        let brdf = textureSampleLevel(ibl_brdf_lut, ibl_sampler, vec2<f32>(ndotv, roughness), 0.0).rg;
        let specular_ibl = prefiltered * (f_ibl * brdf.x + brdf.y);

        ambient = (kd_ibl * diffuse_ibl + specular_ibl) * ao * lights.env_params.x;
    }

    // Sum indirect IBL, direct lights, and self-emission in linear HDR space.
    var color = ambient + lo + emissive;
#ifndef HDR_OUTPUT
    color = aces_filmic(color);
#endif
    // Only AlphaMode::Blend (flags.y == 2) outputs translucent alpha; Opaque and
    // Mask modes write 1.0 to keep swapchain alpha composition clean.
    let out_alpha = select(1.0, base_color.a, material.flags.y == 2u);
    return vec4<f32>(color, out_alpha);
}
