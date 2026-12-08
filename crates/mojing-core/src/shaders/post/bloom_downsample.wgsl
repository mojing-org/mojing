// =============================================================================
// post/bloom_downsample.wgsl — 13-Tap Dual-Filter Bloom Downsample + Karis Avg
// =============================================================================
//
// Pipeline role:
//   Executed once per Bloom mip level (0..MAX_BLOOM_MIPS) during `BloomPass`.
//   Uses Jorge Jimenez's 13-tap COD: Advanced Warfare filter kernel with a
//   soft quadratic luminance threshold and Karis average on mip 0 to eliminate
//   single-pixel specular firefly flickering (`NFR-003`).
//
// Bind group layout (`gpujs.bloom_bgl`):
//   - @group(0) @binding(0) : `pp` (`PostProcessUniform`, uniform, 48 B)
//   - @group(0) @binding(1) : `src_tex` (`texture_2d<f32>`, Rgba16Float)
//   - @group(0) @binding(2) : `linear_sampler` (`sampler`, linear clamp-to-edge)
// =============================================================================

struct PostProcessUniform {
    bloom_params: vec4<f32>,  // x=threshold, y=knee, z=intensity, w=radius
    tone_params: vec4<f32>,   // x=exposure, y=mode, z=manual_srgb, w=bloom_enabled
    texel_size: vec4<f32>,    // xy=1/src_size, z=mip_level, w=is_first_mip
};

@group(0) @binding(0)
var<uniform> pp: PostProcessUniform;

@group(0) @binding(1)
var src_tex: texture_2d<f32>;

@group(0) @binding(2)
var linear_sampler: sampler;

struct FullscreenOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = pos[vid];
    var out: FullscreenOut;
    out.clip_position = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn karis_weight(c: vec3<f32>) -> f32 {
    return 1.0 / (1.0 + max(luma(c), 0.0));
}

fn prefilter(c: vec3<f32>) -> vec3<f32> {
    let safe_c = max(c, vec3<f32>(0.0));
    let br = luma(safe_c);
    let threshold = pp.bloom_params.x;
    let knee = max(pp.bloom_params.y, 1e-5);
    let soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    let soft_quad = (soft * soft) / (4.0 * knee + 1e-5);
    let contrib = max(soft_quad, br - threshold) / max(br, 1e-5);
    return safe_c * max(contrib, 0.0);
}

fn sample_src(uv: vec2<f32>, apply_prefilter: bool) -> vec3<f32> {
    let c = max(textureSampleLevel(src_tex, linear_sampler, uv, 0.0).rgb, vec3<f32>(0.0));
    if (apply_prefilter) {
        return prefilter(c);
    }
    return c;
}

@fragment
fn fs_downsample(in: FullscreenOut) -> @location(0) vec4<f32> {
    let dx = pp.texel_size.x;
    let dy = pp.texel_size.y;
    let first_mip = pp.texel_size.w > 0.5;
    let uv = in.uv;

    // 13-tap Jimenez filter pattern:
    //   a . b . c
    //   . j . k .
    //   d . e . f
    //   . l . m .
    //   g . h . i
    let a = sample_src(uv + vec2<f32>(-2.0 * dx,  2.0 * dy), first_mip);
    let b = sample_src(uv + vec2<f32>( 0.0,       2.0 * dy), first_mip);
    let c = sample_src(uv + vec2<f32>( 2.0 * dx,  2.0 * dy), first_mip);

    let d = sample_src(uv + vec2<f32>(-2.0 * dx,  0.0), first_mip);
    let e = sample_src(uv, first_mip);
    let f = sample_src(uv + vec2<f32>( 2.0 * dx,  0.0), first_mip);

    let g = sample_src(uv + vec2<f32>(-2.0 * dx, -2.0 * dy), first_mip);
    let h = sample_src(uv + vec2<f32>( 0.0,      -2.0 * dy), first_mip);
    let i = sample_src(uv + vec2<f32>( 2.0 * dx, -2.0 * dy), first_mip);

    let j = sample_src(uv + vec2<f32>(-dx,  dy), first_mip);
    let k = sample_src(uv + vec2<f32>( dx,  dy), first_mip);
    let l = sample_src(uv + vec2<f32>(-dx, -dy), first_mip);
    let m = sample_src(uv + vec2<f32>( dx, -dy), first_mip);

    var color = vec3<f32>(0.0);
    if (first_mip) {
        // Karis average across the 5 sub-quads eliminates firefly flickering on mip 0.
        let g0 = (a + b + d + e) * 0.25;
        let g1 = (b + c + e + f) * 0.25;
        let g2 = (d + e + g + h) * 0.25;
        let g3 = (e + f + h + i) * 0.25;
        let g4 = (j + k + l + m) * 0.25;

        let w0 = karis_weight(g0) * 0.125;
        let w1 = karis_weight(g1) * 0.125;
        let w2 = karis_weight(g2) * 0.125;
        let w3 = karis_weight(g3) * 0.125;
        let w4 = karis_weight(g4) * 0.5;
        let w_sum = max(w0 + w1 + w2 + w3 + w4, 1e-5);
        color = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / w_sum;
    } else {
        color = e * 0.125;
        color += (a + c + g + i) * 0.03125;
        color += (b + d + f + h) * 0.0625;
        color += (j + k + l + m) * 0.125;
    }

    return vec4<f32>(max(color, vec3<f32>(0.0)), 1.0);
}
