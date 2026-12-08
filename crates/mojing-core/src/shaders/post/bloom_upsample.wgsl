// =============================================================================
// post/bloom_upsample.wgsl — 9-Tap Tent Filter Additive Bloom Upsample
// =============================================================================
//
// Pipeline role:
//   Executed progressively from the smallest Bloom mip back up to mip 0 with
//   hardware additive blending (`src = One, dst = One`) so wide multi-scale
//   halos accumulate seamlessly with minimal GPU cost (`NFR-001`).
//
// Bind group layout (`gpujs.bloom_bgl`):
//   - @group(0) @binding(0) : `pp` (`PostProcessUniform`, uniform, 48 B)
//   - @group(0) @binding(1) : `src_tex` (`texture_2d<f32>`, smaller Rgba16Float mip)
//   - @group(0) @binding(2) : `linear_sampler` (`sampler`, linear clamp-to-edge)
// =============================================================================

struct PostProcessUniform {
    bloom_params: vec4<f32>,  // x=threshold, y=knee, z=intensity, w=radius
    tone_params: vec4<f32>,
    texel_size: vec4<f32>,    // xy=1/src_size, z=mip_level, w=unused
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

@fragment
fn fs_upsample(in: FullscreenOut) -> @location(0) vec4<f32> {
    let r = pp.bloom_params.w;
    let dx = pp.texel_size.x * r;
    let dy = pp.texel_size.y * r;
    let uv = in.uv;

    // 3x3 binomial tent filter kernel [1, 2, 1; 2, 4, 2; 1, 2, 1] / 16.
    let a = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(-dx,  dy), 0.0).rgb;
    let b = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(0.0,  dy), 0.0).rgb;
    let c = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>( dx,  dy), 0.0).rgb;

    let d = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(-dx, 0.0), 0.0).rgb;
    let e = textureSampleLevel(src_tex, linear_sampler, uv, 0.0).rgb;
    let f = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>( dx, 0.0), 0.0).rgb;

    let g = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(-dx, -dy), 0.0).rgb;
    let h = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>(0.0, -dy), 0.0).rgb;
    let i = textureSampleLevel(src_tex, linear_sampler, uv + vec2<f32>( dx, -dy), 0.0).rgb;

    let tent = (e * 4.0 + (b + d + f + h) * 2.0 + (a + c + g + i)) * (1.0 / 16.0);
    return vec4<f32>(max(tent, vec3<f32>(0.0)), 1.0);
}
