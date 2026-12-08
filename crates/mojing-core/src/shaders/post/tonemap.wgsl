// =============================================================================
// post/tonemap.wgsl — HDR + Bloom Composite, Exposure, ACES/AgX & sRGB Encode
// =============================================================================
//
// Pipeline role:
//   Final fullscreen composite pass (`ToneMapCompositePass`) writing directly
//   to the display swapchain or headless output texture (`FR-005`).
//   - Combines resolved `Rgba16Float` HDR color with optional `bloom_mip[0]`.
//   - Applies linear `exposure`, then selectable `ACES` (0), `AgX` (1), or `None` (2).
//   - Preserves transparent canvas alpha (`background = 'transparent'`) cleanly.
//   - Encodes linear -> sRGB manually ONLY when the target swapchain format is
//     non-sRGB (`tone_params.z > 0.5`), preventing double-gamma encoding.
//
// Bind group layout (`gpujs.tonemap_bgl`):
//   - @group(0) @binding(0) : `pp` (`PostProcessUniform`, uniform, 48 B)
//   - @group(0) @binding(1) : `hdr_tex` (`texture_2d<f32>`, Rgba16Float)
//   - @group(0) @binding(2) : `bloom_tex` (`texture_2d<f32>`, bloom_mip[0] or 1x1 black)
//   - @group(0) @binding(3) : `linear_sampler` (`sampler`, linear clamp-to-edge)
// =============================================================================

struct PostProcessUniform {
    bloom_params: vec4<f32>,  // x=threshold, y=knee, z=intensity, w=radius
    tone_params: vec4<f32>,   // x=exposure, y=mode (0=ACES,1=AgX,2=None), z=manual_srgb, w=bloom_enabled
    texel_size: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> pp: PostProcessUniform;

@group(0) @binding(1)
var hdr_tex: texture_2d<f32>;

@group(0) @binding(2)
var bloom_tex: texture_2d<f32>;

@group(0) @binding(3)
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

fn aces_filmic(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Troy Sobotka's AgX default contrast approximation (column-major WGSL matrices).
fn agx_default_contrast_approx(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232;
}

fn agx_tonemap(color: vec3<f32>) -> vec3<f32> {
    // AgX inset matrix (linear Rec.709 -> AgX log working space).
    let agx_mat = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    // AgX outset matrix (AgX working space -> display linear Rec.709).
    let agx_mat_inv = mat3x3<f32>(
        vec3<f32>( 1.19687900512017,  -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417,   -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );

    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var val = agx_mat * max(color, vec3<f32>(0.0));
    val = clamp(log2(max(val, vec3<f32>(1e-10))), vec3<f32>(min_ev), vec3<f32>(max_ev));
    val = (val - min_ev) / (max_ev - min_ev);
    val = agx_default_contrast_approx(val);
    val = agx_mat_inv * val;
    // AgX curve outputs sRGB-like encoded values; convert back to linear so hardware sRGB
    // or manual_srgb produces consistent output across ACES/AgX/None.
    val = clamp(val, vec3<f32>(0.0), vec3<f32>(1.0));
    return pow(val, vec3<f32>(2.2));
}

fn linear_to_srgb_channel(c: f32) -> f32 {
    let clamped = clamp(c, 0.0, 1.0);
    if (clamped <= 0.0031308) {
        return clamped * 12.92;
    }
    return 1.055 * pow(clamped, 1.0 / 2.4) - 0.055;
}

@fragment
fn fs_tonemap(in: FullscreenOut) -> @location(0) vec4<f32> {
    let hdr = textureSampleLevel(hdr_tex, linear_sampler, in.uv, 0.0);
    var bloom_contrib = vec3<f32>(0.0);
    if (pp.tone_params.w > 0.5) {
        bloom_contrib = max(
            textureSampleLevel(bloom_tex, linear_sampler, in.uv, 0.0).rgb,
            vec3<f32>(0.0),
        ) * pp.bloom_params.z;
    }

    var color = (max(hdr.rgb, vec3<f32>(0.0)) + bloom_contrib) * pp.tone_params.x;

    let mode = u32(pp.tone_params.y + 0.5);
    if (mode == 0u) {
        color = aces_filmic(color);
    } else if (mode == 1u) {
        color = agx_tonemap(color);
    } else {
        color = clamp(color, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // Preserve transparent canvas alpha cleanly while allowing emissive bloom glow over DOM.
    let bloom_luma = dot(bloom_contrib, vec3<f32>(0.2126, 0.7152, 0.0722));
    let out_alpha = clamp(hdr.a + bloom_luma, 0.0, 1.0);

    if (pp.tone_params.z > 0.5) {
        color = vec3<f32>(
            linear_to_srgb_channel(color.r),
            linear_to_srgb_channel(color.g),
            linear_to_srgb_channel(color.b),
        );
    }

    return vec4<f32>(color, out_alpha);
}
