// =============================================================================
// mipmap_blit.wgsl — Full-Screen Triangle Render-Pass Mipmap Downsampler
// =============================================================================
//
// Pipeline role:
//   Generates each mipmap level `mip` (1..mip_levels) from `mip - 1` via a
//   hardware bilinear-filtered render pass (`TexturePool::generate_mipmaps` in
//   `crates/mojing-core/src/resource/texture.rs`), issuing `pass.draw(0..3, 0..1)`
//   with ZERO vertex buffers.
//
// Why a render-pass blit instead of a compute shader? (WebGPU / Dawn compliance):
//   WebGPU (and Chrome Dawn strictly) FORBIDS `STORAGE_BINDING` usage on
//   `Rgba8UnormSrgb` textures — a compute shader cannot `textureStore` directly
//   into an sRGB mip level! By contrast, `RENDER_ATTACHMENT` IS universally
//   supported for both `Rgba8UnormSrgb` and `Rgba8Unorm`. Using a render pass
//   also grants hardware-accelerated sRGB->linear decoding on `textureSample`,
//   linear 2x2 box averaging via the bilinear sampler, and automatic linear->sRGB
//   re-encoding on color attachment write (preventing gamma-space darkening).
//
// Shader stages:
//   - `vs_blit` (@vertex)   : Procedural oversized full-screen triangle (3 verts).
//   - `fs_blit` (@fragment) : Bilinear sample of the previous mip level (`mip - 1`).
//
// Bind group layout (`gpujs.mipmap_blit_bgl` in `resource/texture.rs`):
//   - @group(0) @binding(0) : `src_tex` (`texture_2d<f32>`, single-mip view of `mip - 1`)
//   - @group(0) @binding(1) : `src_sampler` (`sampler`, Linear min/mag, ClampToEdge)
// =============================================================================

@group(0) @binding(0)
var src_tex: texture_2d<f32>;

@group(0) @binding(1)
var src_sampler: sampler;

// Interpolated vertex output for full-screen blit.
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_blit(@builtin(vertex_index) vid: u32) -> VsOut {
    // Oversized full-screen triangle trick (3 vertices, no vertex buffer):
    //   vid=0: NDC (-1, -1) -> UV (0,  1)  [bottom-left]
    //   vid=1: NDC ( 3, -1) -> UV (2,  1)  [far right, clips at x=+1 -> UV.x=1]
    //   vid=2: NDC (-1,  3) -> UV (0, -1)  [far top,   clips at y=+1 -> UV.y=0]
    // The hardware clipper trims this single triangle cleanly to the [-1, +1]^2
    // viewport with UVs interpolated linearly across [0, 1]^2 (WebGPU top-left
    // texture origin: NDC y=+1 maps to UV v=0, NDC y=-1 maps to UV v=1).
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

@fragment
fn fs_blit(in: VsOut) -> @location(0) vec4<f32> {
    // Each destination texel center lands directly between 2x2 source texels in
    // `mip - 1`; hardware bilinear filtering computes an exact 4-tap box average.
    return textureSample(src_tex, src_sampler, in.uv);
}
