// =============================================================================
// compute/ibl_equirect_to_cube.wgsl — IBL Stage 1: Equirectangular HDR -> Cubemap
// =============================================================================
//
// Pipeline role:
//   Stage 1 of `IblGenerator` (`crates/mojing-core/src/renderer/ibl.rs`).
//   Reprojects a 2D latitude-longitude (equirectangular) HDR environment map
//   (`Rgba16Float`) into a 6-face GPU cubemap (`256 x 256 x 6`, `Rgba16Float`),
//   which serves as the common source texture for Stage 2 (`ibl_irradiance.wgsl`)
//   and Stage 3 (`ibl_prefilter.wgsl`).
//
// Shader stage:
//   - `cs_equirect_to_cube` (@compute, workgroup_size = 8 x 8 x 1):
//     Dispatched with `(ceil(size / 8), ceil(size / 8), 6)` workgroups so
//     `gid.xy` indexes texels on a face and `gid.z` selects the cubemap face
//     array layer `0..5` (+X, -X, +Y, -Y, +Z, -Z).
//
// Bind group layout (`gpujs.ibl_equirect_bgl` in `renderer/ibl.rs`):
//   - @group(0) @binding(0) : `equirect_tex` (`texture_2d<f32>`)
//       Source 2D equirectangular HDR texture (`Rgba16Float`).
//   - @group(0) @binding(1) : `equirect_sampler` (`sampler`)
//       Bilinear sampler with `Repeat` on U (seamless longitude wrap at +/-PI)
//       and `ClampToEdge` on V (prevents zenith/nadir pole bleeding).
//   - @group(0) @binding(2) : `cube_out` (`texture_storage_2d_array<rgba16float, write>`)
//       Destination 6-layer `D2Array` storage view over the cubemap faces.
//       (WGSL has no cube storage texture type; writing via a 6-layer 2D array
//       view is the standard WebGPU idiom.)
// =============================================================================

const PI: f32 = 3.14159265359;
const INV_TWO_PI: f32 = 0.15915494309; // 1 / (2 * PI) — maps azimuth phi in [-PI, PI] -> [-0.5, 0.5]
const INV_PI: f32 = 0.31830988618;     // 1 / PI       — maps polar angle theta in [0, PI] -> [0, 1]

@group(0) @binding(0)
var equirect_tex: texture_2d<f32>;

@group(0) @binding(1)
var equirect_sampler: sampler;

@group(0) @binding(2)
var cube_out: texture_storage_2d_array<rgba16float, write>;

// Maps a cubemap face index (`0..5`) and top-left-origin face UV `uv in [0, 1]^2`
// to the corresponding normalized 3D world sampling direction, matching the
// WebGPU / Vulkan / OpenGL cubemap face basis conventions:
//   `a = 2*u - 1` (left -> right in [-1, +1])
//   `b = 1 - 2*v` (top  -> bottom in [+1, -1], because WebGPU texture v=0 is top)
//   Face 0 (+X): right = -Z, up = +Y  -> (+1,  b, -a)
//   Face 1 (-X): right = +Z, up = +Y  -> (-1,  b, +a)
//   Face 2 (+Y): right = +X, up = -Z  -> (+a, +1, -b)
//   Face 3 (-Y): right = +X, up = +Z  -> (+a, -1, +b)
//   Face 4 (+Z): right = +X, up = +Y  -> (+a,  b, +1)
//   Face 5 (-Z): right = -X, up = +Y  -> (-a,  b, -1)
fn cube_face_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let a = uv.x * 2.0 - 1.0;
    let b = 1.0 - uv.y * 2.0;
    switch face {
        case 0u: { return normalize(vec3<f32>( 1.0,  b, -a)); } // +X
        case 1u: { return normalize(vec3<f32>(-1.0,  b,  a)); } // -X
        case 2u: { return normalize(vec3<f32>( a,  1.0, -b)); } // +Y
        case 3u: { return normalize(vec3<f32>( a, -1.0,  b)); } // -Y
        case 4u: { return normalize(vec3<f32>( a,  b,  1.0)); } // +Z
        default: { return normalize(vec3<f32>(-a,  b, -1.0)); } // -Z
    }
}

@compute @workgroup_size(8, 8, 1)
fn cs_equirect_to_cube(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(cube_out);
    if (gid.x >= dims.x || gid.y >= dims.y || gid.z >= 6u) {
        return;
    }

    // Offset by +0.5 to evaluate at exact texel centers, preventing half-texel
    // seam misalignment across adjacent cubemap face edges.
    let uv = (vec2<f32>(f32(gid.x), f32(gid.y)) + vec2<f32>(0.5)) / vec2<f32>(f32(dims.x), f32(dims.y));
    let dir = cube_face_dir(gid.z, uv);

    // Convert 3D unit direction -> spherical coordinates (longitude phi, colatitude theta):
    //   phi   = atan2(z, x) in [-PI, +PI] -> eq_uv.x = phi / (2*PI) + 0.5 in [0, 1]
    //   theta = acos(y)     in [0,   +PI] -> eq_uv.y = theta / PI         in [0, 1]
    // (theta = 0 at zenith +Y -> v = 0 top of image; theta = PI at nadir -Y -> v = 1 bottom).
    let phi = atan2(dir.z, dir.x);
    let theta = acos(clamp(dir.y, -1.0, 1.0));
    let eq_uv = vec2<f32>(phi * INV_TWO_PI + 0.5, theta * INV_PI);

    // Compute shaders have no implicit derivatives, so explicit LOD 0.0 is required.
    let color = textureSampleLevel(equirect_tex, equirect_sampler, eq_uv, 0.0);
    textureStore(cube_out, vec2<i32>(i32(gid.x), i32(gid.y)), i32(gid.z), vec4<f32>(color.rgb, 1.0));
}
