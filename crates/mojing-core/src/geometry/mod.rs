//! Unified PBR vertex layout, validated mesh construction, and built-in 3D primitives.
//!
//! Every renderable mesh in `mojing`—whether procedural, user-supplied via the binary command
//! buffer, or imported from `.glb`—is normalized into the same 48-byte interleaved `VertexPbr`
//! format and `u32` triangle-list index stream. Using one canonical vertex layout allows all
//! geometries to be sub-allocated into a single GPU `MegaBuffer` and drawn across PBR, shadow,
//! instanced, and picking passes without vertex-layout pipeline permutations.
//!
//! All built-in primitives use Right-Handed Y-up coordinates with counter-clockwise (CCW) outward
//! front-face winding and top-left `(0, 0)` UV origin matching WebGPU texture coordinates.

use std::f32::consts::TAU;

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3, Vec4};

use crate::error::{MojingError, MojingResult};
use crate::math::{Aabb, BoundingSphere};

/// Unified 48-byte interleaved PBR vertex layout shared across standard meshes, glTF, instancing,
/// shadows, and picking.
///
/// Exact `#[repr(C)]` memory layout (stride = 48 bytes, 4-byte aligned, `Pod`/`Zeroable`):
/// - `position`: `[f32; 3]` at byte offset `0..12` (`@location(0)`, `Float32x3`)
/// - `normal`:   `[f32; 3]` at byte offset `12..24` (`@location(1)`, `Float32x3`)
/// - `uv`:       `[f32; 2]` at byte offset `24..32` (`@location(2)`, `Float32x2`)
/// - `tangent`:  `[f32; 4]` at byte offset `32..48` (`@location(3)`, `Float32x4`)
#[repr(C)]
#[derive(Debug, Copy, Clone, Pod, Zeroable, PartialEq)]
pub struct VertexPbr {
    /// Local-space 3D vertex position (`@location(0)`, offset 0).
    pub position: [f32; 3], // @location(0), offset 0
    /// Unit-length local-space surface normal (`@location(1)`, offset 12).
    pub normal: [f32; 3], // @location(1), offset 12
    /// Primary texture coordinate set `TEXCOORD_0` (`@location(2)`, offset 24).
    pub uv: [f32; 2], // @location(2), offset 24
    /// Unit-length tangent vector in `.xyz` plus bitangent handedness sign `w` in `{-1.0, +1.0}`
    /// (`@location(3)`, offset 32). In the shader, `bitangent = cross(normal, tangent.xyz) * tangent.w`.
    pub tangent: [f32; 4], // @location(3), offset 32 (xyz + handedness w in {-1, +1})
}

const _: () = assert!(std::mem::size_of::<VertexPbr>() == 48);

impl VertexPbr {
    /// Static `wgpu` vertex attribute descriptors matching `pbr.wgsl` `VertexInput` locations `0..=3`.
    pub const ATTRIBUTES: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3,
        1 => Float32x3,
        2 => Float32x2,
        3 => Float32x4,
    ];

    /// Returns the `wgpu::VertexBufferLayout` for a tightly packed `VertexPbr` buffer (`stride = 48`).
    pub fn buffer_layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }
}

/// CPU-side validated triangle-list geometry with precomputed local-space bounding volumes.
///
/// Uploaded into the engine's GPU `MegaBuffer` via `Engine::create_geometry`; its `bounding_sphere`
/// is retained on the CPU and uploaded into `CullParamsGpu` for GPU frustum culling.
#[derive(Debug, Clone)]
pub struct GeometryData {
    /// Interleaved 48-byte PBR vertex array.
    pub vertices: Vec<VertexPbr>,
    /// 32-bit triangle-list indices (always non-empty and a multiple of 3; every index `< vertices.len()`).
    pub indices: Vec<u32>,
    /// Local-space axis-aligned bounding box enclosing all vertex positions.
    pub aabb: Aabb,
    /// Local-space bounding sphere used for conservative frustum culling.
    pub bounding_sphere: BoundingSphere,
}

impl GeometryData {
    /// Builds validated geometry from raw attribute slices, auto-generating missing normals,
    /// UVs, tangents, AABB, and bounding sphere.
    ///
    /// # Defaults for Omitted Attributes
    /// - `indices == None`: synthesizes `0..positions.len()` (requires `positions.len() % 3 == 0`).
    /// - `normals == None`: computes area-weighted smooth vertex normals from triangle winding.
    /// - `uvs == None`: fills `[0.0, 0.0]` for every vertex.
    /// - `tangents == None`: computes orthonormal tangents + bitangent handedness from positions/UVs.
    ///
    /// # Errors
    /// - `MojingError::BufferLayoutError` if `positions` is empty, any optional attribute slice
    ///   length disagrees with `positions.len()`, or index/vertex counts are not a non-zero
    ///   multiple of 3.
    /// - `MojingError::OutOfBounds` if any entry in `indices` is `>= positions.len()`.
    pub fn from_attributes(
        positions: &[[f32; 3]],
        normals: Option<&[[f32; 3]]>,
        uvs: Option<&[[f32; 2]]>,
        tangents: Option<&[[f32; 4]]>,
        indices: Option<&[u32]>,
    ) -> MojingResult<Self> {
        if positions.is_empty() {
            return Err(MojingError::BufferLayoutError(
                "Geometry requires at least one vertex position".into(),
            ));
        }

        let vert_count = positions.len();
        if let Some(n) = normals
            && n.len() != vert_count
        {
            return Err(MojingError::BufferLayoutError(format!(
                "Normal count ({}) does not match position count ({vert_count})",
                n.len()
            )));
        }
        if let Some(u) = uvs
            && u.len() != vert_count
        {
            return Err(MojingError::BufferLayoutError(format!(
                "UV count ({}) does not match position count ({vert_count})",
                u.len()
            )));
        }
        if let Some(t) = tangents
            && t.len() != vert_count
        {
            return Err(MojingError::BufferLayoutError(format!(
                "Tangent count ({}) does not match position count ({vert_count})",
                t.len()
            )));
        }

        let resolved_indices: Vec<u32> = match indices {
            Some(idx) => {
                if idx.is_empty() || idx.len() % 3 != 0 {
                    return Err(MojingError::BufferLayoutError(format!(
                        "Index count ({}) must be a non-zero multiple of 3",
                        idx.len()
                    )));
                }
                for &i in idx {
                    if (i as usize) >= vert_count {
                        return Err(MojingError::OutOfBounds(format!(
                            "Vertex index {i} out of bounds for {vert_count} vertices"
                        )));
                    }
                }
                idx.to_vec()
            }
            None => {
                if vert_count % 3 != 0 {
                    return Err(MojingError::BufferLayoutError(format!(
                        "Non-indexed vertex count ({vert_count}) must be a multiple of 3"
                    )));
                }
                (0..vert_count as u32).collect()
            }
        };

        let resolved_normals: Vec<[f32; 3]> = match normals {
            Some(n) => n.to_vec(),
            None => compute_smooth_normals(positions, &resolved_indices),
        };

        let resolved_uvs: Vec<[f32; 2]> = match uvs {
            Some(u) => u.to_vec(),
            None => vec![[0.0, 0.0]; vert_count],
        };

        let resolved_tangents: Vec<[f32; 4]> = match tangents {
            Some(t) => t.to_vec(),
            None => compute_tangents(
                positions,
                &resolved_normals,
                &resolved_uvs,
                &resolved_indices,
            ),
        };

        let mut vertices = Vec::with_capacity(vert_count);
        let mut vec3_positions = Vec::with_capacity(vert_count);
        for i in 0..vert_count {
            let p = positions[i];
            vec3_positions.push(Vec3::from_array(p));
            vertices.push(VertexPbr {
                position: p,
                normal: resolved_normals[i],
                uv: resolved_uvs[i],
                tangent: resolved_tangents[i],
            });
        }

        let aabb = Aabb::from_points(vec3_positions.iter().copied());
        let bounding_sphere = BoundingSphere::from_points(&vec3_positions);

        Ok(Self {
            vertices,
            indices: resolved_indices,
            aabb,
            bounding_sphere,
        })
    }

    /// Generates an origin-centered box primitive (`width` x `height` x `depth`) with split
    /// vertices (24 vertices, 36 indices) for crisp per-face normals, `[0, 1]` UVs, and tangents.
    pub fn box_mesh(width: f32, height: f32, depth: f32) -> Self {
        let hx = width * 0.5;
        let hy = height * 0.5;
        let hz = depth * 0.5;

        // 6 faces, CCW outward winding in Right-Handed Y-up space.
        let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
            // +Z (Front)
            (
                [[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]],
                [0.0, 0.0, 1.0],
            ),
            // -Z (Back)
            (
                [
                    [hx, -hy, -hz],
                    [-hx, -hy, -hz],
                    [-hx, hy, -hz],
                    [hx, hy, -hz],
                ],
                [0.0, 0.0, -1.0],
            ),
            // +X (Right)
            (
                [[hx, -hy, hz], [hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz]],
                [1.0, 0.0, 0.0],
            ),
            // -X (Left)
            (
                [
                    [-hx, -hy, -hz],
                    [-hx, -hy, hz],
                    [-hx, hy, hz],
                    [-hx, hy, -hz],
                ],
                [-1.0, 0.0, 0.0],
            ),
            // +Y (Top)
            (
                [[-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz], [-hx, hy, -hz]],
                [0.0, 1.0, 0.0],
            ),
            // -Y (Bottom)
            (
                [
                    [-hx, -hy, -hz],
                    [hx, -hy, -hz],
                    [hx, -hy, hz],
                    [-hx, -hy, hz],
                ],
                [0.0, -1.0, 0.0],
            ),
        ];

        let face_uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let mut positions = Vec::with_capacity(24);
        let mut normals = Vec::with_capacity(24);
        let mut uvs = Vec::with_capacity(24);
        let mut indices = Vec::with_capacity(36);

        for (face_idx, (corners, normal)) in faces.iter().enumerate() {
            let base = (face_idx * 4) as u32;
            for i in 0..4 {
                positions.push(corners[i]);
                normals.push(*normal);
                uvs.push(face_uvs[i]);
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }

        Self::from_attributes(&positions, Some(&normals), Some(&uvs), None, Some(&indices))
            .expect("box_mesh attributes are valid")
    }

    /// Generates an origin-centered UV sphere with `width_segments` (clamped `>= 3`) longitudinal
    /// slices and `height_segments` (clamped `>= 2`) latitudinal rings.
    ///
    /// Polar rows omit zero-area degenerate triangles to avoid singular normal/tangent frames.
    pub fn sphere(radius: f32, width_segments: u32, height_segments: u32) -> Self {
        let w_seg = width_segments.max(3);
        let h_seg = height_segments.max(2);

        let mut positions = Vec::with_capacity(((w_seg + 1) * (h_seg + 1)) as usize);
        let mut normals = Vec::with_capacity(positions.capacity());
        let mut uvs = Vec::with_capacity(positions.capacity());
        let mut indices = Vec::with_capacity((w_seg * h_seg * 6) as usize);

        for iy in 0..=h_seg {
            let v = iy as f32 / h_seg as f32;
            let theta = v * std::f32::consts::PI;
            let sin_t = theta.sin();
            let cos_t = theta.cos();

            for ix in 0..=w_seg {
                let u = ix as f32 / w_seg as f32;
                let phi = u * TAU;
                let nx = -phi.cos() * sin_t;
                let ny = cos_t;
                let nz = phi.sin() * sin_t;
                positions.push([nx * radius, ny * radius, nz * radius]);
                normals.push([nx, ny, nz]);
                uvs.push([u, v]);
            }
        }

        let stride = w_seg + 1;
        for iy in 0..h_seg {
            for ix in 0..w_seg {
                let a = iy * stride + ix;
                let b = a + 1;
                let c = (iy + 1) * stride + ix;
                let d = c + 1;

                // Skip degenerate zero-area triangles meeting at the north/south poles.
                if iy != 0 {
                    indices.extend_from_slice(&[a, c, b]);
                }
                if iy != h_seg - 1 {
                    indices.extend_from_slice(&[b, c, d]);
                }
            }
        }

        Self::from_attributes(&positions, Some(&normals), Some(&uvs), None, Some(&indices))
            .expect("sphere attributes are valid")
    }

    /// Generates an origin-centered subdivided plane in the XY plane facing `+Z`
    /// (matching Three.js `PlaneGeometry`).
    pub fn plane(width: f32, height: f32, width_segments: u32, height_segments: u32) -> Self {
        let w_seg = width_segments.max(1);
        let h_seg = height_segments.max(1);
        let hx = width * 0.5;
        let hy = height * 0.5;

        let mut positions = Vec::with_capacity(((w_seg + 1) * (h_seg + 1)) as usize);
        let mut normals = Vec::with_capacity(positions.capacity());
        let mut uvs = Vec::with_capacity(positions.capacity());
        let mut indices = Vec::with_capacity((w_seg * h_seg * 6) as usize);

        for iy in 0..=h_seg {
            let v = iy as f32 / h_seg as f32;
            let y = hy - v * height;
            for ix in 0..=w_seg {
                let u = ix as f32 / w_seg as f32;
                let x = -hx + u * width;
                positions.push([x, y, 0.0]);
                normals.push([0.0, 0.0, 1.0]);
                uvs.push([u, v]);
            }
        }

        let stride = w_seg + 1;
        for iy in 0..h_seg {
            for ix in 0..w_seg {
                let a = iy * stride + ix;
                let b = a + 1;
                let c = (iy + 1) * stride + ix;
                let d = c + 1;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }

        Self::from_attributes(&positions, Some(&normals), Some(&uvs), None, Some(&indices))
            .expect("plane attributes are valid")
    }

    /// Generates an origin-centered cylinder, truncated frustum, or cone aligned along the Y axis.
    ///
    /// Side normals incorporate the frustum slope `(radius_bottom - radius_top) / height`.
    /// When `open_ended` is `false`, separate flat-shaded triangle fans are emitted for any cap
    /// with radius `> 1e-6`.
    pub fn cylinder(
        radius_top: f32,
        radius_bottom: f32,
        height: f32,
        radial_segments: u32,
        open_ended: bool,
    ) -> Self {
        let seg = radial_segments.max(3);
        let half_h = height * 0.5;
        // Outward normal tilt along +Y for tapered cylinders / cones.
        let slope = (radius_bottom - radius_top) / height.max(1e-5);

        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        let mut indices = Vec::new();

        // Side torso (2 rings: top y=+half_h, bottom y=-half_h)
        for ring in 0..=1 {
            let v = ring as f32;
            let y = half_h - v * height;
            let r = radius_top + v * (radius_bottom - radius_top);
            for ix in 0..=seg {
                let u = ix as f32 / seg as f32;
                let theta = u * TAU;
                let sin_t = theta.sin();
                let cos_t = theta.cos();
                positions.push([r * sin_t, y, r * cos_t]);
                let n = Vec3::new(sin_t, slope, cos_t).normalize_or_zero();
                normals.push(n.to_array());
                uvs.push([u, v]);
            }
        }
        let stride = seg + 1;
        for ix in 0..seg {
            let a = ix;
            let b = ix + 1;
            let c = stride + ix;
            let d = stride + ix + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }

        if !open_ended {
            // Top cap (+Y)
            if radius_top > 1e-6 {
                let center_idx = positions.len() as u32;
                positions.push([0.0, half_h, 0.0]);
                normals.push([0.0, 1.0, 0.0]);
                uvs.push([0.5, 0.5]);
                let ring_start = positions.len() as u32;
                for ix in 0..=seg {
                    let theta = (ix as f32 / seg as f32) * TAU;
                    let sin_t = theta.sin();
                    let cos_t = theta.cos();
                    positions.push([radius_top * sin_t, half_h, radius_top * cos_t]);
                    normals.push([0.0, 1.0, 0.0]);
                    uvs.push([sin_t * 0.5 + 0.5, cos_t * 0.5 + 0.5]);
                }
                for ix in 0..seg {
                    indices.extend_from_slice(&[center_idx, ring_start + ix, ring_start + ix + 1]);
                }
            }
            // Bottom cap (-Y)
            if radius_bottom > 1e-6 {
                let center_idx = positions.len() as u32;
                positions.push([0.0, -half_h, 0.0]);
                normals.push([0.0, -1.0, 0.0]);
                uvs.push([0.5, 0.5]);
                let ring_start = positions.len() as u32;
                for ix in 0..=seg {
                    let theta = (ix as f32 / seg as f32) * TAU;
                    let sin_t = theta.sin();
                    let cos_t = theta.cos();
                    positions.push([radius_bottom * sin_t, -half_h, radius_bottom * cos_t]);
                    normals.push([0.0, -1.0, 0.0]);
                    uvs.push([sin_t * 0.5 + 0.5, -cos_t * 0.5 + 0.5]);
                }
                for ix in 0..seg {
                    indices.extend_from_slice(&[center_idx, ring_start + ix + 1, ring_start + ix]);
                }
            }
        }

        Self::from_attributes(&positions, Some(&normals), Some(&uvs), None, Some(&indices))
            .expect("cylinder attributes are valid")
    }

    /// Generates an origin-centered torus lying in the XY plane with major `radius` and minor
    /// `tube` radius.
    pub fn torus(radius: f32, tube: f32, radial_segments: u32, tubular_segments: u32) -> Self {
        let r_seg = radial_segments.max(3);
        let t_seg = tubular_segments.max(3);

        let mut positions = Vec::with_capacity(((r_seg + 1) * (t_seg + 1)) as usize);
        let mut normals = Vec::with_capacity(positions.capacity());
        let mut uvs = Vec::with_capacity(positions.capacity());
        let mut indices = Vec::with_capacity((r_seg * t_seg * 6) as usize);

        for j in 0..=r_seg {
            let v_frac = j as f32 / r_seg as f32;
            let v = v_frac * TAU;
            let cos_v = v.cos();
            let sin_v = v.sin();
            for i in 0..=t_seg {
                let u_frac = i as f32 / t_seg as f32;
                let u = u_frac * TAU;
                let cos_u = u.cos();
                let sin_u = u.sin();

                let px = (radius + tube * cos_v) * cos_u;
                let py = (radius + tube * cos_v) * sin_u;
                let pz = tube * sin_v;
                let center = Vec3::new(radius * cos_u, radius * sin_u, 0.0);
                let pos = Vec3::new(px, py, pz);
                let n = (pos - center).normalize_or_zero();

                positions.push(pos.to_array());
                normals.push(n.to_array());
                uvs.push([u_frac, v_frac]);
            }
        }

        let stride = t_seg + 1;
        for j in 0..r_seg {
            for i in 0..t_seg {
                let a = j * stride + i;
                let b = (j + 1) * stride + i;
                let c = (j + 1) * stride + (i + 1);
                let d = j * stride + (i + 1);
                indices.extend_from_slice(&[a, b, d, b, c, d]);
            }
        }

        Self::from_attributes(&positions, Some(&normals), Some(&uvs), None, Some(&indices))
            .expect("torus attributes are valid")
    }

    /// Generates a full-screen NDC quad spanning `[-1, 1]` in XY (`z = 0`) with top-left `(0, 0)`
    /// WebGPU texture UVs `[0, 1]`.
    pub fn fullscreen_quad() -> Self {
        let positions = [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ];
        let normals = [[0.0, 0.0, 1.0]; 4];
        let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let indices = [0, 1, 2, 0, 2, 3];
        Self::from_attributes(&positions, Some(&normals), Some(&uvs), None, Some(&indices))
            .expect("fullscreen_quad attributes are valid")
    }
}

/// Computes area-weighted smooth per-vertex normals from CCW triangle winding.
///
/// The unnormalized cross product `(p1 - p0) x (p2 - p0)` has magnitude equal to twice the
/// triangle area, naturally weighting larger faces more heavily at shared vertices. Degenerate
/// or unreferenced vertices fall back to `+Y`.
fn compute_smooth_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut accum = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let p0 = Vec3::from_array(positions[i0]);
        let p1 = Vec3::from_array(positions[i1]);
        let p2 = Vec3::from_array(positions[i2]);
        let face_normal = (p1 - p0).cross(p2 - p0);
        accum[i0] += face_normal;
        accum[i1] += face_normal;
        accum[i2] += face_normal;
    }
    accum
        .into_iter()
        .map(|n| {
            let len = n.length();
            if len > 1e-8 {
                (n / len).to_array()
            } else {
                [0.0, 1.0, 0.0]
            }
        })
        .collect()
}

/// Computes per-vertex tangents `(T.x, T.y, T.z, handedness)` via Lengyel's UV-derivative method.
///
/// For each triangle, solves `[e1, e2] = [T, B] * [duv1, duv2]` for the tangent `sdir` and
/// bitangent `tdir`, accumulates them onto the three corner vertices, Gram-Schmidt orthogonalizes
/// `T` against `N`, and records `handedness = sign(dot(N x T, B))` in `w` (`+1.0` or `-1.0`) so
/// mirrored UV islands reconstruct the exact bitangent in `pbr.wgsl`. Vertices with degenerate or
/// missing UVs receive a deterministic orthonormal tangent perpendicular to `N`.
fn compute_tangents(
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    uvs: &[[f32; 2]],
    indices: &[u32],
) -> Vec<[f32; 4]> {
    let n = positions.len();
    let mut tan1 = vec![Vec3::ZERO; n];
    let mut tan2 = vec![Vec3::ZERO; n];

    for tri in indices.chunks_exact(3) {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;

        let p0 = Vec3::from_array(positions[i0]);
        let p1 = Vec3::from_array(positions[i1]);
        let p2 = Vec3::from_array(positions[i2]);

        let uv0 = Vec2::from_array(uvs[i0]);
        let uv1 = Vec2::from_array(uvs[i1]);
        let uv2 = Vec2::from_array(uvs[i2]);

        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let duv1 = uv1 - uv0;
        let duv2 = uv2 - uv0;

        let det = duv1.x * duv2.y - duv1.y * duv2.x;
        if det.abs() > 1e-8 {
            let inv_det = 1.0 / det;
            let sdir = (e1 * duv2.y - e2 * duv1.y) * inv_det;
            let tdir = (e2 * duv1.x - e1 * duv2.x) * inv_det;
            tan1[i0] += sdir;
            tan1[i1] += sdir;
            tan1[i2] += sdir;
            tan2[i0] += tdir;
            tan2[i1] += tdir;
            tan2[i2] += tdir;
        }
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let normal = Vec3::from_array(normals[i]).normalize_or(Vec3::Y);
        let t = tan1[i];
        // Gram-Schmidt orthogonalization: project accumulated tangent onto plane orthogonal to N.
        let ortho = t - normal * normal.dot(t);
        if ortho.length_squared() > 1e-8 {
            let tangent = ortho.normalize();
            let handedness = if normal.cross(tangent).dot(tan2[i]) < 0.0 {
                -1.0
            } else {
                1.0
            };
            out.push(Vec4::new(tangent.x, tangent.y, tangent.z, handedness).to_array());
        } else {
            // Degenerate UV fallback: construct deterministic orthonormal tangent to normal.
            let ref_axis = if normal.y.abs() < 0.999 {
                Vec3::Y
            } else {
                Vec3::X
            };
            let tangent = ref_axis.cross(normal).normalize();
            out.push([tangent.x, tangent.y, tangent.z, 1.0]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_geometry_invariants(geo: &GeometryData) {
        assert!(!geo.vertices.is_empty());
        assert!(!geo.indices.is_empty());
        assert_eq!(geo.indices.len() % 3, 0);
        for &idx in &geo.indices {
            assert!((idx as usize) < geo.vertices.len());
        }
        for v in &geo.vertices {
            let n = Vec3::from_array(v.normal);
            assert!((n.length() - 1.0).abs() < 1e-3, "non-unit normal: {n:?}");
            let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            assert!((t.length() - 1.0).abs() < 1e-3, "non-unit tangent: {t:?}");
            assert!(
                (v.tangent[3].abs() - 1.0).abs() < 1e-5,
                "invalid handedness: {}",
                v.tangent[3]
            );
            let p = Vec3::from_array(v.position);
            assert!(
                p.distance(geo.bounding_sphere.center) <= geo.bounding_sphere.radius + 1e-4,
                "vertex outside bounding sphere"
            );
        }
    }

    #[test]
    fn all_six_builtin_primitives_satisfy_invariants() {
        assert_geometry_invariants(&GeometryData::box_mesh(2.0, 1.0, 3.0));
        assert_geometry_invariants(&GeometryData::sphere(1.5, 16, 12));
        assert_geometry_invariants(&GeometryData::plane(4.0, 4.0, 4, 4));
        assert_geometry_invariants(&GeometryData::cylinder(0.5, 1.0, 2.0, 16, false));
        assert_geometry_invariants(&GeometryData::torus(2.0, 0.5, 12, 24));
        assert_geometry_invariants(&GeometryData::fullscreen_quad());
    }

    #[test]
    fn from_attributes_auto_computes_normals_and_rejects_bad_lengths() {
        let positions = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let geo = GeometryData::from_attributes(&positions, None, None, None, None).unwrap();
        assert_geometry_invariants(&geo);
        // CCW triangle in XY should point along +Z
        assert!((geo.vertices[0].normal[2] - 1.0).abs() < 1e-5);

        let err =
            GeometryData::from_attributes(&positions, Some(&[[0.0, 0.0, 1.0]]), None, None, None)
                .unwrap_err();
        assert_eq!(err.code(), "BUFFER_LAYOUT_ERROR");

        let oob = GeometryData::from_attributes(&positions, None, None, None, Some(&[0, 1, 9]))
            .unwrap_err();
        assert_eq!(oob.code(), "OUT_OF_BOUNDS");
    }
}
