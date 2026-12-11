//! Linear algebra helpers, Reverse-Z projection matrices, frustum plane extraction,
//! and bounding volumes for Right-Handed Y-up 3D rendering.
//!
//! # Coordinate & Depth Conventions
//!
//! - **World & View Space**: Right-Handed Y-up (`+X` right, `+Y` up, camera looks along `-Z`).
//! - **Clip & NDC Space (WebGPU)**: `x, y` in `[-1.0, 1.0]` with `+Y` up; depth `z_ndc` in
//!   `[0.0, 1.0]` using **Reverse-Z** (`z_view = -near` maps to `1.0`, `z_view = -far` maps to
//!   `0.0`). Pairing Reverse-Z with a floating-point depth buffer (`Depth32Float`) cancels the
//!   hyperbolic `1/z` compression against IEEE-754 mantissa density near `0.0`, eliminating
//!   z-fighting across extreme near/far ratios (e.g., `0.05` to `50_000.0` or infinity).
//! - **Matrices**: Column-major `glam::Mat4`, directly compatible with WGSL `mat4x4<f32>`.

pub mod bvh;

use glam::{Mat4, Vec3, Vec4};

/// World- or local-space 3D ray defined by an origin and a normalized direction vector.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Ray {
    /// Ray origin point.
    pub origin: Vec3,
    /// Unit-length ray direction.
    pub direction: Vec3,
}

impl Ray {
    /// Creates a ray, normalizing `direction` (falling back to `-Z` if degenerate).
    pub fn new(origin: Vec3, direction: Vec3) -> Self {
        Self {
            origin,
            direction: direction.normalize_or(Vec3::NEG_Z),
        }
    }

    /// Evaluates the point along the ray at parameter `t`: `origin + direction * t`.
    #[inline]
    pub fn at(&self, t: f32) -> Vec3 {
        self.origin + self.direction * t
    }
}

/// Builds a Right-Handed Y-up view matrix looking from `eye` toward `target` with reference `up`.
///
/// Constructs an orthonormal camera basis `(s, u, -f)` where:
/// - `f = normalize(target - eye)` is the camera forward direction (mapped to view `-Z`),
/// - `s = normalize(f x up)` is the camera right vector (mapped to view `+X`),
/// - `u = s x f` is the orthogonalized camera up vector (mapped to view `+Y`).
///
/// Falls back to `-Z` / `+X` if `eye == target` or `f` is collinear with `up` so the returned
/// matrix never contains `NaN`.
pub fn look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Mat4 {
    let f = (target - eye).normalize_or(Vec3::NEG_Z);
    let s = f.cross(up).normalize_or(Vec3::X);
    let u = s.cross(f);
    // Row vectors of the rotation are [s, u, -f], transposed into column-major storage,
    // with the last column encoding `-R * eye`.
    Mat4::from_cols(
        Vec4::new(s.x, u.x, -f.x, 0.0),
        Vec4::new(s.y, u.y, -f.y, 0.0),
        Vec4::new(s.z, u.z, -f.z, 0.0),
        Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
    )
}

/// Builds a Right-Handed Y-up perspective projection mapped to WebGPU Reverse-Z depth `[1.0, 0.0]`.
///
/// - View space looks down `-Z`, so `w_clip = -z_view`.
/// - `z_view = -near` always maps to `z_ndc = 1.0`.
/// - When `far` is infinite (`f32::INFINITY`), produces an infinite Reverse-Z projection:
///   `z_ndc = near / (-z_view)`, approaching `0.0` asymptotically as `-z_view -> +inf`.
/// - Otherwise maps `z_view = -far` to `z_ndc = 0.0` via:
///   `a = near / (far - near)`, `b = (near * far) / (far - near)`,
///   giving `z_ndc = (a * z_view + b) / (-z_view)`.
///
/// `near`, `aspect_ratio`, and finite `far` are clamped away from degenerate/zero values to
/// prevent division by zero.
pub fn perspective_reverse_z_rh(
    fov_y_radians: f32,
    aspect_ratio: f32,
    near: f32,
    far: f32,
) -> Mat4 {
    let near = near.max(1e-5);
    let aspect = aspect_ratio.max(1e-5);
    let f = 1.0 / (0.5 * fov_y_radians).tan();
    if far.is_infinite() {
        // Limit as far -> +inf: a = near/(far-near) -> 0, b = (near*far)/(far-near) -> near.
        return Mat4::from_cols(
            Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            Vec4::new(0.0, f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, -1.0),
            Vec4::new(0.0, 0.0, near, 0.0),
        );
    }
    let far = far.max(near + 1e-4);
    let inv_range = 1.0 / (far - near);
    let a = near * inv_range;
    let b = (near * far) * inv_range;

    Mat4::from_cols(
        Vec4::new(f / aspect, 0.0, 0.0, 0.0),
        Vec4::new(0.0, f, 0.0, 0.0),
        Vec4::new(0.0, 0.0, a, -1.0),
        Vec4::new(0.0, 0.0, b, 0.0),
    )
}

/// Builds a Right-Handed Y-up orthographic projection mapped to WebGPU Reverse-Z depth `[1.0, 0.0]`.
///
/// Maps `[left, right]` and `[bottom, top]` linearly to `[-1.0, 1.0]`, and maps view-space depth
/// `z_view = -near` to `z_ndc = 1.0` and `z_view = -far` to `z_ndc = 0.0` via:
/// `z_ndc = (z_view + far) / (far - near)`.
pub fn orthographic_reverse_z_rh(
    left: f32,
    right: f32,
    bottom: f32,
    top: f32,
    near: f32,
    far: f32,
) -> Mat4 {
    let inv_w = 1.0 / (right - left);
    let inv_h = 1.0 / (top - bottom);
    let inv_d = 1.0 / (far - near);

    Mat4::from_cols(
        Vec4::new(2.0 * inv_w, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 * inv_h, 0.0, 0.0),
        Vec4::new(0.0, 0.0, inv_d, 0.0),
        Vec4::new(
            -(right + left) * inv_w,
            -(top + bottom) * inv_h,
            far * inv_d,
            1.0,
        ),
    )
}

/// Extracts 6 unit-normal frustum planes `[left, right, bottom, top, far, near]` from a
/// Reverse-Z `view_proj` matrix using the Gribb-Hartmann method.
///
/// Under WebGPU Reverse-Z clip bounds (`-w <= x, y <= w` and `0 <= z <= w`), each clip-space
/// inequality yields an inward-pointing world-space half-space `dot(plane.xyz, p) + plane.w >= 0`:
/// - Index 0 (`Left`):   `row3 + row0` (`x >= -w`)
/// - Index 1 (`Right`):  `row3 - row0` (`x <=  w`)
/// - Index 2 (`Bottom`): `row3 + row1` (`y >= -w`)
/// - Index 3 (`Top`):    `row3 - row1` (`y <=  w`)
/// - Index 4 (`Far`):    `row2`        (`z >=  0`, Reverse-Z far plane; vanishes to `0` at inf)
/// - Index 5 (`Near`):   `row3 - row2` (`z <=  w`, Reverse-Z near plane)
///
/// Each plane is normalized by `||plane.xyz||` so `dot(plane.xyz, p) + plane.w` is the exact
/// signed Euclidean distance from `p` to the plane (used by both CPU and GPU sphere culling).
pub fn extract_frustum_planes_reverse_z(view_proj: Mat4) -> [Vec4; 6] {
    let r0 = view_proj.row(0);
    let r1 = view_proj.row(1);
    let r2 = view_proj.row(2);
    let r3 = view_proj.row(3);

    let raw = [
        r3 + r0, // Left:   x >= -w
        r3 - r0, // Right:  x <=  w
        r3 + r1, // Bottom: y >= -w
        r3 - r1, // Top:    y <=  w
        r2,      // Far:    z >=  0 (Reverse-Z far plane)
        r3 - r2, // Near:   z <=  w (Reverse-Z near plane)
    ];

    raw.map(|p| {
        let len = p.truncate().length();
        // Guard against degenerate planes (e.g., infinite-far plane where xyz == 0).
        if len > 1e-8 { p / len } else { p }
    })
}

/// Axis-aligned bounding box (AABB) in 3D space represented by minimum and maximum corners.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Aabb {
    /// Minimum `(x, y, z)` corner.
    pub min: Vec3,
    /// Maximum `(x, y, z)` corner.
    pub max: Vec3,
}

impl Aabb {
    /// Returns an inverted sentinel AABB (`min = +inf`, `max = -inf`) ready to be expanded by
    /// `expand_point`.
    pub fn empty() -> Self {
        Self {
            min: Vec3::splat(f32::INFINITY),
            max: Vec3::splat(f32::NEG_INFINITY),
        }
    }

    /// Computes the tightest AABB enclosing all points in `points`, or a zero-sized box at the
    /// origin if the iterator is empty.
    pub fn from_points(points: impl IntoIterator<Item = Vec3>) -> Self {
        let mut aabb = Self::empty();
        for p in points {
            aabb.expand_point(p);
        }
        if !aabb.is_valid() {
            return Self {
                min: Vec3::ZERO,
                max: Vec3::ZERO,
            };
        }
        aabb
    }

    /// Grows this AABB component-wise to include point `p`.
    #[inline]
    pub fn expand_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    /// Returns `true` if `min <= max` along all three axes (i.e., non-empty).
    #[inline]
    pub fn is_valid(&self) -> bool {
        self.min.x <= self.max.x && self.min.y <= self.max.y && self.min.z <= self.max.z
    }

    /// Returns the geometric center `0.5 * (min + max)`.
    #[inline]
    pub fn center(&self) -> Vec3 {
        0.5 * (self.min + self.max)
    }

    /// Returns the half-extents `0.5 * (max - min)` along each axis.
    #[inline]
    pub fn half_extents(&self) -> Vec3 {
        0.5 * (self.max - self.min)
    }

    /// Computes a conservative world-space AABB after applying an affine `Mat4` (Arvo's method).
    ///
    /// Instead of transforming all 8 corners, transforms the center once and projects the local
    /// half-extents through the component-wise absolute values of the upper-left 3x3 basis
    /// columns: `world_he = |M_x| * he.x + |M_y| * he.y + |M_z| * he.z`.
    pub fn transform(&self, mat: Mat4) -> Self {
        let center = mat.transform_point3(self.center());
        let he = self.half_extents();
        let abs_x = mat.x_axis.truncate().abs() * he.x;
        let abs_y = mat.y_axis.truncate().abs() * he.y;
        let abs_z = mat.z_axis.truncate().abs() * he.z;
        let world_he = abs_x + abs_y + abs_z;
        Self {
            min: center - world_he,
            max: center + world_he,
        }
    }
}

/// Bounding sphere used for fast frustum culling and broad-phase spatial tests.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct BoundingSphere {
    /// Center of the sphere in local or world space.
    pub center: Vec3,
    /// Non-negative radius enclosing the target geometry.
    pub radius: f32,
}

impl BoundingSphere {
    /// Builds a bounding sphere centered at the AABB midpoint of `points` with radius equal to the
    /// maximum Euclidean distance from that center to any point.
    ///
    /// Returns a zero-radius sphere at the origin if `points` is empty.
    pub fn from_points(points: &[Vec3]) -> Self {
        if points.is_empty() {
            return Self {
                center: Vec3::ZERO,
                radius: 0.0,
            };
        }
        let aabb = Aabb::from_points(points.iter().copied());
        let center = aabb.center();
        let mut max_sq = 0.0f32;
        for &p in points {
            max_sq = max_sq.max(p.distance_squared(center));
        }
        Self {
            center,
            radius: max_sq.sqrt(),
        }
    }

    /// Transforms the bounding sphere conservatively into world space using `mat`.
    ///
    /// Non-uniform scaling turns a sphere into an ellipsoid; multiplying `radius` by the largest
    /// basis-column norm `max(||col0||, ||col1||, ||col2||)` guarantees full containment without
    /// false culling.
    pub fn transform(&self, mat: Mat4) -> Self {
        let center = mat.transform_point3(self.center);
        let sx = mat.x_axis.truncate().length();
        let sy = mat.y_axis.truncate().length();
        let sz = mat.z_axis.truncate().length();
        let max_scale = sx.max(sy).max(sz);
        Self {
            center,
            radius: self.radius * max_scale,
        }
    }

    /// Returns `true` if the sphere intersects or lies completely inside all 6 normalized
    /// inward-pointing frustum planes.
    ///
    /// A sphere is culled as soon as its signed distance to any plane is strictly less than
    /// `-self.radius`.
    pub fn intersects_frustum(&self, planes: &[Vec4; 6]) -> bool {
        for plane in planes {
            let signed_dist = plane.truncate().dot(self.center) + plane.w;
            if signed_dist < -self.radius {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn project_z(proj: Mat4, view_z: f32) -> f32 {
        let clip = proj * Vec4::new(0.0, 0.0, view_z, 1.0);
        clip.z / clip.w
    }

    #[test]
    fn perspective_reverse_z_maps_near_to_one_and_far_to_zero() {
        let near = 0.05;
        let far = 50_000.0;
        let proj = perspective_reverse_z_rh(60.0f32.to_radians(), 16.0 / 9.0, near, far);

        let z_near = project_z(proj, -near);
        let z_far = project_z(proj, -far);
        let z_mid = project_z(proj, -10.0);

        assert!((z_near - 1.0).abs() < 1e-5, "z_near={z_near}");
        assert!(z_far.abs() < 1e-5, "z_far={z_far}");
        assert!(z_mid > 0.0 && z_mid < 1.0, "z_mid={z_mid}");

        // Verify distinct precision at extreme far distances (NFR-001)
        let z_far_a = project_z(proj, -40_000.0);
        let z_far_b = project_z(proj, -40_010.0);
        assert!(
            z_far_a > z_far_b,
            "Reverse-Z should preserve ordering near far plane: {z_far_a} vs {z_far_b}"
        );
    }

    #[test]
    fn perspective_infinite_reverse_z_works() {
        let proj = perspective_reverse_z_rh(60.0f32.to_radians(), 1.0, 0.1, f32::INFINITY);
        let z_near = project_z(proj, -0.1);
        let z_very_far = project_z(proj, -1_000_000.0);
        assert!((z_near - 1.0).abs() < 1e-5);
        assert!(z_very_far > 0.0 && z_very_far < 1e-4);
    }

    #[test]
    fn orthographic_reverse_z_maps_near_to_one_and_far_to_zero() {
        let proj = orthographic_reverse_z_rh(-10.0, 10.0, -10.0, 10.0, 1.0, 101.0);
        assert!((project_z(proj, -1.0) - 1.0).abs() < 1e-6);
        assert!(project_z(proj, -101.0).abs() < 1e-6);
        assert!((project_z(proj, -51.0) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn frustum_planes_cull_spheres_correctly() {
        let view = look_at_rh(Vec3::new(0.0, 0.0, 5.0), Vec3::ZERO, Vec3::Y);
        let proj = perspective_reverse_z_rh(60.0f32.to_radians(), 1.0, 0.1, 100.0);
        let planes = extract_frustum_planes_reverse_z(proj * view);

        let inside = BoundingSphere {
            center: Vec3::new(0.0, 0.0, 0.0),
            radius: 0.5,
        };
        let behind_camera = BoundingSphere {
            center: Vec3::new(0.0, 0.0, 10.0),
            radius: 0.5,
        };
        let too_far_right = BoundingSphere {
            center: Vec3::new(20.0, 0.0, 0.0),
            radius: 0.5,
        };
        let beyond_far = BoundingSphere {
            center: Vec3::new(0.0, 0.0, -120.0),
            radius: 1.0,
        };

        assert!(inside.intersects_frustum(&planes));
        assert!(!behind_camera.intersects_frustum(&planes));
        assert!(!too_far_right.intersects_frustum(&planes));
        assert!(!beyond_far.intersects_frustum(&planes));
    }

    #[test]
    fn bounding_sphere_respects_non_uniform_scale() {
        let s = BoundingSphere {
            center: Vec3::ZERO,
            radius: 1.0,
        };
        let mat = Mat4::from_scale_rotation_translation(
            Vec3::new(1.0, 5.0, 2.0),
            glam::Quat::IDENTITY,
            Vec3::new(3.0, 0.0, 0.0),
        );
        let ws = s.transform(mat);
        assert!((ws.center - Vec3::new(3.0, 0.0, 0.0)).length() < 1e-5);
        assert!((ws.radius - 5.0).abs() < 1e-5);
    }
}
