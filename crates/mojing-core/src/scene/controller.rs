//! Pure-Rust, platform-agnostic camera controllers (`OrbitController` and `FlyController`).
//!
//! All controllers use pure `glam` math in Right-Handed Y-up coordinates (`+X` right, `+Y` up,
//! `-Z` forward) and accept caller-supplied `dt: f32` with zero OS/windowing or `std::time::Instant`
//! dependencies, ensuring 100% compatibility with `wasm32-unknown-unknown`.

use glam::{EulerRot, Quat, Vec3};

use crate::scene::{CameraKind, CameraRecord};

/// Maximum absolute pitch angle in radians (`89.0°`), preventing gimbal lock at the poles.
pub const MAX_PITCH_RAD: f32 = 1.553_343;

/// Spherical-coordinate orbit camera controller with exponential damping.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct OrbitController {
    /// Current smoothed focus point in world space.
    pub target: Vec3,
    /// Current smoothed distance from `target` to camera eye.
    pub distance: f32,
    /// Current smoothed azimuth angle around `+Y` in radians (CCW when viewed from `+Y`).
    pub yaw: f32,
    /// Current smoothed elevation angle in `[-MAX_PITCH_RAD, +MAX_PITCH_RAD]` (positive = above target).
    pub pitch: f32,
    desired_target: Vec3,
    desired_distance: f32,
    desired_yaw: f32,
    desired_pitch: f32,
    /// Minimum allowed orbit distance (default `0.2`).
    pub min_distance: f32,
    /// Maximum allowed orbit distance (default `10_000.0`).
    pub max_distance: f32,
    /// Minimum allowed pitch angle in radians (default `-MAX_PITCH_RAD`).
    pub min_pitch: f32,
    /// Maximum allowed pitch angle in radians (default `+MAX_PITCH_RAD`).
    pub max_pitch: f32,
    /// Exponential scroll zoom sensitivity (default `0.1`).
    pub zoom_speed: f32,
    /// Exponential damping rate in `1/s`; `<= 0.0` snaps immediately (default `10.0`).
    pub damping: f32,
    /// Orthographic half-height per unit orbit distance (default `0.5`).
    pub ortho_height_per_distance: f32,
}

impl Default for OrbitController {
    fn default() -> Self {
        Self::new(Vec3::ZERO, 5.0, 0.0, 0.0)
    }
}

/// Computes the exponential damping blend factor in `[0.0, 1.0]`.
///
/// Non-positive or non-finite `damping`, or non-finite `dt`, returns `1.0` (instant snap).
/// Otherwise `dt` is clamped to `[0.0, 0.1]` to stay stable across frame-time spikes.
#[inline]
fn damping_alpha(damping: f32, dt: f32) -> f32 {
    if damping <= 0.0 || !damping.is_finite() || !dt.is_finite() {
        1.0
    } else {
        let clamped_dt = dt.clamp(0.0, 0.1);
        1.0 - (-damping * clamped_dt).exp()
    }
}

impl OrbitController {
    /// Creates an orbit controller centered on `target` at `(distance, yaw, pitch)`.
    pub fn new(target: Vec3, distance: f32, yaw: f32, pitch: f32) -> Self {
        let min_distance = 0.2;
        let max_distance = 10_000.0;
        let min_pitch = -MAX_PITCH_RAD;
        let max_pitch = MAX_PITCH_RAD;

        let target = if target.is_finite() {
            target
        } else {
            Vec3::ZERO
        };
        let distance = if distance.is_finite() {
            distance.clamp(min_distance, max_distance)
        } else {
            1.0
        };
        let yaw = if yaw.is_finite() { yaw } else { 0.0 };
        let pitch = if pitch.is_finite() {
            pitch.clamp(min_pitch, max_pitch)
        } else {
            0.0
        };

        Self {
            target,
            distance,
            yaw,
            pitch,
            desired_target: target,
            desired_distance: distance,
            desired_yaw: yaw,
            desired_pitch: pitch,
            min_distance,
            max_distance,
            min_pitch,
            max_pitch,
            zoom_speed: 0.1,
            damping: 10.0,
            ortho_height_per_distance: 0.5,
        }
    }

    /// Creates an orbit controller positioned at `eye` looking toward `target`.
    ///
    /// Falls back to `(distance = 1.0, yaw = 0.0, pitch = 0.0)` when `eye` and `target` are
    /// coincident or non-finite, and clamps near-polar elevations to `[-MAX_PITCH_RAD, +MAX_PITCH_RAD]`.
    pub fn from_look_at(eye: Vec3, target: Vec3) -> Self {
        let target = if target.is_finite() {
            target
        } else {
            Vec3::ZERO
        };
        let offset = eye - target;
        if !offset.is_finite() || offset.length_squared() < 1e-12 {
            return Self::new(target, 1.0, 0.0, 0.0);
        }

        let distance = offset.length();
        let pitch = (offset.y / distance)
            .clamp(-1.0, 1.0)
            .asin()
            .clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
        let horiz_len_sq = offset.x * offset.x + offset.z * offset.z;
        let yaw = if horiz_len_sq < 1e-12 {
            0.0
        } else {
            offset.x.atan2(offset.z)
        };

        Self::new(target, distance, yaw, pitch)
    }

    /// Computes the world-space camera eye position from current `(target, distance, yaw, pitch)`.
    #[inline]
    pub fn eye(&self) -> Vec3 {
        let cos_p = self.pitch.cos();
        self.target
            + Vec3::new(
                self.distance * cos_p * self.yaw.sin(),
                self.distance * self.pitch.sin(),
                self.distance * cos_p * self.yaw.cos(),
            )
    }

    /// Computes the camera orientation quaternion using `EulerRot::YXZ` (`yaw`, `-pitch`, `0.0`).
    #[inline]
    pub fn orientation(&self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.yaw, -self.pitch, 0.0)
    }

    /// Adjusts the desired orbit angles by `(delta_yaw_rad, delta_pitch_rad)`.
    ///
    /// Yaw is intentionally never wrapped so damped rotations remain continuous across `±π`.
    pub fn orbit(&mut self, delta_yaw_rad: f32, delta_pitch_rad: f32) {
        if delta_yaw_rad.is_finite() {
            self.desired_yaw += delta_yaw_rad;
        }
        if delta_pitch_rad.is_finite() {
            self.desired_pitch =
                (self.desired_pitch + delta_pitch_rad).clamp(self.min_pitch, self.max_pitch);
        }
    }

    /// Pans the desired target in the camera's local right/up plane scaled by distance and FOV.
    pub fn pan(
        &mut self,
        delta_x_px: f32,
        delta_y_px: f32,
        fov_y_rad: f32,
        viewport_height_px: f32,
    ) {
        if !delta_x_px.is_finite()
            || !delta_y_px.is_finite()
            || !fov_y_rad.is_finite()
            || !viewport_height_px.is_finite()
        {
            return;
        }
        let world_per_px =
            2.0 * self.desired_distance * (fov_y_rad * 0.5).tan() / viewport_height_px.max(1.0);
        let rot = self.orientation();
        let right = rot * Vec3::X;
        let true_up = rot * Vec3::Y;
        self.desired_target += (-right * delta_x_px + true_up * delta_y_px) * world_per_px;
    }

    /// Multiplicatively adjusts the desired orbit distance from scroll wheel input.
    pub fn zoom(&mut self, delta_scroll: f32) {
        if !delta_scroll.is_finite() {
            return;
        }
        let factor = (-delta_scroll * self.zoom_speed).exp();
        self.desired_distance =
            (self.desired_distance * factor).clamp(self.min_distance, self.max_distance);
    }

    /// Advances exponential damping toward the desired orbit state by `dt` seconds.
    pub fn update(&mut self, dt: f32) {
        let alpha = damping_alpha(self.damping, dt);
        self.target = self.target.lerp(self.desired_target, alpha);
        self.distance += (self.desired_distance - self.distance) * alpha;
        self.yaw += (self.desired_yaw - self.yaw) * alpha;
        self.pitch += (self.desired_pitch - self.pitch) * alpha;
    }

    /// Sets the desired focus target.
    pub fn set_target(&mut self, target: Vec3) {
        if target.is_finite() {
            self.desired_target = target;
        }
    }

    /// Updates `(min_distance, max_distance)` bounds and clamps current/desired distance.
    pub fn set_distance_bounds(&mut self, min_distance: f32, max_distance: f32) {
        if !min_distance.is_finite() || !max_distance.is_finite() {
            return;
        }
        let min_d = min_distance.max(1e-4);
        let max_d = max_distance.max(min_d);
        self.min_distance = min_d;
        self.max_distance = max_d;
        self.distance = self.distance.clamp(min_d, max_d);
        self.desired_distance = self.desired_distance.clamp(min_d, max_d);
    }

    /// Updates `(min_pitch, max_pitch)` bounds (clamped within `[-MAX_PITCH_RAD, +MAX_PITCH_RAD]`).
    pub fn set_pitch_bounds(&mut self, min_pitch: f32, max_pitch: f32) {
        if !min_pitch.is_finite() || !max_pitch.is_finite() {
            return;
        }
        let min_p = min_pitch.clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
        let max_p = max_pitch.clamp(min_p, MAX_PITCH_RAD);
        self.min_pitch = min_p;
        self.max_pitch = max_p;
        self.pitch = self.pitch.clamp(min_p, max_p);
        self.desired_pitch = self.desired_pitch.clamp(min_p, max_p);
    }

    /// Sets the exponential damping rate (`<= 0.0` disables damping for instant snap).
    pub fn set_damping(&mut self, damping: f32) {
        self.damping = damping;
    }

    /// Writes position, orientation, and (for orthographic cameras) distance-scaled extents to `camera`.
    pub fn apply_to_camera(&self, camera: &mut CameraRecord) {
        camera.position = self.eye();
        camera.rotation = self.orientation();

        if let CameraKind::Orthographic {
            left,
            right,
            bottom,
            top,
            ..
        } = &mut camera.kind
        {
            let height = (*top - *bottom).abs().max(1e-6);
            let raw_aspect = ((*right - *left) / height).abs();
            let aspect = if raw_aspect.is_finite() && raw_aspect > 0.0 {
                raw_aspect
            } else {
                1.0
            };
            let half_h = self.distance * self.ortho_height_per_distance;
            let half_w = half_h * aspect;
            *left = -half_w;
            *right = half_w;
            *bottom = -half_h;
            *top = half_h;
        }
    }
}

/// First-person free-fly camera controller supporting WASD/QE movement and mouse look.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct FlyController {
    /// World-space camera position.
    pub position: Vec3,
    /// Yaw angle around `+Y` in radians (positive = counter-clockwise left turn).
    pub yaw: f32,
    /// Pitch angle in `[-MAX_PITCH_RAD, +MAX_PITCH_RAD]` (positive = looking up / nose up).
    pub pitch: f32,
    /// Base movement speed in world units per second (default `5.0`).
    pub move_speed: f32,
    /// Speed multiplier (e.g. sprint/slow modifier, default `1.0`).
    pub speed_multiplier: f32,
}

impl Default for FlyController {
    fn default() -> Self {
        Self::new(Vec3::ZERO, 0.0, 0.0)
    }
}

impl FlyController {
    /// Creates a fly controller at `position` with initial `(yaw, pitch)`.
    pub fn new(position: Vec3, yaw: f32, pitch: f32) -> Self {
        Self {
            position: if position.is_finite() {
                position
            } else {
                Vec3::ZERO
            },
            yaw: if yaw.is_finite() { yaw } else { 0.0 },
            pitch: if pitch.is_finite() {
                pitch.clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD)
            } else {
                0.0
            },
            move_speed: 5.0,
            speed_multiplier: 1.0,
        }
    }

    /// Pitch-inclusive forward direction vector (`(0, 0, -1)` at `yaw = 0, pitch = 0`).
    #[inline]
    pub fn forward(&self) -> Vec3 {
        let cos_p = self.pitch.cos();
        Vec3::new(
            -self.yaw.sin() * cos_p,
            self.pitch.sin(),
            -self.yaw.cos() * cos_p,
        )
    }

    /// Horizontal right direction vector (`(1, 0, 0)` at `yaw = 0`).
    #[inline]
    pub fn right(&self) -> Vec3 {
        Vec3::new(self.yaw.cos(), 0.0, -self.yaw.sin())
    }

    /// World up direction vector (`Vec3::Y`).
    #[inline]
    pub fn up(&self) -> Vec3 {
        Vec3::Y
    }

    /// Camera orientation quaternion using `EulerRot::YXZ` (`yaw`, `pitch`, `0.0`).
    #[inline]
    pub fn orientation(&self) -> Quat {
        Quat::from_euler(EulerRot::YXZ, self.yaw, self.pitch, 0.0)
    }

    /// Rotates look direction by `(delta_yaw_rad, delta_pitch_rad)`, clamping pitch to `±MAX_PITCH_RAD`.
    pub fn look(&mut self, delta_yaw_rad: f32, delta_pitch_rad: f32) {
        if delta_yaw_rad.is_finite() {
            self.yaw += delta_yaw_rad;
        }
        if delta_pitch_rad.is_finite() {
            self.pitch = (self.pitch + delta_pitch_rad).clamp(-MAX_PITCH_RAD, MAX_PITCH_RAD);
        }
    }

    /// Moves the camera along local forward, horizontal right, and world `+Y` axes.
    pub fn move_local(&mut self, forward_axis: f32, right_axis: f32, up_axis: f32, dt: f32) {
        if !dt.is_finite()
            || !forward_axis.is_finite()
            || !right_axis.is_finite()
            || !up_axis.is_finite()
        {
            return;
        }
        let clamped_dt = dt.clamp(0.0, 0.1);
        let speed = self.move_speed * self.speed_multiplier;
        let delta =
            (self.forward() * forward_axis + self.right() * right_axis + self.up() * up_axis)
                * speed
                * clamped_dt;
        self.position += delta;
    }

    /// Sets the base movement speed in world units per second.
    pub fn set_move_speed(&mut self, move_speed: f32) {
        if move_speed.is_finite() {
            self.move_speed = move_speed.max(0.0);
        }
    }

    /// Sets the movement speed multiplier.
    pub fn set_speed_multiplier(&mut self, speed_multiplier: f32) {
        if speed_multiplier.is_finite() {
            self.speed_multiplier = speed_multiplier.max(0.0);
        }
    }

    /// Writes position and orientation to `camera` without modifying `camera.kind`.
    pub fn apply_to_camera(&self, camera: &mut CameraRecord) {
        camera.position = self.position;
        camera.rotation = self.orientation();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4, PI};

    #[test]
    fn orbit_from_look_at_matches_eye_and_handles_degenerate_and_polar_inputs() {
        // Normal look-at
        let target = Vec3::new(1.0, 2.0, -3.0);
        let eye = target + Vec3::new(3.0, 4.0, 5.0);
        let ctrl = OrbitController::from_look_at(eye, target);
        assert!(
            (ctrl.eye() - eye).length() < 1e-4,
            "eye mismatch: got {:?}, expected {:?}",
            ctrl.eye(),
            eye
        );
        assert!((ctrl.target - target).length() < 1e-6);

        // Degenerate eye == target fallback -> (distance = 1.0, yaw = 0.0, pitch = 0.0)
        let degen = OrbitController::from_look_at(target, target);
        assert!((degen.distance - 1.0).abs() < 1e-6);
        assert!(degen.yaw.abs() < 1e-6);
        assert!(degen.pitch.abs() < 1e-6);
        assert!((degen.eye() - (target + Vec3::Z)).length() < 1e-5);

        // NaN eye fallback
        let nan_ctrl = OrbitController::from_look_at(Vec3::NAN, target);
        assert!(nan_ctrl.eye().is_finite());
        assert!((nan_ctrl.distance - 1.0).abs() < 1e-6);

        // Straight-above pole -> pitch clamped to +MAX_PITCH_RAD, yaw = 0.0, eye finite
        let polar_top = OrbitController::from_look_at(Vec3::new(0.0, 10.0, 0.0), Vec3::ZERO);
        assert!((polar_top.pitch - MAX_PITCH_RAD).abs() < 1e-6);
        assert!(polar_top.yaw.abs() < 1e-6);
        assert!(polar_top.eye().is_finite());

        // Straight-below pole -> pitch clamped to -MAX_PITCH_RAD
        let polar_bottom = OrbitController::from_look_at(Vec3::new(0.0, -10.0, 0.0), Vec3::ZERO);
        assert!((polar_bottom.pitch + MAX_PITCH_RAD).abs() < 1e-6);
        assert!(polar_bottom.yaw.abs() < 1e-6);
        assert!(polar_bottom.eye().is_finite());
    }

    #[test]
    fn orbit_pitch_clamped_to_max_pitch_rad() {
        let mut ctrl = OrbitController::new(Vec3::ZERO, 5.0, 0.0, 10.0);
        assert!((ctrl.pitch - MAX_PITCH_RAD).abs() < 1e-6);

        ctrl.set_damping(0.0);
        ctrl.orbit(0.0, 100.0);
        ctrl.update(0.016);
        assert!((ctrl.pitch - MAX_PITCH_RAD).abs() < 1e-6);

        ctrl.orbit(0.0, -200.0);
        ctrl.update(0.016);
        assert!((ctrl.pitch + MAX_PITCH_RAD).abs() < 1e-6);

        // Custom pitch bounds stay within [-MAX_PITCH_RAD, +MAX_PITCH_RAD]
        ctrl.set_pitch_bounds(-0.5, 0.75);
        ctrl.orbit(0.0, 5.0);
        ctrl.update(0.016);
        assert!((ctrl.pitch - 0.75).abs() < 1e-6);
    }

    #[test]
    fn orbit_zoom_multiplicative_and_respects_min_max_distance() {
        let mut ctrl = OrbitController::new(Vec3::ZERO, 10.0, 0.0, 0.0);
        ctrl.set_damping(0.0);

        let before = ctrl.distance;
        ctrl.zoom(2.0);
        ctrl.update(0.016);
        let expected = before * (-2.0_f32 * ctrl.zoom_speed).exp();
        assert!((ctrl.distance - expected).abs() < 1e-5);

        // Zoom in heavily -> clamped to min_distance (0.2)
        ctrl.zoom(10_000.0);
        ctrl.update(0.016);
        assert!((ctrl.distance - 0.2).abs() < 1e-6);

        // Zoom out heavily -> clamped to max_distance (10_000.0)
        ctrl.zoom(-10_000.0);
        ctrl.update(0.016);
        assert!((ctrl.distance - 10_000.0).abs() < 1e-3);

        // Custom bounds
        ctrl.set_distance_bounds(1.0, 50.0);
        assert!((ctrl.distance - 50.0).abs() < 1e-5);
    }

    #[test]
    fn orbit_pan_scales_with_distance_and_fov_in_camera_plane() {
        let fov = FRAC_PI_2; // tan(fov/2) = 1.0
        let viewport_h = 1000.0;

        let mut near_ctrl = OrbitController::new(Vec3::ZERO, 10.0, 0.3, 0.4);
        near_ctrl.set_damping(0.0);
        near_ctrl.pan(100.0, 50.0, fov, viewport_h);
        near_ctrl.update(0.016);

        let mut far_ctrl = OrbitController::new(Vec3::ZERO, 20.0, 0.3, 0.4);
        far_ctrl.set_damping(0.0);
        far_ctrl.pan(100.0, 50.0, fov, viewport_h);
        far_ctrl.update(0.016);

        // Distance doubled -> pan displacement doubles exactly
        assert!(
            (far_ctrl.target - near_ctrl.target * 2.0).length() < 1e-4,
            "far={:?}, 2*near={:?}",
            far_ctrl.target,
            near_ctrl.target * 2.0
        );

        // Displacement lies strictly in the camera right/up plane (orthogonal to view forward)
        let forward = near_ctrl.orientation() * Vec3::NEG_Z;
        assert!(
            near_ctrl.target.dot(forward).abs() < 1e-5,
            "pan moved out of camera plane: dot={}",
            near_ctrl.target.dot(forward)
        );

        // Magnitude check: world_per_px = 2 * 10 * tan(PI/4) / 1000 = 0.02
        let expected_len = (100.0_f32.hypot(50.0)) * 0.02;
        assert!((near_ctrl.target.length() - expected_len).abs() < 1e-4);
    }

    #[test]
    fn orbit_damping_zero_and_non_finite_dt_snap_immediately_and_positive_damping_converges() {
        // damping <= 0.0 => instant snap (alpha = 1.0)
        let mut snap_ctrl = OrbitController::new(Vec3::ZERO, 5.0, 0.0, 0.0);
        snap_ctrl.set_damping(0.0);
        snap_ctrl.orbit(1.0, 0.5);
        snap_ctrl.update(0.016);
        assert!((snap_ctrl.yaw - 1.0).abs() < 1e-6);
        assert!((snap_ctrl.pitch - 0.5).abs() < 1e-6);

        // Non-finite dt (NaN, Inf) => instant snap
        let mut nan_dt_ctrl = OrbitController::new(Vec3::ZERO, 5.0, 0.0, 0.0);
        nan_dt_ctrl.set_damping(10.0);
        nan_dt_ctrl.orbit(0.8, 0.3);
        nan_dt_ctrl.update(f32::NAN);
        assert!((nan_dt_ctrl.yaw - 0.8).abs() < 1e-6);
        assert!((nan_dt_ctrl.pitch - 0.3).abs() < 1e-6);

        nan_dt_ctrl.orbit(0.4, -0.1);
        nan_dt_ctrl.update(f32::INFINITY);
        assert!((nan_dt_ctrl.yaw - 1.2).abs() < 1e-6);

        // Negative dt clamped to 0.0 => zero progress
        let mut neg_dt_ctrl = OrbitController::new(Vec3::ZERO, 5.0, 0.0, 0.0);
        neg_dt_ctrl.set_damping(10.0);
        neg_dt_ctrl.orbit(1.0, 0.0);
        neg_dt_ctrl.update(-5.0);
        assert!(neg_dt_ctrl.yaw.abs() < 1e-6);

        // dt > 0.1 clamped to 0.1
        let mut large_dt_ctrl = OrbitController::new(Vec3::ZERO, 5.0, 0.0, 0.0);
        large_dt_ctrl.set_damping(10.0);
        large_dt_ctrl.orbit(1.0, 0.0);
        large_dt_ctrl.update(10.0);
        let expected_alpha = 1.0 - (-10.0_f32 * 0.1).exp();
        assert!((large_dt_ctrl.yaw - expected_alpha).abs() < 1e-5);

        // Positive damping converges across +/- PI without wrapping jump!
        let mut wrap_ctrl = OrbitController::new(Vec3::ZERO, 5.0, PI - 0.1, 0.0);
        wrap_ctrl.set_damping(10.0);
        wrap_ctrl.orbit(0.4, 0.0); // desired_yaw = PI + 0.3
        let mut prev_yaw = wrap_ctrl.yaw;
        for _ in 0..60 {
            wrap_ctrl.update(1.0 / 60.0);
            assert!(
                wrap_ctrl.yaw >= prev_yaw - 1e-6,
                "yaw jumped backwards across PI: prev={prev_yaw}, now={}",
                wrap_ctrl.yaw
            );
            prev_yaw = wrap_ctrl.yaw;
        }
        assert!((wrap_ctrl.yaw - (PI + 0.3)).abs() < 1e-3);
    }

    #[test]
    fn orbit_apply_to_camera_uses_yxz_euler_preserves_perspective_and_scales_ortho_extents() {
        let ctrl = OrbitController::new(Vec3::new(1.0, 0.0, -2.0), 8.0, 0.7, 0.4);

        // Perspective camera: kind & aspect preserved, forward points directly at target
        let mut persp = CameraRecord::new_perspective(FRAC_PI_4, 16.0 / 9.0, 0.1, 500.0);
        let orig_kind = persp.kind;
        ctrl.apply_to_camera(&mut persp);
        assert_eq!(persp.kind, orig_kind);
        assert!((persp.position - ctrl.eye()).length() < 1e-5);
        let expected_rot = Quat::from_euler(EulerRot::YXZ, ctrl.yaw, -ctrl.pitch, 0.0);
        assert!(persp.rotation.is_finite());
        assert!((persp.rotation.dot(expected_rot).abs() - 1.0).abs() < 1e-5);
        let cam_forward = persp.rotation * Vec3::NEG_Z;
        let to_target = (ctrl.target - persp.position).normalize();
        assert!((cam_forward - to_target).length() < 1e-5);

        // Orthographic camera: aspect preserved, extents scaled by distance * ortho_height_per_distance
        let mut ortho = CameraRecord::new_orthographic(-2.0, 2.0, -1.0, 1.0, 0.1, 100.0);
        // Apply multiple times to verify zero cumulative drift
        for _ in 0..5 {
            ctrl.apply_to_camera(&mut ortho);
        }
        match ortho.kind {
            CameraKind::Orthographic {
                left,
                right,
                bottom,
                top,
                near,
                far,
            } => {
                let expected_half_h = ctrl.distance * ctrl.ortho_height_per_distance;
                let expected_half_w = expected_half_h * 2.0; // aspect = 4 / 2 = 2.0
                assert!((top - expected_half_h).abs() < 1e-5);
                assert!((bottom + expected_half_h).abs() < 1e-5);
                assert!((right - expected_half_w).abs() < 1e-5);
                assert!((left + expected_half_w).abs() < 1e-5);
                assert!((near - 0.1).abs() < 1e-6);
                assert!((far - 100.0).abs() < 1e-6);
            }
            _ => panic!("expected orthographic camera kind"),
        }
    }

    #[test]
    fn fly_move_forward_advances_along_negative_z_at_zero_yaw_and_respects_pitch() {
        let mut fly = FlyController::new(Vec3::ZERO, 0.0, 0.0);
        fly.set_move_speed(10.0);
        fly.move_local(1.0, 0.0, 0.0, 0.1);
        assert!(
            (fly.position - Vec3::new(0.0, 0.0, -1.0)).length() < 1e-5,
            "pos={:?}",
            fly.position
        );

        // Pitch up by +45 deg -> forward has +Y and -Z components
        let mut pitched = FlyController::new(Vec3::ZERO, 0.0, FRAC_PI_4);
        pitched.set_move_speed(10.0);
        pitched.move_local(1.0, 0.0, 0.0, 0.1);
        let expected = Vec3::new(0.0, FRAC_PI_4.sin(), -FRAC_PI_4.cos());
        assert!(
            (pitched.position - expected).length() < 1e-5,
            "pitched pos={:?}, expected={:?}",
            pitched.position,
            expected
        );
    }

    #[test]
    fn fly_move_right_is_horizontal_and_up_is_world_y() {
        let mut fly = FlyController::new(Vec3::ZERO, 0.0, 0.6);
        fly.set_move_speed(10.0);
        fly.set_speed_multiplier(2.0);

        // Right is horizontal (+X at yaw=0) regardless of pitch
        fly.move_local(0.0, 1.0, 0.0, 0.05);
        assert!(
            (fly.position - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-5,
            "pos={:?}",
            fly.position
        );
        assert!(fly.right().y.abs() < 1e-6);

        // Up is world +Y regardless of pitch/yaw
        fly.look(0.9, -0.4);
        fly.move_local(0.0, 0.0, 1.0, 0.05);
        assert!(
            (fly.position - Vec3::new(1.0, 1.0, 0.0)).length() < 1e-5,
            "pos={:?}",
            fly.position
        );
        assert_eq!(fly.up(), Vec3::Y);
    }

    #[test]
    fn fly_pitch_clamped_to_max_pitch_rad_with_positive_pitch_looking_up() {
        let mut fly = FlyController::new(Vec3::ZERO, 0.0, 0.0);
        fly.look(0.0, 5.0);
        assert!((fly.pitch - MAX_PITCH_RAD).abs() < 1e-6);
        assert!(fly.forward().y > 0.99);

        fly.look(0.0, -10.0);
        assert!((fly.pitch + MAX_PITCH_RAD).abs() < 1e-6);
        assert!(fly.forward().y < -0.99);
    }

    #[test]
    fn fly_apply_to_camera_sets_position_and_yxz_orientation_without_mutating_kind() {
        let fly = FlyController::new(Vec3::new(4.0, 2.0, -1.0), 0.5, 0.3);
        let mut cam = CameraRecord::new_perspective(FRAC_PI_4, 1.5, 0.1, 200.0);
        let orig_kind = cam.kind;

        fly.apply_to_camera(&mut cam);
        assert_eq!(cam.kind, orig_kind);
        assert!((cam.position - fly.position).length() < 1e-6);

        let expected_rot = Quat::from_euler(EulerRot::YXZ, fly.yaw, fly.pitch, 0.0);
        assert!(cam.rotation.is_finite());
        assert!((cam.rotation.dot(expected_rot).abs() - 1.0).abs() < 1e-5);

        // Orientation forward matches fly.forward()
        let cam_forward = cam.rotation * Vec3::NEG_Z;
        assert!(
            (cam_forward - fly.forward()).length() < 1e-5,
            "cam_forward={cam_forward:?}, fly.forward={:?}",
            fly.forward()
        );
    }
}
