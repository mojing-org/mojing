//! Analytical scene lights (Directional, Point, Spot) and GPU light-buffer packing.
//!
//! Each frame, `LightPool::pack_gpu` marshals all enabled lights plus IBL/background parameters
//! into `LightUniformBufferGpu` (`4272` bytes, strictly 16-byte WGSL aligned), which is uploaded
//! to `@group(0) @binding(1)` (`var<storage, read> lights: LightUniformBuffer` in
//! `common/frame.wgsl`) and evaluated by `pbr.wgsl` and `skybox.wgsl`.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;
use slotmap::{SecondaryMap, SlotMap, new_key_type};

use crate::renderer::shadow::DirectionalShadowConfig;

new_key_type! {
    /// Generational handle to a `LightRecord` inside `LightPool`.
    pub struct LightKey;
}

/// Maximum number of active directional lights packed into `LightUniformBufferGpu` per frame.
pub const MAX_DIRECTIONAL_LIGHTS: usize = 4;
/// Maximum number of active punctual (point + spot) lights packed into `LightUniformBufferGpu` per frame.
pub const MAX_PUNCTUAL_LIGHTS: usize = 64;

/// Analytical light source parameters in linear color space.
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum LightKind {
    /// Infinitely distant parallel light (e.g., sun).
    Directional {
        /// World-space vector pointing toward the light source (normalized on GPU pack, fallback `+Y`).
        direction: Vec3, // Direction rays travel OR light-to-scene; normalized to toward-light on GPU
        /// Linear RGB light color.
        color: Vec3,
        /// Radiance intensity multiplier (clamped `>= 0.0`).
        intensity: f32,
        /// Requests shadow-map casting (currently granted to the first packed directional light).
        cast_shadow: bool,
    },
    /// Omnidirectional punctual light with smooth range falloff.
    Point {
        /// World-space light position.
        position: Vec3,
        /// Linear RGB light color.
        color: Vec3,
        /// Luminous intensity multiplier (clamped `>= 0.0`).
        intensity: f32,
        /// Maximum attenuation distance (`<= 0.0` indicates unbounded inverse-square falloff).
        range: f32,
    },
    /// Conical punctual light with smooth inner-to-outer angular falloff.
    Spot {
        /// World-space apex position.
        position: Vec3,
        /// World-space emission direction the spotlight points toward (normalized on pack, fallback `-Y`).
        direction: Vec3, // Direction spot points toward
        /// Linear RGB light color.
        color: Vec3,
        /// Luminous intensity multiplier (clamped `>= 0.0`).
        intensity: f32,
        /// Maximum attenuation distance (`<= 0.0` indicates unbounded falloff).
        range: f32,
        /// Cosine of the inner full-brightness half-angle (`cos(inner_angle)`).
        inner_cone_cos: f32,
        /// Cosine of the outer cutoff half-angle (`cos(outer_angle) <= inner_cone_cos`).
        outer_cone_cos: f32,
    },
}

/// Stored light entry inside `LightPool`.
#[derive(Debug, Copy, Clone)]
pub struct LightRecord {
    /// External monotonic client ID mapped via `ClientIdTable::lights`.
    pub client_id: u32,
    /// Disabled lights remain allocated in the pool but are excluded during `pack_gpu`.
    pub enabled: bool,
    /// Analytical light parameters and type.
    pub kind: LightKind,
}

/// Complete light specification produced by [`LightBuilder`] and accepted by `Engine::spawn_light`.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct LightSpec {
    /// Analytical light type and parameters.
    pub kind: LightKind,
    /// Whether the light is enabled for shading.
    pub enabled: bool,
    /// Optional directional shadow configuration applied automatically by `Engine::spawn_light`.
    pub shadow_config: Option<DirectionalShadowConfig>,
}

/// Consuming fluent builder for analytical scene lights (`Directional`, `Point`, and `Spot`).
///
/// # Direction Conventions
/// - [`LightBuilder::directional`]: vector pointing **toward** the light source (normalized; zero
///   or non-finite vectors fall back to `+Y`).
/// - [`LightBuilder::spot`]: emission direction the spotlight points **toward** (normalized; zero
///   or non-finite vectors fall back to `-Y`).
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct LightBuilder {
    kind: LightKind,
    enabled: bool,
    shadow_config: Option<DirectionalShadowConfig>,
}

impl LightBuilder {
    /// Creates a directional light whose vector points **toward** the light source.
    ///
    /// Zero or non-finite directions fall back to `Vec3::Y`.
    pub fn directional(direction_toward_light: impl Into<Vec3>) -> Self {
        let raw = direction_toward_light.into();
        let direction = if raw.is_finite() {
            raw.normalize_or(Vec3::Y)
        } else {
            Vec3::Y
        };
        Self {
            kind: LightKind::Directional {
                direction,
                color: Vec3::ONE,
                intensity: 1.0,
                cast_shadow: false,
            },
            enabled: true,
            shadow_config: None,
        }
    }

    /// Creates an omnidirectional point light at `position`.
    pub fn point(position: impl Into<Vec3>) -> Self {
        Self {
            kind: LightKind::Point {
                position: position.into(),
                color: Vec3::ONE,
                intensity: 1.0,
                range: 0.0,
            },
            enabled: true,
            shadow_config: None,
        }
    }

    /// Creates a conical spotlight at `position` shining along `emission_direction`.
    ///
    /// Zero or non-finite emission directions fall back to `Vec3::NEG_Y`.
    pub fn spot(position: impl Into<Vec3>, emission_direction: impl Into<Vec3>) -> Self {
        let raw = emission_direction.into();
        let direction = if raw.is_finite() {
            raw.normalize_or(Vec3::NEG_Y)
        } else {
            Vec3::NEG_Y
        };
        let default_inner = 0.25_f32.cos();
        let default_outer = 0.5_f32.cos();
        Self {
            kind: LightKind::Spot {
                position: position.into(),
                direction,
                color: Vec3::ONE,
                intensity: 1.0,
                range: 0.0,
                inner_cone_cos: default_inner,
                outer_cone_cos: default_outer,
            },
            enabled: true,
            shadow_config: None,
        }
    }

    /// Sets the linear RGB light color.
    pub fn color(mut self, color: impl Into<Vec3>) -> Self {
        let c = color.into();
        match &mut self.kind {
            LightKind::Directional { color, .. }
            | LightKind::Point { color, .. }
            | LightKind::Spot { color, .. } => *color = c,
        }
        self
    }

    /// Sets the radiance / luminous intensity (clamped `>= 0.0`; non-finite inputs fall back to `1.0`).
    pub fn intensity(mut self, intensity: f32) -> Self {
        let v = if intensity.is_finite() {
            intensity.max(0.0)
        } else {
            1.0
        };
        match &mut self.kind {
            LightKind::Directional { intensity, .. }
            | LightKind::Point { intensity, .. }
            | LightKind::Spot { intensity, .. } => *intensity = v,
        }
        self
    }

    /// Sets the maximum attenuation distance for `Point` and `Spot` lights (`<= 0.0` means unbounded).
    ///
    /// No-op on `Directional` lights.
    pub fn range(mut self, range: f32) -> Self {
        let v = if range.is_finite() {
            range.max(0.0)
        } else {
            0.0
        };
        match &mut self.kind {
            LightKind::Point { range, .. } | LightKind::Spot { range, .. } => *range = v,
            LightKind::Directional { .. } => {}
        }
        self
    }

    /// Sets the inner and outer half-angles (in radians) for a `Spot` light.
    ///
    /// Clamps `0 <= inner <= outer <= FRAC_PI_2` and stores their cosines. No-op on `Directional`
    /// and `Point` lights.
    pub fn cone(mut self, inner_rad: f32, outer_rad: f32) -> Self {
        if let LightKind::Spot {
            inner_cone_cos,
            outer_cone_cos,
            ..
        } = &mut self.kind
        {
            let max_angle = std::f32::consts::FRAC_PI_2;
            let inner = if inner_rad.is_finite() {
                inner_rad.clamp(0.0, max_angle)
            } else {
                0.0
            };
            let outer = if outer_rad.is_finite() {
                outer_rad.clamp(inner, max_angle)
            } else {
                inner
            };
            *inner_cone_cos = inner.cos();
            *outer_cone_cos = outer.cos();
        }
        self
    }

    /// Enables or disables shadow-map casting on a `Directional` light.
    ///
    /// No-op on `Point` and `Spot` lights.
    pub fn cast_shadow(mut self, enabled: bool) -> Self {
        if let LightKind::Directional { cast_shadow, .. } = &mut self.kind {
            *cast_shadow = enabled;
        }
        self
    }

    /// Attaches a [`DirectionalShadowConfig`] and enables `cast_shadow = true` on a `Directional` light.
    ///
    /// Applied automatically when spawned via `Engine::spawn_light`. No-op on `Point` and `Spot` lights.
    pub fn shadow(mut self, config: DirectionalShadowConfig) -> Self {
        if let LightKind::Directional { cast_shadow, .. } = &mut self.kind {
            *cast_shadow = true;
            self.shadow_config = Some(config.sanitized());
        }
        self
    }

    /// Sets whether this light starts enabled (`true` by default).
    pub fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Consumes the builder and produces a [`LightSpec`].
    pub fn build(self) -> LightSpec {
        LightSpec {
            kind: self.kind,
            enabled: self.enabled,
            shadow_config: self.shadow_config,
        }
    }

    /// Consumes the builder and produces a [`LightRecord`] directly for manual `LightPool::insert`.
    pub fn build_record(self, client_id: u32) -> LightRecord {
        LightRecord {
            client_id,
            enabled: self.enabled,
            kind: self.kind,
        }
    }
}

impl From<LightBuilder> for LightSpec {
    #[inline]
    fn from(builder: LightBuilder) -> Self {
        builder.build()
    }
}

/// GPU-packed directional light entry (`32` bytes, 16-byte WGSL aligned).
///
/// Matches `DirectionalLightGpu` in `common/frame.wgsl`:
/// - `direction_intensity`: offset `0..16`
/// - `color_shadow_idx`:    offset `16..32`
#[repr(C)]
#[derive(Debug, Copy, Clone, Pod, Zeroable)]
pub struct DirectionalLightGpu {
    /// `xyz` = normalized direction TOWARD the light, `w` = non-negative intensity.
    pub direction_intensity: [f32; 4],
    /// `rgb` = linear color, `w` = shadow map index (`0.0` for primary shadow caster, `-1.0` if none).
    pub color_shadow_idx: [f32; 4],
}

/// GPU-packed punctual (point or spot) light entry (`64` bytes, 16-byte WGSL aligned).
///
/// Matches `PunctualLightGpu` in `common/frame.wgsl`:
/// - `position_range`:  offset `0..16`
/// - `color_intensity`: offset `16..32`
/// - `direction_type`:  offset `32..48`
/// - `cone_params`:     offset `48..64`
#[repr(C)]
#[derive(Debug, Copy, Clone, Pod, Zeroable)]
pub struct PunctualLightGpu {
    /// `xyz` = world position, `w` = max attenuation range (`<= 0.0` means infinite).
    pub position_range: [f32; 4],
    /// `rgb` = linear color, `w` = non-negative intensity.
    pub color_intensity: [f32; 4],
    /// `xyz` = normalized spot emission direction, `w` = `0.0` (point) or `1.0` (spot).
    pub direction_type: [f32; 4],
    /// `x = cos(inner)`, `y = cos(outer)`, `z = 1 / max(cos_inner - cos_outer, 1e-4)`, `w = 0.0`.
    pub cone_params: [f32; 4],
}

/// `Group 0`, binding 1 — Multi-light + environment storage buffer (`4272` bytes, 16-byte aligned).
///
/// Exact `#[repr(C)]` byte layout matching `LightUniformBuffer` in `common/frame.wgsl`:
/// - `counts`:           offset `0..16`    (`vec4<u32>`)
/// - `env_params`:       offset `16..32`   (`vec4<f32>`)
/// - `background_color`: offset `32..48`   (`vec4<f32>`)
/// - `dir_lights`:       offset `48..176`  (`[DirectionalLightGpu; 4]`, 128 bytes)
/// - `punctual_lights`:  offset `176..4272` (`[PunctualLightGpu; 64]`, 4096 bytes)
#[repr(C)]
#[derive(Debug, Copy, Clone, Pod, Zeroable)]
pub struct LightUniformBufferGpu {
    /// `x = dir_count (<=4)`, `y = punctual_count (<=64)`, `z = has_ibl (0/1)`,
    /// `w = background_mode (0=solid, 1=skybox, 2=transparent)`.
    pub counts: [u32; 4],
    /// `x = env_intensity`, `y = env_rotation_rad`, `z = bg_blur (0..1)`, `w = bg_intensity`.
    pub env_params: [f32; 4],
    /// Background linear RGBA color (used in solid background mode).
    pub background_color: [f32; 4],
    /// Packed active directional lights (`0..counts[0]` valid).
    pub dir_lights: [DirectionalLightGpu; MAX_DIRECTIONAL_LIGHTS],
    /// Packed active point and spot lights (`0..counts[1]` valid).
    pub punctual_lights: [PunctualLightGpu; MAX_PUNCTUAL_LIGHTS],
}

const _: () = {
    assert!(std::mem::size_of::<DirectionalLightGpu>() == 32);
    assert!(std::mem::size_of::<PunctualLightGpu>() == 64);
    assert!(std::mem::size_of::<LightUniformBufferGpu>() == 48 + 4 * 32 + 64 * 64);
};

/// Generational pool of analytical scene lights packed once per frame for GPU shading.
#[derive(Debug, Default)]
pub struct LightPool {
    lights: SlotMap<LightKey, LightRecord>,
    shadow_configs: SecondaryMap<LightKey, DirectionalShadowConfig>,
}

impl LightPool {
    /// Creates an empty light pool.
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a light record and returns its generational `LightKey`.
    pub fn insert(&mut self, record: LightRecord) -> LightKey {
        self.lights.insert(record)
    }

    /// Returns a mutable reference to an existing light record for live parameter updates.
    pub fn get_mut(&mut self, key: LightKey) -> Option<&mut LightRecord> {
        self.lights.get_mut(key)
    }

    /// Assigns directional shadow map parameters to a light key.
    pub fn set_shadow_config(&mut self, key: LightKey, config: DirectionalShadowConfig) {
        if self.lights.contains_key(key) {
            self.shadow_configs.insert(key, config.sanitized());
        }
    }

    /// Returns the shadow configuration for `key`, falling back to `DirectionalShadowConfig::default()`.
    pub fn shadow_config(&self, key: LightKey) -> DirectionalShadowConfig {
        self.shadow_configs
            .get(key)
            .copied()
            .unwrap_or_default()
            .sanitized()
    }

    /// Returns the primary enabled shadow-casting directional light's `(direction_toward_light, config)`,
    /// matching the exact light granted `shadow_idx = 0.0` during [`LightPool::pack_gpu`].
    pub fn primary_shadow_caster(&self) -> Option<(Vec3, DirectionalShadowConfig)> {
        let mut dir_count = 0usize;
        for (key, light) in &self.lights {
            if !light.enabled {
                continue;
            }
            if let LightKind::Directional {
                direction,
                cast_shadow,
                ..
            } = light.kind
            {
                if dir_count < MAX_DIRECTIONAL_LIGHTS {
                    dir_count += 1;
                    if cast_shadow {
                        return Some((direction.normalize_or(Vec3::Y), self.shadow_config(key)));
                    }
                }
            }
        }
        None
    }

    /// Removes a light from the pool, returning `true` if it existed.
    pub fn remove(&mut self, key: LightKey) -> bool {
        self.shadow_configs.remove(key);
        self.lights.remove(key).is_some()
    }

    /// Packs enabled lights and environment metadata into `LightUniformBufferGpu`, clamping counts
    /// deterministically to `MAX_DIRECTIONAL_LIGHTS` (4) and `MAX_PUNCTUAL_LIGHTS` (64) and
    /// logging a warning on overflow.
    ///
    /// For spotlights, clamps `outer_cone_cos <= inner_cone_cos` and guards `inv_delta` with a
    /// `1e-4` floor so equal or accidentally inverted cone angles never produce `inf`/`NaN` in
    /// `pbr.wgsl`.
    pub fn pack_gpu(
        &self,
        has_ibl: bool,
        background_mode: u32,
        background_color: [f32; 4],
        env_intensity: f32,
        env_rotation_rad: f32,
        bg_blur: f32,
        bg_intensity: f32,
    ) -> LightUniformBufferGpu {
        let mut out = LightUniformBufferGpu::zeroed();
        out.env_params = [
            env_intensity.max(0.0),
            env_rotation_rad,
            bg_blur.clamp(0.0, 1.0),
            bg_intensity.max(0.0),
        ];
        out.background_color = background_color;

        let mut dir_count = 0usize;
        let mut punctual_count = 0usize;
        let mut dir_overflow = 0usize;
        let mut punctual_overflow = 0usize;
        let mut shadow_assigned = false;

        for (_, light) in &self.lights {
            if !light.enabled {
                continue;
            }
            match light.kind {
                LightKind::Directional {
                    direction,
                    color,
                    intensity,
                    cast_shadow,
                } => {
                    if dir_count < MAX_DIRECTIONAL_LIGHTS {
                        let toward = direction.normalize_or(Vec3::Y);
                        let shadow_idx = if cast_shadow && !shadow_assigned {
                            shadow_assigned = true;
                            0.0
                        } else {
                            -1.0
                        };
                        out.dir_lights[dir_count] = DirectionalLightGpu {
                            direction_intensity: [toward.x, toward.y, toward.z, intensity.max(0.0)],
                            color_shadow_idx: [color.x, color.y, color.z, shadow_idx],
                        };
                        dir_count += 1;
                    } else {
                        dir_overflow += 1;
                    }
                }
                LightKind::Point {
                    position,
                    color,
                    intensity,
                    range,
                } => {
                    if punctual_count < MAX_PUNCTUAL_LIGHTS {
                        out.punctual_lights[punctual_count] = PunctualLightGpu {
                            position_range: [position.x, position.y, position.z, range.max(0.0)],
                            color_intensity: [color.x, color.y, color.z, intensity.max(0.0)],
                            direction_type: [0.0, -1.0, 0.0, 0.0],
                            cone_params: [0.0; 4],
                        };
                        punctual_count += 1;
                    } else {
                        punctual_overflow += 1;
                    }
                }
                LightKind::Spot {
                    position,
                    direction,
                    color,
                    intensity,
                    range,
                    inner_cone_cos,
                    outer_cone_cos,
                } => {
                    if punctual_count < MAX_PUNCTUAL_LIGHTS {
                        let dir = direction.normalize_or(Vec3::NEG_Y);
                        let inner = inner_cone_cos.clamp(-1.0, 1.0);
                        // Ensure `outer <= inner` (larger outer angle -> smaller cosine) before inverting.
                        let outer = outer_cone_cos.clamp(-1.0, inner);
                        let inv_delta = 1.0 / (inner - outer).max(1e-4);
                        out.punctual_lights[punctual_count] = PunctualLightGpu {
                            position_range: [position.x, position.y, position.z, range.max(0.0)],
                            color_intensity: [color.x, color.y, color.z, intensity.max(0.0)],
                            direction_type: [dir.x, dir.y, dir.z, 1.0],
                            cone_params: [inner, outer, inv_delta, 0.0],
                        };
                        punctual_count += 1;
                    } else {
                        punctual_overflow += 1;
                    }
                }
            }
        }

        if dir_overflow > 0 {
            log::warn!(
                "DirectionalLight limit ({MAX_DIRECTIONAL_LIGHTS}) exceeded by {dir_overflow}; clamping active lights"
            );
        }
        if punctual_overflow > 0 {
            log::warn!(
                "Point/Spot light limit ({MAX_PUNCTUAL_LIGHTS}) exceeded by {punctual_overflow}; clamping active lights"
            );
        }

        out.counts = [
            dir_count as u32,
            punctual_count as u32,
            u32::from(has_ibl),
            background_mode,
        ];
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn light_pool_clamps_overflow_deterministically() {
        let mut pool = LightPool::new();
        for i in 0..7 {
            pool.insert(LightRecord {
                client_id: i,
                enabled: true,
                kind: LightKind::Directional {
                    direction: Vec3::new(0.0, 1.0, 0.0),
                    color: Vec3::ONE,
                    intensity: 2.0,
                    cast_shadow: false,
                },
            });
        }
        for i in 0..70 {
            pool.insert(LightRecord {
                client_id: 100 + i,
                enabled: true,
                kind: LightKind::Point {
                    position: Vec3::new(i as f32, 1.0, 0.0),
                    color: Vec3::ONE,
                    intensity: 5.0,
                    range: 10.0,
                },
            });
        }

        let gpu = pool.pack_gpu(true, 1, [0.0; 4], 1.0, 0.0, 0.2, 1.0);
        assert_eq!(gpu.counts[0], MAX_DIRECTIONAL_LIGHTS as u32);
        assert_eq!(gpu.counts[1], MAX_PUNCTUAL_LIGHTS as u32);
        assert_eq!(gpu.counts[2], 1);
    }

    #[test]
    fn spot_light_cone_params_guard_equal_angles() {
        let mut pool = LightPool::new();
        pool.insert(LightRecord {
            client_id: 1,
            enabled: true,
            kind: LightKind::Spot {
                position: Vec3::Y,
                direction: Vec3::NEG_Y,
                color: Vec3::ONE,
                intensity: 10.0,
                range: 20.0,
                inner_cone_cos: 0.8,
                outer_cone_cos: 0.9, // intentionally swapped; should clamp cleanly
            },
        });
        let gpu = pool.pack_gpu(false, 0, [0.0; 4], 1.0, 0.0, 0.0, 1.0);
        assert_eq!(gpu.counts[1], 1);
        assert!(gpu.punctual_lights[0].cone_params[2].is_finite());
        assert_eq!(gpu.punctual_lights[0].direction_type[3], 1.0);
    }

    #[test]
    fn light_builder_directional_normalizes_toward_light_and_applies_shadow() {
        let cfg = DirectionalShadowConfig {
            map_size: 1024,
            ..DirectionalShadowConfig::default()
        };
        let spec = LightBuilder::directional([3.0, 4.0, 0.0])
            .color([1.0, 0.9, 0.8])
            .intensity(3.5)
            .range(99.0) // no-op on Directional
            .cone(0.2, 0.5) // no-op on Directional
            .shadow(cfg)
            .build();

        assert!(spec.enabled);
        assert!(spec.shadow_config.is_some());
        assert_eq!(spec.shadow_config.unwrap().map_size, 1024);
        match spec.kind {
            LightKind::Directional {
                direction,
                color,
                intensity,
                cast_shadow,
            } => {
                assert!((direction - Vec3::new(0.6, 0.8, 0.0)).length() < 1e-5);
                assert_eq!(color, Vec3::new(1.0, 0.9, 0.8));
                assert_eq!(intensity, 3.5);
                assert!(cast_shadow);
            }
            other => panic!("expected directional light, got {other:?}"),
        }

        // Zero and non-finite directions fall back to +Y.
        let fallback_zero = LightBuilder::directional(Vec3::ZERO).build();
        let fallback_nan = LightBuilder::directional(Vec3::new(f32::NAN, 1.0, 0.0)).build();
        for s in [fallback_zero, fallback_nan] {
            match s.kind {
                LightKind::Directional { direction, .. } => assert_eq!(direction, Vec3::Y),
                other => panic!("expected directional light, got {other:?}"),
            }
        }
    }

    #[test]
    fn light_builder_point_and_spot_semantics() {
        let point = LightBuilder::point([1.0, 2.0, 3.0])
            .color([0.5, 0.6, 0.7])
            .intensity(-2.0) // clamped to 0.0
            .range(15.0)
            .cast_shadow(true) // no-op on Point
            .shadow(DirectionalShadowConfig::default()) // no-op on Point
            .enabled(false)
            .build();

        assert!(!point.enabled);
        assert!(point.shadow_config.is_none());
        match point.kind {
            LightKind::Point {
                position,
                color,
                intensity,
                range,
            } => {
                assert_eq!(position, Vec3::new(1.0, 2.0, 3.0));
                assert_eq!(color, Vec3::new(0.5, 0.6, 0.7));
                assert_eq!(intensity, 0.0);
                assert_eq!(range, 15.0);
            }
            other => panic!("expected point light, got {other:?}"),
        }

        // Spot emission direction fallback (-Y) and cone clamping (inner <= outer <= PI/2).
        let spot = LightBuilder::spot([0.0, 5.0, 0.0], Vec3::ZERO)
            .range(25.0)
            .cone(0.8, 0.3) // outer < inner => outer clamped to inner
            .cast_shadow(true) // no-op on Spot
            .build_record(42);

        assert_eq!(spot.client_id, 42);
        assert!(spot.enabled);
        match spot.kind {
            LightKind::Spot {
                position,
                direction,
                range,
                inner_cone_cos,
                outer_cone_cos,
                ..
            } => {
                assert_eq!(position, Vec3::new(0.0, 5.0, 0.0));
                assert_eq!(direction, Vec3::NEG_Y);
                assert_eq!(range, 25.0);
                let expected_cos = 0.8_f32.cos();
                assert!((inner_cone_cos - expected_cos).abs() < 1e-5);
                assert!((outer_cone_cos - expected_cos).abs() < 1e-5);
            }
            other => panic!("expected spot light, got {other:?}"),
        }
    }
}
