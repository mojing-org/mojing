//! Explicit offscreen render targets ([`OffscreenTarget`]) and multi-viewport / scissor primitives
//! ([`ViewportRect`], [`ViewportTransients`]).

use crate::error::{MojingError, MojingResult};
use crate::renderer::Engine;
use crate::renderer::graph::RenderTargets;

/// Physical-pixel viewport and scissor rectangle for multi-viewport rendering.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct ViewportRect {
    /// Left edge in physical pixels from the surface origin.
    pub x: u32,
    /// Top edge in physical pixels from the surface origin.
    pub y: u32,
    /// Width in physical pixels (must be `> 0`).
    pub width: u32,
    /// Height in physical pixels (must be `> 0`).
    pub height: u32,
}

impl ViewportRect {
    /// Creates a validated [`ViewportRect`], rejecting zero width or height with
    /// [`MojingError::OutOfBounds`].
    pub fn new(x: u32, y: u32, width: u32, height: u32) -> MojingResult<Self> {
        Self {
            x,
            y,
            width,
            height,
        }
        .validate()
    }

    /// Validates that both `width` and `height` are strictly greater than zero.
    pub fn validate(self) -> MojingResult<Self> {
        if self.width == 0 || self.height == 0 {
            return Err(MojingError::OutOfBounds(format!(
                "ViewportRect dimensions must be non-zero, got {}x{}",
                self.width, self.height
            )));
        }
        Ok(self)
    }

    /// Clamps this rectangle strictly inside `[0, surface_w) × [0, surface_h)`.
    ///
    /// Returns `None` if the rectangle has zero dimensions, starts outside the surface, or
    /// produces an empty intersection after clamping.
    pub fn clamped(self, surface_w: u32, surface_h: u32) -> Option<ViewportRect> {
        if self.width == 0 || self.height == 0 || self.x >= surface_w || self.y >= surface_h {
            return None;
        }
        let width = self.width.min(surface_w - self.x);
        let height = self.height.min(surface_h - self.y);
        if width == 0 || height == 0 {
            None
        } else {
            Some(ViewportRect {
                x: self.x,
                y: self.y,
                width,
                height,
            })
        }
    }
}

/// Opaque per-viewport transient attachment cache (`HDR` / `MSAA` / `Depth` / `Bloom`) for
/// [`Engine::render_to_view_with_viewport`].
#[derive(Default)]
pub struct ViewportTransients {
    pub(crate) transient_targets: Option<RenderTargets>,
}

impl ViewportTransients {
    /// Creates an empty transient attachment cache (allocated lazily on first render).
    pub fn new() -> Self {
        Self::default()
    }

    /// Releases any currently allocated transient GPU attachments.
    pub fn clear(&mut self) {
        self.transient_targets = None;
    }
}

/// Explicit offscreen render target owning its color texture, view, reallocation generation
/// counter, and lazy per-target render-graph transient attachments.
pub struct OffscreenTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    generation: u64,
    pub(crate) transient_targets: Option<RenderTargets>,
}

impl OffscreenTarget {
    /// Allocates the underlying 2D color attachment texture (`RENDER_ATTACHMENT | TEXTURE_BINDING | COPY_SRC`).
    fn create_color_texture(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        format: wgpu::TextureFormat,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mojing.offscreen_target_color"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        (texture, view)
    }

    /// Allocates a new [`OffscreenTarget`] inheriting `engine.color_format()`.
    ///
    /// Returns [`MojingError::OutOfBounds`] if `width == 0` or `height == 0`.
    pub fn new(engine: &Engine, width: u32, height: u32) -> MojingResult<Self> {
        if width == 0 || height == 0 {
            return Err(MojingError::OutOfBounds(format!(
                "OffscreenTarget dimensions must be non-zero, got {width}x{height}"
            )));
        }
        let format = engine.color_format();
        let (texture, view) = Self::create_color_texture(engine.device(), width, height, format);
        Ok(Self {
            texture,
            view,
            width,
            height,
            format,
            generation: 1,
            transient_targets: None,
        })
    }

    /// Resizes the offscreen target to `(width, height)`.
    ///
    /// - Returns `Ok(false)` without reallocating or bumping [`Self::generation`] when dimensions
    ///   are unchanged.
    /// - Returns [`MojingError::OutOfBounds`] when `width == 0` or `height == 0`.
    /// - Otherwise reallocates the color texture/view, drops stale transient attachments for lazy
    ///   recreation on next render, increments [`Self::generation`], and returns `Ok(true)`.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) -> MojingResult<bool> {
        if width == 0 || height == 0 {
            return Err(MojingError::OutOfBounds(format!(
                "OffscreenTarget resize dimensions must be non-zero, got {width}x{height}"
            )));
        }
        if self.width == width && self.height == height {
            return Ok(false);
        }
        let (texture, view) = Self::create_color_texture(device, width, height, self.format);
        self.texture = texture;
        self.view = view;
        self.width = width;
        self.height = height;
        self.transient_targets = None;
        self.generation = self.generation.wrapping_add(1);
        Ok(true)
    }

    /// Returns a reference to the underlying `wgpu::Texture`.
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    /// Returns a reference to the default 2D `wgpu::TextureView`.
    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Returns the target width in physical pixels.
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Returns the target height in physical pixels.
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Returns `(width, height)` in physical pixels.
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Returns the color attachment `wgpu::TextureFormat` inherited from [`Engine`].
    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    /// Returns the monotonic reallocation counter (starts at `1`, increments on every actual resize).
    pub fn generation(&self) -> u64 {
        self.generation
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viewport_rect_clamped_clips_to_surface_and_returns_none_when_empty() {
        // Fully inside surface -> unchanged.
        let r = ViewportRect {
            x: 16,
            y: 32,
            width: 100,
            height: 80,
        };
        assert_eq!(r.clamped(256, 256), Some(r));

        // Partially overhanging right/bottom edges -> clipped cleanly.
        let partial = ViewportRect {
            x: 200,
            y: 180,
            width: 100,
            height: 120,
        };
        assert_eq!(
            partial.clamped(256, 256),
            Some(ViewportRect {
                x: 200,
                y: 180,
                width: 56,
                height: 76,
            })
        );

        // Origin at or beyond surface boundary -> None.
        let outside_x = ViewportRect {
            x: 256,
            y: 0,
            width: 64,
            height: 64,
        };
        assert_eq!(outside_x.clamped(256, 256), None);

        let outside_y = ViewportRect {
            x: 0,
            y: 300,
            width: 64,
            height: 64,
        };
        assert_eq!(outside_y.clamped(256, 256), None);

        // Zero-sized surface or zero-sized viewport -> None.
        assert_eq!(r.clamped(0, 256), None);
        assert_eq!(r.clamped(256, 0), None);
        assert_eq!(
            ViewportRect {
                x: 0,
                y: 0,
                width: 0,
                height: 64,
            }
            .clamped(256, 256),
            None
        );
        assert_eq!(
            ViewportRect {
                x: 0,
                y: 0,
                width: 64,
                height: 0,
            }
            .clamped(256, 256),
            None
        );
    }

    #[test]
    fn viewport_rect_rejects_zero_dimensions() {
        let err_w = ViewportRect::new(0, 0, 0, 128).unwrap_err();
        assert!(matches!(err_w, MojingError::OutOfBounds(_)));
        assert_eq!(err_w.code(), "OUT_OF_BOUNDS");

        let err_h = ViewportRect::new(10, 20, 128, 0).unwrap_err();
        assert!(matches!(err_h, MojingError::OutOfBounds(_)));
        assert_eq!(err_h.code(), "OUT_OF_BOUNDS");

        let err_both = ViewportRect {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        }
        .validate()
        .unwrap_err();
        assert!(matches!(err_both, MojingError::OutOfBounds(_)));
        assert_eq!(err_both.code(), "OUT_OF_BOUNDS");

        let ok = ViewportRect::new(4, 8, 64, 32).unwrap();
        assert_eq!(
            ok,
            ViewportRect {
                x: 4,
                y: 8,
                width: 64,
                height: 32,
            }
        );
    }
}
