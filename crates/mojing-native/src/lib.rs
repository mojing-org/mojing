//! Native headless `wgpu` rendering harness and Golden Image visual regression utilities.
//!
//! Enables deterministic offscreen rendering of [`mojing_core::Engine`] scenes on native GPU
//! backends (Metal, Vulkan, DX12) without opening a window or display server. Integration tests in
//! `crates/mojing-native/tests/` render directly into an offscreen `Rgba8UnormSrgb` texture, read
//! back tightly packed `RGBA8` pixels, and verify pixel-level parity against committed PNG
//! baselines under `crates/mojing-native/tests/golden/`.
//!
//! Set `UPDATE_GOLDEN=1` (or `UPDATE_GOLDEN=true`) when intentionally updating visual baselines.

use std::path::{Path, PathBuf};

use mojing_core::error::{MojingError, MojingResult};
use mojing_core::resource::CameraKey;
use mojing_core::Engine;
use image::{ImageBuffer, Rgba};

/// Tolerance thresholds for Native Headless Golden Image visual regression tests.
///
/// Accounts for minor cross-driver floating-point and sRGB rounding differences across Metal,
/// Vulkan, and DX12 without masking real shading, sorting, or culling regressions.
#[derive(Debug, Copy, Clone)]
pub struct GoldenTestConfig {
    /// Maximum allowed per-channel absolute difference `[0..255]` before a pixel counts as mismatched.
    pub max_channel_diff: u8,
    /// Maximum fraction of mismatched pixels allowed `[0.0..1.0]`.
    pub max_mismatched_ratio: f64,
}

impl Default for GoldenTestConfig {
    fn default() -> Self {
        Self {
            max_channel_diff: 2,
            max_mismatched_ratio: 0.001,
        }
    }
}

/// Offscreen headless `wgpu` renderer for deterministic Native Golden Image testing on Metal/Vulkan/DX12.
///
/// Wraps [`mojing_core::Engine`] with a dedicated `RENDER_ATTACHMENT | COPY_SRC` color texture and
/// synchronous staging readback so integration tests can inspect rendered pixels directly on CPU.
pub struct HeadlessRenderer {
    /// Underlying core rendering engine (scene graph, geometries, materials, instanced pools).
    pub engine: Engine,
    /// Offscreen `Rgba8UnormSrgb` color target (`RENDER_ATTACHMENT | COPY_SRC`).
    color_texture: wgpu::Texture,
    /// Default 2D view of [`Self::color_texture`] passed into [`Engine::render_to_view`].
    color_view: wgpu::TextureView,
    /// Offscreen render target width in pixels.
    width: u32,
    /// Offscreen render target height in pixels.
    height: u32,
}

impl HeadlessRenderer {
    /// Offscreen color target format (`Rgba8UnormSrgb`), providing hardware linear-to-sRGB encoding
    /// and matching PNG RGBA byte order directly on readback.
    pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

    /// Initializes a headless `wgpu` adapter/device (without a display handle), allocates the
    /// offscreen color texture, and constructs [`Engine`].
    ///
    /// # Errors
    /// Returns [`MojingError::AdapterNotFound`] if no compatible GPU adapter is available, or
    /// [`MojingError::DeviceLost`] if logical device creation fails.
    pub fn new(width: u32, height: u32) -> MojingResult<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .map_err(|e| MojingError::AdapterNotFound(e.to_string()))?;

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("mojing.headless_device"),
            ..Default::default()
        }))
        .map_err(|e| MojingError::DeviceLost(e.to_string()))?;

        let color_texture = Self::create_color_texture(&device, width, height);
        let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let engine = Engine::new(device, queue, Self::FORMAT, width, height);

        Ok(Self {
            engine,
            color_texture,
            color_view,
            width,
            height,
        })
    }

    /// Allocates the offscreen `Rgba8UnormSrgb` render target texture.
    fn create_color_texture(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mojing.headless_color"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            texture_binding_view_dimension: None,
            format: Self::FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// Resizes both the offscreen color texture and the internal [`Engine`] transient targets.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
        self.engine.resize(width, height);
        if width > 0 && height > 0 {
            self.color_texture = Self::create_color_texture(self.engine.device(), width, height);
            self.color_view = self
                .color_texture
                .create_view(&wgpu::TextureViewDescriptor::default());
        }
    }

    /// Renders a frame into the offscreen color texture without reading pixels back to CPU.
    ///
    /// Useful for warming up multi-frame async pipelines or testing edge cases like `0×0` resize
    /// guards where no pixel readback is required.
    pub fn render_only(&mut self, camera_key: CameraKey, time_sec: f32) -> MojingResult<()> {
        self.engine
            .render_to_view(&self.color_view, camera_key, time_sec)
    }

    /// Renders a frame from `camera_key` and synchronously reads back tightly packed `RGBA8` pixels.
    ///
    /// Handles WebGPU's `wgpu::COPY_BYTES_PER_ROW_ALIGNMENT` (256-byte row alignment) requirement
    /// by allocating a padded `COPY_DST | MAP_READ` staging buffer, waiting synchronously via
    /// `device.poll(wgpu::PollType::wait_indefinitely())`, and stripping per-row padding into a
    /// contiguous `width × height × 4` byte vector.
    pub fn render_to_rgba8(&mut self, camera_key: CameraKey, time_sec: f32) -> MojingResult<Vec<u8>> {
        self.engine
            .render_to_view(&self.color_view, camera_key, time_sec)?;

        // `copy_texture_to_buffer` requires `bytes_per_row` to be a multiple of 256 bytes.
        let bytes_per_pixel = 4u32;
        let unpadded_bytes_per_row = self.width * bytes_per_pixel;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(align) * align;
        let buffer_size = (padded_bytes_per_row as u64) * (self.height as u64);

        let staging = self.engine.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("mojing.headless_readback"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder =
            self.engine
                .device()
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("mojing.headless_copy"),
                });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.color_texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
        self.engine.queue().submit(std::iter::once(encoder.finish()));

        // Headless test harness blocks until the GPU copy completes and the staging slice maps.
        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.engine.device().poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| MojingError::DeviceLost(e.to_string()))?
            .map_err(|e| MojingError::DeviceLost(e.to_string()))?;

        // Strip 256-byte alignment padding from each scanline to yield tightly packed RGBA8 pixels.
        let mapped = slice
            .get_mapped_range()
            .map_err(|e| MojingError::DeviceLost(e.to_string()))?;
        let mut out = Vec::with_capacity((unpadded_bytes_per_row * self.height) as usize);
        for row in 0..self.height as usize {
            let start = row * padded_bytes_per_row as usize;
            let end = start + unpadded_bytes_per_row as usize;
            out.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        staging.unmap();
        Ok(out)
    }
}

/// Encodes a tightly packed `RGBA8` buffer (`width * height * 4` bytes) to a PNG file at `path`,
/// creating parent directories as needed.
pub fn save_rgba_png(path: &Path, width: u32, height: u32, rgba: &[u8]) {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("failed to create PNG parent directory");
    }
    let img: ImageBuffer<Rgba<u8>, _> =
        ImageBuffer::from_raw(width, height, rgba.to_vec()).expect("invalid RGBA buffer length");
    img.save(path).expect("failed to write PNG file");
}

/// Compares rendered RGBA pixels against `crates/mojing-native/tests/golden/<name>.png`.
///
/// If the baseline file does not exist yet or `UPDATE_GOLDEN=1` (`true`) is set in the
/// environment, writes `actual_rgba` as the new baseline PNG and returns immediately.
///
/// On failure (when the fraction of pixels exceeding `config.max_channel_diff` exceeds
/// `config.max_mismatched_ratio`), saves `<name>.actual.png` and `<name>.diff.png` (mismatched
/// pixels highlighted in bright magenta over a dimmed backdrop) into `<workspace>/golden-diffs/`
/// before panicking with diagnostic statistics.
pub fn assert_golden_image(
    name: &str,
    width: u32,
    height: u32,
    actual_rgba: &[u8],
    config: GoldenTestConfig,
) {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let golden_path = manifest_dir.join("tests/golden").join(format!("{name}.png"));
    let update = std::env::var("UPDATE_GOLDEN").is_ok_and(|v| v == "1" || v == "true");

    if update || !golden_path.exists() {
        save_rgba_png(&golden_path, width, height, actual_rgba);
        return;
    }

    let expected_img = image::open(&golden_path)
        .expect("failed to open golden baseline PNG")
        .to_rgba8();
    assert_eq!(
        (expected_img.width(), expected_img.height()),
        (width, height),
        "Golden image dimensions mismatch for {name}"
    );
    let expected = expected_img.as_raw();

    let total_pixels = (width * height) as usize;
    let mut mismatched = 0usize;
    let mut max_seen_diff = 0u8;
    let mut diff_rgba = vec![0u8; total_pixels * 4];

    for i in 0..total_pixels {
        let base = i * 4;
        let dr = actual_rgba[base].abs_diff(expected[base]);
        let dg = actual_rgba[base + 1].abs_diff(expected[base + 1]);
        let db = actual_rgba[base + 2].abs_diff(expected[base + 2]);
        let da = actual_rgba[base + 3].abs_diff(expected[base + 3]);
        let max_d = dr.max(dg).max(db).max(da);
        max_seen_diff = max_seen_diff.max(max_d);

        if max_d > config.max_channel_diff {
            mismatched += 1;
            // Highlight mismatched pixels in high-contrast magenta for rapid visual triage.
            diff_rgba[base] = 255;
            diff_rgba[base + 1] = 0;
            diff_rgba[base + 2] = 128;
            diff_rgba[base + 3] = 255;
        } else {
            // Dim matching pixels to 1/3 brightness to preserve spatial context in the diff image.
            diff_rgba[base] = actual_rgba[base] / 3;
            diff_rgba[base + 1] = actual_rgba[base + 1] / 3;
            diff_rgba[base + 2] = actual_rgba[base + 2] / 3;
            diff_rgba[base + 3] = 255;
        }
    }

    let ratio = (mismatched as f64) / (total_pixels as f64);
    if ratio > config.max_mismatched_ratio {
        let diff_dir = manifest_dir.join("../../golden-diffs");
        save_rgba_png(
            &diff_dir.join(format!("{name}.actual.png")),
            width,
            height,
            actual_rgba,
        );
        save_rgba_png(
            &diff_dir.join(format!("{name}.diff.png")),
            width,
            height,
            &diff_rgba,
        );
        panic!(
            "Golden image mismatch for '{name}': {mismatched}/{total_pixels} pixels ({:.4}%) exceeded tolerance {} (max_diff={max_seen_diff}). Inspect golden-diffs/{name}.diff.png",
            ratio * 100.0,
            config.max_channel_diff
        );
    }
}
