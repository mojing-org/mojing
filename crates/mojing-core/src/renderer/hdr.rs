//! Radiance `.hdr` (RGBE) image decoding, IEEE 754 `binary16` conversion, and procedural HDR
//! studio environment synthesis.
//!
//! Decoded and synthesized images are packed directly as `Rgba16Float` (`4 × u16` per pixel)
//! ready for upload via `wgpu::Queue::write_texture` into the Compute Shader IBL pipeline
//! ([`crate::renderer::ibl::IblGenerator`]). Keeping this decoder zero-dependency minimizes
//! WASM binary size while supporting both legacy uncompressed RGBE and standard adaptive
//! per-channel RLE scanlines.

use std::f32::consts::{PI, TAU};

use crate::error::{MojingError, MojingResult};

/// Decoded linear HDR image stored as tightly packed `Rgba16Float` (IEEE 754 `binary16` `u16` bits).
///
/// Each pixel occupies 8 bytes (`4 × u16`), matching `wgpu::TextureFormat::Rgba16Float` so the
/// slice can be uploaded directly without per-pixel repacking.
#[derive(Debug, Clone)]
pub struct HdrImageF16 {
    /// Image width in texels.
    pub width: u32,
    /// Image height in texels.
    pub height: u32,
    /// Tightly packed linear half-float texels: 4 `u16` values per pixel (`R, G, B, A`).
    pub rgba_f16: Vec<u16>,
}

/// Converts a single `f32` to IEEE 754 `binary16` (`u16` bit pattern).
///
/// Sanitizes `NaN` to `0.0` and clamps finite/infinite inputs to `[-65504.0, 65504.0]` (the
/// maximum representable finite half-float) so bright HDR light sources never inject `Inf`/`NaN`
/// fireflies into downstream GPU IBL irradiance or GGX specular convolutions.
#[inline]
pub fn f32_to_f16_bits(val: f32) -> u16 {
    let clamped = if val.is_nan() {
        0.0
    } else {
        val.clamp(-65504.0, 65504.0)
    };
    let bits = clamped.to_bits();
    // Extract binary32 fields: 1 sign bit, 8-bit biased exponent (bias 127), 23-bit significand.
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x007f_ffff;

    // Zero or binary32 subnormal flushes cleanly to signed zero in binary16.
    if exp == 0 {
        return sign;
    }
    // Re-bias exponent from binary32 (127) to binary16 (15).
    let half_exp = exp - 127 + 15;
    if half_exp >= 31 {
        // Exponent 31 is reserved for Inf/NaN in binary16; clamp to max finite (0x7bff = 65504.0).
        return sign | 0x7bff; // max finite f16
    }
    if half_exp <= 0 {
        if half_exp < -10 {
            // Too small even for binary16 subnormals (2^-24); underflow to signed zero.
            return sign;
        }
        // Restore implicit leading 1 bit and shift right into the 10-bit subnormal mantissa.
        let shifted = (mant | 0x0080_0000) >> (14 - half_exp);
        return sign | (shifted as u16);
    }
    // Normal binary16 value: pack sign (bit 15), 5-bit exponent (bits 14..10), top 10 mantissa bits.
    sign | ((half_exp as u16) << 10) | ((mant >> 13) as u16)
}

/// Decodes a single Radiance 32-bit RGBE pixel (shared 8-bit exponent) into linear RGB floats.
///
/// Follows Greg Ward's Radiance convention: exponent `0` represents exact black; otherwise each
/// mantissa byte is centered at `+0.5` and scaled by `2^(e - 128 - 8)`.
#[inline]
fn rgbe_to_linear_rgb(r: u8, g: u8, b: u8, e: u8) -> [f32; 3] {
    if e == 0 {
        [0.0, 0.0, 0.0]
    } else {
        let scale = 2.0f32.powi((e as i32) - 128 - 8);
        [
            (r as f32 + 0.5) * scale,
            (g as f32 + 0.5) * scale,
            (b as f32 + 0.5) * scale,
        ]
    }
}

/// Zero-dependency Radiance `.hdr` (RGBE) decoder supporting both flat and adaptive RLE scanlines.
///
/// # Format Support
/// - Magic header: `#?RADIANCE` or `#?RGBE`, followed by arbitrary `KEY=VALUE` metadata lines
///   terminated by a blank line.
/// - Resolution line: standard top-to-bottom, left-to-right orientation (`-Y <height> +X <width>`),
///   bounded to `1..=16_384` per axis to guard against malicious allocations.
/// - Scanline encoding: automatically detects per-scanline "new-style" adaptive RLE
///   (`0x02, 0x02, width_hi, width_lo` followed by four separate R, G, B, E channel streams) and
///   falls back to uncompressed 4-byte-per-pixel flat RGBE when the marker is absent.
///
/// # Errors
/// Returns [`MojingError::AssetDecodeError`] on missing magic headers, unsupported orientation
/// strings, out-of-bounds dimensions, truncated buffers, or corrupt RLE run lengths.
pub fn decode_radiance_hdr(bytes: &[u8]) -> MojingResult<HdrImageF16> {
    if !bytes.starts_with(b"#?RADIANCE") && !bytes.starts_with(b"#?RGBE") {
        return Err(MojingError::AssetDecodeError(
            "Missing #?RADIANCE or #?RGBE header".into(),
        ));
    }

    // Scan ASCII header lines (handling both LF and CRLF) until an empty line precedes resolution.
    let mut pos = 0usize;
    let mut found_empty = false;
    while pos < bytes.len() {
        let line_start = pos;
        while pos < bytes.len() && bytes[pos] != b'\n' {
            pos += 1;
        }
        let line_end = if pos > line_start && bytes[pos - 1] == b'\r' {
            pos - 1
        } else {
            pos
        };
        if pos < bytes.len() {
            pos += 1; // skip '\n'
        }
        if line_end == line_start {
            found_empty = true;
            break;
        }
    }
    if !found_empty || pos >= bytes.len() {
        return Err(MojingError::AssetDecodeError(
            "Truncated HDR header (missing resolution line)".into(),
        ));
    }

    let res_start = pos;
    while pos < bytes.len() && bytes[pos] != b'\n' {
        pos += 1;
    }
    let res_line = std::str::from_utf8(&bytes[res_start..pos])
        .map_err(|_| MojingError::AssetDecodeError("Non-UTF8 HDR resolution line".into()))?
        .trim();
    if pos < bytes.len() {
        pos += 1;
    }

    // Standard format: "-Y <height> +X <width>"
    let tokens: Vec<&str> = res_line.split_whitespace().collect();
    if tokens.len() != 4 || tokens[0] != "-Y" || tokens[2] != "+X" {
        return Err(MojingError::AssetDecodeError(format!(
            "Unsupported HDR resolution header: '{res_line}'"
        )));
    }
    let height: u32 = tokens[1]
        .parse()
        .map_err(|_| MojingError::AssetDecodeError("Invalid HDR height".into()))?;
    let width: u32 = tokens[3]
        .parse()
        .map_err(|_| MojingError::AssetDecodeError("Invalid HDR width".into()))?;
    if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
        return Err(MojingError::AssetDecodeError(format!(
            "Invalid HDR dimensions {width}x{height}"
        )));
    }

    let w = width as usize;
    let h = height as usize;
    let mut rgba_f16 = Vec::with_capacity(w * h * 4);
    let mut scanline = vec![[0u8; 4]; w];
    let one_f16 = f32_to_f16_bits(1.0);

    for _y in 0..h {
        if pos + 4 > bytes.len() {
            return Err(MojingError::AssetDecodeError(
                "Truncated HDR scanline".into(),
            ));
        }
        let b0 = bytes[pos];
        let b1 = bytes[pos + 1];
        let b2 = bytes[pos + 2];
        let b3 = bytes[pos + 3];

        // Radiance "new-style" adaptive RLE header:
        // - Scanline width must be in [8, 32767] (0x7fff).
        // - First two bytes are literally [2, 2] (impossible as an old-style RLE marker with valid width).
        // - High bit of b2 is clear, and big-endian (b2 << 8) | b3 equals scanline width `w`.
        let is_new_rle = w >= 8
            && w <= 0x7fff
            && b0 == 2
            && b1 == 2
            && (b2 & 0x80) == 0
            && (((b2 as usize) << 8) | (b3 as usize)) == w;

        if is_new_rle {
            pos += 4;
            // New-style RLE stores the 4 RGBE components planarly (all R, then G, B, E) to
            // maximize run lengths—especially in the shared exponent channel.
            for ch in 0..4 {
                let mut x = 0usize;
                while x < w {
                    if pos >= bytes.len() {
                        return Err(MojingError::AssetDecodeError(
                            "Truncated HDR RLE data".into(),
                        ));
                    }
                    let count = bytes[pos] as usize;
                    pos += 1;
                    if count > 128 {
                        // Repeated-value run: repeat next single byte (count - 128) times.
                        let run = count - 128;
                        if pos >= bytes.len() || x + run > w {
                            return Err(MojingError::AssetDecodeError(
                                "Corrupt HDR RLE run length".into(),
                            ));
                        }
                        let val = bytes[pos];
                        pos += 1;
                        for k in 0..run {
                            scanline[x + k][ch] = val;
                        }
                        x += run;
                    } else {
                        // Literal run: copy `count` verbatim bytes (count == 0 is invalid).
                        if count == 0 || pos + count > bytes.len() || x + count > w {
                            return Err(MojingError::AssetDecodeError(
                                "Corrupt HDR RLE literal run".into(),
                            ));
                        }
                        for k in 0..count {
                            scanline[x + k][ch] = bytes[pos + k];
                        }
                        pos += count;
                        x += count;
                    }
                }
            }
        } else {
            // Flat uncompressed RGBE scanline: interleaved [R, G, B, E] per pixel.
            let needed = w * 4;
            if pos + needed > bytes.len() {
                return Err(MojingError::AssetDecodeError(
                    "Truncated flat HDR scanline".into(),
                ));
            }
            for x in 0..w {
                let off = pos + x * 4;
                scanline[x] = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
            }
            pos += needed;
        }

        // Convert decoded RGBE scanline to linear Rgba16Float with opaque alpha = 1.0.
        for px in &scanline {
            let rgb = rgbe_to_linear_rgb(px[0], px[1], px[2], px[3]);
            rgba_f16.push(f32_to_f16_bits(rgb[0]));
            rgba_f16.push(f32_to_f16_bits(rgb[1]));
            rgba_f16.push(f32_to_f16_bits(rgb[2]));
            rgba_f16.push(one_f16);
        }
    }

    Ok(HdrImageF16 {
        width,
        height,
        rgba_f16,
    })
}

/// Synthesizes a high-dynamic-range studio softbox environment equirectangular image (overhead key,
/// warm rim softbox, cool fill, and soft horizon gradient).
///
/// Used as the engine's built-in default IBL environment and in deterministic Golden Image tests so
/// PBR specular/diffuse reflections look physically plausible without external `.hdr` assets.
pub fn generate_procedural_studio_hdr(width: u32, height: u32) -> HdrImageF16 {
    let w = width.max(16) as usize;
    let h = height.max(8) as usize;
    let mut rgba_f16 = Vec::with_capacity(w * h * 4);
    let one_f16 = f32_to_f16_bits(1.0);

    let key_dir = glam::Vec3::new(0.55, 0.72, 0.42).normalize();
    let rim_dir = glam::Vec3::new(-0.75, 0.35, -0.55).normalize();
    let fill_dir = glam::Vec3::new(-0.35, 0.25, 0.90).normalize();

    for y in 0..h {
        // Polar angle theta in [0, PI] from +Y zenith (top row) to -Y nadir (bottom row).
        let v = (y as f32 + 0.5) / h as f32;
        let theta = v * PI;
        let sin_t = theta.sin();
        let cos_t = theta.cos();

        for x in 0..w {
            // Azimuth angle phi in [-PI, PI] across the horizontal equirectangular span.
            let u = (x as f32 + 0.5) / w as f32;
            let phi = (u - 0.5) * TAU;
            let dir = glam::Vec3::new(sin_t * phi.cos(), cos_t, sin_t * phi.sin());

            // Base sky / floor studio gradient
            let up_t = (dir.y * 0.5 + 0.5).clamp(0.0, 1.0);
            let mut rgb = glam::Vec3::new(0.08, 0.09, 0.12)
                .lerp(glam::Vec3::new(0.28, 0.34, 0.46), up_t.powf(1.3));

            // Bright HDR overhead softbox (peak radiance ~6.5)
            let key = dir.dot(key_dir).max(0.0).powf(24.0);
            rgb += glam::Vec3::new(6.5, 6.2, 5.8) * key;

            // Warm rim softbox (peak radiance ~3.8)
            let rim = dir.dot(rim_dir).max(0.0).powf(18.0);
            rgb += glam::Vec3::new(3.8, 2.4, 1.4) * rim;

            // Cool fill reflection panel (peak radiance ~2.0)
            let fill = dir.dot(fill_dir).max(0.0).powf(12.0);
            rgb += glam::Vec3::new(1.1, 1.6, 2.4) * fill;

            rgba_f16.push(f32_to_f16_bits(rgb.x));
            rgba_f16.push(f32_to_f16_bits(rgb.y));
            rgba_f16.push(f32_to_f16_bits(rgb.z));
            rgba_f16.push(one_f16);
        }
    }

    HdrImageF16 {
        width: w as u32,
        height: h as u32,
        rgba_f16,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_flat_radiance_hdr_succeeds() {
        let mut raw = b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y 2 +X 2\n".to_vec();
        // 4 pixels of (128, 128, 128, 129) -> ~1.0 linear
        for _ in 0..4 {
            raw.extend_from_slice(&[128, 128, 128, 129]);
        }
        let img = decode_radiance_hdr(&raw).unwrap();
        assert_eq!((img.width, img.height), (2, 2));
        assert_eq!(img.rgba_f16.len(), 16);
    }

    #[test]
    fn decode_rle_radiance_hdr_succeeds() {
        let mut raw = b"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 8\n".to_vec();
        // New RLE scanline header: 2, 2, hi(8)=0, lo(8)=8
        raw.extend_from_slice(&[2, 2, 0, 8]);
        // 4 channels each encoded as a run of 8 identical bytes (128 + 8 = 136)
        raw.extend_from_slice(&[136, 128, 136, 64, 136, 32, 136, 129]);
        let img = decode_radiance_hdr(&raw).unwrap();
        assert_eq!((img.width, img.height), (8, 1));
        assert_eq!(img.rgba_f16.len(), 32);
    }

    #[test]
    fn malformed_hdr_returns_asset_decode_error() {
        let err = decode_radiance_hdr(b"not an hdr file").unwrap_err();
        assert_eq!(err.code(), "ASSET_DECODE_ERROR");
    }
}
