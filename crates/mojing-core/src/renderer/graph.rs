//! Declarative internal Render Graph and transient HDR / MSAA / Bloom attachment lifecycle.
//!
//! This module structures per-frame GPU execution as an ordered graph of [`RenderPassNode`]
//! passes with explicit resource declarations ([`GraphResourceId`]) and manages all transient
//! offscreen render targets via [`RenderTargets`].

use std::collections::HashMap;

/// Maximum number of mip levels in the physical Bloom downsample/upsample chain.
pub const MAX_BLOOM_MIPS: usize = 6;

/// Minimum viewport dimension (in physical pixels) required to allocate a Bloom mip chain.
pub const MIN_BLOOM_CANVAS_DIM: u32 = 16;

/// HDR offscreen color attachment pixel format (`Rgba16Float`, filterable & 4x MSAA-capable).
pub const HDR_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Selectable HDR-to-display tone mapping operator applied in `ToneMapCompositePass`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum ToneMappingMode {
    /// Krzysztof Narkowicz ACES Filmic curve (default).
    #[default]
    Aces = 0,
    /// Troy Sobotka AgX curve with natural bright-highlight desaturation.
    Agx = 1,
    /// Linear clamp (`clamp(hdr * exposure, 0, 1)`) without filmic shoulder compression.
    None = 2,
}

impl ToneMappingMode {
    /// Converts a wire-protocol `u32` discriminant (`0 = Aces`, `1 = Agx`, `2 = None`) into
    /// a [`ToneMappingMode`], falling back to [`ToneMappingMode::Aces`] for unknown values.
    pub fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::Aces,
            1 => Self::Agx,
            2 => Self::None,
            _ => Self::Aces,
        }
    }
}

/// Runtime parameters controlling the physical Mipmap Bloom pass (`FR-004`).
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct BloomConfig {
    /// Enables or bypasses the entire Bloom downsample/upsample pass.
    pub enabled: bool,
    /// Linear HDR luminance threshold above which bright pixels contribute to bloom.
    pub threshold: f32,
    /// Soft quadratic knee width around `threshold` to avoid hard cutoffs.
    pub knee: f32,
    /// Additive bloom contribution weight in `ToneMapCompositePass`.
    pub intensity: f32,
    /// Upsample 9-tap tent filter radius in source texels.
    pub radius: f32,
}

impl Default for BloomConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            threshold: 1.0,
            knee: 0.5,
            intensity: 0.35,
            radius: 1.0,
        }
    }
}

/// Global rendering & post-processing configuration synchronized via opcode `0x60 SET_RENDER_CONFIG`.
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct RenderConfig {
    /// MSAA sample count for `MainHdrPass` (`4` default, or `1` for off).
    pub msaa_samples: u32,
    /// Active HDR tone mapping curve.
    pub tone_mapping: ToneMappingMode,
    /// Linear exposure multiplier applied prior to tone mapping.
    pub exposure: f32,
    /// Physical Mipmap Bloom configuration.
    pub bloom: BloomConfig,
}

impl Default for RenderConfig {
    fn default() -> Self {
        Self {
            msaa_samples: 4,
            tone_mapping: ToneMappingMode::Aces,
            exposure: 1.0,
            bloom: BloomConfig::default(),
        }
    }
}

impl RenderConfig {
    /// Returns a sanitized copy with valid MSAA sample count (`1` or `4`) and clamped finite bounds.
    pub fn sanitized(self) -> Self {
        let finite_nonneg = |v: f32, fallback: f32| {
            if v.is_finite() {
                v.max(0.0)
            } else {
                fallback
            }
        };
        Self {
            // WebGPU core guarantees MSAA 1x and 4x universally; clamp any other count cleanly.
            msaa_samples: if self.msaa_samples >= 4 { 4 } else { 1 },
            tone_mapping: self.tone_mapping,
            exposure: finite_nonneg(self.exposure, 1.0),
            bloom: BloomConfig {
                enabled: self.bloom.enabled,
                threshold: finite_nonneg(self.bloom.threshold, 1.0),
                knee: finite_nonneg(self.bloom.knee, 0.5),
                intensity: finite_nonneg(self.bloom.intensity, 0.35),
                radius: finite_nonneg(self.bloom.radius, 1.0).clamp(0.0, 4.0),
            },
        }
    }
}

/// Cache key identifying a transient [`RenderTargets`] allocation state.
///
/// Whenever this key changes (canvas resize, MSAA `4 <-> 1` toggle, or Bloom enabled toggle),
/// [`RenderTargets::ensure`] atomically rebuilds all transient GPU attachments with zero leaks.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct RenderTargetsKey {
    /// Viewport width in physical pixels.
    pub width: u32,
    /// Viewport height in physical pixels.
    pub height: u32,
    /// Sanitized MSAA sample count (`1` or `4`).
    pub msaa_samples: u32,
    /// Whether Bloom mip textures are allocated.
    pub bloom_enabled: bool,
}

impl RenderTargetsKey {
    /// Constructs a canonical key from viewport dimensions and sanitized [`RenderConfig`].
    pub fn from_config(width: u32, height: u32, config: &RenderConfig) -> Self {
        let clean = config.sanitized();
        Self {
            width,
            height,
            msaa_samples: clean.msaa_samples,
            bloom_enabled: clean.bloom.enabled,
        }
    }
}

/// Computes the exact `(width, height)` dimensions of each Bloom downsample mip level.
///
/// - If `width < MIN_BLOOM_CANVAS_DIM` or `height < MIN_BLOOM_CANVAS_DIM`, returns an empty `Vec`
///   so tiny canvases bypass Bloom cleanly without creating `0x0` textures.
/// - Halves dimensions starting at `(width / 2, height / 2)`, stopping as soon as either axis
///   would fall below `2` or `MAX_BLOOM_MIPS` (6) levels have been generated.
pub fn compute_bloom_mip_dimensions(width: u32, height: u32) -> Vec<(u32, u32)> {
    if width < MIN_BLOOM_CANVAS_DIM || height < MIN_BLOOM_CANVAS_DIM {
        return Vec::new();
    }
    let mut mips = Vec::with_capacity(MAX_BLOOM_MIPS);
    let mut w = width / 2;
    let mut h = height / 2;
    while mips.len() < MAX_BLOOM_MIPS && w >= 2 && h >= 2 {
        mips.push((w, h));
        w /= 2;
        h /= 2;
    }
    mips
}

/// One level of the transient HDR Bloom mip chain (`Rgba16Float`, `sample_count = 1`).
pub struct BloomMip {
    /// Width of this mip level in pixels (`>= 2`).
    pub width: u32,
    /// Height of this mip level in pixels (`>= 2`).
    pub height: u32,
    /// Underlying `Rgba16Float` GPU texture (kept alive for the lifetime of `view`).
    pub texture: wgpu::Texture,
    /// 2D texture view used as both `RENDER_ATTACHMENT` and `TEXTURE_BINDING`.
    pub view: wgpu::TextureView,
}

/// Bundle of all transient per-viewport GPU attachments owned by the Render Graph.
pub struct RenderTargets {
    /// Allocation key that produced the current textures.
    pub key: RenderTargetsKey,
    /// Optional 4x MSAA `Rgba16Float` color attachment (`Some` iff `key.msaa_samples > 1`).
    pub hdr_msaa_texture: Option<wgpu::Texture>,
    /// Optional 4x MSAA `Rgba16Float` color attachment view.
    pub hdr_msaa_view: Option<wgpu::TextureView>,
    /// Single-sampled `Rgba16Float` resolved HDR color texture (input to Bloom & ToneMap).
    pub hdr_resolved_texture: wgpu::Texture,
    /// View over `hdr_resolved_texture`.
    pub hdr_resolved_view: wgpu::TextureView,
    /// Reverse-Z `Depth32Float` attachment matching `key.msaa_samples`.
    pub depth_texture: wgpu::Texture,
    /// View over `depth_texture`.
    pub depth_view: wgpu::TextureView,
    /// Progressive half-resolution `Rgba16Float` Bloom mip chain (empty when disabled or canvas < 16px).
    pub bloom_mips: Vec<BloomMip>,
}

impl RenderTargets {
    /// Allocates a complete set of transient HDR/MSAA/Depth/Bloom GPU textures for `key`.
    pub fn new(device: &wgpu::Device, key: RenderTargetsKey) -> Self {
        let w = key.width.max(1);
        let h = key.height.max(1);
        let samples = if key.msaa_samples >= 4 { 4 } else { 1 };

        // Optional 4x MSAA HDR color attachment; when `samples == 1`, MainHdrPass renders
        // directly into `hdr_resolved_view` without an MSAA resolve target.
        let (hdr_msaa_texture, hdr_msaa_view) = if samples > 1 {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("mojing.hdr_msaa_color"),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: samples,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_COLOR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (Some(tex), Some(view))
        } else {
            (None, None)
        };

        // Single-sampled resolved HDR color target sampled by Bloom & ToneMapCompositePass.
        let hdr_resolved_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mojing.hdr_resolved_color"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let hdr_resolved_view =
            hdr_resolved_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Reverse-Z Depth32Float attachment matching the active MSAA sample count.
        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mojing.main_depth_reverse_z"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        // Allocate half-res progressive Bloom mip chain only when Bloom is enabled and canvas >= 16px.
        let bloom_mips = if key.bloom_enabled {
            compute_bloom_mip_dimensions(w, h)
                .into_iter()
                .enumerate()
                .map(|(idx, (mw, mh))| {
                    let texture = device.create_texture(&wgpu::TextureDescriptor {
                        label: Some(&format!("mojing.bloom_mip_{idx}")),
                        size: wgpu::Extent3d {
                            width: mw,
                            height: mh,
                            depth_or_array_layers: 1,
                        },
                        mip_level_count: 1,
                        sample_count: 1,
                        dimension: wgpu::TextureDimension::D2,
                        format: HDR_COLOR_FORMAT,
                        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING,
                        view_formats: &[],
                        texture_binding_view_dimension: None,
                    });
                    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                    BloomMip {
                        width: mw,
                        height: mh,
                        texture,
                        view,
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        Self {
            key: RenderTargetsKey {
                width: w,
                height: h,
                msaa_samples: samples,
                bloom_enabled: key.bloom_enabled,
            },
            hdr_msaa_texture,
            hdr_msaa_view,
            hdr_resolved_texture,
            hdr_resolved_view,
            depth_texture,
            depth_view,
            bloom_mips,
        }
    }

    /// Rebuilds the attachment bundle in place only if `key` differs from the current allocation.
    /// Returns `true` when targets were recreated (signaling bind group caches to refresh).
    pub fn ensure(&mut self, device: &wgpu::Device, key: RenderTargetsKey) -> bool {
        let normalized = RenderTargetsKey {
            width: key.width.max(1),
            height: key.height.max(1),
            msaa_samples: if key.msaa_samples >= 4 { 4 } else { 1 },
            bloom_enabled: key.bloom_enabled,
        };
        if self.key == normalized {
            return false;
        }
        *self = Self::new(device, normalized);
        true
    }
}

/// Unique identifier for a pass registered in a [`RenderGraph`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct PassId(pub usize);

/// Unique identifier for a logical resource tracked by a [`RenderGraph`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct GraphResourceId(pub usize);

/// Builder passed to [`RenderPassNode::setup`] to declare resource reads and writes.
#[derive(Debug, Default)]
pub struct PassBuilder {
    reads: Vec<GraphResourceId>,
    writes: Vec<GraphResourceId>,
}

impl PassBuilder {
    /// Declares that this pass reads from `resource`.
    pub fn read(&mut self, resource: GraphResourceId) {
        if !self.reads.contains(&resource) {
            self.reads.push(resource);
        }
    }

    /// Declares that this pass writes to `resource`.
    pub fn write(&mut self, resource: GraphResourceId) {
        if !self.writes.contains(&resource) {
            self.writes.push(resource);
        }
    }

    /// Returns declared resource reads.
    pub fn reads(&self) -> &[GraphResourceId] {
        &self.reads
    }

    /// Returns declared resource writes.
    pub fn writes(&self) -> &[GraphResourceId] {
        &self.writes
    }
}

/// Declarative pass interface executed by [`RenderGraph::execute`].
pub trait RenderPassNode<Ctx> {
    /// Human-readable pass name used for debugging and GPU command-buffer labels.
    fn name(&self) -> &'static str;

    /// Declares the logical resources read and written by this pass.
    fn setup(&self, builder: &mut PassBuilder);

    /// Returns `false` to skip executing this pass dynamically on the current frame.
    fn is_enabled(&self, _ctx: &Ctx) -> bool {
        true
    }

    /// Encodes GPU commands for this pass using the mutable frame context.
    fn execute(&self, ctx: &mut Ctx);
}

/// Metadata recorded for a pass inside [`RenderGraph`].
pub struct PassMetadata {
    /// Pass handle.
    pub id: PassId,
    /// Human-readable pass label.
    pub name: &'static str,
    /// Logical resources read by the pass.
    pub reads: Vec<GraphResourceId>,
    /// Logical resources written by the pass.
    pub writes: Vec<GraphResourceId>,
}

/// Lightweight declarative frame Render Graph (`FR-001`).
///
/// Tracks named logical resources and ordered [`RenderPassNode`] passes, exposing an explicit
/// extension seam for v0.2 user-defined passes without runtime allocation overhead.
pub struct RenderGraph<Ctx> {
    resource_names: HashMap<&'static str, GraphResourceId>,
    passes: Vec<(PassMetadata, Box<dyn RenderPassNode<Ctx>>)>,
}

impl<Ctx> Default for RenderGraph<Ctx> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Ctx> RenderGraph<Ctx> {
    /// Creates an empty Render Graph.
    pub fn new() -> Self {
        Self {
            resource_names: HashMap::new(),
            passes: Vec::new(),
        }
    }

    /// Declares (or retrieves) a named logical graph resource.
    pub fn declare_resource(&mut self, name: &'static str) -> GraphResourceId {
        if let Some(&id) = self.resource_names.get(name) {
            return id;
        }
        let id = GraphResourceId(self.resource_names.len());
        self.resource_names.insert(name, id);
        id
    }

    /// Registers a pass node, invokes its [`RenderPassNode::setup`], and returns its [`PassId`].
    pub fn add_pass<P: RenderPassNode<Ctx> + 'static>(&mut self, pass: P) -> PassId {
        let mut builder = PassBuilder::default();
        pass.setup(&mut builder);
        let id = PassId(self.passes.len());
        let meta = PassMetadata {
            id,
            name: pass.name(),
            reads: builder.reads,
            writes: builder.writes,
        };
        self.passes.push((meta, Box::new(pass)));
        id
    }

    /// Returns metadata for all registered passes in execution order.
    pub fn pass_metadata(&self) -> Vec<&PassMetadata> {
        self.passes.iter().map(|(m, _)| m).collect()
    }

    /// Executes every enabled pass in order against `ctx`, returning the names of executed passes.
    pub fn execute(&self, ctx: &mut Ctx) -> Vec<&'static str> {
        let mut executed = Vec::with_capacity(self.passes.len());
        for (meta, node) in &self.passes {
            if node.is_enabled(ctx) {
                node.execute(ctx);
                executed.push(meta.name);
            }
        }
        executed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_bloom_mip_chain_clamps_small_and_large_dimensions() {
        // Edge cases: canvases smaller than 16px on either axis must produce an empty chain.
        assert!(compute_bloom_mip_dimensions(0, 0).is_empty());
        assert!(compute_bloom_mip_dimensions(1, 1).is_empty());
        assert!(compute_bloom_mip_dimensions(15, 15).is_empty());
        assert!(compute_bloom_mip_dimensions(64, 15).is_empty());
        assert!(compute_bloom_mip_dimensions(15, 64).is_empty());

        // Minimum valid square canvas: 16x16 -> 8x8 -> 4x4 -> 2x2 (3 levels).
        assert_eq!(
            compute_bloom_mip_dimensions(16, 16),
            vec![(8, 8), (4, 4), (2, 2)]
        );

        // 64x64 -> 5 levels down to 2x2.
        assert_eq!(
            compute_bloom_mip_dimensions(64, 64),
            vec![(32, 32), (16, 16), (8, 8), (4, 4), (2, 2)]
        );

        // 1920x1080 -> capped at MAX_BLOOM_MIPS = 6.
        let hd = compute_bloom_mip_dimensions(1920, 1080);
        assert_eq!(hd.len(), MAX_BLOOM_MIPS);
        assert_eq!(
            hd,
            vec![
                (960, 540),
                (480, 270),
                (240, 135),
                (120, 67),
                (60, 33),
                (30, 16),
            ]
        );

        // 4K UHD -> still capped at MAX_BLOOM_MIPS = 6.
        let uhd = compute_bloom_mip_dimensions(3840, 2160);
        assert_eq!(uhd.len(), MAX_BLOOM_MIPS);
        assert_eq!(uhd[0], (1920, 1080));

        // Extreme non-square strip: stops before height drops below 2.
        let strip = compute_bloom_mip_dimensions(2000, 32);
        assert_eq!(strip, vec![(1000, 16), (500, 8), (250, 4), (125, 2)]);
        assert!(strip.iter().all(|&(w, h)| w >= 2 && h >= 2));
    }

    #[test]
    fn render_config_sanitizes_msaa_and_clamps_parameters() {
        assert_eq!(ToneMappingMode::from_u32(0), ToneMappingMode::Aces);
        assert_eq!(ToneMappingMode::from_u32(1), ToneMappingMode::Agx);
        assert_eq!(ToneMappingMode::from_u32(2), ToneMappingMode::None);
        assert_eq!(ToneMappingMode::from_u32(99), ToneMappingMode::Aces);

        let raw = RenderConfig {
            msaa_samples: 8,
            tone_mapping: ToneMappingMode::Agx,
            exposure: -2.5,
            bloom: BloomConfig {
                enabled: true,
                threshold: -0.5,
                knee: f32::NAN,
                intensity: -1.0,
                radius: 10.0,
            },
        };
        let clean = raw.sanitized();
        assert_eq!(clean.msaa_samples, 4);
        assert_eq!(clean.exposure, 0.0);
        assert_eq!(clean.bloom.threshold, 0.0);
        assert!(clean.bloom.knee.is_finite() && clean.bloom.knee >= 0.0);
        assert_eq!(clean.bloom.intensity, 0.0);
        assert!(clean.bloom.radius <= 4.0 && clean.bloom.radius >= 0.0);

        let low_msaa = RenderConfig {
            msaa_samples: 2,
            ..Default::default()
        }
        .sanitized();
        assert_eq!(low_msaa.msaa_samples, 1);
    }

    #[test]
    fn render_targets_key_detects_resize_msaa_and_bloom_changes() {
        let cfg1 = RenderConfig::default();
        let mut cfg2 = RenderConfig::default();
        cfg2.exposure = 2.5;
        cfg2.tone_mapping = ToneMappingMode::Agx;

        // Changing exposure/tone-mapping must NOT force RenderTargets reallocation.
        let k1 = RenderTargetsKey::from_config(1280, 720, &cfg1);
        let k2 = RenderTargetsKey::from_config(1280, 720, &cfg2);
        assert_eq!(k1, k2);

        // Changing dimensions, MSAA, or bloom.enabled MUST invalidate the key.
        assert_ne!(k1, RenderTargetsKey::from_config(1920, 1080, &cfg1));

        let mut cfg_msaa1 = cfg1;
        cfg_msaa1.msaa_samples = 1;
        assert_ne!(k1, RenderTargetsKey::from_config(1280, 720, &cfg_msaa1));

        let mut cfg_nobloom = cfg1;
        cfg_nobloom.bloom.enabled = false;
        assert_ne!(k1, RenderTargetsKey::from_config(1280, 720, &cfg_nobloom));
    }

    #[test]
    fn render_graph_executes_enabled_passes_in_order_and_tracks_resources() {
        struct MockCtx {
            has_shadow: bool,
            bloom_enabled: bool,
            log: Vec<&'static str>,
        }

        struct MockPass {
            name: &'static str,
            read: Option<GraphResourceId>,
            write: Option<GraphResourceId>,
            pred: fn(&MockCtx) -> bool,
        }

        impl RenderPassNode<MockCtx> for MockPass {
            fn name(&self) -> &'static str {
                self.name
            }
            fn setup(&self, builder: &mut PassBuilder) {
                if let Some(r) = self.read {
                    builder.read(r);
                }
                if let Some(w) = self.write {
                    builder.write(w);
                }
            }
            fn is_enabled(&self, ctx: &MockCtx) -> bool {
                (self.pred)(ctx)
            }
            fn execute(&self, ctx: &mut MockCtx) {
                ctx.log.push(self.name);
            }
        }

        let mut graph = RenderGraph::<MockCtx>::new();
        let visible_buf = graph.declare_resource("visible_instances");
        let shadow_map = graph.declare_resource("shadow_map");
        let hdr_color = graph.declare_resource("hdr_color");
        let bloom_tex = graph.declare_resource("bloom_mip0");
        let swapchain = graph.declare_resource("swapchain");
        // Re-declaring an existing resource returns the identical GraphResourceId.
        assert_eq!(graph.declare_resource("hdr_color"), hdr_color);

        graph.add_pass(MockPass {
            name: "ComputeCullingPass",
            read: None,
            write: Some(visible_buf),
            pred: |_| true,
        });
        graph.add_pass(MockPass {
            name: "ShadowMapPass",
            read: Some(visible_buf),
            write: Some(shadow_map),
            pred: |c| c.has_shadow,
        });
        graph.add_pass(MockPass {
            name: "MainHdrPass",
            read: Some(shadow_map),
            write: Some(hdr_color),
            pred: |_| true,
        });
        graph.add_pass(MockPass {
            name: "BloomPass",
            read: Some(hdr_color),
            write: Some(bloom_tex),
            pred: |c| c.bloom_enabled,
        });
        graph.add_pass(MockPass {
            name: "ToneMapCompositePass",
            read: Some(bloom_tex),
            write: Some(swapchain),
            pred: |_| true,
        });

        assert_eq!(graph.pass_metadata().len(), 5);
        assert_eq!(graph.pass_metadata()[2].reads, vec![shadow_map]);
        assert_eq!(graph.pass_metadata()[2].writes, vec![hdr_color]);

        // Case 1: Shadow disabled, Bloom enabled -> skips ShadowMapPass cleanly.
        let mut ctx1 = MockCtx {
            has_shadow: false,
            bloom_enabled: true,
            log: Vec::new(),
        };
        let ran1 = graph.execute(&mut ctx1);
        assert_eq!(
            ran1,
            vec![
                "ComputeCullingPass",
                "MainHdrPass",
                "BloomPass",
                "ToneMapCompositePass"
            ]
        );
        assert_eq!(ctx1.log, ran1);

        // Case 2: Shadow enabled, Bloom disabled -> skips BloomPass cleanly.
        let mut ctx2 = MockCtx {
            has_shadow: true,
            bloom_enabled: false,
            log: Vec::new(),
        };
        let ran2 = graph.execute(&mut ctx2);
        assert_eq!(
            ran2,
            vec![
                "ComputeCullingPass",
                "ShadowMapPass",
                "MainHdrPass",
                "ToneMapCompositePass"
            ]
        );
        assert_eq!(ctx2.log, ran2);
    }
}
