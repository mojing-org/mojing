//! Compute Shader Image-Based Lighting (IBL) precomputation pipeline.
//!
//! Converts any equirectangular [`HdrImageF16`] environment into the split-sum PBR IBL textures
//! bound in `@group(0)` of the main renderer:
//! 1. **Equirectangular → Cubemap** (`ibl_equirect_to_cube.wgsl`): projects a 2D equirectangular
//!    `Rgba16Float` panorama into a `256×256×6` environment cubemap.
//! 2. **Diffuse Irradiance Cubemap** (`ibl_irradiance.wgsl`): integrates cosine-weighted hemisphere
//!    radiance into a `32×32×6` Lambertian irradiance cubemap.
//! 3. **GGX Prefiltered Specular Mip Chain** (`ibl_prefilter.wgsl`): importance-samples the GGX
//!    distribution across [`IblGenerator::PREFILTER_MIPS`] (`5`) roughness levels (`128×128` down
//!    to `8×8`) for split-sum specular reflection lookup.
//! 4. **Split-Sum BRDF Integration LUT** (`ibl_brdf_lut.wgsl`): precomputed once per `wgpu::Device`
//!    into a `256×256` `Rgba16Float` 2D LUT storing `(scale, bias)` indexed by `(N·V, roughness)`.
//!
//! All cubemap write passes bind the destination texture as `TextureViewDimension::D2Array` with
//! `6` array layers (because WGSL `texture_storage_2d_array` cannot target `Cube` views directly)
//! and dispatch `(size.div_ceil(8), size.div_ceil(8), 6)` workgroups across the 6 faces.

use bytemuck::{Pod, Zeroable};

use crate::renderer::hdr::{HdrImageF16, generate_procedural_studio_hdr};

/// Uniform parameters passed to each mip pass of `ibl_prefilter.wgsl` (16-byte std140 aligned).
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct PrefilterParamsGpu {
    /// Target perceptual roughness in `[0.0, 1.0]` for the current mip level.
    roughness: f32,
    /// Number of Hammersley/GGX importance samples per texel.
    sample_count: u32,
    /// Explicit padding to satisfy WGSL 16-byte uniform struct alignment.
    _pad0: u32,
    /// Explicit padding to satisfy WGSL 16-byte uniform struct alignment.
    _pad1: u32,
}

/// GPU-resident Image-Based Lighting textures generated via Compute Shaders.
///
/// Bound into the engine's `@group(0)` frame/IBL bind group (`irradiance_view` at binding 2,
/// `prefilter_view` at binding 3). The skybox shader also samples `prefilter_view` across its
/// roughness mip chain to support configurable background blur.
pub struct EnvironmentMap {
    /// High-resolution `256×256×6` environment cubemap projected from the source equirectangular HDR.
    pub skybox_cube: wgpu::Texture,
    /// `32×32×6` Lambertian diffuse irradiance cubemap texture.
    pub irradiance_cube: wgpu::Texture,
    /// `Cube`-dimensioned view of [`Self::irradiance_cube`] bound at `@group(0) @binding(2)`.
    pub irradiance_view: wgpu::TextureView,
    /// `128×128×6` GGX prefiltered specular cubemap with [`Self::prefilter_mip_levels`] mips.
    pub prefilter_cube: wgpu::Texture,
    /// `Cube`-dimensioned view covering all roughness mips of [`Self::prefilter_cube`] bound at `@group(0) @binding(3)`.
    pub prefilter_view: wgpu::TextureView,
    /// Number of mip levels in [`Self::prefilter_cube`] (currently `5`, spanning roughness `0.0..=1.0`).
    pub prefilter_mip_levels: u32,
}

/// Pure GPU Compute pipeline set converting equirectangular HDR into Cubemap, Diffuse Irradiance,
/// GGX Prefiltered Specular Mipmap Cubemap, and Split-Sum BRDF LUT.
///
/// Created once per `wgpu::Device` inside `Engine::new` and reused whenever a new `.hdr`
/// environment is loaded at runtime.
pub struct IblGenerator {
    /// Bind group layout for Stage 1 (`equirect 2D`, `sampler`, `cube D2Array storage`).
    equirect_bgl: wgpu::BindGroupLayout,
    /// Compute pipeline for `ibl_equirect_to_cube.wgsl`.
    equirect_pipeline: wgpu::ComputePipeline,
    /// Bind group layout for Stage 2 (`skybox Cube`, `sampler`, `irradiance D2Array storage`).
    irradiance_bgl: wgpu::BindGroupLayout,
    /// Compute pipeline for `ibl_irradiance.wgsl`.
    irradiance_pipeline: wgpu::ComputePipeline,
    /// Bind group layout for Stage 3 (`skybox Cube`, `sampler`, `mip D2Array storage`, `PrefilterParamsGpu`).
    prefilter_bgl: wgpu::BindGroupLayout,
    /// Compute pipeline for `ibl_prefilter.wgsl`.
    prefilter_pipeline: wgpu::ComputePipeline,
    /// Equirectangular sampling filter (`Repeat` horizontally across the 360° seam, `ClampToEdge` vertically at poles).
    linear_sampler: wgpu::Sampler,

    /// Device-lifetime `256×256` `Rgba16Float` split-sum BRDF integration lookup texture.
    pub brdf_lut_texture: wgpu::Texture,
    /// 2D sampled view of [`Self::brdf_lut_texture`] bound at `@group(0) @binding(4)`.
    pub brdf_lut_view: wgpu::TextureView,
    /// Trilinear `ClampToEdge` sampler shared by PBR/skybox shaders for IBL cubemaps and BRDF LUT (`@group(0) @binding(5)`).
    pub ibl_sampler: wgpu::Sampler,
}

impl IblGenerator {
    /// Number of roughness mip levels in the prefiltered specular cubemap (`roughness = mip / 4.0`).
    pub const PREFILTER_MIPS: u32 = 5;
    /// Per-face resolution of the intermediate environment cubemap (`256×256`).
    const ENV_CUBE_SIZE: u32 = 256;
    /// Per-face resolution of the low-frequency diffuse irradiance cubemap (`32×32`).
    const IRRADIANCE_SIZE: u32 = 32;
    /// Base (mip 0) per-face resolution of the GGX prefiltered specular cubemap (`128×128`).
    const PREFILTER_SIZE: u32 = 128;
    /// Resolution of the environment-independent 2D split-sum BRDF LUT (`256×256`).
    const BRDF_LUT_SIZE: u32 = 256;

    /// Compiles all IBL compute pipelines and immediately computes the 2D BRDF Integration LUT
    /// once for the lifetime of `device`.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        // Horizontal `Repeat` avoids a seam at azimuth +/-PI; vertical `ClampToEdge` avoids pole bleeding.
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mojing.ibl_gen_sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // `ClampToEdge` is critical for the BRDF LUT (preventing NdotV=0/1 wrap-around) and cubemaps.
        let ibl_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("mojing.ibl_sample_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        // 1. Equirect -> Cube (`@binding(0)` 2D HDR, `@binding(1)` sampler, `@binding(2)` 6-layer write-only storage)
        let equirect_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mojing.ibl_equirect_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
            ],
        });
        let equirect_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mojing.ibl_equirect_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                crate::include_wgsl!("compute/ibl_equirect_to_cube.wgsl").into(),
            ),
        });
        let equirect_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mojing.ibl_equirect_pl"),
            bind_group_layouts: &[Some(&equirect_bgl)],
            immediate_size: 0,
        });
        let equirect_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("mojing.ibl_equirect_pipeline"),
            layout: Some(&equirect_pl),
            module: &equirect_shader,
            entry_point: Some("cs_equirect_to_cube"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // 2. Irradiance (`@binding(0)` env Cube, `@binding(1)` sampler, `@binding(2)` 6-layer write-only storage)
        let irradiance_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mojing.ibl_irradiance_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
            ],
        });
        let irradiance_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mojing.ibl_irradiance_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                crate::include_wgsl!("compute/ibl_irradiance.wgsl").into(),
            ),
        });
        let irradiance_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mojing.ibl_irradiance_pl"),
            bind_group_layouts: &[Some(&irradiance_bgl)],
            immediate_size: 0,
        });
        let irradiance_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("mojing.ibl_irradiance_pipeline"),
                layout: Some(&irradiance_pl),
                module: &irradiance_shader,
                entry_point: Some("cs_irradiance"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        // 3. Prefilter (`@binding(0)` env Cube, `@binding(1)` sampler, `@binding(2)` mip storage, `@binding(3)` params uniform)
        let prefilter_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mojing.ibl_prefilter_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: std::num::NonZeroU64::new(std::mem::size_of::<
                            PrefilterParamsGpu,
                        >()
                            as u64),
                    },
                    count: None,
                },
            ],
        });
        let prefilter_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mojing.ibl_prefilter_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                crate::include_wgsl!("compute/ibl_prefilter.wgsl").into(),
            ),
        });
        let prefilter_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mojing.ibl_prefilter_pl"),
            bind_group_layouts: &[Some(&prefilter_bgl)],
            immediate_size: 0,
        });
        let prefilter_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("mojing.ibl_prefilter_pipeline"),
            layout: Some(&prefilter_pl),
            module: &prefilter_shader,
            entry_point: Some("cs_prefilter"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        // 4. Generate 256x256 BRDF Integration LUT once per device
        let (brdf_lut_texture, brdf_lut_view) = Self::generate_brdf_lut(device, queue);

        Self {
            equirect_bgl,
            equirect_pipeline,
            irradiance_bgl,
            irradiance_pipeline,
            prefilter_bgl,
            prefilter_pipeline,
            linear_sampler,
            brdf_lut_texture,
            brdf_lut_view,
            ibl_sampler,
        }
    }

    /// Dispatches `ibl_brdf_lut.wgsl` once to populate the environment-independent 2D split-sum
    /// GGX BRDF integration table (`R = F0 scale`, `G = F0 bias`).
    fn generate_brdf_lut(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mojing.ibl_brdf_lut"),
            size: wgpu::Extent3d {
                width: Self::BRDF_LUT_SIZE,
                height: Self::BRDF_LUT_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            texture_binding_view_dimension: None,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });

        let storage_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mojing.ibl_brdf_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            }],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mojing.ibl_brdf_lut_wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                crate::include_wgsl!("compute/ibl_brdf_lut.wgsl").into(),
            ),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mojing.ibl_brdf_pl"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("mojing.ibl_brdf_pipeline"),
            layout: Some(&pl),
            module: &shader,
            entry_point: Some("cs_brdf_lut"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mojing.ibl_brdf_bg"),
            layout: &bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&storage_view),
            }],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mojing.ibl_brdf_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mojing.ibl_brdf_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bg, &[]);
            // Shader workgroup size is @workgroup_size(8, 8, 1).
            pass.dispatch_workgroups(
                Self::BRDF_LUT_SIZE.div_ceil(8),
                Self::BRDF_LUT_SIZE.div_ceil(8),
                1,
            );
        }
        queue.submit(std::iter::once(encoder.finish()));

        let sample_view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, sample_view)
    }

    /// Generates a default procedural studio HDR IBL environment (`512×256` equirectangular).
    pub fn generate_default_studio(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> EnvironmentMap {
        let studio = generate_procedural_studio_hdr(512, 256);
        self.generate_from_hdr(device, queue, &studio)
    }

    /// Runs the full 3-stage Compute Shader pipeline (`Equirect → Cube → Irradiance + Prefilter Mips`)
    /// in a single command encoder submission.
    ///
    /// Uploads `hdr` to a transient `Rgba16Float` 2D texture, converts it to `skybox_cube`, then
    /// derives both `irradiance_cube` and the 5-level `prefilter_cube` mip chain before returning
    /// ready-to-bind `Cube` texture views.
    pub fn generate_from_hdr(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hdr: &HdrImageF16,
    ) -> EnvironmentMap {
        let equirect_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mojing.ibl_equirect_src"),
            size: wgpu::Extent3d {
                width: hdr.width,
                height: hdr.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            texture_binding_view_dimension: None,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &equirect_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&hdr.rgba_f16),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(hdr.width * 8), // 4 * 2 bytes (Rgba16Float)
                rows_per_image: Some(hdr.height),
            },
            wgpu::Extent3d {
                width: hdr.width,
                height: hdr.height,
                depth_or_array_layers: 1,
            },
        );
        let equirect_view = equirect_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Hint `texture_binding_view_dimension: Some(Cube)` for WebGL/WebGPU compatibility while
        // still permitting `D2Array` storage views for compute shader writes.
        let skybox_cube = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mojing.ibl_skybox_cube"),
            size: wgpu::Extent3d {
                width: Self::ENV_CUBE_SIZE,
                height: Self::ENV_CUBE_SIZE,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::Cube),
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });

        let irradiance_cube = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mojing.ibl_irradiance_cube"),
            size: wgpu::Extent3d {
                width: Self::IRRADIANCE_SIZE,
                height: Self::IRRADIANCE_SIZE,
                depth_or_array_layers: 6,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::Cube),
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });

        let prefilter_cube = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("mojing.ibl_prefilter_cube"),
            size: wgpu::Extent3d {
                width: Self::PREFILTER_SIZE,
                height: Self::PREFILTER_SIZE,
                depth_or_array_layers: 6,
            },
            mip_level_count: Self::PREFILTER_MIPS,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::Cube),
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
            view_formats: &[],
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("mojing.ibl_generate_encoder"),
        });

        // Stage 1: Equirectangular -> Environment Cubemap (6 faces in parallel via Z workgroups)
        let skybox_storage_view = skybox_cube.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(6),
            ..Default::default()
        });
        let eq_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mojing.ibl_equirect_bg"),
            layout: &self.equirect_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&equirect_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.linear_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&skybox_storage_view),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mojing.ibl_equirect_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.equirect_pipeline);
            pass.set_bind_group(0, &eq_bg, &[]);
            pass.dispatch_workgroups(
                Self::ENV_CUBE_SIZE.div_ceil(8),
                Self::ENV_CUBE_SIZE.div_ceil(8),
                6,
            );
        }

        // wgpu automatically inserts a storage->sampled barrier on `skybox_cube` between compute passes.
        let skybox_cube_view = skybox_cube.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });

        // Stage 2: Diffuse Irradiance Cubemap
        let irr_storage_view = irradiance_cube.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: 0,
            array_layer_count: Some(6),
            ..Default::default()
        });
        let irr_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("mojing.ibl_irradiance_bg"),
            layout: &self.irradiance_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&skybox_cube_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.ibl_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&irr_storage_view),
                },
            ],
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mojing.ibl_irradiance_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.irradiance_pipeline);
            pass.set_bind_group(0, &irr_bg, &[]);
            pass.dispatch_workgroups(
                Self::IRRADIANCE_SIZE.div_ceil(8),
                Self::IRRADIANCE_SIZE.div_ceil(8),
                6,
            );
        }

        // Stage 3: Prefiltered Specular Mipmap Cubemap (5 roughness levels: 0.0, 0.25, 0.5, 0.75, 1.0)
        for mip in 0..Self::PREFILTER_MIPS {
            let mip_size = (Self::PREFILTER_SIZE >> mip).max(1);
            let roughness = (mip as f32) / ((Self::PREFILTER_MIPS - 1) as f32);
            // Mip 0 is mirror-smooth (Dirac lobe), so 32 samples suffice; rougher mips use 128 samples
            // to suppress Monte Carlo variance across wide GGX lobes.
            let params = PrefilterParamsGpu {
                roughness,
                sample_count: if mip == 0 { 32 } else { 128 },
                _pad0: 0,
                _pad1: 0,
            };
            // Each mip gets its own uniform buffer because all 5 compute passes are recorded into
            // a single CommandEncoder before `queue.submit`.
            let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("mojing.ibl_prefilter_params"),
                size: std::mem::size_of::<PrefilterParamsGpu>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            queue.write_buffer(&params_buf, 0, bytemuck::bytes_of(&params));

            let mip_storage_view = prefilter_cube.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_mip_level: mip,
                mip_level_count: Some(1),
                base_array_layer: 0,
                array_layer_count: Some(6),
                ..Default::default()
            });
            let pf_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mojing.ibl_prefilter_bg"),
                layout: &self.prefilter_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&skybox_cube_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.ibl_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&mip_storage_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: params_buf.as_entire_binding(),
                    },
                ],
            });

            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("mojing.ibl_prefilter_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.prefilter_pipeline);
            pass.set_bind_group(0, &pf_bg, &[]);
            pass.dispatch_workgroups(mip_size.div_ceil(8), mip_size.div_ceil(8), 6);
        }

        queue.submit(std::iter::once(encoder.finish()));

        let irradiance_view = irradiance_cube.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });
        let prefilter_view = prefilter_cube.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::Cube),
            ..Default::default()
        });

        EnvironmentMap {
            skybox_cube,
            irradiance_cube,
            irradiance_view,
            prefilter_cube,
            prefilter_view,
            prefilter_mip_levels: Self::PREFILTER_MIPS,
        }
    }
}
