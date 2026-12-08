//! Dual-mode Custom WGSL Material (`FR-003`, `FR-004`, `NFR-003`).
//!
//! Supports two authoring modes:
//! 1. **Raw WGSL (`CustomMaterialMode::Raw`)**: Engine prepends `@group(0)` (`FrameUniform`,
//!    lights, IBL), `@group(1) @binding(0)` (`custom: array<vec4<f32>, 16>`), and `@group(2)`
//!    (`objects[]`, `visible_indices[]`), compiling user `@vertex fn vs_main` + `@fragment fn fs_main`.
//! 2. **PBR Hook (`CustomMaterialMode::PbrHook`)**: Engine splices user `hook_vertex` and/or
//!    `hook_fragment` functions directly into `pbr.wgsl` (and into `shadow_depth.wgsl` when
//!    `vertex_hook_wgsl` is supplied so displaced meshes cast matching shadows!).

use bytemuck::{Pod, Zeroable};

use crate::error::MojingResult;
use crate::resource::{AlphaMode, CullMode, PbrMaterialDesc};
use crate::shader::ShaderRegistry;

/// Number of `vec4<f32>` uniform slots exposed to custom WGSL shaders (`16 × 16 = 256` bytes).
pub const CUSTOM_UNIFORM_SLOTS: usize = 16;

/// Authoring mode for [`CustomShaderDesc`].
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum CustomMaterialMode {
    /// Complete custom vertex + fragment WGSL with injected engine `@group(0)`/`@group(2)` bindings.
    Raw = 0,
    /// Vertex and/or fragment hook functions spliced into the standard PBR + IBL + Shadow shader.
    PbrHook = 1,
}

impl CustomMaterialMode {
    /// Converts a wire `u32` (`0 = Raw`, `1 = PbrHook`) into [`CustomMaterialMode`].
    pub fn from_u32(v: u32) -> Self {
        if v == 1 { Self::PbrHook } else { Self::Raw }
    }
}

/// 256-byte user uniform buffer (`array<vec4<f32>, 16>`) bound to custom WGSL materials.
#[repr(C)]
#[derive(Debug, Copy, Clone, Pod, Zeroable)]
pub struct CustomUniformBlock {
    /// 16 user-writable 16-byte slots (`custom[0]..custom[15]` in WGSL).
    pub slots: [[f32; 4]; CUSTOM_UNIFORM_SLOTS],
}

const _: () = {
    assert!(std::mem::size_of::<CustomUniformBlock>() == 256);
};

impl Default for CustomUniformBlock {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl CustomUniformBlock {
    /// Writes a `vec4<f32>` into `slot` (`0..16`), ignoring out-of-range slots safely.
    pub fn set_slot(&mut self, slot: usize, value: [f32; 4]) {
        if slot < CUSTOM_UNIFORM_SLOTS {
            self.slots[slot] = value;
        }
    }
}

/// Descriptor for creating a Raw WGSL or PBR-Hook custom material.
#[derive(Debug, Clone)]
pub struct CustomShaderDesc {
    /// `Raw` or `PbrHook`.
    pub mode: CustomMaterialMode,
    /// Raw mode vertex WGSL (`vs_main`), or PBR-Hook `hook_vertex` body/function.
    pub vertex_wgsl: String,
    /// Raw mode fragment WGSL (`fs_main`), or PBR-Hook `hook_fragment` body/function.
    pub fragment_wgsl: String,
    /// Base PBR parameters (used in `PbrHook` mode; `alpha_mode`/`cull_mode` apply to both modes).
    pub base_pbr: PbrMaterialDesc,
    /// Initial 256-byte custom uniform payload.
    pub uniforms: CustomUniformBlock,
}

impl Default for CustomShaderDesc {
    fn default() -> Self {
        Self {
            mode: CustomMaterialMode::Raw,
            vertex_wgsl: String::new(),
            fragment_wgsl: String::new(),
            base_pbr: PbrMaterialDesc {
                alpha_mode: AlphaMode::Opaque,
                cull_mode: CullMode::Back,
                ..Default::default()
            },
            uniforms: CustomUniformBlock::default(),
        }
    }
}

/// Default identity vertex hook injected when `vertex_hook_wgsl` is empty in PBR-Hook mode.
const DEFAULT_VERTEX_HOOK: &str = r#"
fn hook_vertex(v: PbrHookVertexInput) -> vec3<f32> {
    return vec3<f32>(0.0, 0.0, 0.0);
}
"#;

/// Default identity fragment hook injected when `fragment_hook_wgsl` is empty in PBR-Hook mode.
const DEFAULT_FRAGMENT_HOOK: &str = r#"
fn hook_fragment(f: PbrHookFragmentInput) -> PbrHookFragmentInput {
    return f;
}
"#;

/// Composes a complete Raw WGSL shader by prepending `@group(0)` (`common/frame.wgsl`),
/// `@group(1) @binding(0)` (`custom: array<vec4<f32>, 16>`), and `@group(2)` (`objects`, `visible_indices`).
pub fn compose_raw_wgsl(
    shaders: &ShaderRegistry,
    vertex_wgsl: &str,
    fragment_wgsl: &str,
) -> MojingResult<String> {
    let raw_template = format!(
        r#"#import "common/frame.wgsl"

@group(1) @binding(0)
var<uniform> custom: array<vec4<f32>, 16>;

@group(2) @binding(0)
var<storage, read> objects: array<ObjectGpuData>;

@group(2) @binding(1)
var<storage, read> visible_indices: array<u32>;

{vertex_wgsl}

{fragment_wgsl}
"#
    );
    shaders.preprocess_source("custom_raw.wgsl", &raw_template, &["HDR_OUTPUT"])
}

/// Composes a PBR-Hook WGSL shader by splicing user `hook_vertex` and `hook_fragment` functions
/// (or identity defaults if empty) into `pbr.wgsl` with `#define HDR_OUTPUT` and `#define PBR_HOOKS`.
pub fn compose_pbr_hook_wgsl(
    shaders: &ShaderRegistry,
    vertex_hook_wgsl: &str,
    fragment_hook_wgsl: &str,
) -> MojingResult<String> {
    let v_fn = if vertex_hook_wgsl.trim().is_empty() {
        DEFAULT_VERTEX_HOOK
    } else {
        vertex_hook_wgsl
    };
    let f_fn = if fragment_hook_wgsl.trim().is_empty() {
        DEFAULT_FRAGMENT_HOOK
    } else {
        fragment_hook_wgsl
    };
    let base = shaders.preprocess("pbr.wgsl", &["HDR_OUTPUT", "PBR_HOOKS"])?;
    let hooks_block = format!("{v_fn}\n\n{f_fn}");
    Ok(base.replace("// __GPUJS_PBR_HOOK_FUNCTIONS__", &hooks_block))
}

/// Composes a displaced Reverse-Z shadow-depth WGSL shader using the same `hook_vertex` function
/// so PBR-Hook animated surfaces cast silhouette-accurate shadows.
pub fn compose_pbr_hook_shadow_wgsl(vertex_hook_wgsl: &str) -> String {
    let v_fn = if vertex_hook_wgsl.trim().is_empty() {
        DEFAULT_VERTEX_HOOK
    } else {
        vertex_hook_wgsl
    };
    format!(
        r#"
struct ShadowUniform {{
    light_view_proj: mat4x4<f32>,
    bias_params: vec4<f32>,
}};

struct FrameUniform {{
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    viewport_time: vec4<f32>,
    frustum_planes: array<vec4<f32>, 6>,
}};

struct ObjectGpuData {{
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
    base_color: vec4<f32>,
    user_data: vec4<f32>,
    ids: vec4<u32>,
}};

struct PbrHookVertexInput {{
    position: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
    instance_id: u32,
    time: f32,
}};

@group(0) @binding(0)
var<uniform> shadow: ShadowUniform;

@group(0) @binding(1)
var<uniform> frame: FrameUniform;

@group(1) @binding(0)
var<storage, read> objects: array<ObjectGpuData>;

@group(1) @binding(1)
var<storage, read> visible_indices: array<u32>;

@group(2) @binding(0)
var<uniform> custom: array<vec4<f32>, 16>;

{v_fn}

struct VertexInput {{
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @builtin(instance_index) instance_index: u32,
}};

@vertex
fn vs_shadow(in: VertexInput) -> @builtin(position) vec4<f32> {{
    let obj_idx = visible_indices[in.instance_index];
    let obj = objects[obj_idx];
    let hook_in = PbrHookVertexInput(
        in.position,
        in.normal,
        in.uv,
        obj.ids.y,
        frame.viewport_time.z,
    );
    let displaced = in.position + hook_vertex(hook_in);
    let world_pos = obj.model * vec4<f32>(displaced, 1.0);
    return shadow.light_view_proj * world_pos;
}}
"#
    )
}

/// Extracts the first `1`-based WGSL line number from a `wgpu` / Naga / Chrome Tint validation message.
pub fn parse_wgsl_error_line(description: &str) -> Option<u32> {
    // Pattern 1: `:LINE:COL` (Tint / Naga standard diagnostic format, e.g. `:42:10` or `wgsl:17:5`)
    let bytes = description.as_bytes();
    for i in 0..bytes.len() {
        if bytes[i] == b':' {
            let mut j = i + 1;
            let start = j;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                j += 1;
            }
            if j > start && j < bytes.len() && bytes[j] == b':' {
                let mut k = j + 1;
                while k < bytes.len() && bytes[k].is_ascii_digit() {
                    k += 1;
                }
                if k > j + 1
                    && let Ok(line) = description[start..j].parse::<u32>()
                    && line > 0
                {
                    return Some(line);
                }
            }
        }
    }
    // Pattern 2: `line N` (case-insensitive fallback)
    let lower = description.to_ascii_lowercase();
    if let Some(pos) = lower.find("line ") {
        let rest = &lower[pos + 5..];
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(line) = digits.parse::<u32>()
            && line > 0
        {
            return Some(line);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_uniform_block_packs_scalars_and_vectors_in_256_bytes() {
        assert_eq!(std::mem::size_of::<CustomUniformBlock>(), 256);
        let mut block = CustomUniformBlock::default();
        block.set_slot(0, [1.0, 2.0, 3.0, 4.0]);
        block.set_slot(15, [0.5, 0.25, 0.125, 1.0]);
        block.set_slot(99, [9.0; 4]); // OOB safely ignored
        assert_eq!(block.slots[0], [1.0, 2.0, 3.0, 4.0]);
        assert_eq!(block.slots[15], [0.5, 0.25, 0.125, 1.0]);
    }

    #[test]
    fn compose_raw_wgsl_injects_frame_objects_and_custom_uniforms() {
        let reg = ShaderRegistry::with_builtins();
        let src = compose_raw_wgsl(
            &reg,
            "@vertex fn vs_main(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32> { return vec4<f32>(p, 1.0); }",
            "@fragment fn fs_main() -> @location(0) vec4<f32> { return custom[0]; }",
        )
        .unwrap();
        assert!(src.contains("struct FrameUniform"));
        assert!(src.contains("var<uniform> custom: array<vec4<f32>, 16>;"));
        assert!(src.contains("var<storage, read> objects: array<ObjectGpuData>;"));
        assert!(src.contains("fn vs_main"));
        assert!(src.contains("fn fs_main"));
    }

    #[test]
    fn compose_pbr_hook_wgsl_splices_vertex_and_fragment_hooks_and_defaults() {
        let reg = ShaderRegistry::with_builtins();
        let v_hook = "fn hook_vertex(v: PbrHookVertexInput) -> vec3<f32> { return vec3<f32>(0.0, sin(v.position.x + v.time) * 0.2, 0.0); }";
        let f_hook = "fn hook_fragment(f: PbrHookFragmentInput) -> PbrHookFragmentInput { var o = f; o.emissive = vec3<f32>(1.0, 0.4, 0.1); return o; }";

        let full = compose_pbr_hook_wgsl(&reg, v_hook, f_hook).unwrap();
        assert!(full.contains("struct PbrHookVertexInput"));
        assert!(full.contains("struct PbrHookFragmentInput"));
        assert!(full.contains("sin(v.position.x + v.time)"));
        assert!(full.contains("o.emissive = vec3<f32>(1.0, 0.4, 0.1)"));

        // Empty hooks must inject valid identity defaults.
        let identity = compose_pbr_hook_wgsl(&reg, "", "").unwrap();
        assert!(identity.contains("fn hook_vertex"));
        assert!(identity.contains("fn hook_fragment"));

        // Displaced shadow shader must include the vertex hook and custom uniform.
        let shadow_src = compose_pbr_hook_shadow_wgsl(v_hook);
        assert!(shadow_src.contains("hook_vertex"));
        assert!(shadow_src.contains("vs_shadow"));
    }

    #[test]
    fn parse_wgsl_error_line_extracts_line_numbers_from_naga_and_tint_messages() {
        assert_eq!(
            parse_wgsl_error_line("Error while parsing WGSL: :42:10 error: expected ';'"),
            Some(42)
        );
        assert_eq!(
            parse_wgsl_error_line("Shader validation failed at wgsl:17:5: unknown identifier"),
            Some(17)
        );
        assert_eq!(
            parse_wgsl_error_line("line 88: type mismatch in assignment"),
            Some(88)
        );
        assert_eq!(parse_wgsl_error_line("generic validation failure"), None);
    }
}
