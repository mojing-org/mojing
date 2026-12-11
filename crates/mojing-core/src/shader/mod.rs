//! Zero-dependency WGSL module registry and line-oriented preprocessor.
//!
//! `ShaderRegistry` resolves `#import "module/path.wgsl"` directives and nested `#ifdef` /
//! `#ifndef` / `#else` / `#endif` conditional compilation blocks in-memory without pulling a
//! full WGSL AST composer (such as `naga_oil`) into the WASM binary.
//!
//! # Preprocessor Semantics
//! - **Include-once deduplication**: Within a single `preprocess` / `preprocess_source` call,
//!   each imported module is emitted at most once, handling diamond dependency graphs cleanly.
//! - **Cycle detection**: Maintaining an active DFS inclusion stack catches direct and indirect
//!   circular `#import` chains and reports `MojingError::ShaderCompilationError` with line info.
//! - **Conditional gating**: `#import` directives inside inactive `#ifdef`/`#ifndef` branches
//!   are completely skipped and neither resolved nor marked as included.

mod minify;

use std::collections::{HashMap, HashSet};

use crate::error::{MojingError, MojingResult};

pub use minify::minify_wgsl;

/// Includes a compile-time minified WGSL shader emitted by `build.rs` into `$OUT_DIR/shaders/`.
#[macro_export]
macro_rules! include_wgsl {
    ($rel:expr) => {
        include_str!(concat!(env!("OUT_DIR"), "/shaders/", $rel))
    };
}

/// Zero-dependency WGSL module registry & preprocessor supporting `#import "path"` and
/// nested `#ifdef` / `#ifndef` / `#else` / `#endif` directives without pulling `naga_oil`
/// into the WASM bundle.
#[derive(Debug, Default)]
pub struct ShaderRegistry {
    modules: HashMap<String, String>,
}

impl ShaderRegistry {
    /// Creates an empty shader registry with no pre-registered modules.
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers or replaces a named WGSL module (e.g., `"common/frame.wgsl"`).
    pub fn register(&mut self, name: impl Into<String>, source: impl Into<String>) {
        self.modules.insert(name.into(), source.into());
    }

    /// Creates a registry pre-populated with all built-in `mojing-core` WGSL modules
    /// (`common/frame.wgsl`, `common/brdf.wgsl`, `pbr.wgsl`, and `skybox.wgsl`).
    pub fn with_builtins() -> Self {
        let mut reg = Self::new();
        reg.register(
            "common/frame.wgsl",
            crate::include_wgsl!("common/frame.wgsl"),
        );
        reg.register("common/brdf.wgsl", crate::include_wgsl!("common/brdf.wgsl"));
        reg.register(
            "common/shadow.wgsl",
            crate::include_wgsl!("common/shadow.wgsl"),
        );
        reg.register("pbr.wgsl", crate::include_wgsl!("pbr.wgsl"));
        reg.register("skybox.wgsl", crate::include_wgsl!("skybox.wgsl"));
        reg
    }

    /// Preprocesses an already-registered entry module with active `defines`.
    ///
    /// Returns `MojingError::ShaderCompilationError` if `entry_name` is unknown or any directive
    /// fails validation during recursive expansion.
    pub fn preprocess(&self, entry_name: &str, defines: &[&str]) -> MojingResult<String> {
        let source =
            self.modules
                .get(entry_name)
                .ok_or_else(|| MojingError::ShaderCompilationError {
                    message: format!("Unknown shader module '{entry_name}'"),
                    line: None,
                })?;
        self.preprocess_source(entry_name, source, defines)
    }

    /// Preprocesses arbitrary WGSL `source` text (labeled `unit_name` in diagnostics), resolving
    /// `#import` targets against this registry and evaluating `defines`.
    pub fn preprocess_source(
        &self,
        unit_name: &str,
        source: &str,
        defines: &[&str],
    ) -> MojingResult<String> {
        let define_set: HashSet<&str> = defines.iter().copied().collect();
        let mut included_once = HashSet::new();
        let mut active_stack = Vec::new();
        active_stack.push(unit_name.to_string());
        let mut out = String::with_capacity(source.len() * 2);
        self.expand_unit(
            unit_name,
            source,
            &define_set,
            &mut included_once,
            &mut active_stack,
            &mut out,
        )?;
        Ok(out)
    }

    /// Recursively expands one WGSL compilation unit into `out`, tracking nested conditional
    /// state, already-included modules (`included_once`), and the active DFS path (`active_stack`).
    fn expand_unit(
        &self,
        unit_name: &str,
        source: &str,
        defines: &HashSet<&str>,
        included_once: &mut HashSet<String>,
        active_stack: &mut Vec<String>,
        out: &mut String,
    ) -> MojingResult<()> {
        // Conditional nesting stack of `(parent_active, branch_active, seen_else)`.
        // A line is emitted iff the top frame (or empty stack) has `branch_active == true`.
        let mut cond_stack: Vec<(bool, bool, bool)> = Vec::new();

        for (idx, raw_line) in source.lines().enumerate() {
            let line_no = (idx + 1) as u32;
            let trimmed = raw_line.trim();

            if let Some(rest) = trimmed.strip_prefix("#ifdef ") {
                let sym = rest.trim();
                let parent_active = cond_stack.last().is_none_or(|c| c.1);
                let active = parent_active && defines.contains(sym);
                cond_stack.push((parent_active, active, false));
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("#ifndef ") {
                let sym = rest.trim();
                let parent_active = cond_stack.last().is_none_or(|c| c.1);
                let active = parent_active && !defines.contains(sym);
                cond_stack.push((parent_active, active, false));
                continue;
            }
            if trimmed == "#else" {
                let Some((parent_active, branch_active, seen_else)) = cond_stack.last_mut() else {
                    return Err(MojingError::ShaderCompilationError {
                        message: format!("{unit_name}: unexpected #else without matching #ifdef"),
                        line: Some(line_no),
                    });
                };
                if *seen_else {
                    return Err(MojingError::ShaderCompilationError {
                        message: format!("{unit_name}: duplicate #else in conditional block"),
                        line: Some(line_no),
                    });
                }
                *seen_else = true;
                // Only enable the `#else` branch if the enclosing parent scope is also active.
                *branch_active = *parent_active && !*branch_active;
                continue;
            }
            if trimmed == "#endif" {
                if cond_stack.pop().is_none() {
                    return Err(MojingError::ShaderCompilationError {
                        message: format!("{unit_name}: unexpected #endif without matching #ifdef"),
                        line: Some(line_no),
                    });
                }
                continue;
            }

            let is_active = cond_stack.last().is_none_or(|c| c.1);
            if !is_active {
                continue;
            }

            if let Some(rest) = trimmed.strip_prefix("#import ") {
                let target = rest.trim().trim_matches('"').trim_matches('\'');
                // Check the live DFS stack before `included_once` so cycles fail deterministically
                // rather than silently eliding the back-edge.
                if active_stack.iter().any(|s| s == target) {
                    return Err(MojingError::ShaderCompilationError {
                        message: format!("Circular #import detected: '{unit_name}' -> '{target}'"),
                        line: Some(line_no),
                    });
                }
                if included_once.contains(target) {
                    continue;
                }
                let imported_src = self.modules.get(target).ok_or_else(|| {
                    MojingError::ShaderCompilationError {
                        message: format!("{unit_name}: unknown #import target '{target}'"),
                        line: Some(line_no),
                    }
                })?;
                included_once.insert(target.to_string());
                active_stack.push(target.to_string());
                self.expand_unit(
                    target,
                    imported_src,
                    defines,
                    included_once,
                    active_stack,
                    out,
                )?;
                active_stack.pop();
                continue;
            }

            out.push_str(raw_line);
            out.push('\n');
        }

        if !cond_stack.is_empty() {
            return Err(MojingError::ShaderCompilationError {
                message: format!("{unit_name}: unclosed #ifdef/#ifndef block"),
                line: None,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocess_handles_diamond_imports_and_nested_ifdefs() {
        let mut reg = ShaderRegistry::new();
        reg.register("common.wgsl", "const PI: f32 = 3.14159;");
        reg.register(
            "a.wgsl",
            "#import \"common.wgsl\"\n#ifdef FOO\nconst A: f32 = 1.0;\n#else\nconst A: f32 = 2.0;\n#endif",
        );
        reg.register(
            "b.wgsl",
            "#import \"common.wgsl\"\n#ifndef BAR\nconst B: f32 = 3.0;\n#endif",
        );
        reg.register(
            "main.wgsl",
            "#import \"a.wgsl\"\n#import \"b.wgsl\"\nfn main() {}",
        );

        let out = reg.preprocess("main.wgsl", &["FOO"]).unwrap();
        assert_eq!(
            out.matches("const PI").count(),
            1,
            "diamond import should dedup"
        );
        assert!(out.contains("const A: f32 = 1.0;"));
        assert!(!out.contains("const A: f32 = 2.0;"));
        assert!(out.contains("const B: f32 = 3.0;"));
    }

    #[test]
    fn circular_import_returns_shader_compilation_error() {
        let mut reg = ShaderRegistry::new();
        reg.register("x.wgsl", "#import \"y.wgsl\"");
        reg.register("y.wgsl", "#import \"x.wgsl\"");
        let err = reg.preprocess("x.wgsl", &[]).unwrap_err();
        assert_eq!(err.code(), "SHADER_COMPILATION_ERROR");
        assert!(err.to_string().contains("Circular #import"));
    }

    #[test]
    fn unclosed_ifdef_is_rejected() {
        let reg = ShaderRegistry::new();
        let err = reg
            .preprocess_source("broken.wgsl", "#ifdef X\nconst A = 1;", &["X"])
            .unwrap_err();
        assert_eq!(err.code(), "SHADER_COMPILATION_ERROR");
    }

    #[test]
    fn minify_wgsl_strips_comments_preserves_directives_and_gpujs_markers() {
        let src = r#"
            // Top-level pedagogical comment
            #import "common/frame.wgsl"

            /* Multi-line
               block comment */
            #ifdef PBR_HOOKS
            // __GPUJS_PBR_HOOK_FUNCTIONS__
            #endif

            fn foo(a: f32) -> f32 { // inline comment
                return a * 2.0;
            }
        "#;
        let min = minify_wgsl(src);
        assert!(!min.contains("pedagogical"));
        assert!(!min.contains("Multi-line"));
        assert!(!min.contains("inline comment"));
        assert!(min.contains("#import \"common/frame.wgsl\""));
        assert!(min.contains("#ifdef PBR_HOOKS"));
        assert!(min.contains("// __GPUJS_PBR_HOOK_FUNCTIONS__"));
        assert!(min.contains("#endif"));
        assert!(min.contains("fn foo(a: f32) -> f32 {"));
        assert!(min.contains("return a * 2.0;"));
        assert!(min.len() < src.len() / 2);

        // Verify built-in pbr.wgsl embedded into binary is actually minified while preserving marker
        let reg = ShaderRegistry::with_builtins();
        let pbr = reg
            .preprocess("pbr.wgsl", &["HDR_OUTPUT", "PBR_HOOKS"])
            .unwrap();
        assert!(pbr.contains("// __GPUJS_PBR_HOOK_FUNCTIONS__"));
        assert!(!pbr.contains("Cook-Torrance"));
    }
}
