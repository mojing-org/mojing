//! Structured error types and machine-readable error codes for `mojing`.
//!
//! Every fallible operation across `mojing-core`, `mojing-native`, and downstream WASM bindings returns
//! `MojingResult<T>`. Each `MojingError` variant maps to a stable, upper-snake-case code via
//! `MojingError::code` so JS/TS wrappers and automated tests can match error classes reliably
//! without parsing human-readable error strings.

use thiserror::Error;

/// Structured error type shared across `mojing-core`, `mojing-native`, and downstream WASM bindings.
///
/// Variants cover GPU initialization/runtime failures, handle validation, scene graph invariants,
/// binary buffer/command decoding, asset parsing, and WGSL preprocessing/compilation.
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum MojingError {
    /// WebGPU API is not exposed or enabled in the host runtime (e.g., missing `navigator.gpu`).
    #[error("WebGPU is unavailable in this environment: {0}")]
    WebGpuUnavailable(String),

    /// No GPU adapter matching the required `wgpu` features/limits could be acquired.
    #[error("Failed to acquire a compatible GPU adapter: {0}")]
    AdapterNotFound(String),

    /// An active `wgpu::Device` was lost due to driver reset, OOM, or fatal validation error.
    #[error("GPU device was lost: {0}")]
    DeviceLost(String),

    /// A client ID or internal generational `SlotMap` key refers to a missing or destroyed resource.
    #[error("Invalid or disposed resource handle ({kind}, id={id})")]
    InvalidHandle {
        /// Human-readable resource category (e.g., `"node"`, `"camera"`, `"material"`).
        kind: &'static str,
        /// Offending client-facing ID (`0` when an internal `SlotMap` key lookup failed directly).
        id: u32,
    },

    /// Reparenting `child` under `parent` would introduce a cycle in the scene hierarchy DAG.
    #[error("Scene hierarchy cycle detected while parenting child {child} under parent {parent}")]
    CycleDetected {
        /// Client ID of the node being reparented.
        child: u32,
        /// Client ID of the proposed parent (either `child` itself or a descendant of `child`).
        parent: u32,
    },

    /// Vertex/index/texture byte buffer size, count, or attribute cardinality violates invariants.
    #[error("Invalid buffer layout: {0}")]
    BufferLayoutError(String),

    /// An index, instance count, or dirty update range falls outside allocated bounds.
    #[error("Index or range out of bounds: {0}")]
    OutOfBounds(String),

    /// Decoding an external asset (such as `.glb` geometry/images or `.hdr` environment maps) failed.
    #[error("Failed to decode asset: {0}")]
    AssetDecodeError(String),

    /// WGSL preprocessing (`#import`, `#ifdef`) or shader module compilation failed.
    #[error("Shader compilation failed{}: {message}", line.map(|l| format!(" at line {l}")).unwrap_or_default())]
    ShaderCompilationError {
        /// Diagnostic description of the syntax, directive, or compilation failure.
        message: String,
        /// Optional 1-based line number within the offending shader unit.
        line: Option<u32>,
    },

    /// Binary command stream framing, 4-byte alignment, payload length, or opcode was invalid.
    #[error("Invalid command buffer stream: {0}")]
    CommandDecodeError(String),
}

impl MojingError {
    /// Returns the stable machine-readable error code guaranteed by
    /// `specs/001-core-scene-and-renderer/spec.md`.
    ///
    /// Used by WASM/JS bridges to attach a programmatic `.code` property to thrown errors.
    pub fn code(&self) -> &'static str {
        match self {
            Self::WebGpuUnavailable(_) => "WEBGPU_UNAVAILABLE",
            Self::AdapterNotFound(_) => "ADAPTER_NOT_FOUND",
            Self::DeviceLost(_) => "DEVICE_LOST",
            Self::InvalidHandle { .. } => "INVALID_HANDLE",
            Self::CycleDetected { .. } => "CYCLE_DETECTED",
            Self::BufferLayoutError(_) => "BUFFER_LAYOUT_ERROR",
            Self::OutOfBounds(_) => "OUT_OF_BOUNDS",
            Self::AssetDecodeError(_) => "ASSET_DECODE_ERROR",
            Self::ShaderCompilationError { .. } => "SHADER_COMPILATION_ERROR",
            Self::CommandDecodeError(_) => "COMMAND_DECODE_ERROR",
        }
    }
}

/// Convenience result alias for fallible `mojing` operations.
pub type MojingResult<T> = Result<T, MojingError>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_codes_match_specification() {
        assert_eq!(
            MojingError::WebGpuUnavailable("no navigator.gpu".into()).code(),
            "WEBGPU_UNAVAILABLE"
        );
        assert_eq!(
            MojingError::AdapterNotFound("none".into()).code(),
            "ADAPTER_NOT_FOUND"
        );
        assert_eq!(
            MojingError::DeviceLost("reset".into()).code(),
            "DEVICE_LOST"
        );
        assert_eq!(
            MojingError::InvalidHandle {
                kind: "node",
                id: 42
            }
            .code(),
            "INVALID_HANDLE"
        );
        assert_eq!(
            MojingError::CycleDetected {
                child: 1,
                parent: 2
            }
            .code(),
            "CYCLE_DETECTED"
        );
        assert_eq!(
            MojingError::BufferLayoutError("mismatch".into()).code(),
            "BUFFER_LAYOUT_ERROR"
        );
        assert_eq!(
            MojingError::OutOfBounds("oob".into()).code(),
            "OUT_OF_BOUNDS"
        );
        assert_eq!(
            MojingError::AssetDecodeError("bad glb".into()).code(),
            "ASSET_DECODE_ERROR"
        );
        assert_eq!(
            MojingError::ShaderCompilationError {
                message: "unexpected token".into(),
                line: Some(12)
            }
            .code(),
            "SHADER_COMPILATION_ERROR"
        );
        assert_eq!(
            MojingError::CommandDecodeError("truncated".into()).code(),
            "COMMAND_DECODE_ERROR"
        );
    }

    #[test]
    fn shader_error_formats_line_number_when_present() {
        let err = MojingError::ShaderCompilationError {
            message: "unknown identifier".into(),
            line: Some(7),
        };
        assert_eq!(
            err.to_string(),
            "Shader compilation failed at line 7: unknown identifier"
        );
    }
}
