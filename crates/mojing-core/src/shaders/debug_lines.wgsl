// =============================================================================
// debug_lines.wgsl — Wireframe Debug Overlay Shader (Vertex + Fragment)
// =============================================================================
//
// Pipeline role:
//   Draws unlit, alpha-blended 3D world-space line segments (`PrimitiveTopology::LineList`),
//   primarily used by `DebugOverlay` (`crates/mojing-core/src/renderer/debug_overlay.rs`)
//   to visualize a frozen camera culling frustum (12 frustum edges = 24 vertices)
//   while the user orbits a secondary debug camera around the culled scene.
//
// Pipeline depth & blend state (`gpujs.debug_lines_pipeline`):
//   - Depth test: `CompareFunction::GreaterEqual` (Reverse-Z), `depth_write_enabled = false`,
//     so wireframe lines are properly occluded by closer foreground meshes without
//     polluting the depth buffer.
//   - Color blend: Standard `ALPHA_BLENDING` for translucent diagnostic lines.
//
// Preprocessor imports:
//   - `#import "common/frame.wgsl"` — provides `@group(0) @binding(0)` `frame`
//     (`FrameUniform`) containing the active camera's `frame.view_proj` matrix.
//
// Bind group layout:
//   - @group(0) : Shared `gpujs.group0_frame_ibl_layout` (`common/frame.wgsl`).
//     Only `frame.view_proj` is read; no `@group(1)` or `@group(2)` bindings.
// =============================================================================

#import "common/frame.wgsl"

// Per-vertex line segment input.
// Rust correspondence: `LineVertexGpu` in `crates/mojing-core/src/renderer/debug_overlay.rs`.
// Vertex buffer stride: 28 bytes (tightly packed vertex attributes, NOT uniform buffer):
//   @location(0) position : Float32x3 (offset  0..12) — world-space endpoint position
//   @location(1) color    : Float32x4 (offset 12..28) — linear RGBA line color
struct LineVertex {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
};

// Interpolated clip-space position and RGBA color passed to the fragment stage.
struct LineOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_line(in: LineVertex) -> LineOut {
    // Vertices are already expressed in world space (e.g., unprojected frustum
    // corners), so only the active camera's `frame.view_proj` is applied.
    var out: LineOut;
    out.clip_pos = frame.view_proj * vec4<f32>(in.position, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_line(in: LineOut) -> @location(0) vec4<f32> {
    // Emit vertex color directly without lighting or tone mapping for crisp
    // high-contrast diagnostic overlays.
    return in.color;
}
