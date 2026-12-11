# Atomic Task Breakdown: `001-rust-ergonomics-and-native-host`

- **Spec**: [`spec.md`](./spec.md)
- **Plan**: [`plan.md`](./plan.md)
- **TDD Rule**: Every single task writes failing unit/integration tests (**Red**) BEFORE implementation (**Green**), followed by **Refactor** and gate verification. No task may omit Red tests.
- **Headless GPU Skip Policy**: Integration tests in `crates/mojing-native/tests/` requiring a `wgpu::Adapter` skip ONLY when `wgpu::Instance::request_adapter` returns `Err(...)` (printing an explicit warning, permitted by Constitution §5); when an adapter is available, 100% of assertions must run and pass.

---

## Phase 1: Rust Scene & Builder Ergonomics (`mojing-core`)

### Task 1.1 — `Transform` Convenience Constructors & `CameraRecord::set_aspect`
- **Files**: `crates/mojing-core/src/scene/mod.rs`
- **Red Tests**:
  - `transform_from_position_and_trs`: verifies `from_position` and `from_trs` produce expected `position`/`rotation`/`scale` and `to_mat4()` matches `Mat4::from_scale_rotation_translation`.
  - `transform_fluent_with_position_rotation_scale`: verifies chaining `.with_position`, `.with_rotation`, `.with_scale`.
  - `camera_set_aspect_updates_perspective_and_ignores_invalid_or_ortho`: verifies `set_aspect` updates `Perspective`, rejects `<= 0.0` / `NaN` / `INFINITY`, and is a no-op on `Orthographic`.
- **Green**: Implement `Transform` convenience constructors/setters and `CameraRecord::set_aspect`.

### Task 1.2 — `PbrMaterialBuilder` & `LightBuilder`
- **Files**: `crates/mojing-core/src/resource/material.rs`, `crates/mojing-core/src/resource/builder.rs`, `crates/mojing-core/src/resource/mod.rs`, `crates/mojing-core/src/scene/light.rs`
- **Red Tests**:
  - `pbr_material_builder_default_matches_desc_default` (using newly derived `PartialEq` on `PbrMaterialDesc`).
  - `pbr_material_builder_clamps_ranges_and_handles_nan`: verifies `[0, 1]` metallic, `[0.04, 1]` roughness, `[0, 1]` occlusion_strength & alpha_cutoff, `normal_scale`, `impl Into<Vec4>` / `impl Into<Vec3>`, and all 5 texture setters.
  - `light_builder_directional_normalizes_toward_light_and_applies_shadow`: verifies zero/NaN direction fallback to `+Y`, `.shadow(cfg)` sets `cast_shadow = true` and preserves `DirectionalShadowConfig`, `.range` / `.cone` are no-ops.
  - `light_builder_point_and_spot_semantics`: verifies `Spot` emission direction fallback `-Y`, `.cone(inner, outer)` clamping and cosine conversion, `range`, and `.cast_shadow` no-op on point/spot.
- **Green**: Derive `PartialEq` on `PbrMaterialDesc`, implement `PbrMaterialBuilder` in `resource/builder.rs`, and implement `LightBuilder` / `LightSpec` in `scene/light.rs`.

### Task 1.3 — Hand-Written `Scene::default()`, Auto `client_id`, Unified `Engine` Spawn & `load_glb`
- **Files**: `crates/mojing-core/src/scene/mod.rs`, `crates/mojing-core/src/renderer/mod.rs`
- **Red Tests**:
  - `scene_default_matches_scene_new_auto_client_id`: verifies `Scene::default()` starts `next_auto_client_id` at `0x8000_0000` (not `0`).
  - `alloc_client_id_skips_zero_sentinel_and_occupied_ids_and_errors_on_exhaustion`: verifies `0` and `u32::MAX` are never returned, occupied `ClientIdTable` IDs (`nodes`, `cameras`, `lights`, `instanced_pools`) are skipped, and exhaustion returns `Err(MojingError::OutOfBounds)` asserting `err.code() == "OUT_OF_BOUNDS"`.
  - `engine_spawn_mesh_and_mesh_options_validates_handles_and_registers_client_id`: verifies `MeshOptions::default()` (`layers = 1`, `visible = true`, shadows enabled), invalid `GeometryKey`/`MaterialKey`/`parent` return `MojingError::InvalidHandle` asserting `err.code() == "INVALID_HANDLE"`, and `id_table.nodes` contains the allocated ID.
  - `engine_spawn_camera_perspective_and_spawn_light_register_in_id_table`: verifies `render_by_client_camera` lookup, degenerate `eye == target` and vertical collinear view return `MojingError::OutOfBounds` (`"OUT_OF_BOUNDS"`), and `LightBuilder::shadow(cfg)` calls `scene.lights.set_shadow_config`.
  - `engine_load_glb_reuses_auto_client_id_without_collision`: verifies `load_glb` returns `GltfImportResult`, allocates in `>= 0x8000_0000` without colliding with prior `spawn_mesh` calls, and never saturates at `u32::MAX`.
- **Green**: Implement hand-written `Scene::default()`, `Engine::alloc_client_id`, `MeshOptions`, `Engine::spawn_mesh`, `Engine::spawn_mesh_with`, `Engine::spawn_camera_perspective`, `Engine::spawn_light`, and `Engine::load_glb`.

---

## Phase 2: Platform-Agnostic Camera Controllers (`mojing-core`)

### Task 2.1 — `OrbitController` (Right-Handed Y-up, Pure `glam`, Zero `Instant`)
- **Files**: `crates/mojing-core/src/scene/controller.rs`, `crates/mojing-core/src/scene/mod.rs`
- **Red Tests**:
  - `orbit_from_look_at_matches_eye_and_handles_degenerate_and_polar_inputs`: verifies normal `eye/target`, `eye == target` fallback, and straight-above pole clamping to `±MAX_PITCH_RAD`.
  - `orbit_pitch_clamped_to_max_pitch_rad` (`±1.553_343` rad = `±89°`).
  - `orbit_zoom_multiplicative_and_respects_min_max_distance`.
  - `orbit_pan_scales_with_distance_and_fov_in_camera_plane`.
  - `orbit_damping_zero_and_non_finite_dt_snap_immediately_and_positive_damping_converges`: verifies `damping <= 0.0 => alpha = 1.0`, `dt = NaN / Inf => snap`, `dt < 0` clamped to `0`, `dt > 0.1` clamped to `0.1`, and yaw never wraps across `±π` during damping.
  - `orbit_apply_to_camera_uses_yxz_euler_preserves_perspective_and_scales_ortho_extents`.
- **Green**: Implement `OrbitController` and `MAX_PITCH_RAD`.

### Task 2.2 — `FlyController` (First-Person WASD/QE + Mouse Look)
- **Files**: `crates/mojing-core/src/scene/controller.rs`
- **Red Tests**:
  - `fly_move_forward_advances_along_negative_z_at_zero_yaw_and_respects_pitch`.
  - `fly_move_right_is_horizontal_and_up_is_world_y`.
  - `fly_pitch_clamped_to_max_pitch_rad_with_positive_pitch_looking_up`.
  - `fly_apply_to_camera_sets_position_and_yxz_orientation_without_mutating_kind`.
- **Green**: Implement `FlyController`.

---

## Phase 3: `OffscreenTarget` & Multi-Viewport / Scissor (`mojing-core` + `mojing-native`)

### Task 3.1 — `OffscreenTarget`, `ViewportRect`, `render_internal` & Target-Aware Picking
- **Files**: `crates/mojing-core/src/renderer/target.rs`, `crates/mojing-core/src/renderer/postprocess.rs`, `crates/mojing-core/src/renderer/mod.rs`, `crates/mojing-native/tests/offscreen_target.rs`
- **Red Tests**:
  - Pure unit tests in `mojing-core`:
    - `viewport_rect_clamped_clips_to_surface_and_returns_none_when_empty`
    - `viewport_rect_rejects_zero_dimensions`
  - GPU integration tests in `crates/mojing-native/tests/offscreen_target.rs` (following Headless GPU Skip Policy):
    - `offscreen_target_rejects_zero_dimensions` (asserts `MojingError::OutOfBounds` / `code() == "OUT_OF_BOUNDS"`)
    - `offscreen_target_inherits_engine_format_and_rejects_mismatch` (asserts `MojingError::BufferLayoutError` / `code() == "BUFFER_LAYOUT_ERROR"`)
    - `offscreen_target_resize_bumps_generation_and_noop_when_unchanged`
    - `render_to_target_does_not_mutate_engine_dimensions_across_multiple_targets`
    - `pick_pixel_sync_for_target_returns_expected_gpu_pick_hit` (`MojingResult<Option<GpuPickHit>>`)
- **Green**: Implement `OffscreenTarget` (with `generation()` and per-target lazy `Option<graph::RenderTargets>`), `ViewportRect`, `ViewportTransients`, `render_internal` (`.take()` borrow split), `Engine::render_to_target`, `Engine::render_to_view_with_viewport` (`LoadOp::Load` + `set_viewport` + `set_scissor_rect` + per-viewport submit), and `Engine::pick_pixel_sync_for_target`.

### Task 3.2 — Aligned RGBA8 Readback, `HeadlessRenderer` Reuse & Golden Image Tests
- **Files**: `crates/mojing-native/src/lib.rs`, `crates/mojing-native/tests/offscreen_target_golden.rs`, `crates/mojing-native/tests/golden/split_viewport_golden.png`
- **Red Tests**:
  - `readback_target_rgba8_handles_unaligned_widths_and_bgra_swizzle` (e.g., `257×133` verifying 256-byte `bytes_per_row` row stripping, plus `Bgra8UnormSrgb` → `RGBA8` channel swizzle and unsupported format `BufferLayoutError` / `"BUFFER_LAYOUT_ERROR"`).
  - `offscreen_target_matches_committed_golden_baseline`: renders the `week2_pbr_grid_ibl` scene into an `OffscreenTarget` (including a dynamic resize `256×256` → baseline dimensions) and compares against committed `week2_pbr_grid_ibl.png` with `GoldenTestConfig { max_channel_diff: 2, max_mismatched_ratio: 0.001 }`.
  - `render_to_view_with_viewport_split_screen_golden`: renders two distinct cameras into left (`0, 0, 256, 256`) and right (`256, 0, 256, 256`) `ViewportRect`s on a single `512×256` target using `ViewportTransients`, verifying neither half clears the other and matching committed baseline `split_viewport_golden.png` within `GoldenTestConfig { max_channel_diff: 4, max_mismatched_ratio: 0.005 }`.
- **Green**: Implement `readback_target_rgba8`, refactor `HeadlessRenderer` to reuse `OffscreenTarget` internally (keeping `engine.resize` + `0×0` no-op semantics), and verify all 6 existing PNG Golden tests + `gpu_picking` + 2 new Golden tests pass 100%.

---

## Phase 4: Optional Native Window Host (`mojing-native`, feature `window`) & Route A `egui`

### Task 4.1 — Feature Gate, `InputState` & Pure Window Helpers
- **Files**: `crates/mojing-native/Cargo.toml`, `crates/mojing/Cargo.toml`, `crates/mojing-native/src/window.rs`
- **Red Tests**:
  - `input_state_tracks_general_keys_just_pressed_drag_motion_and_scroll` (using platform-agnostic `handle_key`, `handle_cursor`, `handle_mouse_button`, `handle_mouse_motion`, `handle_scroll`).
  - `input_state_clears_all_pressed_keys_and_buttons_on_focus_lost` (`handle_focus(false)`).
  - `input_state_clears_per_frame_deltas_on_end_frame`.
  - `select_surface_format_prefers_srgb_and_falls_back_cleanly`.
  - `cargo check -p mojing --target wasm32-unknown-unknown` and `cargo tree -p mojing -e normal --target wasm32-unknown-unknown` confirm zero `winit` / `egui`.
- **Green**: Wire optional `window` feature (`default = []`), `pub use winit;`, `InputState`, `WindowConfig`, and `select_surface_format`.

### Task 4.2 — `SurfaceHost`, `WindowApp` Trait & `run_window_app`
- **Files**: `crates/mojing-native/src/window.rs`, `crates/mojing-native/src/lib.rs`
- **Red Tests**:
  - `surface_host_resize_skips_zero_dimensions_without_reconfiguring` (pure state/dimension guard unit test).
  - `window_app_default_hooks_and_event_consumption_semantics` (mock `WindowApp` verifying `on_window_event` consumption, `render_overlay` default no-op, `FrameContext::request_exit()` / `set_cursor_grab()`, and error return handling).
  - Shared `default_device_descriptor()` parity test between `HeadlessRenderer` and `SurfaceHost`.
- **Green**: Implement `SurfaceHost` (borrowing `engine.device()`, proper display handle, `Timeout`/`Occluded`/`Outdated`/`Lost` handling), `InitContext`, `EventContext`, `FrameContext`, `OverlayContext`, `WindowApp`, and `run_window_app`.

### Task 4.3a — Refactor `examples/desktop_demo.rs`
- **Files**: `crates/mojing-native/examples/desktop_demo.rs`, `crates/mojing-native/Cargo.toml`
- **Red Verification**: Add `[[example]] name = "desktop_demo" required-features = ["window"]` and verify `cargo check -p mojing-native --features window --example desktop_demo` compiles cleanly against the new `WindowApp` + `OrbitController` + `PbrMaterialBuilder` + `LightBuilder` API (~35–50 lines).
- **Green**: Refactor `desktop_demo.rs` to showcase the concise Stage 1 Rust ergonomics.

### Task 4.3b — Add `examples/egui_inspector.rs` (Route A: Pure `egui 0.37` + `egui-winit 0.37` + `EguiWgpuBridge` on `wgpu 31`)
- **Files**: `crates/mojing-native/Cargo.toml` (`[dev-dependencies]`: `egui = "0.37"`, `egui-winit = "0.37"` only — NO `egui-wgpu` / `eframe`), `crates/mojing-native/examples/egui_inspector.rs`
- **Red Tests**:
  - Unit tests inside `egui_inspector.rs` (run via `cargo test -p mojing-native --features window --example egui_inspector`):
    - `egui_scissor_rect_clamps_to_surface_and_skips_empty_clips`
    - `viewport_resize_hysteresis_avoids_jitter_and_commits_on_release`
    - `viewport_texture_rebinds_when_target_generation_increments`
- **Green**: Implement ~250-line self-contained `EguiWgpuBridge` on `wgpu 31` + `egui_inspector.rs` with zero-copy `OffscreenTarget` (`Rgba8UnormSrgb`), `camera.set_aspect`, `viewport_response.drag_delta()`, live PBR/Light/Bloom/Tonemap inspector, and PNG export via `readback_target_rgba8`.

---

## Phase 5: Prelude, Version Bump (`v0.1.2`), Rustdoc & Release Gates

### Task 5.1 — `mojing::prelude`, Crate-Level Rustdoc Tutorials & Doc Tests
- **Files**: `crates/mojing/src/lib.rs`, `crates/mojing-core/src/lib.rs`, `crates/mojing-native/src/lib.rs`
- **Red Tests**:
  - Compile-tested Rustdoc examples (`cargo test --doc --workspace`) covering `mojing::prelude`, `PbrMaterialBuilder`, `LightBuilder`, `OrbitController`, `FlyController`, `OffscreenTarget`, `ViewportRect`, and `WindowApp` (`no_run` for GPU/window setup, runnable assertions for pure math/builders).
- **Green**: Expose `mojing::prelude` and complete zero-warning Rustdoc tutorials.

### Task 5.2 — `v0.1.2` Version Bump, `CHANGELOG.md` / `README.md` & Full Release Gate Verification
- **Files**: `Cargo.toml`, `crates/mojing/Cargo.toml`, `crates/mojing-native/Cargo.toml`, `CHANGELOG.md`, `README.md`
- **Red / Verification Checklist**:
  - Bump workspace version and internal `mojing-core` / `mojing-native` path dependency versions from `0.1.0` to `0.1.2`.
  - Update `CHANGELOG.md` and `README.md` with `v0.1.2` Stage 1 features and quickstart snippets.
  - Run and verify 100% pass across all Constitution §4 gates:
    - `cargo test --workspace`
    - `cargo test --workspace --all-features`
    - `cargo test -p mojing-native --features window --example egui_inspector`
    - `cargo test --doc --workspace`
    - `cargo check -p mojing --target wasm32-unknown-unknown`
    - `cargo check -p mojing-core --target wasm32-unknown-unknown`
    - `cargo check -p mojing --features native`
    - `cargo check -p mojing-native --features window --example desktop_demo`
    - `cargo check --workspace --examples --all-features`
    - `cargo tree -p mojing -e normal --target wasm32-unknown-unknown` (assert zero `winit` / `egui`)
    - `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps`
    - `cargo package --list` across `mojing-core`, `mojing-native`, `mojing`
