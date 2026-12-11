//! Mojing Studio — Native Rust 3D Rendering & Simulation Workbench (Route A: pure `egui 0.37` + `wgpu 31`).
//!
//! Run with:
//! ```bash
//! cargo run -p mojing-studio
//! ```

mod asset_loader;
mod bridge;
mod fonts;
mod i18n;
mod inspector;
mod menu;
mod outliner;
mod picking;
mod theme;
mod widgets;

use std::path::{Path, PathBuf};

use asset_loader::{AssetKind, compute_subtree_bounds, load_asset_from_path, open_asset_dialog};
use bridge::{EguiWgpuBridge, ResizeHysteresis, needs_viewport_rebind};
use egui::{CornerRadius, Margin, RichText, Stroke};
use glam::Vec3;
use i18n::{Locale, StudioSettings, strings};
use inspector::{
    InspectorAction, InspectorTab, RenderEditState, SelectedNodeEdit, render_inspector,
    sync_background_mode,
};
use menu::{MenuAction, NativeMenuBar, render_in_window_menu_bar};
use mojing::MojingResult;
use mojing::geometry::GeometryData;
use mojing::native::window::winit::event::WindowEvent;
use mojing::native::window::{
    EventContext, FrameContext, InitContext, OverlayContext, WindowApp, WindowConfig,
    run_window_app,
};
use mojing::native::{readback_target_rgba8, save_rgba_png};
use mojing::renderer::Engine;
use mojing::renderer::graph::RenderConfig;
use mojing::renderer::shadow::DirectionalShadowConfig;
use mojing::renderer::target::OffscreenTarget;
use mojing::resource::{CameraKey, CullMode, NodeKey, PbrMaterialBuilder};
use mojing::scene::light::{LightBuilder, LightKey, LightKind};
use mojing::scene::{FlyController, OrbitController, Transform};
use outliner::{OutlinerAction, OutlinerState, render_outliner};
use picking::{PickMode, PickTelemetry, perform_pick};
use theme::{
    ACCENT_AMBER, ACCENT_AMBER_DIM, ACCENT_CYAN, BORDER_STRONG, LEFT_PANEL_DEFAULT_W,
    LEFT_PANEL_MAX_W, LEFT_PANEL_MIN_W, RIGHT_PANEL_DEFAULT_W, RIGHT_PANEL_MAX_W,
    RIGHT_PANEL_MIN_W, STATUS_ERR, STATUS_OK, STATUSBAR_HEIGHT, TEXT_MUTED, TEXT_PRIMARY,
    TEXT_SECONDARY, TOOLBAR_HEIGHT, apply_studio_theme, hud_pill_frame, panel_frame,
};
use widgets::{PillAccent, primary_action_button, segmented_pill, toolbar_button};

const VIEWPORT_TEXTURE_ID: egui::TextureId = egui::TextureId::User(0);
const ORBIT_SENSITIVITY_RAD_PER_PX: f32 = 0.005;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum CameraMode {
    #[default]
    Orbit,
    Fly,
}

#[derive(Debug, Clone, Copy)]
enum CameraPreset {
    Perspective,
    Top,
    Front,
    Right,
}

struct StudioApp {
    egui_ctx: egui::Context,
    egui_winit: Option<egui_winit::State>,
    bridge: Option<EguiWgpuBridge>,
    native_menu: Option<NativeMenuBar>,
    primitives: Vec<egui::ClippedPrimitive>,
    pixels_per_point: f32,

    // Preferences & i18n
    settings: StudioSettings,
    settings_open: bool,
    cjk_font_path: Option<&'static str>,

    // 3D viewport & camera controllers
    viewport_target: Option<OffscreenTarget>,
    viewport_bound_gen: Option<u64>,
    hysteresis: ResizeHysteresis,
    camera: Option<CameraKey>,
    sun_light: Option<LightKey>,
    camera_mode: CameraMode,
    orbit: OrbitController,
    fly: FlyController,
    fps_smoothed: f32,

    // Phase A Workbench state: Outliner, Selection, Picking, Asset Drag-Drop
    outliner_state: OutlinerState,
    inspector_tab: InspectorTab,
    selected_node: Option<NodeKey>,
    pick_mode: PickMode,
    last_pick: Option<PickTelemetry>,
    drop_hovering: bool,
    pending_asset_paths: Vec<PathBuf>,

    // Global Render & Environment state
    shadows_enabled: bool,
    render_config: RenderConfig,
    env_intensity: f32,
    env_rotation_deg: f32,
    use_skybox: bool,
    has_hdr_loaded: bool,

    // Status Bar
    status_text: String,
    status_is_error: bool,
}

impl StudioApp {
    fn new() -> Self {
        let settings = StudioSettings::load_default();
        let egui_ctx = egui::Context::default();
        let cjk_font_path = fonts::install_system_cjk_fallback(&egui_ctx);
        apply_studio_theme(&egui_ctx);

        let orbit =
            OrbitController::from_look_at(Vec3::new(0.0, 2.2, 6.0), Vec3::new(0.0, 0.2, 0.0));
        let fly = FlyController::new(Vec3::new(0.0, 2.2, 6.0), 0.0, -0.32);

        Self {
            egui_ctx,
            egui_winit: None,
            bridge: None,
            native_menu: None,
            primitives: Vec::new(),
            pixels_per_point: 1.0,
            settings,
            settings_open: false,
            cjk_font_path,
            viewport_target: None,
            viewport_bound_gen: None,
            hysteresis: ResizeHysteresis { threshold_px: 16 },
            camera: None,
            sun_light: None,
            camera_mode: CameraMode::Orbit,
            orbit,
            fly,
            fps_smoothed: 60.0,
            outliner_state: OutlinerState::default(),
            inspector_tab: InspectorTab::Object,
            selected_node: None,
            pick_mode: PickMode::GpuO1,
            last_pick: None,
            drop_hovering: false,
            pending_asset_paths: Vec::new(),
            shadows_enabled: true,
            render_config: RenderConfig::default(),
            env_intensity: 1.0,
            env_rotation_deg: 0.0,
            use_skybox: false,
            has_hdr_loaded: false,
            status_text: String::new(),
            status_is_error: false,
        }
    }

    fn set_locale(
        &mut self,
        locale: Locale,
        window: &mojing::native::window::winit::window::Window,
    ) {
        if self.settings.locale == locale {
            return;
        }
        self.settings.locale = locale;
        self.settings.save_default();
        window.set_title(strings(locale).window_title);
        if let Some(menu) = &self.native_menu {
            menu.update_locale(locale);
        }
    }

    fn set_status(&mut self, msg: impl Into<String>, is_error: bool) {
        self.status_text = msg.into();
        self.status_is_error = is_error;
    }

    /// Populates (or resets) the default showcase scene: double-sided studio ground + Hero Gold Sphere.
    fn populate_default_scene(&mut self, engine: &mut Engine) -> MojingResult<()> {
        let existing: Vec<NodeKey> = engine.scene.nodes.keys().collect();
        for key in existing {
            engine.scene.destroy_node(key);
        }

        let floor_geo = engine.create_geometry(&GeometryData::plane(18.0, 18.0, 1, 1));
        let floor_mat = engine.create_pbr_material(
            PbrMaterialBuilder::new()
                .base_color([0.14, 0.17, 0.23, 1.0])
                .metallic(0.08)
                .roughness(0.75)
                .cull_mode(CullMode::None)
                .build(),
        );
        let floor_node = engine.spawn_mesh(
            floor_geo,
            floor_mat,
            Transform::from_position(Vec3::new(0.0, -1.2, 0.0))
                .with_rotation(glam::Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
        )?;
        engine
            .scene
            .set_node_name(floor_node, Some("Studio Ground (Double-Sided)".into()));

        let sphere_geo = engine.create_geometry(&GeometryData::sphere(1.05, 48, 32));
        let hero_mat = engine.create_pbr_material(
            PbrMaterialBuilder::new()
                .base_color([0.95, 0.65, 0.18, 1.0])
                .metallic(0.90)
                .roughness(0.20)
                .build(),
        );
        let sphere_node = engine.spawn_mesh(
            sphere_geo,
            hero_mat,
            Transform::from_position(Vec3::new(0.0, 0.2, 0.0)),
        )?;
        engine
            .scene
            .set_node_name(sphere_node, Some("Hero Gold Sphere".into()));

        self.selected_node = Some(sphere_node);
        self.last_pick = None;
        self.orbit =
            OrbitController::from_look_at(Vec3::new(0.0, 2.2, 6.0), Vec3::new(0.0, 0.2, 0.0));
        self.camera_mode = CameraMode::Orbit;
        Ok(())
    }

    fn focus_on_bounds(&mut self, center: Vec3, radius: f32) {
        let dist = (radius * 2.8).clamp(1.2, 500.0);
        self.orbit = OrbitController::new(center, dist, 0.45, 0.32);
        self.camera_mode = CameraMode::Orbit;
    }

    fn focus_node(&mut self, engine: &mut Engine, target_node: Option<NodeKey>) {
        engine.scene.update_world_matrices();
        let seeds: Vec<NodeKey> = match target_node {
            Some(k) => vec![k],
            None => engine.scene.nodes.keys().collect(),
        };
        if let Some((center, radius)) = compute_subtree_bounds(engine, &seeds) {
            self.focus_on_bounds(center, radius);
        }
    }

    fn apply_camera_preset(&mut self, preset: CameraPreset) {
        let target = self.orbit.target;
        let dist = self.orbit.distance.max(1.0);
        self.orbit = match preset {
            CameraPreset::Perspective => OrbitController::new(target, dist, 0.55, 0.36),
            CameraPreset::Top => OrbitController::new(target, dist, 0.0, 1.48),
            CameraPreset::Front => OrbitController::new(target, dist, 0.0, 0.0),
            CameraPreset::Right => {
                OrbitController::new(target, dist, std::f32::consts::FRAC_PI_2, 0.0)
            }
        };
        self.camera_mode = CameraMode::Orbit;
    }

    fn switch_camera_mode(&mut self, next: CameraMode) {
        if self.camera_mode == next {
            return;
        }
        match next {
            CameraMode::Fly => {
                let eye = self.orbit.eye();
                let dir = (self.orbit.target - eye).normalize_or_zero();
                let yaw = (-dir.x).atan2(-dir.z);
                let pitch = dir.y.clamp(-0.99, 0.99).asin();
                self.fly = FlyController::new(eye, yaw, pitch);
            }
            CameraMode::Orbit => {
                let target = self.fly.position + self.fly.forward() * 5.0;
                self.orbit = OrbitController::from_look_at(self.fly.position, target);
            }
        }
        self.camera_mode = next;
    }

    fn process_asset_path(&mut self, engine: &mut Engine, path: &Path) {
        match load_asset_from_path(engine, path) {
            Ok(report) => match report.kind {
                AssetKind::Glb => {
                    let count = report.imported_nodes.len();
                    if let Some(&first_node) = report.imported_nodes.first() {
                        self.selected_node = Some(first_node);
                    }
                    if let Some((center, radius)) = report.focus_bounds {
                        self.focus_on_bounds(center, radius);
                    }
                    self.inspector_tab = InspectorTab::Object;
                    self.set_status(
                        format!("Loaded {} ({count} nodes)", report.display_name),
                        false,
                    );
                }
                AssetKind::Hdr => {
                    self.has_hdr_loaded = true;
                    self.use_skybox = true;
                    self.inspector_tab = InspectorTab::Render;
                    self.set_status(format!("Loaded HDR IBL: {}", report.display_name), false);
                }
                AssetKind::Unsupported(_) => {}
            },
            Err(err) => {
                self.set_status(err, true);
            }
        }
    }
}

impl WindowApp for StudioApp {
    fn init(&mut self, ctx: &mut InitContext<'_>) -> MojingResult<()> {
        let t = strings(self.settings.locale);
        ctx.window.set_title(t.window_title);
        self.native_menu = Some(NativeMenuBar::init(self.settings.locale));

        self.egui_winit = Some(egui_winit::State::new(
            self.egui_ctx.clone(),
            egui::ViewportId::ROOT,
            ctx.window,
            Some(ctx.scale_factor as f32),
            None,
            None,
        ));
        let mut bridge = EguiWgpuBridge::new(ctx.engine.device(), ctx.surface_format);

        let target = OffscreenTarget::new(ctx.engine, 900, 680)?;
        bridge.bind_user_texture(ctx.engine.device(), VIEWPORT_TEXTURE_ID, target.view());
        self.viewport_bound_gen = Some(target.generation());
        self.viewport_target = Some(target);
        self.bridge = Some(bridge);

        ctx.engine.set_render_config(self.render_config);
        sync_background_mode(ctx.engine, self.use_skybox);

        let cam_key = ctx.engine.spawn_camera_perspective(
            45f32.to_radians(),
            900.0 / 680.0,
            0.05,
            50_000.0,
            self.orbit.eye(),
            self.orbit.target,
        )?;
        self.camera = Some(cam_key);

        let sun = ctx.engine.spawn_light(
            LightBuilder::directional([0.55, 0.85, 0.45])
                .color([1.0, 0.96, 0.9])
                .intensity(3.0)
                .shadow(DirectionalShadowConfig::default())
                .build(),
        )?;
        self.sun_light = Some(sun);

        self.populate_default_scene(ctx.engine)?;
        Ok(())
    }

    fn on_window_event(&mut self, ctx: &mut EventContext<'_>, event: &WindowEvent) -> bool {
        match event {
            WindowEvent::HoveredFile(_) => {
                self.drop_hovering = true;
            }
            WindowEvent::HoveredFileCancelled => {
                self.drop_hovering = false;
            }
            WindowEvent::DroppedFile(path) => {
                self.drop_hovering = false;
                self.pending_asset_paths.push(path.clone());
                return true;
            }
            _ => {}
        }
        if let Some(egui_winit) = &mut self.egui_winit {
            egui_winit.on_window_event(ctx.window, event).consumed
        } else {
            false
        }
    }

    fn update(&mut self, ctx: &mut FrameContext<'_>) -> MojingResult<Option<CameraKey>> {
        if self.egui_winit.is_none() {
            return Ok(None);
        }

        // Smooth FPS readout for the HUD capsule
        if ctx.dt > 0.0001 {
            let instant_fps = (1.0 / ctx.dt).clamp(1.0, 240.0);
            self.fps_smoothed = self.fps_smoothed * 0.90 + instant_fps * 0.10;
        }

        // Process any drag-and-dropped files queued since last frame
        let dropped = std::mem::take(&mut self.pending_asset_paths);
        for path in dropped {
            self.process_asset_path(ctx.engine, &path);
        }

        // Guard against stale selection if a node was destroyed
        if let Some(sel) = self.selected_node
            && !ctx.engine.scene.nodes.contains_key(sel)
        {
            self.selected_node = None;
        }

        let mut actions = self
            .native_menu
            .as_ref()
            .map(NativeMenuBar::poll_actions)
            .unwrap_or_default();

        // Snapshot selected node editable state before entering egui closure
        let mut selected_edit = self
            .selected_node
            .and_then(|k| SelectedNodeEdit::from_engine(ctx.engine, k));

        let raw_input = self
            .egui_winit
            .as_mut()
            .expect("egui_winit initialized")
            .take_egui_input(ctx.window);

        let mut desired_viewport_px = None::<(u32, u32)>;
        let mut viewport_click_px = None::<(u32, u32)>;
        let mut viewport_drag = egui::Vec2::ZERO;
        let mut viewport_pan = egui::Vec2::ZERO;
        let mut viewport_scroll_y = 0.0f32;
        let mut viewport_height_pts = 680.0f32;
        let mut pointer_down = false;
        let mut fly_axes = (0.0f32, 0.0f32, 0.0f32);
        let mut fly_boost = false;

        let mut open_asset_requested = false;
        let mut reset_scene_requested = false;
        let mut export_png_requested = false;
        let mut camera_preset_requested = None::<CameraPreset>;
        let mut next_camera_mode = self.camera_mode;
        let mut next_locale = self.settings.locale;
        let mut outliner_actions = Vec::<OutlinerAction>::new();
        let mut inspector_actions = Vec::<InspectorAction>::new();
        let mut shortcut_focus = false;
        let mut shortcut_toggle_vis = false;

        let t = strings(self.settings.locale);
        let cjk_loaded = self.cjk_font_path.is_some();
        let node_count = ctx.engine.scene.nodes.len();
        let target_dims = self
            .viewport_target
            .as_ref()
            .map(|tgt| tgt.dimensions())
            .unwrap_or((900, 680));

        let mut full_output = self.egui_ctx.run_ui(raw_input, |ui| {
            let egui_ctx = ui.ctx().clone();
            pointer_down = egui_ctx.input(|i| i.pointer.any_down());
            let wants_kb = egui_ctx.egui_wants_keyboard_input();

            // Global shortcuts: Cmd/Ctrl+, (Settings) and Cmd/Ctrl+O (Open Asset)
            if egui_ctx.input_mut(|i| {
                i.consume_shortcut(&egui::KeyboardShortcut::new(
                    egui::Modifiers::COMMAND,
                    egui::Key::Comma,
                ))
            }) {
                self.settings_open = true;
            }
            if egui_ctx.input_mut(|i| {
                i.consume_shortcut(&egui::KeyboardShortcut::new(
                    egui::Modifiers::COMMAND,
                    egui::Key::O,
                ))
            }) {
                open_asset_requested = true;
            }
            if !wants_kb {
                if egui_ctx.input(|i| i.key_pressed(egui::Key::F)) {
                    shortcut_focus = true;
                }
                if egui_ctx.input(|i| i.key_pressed(egui::Key::H)) {
                    shortcut_toggle_vis = true;
                }
                if self.camera_mode == CameraMode::Fly {
                    egui_ctx.input(|i| {
                        let fwd = (i.key_down(egui::Key::W) as i32
                            - i.key_down(egui::Key::S) as i32)
                            as f32;
                        let right = (i.key_down(egui::Key::D) as i32
                            - i.key_down(egui::Key::A) as i32)
                            as f32;
                        let up = (i.key_down(egui::Key::E) as i32
                            - i.key_down(egui::Key::Q) as i32)
                            as f32;
                        fly_axes = (fwd, right, up);
                        fly_boost = i.modifiers.shift;
                    });
                }
            }

            // Windows/Linux top menu bar (no-op on macOS, which uses native NSMenu)
            render_in_window_menu_bar(ui, self.settings.locale, &mut actions);

            // Zone 1: Top Action Toolbar (36px)
            egui::Panel::top("studio_toolbar")
                .exact_size(TOOLBAR_HEIGHT)
                .frame(panel_frame(Margin::symmetric(10, 5)))
                .show(ui, |ui| {
                    ui.horizontal_centered(|ui| {
                        if primary_action_button(ui, t.btn_open_asset).clicked() {
                            open_asset_requested = true;
                        }
                        if toolbar_button(ui, t.btn_reset_scene).clicked() {
                            reset_scene_requested = true;
                        }
                        ui.separator();

                        // Camera mode pills (`Orbit` | `Fly`)
                        if segmented_pill(
                            ui,
                            next_camera_mode == CameraMode::Orbit,
                            t.mode_orbit,
                            PillAccent::Amber,
                        )
                        .clicked()
                        {
                            next_camera_mode = CameraMode::Orbit;
                        }
                        if segmented_pill(
                            ui,
                            next_camera_mode == CameraMode::Fly,
                            t.mode_fly,
                            PillAccent::Amber,
                        )
                        .clicked()
                        {
                            next_camera_mode = CameraMode::Fly;
                        }
                        ui.separator();

                        // Dual-track picking mode pills (`GPU O(1)` | `CPU BVH`)
                        if segmented_pill(
                            ui,
                            self.pick_mode == PickMode::GpuO1,
                            t.pick_gpu,
                            PillAccent::Cyan,
                        )
                        .clicked()
                        {
                            self.pick_mode = PickMode::GpuO1;
                        }
                        if segmented_pill(
                            ui,
                            self.pick_mode == PickMode::CpuBvh,
                            t.pick_cpu,
                            PillAccent::Cyan,
                        )
                        .clicked()
                        {
                            self.pick_mode = PickMode::CpuBvh;
                        }

                        // Right-aligned export + settings
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if toolbar_button(ui, t.menu_settings).clicked() {
                                self.settings_open = true;
                            }
                            if toolbar_button(ui, t.btn_export_png).clicked() {
                                export_png_requested = true;
                            }
                        });
                    });
                });

            // Zone 5: Bottom Status Bar (24px)
            egui::Panel::bottom("studio_statusbar")
                .exact_size(STATUSBAR_HEIGHT)
                .frame(panel_frame(Margin::symmetric(10, 3)))
                .show(ui, |ui| {
                    ui.horizontal_centered(|ui| {
                        let dot_col = if self.status_is_error {
                            STATUS_ERR
                        } else {
                            STATUS_OK
                        };
                        ui.label(RichText::new("●").size(9.0).color(dot_col));
                        let msg = if self.status_text.is_empty() {
                            t.status_ready
                        } else {
                            self.status_text.as_str()
                        };
                        let msg_col = if self.status_is_error {
                            STATUS_ERR
                        } else {
                            TEXT_SECONDARY
                        };
                        ui.label(RichText::new(msg).size(11.0).color(msg_col));

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(RichText::new(t.status_shortcuts).size(10.5).color(TEXT_MUTED));
                        });
                    });
                });

            // Zone 2: Left Docked Scene Outliner (256px default)
            egui::Panel::left("studio_outliner")
                .resizable(true)
                .default_size(LEFT_PANEL_DEFAULT_W)
                .size_range(LEFT_PANEL_MIN_W..=LEFT_PANEL_MAX_W)
                .frame(panel_frame(Margin::same(10)))
                .show(ui, |ui| {
                    outliner_actions = render_outliner(
                        ui,
                        &ctx.engine.scene,
                        self.selected_node,
                        &mut self.outliner_state,
                        t,
                    );
                });

            // Zone 4: Right Docked Dynamic Inspector (308px default)
            egui::Panel::right("studio_inspector")
                .resizable(true)
                .default_size(RIGHT_PANEL_DEFAULT_W)
                .size_range(RIGHT_PANEL_MIN_W..=RIGHT_PANEL_MAX_W)
                .frame(panel_frame(Margin::same(10)))
                .show(ui, |ui| {
                    let mut render_state = RenderEditState {
                        shadows_enabled: &mut self.shadows_enabled,
                        render_config: &mut self.render_config,
                        env_intensity: &mut self.env_intensity,
                        env_rotation_deg: &mut self.env_rotation_deg,
                        use_skybox: &mut self.use_skybox,
                        has_hdr_loaded: self.has_hdr_loaded,
                    };
                    inspector_actions = render_inspector(
                        ui,
                        &mut self.inspector_tab,
                        &mut selected_edit,
                        &mut render_state,
                        t,
                    );
                });

            // Zone 3: Central 3D Viewport + Floating HUD Capsules + Drag-Drop Overlay
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE.fill(theme::L0_CANVAS))
                .show(ui, |ui| {
                    let avail = ui.available_size();
                    let ppp = egui_ctx.pixels_per_point();
                    let px_w = (avail.x * ppp).round().max(1.0) as u32;
                    let px_h = (avail.y * ppp).round().max(1.0) as u32;
                    desired_viewport_px = Some((px_w, px_h));
                    viewport_height_pts = avail.y.max(1.0);

                    let response = ui.add(
                        egui::Image::new(egui::load::SizedTexture::new(VIEWPORT_TEXTURE_ID, avail))
                            .sense(egui::Sense::click_and_drag()),
                    );
                    let vp_rect = response.rect;

                    // Zero-conflict input arbitration: click picks, drag orbits/looks
                    if response.clicked_by(egui::PointerButton::Primary)
                        && let Some(pos) = response.interact_pointer_pos()
                    {
                        let local_x = ((pos.x - vp_rect.min.x) * ppp).round().max(0.0) as u32;
                        let local_y = ((pos.y - vp_rect.min.y) * ppp).round().max(0.0) as u32;
                        viewport_click_px = Some((
                            local_x.min(target_dims.0.saturating_sub(1)),
                            local_y.min(target_dims.1.saturating_sub(1)),
                        ));
                    } else if response.dragged_by(egui::PointerButton::Primary) {
                        viewport_drag = response.drag_delta();
                    } else if response.dragged_by(egui::PointerButton::Secondary) {
                        viewport_pan = response.drag_delta();
                    }
                    if response.hovered() {
                        viewport_scroll_y = egui_ctx.input(|i| i.smooth_scroll_delta.y);
                    }

                    // Top-Left HUD Capsule: Backend · FPS · Nodes · Resolution
                    egui::Area::new(egui::Id::unique("hud_top_left"))
                        .fixed_pos(vp_rect.min + egui::vec2(12.0, 12.0))
                        .interactable(false)
                        .show(&egui_ctx, |ui| {
                            hud_pill_frame().show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("●").size(8.5).color(STATUS_OK));
                                    let telemetry = format!(
                                        "{:.1} FPS · {} nodes · {}×{}",
                                        self.fps_smoothed, node_count, target_dims.0, target_dims.1
                                    );
                                    ui.label(
                                        RichText::new(telemetry)
                                            .size(11.0)
                                            .monospace()
                                            .color(TEXT_SECONDARY),
                                    );
                                });
                            });
                        });

                    // Top-Right HUD Capsule: Quick Camera Presets
                    egui::Area::new(egui::Id::unique("hud_top_right"))
                        .anchor(egui::Align2::RIGHT_TOP, egui::vec2(0.0, 0.0))
                        .fixed_pos(egui::pos2(vp_rect.max.x - 12.0, vp_rect.min.y + 12.0))
                        .show(&egui_ctx, |ui| {
                            hud_pill_frame().show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    if segmented_pill(ui, false, "Persp", PillAccent::Amber)
                                        .clicked()
                                    {
                                        camera_preset_requested = Some(CameraPreset::Perspective);
                                    }
                                    if segmented_pill(ui, false, "Top", PillAccent::Amber).clicked()
                                    {
                                        camera_preset_requested = Some(CameraPreset::Top);
                                    }
                                    if segmented_pill(ui, false, "Front", PillAccent::Amber)
                                        .clicked()
                                    {
                                        camera_preset_requested = Some(CameraPreset::Front);
                                    }
                                    if segmented_pill(ui, false, "Right", PillAccent::Amber)
                                        .clicked()
                                    {
                                        camera_preset_requested = Some(CameraPreset::Right);
                                    }
                                    if segmented_pill(ui, false, "F", PillAccent::Cyan).clicked() {
                                        shortcut_focus = true;
                                    }
                                });
                            });
                        });

                    // Bottom-Left HUD Capsule: Dual-Track Pick Telemetry
                    if let Some(pick) = &self.last_pick {
                        egui::Area::new(egui::Id::unique("hud_pick_telemetry"))
                            .fixed_pos(egui::pos2(vp_rect.min.x + 12.0, vp_rect.max.y - 38.0))
                            .interactable(false)
                            .show(&egui_ctx, |ui| {
                                hud_pill_frame().show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        let mode_tag = match pick.mode {
                                            PickMode::GpuO1 => "GPU O(1)",
                                            PickMode::CpuBvh => "CPU BVH",
                                        };
                                        ui.label(
                                            RichText::new(mode_tag)
                                                .size(11.0)
                                                .strong()
                                                .monospace()
                                                .color(ACCENT_CYAN),
                                        );
                                        let detail = if pick.hit_node.is_some() {
                                            format!(
                                                "Hit: {} · {:.2}m · ({:.2}, {:.2}, {:.2}) · {:.2}ms",
                                                pick.hit_name,
                                                pick.distance,
                                                pick.world_pos.x,
                                                pick.world_pos.y,
                                                pick.world_pos.z,
                                                pick.elapsed_ms
                                            )
                                        } else {
                                            format!("Miss · {:.2}ms", pick.elapsed_ms)
                                        };
                                        ui.label(
                                            RichText::new(detail)
                                                .size(11.0)
                                                .monospace()
                                                .color(TEXT_PRIMARY),
                                        );
                                    });
                                });
                            });
                    }

                    // Drag-and-Drop Overlay over the 3D Viewport
                    if self.drop_hovering {
                        let painter = ui.painter();
                        painter.rect_filled(
                            vp_rect,
                            CornerRadius::ZERO,
                            egui::Color32::from_rgba_premultiplied(7, 10, 16, 195),
                        );
                        let inner = vp_rect.shrink(18.0);
                        painter.rect_stroke(
                            inner,
                            CornerRadius::same(10),
                            Stroke::new(2.0, ACCENT_AMBER),
                            egui::StrokeKind::Inside,
                        );
                        painter.text(
                            vp_rect.center() - egui::vec2(0.0, 10.0),
                            egui::Align2::CENTER_CENTER,
                            t.drop_overlay_title,
                            egui::FontId::proportional(16.0),
                            ACCENT_AMBER,
                        );
                        painter.text(
                            vp_rect.center() + egui::vec2(0.0, 14.0),
                            egui::Align2::CENTER_CENTER,
                            t.drop_overlay_hint,
                            egui::FontId::proportional(12.0),
                            TEXT_SECONDARY,
                        );
                    }
                });

            // Unified Settings Modal (`⌘,` or Settings button)
            let mut open = self.settings_open;
            if open {
                egui::Window::new(t.settings_title)
                    .open(&mut open)
                    .collapsible(false)
                    .resizable(false)
                    .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
                    .show(&egui_ctx, |ui| {
                        ui.set_min_width(340.0);
                        ui.label(
                            RichText::new(t.settings_language_heading)
                                .size(13.0)
                                .strong()
                                .color(TEXT_PRIMARY),
                        );
                        ui.label(
                            RichText::new(t.settings_language_desc)
                                .size(11.5)
                                .color(TEXT_SECONDARY),
                        );
                        ui.add_space(8.0);
                        for loc in Locale::ALL {
                            let active = next_locale == loc;
                            let (fill, stroke) = if active {
                                (ACCENT_AMBER_DIM, Stroke::new(1.0, ACCENT_AMBER))
                            } else {
                                (theme::L0_CANVAS, Stroke::new(1.0, BORDER_STRONG))
                            };
                            egui::Frame::NONE
                                .fill(fill)
                                .stroke(stroke)
                                .corner_radius(CornerRadius::same(6))
                                .inner_margin(Margin::symmetric(10, 7))
                                .show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.radio_value(&mut next_locale, loc, loc.native_label());
                                });
                            ui.add_space(4.0);
                        }
                        ui.add_space(6.0);
                        ui.separator();
                        ui.label(
                            RichText::new(if cjk_loaded {
                                t.settings_font_loaded
                            } else {
                                t.settings_font_fallback
                            })
                            .size(11.0)
                            .color(TEXT_MUTED),
                        );
                        ui.label(
                            RichText::new(t.settings_saved_hint)
                                .size(11.0)
                                .color(TEXT_MUTED),
                        );
                        ui.add_space(8.0);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if toolbar_button(ui, t.btn_close).clicked() {
                                self.settings_open = false;
                            }
                        });
                    });
                if !open {
                    self.settings_open = false;
                }
            }
        });

        self.egui_winit
            .as_mut()
            .expect("egui_winit initialized")
            .handle_platform_output(ctx.window, full_output.platform_output);

        // Process menu actions
        for action in actions {
            match action {
                MenuAction::OpenAsset => open_asset_requested = true,
                MenuAction::OpenSettings => self.settings_open = true,
                MenuAction::ExportPng => export_png_requested = true,
                MenuAction::SetLocale(loc) => next_locale = loc,
                MenuAction::Quit => ctx.request_exit(),
            }
        }
        self.set_locale(next_locale, ctx.window);

        self.pixels_per_point = full_output.pixels_per_point;
        if let Some(bridge) = &mut self.bridge {
            bridge.apply_textures_delta(
                ctx.engine.device(),
                ctx.engine.queue(),
                full_output.textures_delta,
            );
        } else {
            full_output.textures_delta.clear();
        }
        self.primitives = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);

        // Apply Outliner actions
        for act in outliner_actions {
            match act {
                OutlinerAction::Select(key) => {
                    self.selected_node = Some(key);
                    self.inspector_tab = InspectorTab::Object;
                }
                OutlinerAction::Focus(key) => {
                    self.selected_node = Some(key);
                    self.focus_node(ctx.engine, Some(key));
                }
                OutlinerAction::ToggleVisibility(key) => {
                    if let Some(node) = ctx.engine.scene.nodes.get_mut(key) {
                        node.visible_self = !node.visible_self;
                        node.dirty = true;
                    }
                }
            }
        }

        // Apply Inspector node Transform & PBR edits
        if let Some(edit) = &selected_edit {
            edit.apply_to_engine(ctx.engine);
        }
        for act in inspector_actions {
            match act {
                InspectorAction::FocusSelected => shortcut_focus = true,
            }
        }
        if shortcut_toggle_vis
            && let Some(key) = self.selected_node
            && let Some(node) = ctx.engine.scene.nodes.get_mut(key)
        {
            node.visible_self = !node.visible_self;
            node.dirty = true;
        }
        if shortcut_focus {
            self.focus_node(ctx.engine, self.selected_node);
        }

        // Open Asset dialog or Reset Scene
        if open_asset_requested && let Some(path) = open_asset_dialog() {
            self.process_asset_path(ctx.engine, &path);
        }
        if reset_scene_requested {
            self.populate_default_scene(ctx.engine)?;
            self.set_status("Scene reset to default studio stage", false);
        }

        // Apply global environment, shadows & render graph state
        ctx.engine.scene.environment_intensity = self.env_intensity;
        ctx.engine.scene.environment_rotation = self.env_rotation_deg.to_radians();
        sync_background_mode(ctx.engine, self.use_skybox);
        if let Some(sun_key) = self.sun_light
            && let Some(rec) = ctx.engine.scene.lights.get_mut(sun_key)
            && let LightKind::Directional { cast_shadow, .. } = &mut rec.kind
        {
            *cast_shadow = self.shadows_enabled;
        }
        ctx.engine.set_render_config(self.render_config);

        // Camera Mode & Preset updates
        self.switch_camera_mode(next_camera_mode);
        if let Some(preset) = camera_preset_requested {
            self.apply_camera_preset(preset);
        }

        match self.camera_mode {
            CameraMode::Orbit => {
                if viewport_drag != egui::Vec2::ZERO {
                    self.orbit.orbit(
                        -viewport_drag.x * ORBIT_SENSITIVITY_RAD_PER_PX,
                        viewport_drag.y * ORBIT_SENSITIVITY_RAD_PER_PX,
                    );
                }
                if viewport_pan != egui::Vec2::ZERO {
                    let fov_y = self
                        .camera
                        .and_then(|k| ctx.engine.scene.cameras.get(k))
                        .and_then(|cam| match cam.kind {
                            mojing::scene::CameraKind::Perspective { fov_y_rad, .. } => {
                                Some(fov_y_rad)
                            }
                            _ => None,
                        })
                        .unwrap_or(45f32.to_radians());
                    self.orbit
                        .pan(viewport_pan.x, viewport_pan.y, fov_y, viewport_height_pts);
                }
                if viewport_scroll_y.abs() > 0.0 {
                    self.orbit.zoom(viewport_scroll_y / 32.0);
                }
                self.orbit.update(ctx.dt);
            }
            CameraMode::Fly => {
                if viewport_drag != egui::Vec2::ZERO {
                    self.fly.look(
                        -viewport_drag.x * ORBIT_SENSITIVITY_RAD_PER_PX,
                        -viewport_drag.y * ORBIT_SENSITIVITY_RAD_PER_PX,
                    );
                }
                self.fly
                    .set_speed_multiplier(if fly_boost { 3.0 } else { 1.0 });
                self.fly
                    .move_local(fly_axes.0, fly_axes.1, fly_axes.2, ctx.dt);
            }
        }

        // Resize OffscreenTarget with hysteresis & render 3D viewport
        if let (Some(target), Some(desired)) = (&mut self.viewport_target, desired_viewport_px) {
            if let Some((nw, nh)) = self.hysteresis.desired_resize(
                (target.width(), target.height()),
                desired,
                pointer_down,
            ) {
                let _ = target.resize(ctx.engine.device(), nw, nh)?;
            }
            if needs_viewport_rebind(self.viewport_bound_gen, target.generation())
                && let Some(bridge) = &mut self.bridge
            {
                bridge.bind_user_texture(ctx.engine.device(), VIEWPORT_TEXTURE_ID, target.view());
                self.viewport_bound_gen = Some(target.generation());
            }
            if let Some(cam_key) = self.camera {
                if let Some(cam) = ctx.engine.scene.cameras.get_mut(cam_key) {
                    cam.set_aspect(target.width() as f32 / target.height() as f32);
                    match self.camera_mode {
                        CameraMode::Orbit => self.orbit.apply_to_camera(cam),
                        CameraMode::Fly => self.fly.apply_to_camera(cam),
                    }
                }
                ctx.engine
                    .render_to_target(target, cam_key, ctx.elapsed_secs)?;

                // Dual-Track 3D Picking on clean viewport click
                if let Some((px_x, px_y)) = viewport_click_px
                    && let Some(telemetry) = perform_pick(
                        ctx.engine,
                        target,
                        cam_key,
                        px_x,
                        px_y,
                        self.pick_mode,
                        ctx.elapsed_secs,
                    )
                {
                    if let Some(hit_key) = telemetry.hit_node {
                        self.selected_node = Some(hit_key);
                        self.inspector_tab = InspectorTab::Object;
                    }
                    self.last_pick = Some(telemetry);
                }
            }
        }

        // One-click 1280×720 PNG export
        if export_png_requested && let Some(cam_key) = self.camera {
            let mut export_target = OffscreenTarget::new(ctx.engine, 1280, 720)?;
            if let Some(cam) = ctx.engine.scene.cameras.get_mut(cam_key) {
                cam.set_aspect(1280.0 / 720.0);
            }
            ctx.engine
                .render_to_target(&mut export_target, cam_key, ctx.elapsed_secs)?;
            let rgba = readback_target_rgba8(ctx.engine, &export_target)?;
            let out_path = Path::new("mojing_studio_export.png");
            save_rgba_png(out_path, 1280, 720, &rgba);
            let t_now = strings(self.settings.locale);
            self.set_status(
                format!(
                    "{} {} (1280×720)",
                    t_now.status_saved_prefix,
                    out_path.display()
                ),
                false,
            );
        }

        Ok(None)
    }

    fn render_overlay(&mut self, ctx: &mut OverlayContext<'_>) -> MojingResult<()> {
        if let Some(bridge) = &mut self.bridge {
            bridge.render(ctx, &self.primitives, self.pixels_per_point);
            bridge.free_pending_textures();
        }
        Ok(())
    }
}

fn main() -> MojingResult<()> {
    let app = StudioApp::new();
    let initial_title = strings(app.settings.locale).window_title;
    run_window_app(
        WindowConfig {
            title: initial_title.into(),
            width: 1440,
            height: 900,
            ..Default::default()
        },
        app,
    )
}
