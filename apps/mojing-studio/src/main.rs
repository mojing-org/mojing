//! Mojing Studio — Native Rust 3D Inspector & Studio Client (Route A: pure `egui 0.37` + `wgpu 31`).
//!
//! Run with:
//! ```bash
//! cargo run -p mojing-studio
//! ```

mod bridge;
mod fonts;
mod i18n;
mod menu;

use std::path::Path;

use bridge::{EguiWgpuBridge, ResizeHysteresis, needs_viewport_rebind};
use glam::Vec3;
use i18n::{Locale, StudioSettings, strings};
use menu::{MenuAction, NativeMenuBar, render_in_window_menu_bar};
use mojing::MojingResult;
use mojing::geometry::GeometryData;
use mojing::native::window::winit::event::WindowEvent;
use mojing::native::window::{
    EventContext, FrameContext, InitContext, OverlayContext, WindowApp, WindowConfig,
    run_window_app,
};
use mojing::native::{readback_target_rgba8, save_rgba_png};
use mojing::renderer::graph::{RenderConfig, ToneMappingMode};
use mojing::renderer::shadow::DirectionalShadowConfig;
use mojing::renderer::target::OffscreenTarget;
use mojing::resource::{CameraKey, CullMode, MaterialKey, PbrMaterialBuilder};
use mojing::scene::light::{LightBuilder, LightKey, LightKind};
use mojing::scene::{OrbitController, Transform};

const VIEWPORT_TEXTURE_ID: egui::TextureId = egui::TextureId::User(0);
const ORBIT_SENSITIVITY_RAD_PER_PX: f32 = 0.005;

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

    // 3D viewport & scene handles
    viewport_target: Option<OffscreenTarget>,
    viewport_bound_gen: Option<u64>,
    hysteresis: ResizeHysteresis,
    camera: Option<CameraKey>,
    hero_mat: Option<MaterialKey>,
    sun_light: Option<LightKey>,
    orbit: OrbitController,

    // Live Inspector state
    base_color: [f32; 3],
    metallic: f32,
    roughness: f32,
    emissive: f32,
    shadows_enabled: bool,
    render_config: RenderConfig,
    export_status: String,
}

impl StudioApp {
    fn new() -> Self {
        let settings = StudioSettings::load_default();
        let egui_ctx = egui::Context::default();
        let cjk_font_path = fonts::install_system_cjk_fallback(&egui_ctx);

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
            hero_mat: None,
            sun_light: None,
            orbit: OrbitController::from_look_at(
                Vec3::new(0.0, 2.4, 6.2),
                Vec3::new(0.0, 0.2, 0.0),
            ),
            base_color: [0.95, 0.72, 0.28],
            metallic: 0.90,
            roughness: 0.22,
            emissive: 0.0,
            shadows_enabled: true,
            render_config: RenderConfig::default(),
            export_status: String::new(),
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
        ctx.engine.scene.background =
            mojing::scene::BackgroundMode::Solid([0.035, 0.045, 0.072, 1.0]);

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

        let floor_geo = ctx
            .engine
            .create_geometry(&GeometryData::plane(18.0, 18.0, 1, 1));
        let floor_mat = ctx.engine.create_pbr_material(
            PbrMaterialBuilder::new()
                .base_color([0.16, 0.19, 0.25, 1.0])
                .metallic(0.08)
                .roughness(0.75)
                .cull_mode(CullMode::None)
                .build(),
        );
        ctx.engine.spawn_mesh(
            floor_geo,
            floor_mat,
            Transform::from_position(Vec3::new(0.0, -1.2, 0.0))
                .with_rotation(glam::Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2)),
        )?;

        let sphere_geo = ctx
            .engine
            .create_geometry(&GeometryData::sphere(1.05, 48, 32));
        let hero_mat = ctx.engine.create_pbr_material(
            PbrMaterialBuilder::new()
                .base_color([
                    self.base_color[0],
                    self.base_color[1],
                    self.base_color[2],
                    1.0,
                ])
                .metallic(self.metallic)
                .roughness(self.roughness)
                .build(),
        );
        self.hero_mat = Some(hero_mat);
        ctx.engine.spawn_mesh(
            sphere_geo,
            hero_mat,
            Transform::from_position(Vec3::new(0.0, 0.2, 0.0)),
        )?;

        Ok(())
    }

    fn on_window_event(&mut self, ctx: &mut EventContext<'_>, event: &WindowEvent) -> bool {
        if let Some(egui_winit) = &mut self.egui_winit {
            egui_winit.on_window_event(ctx.window, event).consumed
        } else {
            false
        }
    }

    fn update(&mut self, ctx: &mut FrameContext<'_>) -> MojingResult<Option<CameraKey>> {
        let Some(egui_winit) = &mut self.egui_winit else {
            return Ok(None);
        };

        let mut actions = self
            .native_menu
            .as_ref()
            .map(NativeMenuBar::poll_actions)
            .unwrap_or_default();

        let raw_input = egui_winit.take_egui_input(ctx.window);
        let mut desired_viewport_px = None::<(u32, u32)>;
        let mut viewport_drag = egui::Vec2::ZERO;
        let mut viewport_pan = egui::Vec2::ZERO;
        let mut viewport_scroll_y = 0.0f32;
        let mut viewport_height_pts = 680.0f32;
        let mut pointer_down = false;
        let mut export_png_requested = false;
        let mut mat_dirty = false;
        let mut next_locale = self.settings.locale;

        let t = strings(self.settings.locale);
        let cjk_loaded = self.cjk_font_path.is_some();

        let mut full_output = self.egui_ctx.run_ui(raw_input, |ui| {
            let egui_ctx = ui.ctx().clone();
            pointer_down = egui_ctx.input(|i| i.pointer.any_down());

            // Global Cmd+, (macOS) / Ctrl+, (Win/Linux) shortcut opens Settings
            if egui_ctx.input_mut(|i| {
                i.consume_shortcut(&egui::KeyboardShortcut::new(
                    egui::Modifiers::COMMAND,
                    egui::Key::Comma,
                ))
            }) {
                self.settings_open = true;
            }

            // Windows/Linux top menu bar (no-op on macOS, which uses native NSMenu)
            render_in_window_menu_bar(ui, self.settings.locale, &mut actions);

            // Right Inspector Panel
            egui::Panel::right("mojing_inspector")
                .default_size(286.0)
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.heading(t.inspector_heading);
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if ui.small_button(t.menu_settings).clicked() {
                                self.settings_open = true;
                            }
                        });
                    });
                    ui.separator();

                    ui.label(t.section_pbr);
                    if ui.color_edit_button_rgb(&mut self.base_color).changed() {
                        mat_dirty = true;
                    }
                    if ui
                        .add(
                            egui::Slider::new(&mut self.metallic, 0.0..=1.0).text(t.label_metallic),
                        )
                        .changed()
                    {
                        mat_dirty = true;
                    }
                    if ui
                        .add(
                            egui::Slider::new(&mut self.roughness, 0.04..=1.0)
                                .text(t.label_roughness),
                        )
                        .changed()
                    {
                        mat_dirty = true;
                    }
                    if ui
                        .add(
                            egui::Slider::new(&mut self.emissive, 0.0..=5.0).text(t.label_emissive),
                        )
                        .changed()
                    {
                        mat_dirty = true;
                    }

                    ui.separator();
                    ui.label(t.section_hdr);
                    ui.checkbox(&mut self.shadows_enabled, t.label_soft_shadows);
                    let mut msaa_4x = self.render_config.msaa_samples >= 4;
                    if ui.checkbox(&mut msaa_4x, t.label_msaa_4x).changed() {
                        self.render_config.msaa_samples = if msaa_4x { 4 } else { 1 };
                    }
                    ui.horizontal(|ui| {
                        ui.label(t.label_tone_mapping);
                        ui.selectable_value(
                            &mut self.render_config.tone_mapping,
                            ToneMappingMode::Aces,
                            t.tonemap_aces,
                        );
                        ui.selectable_value(
                            &mut self.render_config.tone_mapping,
                            ToneMappingMode::Agx,
                            t.tonemap_agx,
                        );
                        ui.selectable_value(
                            &mut self.render_config.tone_mapping,
                            ToneMappingMode::None,
                            t.tonemap_none,
                        );
                    });
                    ui.add(
                        egui::Slider::new(&mut self.render_config.exposure, 0.2..=2.5)
                            .text(t.label_exposure),
                    );
                    ui.checkbox(&mut self.render_config.bloom.enabled, t.label_karis_bloom);
                    ui.add(
                        egui::Slider::new(&mut self.render_config.bloom.intensity, 0.0..=1.5)
                            .text(t.label_bloom_intensity),
                    );

                    ui.separator();
                    if ui.button(t.btn_export_png).clicked() {
                        export_png_requested = true;
                    }
                    if !self.export_status.is_empty() {
                        ui.small(&self.export_status);
                    }
                    ui.add_space(8.0);
                    ui.small(t.hint_viewport_controls);
                });

            // Central 3D Viewport Panel (Zero-Copy OffscreenTarget)
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE)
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
                    if response.dragged_by(egui::PointerButton::Primary) {
                        viewport_drag = response.drag_delta();
                    } else if response.dragged_by(egui::PointerButton::Secondary) {
                        viewport_pan = response.drag_delta();
                    }
                    if response.hovered() {
                        viewport_scroll_y = egui_ctx.input(|i| i.smooth_scroll_delta.y);
                    }
                });

            // Unified Settings Window (macOS `Mojing → Settings… ⌘,` or Win/Linux `Settings → Settings…`)
            let mut open = self.settings_open;
            if open {
                egui::Window::new(t.settings_title)
                    .open(&mut open)
                    .collapsible(false)
                    .resizable(false)
                    .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
                    .show(&egui_ctx, |ui| {
                        ui.set_min_width(300.0);
                        ui.strong(t.settings_language_heading);
                        ui.small(t.settings_language_desc);
                        ui.add_space(6.0);
                        for loc in Locale::ALL {
                            ui.radio_value(&mut next_locale, loc, loc.native_label());
                        }
                        ui.add_space(8.0);
                        ui.separator();
                        ui.small(if cjk_loaded {
                            t.settings_font_loaded
                        } else {
                            t.settings_font_fallback
                        });
                        ui.small(t.settings_saved_hint);
                        ui.add_space(6.0);
                        if ui.button(t.btn_close).clicked() {
                            self.settings_open = false;
                        }
                    });
                if !open {
                    self.settings_open = false;
                }
            }
        });

        egui_winit.handle_platform_output(ctx.window, full_output.platform_output);

        // Process menu actions
        for action in actions {
            match action {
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

        // Apply live inspector state to Engine
        if mat_dirty && let Some(hero_mat) = self.hero_mat {
            let desc = PbrMaterialBuilder::new()
                .base_color([
                    self.base_color[0],
                    self.base_color[1],
                    self.base_color[2],
                    1.0,
                ])
                .metallic(self.metallic)
                .roughness(self.roughness)
                .emissive([
                    self.base_color[0] * self.emissive,
                    self.base_color[1] * self.emissive,
                    self.base_color[2] * self.emissive,
                ])
                .build();
            let _ = ctx.engine.update_pbr_material(hero_mat, desc);
        }
        if let Some(sun_key) = self.sun_light
            && let Some(rec) = ctx.engine.scene.lights.get_mut(sun_key)
            && let LightKind::Directional { cast_shadow, .. } = &mut rec.kind
        {
            *cast_shadow = self.shadows_enabled;
        }
        ctx.engine.set_render_config(self.render_config);

        // OrbitController driven strictly by egui viewport response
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
                    mojing::scene::CameraKind::Perspective { fov_y_rad, .. } => Some(fov_y_rad),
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

        // Resize OffscreenTarget with hysteresis & rebind when generation() increments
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
                    self.orbit.apply_to_camera(cam);
                }
                ctx.engine
                    .render_to_target(target, cam_key, ctx.elapsed_secs)?;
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
            self.export_status = format!(
                "{} {} (1280×720)",
                t_now.status_saved_prefix,
                out_path.display()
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
            width: 1280,
            height: 760,
            ..Default::default()
        },
        app,
    )
}
