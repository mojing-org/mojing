//! Industrial Dark-Room Design System tokens for Mojing Studio (`v2.0`).
//!
//! Directly implements the 4-level obsidian elevation ladder, hairline stroke grammar,
//! semantic color tokens, dimensional redlines, and magnetic splitter snapping specified in
//! `docs/mojing-studio-ui-design.md` and `docs/design/mojing-studio-ui-spec.html`.

use egui::{Color32, CornerRadius, Margin, Stroke, Style, Visuals};

/// L0 — Deepest canvas & recessed input trough (`#070A10`).
pub const L0_CANVAS: Color32 = Color32::from_rgb(7, 10, 16);
/// L1 — Side panels, toolbar, status bar (`#0C111B`).
pub const L1_PANEL: Color32 = Color32::from_rgb(12, 17, 27);
/// L2 — Inspector cards & modal dialogs (`#121A2A`).
pub const L2_CARD: Color32 = Color32::from_rgb(18, 26, 42);
/// L3 — Interactive widgets, buttons, hovered rows (`#172134`).
pub const L3_WIDGET: Color32 = Color32::from_rgb(23, 33, 52);
/// L3 hover state (`#1E2B42`).
pub const L3_WIDGET_HOVER: Color32 = Color32::from_rgb(30, 43, 66);

/// Brand primary — Mojing Amber (`#F59E0B`).
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
/// Subtle amber selection tint (`rgba(245, 158, 11, 0.14)`).
pub const ACCENT_AMBER_DIM: Color32 = Color32::from_rgba_premultiplied(35, 22, 2, 36);
/// Technical accent — GPU Picking & Robotics Cyan (`#38BDF8`).
pub const ACCENT_CYAN: Color32 = Color32::from_rgb(56, 189, 248);
/// Subtle cyan active tint (`rgba(56, 189, 248, 0.14)`).
pub const ACCENT_CYAN_DIM: Color32 = Color32::from_rgba_premultiplied(8, 26, 35, 36);

/// Status green (`#10B981`).
pub const STATUS_OK: Color32 = Color32::from_rgb(16, 185, 129);
/// Status error/danger (`#EF4444`).
pub const STATUS_ERR: Color32 = Color32::from_rgb(239, 68, 68);

/// 3D Coordinate Axis semantic colors.
pub const AXIS_X: Color32 = Color32::from_rgb(239, 68, 68);
pub const AXIS_Y: Color32 = Color32::from_rgb(34, 197, 94);
pub const AXIS_Z: Color32 = Color32::from_rgb(59, 130, 246);

/// Typography hierarchy.
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(248, 250, 252);
pub const TEXT_SECONDARY: Color32 = Color32::from_rgb(148, 163, 184);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(100, 116, 139);

/// Hairline structural border (`1px` subtle cool slate).
pub const BORDER_HAIRLINE: Color32 = Color32::from_rgb(30, 41, 59);
/// Stronger hover/active border.
pub const BORDER_STRONG: Color32 = Color32::from_rgb(51, 65, 85);

/// Floating HUD capsule fill (translucent obsidian).
pub const HUD_BG: Color32 = Color32::from_rgba_premultiplied(8, 12, 20, 224);

/// Dimensional redlines (4px base grid).
pub const TOOLBAR_HEIGHT: f32 = 36.0;
pub const STATUSBAR_HEIGHT: f32 = 24.0;
pub const LEFT_PANEL_DEFAULT_W: f32 = 256.0;
pub const LEFT_PANEL_MIN_W: f32 = 200.0;
pub const LEFT_PANEL_MAX_W: f32 = 360.0;
pub const RIGHT_PANEL_DEFAULT_W: f32 = 308.0;
pub const RIGHT_PANEL_MIN_W: f32 = 260.0;
pub const RIGHT_PANEL_MAX_W: f32 = 420.0;

/// Magnetic snap detent presets for side panels (used by layout persistence & tests).
#[allow(dead_code)]
pub const LEFT_SNAP_POINTS: [f32; 3] = [240.0, 256.0, 280.0];
#[allow(dead_code)]
pub const RIGHT_SNAP_POINTS: [f32; 3] = [288.0, 308.0, 340.0];
#[allow(dead_code)]
pub const SNAP_TOLERANCE_PX: f32 = 8.0;

/// Applies the Mojing Studio dark-room design system to an `egui::Context`.
pub fn apply_studio_theme(ctx: &egui::Context) {
    let mut style = Style::default();
    let mut v = Visuals::dark();

    v.dark_mode = true;
    v.override_text_color = Some(TEXT_PRIMARY);
    v.panel_fill = L1_PANEL;
    v.window_fill = L2_CARD;
    v.faint_bg_color = L0_CANVAS;
    v.extreme_bg_color = L0_CANVAS;
    v.code_bg_color = L0_CANVAS;

    v.window_corner_radius = CornerRadius::same(10);
    v.window_stroke = Stroke::new(1.0, BORDER_STRONG);
    v.menu_corner_radius = CornerRadius::same(8);

    v.selection.bg_fill = ACCENT_AMBER_DIM;
    v.selection.stroke = Stroke::new(1.5, ACCENT_AMBER);

    v.widgets.noninteractive.bg_fill = L1_PANEL;
    v.widgets.noninteractive.weak_bg_fill = L1_PANEL;
    v.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_HAIRLINE);
    v.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_SECONDARY);
    v.widgets.noninteractive.corner_radius = CornerRadius::same(4);

    v.widgets.inactive.bg_fill = L3_WIDGET;
    v.widgets.inactive.weak_bg_fill = L3_WIDGET;
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_HAIRLINE);
    v.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    v.widgets.inactive.corner_radius = CornerRadius::same(5);

    v.widgets.hovered.bg_fill = L3_WIDGET_HOVER;
    v.widgets.hovered.weak_bg_fill = L3_WIDGET_HOVER;
    v.widgets.hovered.bg_stroke = Stroke::new(1.0, BORDER_STRONG);
    v.widgets.hovered.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    v.widgets.hovered.corner_radius = CornerRadius::same(5);
    v.widgets.hovered.expansion = 0.0;

    v.widgets.active.bg_fill = L3_WIDGET_HOVER;
    v.widgets.active.weak_bg_fill = L3_WIDGET_HOVER;
    v.widgets.active.bg_stroke = Stroke::new(1.5, ACCENT_AMBER);
    v.widgets.active.fg_stroke = Stroke::new(1.5, TEXT_PRIMARY);
    v.widgets.active.corner_radius = CornerRadius::same(5);
    v.widgets.active.expansion = 0.0;

    v.widgets.open.bg_fill = L3_WIDGET_HOVER;
    v.widgets.open.weak_bg_fill = L3_WIDGET_HOVER;
    v.widgets.open.bg_stroke = Stroke::new(1.0, ACCENT_AMBER);
    v.widgets.open.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    v.widgets.open.corner_radius = CornerRadius::same(5);

    style.visuals = v;
    style.spacing.item_spacing = egui::vec2(6.0, 6.0);
    style.spacing.button_padding = egui::vec2(8.0, 4.0);
    style.spacing.window_margin = Margin::same(14);
    style.spacing.indent = 14.0;
    style.spacing.slider_width = 128.0;
    style.spacing.interact_size = egui::vec2(32.0, 22.0);

    ctx.set_style_of(egui::Theme::Dark, style);
    ctx.set_theme(egui::Theme::Dark);
}

/// Snaps a dragged panel width to the nearest preset detent if within `tolerance` logical pixels.
#[allow(dead_code)]
pub fn snap_panel_width(raw: f32, snap_points: &[f32], tolerance: f32) -> f32 {
    for &target in snap_points {
        if (raw - target).abs() <= tolerance {
            return target;
        }
    }
    raw
}

/// Standard `L2_CARD` frame for Inspector sections.
pub fn card_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(L2_CARD)
        .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
        .corner_radius(CornerRadius::same(6))
        .inner_margin(Margin::same(10))
}

/// Standard `L1_PANEL` frame for docked sidebars, top toolbar, and bottom status bar.
pub fn panel_frame(margin: Margin) -> egui::Frame {
    egui::Frame::NONE
        .fill(L1_PANEL)
        .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
        .inner_margin(margin)
}

/// Floating translucent capsule frame for 3D viewport HUD overlays.
pub fn hud_pill_frame() -> egui::Frame {
    egui::Frame::NONE
        .fill(HUD_BG)
        .stroke(Stroke::new(1.0, BORDER_STRONG))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin::symmetric(10, 5))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snap_panel_width_locks_within_tolerance() {
        assert_eq!(snap_panel_width(252.0, &LEFT_SNAP_POINTS, 8.0), 256.0);
        assert_eq!(snap_panel_width(263.5, &LEFT_SNAP_POINTS, 8.0), 256.0);
        assert_eq!(snap_panel_width(284.0, &LEFT_SNAP_POINTS, 8.0), 280.0);
        assert_eq!(snap_panel_width(305.0, &RIGHT_SNAP_POINTS, 8.0), 308.0);
    }

    #[test]
    fn snap_panel_width_passes_through_outside_tolerance() {
        assert_eq!(snap_panel_width(215.0, &LEFT_SNAP_POINTS, 8.0), 215.0);
        assert_eq!(snap_panel_width(360.0, &RIGHT_SNAP_POINTS, 8.0), 360.0);
    }

    #[test]
    fn elevation_ladder_strictly_increases_luminance() {
        let lum = |c: Color32| c.r() as u32 + c.g() as u32 + c.b() as u32;
        assert!(lum(L0_CANVAS) < lum(L1_PANEL));
        assert!(lum(L1_PANEL) < lum(L2_CARD));
        assert!(lum(L2_CARD) < lum(L3_WIDGET));
    }
}
