//! Reusable precision widgets for Mojing Studio (section cards, RGB Vec3 scrubbers,
//! segmented pills, and status badges).

use egui::{Color32, CornerRadius, Response, RichText, Stroke, Ui};
use glam::Vec3;

use crate::theme::{
    ACCENT_AMBER, ACCENT_AMBER_DIM, ACCENT_CYAN, ACCENT_CYAN_DIM, AXIS_X, AXIS_Y, AXIS_Z,
    BORDER_HAIRLINE, L3_WIDGET, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, card_frame,
};

/// Accent style for segmented pill toggles.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PillAccent {
    Amber,
    Cyan,
}

/// Renders a crisp L2 Inspector card with a header row and optional right-aligned badge.
pub fn section_card(
    ui: &mut Ui,
    title: &str,
    right_badge: Option<(&str, Color32)>,
    add_contents: impl FnOnce(&mut Ui),
) {
    card_frame().show(ui, |ui| {
        ui.set_width(ui.available_width());
        ui.horizontal(|ui| {
            ui.label(RichText::new(title).size(12.0).strong().color(TEXT_PRIMARY));
            if let Some((badge, color)) = right_badge {
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(badge).size(10.5).monospace().color(color));
                });
            }
        });
        ui.add_space(4.0);
        add_contents(ui);
    });
}

/// Renders a compact segmented toggle button (used for Orbit/Fly, GPU/CPU pick, Inspector tabs).
pub fn segmented_pill(ui: &mut Ui, active: bool, label: &str, accent: PillAccent) -> Response {
    let (fill, stroke_col, text_col) = if active {
        match accent {
            PillAccent::Amber => (ACCENT_AMBER_DIM, ACCENT_AMBER, ACCENT_AMBER),
            PillAccent::Cyan => (ACCENT_CYAN_DIM, ACCENT_CYAN, ACCENT_CYAN),
        }
    } else {
        (Color32::TRANSPARENT, Color32::TRANSPARENT, TEXT_SECONDARY)
    };

    let btn = egui::Button::new(RichText::new(label).size(11.5).color(text_col))
        .fill(fill)
        .stroke(Stroke::new(1.0, stroke_col))
        .corner_radius(CornerRadius::same(4));
    ui.add(btn)
}

/// Renders a primary amber action button (e.g. `Open Asset`).
pub fn primary_action_button(ui: &mut Ui, label: &str) -> Response {
    let btn = egui::Button::new(RichText::new(label).size(11.5).strong().color(ACCENT_AMBER))
        .fill(ACCENT_AMBER_DIM)
        .stroke(Stroke::new(1.0, ACCENT_AMBER))
        .corner_radius(CornerRadius::same(5));
    ui.add(btn)
}

/// Renders a compact secondary toolbar button.
pub fn toolbar_button(ui: &mut Ui, label: &str) -> Response {
    let btn = egui::Button::new(RichText::new(label).size(11.5).color(TEXT_PRIMARY))
        .fill(L3_WIDGET)
        .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
        .corner_radius(CornerRadius::same(5));
    ui.add(btn)
}

/// Renders a 3-column RGB X/Y/Z `DragValue` row with Shift fine-scrubbing (0.1×)
/// and right-click instant reset to `reset_val`.
pub fn vec3_drag_row(
    ui: &mut Ui,
    label: &str,
    value: &mut Vec3,
    base_speed: f64,
    suffix: &str,
    reset_val: Vec3,
) -> bool {
    let shift_held = ui.input(|i| i.modifiers.shift);
    let speed = if shift_held {
        base_speed * 0.1
    } else {
        base_speed
    };

    let mut changed = false;
    ui.horizontal(|ui| {
        let label_resp = ui
            .add_sized(
                [46.0, 20.0],
                egui::Label::new(RichText::new(label).size(11.5).color(TEXT_SECONDARY))
                    .sense(egui::Sense::click()),
            )
            .on_hover_text("Right-click to reset");
        if label_resp.secondary_clicked() && *value != reset_val {
            *value = reset_val;
            changed = true;
        }

        let axes: [(&str, Color32, &mut f32, f32); 3] = [
            ("X", AXIS_X, &mut value.x, reset_val.x),
            ("Y", AXIS_Y, &mut value.y, reset_val.y),
            ("Z", AXIS_Z, &mut value.z, reset_val.z),
        ];

        for (axis_name, axis_col, comp, def_val) in axes {
            egui::Frame::NONE
                .fill(axis_col)
                .corner_radius(CornerRadius::same(3))
                .inner_margin(egui::Margin::symmetric(4, 1))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new(axis_name)
                            .size(9.5)
                            .strong()
                            .color(Color32::WHITE),
                    );
                });

            let mut dv = egui::DragValue::new(comp).speed(speed).fixed_decimals(2);
            if !suffix.is_empty() {
                dv = dv.suffix(suffix);
            }
            let resp = ui.add_sized([48.0, 20.0], dv);
            if resp.changed() {
                changed = true;
            }
            if resp.secondary_clicked() && (*comp - def_val).abs() > f32::EPSILON {
                *comp = def_val;
                changed = true;
            }
        }
    });
    changed
}

/// Renders a subtle muted hint line.
pub fn muted_hint(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).size(10.5).color(TEXT_MUTED));
}
