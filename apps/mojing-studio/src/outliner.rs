//! Left-docked Scene Hierarchy Outliner with search filtering, visibility toggles,
//! deterministic ordering, and double-click camera focus.

use std::collections::HashSet;

use egui::{Color32, CornerRadius, RichText, Stroke, Ui};
use mojing::resource::NodeKey;
use mojing::scene::{NodeRecord, Scene};

use crate::i18n::Strings;
use crate::theme::{
    ACCENT_AMBER, ACCENT_AMBER_DIM, ACCENT_CYAN, BORDER_HAIRLINE, L0_CANVAS, L3_WIDGET_HOVER,
    TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY,
};

/// Actions emitted by the Scene Outliner back to `StudioApp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutlinerAction {
    Select(NodeKey),
    Focus(NodeKey),
    ToggleVisibility(NodeKey),
}

/// Persistent UI state for the Scene Outliner.
#[derive(Debug, Default)]
pub struct OutlinerState {
    pub filter: String,
    pub collapsed: HashSet<NodeKey>,
}

/// Formats a human-readable display name for any [`NodeRecord`].
pub fn node_display_name(node: &NodeRecord) -> String {
    match node.name.as_deref() {
        Some(name) if !name.trim().is_empty() => name.to_string(),
        _ => format!("Node #0x{:08X}", node.client_id),
    }
}

/// Returns `true` if `key` or any of its descendants matches `query` (case-insensitive).
pub fn subtree_matches_filter(scene: &Scene, key: NodeKey, query_lower: &str) -> bool {
    if query_lower.is_empty() {
        return true;
    }
    let Some(node) = scene.nodes.get(key) else {
        return false;
    };
    if node_display_name(node)
        .to_ascii_lowercase()
        .contains(query_lower)
    {
        return true;
    }
    node.children
        .iter()
        .any(|&child| subtree_matches_filter(scene, child, query_lower))
}

/// Renders the Scene Outliner panel contents and collects any emitted [`OutlinerAction`]s.
pub fn render_outliner(
    ui: &mut Ui,
    scene: &Scene,
    selected: Option<NodeKey>,
    state: &mut OutlinerState,
    t: &Strings,
) -> Vec<OutlinerAction> {
    let mut actions = Vec::new();

    // Header row: title + node count badge
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(t.outliner_heading)
                .size(12.0)
                .strong()
                .color(TEXT_PRIMARY),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let count_txt = format!("{} {}", scene.nodes.len(), t.outliner_nodes_suffix);
            ui.label(
                RichText::new(count_txt)
                    .size(10.0)
                    .monospace()
                    .color(TEXT_MUTED),
            );
        });
    });
    ui.add_space(6.0);

    // Search box
    egui::Frame::NONE
        .fill(L0_CANVAS)
        .stroke(Stroke::new(1.0, BORDER_HAIRLINE))
        .corner_radius(CornerRadius::same(5))
        .inner_margin(egui::Margin::symmetric(6, 3))
        .show(ui, |ui| {
            ui.add(
                egui::TextEdit::singleline(&mut state.filter)
                    .hint_text(t.outliner_filter_hint)
                    .frame(egui::Frame::NONE)
                    .desired_width(f32::INFINITY),
            );
        });
    ui.add_space(6.0);

    // Collect & deterministically sort root nodes by client_id
    let mut roots: Vec<(u32, NodeKey)> = scene
        .nodes
        .iter()
        .filter_map(|(k, n)| n.parent.is_none().then_some((n.client_id, k)))
        .collect();
    roots.sort_by_key(|(id, _)| *id);

    let query_lower = state.filter.trim().to_ascii_lowercase();

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            for (_, root_key) in roots {
                render_node_recursive(
                    ui,
                    scene,
                    root_key,
                    0,
                    selected,
                    state,
                    &query_lower,
                    &mut actions,
                );
            }
        });

    actions
}

#[allow(clippy::too_many_arguments)]
fn render_node_recursive(
    ui: &mut Ui,
    scene: &Scene,
    key: NodeKey,
    depth: usize,
    selected: Option<NodeKey>,
    state: &mut OutlinerState,
    query_lower: &str,
    actions: &mut Vec<OutlinerAction>,
) {
    if !subtree_matches_filter(scene, key, query_lower) {
        return;
    }
    let Some(node) = scene.nodes.get(key) else {
        return;
    };

    let is_selected = selected == Some(key);
    let has_children = !node.children.is_empty();
    let is_collapsed = state.collapsed.contains(&key) && query_lower.is_empty();
    let name = node_display_name(node);
    let is_mesh = node.mesh.is_some();
    let visible = node.visible_self;

    let row_height = 24.0;
    let (rect, resp) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), row_height),
        egui::Sense::click(),
    );

    // Row background & active left amber bar
    if is_selected {
        ui.painter()
            .rect_filled(rect, CornerRadius::same(4), ACCENT_AMBER_DIM);
        let bar = egui::Rect::from_min_max(rect.min, egui::pos2(rect.min.x + 2.5, rect.max.y));
        ui.painter()
            .rect_filled(bar, CornerRadius::same(2), ACCENT_AMBER);
    } else if resp.hovered() {
        ui.painter()
            .rect_filled(rect, CornerRadius::same(4), L3_WIDGET_HOVER);
    }

    // Layout inside the row
    let indent = 8.0 + (depth as f32) * 14.0;
    let mut cursor_x = rect.min.x + indent;
    let center_y = rect.center().y;

    // Disclosure triangle for nodes with children
    let mut toggle_expand_clicked = false;
    if has_children {
        let tri_rect = egui::Rect::from_center_size(
            egui::pos2(cursor_x + 5.0, center_y),
            egui::vec2(14.0, row_height),
        );
        let tri_resp = ui.interact(
            tri_rect,
            ui.scope_id().with(("tri", key)),
            egui::Sense::click(),
        );
        if tri_resp.clicked() {
            toggle_expand_clicked = true;
        }
        let glyph = if is_collapsed { "▸" } else { "▾" };
        ui.painter().text(
            tri_rect.center(),
            egui::Align2::CENTER_CENTER,
            glyph,
            egui::FontId::proportional(10.0),
            TEXT_MUTED,
        );
    }
    cursor_x += 14.0;

    // Node semantic icon (mesh vs group)
    let (icon, icon_col) = if is_mesh {
        (
            "▪",
            if is_selected {
                ACCENT_AMBER
            } else {
                ACCENT_CYAN
            },
        )
    } else {
        ("◇", TEXT_MUTED)
    };
    ui.painter().text(
        egui::pos2(cursor_x + 4.0, center_y),
        egui::Align2::CENTER_CENTER,
        icon,
        egui::FontId::proportional(11.0),
        icon_col,
    );
    cursor_x += 14.0;

    // Visibility toggle button on the right
    let eye_rect = egui::Rect::from_center_size(
        egui::pos2(rect.max.x - 14.0, center_y),
        egui::vec2(20.0, row_height),
    );
    let eye_resp = ui.interact(
        eye_rect,
        ui.scope_id().with(("eye", key)),
        egui::Sense::click(),
    );
    let eye_glyph = if visible { "●" } else { "○" };
    let eye_col = if visible {
        if eye_resp.hovered() {
            ACCENT_AMBER
        } else {
            TEXT_SECONDARY
        }
    } else {
        Color32::from_rgb(71, 85, 105)
    };
    ui.painter().text(
        eye_rect.center(),
        egui::Align2::CENTER_CENTER,
        eye_glyph,
        egui::FontId::proportional(10.0),
        eye_col,
    );

    // Node label clipped before eye button
    let label_col = if !visible {
        TEXT_MUTED
    } else if is_selected {
        TEXT_PRIMARY
    } else {
        TEXT_SECONDARY
    };
    let text_rect = egui::Rect::from_min_max(
        egui::pos2(cursor_x, rect.min.y),
        egui::pos2((eye_rect.min.x - 4.0).max(cursor_x), rect.max.y),
    );
    ui.painter().with_clip_rect(text_rect).text(
        egui::pos2(cursor_x, center_y),
        egui::Align2::LEFT_CENTER,
        name,
        egui::FontId::proportional(12.0),
        label_col,
    );

    // Handle interactions
    if toggle_expand_clicked {
        if state.collapsed.contains(&key) {
            state.collapsed.remove(&key);
        } else {
            state.collapsed.insert(key);
        }
    } else if eye_resp.clicked() {
        actions.push(OutlinerAction::ToggleVisibility(key));
    } else if resp.double_clicked() {
        actions.push(OutlinerAction::Select(key));
        actions.push(OutlinerAction::Focus(key));
    } else if resp.clicked() {
        actions.push(OutlinerAction::Select(key));
    }

    // Recurse into children sorted deterministically by client_id
    if has_children && !is_collapsed {
        let mut children: Vec<(u32, NodeKey)> = node
            .children
            .iter()
            .filter_map(|&ck| scene.nodes.get(ck).map(|c| (c.client_id, ck)))
            .collect();
        children.sort_by_key(|(id, _)| *id);
        for (_, child_key) in children {
            render_node_recursive(
                ui,
                scene,
                child_key,
                depth + 1,
                selected,
                state,
                query_lower,
                actions,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_matches_parent_when_child_matches() {
        let mut scene = Scene::new();
        let root = scene.create_node(1, u32::MAX, true);
        let child = scene.create_node(2, u32::MAX, true);
        scene.set_node_name(root, Some("RobotRoot".into()));
        scene.set_node_name(child, Some("GripperFinger".into()));
        let _ = scene.set_parent(child, Some(root));

        assert!(subtree_matches_filter(&scene, root, "gripper"));
        assert!(subtree_matches_filter(&scene, root, "robot"));
        assert!(!subtree_matches_filter(&scene, root, "camera"));
    }

    #[test]
    fn display_name_falls_back_to_hex_id() {
        let mut scene = Scene::new();
        let k = scene.create_node(0x8000_0005, u32::MAX, true);
        assert_eq!(node_display_name(&scene.nodes[k]), "Node #0x80000005");
        scene.set_node_name(k, Some("Hero Sphere".into()));
        assert_eq!(node_display_name(&scene.nodes[k]), "Hero Sphere");
    }
}
