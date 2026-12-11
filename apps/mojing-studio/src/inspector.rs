//! Right-docked Dynamic Inspector with `Object` and `Render` tabs:
//! - `Object` tab edits any selected node's live TRS Transform (Position / Rotation° / Scale)
//!   and its Cook-Torrance PBR Material (including imported `.glb` materials!).
//! - `Render` tab edits Directional Soft Shadows, HDR IBL Environment, MSAA, Tone Mapping,
//!   Exposure, and Karis Bloom.

use egui::{RichText, Ui};
use glam::{EulerRot, Quat, Vec3};
use mojing::renderer::Engine;
use mojing::renderer::graph::{RenderConfig, ToneMappingMode};
use mojing::resource::{CullMode, MaterialKey, NodeKey};
use mojing::scene::BackgroundMode;

use crate::i18n::Strings;
use crate::outliner::node_display_name;
use crate::theme::{ACCENT_AMBER, ACCENT_CYAN, TEXT_MUTED, TEXT_SECONDARY};
use crate::widgets::{
    PillAccent, muted_hint, section_card, segmented_pill, toolbar_button, vec3_drag_row,
};

/// Active Inspector tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum InspectorTab {
    #[default]
    Object,
    Render,
}

/// Actions emitted by the Inspector back to `StudioApp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InspectorAction {
    FocusSelected,
}

/// Snapshot of the selected node's transform & optional PBR material edited in one frame.
pub struct SelectedNodeEdit {
    pub key: NodeKey,
    pub name: String,
    pub client_id: u32,
    pub visible_self: bool,
    pub position: Vec3,
    pub rotation_deg: Vec3,
    pub scale: Vec3,
    pub material_key: Option<MaterialKey>,
    pub pbr_base_color: [f32; 3],
    pub pbr_metallic: f32,
    pub pbr_roughness: f32,
    pub pbr_emissive_strength: f32,
    pub pbr_double_sided: bool,
    pub transform_dirty: bool,
    pub material_dirty: bool,
}

impl SelectedNodeEdit {
    /// Captures live transform + PBR material fields from `engine` for `key`.
    pub fn from_engine(engine: &Engine, key: NodeKey) -> Option<Self> {
        let node = engine.scene.nodes.get(key)?;
        let (rx, ry, rz) = node.transform.rotation.to_euler(EulerRot::XYZ);
        let rotation_deg = Vec3::new(rx.to_degrees(), ry.to_degrees(), rz.to_degrees());

        let (
            material_key,
            pbr_base_color,
            pbr_metallic,
            pbr_roughness,
            pbr_emissive_strength,
            pbr_double_sided,
        ) = if let Some(mesh) = &node.mesh
            && let Some(desc) = engine.pbr_material_desc(mesh.material)
        {
            let em_max = desc.emissive[0].max(desc.emissive[1]).max(desc.emissive[2]);
            (
                Some(mesh.material),
                [desc.base_color[0], desc.base_color[1], desc.base_color[2]],
                desc.metallic,
                desc.roughness,
                em_max,
                desc.cull_mode == CullMode::None,
            )
        } else {
            (None, [1.0, 1.0, 1.0], 0.0, 0.5, 0.0, false)
        };

        Some(Self {
            key,
            name: node_display_name(node),
            client_id: node.client_id,
            visible_self: node.visible_self,
            position: node.transform.position,
            rotation_deg,
            scale: node.transform.scale,
            material_key,
            pbr_base_color,
            pbr_metallic,
            pbr_roughness,
            pbr_emissive_strength,
            pbr_double_sided,
            transform_dirty: false,
            material_dirty: false,
        })
    }

    /// Writes any modified transform or PBR material edits back into `engine`.
    pub fn apply_to_engine(&self, engine: &mut Engine) {
        if self.transform_dirty
            && let Some(node) = engine.scene.nodes.get_mut(self.key)
        {
            node.visible_self = self.visible_self;
            node.transform.position = self.position;
            node.transform.rotation = Quat::from_euler(
                EulerRot::XYZ,
                self.rotation_deg.x.to_radians(),
                self.rotation_deg.y.to_radians(),
                self.rotation_deg.z.to_radians(),
            );
            node.transform.scale = self.scale.max(Vec3::splat(0.001));
            node.dirty = true;
        }
        if self.material_dirty
            && let Some(mat_key) = self.material_key
            && let Some(mut desc) = engine.pbr_material_desc(mat_key)
        {
            desc.base_color[0] = self.pbr_base_color[0];
            desc.base_color[1] = self.pbr_base_color[1];
            desc.base_color[2] = self.pbr_base_color[2];
            desc.metallic = self.pbr_metallic;
            desc.roughness = self.pbr_roughness;
            desc.emissive = Vec3::new(
                self.pbr_base_color[0] * self.pbr_emissive_strength,
                self.pbr_base_color[1] * self.pbr_emissive_strength,
                self.pbr_base_color[2] * self.pbr_emissive_strength,
            );
            desc.cull_mode = if self.pbr_double_sided {
                CullMode::None
            } else {
                CullMode::Back
            };
            let _ = engine.update_pbr_material(mat_key, desc);
        }
    }
}

/// Editable global render & environment state rendered in the `Render` tab.
pub struct RenderEditState<'a> {
    pub shadows_enabled: &'a mut bool,
    pub render_config: &'a mut RenderConfig,
    pub env_intensity: &'a mut f32,
    pub env_rotation_deg: &'a mut f32,
    pub use_skybox: &'a mut bool,
    pub has_hdr_loaded: bool,
}

/// Renders the right Inspector panel contents.
pub fn render_inspector(
    ui: &mut Ui,
    active_tab: &mut InspectorTab,
    selected_edit: &mut Option<SelectedNodeEdit>,
    render_state: &mut RenderEditState<'_>,
    t: &Strings,
) -> Vec<InspectorAction> {
    let mut actions = Vec::new();

    // Segmented Tab Bar (`Object` | `Render`)
    ui.horizontal(|ui| {
        if segmented_pill(
            ui,
            *active_tab == InspectorTab::Object,
            t.tab_object,
            PillAccent::Amber,
        )
        .clicked()
        {
            *active_tab = InspectorTab::Object;
        }
        if segmented_pill(
            ui,
            *active_tab == InspectorTab::Render,
            t.tab_render,
            PillAccent::Cyan,
        )
        .clicked()
        {
            *active_tab = InspectorTab::Render;
        }
    });
    ui.add_space(6.0);

    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| match *active_tab {
            InspectorTab::Object => {
                if let Some(edit) = selected_edit.as_mut() {
                    let id_badge = format!("ID 0x{:08X}", edit.client_id);
                    section_card(ui, &edit.name, Some((&id_badge, TEXT_MUTED)), |ui| {
                        ui.horizontal(|ui| {
                            if ui
                                .checkbox(&mut edit.visible_self, t.label_visible)
                                .changed()
                            {
                                edit.transform_dirty = true;
                            }
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if toolbar_button(ui, t.btn_focus).clicked() {
                                        actions.push(InspectorAction::FocusSelected);
                                    }
                                },
                            );
                        });
                        ui.add_space(4.0);

                        if vec3_drag_row(
                            ui,
                            t.label_position,
                            &mut edit.position,
                            0.02,
                            "",
                            Vec3::ZERO,
                        ) {
                            edit.transform_dirty = true;
                        }
                        if vec3_drag_row(
                            ui,
                            t.label_rotation,
                            &mut edit.rotation_deg,
                            0.5,
                            "°",
                            Vec3::ZERO,
                        ) {
                            edit.transform_dirty = true;
                        }
                        if vec3_drag_row(ui, t.label_scale, &mut edit.scale, 0.02, "", Vec3::ONE) {
                            edit.transform_dirty = true;
                        }
                    });

                    if edit.material_key.is_some() {
                        ui.add_space(8.0);
                        section_card(
                            ui,
                            t.section_pbr,
                            Some(("Cook-Torrance", ACCENT_AMBER)),
                            |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new(t.label_base_color)
                                            .size(11.5)
                                            .color(TEXT_SECONDARY),
                                    );
                                    ui.with_layout(
                                        egui::Layout::right_to_left(egui::Align::Center),
                                        |ui| {
                                            if ui
                                                .color_edit_button_rgb(&mut edit.pbr_base_color)
                                                .changed()
                                            {
                                                edit.material_dirty = true;
                                            }
                                        },
                                    );
                                });
                                if ui
                                    .add(
                                        egui::Slider::new(&mut edit.pbr_metallic, 0.0..=1.0)
                                            .text(t.label_metallic),
                                    )
                                    .changed()
                                {
                                    edit.material_dirty = true;
                                }
                                if ui
                                    .add(
                                        egui::Slider::new(&mut edit.pbr_roughness, 0.04..=1.0)
                                            .text(t.label_roughness),
                                    )
                                    .changed()
                                {
                                    edit.material_dirty = true;
                                }
                                if ui
                                    .add(
                                        egui::Slider::new(
                                            &mut edit.pbr_emissive_strength,
                                            0.0..=5.0,
                                        )
                                        .text(t.label_emissive),
                                    )
                                    .changed()
                                {
                                    edit.material_dirty = true;
                                }
                                if ui
                                    .checkbox(&mut edit.pbr_double_sided, t.label_double_sided)
                                    .changed()
                                {
                                    edit.material_dirty = true;
                                }
                            },
                        );
                    }
                } else {
                    section_card(ui, t.inspector_empty_title, None, |ui| {
                        muted_hint(ui, t.inspector_empty_hint);
                    });
                }
            }
            InspectorTab::Render => {
                section_card(
                    ui,
                    t.section_env,
                    Some((
                        if render_state.has_hdr_loaded {
                            "HDR IBL"
                        } else {
                            "Studio"
                        },
                        ACCENT_CYAN,
                    )),
                    |ui| {
                        ui.checkbox(render_state.shadows_enabled, t.label_soft_shadows);
                        ui.checkbox(render_state.use_skybox, t.label_hdr_skybox);
                        ui.add(
                            egui::Slider::new(render_state.env_intensity, 0.0..=3.0)
                                .text(t.label_env_intensity),
                        );
                        ui.add(
                            egui::Slider::new(render_state.env_rotation_deg, 0.0..=360.0)
                                .suffix("°")
                                .text(t.label_env_rotation),
                        );
                    },
                );

                ui.add_space(8.0);
                section_card(ui, t.section_hdr, Some(("Reverse-Z", ACCENT_AMBER)), |ui| {
                    let mut msaa_4x = render_state.render_config.msaa_samples >= 4;
                    if ui.checkbox(&mut msaa_4x, t.label_msaa_4x).changed() {
                        render_state.render_config.msaa_samples = if msaa_4x { 4 } else { 1 };
                    }
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(t.label_tone_mapping)
                                .size(11.5)
                                .color(TEXT_SECONDARY),
                        );
                        if segmented_pill(
                            ui,
                            render_state.render_config.tone_mapping == ToneMappingMode::Aces,
                            t.tonemap_aces,
                            PillAccent::Amber,
                        )
                        .clicked()
                        {
                            render_state.render_config.tone_mapping = ToneMappingMode::Aces;
                        }
                        if segmented_pill(
                            ui,
                            render_state.render_config.tone_mapping == ToneMappingMode::Agx,
                            t.tonemap_agx,
                            PillAccent::Amber,
                        )
                        .clicked()
                        {
                            render_state.render_config.tone_mapping = ToneMappingMode::Agx;
                        }
                        if segmented_pill(
                            ui,
                            render_state.render_config.tone_mapping == ToneMappingMode::None,
                            t.tonemap_none,
                            PillAccent::Amber,
                        )
                        .clicked()
                        {
                            render_state.render_config.tone_mapping = ToneMappingMode::None;
                        }
                    });
                    ui.add(
                        egui::Slider::new(&mut render_state.render_config.exposure, 0.2..=2.5)
                            .text(t.label_exposure),
                    );
                    ui.checkbox(
                        &mut render_state.render_config.bloom.enabled,
                        t.label_karis_bloom,
                    );
                    ui.add(
                        egui::Slider::new(
                            &mut render_state.render_config.bloom.intensity,
                            0.0..=1.5,
                        )
                        .text(t.label_bloom_intensity),
                    );
                });
            }
        });

    actions
}

/// Applies the skybox / solid dark-room background toggle to `engine.scene.background`.
pub fn sync_background_mode(engine: &mut Engine, use_skybox: bool) {
    engine.scene.background = if use_skybox {
        BackgroundMode::Skybox {
            blur: 0.12,
            intensity: 1.0,
        }
    } else {
        BackgroundMode::Solid([0.027, 0.039, 0.063, 1.0])
    };
}
