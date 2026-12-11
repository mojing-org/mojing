//! Route A Cross-Platform Menu Layer:
//! - **macOS**: Native OS global menu bar via `muda` (`Mojing → Settings… ⌘,` + `File → Export PNG ⌘E`).
//! - **Windows / Linux**: Unified dark-themed `egui` top menu bar (`File` / `Settings` / `Language`).

use crate::i18n::{Locale, strings};

/// Semantic actions emitted by either the macOS native menu bar or the Win/Linux `egui` menu bar.
#[allow(dead_code)] // `SetLocale` and `Quit` are emitted by Windows/Linux in-window menu bar
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuAction {
    OpenAsset,
    OpenSettings,
    ExportPng,
    SetLocale(Locale),
    Quit,
}

#[cfg(target_os = "macos")]
pub struct NativeMenuBar {
    _menu: muda::Menu,
    settings_item: muda::MenuItem,
    open_item: muda::MenuItem,
    export_item: muda::MenuItem,
    file_submenu: muda::Submenu,
}

#[cfg(target_os = "macos")]
impl NativeMenuBar {
    /// Installs the macOS `NSMenu` bar into `NSApplication`. Must be called inside `winit` `resumed()`.
    pub fn init(locale: Locale) -> Self {
        use muda::accelerator::{Accelerator, Code, Modifiers};
        use muda::{Menu, MenuItem, PredefinedMenuItem, Submenu};

        let t = strings(locale);
        let menu = Menu::new();

        let settings_item = MenuItem::with_id(
            "mojing.settings",
            t.menu_settings_ellipsis,
            true,
            Some(Accelerator::new(Some(Modifiers::META), Code::Comma)),
        );
        let app_submenu = Submenu::with_items(
            "Mojing",
            true,
            &[
                &PredefinedMenuItem::about(None, None),
                &PredefinedMenuItem::separator(),
                &settings_item,
                &PredefinedMenuItem::separator(),
                &PredefinedMenuItem::hide(None),
                &PredefinedMenuItem::hide_others(None),
                &PredefinedMenuItem::show_all(None),
                &PredefinedMenuItem::separator(),
                &PredefinedMenuItem::quit(None),
            ],
        )
        .expect("create macOS app submenu");

        let open_item = MenuItem::with_id(
            "mojing.open_asset",
            t.menu_open_asset,
            true,
            Some(Accelerator::new(Some(Modifiers::META), Code::KeyO)),
        );
        let export_item = MenuItem::with_id(
            "mojing.export_png",
            t.menu_export_png,
            true,
            Some(Accelerator::new(Some(Modifiers::META), Code::KeyE)),
        );
        let file_submenu = Submenu::with_items(
            t.menu_file,
            true,
            &[&open_item, &PredefinedMenuItem::separator(), &export_item],
        )
        .expect("create macOS file submenu");

        let _ = menu.append(&app_submenu);
        let _ = menu.append(&file_submenu);
        menu.init_for_nsapp();

        Self {
            _menu: menu,
            settings_item,
            open_item,
            export_item,
            file_submenu,
        }
    }

    /// Updates menu item labels immediately when the user switches locale.
    pub fn update_locale(&self, locale: Locale) {
        let t = strings(locale);
        self.settings_item.set_text(t.menu_settings_ellipsis);
        self.open_item.set_text(t.menu_open_asset);
        self.export_item.set_text(t.menu_export_png);
        self.file_submenu.set_text(t.menu_file);
    }

    /// Drains any pending macOS native menu events into semantic [`MenuAction`] values.
    pub fn poll_actions(&self) -> Vec<MenuAction> {
        let mut actions = Vec::new();
        while let Ok(ev) = muda::MenuEvent::receiver().try_recv() {
            if ev.id == self.settings_item.id() {
                actions.push(MenuAction::OpenSettings);
            } else if ev.id == self.open_item.id() {
                actions.push(MenuAction::OpenAsset);
            } else if ev.id == self.export_item.id() {
                actions.push(MenuAction::ExportPng);
            }
        }
        actions
    }
}

#[cfg(not(target_os = "macos"))]
pub struct NativeMenuBar;

#[cfg(not(target_os = "macos"))]
impl NativeMenuBar {
    pub fn init(_locale: Locale) -> Self {
        Self
    }

    pub fn update_locale(&self, _locale: Locale) {}

    pub fn poll_actions(&self) -> Vec<MenuAction> {
        Vec::new()
    }
}

/// Renders the dark-themed in-window menu bar on Windows and Linux (`no-op` on macOS, which uses
/// the OS global menu bar via [`NativeMenuBar`]).
#[cfg(not(target_os = "macos"))]
pub fn render_in_window_menu_bar(ui: &mut egui::Ui, locale: Locale, actions: &mut Vec<MenuAction>) {
    let t = strings(locale);
    egui::Panel::top("studio_menu_bar").show(ui, |ui| {
        egui::MenuBar::new().ui(ui, |ui| {
            ui.menu_button(t.menu_file, |ui| {
                if ui.button(t.menu_open_asset).clicked() {
                    actions.push(MenuAction::OpenAsset);
                    ui.close();
                }
                if ui.button(t.menu_export_png).clicked() {
                    actions.push(MenuAction::ExportPng);
                    ui.close();
                }
                ui.separator();
                if ui.button(t.menu_quit).clicked() {
                    actions.push(MenuAction::Quit);
                    ui.close();
                }
            });
            ui.menu_button(t.menu_settings, |ui| {
                if ui.button(t.menu_settings_ellipsis).clicked() {
                    actions.push(MenuAction::OpenSettings);
                    ui.close();
                }
                ui.separator();
                ui.menu_button(t.menu_language, |ui| {
                    for loc in Locale::ALL {
                        if ui
                            .selectable_label(locale == loc, loc.native_label())
                            .clicked()
                        {
                            actions.push(MenuAction::SetLocale(loc));
                            ui.close();
                        }
                    }
                });
            });
        });
    });
}

#[cfg(target_os = "macos")]
pub fn render_in_window_menu_bar(
    _ui: &mut egui::Ui,
    _locale: Locale,
    _actions: &mut Vec<MenuAction>,
) {
    // macOS uses the native top-of-screen global menu bar (`NativeMenuBar`).
}
