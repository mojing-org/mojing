//! Strongly-typed bilingual internationalization (`En` / `ZhCn`) and lightweight settings persistence.

use std::fs;
use std::path::{Path, PathBuf};

/// Supported UI locales for Mojing Studio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Locale {
    #[default]
    En,
    ZhCn,
}

impl Locale {
    pub const ALL: [Locale; 2] = [Locale::En, Locale::ZhCn];

    pub const fn code(self) -> &'static str {
        match self {
            Locale::En => "en",
            Locale::ZhCn => "zh-CN",
        }
    }

    pub const fn native_label(self) -> &'static str {
        match self {
            Locale::En => "English",
            Locale::ZhCn => "简体中文",
        }
    }

    pub fn from_code(raw: &str) -> Option<Self> {
        let trimmed = raw.trim().trim_matches('"').to_ascii_lowercase();
        match trimmed.as_str() {
            "en" | "en-us" | "en_us" => Some(Locale::En),
            "zh" | "zh-cn" | "zh_cn" | "zh-hans" => Some(Locale::ZhCn),
            _ => None,
        }
    }
}

/// Compile-time checked UI string table (zero runtime key typos or missing translations).
#[derive(Debug, Clone, Copy)]
pub struct Strings {
    pub window_title: &'static str,
    pub menu_file: &'static str,
    pub menu_open_asset: &'static str,
    pub menu_export_png: &'static str,
    #[allow(dead_code)] // Used by Windows/Linux in-window menu bar
    pub menu_quit: &'static str,
    pub menu_settings: &'static str,
    pub menu_settings_ellipsis: &'static str,
    #[allow(dead_code)] // Used by Windows/Linux in-window menu bar
    pub menu_language: &'static str,
    pub btn_open_asset: &'static str,
    pub btn_reset_scene: &'static str,
    pub btn_export_png: &'static str,
    pub btn_focus: &'static str,
    pub btn_close: &'static str,
    pub mode_orbit: &'static str,
    pub mode_fly: &'static str,
    pub pick_gpu: &'static str,
    pub pick_cpu: &'static str,
    pub outliner_heading: &'static str,
    pub outliner_nodes_suffix: &'static str,
    pub outliner_filter_hint: &'static str,
    pub tab_object: &'static str,
    pub tab_render: &'static str,
    pub inspector_empty_title: &'static str,
    pub inspector_empty_hint: &'static str,
    pub label_visible: &'static str,
    pub label_position: &'static str,
    pub label_rotation: &'static str,
    pub label_scale: &'static str,
    pub section_pbr: &'static str,
    pub label_base_color: &'static str,
    pub label_metallic: &'static str,
    pub label_roughness: &'static str,
    pub label_emissive: &'static str,
    pub label_double_sided: &'static str,
    pub section_env: &'static str,
    pub label_hdr_skybox: &'static str,
    pub label_env_intensity: &'static str,
    pub label_env_rotation: &'static str,
    pub section_hdr: &'static str,
    pub label_soft_shadows: &'static str,
    pub label_msaa_4x: &'static str,
    pub label_tone_mapping: &'static str,
    pub tonemap_aces: &'static str,
    pub tonemap_agx: &'static str,
    pub tonemap_none: &'static str,
    pub label_exposure: &'static str,
    pub label_karis_bloom: &'static str,
    pub label_bloom_intensity: &'static str,
    pub drop_overlay_title: &'static str,
    pub drop_overlay_hint: &'static str,
    pub settings_title: &'static str,
    pub settings_language_heading: &'static str,
    pub settings_language_desc: &'static str,
    pub settings_font_loaded: &'static str,
    pub settings_font_fallback: &'static str,
    pub settings_saved_hint: &'static str,
    pub status_ready: &'static str,
    pub status_saved_prefix: &'static str,
    pub status_shortcuts: &'static str,
}

const EN_STRINGS: Strings = Strings {
    window_title: "Mojing Studio — 3D Rendering & Simulation Workbench",
    menu_file: "File",
    menu_open_asset: "Open Asset (.glb / .hdr)…",
    menu_export_png: "Export 1280×720 PNG",
    menu_quit: "Quit",
    menu_settings: "Settings",
    menu_settings_ellipsis: "Settings…",
    menu_language: "Language",
    btn_open_asset: "Open Asset",
    btn_reset_scene: "Reset Scene",
    btn_export_png: "Export PNG",
    btn_focus: "Focus (F)",
    btn_close: "Close",
    mode_orbit: "Orbit",
    mode_fly: "Fly",
    pick_gpu: "GPU O(1)",
    pick_cpu: "CPU BVH",
    outliner_heading: "Scene Outliner",
    outliner_nodes_suffix: "NODES",
    outliner_filter_hint: "Filter nodes...",
    tab_object: "Object",
    tab_render: "Render",
    inspector_empty_title: "No Selection",
    inspector_empty_hint: "Click any object in the 3D viewport or Scene Outliner to inspect its Transform & PBR material.",
    label_visible: "Visible",
    label_position: "Pos",
    label_rotation: "Rot",
    label_scale: "Scale",
    section_pbr: "PBR Material",
    label_base_color: "Base Color",
    label_metallic: "Metallic",
    label_roughness: "Roughness",
    label_emissive: "Emissive",
    label_double_sided: "Double-Sided",
    section_env: "Environment & Shadows",
    label_hdr_skybox: "HDR Skybox Background",
    label_env_intensity: "Env Intensity",
    label_env_rotation: "Env Rotation",
    section_hdr: "HDR Render Graph",
    label_soft_shadows: "Directional Soft Shadows",
    label_msaa_4x: "4× MSAA",
    label_tone_mapping: "Tone Map",
    tonemap_aces: "ACES",
    tonemap_agx: "AgX",
    tonemap_none: "None",
    label_exposure: "Exposure",
    label_karis_bloom: "Karis Bloom",
    label_bloom_intensity: "Bloom Intensity",
    drop_overlay_title: "Drop .glb or .hdr to Import",
    drop_overlay_hint: "glTF 2.0 Binary Mesh (.glb) · Radiance HDR IBL (.hdr)",
    settings_title: "Settings",
    settings_language_heading: "Display Language",
    settings_language_desc: "Changes take effect immediately and are saved automatically.",
    settings_font_loaded: "System CJK font loaded",
    settings_font_fallback: "No system CJK font found (Latin only)",
    settings_saved_hint: "Preferences saved automatically.",
    status_ready: "Ready · Drop .glb / .hdr to inspect",
    status_saved_prefix: "Saved",
    status_shortcuts: "LMB Pick/Orbit · RMB Pan · F Focus · H Hide · ⌘O Open · ⌘, Settings",
};

const ZH_STRINGS: Strings = Strings {
    window_title: "Mojing Studio（墨经）— 3D 渲染与仿真工作台",
    menu_file: "文件",
    menu_open_asset: "打开资产 (.glb / .hdr)…",
    menu_export_png: "导出 1280×720 PNG",
    menu_quit: "退出",
    menu_settings: "设置",
    menu_settings_ellipsis: "设置…",
    menu_language: "语言",
    btn_open_asset: "打开资产",
    btn_reset_scene: "重置场景",
    btn_export_png: "导出 PNG",
    btn_focus: "聚焦 (F)",
    btn_close: "关闭",
    mode_orbit: "轨道",
    mode_fly: "漫游",
    pick_gpu: "GPU O(1)",
    pick_cpu: "CPU BVH",
    outliner_heading: "场景大纲",
    outliner_nodes_suffix: "节点",
    outliner_filter_hint: "过滤节点 / Filter...",
    tab_object: "对象",
    tab_render: "渲染",
    inspector_empty_title: "未选中对象",
    inspector_empty_hint: "在 3D 视口或左侧场景大纲中点击任意物体，即可实时编辑变换与 PBR 材质。",
    label_visible: "可见",
    label_position: "位置",
    label_rotation: "旋转",
    label_scale: "缩放",
    section_pbr: "PBR 物理材质",
    label_base_color: "基础色",
    label_metallic: "金属度",
    label_roughness: "粗糙度",
    label_emissive: "自发光",
    label_double_sided: "双面渲染",
    section_env: "环境光照与阴影",
    label_hdr_skybox: "显示 HDR 天空盒",
    label_env_intensity: "环境光强度",
    label_env_rotation: "环境光旋转",
    section_hdr: "HDR 渲染管线",
    label_soft_shadows: "方向光 PCF 软阴影",
    label_msaa_4x: "4× MSAA 抗锯齿",
    label_tone_mapping: "色调映射",
    tonemap_aces: "ACES",
    tonemap_agx: "AgX",
    tonemap_none: "无",
    label_exposure: "曝光度",
    label_karis_bloom: "Karis HDR 泛光",
    label_bloom_intensity: "泛光强度",
    drop_overlay_title: "松开即可导入 .glb 或 .hdr 资产",
    drop_overlay_hint: "支持 glTF 2.0 模型 (.glb) · Radiance 全景环境光 (.hdr)",
    settings_title: "偏好设置",
    settings_language_heading: "界面语言",
    settings_language_desc: "切换语言立即生效，并自动保存到本地配置文件。",
    settings_font_loaded: "已加载系统 CJK 中文字体",
    settings_font_fallback: "未检测到系统 CJK 字体（仅英文）",
    settings_saved_hint: "配置已自动保存。",
    status_ready: "就绪 · 拖入 .glb / .hdr 文件即可实时检视",
    status_saved_prefix: "已导出",
    status_shortcuts: "左键拾取/旋转 · 右键平移 · F 聚焦 · H 显隐 · ⌘O 打开 · ⌘, 设置",
};

/// Returns the compile-time string table for `locale`.
pub const fn strings(locale: Locale) -> &'static Strings {
    match locale {
        Locale::En => &EN_STRINGS,
        Locale::ZhCn => &ZH_STRINGS,
    }
}

/// Persisted user preferences for Mojing Studio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StudioSettings {
    pub locale: Locale,
}

impl StudioSettings {
    pub fn to_toml_string(self) -> String {
        format!(
            "# Mojing Studio Preferences\nlocale = \"{}\"\n",
            self.locale.code()
        )
    }

    pub fn from_toml_str(src: &str) -> Self {
        let mut settings = Self::default();
        for line in src.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if let Some((key, val)) = trimmed.split_once('=')
                && key.trim() == "locale"
                && let Some(loc) = Locale::from_code(val)
            {
                settings.locale = loc;
            }
        }
        settings
    }

    /// Returns the OS-appropriate config file path (`settings.toml`).
    pub fn default_config_path() -> Option<PathBuf> {
        #[cfg(target_os = "macos")]
        {
            std::env::var_os("HOME").map(|h| {
                PathBuf::from(h)
                    .join("Library")
                    .join("Application Support")
                    .join("mojing")
                    .join("settings.toml")
            })
        }
        #[cfg(target_os = "windows")]
        {
            std::env::var_os("APPDATA")
                .map(|a| PathBuf::from(a).join("mojing").join("settings.toml"))
        }
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        {
            std::env::var_os("XDG_CONFIG_HOME")
                .map(PathBuf::from)
                .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
                .map(|base| base.join("mojing").join("settings.toml"))
        }
    }

    /// Loads preferences from disk, falling back cleanly to `Default` if missing or unreadable.
    pub fn load_from(path: &Path) -> Self {
        fs::read_to_string(path)
            .map(|src| Self::from_toml_str(&src))
            .unwrap_or_default()
    }

    /// Loads preferences from the OS config path.
    pub fn load_default() -> Self {
        Self::default_config_path()
            .map(|p| Self::load_from(&p))
            .unwrap_or_default()
    }

    /// Persists preferences to `path`, creating parent directories as needed.
    pub fn save_to(self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(path, self.to_toml_string())
    }

    /// Persists preferences to the OS config path (ignoring errors if no home directory exists).
    pub fn save_default(self) {
        if let Some(path) = Self::default_config_path() {
            let _ = self.save_to(&path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locale_roundtrip_and_aliases() {
        assert_eq!(Locale::from_code("en"), Some(Locale::En));
        assert_eq!(Locale::from_code("\"zh-CN\""), Some(Locale::ZhCn));
        assert_eq!(Locale::from_code("zh_cn"), Some(Locale::ZhCn));
        assert_eq!(Locale::from_code("invalid"), None);
    }

    #[test]
    fn settings_toml_roundtrip() {
        let s = StudioSettings {
            locale: Locale::ZhCn,
        };
        let toml = s.to_toml_string();
        assert_eq!(StudioSettings::from_toml_str(&toml), s);
        assert_eq!(
            StudioSettings::from_toml_str("# comment\nunknown = 1\n"),
            StudioSettings::default()
        );
    }

    #[test]
    fn settings_save_and_load_file() {
        let tmp = std::env::temp_dir().join("mojing_studio_test_settings.toml");
        let _ = fs::remove_file(&tmp);
        let expected = StudioSettings {
            locale: Locale::ZhCn,
        };
        expected.save_to(&tmp).expect("save settings");
        assert_eq!(StudioSettings::load_from(&tmp), expected);
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn bilingual_strings_are_non_empty() {
        for loc in Locale::ALL {
            let t = strings(loc);
            assert!(!t.window_title.is_empty());
            assert!(!t.settings_title.is_empty());
            assert!(!t.outliner_heading.is_empty());
            assert!(!t.btn_export_png.is_empty());
        }
    }
}
