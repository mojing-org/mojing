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
    pub menu_export_png: &'static str,
    #[allow(dead_code)] // Used by Windows/Linux in-window menu bar
    pub menu_quit: &'static str,
    pub menu_settings: &'static str,
    pub menu_settings_ellipsis: &'static str,
    #[allow(dead_code)] // Used by Windows/Linux in-window menu bar
    pub menu_language: &'static str,
    pub inspector_heading: &'static str,
    pub section_pbr: &'static str,
    pub label_metallic: &'static str,
    pub label_roughness: &'static str,
    pub label_emissive: &'static str,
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
    pub btn_export_png: &'static str,
    pub hint_viewport_controls: &'static str,
    pub settings_title: &'static str,
    pub settings_language_heading: &'static str,
    pub settings_language_desc: &'static str,
    pub settings_font_loaded: &'static str,
    pub settings_font_fallback: &'static str,
    pub settings_saved_hint: &'static str,
    pub btn_close: &'static str,
    pub status_saved_prefix: &'static str,
}

const EN_STRINGS: Strings = Strings {
    window_title: "Mojing Studio — Native Rust 3D Inspector",
    menu_file: "File",
    menu_export_png: "Export 1280×720 PNG",
    menu_quit: "Quit",
    menu_settings: "Settings",
    menu_settings_ellipsis: "Settings…",
    menu_language: "Language",
    inspector_heading: "Mojing Inspector",
    section_pbr: "Hero PBR Material",
    label_metallic: "Metallic",
    label_roughness: "Roughness",
    label_emissive: "Emissive",
    section_hdr: "Shadows & HDR Render Graph",
    label_soft_shadows: "Directional Soft Shadows",
    label_msaa_4x: "4× MSAA",
    label_tone_mapping: "Tone Map:",
    tonemap_aces: "ACES",
    tonemap_agx: "AgX",
    tonemap_none: "None",
    label_exposure: "Exposure",
    label_karis_bloom: "Karis Bloom",
    label_bloom_intensity: "Bloom Intensity",
    btn_export_png: "Export 1280×720 PNG",
    hint_viewport_controls: "LMB Drag: Orbit  ·  RMB Drag: Pan  ·  Scroll: Zoom",
    settings_title: "Settings",
    settings_language_heading: "Display Language",
    settings_language_desc: "Changes take effect immediately and are saved automatically.",
    settings_font_loaded: "System CJK font loaded",
    settings_font_fallback: "No system CJK font found (Latin only)",
    settings_saved_hint: "Preferences saved automatically.",
    btn_close: "Close",
    status_saved_prefix: "Saved",
};

const ZH_STRINGS: Strings = Strings {
    window_title: "Mojing Studio（墨经）— 原生 Rust 3D 检查器",
    menu_file: "文件",
    menu_export_png: "导出 1280×720 PNG",
    menu_quit: "退出",
    menu_settings: "设置",
    menu_settings_ellipsis: "设置…",
    menu_language: "语言",
    inspector_heading: "Mojing 属性检查器",
    section_pbr: "主物体 PBR 材质",
    label_metallic: "金属度",
    label_roughness: "粗糙度",
    label_emissive: "自发光",
    section_hdr: "软阴影与 HDR 渲染管线",
    label_soft_shadows: "方向光 PCF 软阴影",
    label_msaa_4x: "4× MSAA 抗锯齿",
    label_tone_mapping: "色调映射：",
    tonemap_aces: "ACES",
    tonemap_agx: "AgX",
    tonemap_none: "无",
    label_exposure: "曝光度",
    label_karis_bloom: "Karis HDR 泛光",
    label_bloom_intensity: "泛光强度",
    btn_export_png: "导出 1280×720 PNG",
    hint_viewport_controls: "左键拖拽：旋转  ·  右键拖拽：平移  ·  滚轮：缩放",
    settings_title: "偏好设置",
    settings_language_heading: "界面语言",
    settings_language_desc: "切换语言立即生效，并自动保存到本地配置文件。",
    settings_font_loaded: "已加载系统 CJK 中文字体",
    settings_font_fallback: "未检测到系统 CJK 字体（仅英文）",
    settings_saved_hint: "配置已自动保存。",
    btn_close: "关闭",
    status_saved_prefix: "已导出",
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
            assert!(!t.inspector_heading.is_empty());
            assert!(!t.btn_export_png.is_empty());
        }
    }
}
