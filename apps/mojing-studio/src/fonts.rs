//! Cross-platform system CJK font loader for `egui`, keeping binary size minimal while
//! rendering crisp Simplified Chinese glyphs alongside `egui`'s built-in Latin `default_fonts`.

use std::fs;
use std::path::Path;
use std::sync::Arc;

/// Candidate system CJK font paths ordered by visual quality per OS.
pub fn candidate_cjk_font_paths() -> &'static [&'static str] {
    #[cfg(target_os = "macos")]
    {
        &[
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Hiragino Sans GB.ttc",
            "/System/Library/Fonts/STHeiti Medium.ttc",
            "/System/Library/Fonts/STHeiti Light.ttc",
            "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        ]
    }
    #[cfg(target_os = "windows")]
    {
        &[
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyh.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
        ]
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        &[
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        ]
    }
}

/// Installs the first available OS CJK font as a fallback for both Proportional and Monospace
/// families in `egui`. Returns the loaded font path if successful.
pub fn install_system_cjk_fallback(ctx: &egui::Context) -> Option<&'static str> {
    for &path in candidate_cjk_font_paths() {
        if !Path::new(path).exists() {
            continue;
        }
        let Ok(bytes) = fs::read(path) else {
            continue;
        };
        let mut fonts = egui::FontDefinitions::default();
        let font_name = "mojing_system_cjk".to_owned();
        fonts.font_data.insert(
            font_name.clone(),
            Arc::new(egui::FontData::from_owned(bytes)),
        );
        fonts
            .families
            .entry(egui::FontFamily::Proportional)
            .or_default()
            .push(font_name.clone());
        fonts
            .families
            .entry(egui::FontFamily::Monospace)
            .or_default()
            .push(font_name);
        ctx.set_fonts(fonts);
        return Some(path);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn candidate_paths_non_empty() {
        assert!(!candidate_cjk_font_paths().is_empty());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_finds_system_cjk_font() {
        let ctx = egui::Context::default();
        let loaded = install_system_cjk_fallback(&ctx);
        assert!(
            loaded.is_some(),
            "Expected at least one macOS system CJK font to load"
        );
    }
}
