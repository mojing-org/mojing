//! Asset classification, native OS file picker (`rfd`), and `.glb` / `.hdr` import pipeline
//! with automatic world-space bounding-sphere framing.

use std::fs;
use std::path::{Path, PathBuf};

use glam::Vec3;
use mojing::renderer::Engine;
use mojing::resource::NodeKey;
use mojing::scene::BackgroundMode;

/// Supported Phase A asset categories inferred from file extension.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssetKind {
    Glb,
    Hdr,
    Unsupported(String),
}

/// Classifies a file path by its lowercase extension.
pub fn classify_asset_path(path: &Path) -> AssetKind {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "glb" => AssetKind::Glb,
        "hdr" => AssetKind::Hdr,
        other => AssetKind::Unsupported(other.to_string()),
    }
}

/// Result of importing a `.glb` or `.hdr` asset into the active [`Engine`].
#[derive(Debug, Clone)]
pub struct LoadReport {
    pub kind: AssetKind,
    pub display_name: String,
    pub imported_nodes: Vec<NodeKey>,
    /// Optional `(center, radius)` world-space bounding sphere for camera auto-framing.
    pub focus_bounds: Option<(Vec3, f32)>,
}

/// Opens the native OS file picker filtered to `.glb` and `.hdr` assets.
pub fn open_asset_dialog() -> Option<PathBuf> {
    rfd::FileDialog::new()
        .set_title("Open 3D Asset or HDR Environment")
        .add_filter("Mojing Assets (.glb, .hdr)", &["glb", "hdr"])
        .add_filter("glTF Binary (.glb)", &["glb"])
        .add_filter("Radiance HDR (.hdr)", &["hdr"])
        .pick_file()
}

/// Loads a `.glb` or `.hdr` file from disk into `engine`.
pub fn load_asset_from_path(engine: &mut Engine, path: &Path) -> Result<LoadReport, String> {
    let kind = classify_asset_path(path);
    let display_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("asset")
        .to_string();

    match &kind {
        AssetKind::Glb => {
            let bytes =
                fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
            let result = engine
                .load_glb(&bytes)
                .map_err(|e| format!("Failed to parse GLB {display_name}: {e}"))?;

            // Name unnamed or synthetic `gltf_root` nodes after the file stem for clean Outliner display.
            let node_keys: Vec<NodeKey> = result.nodes.iter().map(|info| info.node_key).collect();
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("GLB Model");
            let mut roots = Vec::new();
            for &node_key in &node_keys {
                if let Some(node) = engine.scene.nodes.get(node_key)
                    && node.parent.is_none()
                {
                    roots.push(node_key);
                }
            }
            for (idx, &root_key) in roots.iter().enumerate() {
                let needs_name = engine
                    .scene
                    .nodes
                    .get(root_key)
                    .map(|n| {
                        let s = n.name.as_deref().unwrap_or("");
                        s.is_empty() || s == "gltf_root"
                    })
                    .unwrap_or(false);
                if needs_name {
                    let label = if roots.len() == 1 {
                        stem.to_string()
                    } else {
                        format!("{stem} #{idx}")
                    };
                    engine.scene.set_node_name(root_key, Some(label));
                }
            }

            engine.scene.update_world_matrices();
            let focus_bounds = compute_subtree_bounds(engine, &node_keys);
            Ok(LoadReport {
                kind,
                display_name,
                imported_nodes: node_keys,
                focus_bounds,
            })
        }
        AssetKind::Hdr => {
            let bytes =
                fs::read(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
            engine
                .load_hdr_environment_bytes(&bytes)
                .map_err(|e| format!("Failed to decode HDR {display_name}: {e}"))?;
            engine.scene.background = BackgroundMode::Skybox {
                blur: 0.12,
                intensity: 1.0,
            };
            Ok(LoadReport {
                kind,
                display_name,
                imported_nodes: Vec::new(),
                focus_bounds: None,
            })
        }
        AssetKind::Unsupported(ext) => Err(format!(
            "Unsupported file type '.{ext}' (supported: .glb, .hdr)"
        )),
    }
}

/// Computes the combined world-space `(center, radius)` bounding sphere for a set of nodes
/// (including all of their descendants).
pub fn compute_subtree_bounds(engine: &Engine, seeds: &[NodeKey]) -> Option<(Vec3, f32)> {
    let mut stack: Vec<NodeKey> = seeds.to_vec();
    let mut min_pt = Vec3::splat(f32::INFINITY);
    let mut max_pt = Vec3::splat(f32::NEG_INFINITY);
    let mut any_mesh = false;

    while let Some(key) = stack.pop() {
        let Some(node) = engine.scene.nodes.get(key) else {
            continue;
        };
        for &child in &node.children {
            stack.push(child);
        }
        if let Some(mesh) = &node.mesh
            && let Some(local_aabb) = engine.geometry_local_aabb(mesh.geometry)
        {
            any_mesh = true;
            let corners = [
                Vec3::new(local_aabb.min.x, local_aabb.min.y, local_aabb.min.z),
                Vec3::new(local_aabb.max.x, local_aabb.min.y, local_aabb.min.z),
                Vec3::new(local_aabb.min.x, local_aabb.max.y, local_aabb.min.z),
                Vec3::new(local_aabb.max.x, local_aabb.max.y, local_aabb.min.z),
                Vec3::new(local_aabb.min.x, local_aabb.min.y, local_aabb.max.z),
                Vec3::new(local_aabb.max.x, local_aabb.min.y, local_aabb.max.z),
                Vec3::new(local_aabb.min.x, local_aabb.max.y, local_aabb.max.z),
                Vec3::new(local_aabb.max.x, local_aabb.max.y, local_aabb.max.z),
            ];
            for c in corners {
                let w = node.world_matrix.transform_point3(c);
                min_pt = min_pt.min(w);
                max_pt = max_pt.max(w);
            }
        }
    }

    if !any_mesh {
        // Fallback: use world position of the first valid seed node if it has no mesh.
        for &key in seeds {
            if let Some(node) = engine.scene.nodes.get(key) {
                let pos = node.world_matrix.w_axis.truncate();
                return Some((pos, 1.0));
            }
        }
        return None;
    }

    let center = (min_pt + max_pt) * 0.5;
    let radius = ((max_pt - min_pt).length() * 0.5).max(0.25);
    Some((center, radius))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_glb_hdr_case_insensitively() {
        assert_eq!(classify_asset_path(Path::new("robot.glb")), AssetKind::Glb);
        assert_eq!(
            classify_asset_path(Path::new("/tmp/DamagedHelmet.GLB")),
            AssetKind::Glb
        );
        assert_eq!(
            classify_asset_path(Path::new("studio_small_09_1k.hdr")),
            AssetKind::Hdr
        );
        assert_eq!(classify_asset_path(Path::new("SKY.HDR")), AssetKind::Hdr);
        assert_eq!(
            classify_asset_path(Path::new("scene.obj")),
            AssetKind::Unsupported("obj".into())
        );
        assert_eq!(
            classify_asset_path(Path::new("no_extension")),
            AssetKind::Unsupported(String::new())
        );
    }
}
