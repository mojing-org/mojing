//! Binary glTF 2.0 (`.glb`) importer writing meshes, textures, PBR materials, and scene nodes
//! directly into an `Engine`.
//!
//! # Import Pipeline
//! 1. Decodes the `.glb` container, binary buffer chunks, and embedded images via `gltf::import_slice`.
//! 2. Uploads embedded images on demand with full GPU mipmap chains, caching textures by
//!    `(image_index, TextureColorSpace)` so sRGB (base color, emissive) and Linear
//!    (metallic-roughness, normal, occlusion) usages never alias the same GPU texture format.
//! 3. Translates every glTF Metallic-Roughness material into a GPU-resident `MaterialRecord::Pbr`.
//! 4. Creates a synthetic `"gltf_root"` wrapper node and recursively imports the default scene's
//!    hierarchy, registering every created node in `Engine::id_table.nodes` so JS/native clients
//!    can transform, hide, or destroy imported subtrees using returned `client_id`s.
//! 5. Decomposes multi-primitive glTF meshes into child `<name>_prim_<i>` nodes because each
//!    `NodeRecord` owns at most one `MeshAttachment`.

use std::collections::HashMap;

use glam::{Quat, Vec3, Vec4};

use crate::error::{MojingError, MojingResult};
use crate::geometry::GeometryData;
use crate::renderer::Engine;
use crate::resource::{
    AlphaMode, CullMode, MaterialKey, MeshAttachment, NodeKey, PbrMaterialDesc, TextureColorSpace,
    TextureKey,
};
use crate::scene::Transform;

/// Metadata for a single scene node created during a glTF 2.0 `.glb` import.
#[derive(Debug, Clone)]
pub struct ImportedNodeInfo {
    /// Monotonic client ID registered in `Engine::id_table.nodes`.
    pub client_id: u32,
    /// Internal generational `NodeKey` inside `Engine::scene.nodes`.
    pub node_key: NodeKey,
    /// Client ID of this node's parent (`None` for the synthetic `"gltf_root"` wrapper).
    pub parent_client_id: Option<u32>,
    /// glTF node name (or synthesized `"gltf_root"` / `"<name>_prim_<i>"` label).
    pub name: Option<String>,
}

/// Result of importing a `.glb` asset directly into an `Engine`.
#[derive(Debug, Clone)]
pub struct GltfImportResult {
    /// Client ID of the synthetic `"gltf_root"` wrapper node owning all top-level glTF nodes.
    pub root_client_id: u32,
    /// Internal `NodeKey` of the synthetic `"gltf_root"` wrapper node.
    pub root_node: NodeKey,
    /// Flat list of all imported nodes in pre-order (starting with `root_node`), used by
    /// WASM/TypeScript wrappers to reconstruct lightweight JS node handles.
    pub nodes: Vec<ImportedNodeInfo>,
}

/// Parses a binary `.glb` slice directly in Rust, uploading all geometries, embedded textures,
/// PBR materials, and scene hierarchy nodes into `engine`.
///
/// `next_client_id` is incremented monotonically for every created node (root, glTF nodes, and
/// multi-primitive child nodes). Non-triangle primitives (points/lines) are currently skipped.
///
/// # Errors
/// - `MojingError::AssetDecodeError` for invalid `.glb` bytes, missing texture/image indices, or
///   unsupported pixel formats.
/// - `MojingError::BufferLayoutError` / `OutOfBounds` if mesh attribute buffers fail `GeometryData`
///   validation.
pub fn load_glb_into_engine(
    engine: &mut Engine,
    bytes: &[u8],
    next_client_id: &mut u32,
) -> MojingResult<GltfImportResult> {
    load_glb_into_engine_with_allocator(engine, bytes, &mut |_engine| Ok(alloc_id(next_client_id)))
}

/// Variant of [`load_glb_into_engine`] accepting a fallible client-ID allocator closure.
///
/// Used by `Engine::load_glb` so imported glTF nodes share the engine's auto `client_id`
/// namespace (`[0x8000_0000, u32::MAX - 1]`), skip occupied IDs in `ClientIdTable`, and return
/// `MojingError::OutOfBounds` instead of saturating at `u32::MAX`.
pub fn load_glb_into_engine_with_allocator<F>(
    engine: &mut Engine,
    bytes: &[u8],
    alloc_client_id: &mut F,
) -> MojingResult<GltfImportResult>
where
    F: FnMut(&mut Engine) -> MojingResult<u32>,
{
    let (doc, buffers, images) = gltf::import_slice(bytes)
        .map_err(|e| MojingError::AssetDecodeError(format!("Invalid glTF/GLB binary: {e}")))?;

    // Cache textures keyed by (image_index, color_space) so sRGB vs Linear never alias incorrectly.
    let mut tex_cache: HashMap<(usize, TextureColorSpace), TextureKey> = HashMap::new();

    let mut resolve_texture = |engine: &mut Engine,
                               tex_idx: usize,
                               color_space: TextureColorSpace|
     -> MojingResult<TextureKey> {
        let Some(gltf_tex) = doc.textures().nth(tex_idx) else {
            return Err(MojingError::AssetDecodeError(format!(
                "glTF texture index {tex_idx} out of bounds"
            )));
        };
        let img_idx = gltf_tex.source().index();
        if let Some(&cached) = tex_cache.get(&(img_idx, color_space)) {
            return Ok(cached);
        }
        let img_data = images.get(img_idx).ok_or_else(|| {
            MojingError::AssetDecodeError(format!("glTF image index {img_idx} missing"))
        })?;
        let rgba = gltf_image_to_rgba8(img_data)?;
        let key = engine.create_texture_rgba8(
            img_data.width,
            img_data.height,
            color_space,
            true,
            &rgba,
        )?;
        tex_cache.insert((img_idx, color_space), key);
        Ok(key)
    };

    // Import all glTF PBR materials
    let mut mat_keys: Vec<MaterialKey> = Vec::with_capacity(doc.materials().len());
    for mat in doc.materials() {
        let pbr = mat.pbr_metallic_roughness();
        let base_color_tex = match pbr.base_color_texture() {
            Some(info) => Some(resolve_texture(
                engine,
                info.texture().index(),
                TextureColorSpace::Srgb,
            )?),
            None => None,
        };
        let mr_tex = match pbr.metallic_roughness_texture() {
            Some(info) => Some(resolve_texture(
                engine,
                info.texture().index(),
                TextureColorSpace::Linear,
            )?),
            None => None,
        };
        let (normal_tex, normal_scale) = match mat.normal_texture() {
            Some(info) => (
                Some(resolve_texture(
                    engine,
                    info.texture().index(),
                    TextureColorSpace::Linear,
                )?),
                info.scale(),
            ),
            None => (None, 1.0),
        };
        let (occlusion_tex, occlusion_strength) = match mat.occlusion_texture() {
            Some(info) => (
                Some(resolve_texture(
                    engine,
                    info.texture().index(),
                    TextureColorSpace::Linear,
                )?),
                info.strength(),
            ),
            None => (None, 1.0),
        };
        let emissive_tex = match mat.emissive_texture() {
            Some(info) => Some(resolve_texture(
                engine,
                info.texture().index(),
                TextureColorSpace::Srgb,
            )?),
            None => None,
        };

        let alpha_mode = match mat.alpha_mode() {
            gltf::material::AlphaMode::Opaque => AlphaMode::Opaque,
            gltf::material::AlphaMode::Mask => AlphaMode::Mask,
            gltf::material::AlphaMode::Blend => AlphaMode::Blend,
        };
        let cull_mode = if mat.double_sided() {
            CullMode::None
        } else {
            CullMode::Back
        };

        let desc = PbrMaterialDesc {
            base_color: Vec4::from_array(pbr.base_color_factor()),
            metallic: pbr.metallic_factor(),
            roughness: pbr.roughness_factor(),
            normal_scale,
            occlusion_strength,
            emissive: Vec3::from_array(mat.emissive_factor()),
            alpha_cutoff: mat.alpha_cutoff().unwrap_or(0.5),
            alpha_mode,
            cull_mode,
            base_color_tex,
            normal_tex,
            metallic_roughness_tex: mr_tex,
            occlusion_tex,
            emissive_tex,
        };
        mat_keys.push(engine.create_pbr_material(desc));
    }

    // Fallback material used by glTF primitives that omit a material index.
    let default_mat = engine.create_pbr_material(PbrMaterialDesc::default());

    // Create a synthetic root wrapper node for the imported GLB
    let root_client_id = alloc_client_id(engine)?;
    let root_node = engine.scene.create_node(root_client_id, 1, true);
    engine
        .scene
        .set_node_name(root_node, Some("gltf_root".into()));
    engine.id_table.nodes.insert(root_client_id, root_node);

    let mut imported_nodes = vec![ImportedNodeInfo {
        client_id: root_client_id,
        node_key: root_node,
        parent_client_id: None,
        name: Some("gltf_root".into()),
    }];

    let default_scene = doc.default_scene().or_else(|| doc.scenes().next());
    if let Some(gltf_scene) = default_scene {
        for top_node in gltf_scene.nodes() {
            import_node_recursive(
                engine,
                &buffers,
                &mat_keys,
                default_mat,
                &top_node,
                root_node,
                root_client_id,
                alloc_client_id,
                &mut imported_nodes,
            )?;
        }
    }

    Ok(GltfImportResult {
        root_client_id,
        root_node,
        nodes: imported_nodes,
    })
}

/// Recursively imports one glTF node, uploads its triangle mesh primitive(s), and descends into
/// its children.
///
/// When a glTF mesh contains a single primitive it is attached directly to `node_key`; when it
/// contains multiple primitives (e.g., distinct materials per sub-mesh), each primitive becomes a
/// child node named `"<node>_prim_<i>"` inheriting `node_key`'s transform.
#[allow(clippy::too_many_arguments)]
fn import_node_recursive<F>(
    engine: &mut Engine,
    buffers: &[gltf::buffer::Data],
    mat_keys: &[MaterialKey],
    default_mat: MaterialKey,
    gltf_node: &gltf::Node<'_>,
    parent_key: NodeKey,
    parent_client_id: u32,
    alloc_client_id: &mut F,
    out_nodes: &mut Vec<ImportedNodeInfo>,
) -> MojingResult<()>
where
    F: FnMut(&mut Engine) -> MojingResult<u32>,
{
    let client_id = alloc_client_id(engine)?;
    let node_key = engine.scene.create_node(client_id, 1, true);
    let name = gltf_node.name().map(str::to_string);
    engine.scene.set_node_name(node_key, name.clone());
    engine.id_table.nodes.insert(client_id, node_key);
    engine.scene.set_parent(node_key, Some(parent_key))?;

    let (t, r, s) = gltf_node.transform().decomposed();
    engine.scene.set_transform(
        node_key,
        Transform {
            position: Vec3::from_array(t),
            rotation: Quat::from_array(r).normalize(),
            scale: Vec3::from_array(s),
        },
    )?;

    out_nodes.push(ImportedNodeInfo {
        client_id,
        node_key,
        parent_client_id: Some(parent_client_id),
        name,
    });

    if let Some(mesh) = gltf_node.mesh() {
        let primitives: Vec<_> = mesh.primitives().collect();
        for (prim_idx, prim) in primitives.iter().enumerate() {
            if prim.mode() != gltf::mesh::Mode::Triangles {
                continue;
            }
            let reader = prim.reader(|b| Some(&buffers[b.index()]));
            let Some(pos_iter) = reader.read_positions() else {
                continue;
            };
            let positions: Vec<[f32; 3]> = pos_iter.collect();
            let normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(|it| it.collect());
            let uvs: Option<Vec<[f32; 2]>> =
                reader.read_tex_coords(0).map(|tc| tc.into_f32().collect());
            let tangents: Option<Vec<[f32; 4]>> = reader.read_tangents().map(|it| it.collect());
            let indices: Option<Vec<u32>> =
                reader.read_indices().map(|idx| idx.into_u32().collect());

            let geo_data = GeometryData::from_attributes(
                &positions,
                normals.as_deref(),
                uvs.as_deref(),
                tangents.as_deref(),
                indices.as_deref(),
            )?;
            let geo_key = engine.create_geometry(&geo_data);
            let mat_key = prim
                .material()
                .index()
                .and_then(|idx| mat_keys.get(idx).copied())
                .unwrap_or(default_mat);

            let attachment = MeshAttachment {
                geometry: geo_key,
                material: mat_key,
                cast_shadow: true,
                receive_shadow: true,
            };

            if primitives.len() == 1 {
                engine.scene.attach_mesh(node_key, Some(attachment))?;
            } else {
                let sub_id = alloc_client_id(engine)?;
                let sub_key = engine.scene.create_node(sub_id, 1, true);
                let sub_name = format!("{}_prim_{prim_idx}", gltf_node.name().unwrap_or("mesh"));
                engine.scene.set_node_name(sub_key, Some(sub_name.clone()));
                engine.id_table.nodes.insert(sub_id, sub_key);
                engine.scene.set_parent(sub_key, Some(node_key))?;
                engine.scene.attach_mesh(sub_key, Some(attachment))?;
                out_nodes.push(ImportedNodeInfo {
                    client_id: sub_id,
                    node_key: sub_key,
                    parent_client_id: Some(client_id),
                    name: Some(sub_name),
                });
            }
        }
    }

    for child in gltf_node.children() {
        import_node_recursive(
            engine,
            buffers,
            mat_keys,
            default_mat,
            &child,
            node_key,
            client_id,
            alloc_client_id,
            out_nodes,
        )?;
    }
    Ok(())
}

/// Allocates the next monotonic client ID, saturating at `u32::MAX` to avoid wrap-around.
fn alloc_id(counter: &mut u32) -> u32 {
    let id = *counter;
    *counter = counter.saturating_add(1);
    id
}

/// Expands 1-, 2-, 3-, or 4-channel 8-bit glTF images into tightly packed RGBA8 bytes required
/// by `TextureManager::create_rgba8`.
///
/// - `R8G8B8A8`: cloned verbatim.
/// - `R8G8B8`: padded with opaque alpha (`255`).
/// - `R8G8`: mapped to `[R, G, 0, 255]`.
/// - `R8`: splatted to grayscale `[R, R, R, 255]` (preserves AO in `.r` and monochrome albedo).
fn gltf_image_to_rgba8(img: &gltf::image::Data) -> MojingResult<Vec<u8>> {
    use gltf::image::Format;
    let pixels = &img.pixels;
    match img.format {
        Format::R8G8B8A8 => Ok(pixels.clone()),
        Format::R8G8B8 => {
            let mut out = Vec::with_capacity((img.width * img.height * 4) as usize);
            for rgb in pixels.chunks_exact(3) {
                out.extend_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
            Ok(out)
        }
        Format::R8G8 => {
            let mut out = Vec::with_capacity((img.width * img.height * 4) as usize);
            for rg in pixels.chunks_exact(2) {
                out.extend_from_slice(&[rg[0], rg[1], 0, 255]);
            }
            Ok(out)
        }
        Format::R8 => {
            let mut out = Vec::with_capacity((img.width * img.height * 4) as usize);
            for &r in pixels {
                out.extend_from_slice(&[r, r, r, 255]);
            }
            Ok(out)
        }
        other => Err(MojingError::AssetDecodeError(format!(
            "Unsupported glTF image format {other:?}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_glb_returns_asset_decode_error() {
        let err = gltf::import_slice(b"not a valid glb binary")
            .map_err(|e| MojingError::AssetDecodeError(e.to_string()))
            .unwrap_err();
        assert_eq!(err.code(), "ASSET_DECODE_ERROR");
    }
}
