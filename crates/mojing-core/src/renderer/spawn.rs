//! High-level ergonomic `Engine` spawn and asset-loading helpers with automatic `client_id`
//! allocation and `ClientIdTable` registration.

use glam::Vec3;

use crate::command::ClientIdTable;
use crate::error::{MojingError, MojingResult};
use crate::loader::gltf_loader::{GltfImportResult, load_glb_into_engine_with_allocator};
use crate::renderer::Engine;
use crate::resource::{CameraKey, GeometryKey, MaterialKey, MeshAttachment, NodeKey};
use crate::scene::light::{LightKey, LightRecord, LightSpec};
use crate::scene::{CameraRecord, Transform};

/// Optional node and mesh configuration passed to [`Engine::spawn_mesh_with`].
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub struct MeshOptions {
    /// Whether this mesh casts directional shadows (default `true`).
    pub cast_shadow: bool,
    /// Whether this mesh receives directional shadows (default `true`).
    pub receive_shadow: bool,
    /// 32-bit visibility layer bitmask matched against `CameraRecord::layers` (default `1`).
    pub layers: u32,
    /// Initial local visibility flag (default `true`).
    pub visible: bool,
    /// Optional parent node handle (`None` creates a root node).
    pub parent: Option<NodeKey>,
}

impl Default for MeshOptions {
    fn default() -> Self {
        Self {
            cast_shadow: true,
            receive_shadow: true,
            layers: 1,
            visible: true,
            parent: None,
        }
    }
}

/// Returns `true` if `id` is already occupied in any `ClientIdTable` namespace shared by scene
/// entities and GPU picking (`nodes`, `cameras`, `lights`, `instanced_pools`).
#[inline]
fn is_client_id_occupied(id_table: &ClientIdTable, id: u32) -> bool {
    id_table.nodes.contains_key(&id)
        || id_table.cameras.contains_key(&id)
        || id_table.lights.contains_key(&id)
        || id_table.instanced_pools.contains_key(&id)
}

/// Allocates the next available auto `client_id` in `[1, u32::MAX - 1]`, skipping `0`,
/// `u32::MAX` (sentinel), and any ID already registered in `id_table`.
fn alloc_client_id_inner(cursor: &mut u32, id_table: &ClientIdTable) -> MojingResult<u32> {
    let mut candidate = *cursor;
    loop {
        if candidate == u32::MAX {
            *cursor = u32::MAX;
            return Err(MojingError::OutOfBounds(
                "auto client_id space exhausted".into(),
            ));
        }
        if candidate == 0 || is_client_id_occupied(id_table, candidate) {
            candidate += 1;
            continue;
        }
        *cursor = candidate + 1;
        return Ok(candidate);
    }
}

/// Validates that `(eye, target)` forms a non-degenerate, non-vertical-collinear look-at vector.
fn validate_camera_look_at(eye: Vec3, target: Vec3) -> MojingResult<()> {
    if !eye.is_finite() || !target.is_finite() {
        return Err(MojingError::OutOfBounds(
            "camera eye and target must be finite".into(),
        ));
    }
    let delta = target - eye;
    if delta.length_squared() < 1e-12 {
        return Err(MojingError::OutOfBounds(
            "camera eye and target must not be identical".into(),
        ));
    }
    let forward = delta.normalize();
    if forward.dot(Vec3::Y).abs() > 0.9999 {
        return Err(MojingError::OutOfBounds(
            "camera view direction is collinear with world +Y up vector".into(),
        ));
    }
    Ok(())
}

impl Engine {
    /// Allocates the next available native Rust auto `client_id` starting from `0x8000_0000`.
    ///
    /// Never returns `0` (GPU picking background) or `u32::MAX` (command-buffer sentinel), and
    /// skips any ID already occupied in `self.id_table` (`nodes`, `cameras`, `lights`,
    /// `instanced_pools`).
    ///
    /// # Errors
    /// Returns [`MojingError::OutOfBounds`] (`code() == "OUT_OF_BOUNDS"`) when the auto-ID space
    /// reaches `u32::MAX`.
    pub fn alloc_client_id(&mut self) -> MojingResult<u32> {
        alloc_client_id_inner(&mut self.scene.next_auto_client_id, &self.id_table)
    }

    /// Spawns a visible, shadow-casting root mesh node on layer `1` with auto `client_id`
    /// allocation and `ClientIdTable` registration.
    pub fn spawn_mesh(
        &mut self,
        geometry: GeometryKey,
        material: MaterialKey,
        transform: Transform,
    ) -> MojingResult<NodeKey> {
        self.spawn_mesh_with(geometry, material, transform, MeshOptions::default())
    }

    /// Spawns a mesh node with explicit [`MeshOptions`], validating all resource handles and
    /// registering the auto-allocated `client_id` in `self.id_table.nodes`.
    ///
    /// # Errors
    /// - [`MojingError::InvalidHandle`] if `geometry`, `material`, or `options.parent` is invalid.
    /// - [`MojingError::OutOfBounds`] if the auto `client_id` space is exhausted.
    pub fn spawn_mesh_with(
        &mut self,
        geometry: GeometryKey,
        material: MaterialKey,
        transform: Transform,
        options: MeshOptions,
    ) -> MojingResult<NodeKey> {
        if !self.geometries.contains_key(geometry) {
            return Err(MojingError::InvalidHandle {
                kind: "geometry",
                id: 0,
            });
        }
        if !self.materials.contains_key(material) {
            return Err(MojingError::InvalidHandle {
                kind: "material",
                id: 0,
            });
        }
        if let Some(parent) = options.parent
            && !self.scene.nodes.contains_key(parent)
        {
            return Err(MojingError::InvalidHandle {
                kind: "node",
                id: 0,
            });
        }

        let client_id = self.alloc_client_id()?;
        let node_key = self
            .scene
            .create_node(client_id, options.layers, options.visible);
        self.scene.set_transform(node_key, transform)?;
        if let Some(parent) = options.parent {
            self.scene.set_parent(node_key, Some(parent))?;
        }
        self.scene.attach_mesh(
            node_key,
            Some(MeshAttachment {
                geometry,
                material,
                cast_shadow: options.cast_shadow,
                receive_shadow: options.receive_shadow,
            }),
        )?;
        self.id_table.nodes.insert(client_id, node_key);
        Ok(node_key)
    }

    /// Spawns a Reverse-Z perspective camera positioned at `eye` looking toward `target` with
    /// world `+Y` up, registering its auto-allocated `client_id` in `self.id_table.cameras`.
    ///
    /// # Errors
    /// - [`MojingError::OutOfBounds`] if `eye == target`, coordinates are non-finite, the view
    ///   direction is collinear with `+Y` (`|(target - eye).normalize().dot(Vec3::Y)| > 0.9999`),
    ///   or auto `client_id` space is exhausted.
    pub fn spawn_camera_perspective(
        &mut self,
        fov_y_rad: f32,
        aspect: f32,
        near: f32,
        far: f32,
        eye: Vec3,
        target: Vec3,
    ) -> MojingResult<CameraKey> {
        validate_camera_look_at(eye, target)?;
        let client_id = self.alloc_client_id()?;
        let mut cam = CameraRecord::new_perspective(fov_y_rad, aspect, near, far);
        cam.look_at(eye, target, Vec3::Y);
        let key = self.scene.create_camera(cam);
        self.id_table.cameras.insert(client_id, key);
        Ok(key)
    }

    /// Spawns an analytical light from a [`LightSpec`] (or [`crate::scene::light::LightBuilder`]),
    /// registering its auto-allocated `client_id` in `self.id_table.lights` and applying any
    /// attached directional shadow configuration.
    pub fn spawn_light(&mut self, spec: impl Into<LightSpec>) -> MojingResult<LightKey> {
        let spec = spec.into();
        let client_id = self.alloc_client_id()?;
        let key = self.scene.lights.insert(LightRecord {
            client_id,
            enabled: spec.enabled,
            kind: spec.kind,
        });
        self.id_table.lights.insert(client_id, key);
        if let Some(cfg) = spec.shadow_config {
            self.scene.lights.set_shadow_config(key, cfg);
        }
        Ok(key)
    }

    /// Imports a binary glTF 2.0 (`.glb`) asset using the engine's auto `client_id` allocator
    /// (`>= 0x8000_0000`, skipping occupied IDs and rejecting exhaustion at `u32::MAX`).
    pub fn load_glb(&mut self, bytes: &[u8]) -> MojingResult<GltfImportResult> {
        load_glb_into_engine_with_allocator(self, bytes, &mut |engine| engine.alloc_client_id())
    }
}

#[cfg(test)]
mod tests {
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::Arc;
    use std::task::{Context, Poll, Wake, Waker};
    use std::thread;

    use slotmap::Key;

    use super::*;
    use crate::geometry::GeometryData;
    use crate::renderer::shadow::DirectionalShadowConfig;
    use crate::resource::PbrMaterialBuilder;
    use crate::scene::instanced_pool::InstancedPoolKey;
    use crate::scene::light::LightBuilder;

    struct ThreadWaker(thread::Thread);
    impl Wake for ThreadWaker {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }

    fn block_on<F: Future>(fut: F) -> F::Output {
        let waker = Waker::from(Arc::new(ThreadWaker(thread::current())));
        let mut cx = Context::from_waker(&waker);
        let mut fut = std::pin::pin!(fut);
        loop {
            match Pin::as_mut(&mut fut).poll(&mut cx) {
                Poll::Ready(val) => return val,
                Poll::Pending => thread::park(),
            }
        }
    }

    fn try_create_test_engine() -> Option<Engine> {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            force_fallback_adapter: false,
            ..Default::default()
        }))
        .ok()?;
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("mojing.spawn_test_device"),
            ..Default::default()
        }))
        .ok()?;
        Some(Engine::new(
            device,
            queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            64,
            64,
        ))
    }

    fn build_minimal_glb_bytes() -> Vec<u8> {
        let json = br#"{"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],"nodes":[{"name":"root_child"}]}"#;
        let padded_len = (json.len() + 3) & !3;
        let total_len = 12 + 8 + padded_len;
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(b"glTF");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&(total_len as u32).to_le_bytes());
        out.extend_from_slice(&(padded_len as u32).to_le_bytes());
        out.extend_from_slice(b"JSON");
        out.extend_from_slice(json);
        while out.len() < total_len {
            out.push(b' ');
        }
        out
    }

    #[test]
    fn alloc_client_id_skips_zero_sentinel_and_occupied_ids_and_errors_on_exhaustion() {
        let mut table = ClientIdTable::default();

        // Starting at 0 must skip 0.
        let mut cursor = 0u32;
        assert_eq!(alloc_client_id_inner(&mut cursor, &table).unwrap(), 1);

        // Pre-populate nodes, cameras, lights, and instanced_pools in the auto namespace.
        let base = 0x8000_0000u32;
        table.nodes.insert(base, NodeKey::null());
        table.cameras.insert(base + 1, CameraKey::null());
        table.lights.insert(base + 2, LightKey::null());
        table
            .instanced_pools
            .insert(base + 3, InstancedPoolKey::null());

        let mut auto_cursor = base;
        let allocated = alloc_client_id_inner(&mut auto_cursor, &table).unwrap();
        assert_eq!(allocated, base + 4);
        assert_eq!(auto_cursor, base + 5);

        // Exhaustion at u32::MAX must never return u32::MAX and must error with OUT_OF_BOUNDS.
        let mut end_cursor = u32::MAX - 1;
        assert_eq!(
            alloc_client_id_inner(&mut end_cursor, &table).unwrap(),
            u32::MAX - 1
        );
        let err = alloc_client_id_inner(&mut end_cursor, &table).unwrap_err();
        assert_eq!(err.code(), "OUT_OF_BOUNDS");
    }

    #[test]
    fn mesh_options_default_values() {
        let opts = MeshOptions::default();
        assert!(opts.cast_shadow);
        assert!(opts.receive_shadow);
        assert_eq!(opts.layers, 1);
        assert!(opts.visible);
        assert_eq!(opts.parent, None);
    }

    #[test]
    fn engine_spawn_mesh_and_mesh_options_validates_handles_and_registers_client_id() {
        let Some(mut engine) = try_create_test_engine() else {
            eprintln!("WARN: skipping GPU test (no wgpu adapter available)");
            return;
        };

        let geo_data = GeometryData::from_attributes(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            None,
            None,
            None,
            Some(&[0, 1, 2]),
        )
        .unwrap();
        let geo = engine.create_geometry(&geo_data);
        let mat = engine.create_pbr_material(PbrMaterialBuilder::new().build());

        // Invalid geometry / material / parent handles return INVALID_HANDLE.
        let err_geo = engine
            .spawn_mesh(GeometryKey::null(), mat, Transform::default())
            .unwrap_err();
        assert_eq!(err_geo.code(), "INVALID_HANDLE");

        let err_mat = engine
            .spawn_mesh(geo, MaterialKey::null(), Transform::default())
            .unwrap_err();
        assert_eq!(err_mat.code(), "INVALID_HANDLE");

        let err_parent = engine
            .spawn_mesh_with(
                geo,
                mat,
                Transform::default(),
                MeshOptions {
                    parent: Some(NodeKey::null()),
                    ..MeshOptions::default()
                },
            )
            .unwrap_err();
        assert_eq!(err_parent.code(), "INVALID_HANDLE");

        // Valid spawn registers in Scene and ClientIdTable in auto namespace.
        let parent = engine
            .spawn_mesh(geo, mat, Transform::from_position(Vec3::new(1.0, 2.0, 3.0)))
            .unwrap();
        let parent_id = engine.scene.nodes[parent].client_id;
        assert!(parent_id >= 0x8000_0000);
        assert_eq!(engine.id_table.nodes.get(&parent_id), Some(&parent));

        let child = engine
            .spawn_mesh_with(
                geo,
                mat,
                Transform::default(),
                MeshOptions {
                    cast_shadow: false,
                    receive_shadow: false,
                    layers: 0b10,
                    visible: false,
                    parent: Some(parent),
                },
            )
            .unwrap();
        let child_rec = &engine.scene.nodes[child];
        assert_eq!(child_rec.parent, Some(parent));
        assert_eq!(child_rec.layers, 0b10);
        assert!(!child_rec.visible_self);
        let mesh = child_rec.mesh.unwrap();
        assert!(!mesh.cast_shadow);
        assert!(!mesh.receive_shadow);
        assert_eq!(
            engine.id_table.nodes.get(&child_rec.client_id),
            Some(&child)
        );
    }

    #[test]
    fn engine_spawn_camera_perspective_and_spawn_light_register_in_id_table() {
        let Some(mut engine) = try_create_test_engine() else {
            eprintln!("WARN: skipping GPU test (no wgpu adapter available)");
            return;
        };

        // Degenerate eye == target and vertical collinear directions must return OUT_OF_BOUNDS.
        let err_same = engine
            .spawn_camera_perspective(1.0, 1.0, 0.1, 100.0, Vec3::ZERO, Vec3::ZERO)
            .unwrap_err();
        assert_eq!(err_same.code(), "OUT_OF_BOUNDS");

        let err_vertical = engine
            .spawn_camera_perspective(1.0, 1.0, 0.1, 100.0, Vec3::new(0.0, 5.0, 0.0), Vec3::ZERO)
            .unwrap_err();
        assert_eq!(err_vertical.code(), "OUT_OF_BOUNDS");

        let cam_key = engine
            .spawn_camera_perspective(
                1.0,
                16.0 / 9.0,
                0.1,
                100.0,
                Vec3::new(0.0, 2.0, 5.0),
                Vec3::ZERO,
            )
            .unwrap();
        let cam_client_id = engine
            .id_table
            .cameras
            .iter()
            .find_map(|(&id, &k)| (k == cam_key).then_some(id))
            .expect("camera must be registered in id_table.cameras");
        assert!(cam_client_id >= 0x8000_0000);

        let shadow_cfg = DirectionalShadowConfig {
            map_size: 1024,
            ..DirectionalShadowConfig::default()
        };
        let light_key = engine
            .spawn_light(
                LightBuilder::directional([1.0, 2.0, 1.0])
                    .intensity(3.0)
                    .shadow(shadow_cfg),
            )
            .unwrap();
        let light_client_id = engine
            .id_table
            .lights
            .iter()
            .find_map(|(&id, &k)| (k == light_key).then_some(id))
            .expect("light must be registered in id_table.lights");
        assert!(light_client_id >= 0x8000_0000);
        assert_ne!(light_client_id, cam_client_id);
        assert_eq!(engine.scene.lights.shadow_config(light_key).map_size, 1024);
    }

    #[test]
    fn engine_load_glb_reuses_auto_client_id_without_collision() {
        let Some(mut engine) = try_create_test_engine() else {
            eprintln!("WARN: skipping GPU test (no wgpu adapter available)");
            return;
        };

        let geo_data = GeometryData::from_attributes(
            &[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            None,
            None,
            None,
            Some(&[0, 1, 2]),
        )
        .unwrap();
        let geo = engine.create_geometry(&geo_data);
        let mat = engine.create_pbr_material(PbrMaterialBuilder::new().build());
        let mesh_node = engine.spawn_mesh(geo, mat, Transform::default()).unwrap();
        let mesh_client_id = engine.scene.nodes[mesh_node].client_id;

        let glb = build_minimal_glb_bytes();
        let imported = engine.load_glb(&glb).unwrap();
        assert_eq!(imported.nodes.len(), 2);
        for info in &imported.nodes {
            assert!(info.client_id >= 0x8000_0000);
            assert!(info.client_id < u32::MAX);
            assert_ne!(info.client_id, mesh_client_id);
            assert_eq!(
                engine.id_table.nodes.get(&info.client_id),
                Some(&info.node_key)
            );
        }

        // Exhaustion near u32::MAX must return OutOfBounds instead of saturating at u32::MAX.
        engine.scene.next_auto_client_id = u32::MAX - 1;
        let err = engine.load_glb(&glb).unwrap_err();
        assert_eq!(err.code(), "OUT_OF_BOUNDS");
    }
}
