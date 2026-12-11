//! Flat data-oriented scene graph, cameras, lighting, and GPU-driven instanced object pools.
//!
//! # Flat Depth-Sorted Hierarchy
//! Rather than storing recursive `Box`/`Rc` trees, `Scene` keeps all nodes in a contiguous
//! `SlotMap<NodeKey, NodeRecord>` and caches a depth-sorted key list (`topo_order`). Whenever
//! parenting or node lifetimes change (`topology_dirty`), `topo_order` is sorted once by
//! `NodeRecord::depth`, guaranteeing every parent precedes all of its descendants. Per-frame
//! `Scene::update_world_matrices` then propagates world transforms, inverse-transpose normal
//! matrices, and inherited visibility in a single non-recursive linear pass.

/// Platform-agnostic pure-`glam` Orbit and Fly camera controllers.
pub mod controller;
/// High-throughput GPU-driven instanced object pools with dirty-range uploads and indirect culling.
pub mod instanced_pool;
/// Analytical Directional, Point, and Spot lights plus GPU light-buffer packing.
pub mod light;
/// World-space scene raycasting backed by lazy per-geometry SAH BVH caching.
pub mod raycast;

pub use controller::{FlyController, MAX_PITCH_RAD, OrbitController};

use glam::{Mat3, Mat4, Quat, Vec3};
use slotmap::SlotMap;

use crate::error::{MojingError, MojingResult};
use crate::math::{look_at_rh, orthographic_reverse_z_rh, perspective_reverse_z_rh};
use crate::resource::{CameraKey, MeshAttachment, NodeKey};
use crate::scene::light::LightPool;

/// Scene background mode supporting solid clear color, blurred HDR skybox, or transparent canvas
/// compositing over DOM content.
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum BackgroundMode {
    /// Clears the render target to a linear RGBA color.
    Solid([f32; 4]),
    /// Draws the active IBL environment cubemap behind scene geometry at Reverse-Z depth `0.0`.
    Skybox {
        /// Roughness/mip blur factor in `[0.0, 1.0]` indexing the prefiltered environment mip chain.
        blur: f32,
        /// Linear radiance multiplier applied to skybox samples before tonemapping.
        intensity: f32,
    },
    /// Clears color to `(0, 0, 0, 0)` so HTML/DOM elements show through transparent regions.
    Transparent,
}

impl Default for BackgroundMode {
    fn default() -> Self {
        Self::Solid([0.06, 0.07, 0.1, 1.0])
    }
}

/// Local Translation-Rotation-Scale (TRS) transform for a scene node.
///
/// Composes into a column-major affine matrix in standard `T * R * S` order (scale applied first,
/// then rotation, then translation).
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Transform {
    /// Local translation relative to parent (or world origin for root nodes).
    pub position: Vec3,
    /// Local orientation quaternion (normalized when converted to a matrix).
    pub rotation: Quat,
    /// Local per-axis scale factors.
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl Transform {
    /// Creates a transform translated to `position` with identity rotation and unit scale.
    #[inline]
    pub fn from_position(position: Vec3) -> Self {
        Self {
            position,
            ..Self::default()
        }
    }

    /// Creates a transform from explicit translation, rotation, and scale components.
    #[inline]
    pub fn from_trs(position: Vec3, rotation: Quat, scale: Vec3) -> Self {
        Self {
            position,
            rotation,
            scale,
        }
    }

    /// Returns a copy of this transform with `position` replaced.
    #[inline]
    pub fn with_position(mut self, position: Vec3) -> Self {
        self.position = position;
        self
    }

    /// Returns a copy of this transform with `rotation` replaced.
    #[inline]
    pub fn with_rotation(mut self, rotation: Quat) -> Self {
        self.rotation = rotation;
        self
    }

    /// Returns a copy of this transform with `scale` replaced.
    #[inline]
    pub fn with_scale(mut self, scale: Vec3) -> Self {
        self.scale = scale;
        self
    }

    /// Converts this TRS tuple into a column-major affine `Mat4` (`T * R * S`).
    #[inline]
    pub fn to_mat4(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation.normalize(), self.position)
    }
}

/// Projection parameters for a scene camera (always mapped to WebGPU Reverse-Z depth `[1.0, 0.0]`).
#[derive(Debug, Copy, Clone, PartialEq)]
pub enum CameraKind {
    /// Perspective projection; pass `far = f32::INFINITY` for an infinite Reverse-Z far plane.
    Perspective {
        /// Vertical field of view in radians.
        fov_y_rad: f32,
        /// Viewport width divided by height (`width / height`).
        aspect: f32,
        /// Positive distance to the near clip plane (`z_view = -near -> z_ndc = 1.0`).
        near: f32,
        /// Positive distance to the far clip plane (`z_view = -far -> z_ndc = 0.0`), or `f32::INFINITY`.
        far: f32,
    },
    /// Orthographic projection mapping `[left, right]` x `[bottom, top]` to NDC `[-1, 1]`.
    Orthographic {
        /// Left view-space clip plane coordinate.
        left: f32,
        /// Right view-space clip plane coordinate.
        right: f32,
        /// Bottom view-space clip plane coordinate.
        bottom: f32,
        /// Top view-space clip plane coordinate.
        top: f32,
        /// Positive distance to the near clip plane (`z_ndc = 1.0`).
        near: f32,
        /// Positive distance to the far clip plane (`z_ndc = 0.0`).
        far: f32,
    },
}

/// Scene camera supporting both Perspective and Orthographic Reverse-Z projections.
#[derive(Debug, Copy, Clone)]
pub struct CameraRecord {
    /// Active projection parameters.
    pub kind: CameraKind,
    /// World-space camera eye position.
    pub position: Vec3,
    /// World-space camera orientation quaternion (default identity looks down `-Z` with `+Y` up).
    pub rotation: Quat,
    /// 32-bit visibility layer bitmask; only nodes/pools with `(layers & cam.layers) != 0` render.
    pub layers: u32,
}

impl CameraRecord {
    /// Creates a perspective camera placed at `(0, 0, 5)` looking toward the origin on layer `1`.
    pub fn new_perspective(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Self {
        Self {
            kind: CameraKind::Perspective {
                fov_y_rad,
                aspect,
                near,
                far,
            },
            position: Vec3::new(0.0, 0.0, 5.0),
            rotation: Quat::IDENTITY,
            layers: 1,
        }
    }

    /// Creates an orthographic camera placed at `(0, 0, 5)` looking toward the origin on layer `1`.
    pub fn new_orthographic(
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        near: f32,
        far: f32,
    ) -> Self {
        Self {
            kind: CameraKind::Orthographic {
                left,
                right,
                bottom,
                top,
                near,
                far,
            },
            position: Vec3::new(0.0, 0.0, 5.0),
            rotation: Quat::IDENTITY,
            layers: 1,
        }
    }

    /// Positions the camera at `eye` and orients its `-Z` forward axis toward `target` with `up`.
    pub fn look_at(&mut self, eye: Vec3, target: Vec3, up: Vec3) {
        self.position = eye;
        let view = look_at_rh(eye, target, up);
        // Invert the view matrix back to camera-to-world space to extract the camera quaternion.
        let (_, rot, _) = view.inverse().to_scale_rotation_translation();
        self.rotation = rot.normalize();
    }

    /// Computes the world-to-view matrix as the inverse of the camera's rigid `(R, T)` transform.
    pub fn view_matrix(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.rotation.normalize(), self.position).inverse()
    }

    /// Computes the Right-Handed Reverse-Z projection matrix (`z_ndc` in `[1.0, 0.0]`).
    pub fn proj_matrix(&self) -> Mat4 {
        match self.kind {
            CameraKind::Perspective {
                fov_y_rad,
                aspect,
                near,
                far,
            } => perspective_reverse_z_rh(fov_y_rad, aspect, near, far),
            CameraKind::Orthographic {
                left,
                right,
                bottom,
                top,
                near,
                far,
            } => orthographic_reverse_z_rh(left, right, bottom, top, near, far),
        }
    }

    /// Returns `(near, far)` clip distances regardless of projection kind.
    pub fn near_far(&self) -> (f32, f32) {
        match self.kind {
            CameraKind::Perspective { near, far, .. } => (near, far),
            CameraKind::Orthographic { near, far, .. } => (near, far),
        }
    }

    /// Updates `aspect` on a [`CameraKind::Perspective`] camera when `aspect` is finite and
    /// strictly positive (`> 0.0`).
    ///
    /// Returns `true` if updated, or `false` (no-op) for invalid aspect ratios or
    /// [`CameraKind::Orthographic`] cameras.
    pub fn set_aspect(&mut self, aspect: f32) -> bool {
        if !aspect.is_finite() || aspect <= 0.0 {
            return false;
        }
        match &mut self.kind {
            CameraKind::Perspective {
                aspect: current, ..
            } => {
                *current = aspect;
                true
            }
            CameraKind::Orthographic { .. } => false,
        }
    }
}

/// Flat-stored scene node record managed in `Scene::nodes`.
#[derive(Debug, Clone)]
pub struct NodeRecord {
    /// External monotonic client ID associated with this node (used in picking and diagnostics).
    pub client_id: u32,
    /// Optional human-readable name (populated by glTF import or explicit naming).
    pub name: Option<String>,
    /// Local TRS transform relative to `parent`.
    pub transform: Transform,
    /// Cached local-to-world transform updated by `Scene::update_world_matrices`.
    pub world_matrix: Mat4,
    /// Cached inverse-transpose of the upper-left 3x3 of `world_matrix`, embedded in a `Mat4`
    /// for 16-byte aligned WGSL upload (`ObjectGpuData::normal_matrix`).
    pub normal_matrix: Mat4,
    /// Optional parent node handle (`None` for root nodes).
    pub parent: Option<NodeKey>,
    /// Direct child node handles (maintained symmetrically with `parent`).
    pub children: Vec<NodeKey>,
    /// Distance from the hierarchy root (`0` for root nodes); drives topological sorting.
    pub depth: u32,
    /// Node's own visibility flag before ancestor inheritance.
    pub visible_self: bool,
    /// Effective world visibility (`visible_self && parent.visible_world`), updated per frame.
    pub visible_world: bool,
    /// 32-bit visibility layer bitmask matched against `CameraRecord::layers`.
    pub layers: u32,
    /// Optional renderable mesh binding (geometry slice + material + shadow flags).
    pub mesh: Option<MeshAttachment>,
    /// Marks whether this node's transform or visibility changed since the last world update.
    pub dirty: bool,
}

/// Renderable mesh draw item emitted by `Scene::visible_meshes_for_camera`.
#[derive(Debug, Copy, Clone)]
pub struct RenderableMesh {
    /// Generational key of the owning scene node.
    pub node_key: NodeKey,
    /// External client ID written into `ObjectGpuData::ids` for picking and debugging.
    pub client_id: u32,
    /// World-space model matrix.
    pub world_matrix: Mat4,
    /// Inverse-transpose normal matrix preserving perpendicularity under non-uniform scale.
    pub normal_matrix: Mat4,
    /// Bound geometry, material, and shadow flags.
    pub mesh: MeshAttachment,
}

/// Data-oriented flat scene graph with depth-sorted linear world matrix updates.
#[derive(Debug)]
pub struct Scene {
    /// Arena of all live scene nodes.
    pub nodes: SlotMap<NodeKey, NodeRecord>,
    /// Arena of all live scene cameras.
    pub cameras: SlotMap<CameraKey, CameraRecord>,
    /// Active directional, point, and spot light pool.
    pub lights: LightPool,
    /// Depth-sorted node keys rebuilt lazily when `topology_dirty` is set.
    topo_order: Vec<NodeKey>,
    topology_dirty: bool,
    /// Monotonic cursor for native Rust auto-allocated `client_id`s in `[0x8000_0000, u32::MAX - 1]`.
    pub(crate) next_auto_client_id: u32,
    /// Active background rendering mode (Solid, Skybox, or Transparent).
    pub background: BackgroundMode,
    /// Linear radiance multiplier applied to IBL diffuse and specular lighting.
    pub environment_intensity: f32,
    /// Y-axis rotation in radians applied to environment/skybox lookup directions.
    pub environment_rotation: f32,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

impl Scene {
    /// Starting client ID for native Rust auto-allocation (`[0x8000_0000, u32::MAX - 1]`).
    pub const AUTO_CLIENT_ID_START: u32 = 0x8000_0000;

    /// Creates an empty scene with default dark solid background and unit environment intensity.
    pub fn new() -> Self {
        Self {
            nodes: SlotMap::with_key(),
            cameras: SlotMap::with_key(),
            lights: LightPool::new(),
            topo_order: Vec::new(),
            topology_dirty: false,
            next_auto_client_id: Self::AUTO_CLIENT_ID_START,
            background: BackgroundMode::default(),
            environment_intensity: 1.0,
            environment_rotation: 0.0,
        }
    }

    /// Inserts a new root node at the origin with identity transform and schedules a topology sort.
    pub fn create_node(&mut self, client_id: u32, layers: u32, visible: bool) -> NodeKey {
        let key = self.nodes.insert(NodeRecord {
            client_id,
            name: None,
            transform: Transform::default(),
            world_matrix: Mat4::IDENTITY,
            normal_matrix: Mat4::IDENTITY,
            parent: None,
            children: Vec::new(),
            depth: 0,
            visible_self: visible,
            visible_world: visible,
            layers,
            mesh: None,
            dirty: true,
        });
        self.topology_dirty = true;
        key
    }

    /// Assigns or clears the optional debug/lookup name on a live node.
    pub fn set_node_name(&mut self, key: NodeKey, name: Option<String>) {
        if let Some(node) = self.nodes.get_mut(key) {
            node.name = name;
        }
    }

    /// Linearly searches for the first node whose `name` matches `name`.
    pub fn find_by_name(&self, name: &str) -> Option<NodeKey> {
        self.nodes
            .iter()
            .find_map(|(k, n)| (n.name.as_deref() == Some(name)).then_some(k))
    }

    /// Removes `key` from the scene graph, detaching it from its parent and reparenting any direct
    /// children to the root (`depth = 0`) so no dangling parent pointers remain.
    ///
    /// Returns `true` if the node existed and was removed.
    pub fn destroy_node(&mut self, key: NodeKey) -> bool {
        let Some(record) = self.nodes.remove(key) else {
            return false;
        };
        if let Some(parent_key) = record.parent
            && let Some(parent) = self.nodes.get_mut(parent_key)
        {
            parent.children.retain(|&c| c != key);
        }
        // Promote orphaned children to root nodes and recompute their subtree depths.
        for child_key in record.children {
            if let Some(child) = self.nodes.get_mut(child_key) {
                child.parent = None;
                child.dirty = true;
            }
            self.recompute_subtree_depth(child_key, 0);
        }
        self.topology_dirty = true;
        true
    }

    /// Reparents `child` under `new_parent` (or detaches it to root if `None`).
    ///
    /// Walks upward from `new_parent` to verify `child` is not an ancestor of `new_parent` (or
    /// `new_parent` itself), preserving the DAG invariant required by depth-sorted traversal.
    ///
    /// # Errors
    /// - `MojingError::InvalidHandle` if `child` or `new_parent` is not a live node.
    /// - `MojingError::CycleDetected` if the link would introduce a cycle.
    pub fn set_parent(&mut self, child: NodeKey, new_parent: Option<NodeKey>) -> MojingResult<()> {
        let child_client_id = self
            .nodes
            .get(child)
            .ok_or(MojingError::InvalidHandle {
                kind: "node",
                id: 0,
            })?
            .client_id;

        if let Some(parent_key) = new_parent {
            let parent_client_id = self
                .nodes
                .get(parent_key)
                .ok_or(MojingError::InvalidHandle {
                    kind: "node",
                    id: 0,
                })?
                .client_id;

            // Walk ancestor chain from `parent_key` to root to reject self- and ancestor-cycles.
            let mut cursor = Some(parent_key);
            while let Some(curr) = cursor {
                if curr == child {
                    return Err(MojingError::CycleDetected {
                        child: child_client_id,
                        parent: parent_client_id,
                    });
                }
                cursor = self.nodes.get(curr).and_then(|n| n.parent);
            }
        }

        let old_parent = self.nodes[child].parent;
        if old_parent == new_parent {
            return Ok(());
        }
        if let Some(old_p) = old_parent
            && let Some(old_p_rec) = self.nodes.get_mut(old_p)
        {
            old_p_rec.children.retain(|&c| c != child);
        }

        self.nodes[child].parent = new_parent;
        self.nodes[child].dirty = true;
        let new_depth = if let Some(p) = new_parent {
            self.nodes[p].children.push(child);
            self.nodes[p].depth + 1
        } else {
            0
        };
        self.recompute_subtree_depth(child, new_depth);
        self.topology_dirty = true;
        Ok(())
    }

    /// Iteratively updates `depth` and sets `dirty = true` across the subtree rooted at `root`.
    fn recompute_subtree_depth(&mut self, root: NodeKey, root_depth: u32) {
        let mut stack = vec![(root, root_depth)];
        while let Some((key, depth)) = stack.pop() {
            if let Some(node) = self.nodes.get_mut(key) {
                node.depth = depth;
                node.dirty = true;
                for &child in &node.children {
                    stack.push((child, depth + 1));
                }
            }
        }
    }

    /// Updates a node's local TRS transform and marks it dirty.
    pub fn set_transform(&mut self, key: NodeKey, transform: Transform) -> MojingResult<()> {
        let node = self.nodes.get_mut(key).ok_or(MojingError::InvalidHandle {
            kind: "node",
            id: 0,
        })?;
        node.transform = transform;
        node.dirty = true;
        Ok(())
    }

    /// Sets a node's local visibility flag (propagated to descendants on the next matrix update).
    pub fn set_visible(&mut self, key: NodeKey, visible: bool) -> MojingResult<()> {
        let node = self.nodes.get_mut(key).ok_or(MojingError::InvalidHandle {
            kind: "node",
            id: 0,
        })?;
        node.visible_self = visible;
        node.dirty = true;
        Ok(())
    }

    /// Sets a node's 32-bit camera layer bitmask.
    pub fn set_layers(&mut self, key: NodeKey, layers: u32) -> MojingResult<()> {
        let node = self.nodes.get_mut(key).ok_or(MojingError::InvalidHandle {
            kind: "node",
            id: 0,
        })?;
        node.layers = layers;
        Ok(())
    }

    /// Attaches or detaches (`None`) a `MeshAttachment` on a scene node.
    pub fn attach_mesh(&mut self, key: NodeKey, mesh: Option<MeshAttachment>) -> MojingResult<()> {
        let node = self.nodes.get_mut(key).ok_or(MojingError::InvalidHandle {
            kind: "node",
            id: 0,
        })?;
        node.mesh = mesh;
        Ok(())
    }

    /// Inserts a camera record and returns its generational `CameraKey`.
    pub fn create_camera(&mut self, camera: CameraRecord) -> CameraKey {
        self.cameras.insert(camera)
    }

    /// Removes a camera record, returning `true` if it existed.
    pub fn destroy_camera(&mut self, key: CameraKey) -> bool {
        self.cameras.remove(key).is_some()
    }

    /// Rebuilds the depth-sorted flat traversal array if topology changed, then linearly updates
    /// `world_matrix`, `normal_matrix`, and inherited `visible_world` in a single forward pass.
    pub fn update_world_matrices(&mut self) {
        if self.topology_dirty {
            self.topo_order.clear();
            self.topo_order.extend(self.nodes.keys());
            // Sorting by ascending depth guarantees every parent is processed before its children.
            self.topo_order
                .sort_unstable_by_key(|&k| self.nodes[k].depth);
            self.topology_dirty = false;
        }

        for idx in 0..self.topo_order.len() {
            let key = self.topo_order[idx];
            let (parent_key, local, vis_self) = {
                let n = &self.nodes[key];
                (n.parent, n.transform, n.visible_self)
            };

            let (world_mat, vis_world) = match parent_key {
                Some(p) => {
                    let parent = &self.nodes[p];
                    (
                        parent.world_matrix * local.to_mat4(),
                        parent.visible_world && vis_self,
                    )
                }
                None => (local.to_mat4(), vis_self),
            };

            let normal_mat = compute_normal_matrix(world_mat);
            let node = &mut self.nodes[key];
            node.world_matrix = world_mat;
            node.normal_matrix = normal_mat;
            node.visible_world = vis_world;
            node.dirty = false;
        }
    }

    /// Collects all world-visible meshes whose 32-bit layer mask overlaps `camera_key`'s layers.
    ///
    /// Assumes `Scene::update_world_matrices` has already been called for the current frame.
    pub fn visible_meshes_for_camera(&self, camera_key: CameraKey) -> Vec<RenderableMesh> {
        let Some(cam) = self.cameras.get(camera_key) else {
            return Vec::new();
        };
        let cam_layers = cam.layers;
        let mut list = Vec::new();
        for &key in &self.topo_order {
            let node = &self.nodes[key];
            if !node.visible_world || (node.layers & cam_layers) == 0 {
                continue;
            }
            if let Some(mesh) = node.mesh {
                list.push(RenderableMesh {
                    node_key: key,
                    client_id: node.client_id,
                    world_matrix: node.world_matrix,
                    normal_matrix: node.normal_matrix,
                    mesh,
                });
            }
        }
        list
    }
}

/// Computes `transpose(inverse(mat3(world)))` embedded in a `Mat4` so normals remain perpendicular
/// to surfaces under arbitrary non-uniform scaling or shearing.
///
/// Falls back to `Mat3::IDENTITY` when the linear 3x3 submatrix is singular (`|det| <= 1e-8`,
/// e.g., zero scale on any axis) to prevent `NaN`/`inf` normals in shaders.
fn compute_normal_matrix(world: Mat4) -> Mat4 {
    let m3 = Mat3::from_mat4(world);
    let det = m3.determinant();
    let inv_t = if det.abs() > 1e-8 {
        m3.inverse().transpose()
    } else {
        Mat3::IDENTITY
    };
    Mat4::from_mat3(inv_t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resource::{GeometryKey, MaterialKey};
    use slotmap::Key;

    #[test]
    fn nested_hierarchy_inherits_world_transforms_and_visibility() {
        let mut scene = Scene::new();
        let root = scene.create_node(1, 1, true);
        let child = scene.create_node(2, 1, true);
        let grand = scene.create_node(3, 1, true);

        scene.set_parent(child, Some(root)).unwrap();
        scene.set_parent(grand, Some(child)).unwrap();

        scene
            .set_transform(
                root,
                Transform {
                    position: Vec3::new(10.0, 0.0, 0.0),
                    rotation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
                    scale: Vec3::ONE,
                },
            )
            .unwrap();
        scene
            .set_transform(
                child,
                Transform {
                    position: Vec3::new(2.0, 0.0, 0.0),
                    ..Default::default()
                },
            )
            .unwrap();
        scene
            .set_transform(
                grand,
                Transform {
                    position: Vec3::new(0.0, 3.0, 0.0),
                    ..Default::default()
                },
            )
            .unwrap();

        scene.update_world_matrices();

        let grand_pos = scene.nodes[grand].world_matrix.transform_point3(Vec3::ZERO);
        assert!(
            (grand_pos - Vec3::new(10.0, 3.0, -2.0)).length() < 1e-4,
            "grand_pos={grand_pos:?}"
        );
        assert!(scene.nodes[grand].visible_world);

        scene.set_visible(root, false).unwrap();
        scene.update_world_matrices();
        assert!(!scene.nodes[child].visible_world);
        assert!(!scene.nodes[grand].visible_world);
    }

    #[test]
    fn parenting_cycle_is_rejected() {
        let mut scene = Scene::new();
        let a = scene.create_node(1, 1, true);
        let b = scene.create_node(2, 1, true);
        scene.set_parent(b, Some(a)).unwrap();

        let self_cycle = scene.set_parent(a, Some(a)).unwrap_err();
        assert_eq!(self_cycle.code(), "CYCLE_DETECTED");

        let ancestor_cycle = scene.set_parent(a, Some(b)).unwrap_err();
        assert_eq!(ancestor_cycle.code(), "CYCLE_DETECTED");
    }

    #[test]
    fn camera_layers_bitmask_filters_meshes() {
        let mut scene = Scene::new();
        let cam = scene.create_camera(CameraRecord::new_perspective(1.0, 1.0, 0.1, 100.0));
        let n1 = scene.create_node(1, 0b01, true);
        let n2 = scene.create_node(2, 0b10, true);
        let dummy_mesh = MeshAttachment {
            geometry: GeometryKey::null(),
            material: MaterialKey::null(),
            cast_shadow: true,
            receive_shadow: true,
        };
        scene.attach_mesh(n1, Some(dummy_mesh)).unwrap();
        scene.attach_mesh(n2, Some(dummy_mesh)).unwrap();
        scene.update_world_matrices();

        let visible = scene.visible_meshes_for_camera(cam);
        assert_eq!(visible.len(), 1);
        assert_eq!(visible[0].client_id, 1);
    }

    #[test]
    fn transform_from_position_and_trs() {
        let pos = Vec3::new(1.0, 2.0, 3.0);
        let t_pos = Transform::from_position(pos);
        assert_eq!(t_pos.position, pos);
        assert_eq!(t_pos.rotation, Quat::IDENTITY);
        assert_eq!(t_pos.scale, Vec3::ONE);
        assert_eq!(
            t_pos.to_mat4(),
            Mat4::from_scale_rotation_translation(Vec3::ONE, Quat::IDENTITY, pos)
        );

        let rot = Quat::from_rotation_y(std::f32::consts::FRAC_PI_4);
        let scale = Vec3::new(2.0, 3.0, 4.0);
        let t_trs = Transform::from_trs(pos, rot, scale);
        assert_eq!(t_trs.position, pos);
        assert_eq!(t_trs.rotation, rot);
        assert_eq!(t_trs.scale, scale);
        assert_eq!(
            t_trs.to_mat4(),
            Mat4::from_scale_rotation_translation(scale, rot.normalize(), pos)
        );
    }

    #[test]
    fn transform_fluent_with_position_rotation_scale() {
        let pos = Vec3::new(-4.0, 5.0, 6.0);
        let rot = Quat::from_rotation_x(0.75);
        let scale = Vec3::splat(0.5);

        let t = Transform::default()
            .with_position(pos)
            .with_rotation(rot)
            .with_scale(scale);
        assert_eq!(t, Transform::from_trs(pos, rot, scale));
    }

    #[test]
    fn scene_default_matches_scene_new_auto_client_id() {
        let from_new = Scene::new();
        let from_default = Scene::default();
        assert_eq!(from_new.next_auto_client_id, 0x8000_0000);
        assert_eq!(from_default.next_auto_client_id, 0x8000_0000);
        assert_eq!(from_default.background, from_new.background);
        assert_eq!(
            from_default.environment_intensity,
            from_new.environment_intensity
        );
        assert_eq!(
            from_default.environment_rotation,
            from_new.environment_rotation
        );
    }

    #[test]
    fn camera_set_aspect_updates_perspective_and_ignores_invalid_or_ortho() {
        let mut persp = CameraRecord::new_perspective(1.0, 16.0 / 9.0, 0.1, 100.0);
        assert!(persp.set_aspect(4.0 / 3.0));
        match persp.kind {
            CameraKind::Perspective { aspect, .. } => {
                assert!((aspect - 4.0 / 3.0).abs() < 1e-6);
            }
            CameraKind::Orthographic { .. } => panic!("expected perspective camera"),
        }

        // Invalid aspect values must return false and leave aspect unchanged.
        assert!(!persp.set_aspect(0.0));
        assert!(!persp.set_aspect(-1.5));
        assert!(!persp.set_aspect(f32::NAN));
        assert!(!persp.set_aspect(f32::INFINITY));
        assert!(!persp.set_aspect(f32::NEG_INFINITY));
        match persp.kind {
            CameraKind::Perspective { aspect, .. } => {
                assert!((aspect - 4.0 / 3.0).abs() < 1e-6);
            }
            CameraKind::Orthographic { .. } => panic!("expected perspective camera"),
        }

        // Orthographic cameras must ignore set_aspect and return false.
        let mut ortho = CameraRecord::new_orthographic(-2.0, 2.0, -1.0, 1.0, 0.1, 100.0);
        assert!(!ortho.set_aspect(1.5));
        assert_eq!(
            ortho.kind,
            CameraKind::Orthographic {
                left: -2.0,
                right: 2.0,
                bottom: -1.0,
                top: 1.0,
                near: 0.1,
                far: 100.0,
            }
        );
    }
}
