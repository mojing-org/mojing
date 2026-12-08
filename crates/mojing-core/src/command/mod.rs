//! Binary Command Buffer wire protocol decoder and client-to-engine ID mapping tables.
//!
//! To minimize JS-to-WASM FFI overhead, the TypeScript SDK batches scene mutations into a single
//! flat, 4-byte-aligned, little-endian byte buffer and flushes it once per frame via
//! `Engine::execute_command_buffer`.
//!
//! # Wire Framing
//! Every stream is a contiguous sequence of variable-length command packets:
//! ```text
//! Offset  Type               Field
//! 0..4    u32 (LE)           opcode (see `opcode::*`)
//! 4..8    u32 (LE)           payload_byte_len (must be a multiple of 4)
//! 8..8+N  [u8; N]            4-byte-aligned little-endian payload words (`u32` / IEEE-754 `f32`)
//! ```
//!
//! Optional client IDs (such as detached `parent_id` in `SET_PARENT` or absent PBR textures) are
//! encoded using the sentinel `u32::MAX` (`NO_TEXTURE_ID`). Booleans are encoded as `u32`
//! (`0 => false`, non-zero `=> true`).

use std::collections::HashMap;

use glam::{Quat, Vec3, Vec4};

use crate::error::{MojingError, MojingResult};
use crate::geometry::{GeometryData, VertexPbr};
use crate::renderer::graph::{BloomConfig, RenderConfig, ToneMappingMode};
use crate::renderer::shadow::DirectionalShadowConfig;
use crate::resource::{
    AlphaMode, BasicMaterialData, CameraKey, CullMode, GeometryKey, MaterialKey, NodeKey,
    TextureKey,
};
use crate::scene::instanced_pool::{InstancedPoolKey, TransformMode};
use crate::scene::light::{LightKey, LightKind};
use crate::scene::{BackgroundMode, CameraKind, CameraRecord, Transform};

/// Binary Command Buffer opcodes allocated across specs 001–002 (4-byte aligned little-endian).
///
/// Each constant's documentation specifies the exact payload byte layout immediately following
/// the 8-byte `[opcode: u32, payload_len: u32]` packet header.
pub mod opcode {
    /// `0x01` (12 bytes): `[client_id: u32 @ 0, layers: u32 @ 4, visible: u32 @ 8]`.
    pub const CREATE_NODE: u32 = 0x01;
    /// `0x02` (4 bytes): `[client_id: u32 @ 0]`.
    pub const DESTROY_NODE: u32 = 0x02;
    /// `0x03` (8 bytes): `[child_id: u32 @ 0, parent_id: u32 @ 4 (u32::MAX = detach to root)]`.
    pub const SET_PARENT: u32 = 0x03;
    /// `0x04` (44 bytes): `[node_id: u32 @ 0, pos: vec3<f32> @ 4, quat_xyzw: vec4<f32> @ 16, scale: vec3<f32> @ 32]`.
    pub const SET_TRANSFORM_TRS: u32 = 0x04;
    /// `0x05` (8 bytes): `[node_id: u32 @ 0, visible: u32 @ 4]`.
    pub const SET_VISIBLE: u32 = 0x05;
    /// `0x06` (8 bytes): `[node_id: u32 @ 0, layers: u32 @ 4]`.
    pub const SET_LAYERS: u32 = 0x06;
    /// `0x07` (16 bytes): `[rgba: vec4<f32> @ 0]` (sets `BackgroundMode::Solid`).
    pub const SET_BACKGROUND_COLOR: u32 = 0x07;
    /// `0x08` (28 bytes): `[tag: u32 @ 0 (0=Solid, 1=Skybox, 2=Transparent), color: vec4<f32> @ 4, blur: f32 @ 20, intensity: f32 @ 24]`.
    pub const SET_BACKGROUND_MODE: u32 = 0x08;

    /// `0x10` (64 bytes): `[cam_id: u32 @ 0, kind: u32 @ 4 (0=Persp, 1=Ortho), layers: u32 @ 8, pos: vec3<f32> @ 12, quat_xyzw: vec4<f32> @ 24, params: [f32; 6] @ 40]`.
    ///
    /// For `kind == 0` (Perspective): `params[0..4] = [fov_y_rad, aspect, near, far]`.
    /// For `kind != 0` (Orthographic): `params[0..6] = [left, right, bottom, top, near, far]`.
    pub const CREATE_CAMERA: u32 = 0x10;
    /// `0x11` (64 bytes): same payload layout as `CREATE_CAMERA`, updating an existing camera.
    pub const UPDATE_CAMERA: u32 = 0x11;
    /// `0x12` (4 bytes): `[cam_id: u32 @ 0]`.
    pub const DESTROY_CAMERA: u32 = 0x12;

    /// `0x20` (`12 + 48 * V + 4 * I` bytes): `[geo_id: u32 @ 0, vert_count: u32 @ 4, idx_count: u32 @ 8, vertices: [VertexPbr; V] @ 12, indices: [u32; I] @ 12 + 48*V]`.
    pub const CREATE_GEOMETRY: u32 = 0x20;
    /// `0x21` (4 bytes): `[geo_id: u32 @ 0]`.
    pub const DESTROY_GEOMETRY: u32 = 0x21;
    /// `0x22` (16 bytes): `[node_id: u32 @ 0, geo_id: u32 @ 4, mat_id: u32 @ 8, flags: u32 @ 12 (bit 0 = cast_shadow, bit 1 = receive_shadow)]`.
    pub const ATTACH_MESH: u32 = 0x22;
    /// `0x23` (4 bytes): `[node_id: u32 @ 0]`.
    pub const DETACH_MESH: u32 = 0x23;
    /// `0x24` (8 bytes): `[node_id: u32 @ 0, flags: u32 @ 4 (bit 0 = cast_shadow, bit 1 = receive_shadow)]`.
    pub const SET_MESH_FLAGS: u32 = 0x24;

    /// `0x31` (4 bytes): `[tex_id: u32 @ 0]`.
    pub const DESTROY_TEXTURE: u32 = 0x31;
    /// `0x32` (24 bytes): `[mat_id: u32 @ 0, base_color: vec4<f32> @ 4, cull_mode: u32 @ 20]`.
    pub const CREATE_BASIC_MATERIAL: u32 = 0x32;
    /// `0x33` (80 bytes): `[mat_id: u32 @ 0, WirePbrMaterial (76 bytes) @ 4]`.
    pub const CREATE_PBR_MATERIAL: u32 = 0x33;
    /// `0x34` (80 bytes): `[mat_id: u32 @ 0, WirePbrMaterial (76 bytes) @ 4]` (live-updates uniform & bind group).
    pub const UPDATE_PBR_MATERIAL: u32 = 0x34;
    /// `0x36` (4 bytes): `[mat_id: u32 @ 0]`.
    pub const DESTROY_MATERIAL: u32 = 0x36;
    /// `0x37` (24 bytes): `[mat_id: u32 @ 0, slot: u32 @ 4, value: vec4<f32> @ 8]`.
    pub const UPDATE_CUSTOM_UNIFORM: u32 = 0x37;

    /// `0x40` (68 bytes): `[light_id: u32 @ 0, kind: u32 @ 4 (0=Dir, 1=Point, _=Spot), enabled: u32 @ 8, cast_shadow: u32 @ 12, pos: vec3 @ 16, dir: vec3 @ 28, color: vec3 @ 40, intensity: f32 @ 52, range: f32 @ 56, inner_cone_cos: f32 @ 60, outer_cone_cos: f32 @ 64]`.
    pub const CREATE_LIGHT: u32 = 0x40;
    /// `0x41` (68 bytes): same payload layout as `CREATE_LIGHT`, updating an existing light.
    pub const UPDATE_LIGHT: u32 = 0x41;
    /// `0x42` (4 bytes): `[light_id: u32 @ 0]`.
    pub const DESTROY_LIGHT: u32 = 0x42;
    /// `0x43` (8 bytes): `[intensity: f32 @ 0, rotation_rad: f32 @ 4]`.
    pub const SET_ENV_PARAMS: u32 = 0x43;
    /// `0x44` (40 bytes): `[light_id: u32 @ 0, map_size: u32 @ 4, left..far: [f32; 6] @ 8, depth_bias: f32 @ 32, normal_bias: f32 @ 36]`.
    pub const SET_LIGHT_SHADOW: u32 = 0x44;

    /// `0x50` (24 bytes): `[pool_id: u32 @ 0, geo_id: u32 @ 4, mat_id: u32 @ 8, capacity: u32 @ 12, transform_mode: u32 @ 16 (0=Trs, 1=Mat4), gpu_culling: u32 @ 20]`.
    pub const CREATE_INSTANCED_POOL: u32 = 0x50;
    /// `0x51` (8 bytes): `[pool_id: u32 @ 0, new_capacity: u32 @ 4]`.
    pub const RESERVE_INSTANCED_POOL: u32 = 0x51;
    /// `0x52` (8 bytes): `[pool_id: u32 @ 0, active_count: u32 @ 4]`.
    pub const SET_POOL_COUNT: u32 = 0x52;
    /// `0x53` (16 bytes): `[pool_id: u32 @ 0, start: u32 @ 4, count: u32 @ 8, mask: u32 @ 12 (1=transforms, 2=colors, 4=user_data, 8=flags)]`.
    pub const MARK_POOL_DIRTY_RANGE: u32 = 0x53;
    /// `0x54` (20 bytes): `[pool_id: u32 @ 0, gpu_culling: u32 @ 4, visible: u32 @ 8, layers: u32 @ 12, shadow_flags: u32 @ 16]`.
    pub const SET_POOL_FLAGS: u32 = 0x54;
    /// `0x55` (4 bytes): `[pool_id: u32 @ 0]`.
    pub const DESTROY_INSTANCED_POOL: u32 = 0x55;

    /// `0x60` (32 bytes): `[msaa_samples: u32 @ 0, tone_mapping: u32 @ 4, exposure: f32 @ 8, bloom_enabled: u32 @ 12, bloom_threshold: f32 @ 16, bloom_knee: f32 @ 20, bloom_intensity: f32 @ 24, bloom_radius: f32 @ 28]`.
    pub const SET_RENDER_CONFIG: u32 = 0x60;
    /// `0x61` (4 bytes): `[enabled: u32 @ 0]` (locks culling frustum & draws debug wireframe).
    pub const SET_FREEZE_CULLING: u32 = 0x61;
}

/// Sentinel wire ID (`u32::MAX`) indicating an unset/absent optional texture or parent reference.
pub const NO_TEXTURE_ID: u32 = u32::MAX;

/// Maps client-assigned monotonic `u32` IDs to internal generational `SlotMap` keys across every
/// engine resource category.
#[derive(Debug, Default)]
pub struct ClientIdTable {
    /// Client node ID -> `Scene::nodes` key.
    pub nodes: HashMap<u32, NodeKey>,
    /// Client camera ID -> `Scene::cameras` key.
    pub cameras: HashMap<u32, CameraKey>,
    /// Client geometry ID -> `Engine` mega-buffer slice key.
    pub geometries: HashMap<u32, GeometryKey>,
    /// Client material ID -> `Engine` material record key.
    pub materials: HashMap<u32, MaterialKey>,
    /// Client texture ID -> `TextureManager` texture key.
    pub textures: HashMap<u32, TextureKey>,
    /// Client light ID -> `Scene::lights` key.
    pub lights: HashMap<u32, LightKey>,
    /// Client instanced pool ID -> `Engine::instanced_pools` key.
    pub instanced_pools: HashMap<u32, InstancedPoolKey>,
}

/// Wire payload (`76` bytes after `mat_id`) for PBR material creation and live updates using
/// client texture IDs prior to resolution into `TextureKey`s.
#[derive(Debug, Copy, Clone)]
pub struct WirePbrMaterial {
    /// Linear RGBA base-color factor (payload offset `0..16`).
    pub base_color: Vec4,
    /// Metallic factor in `[0, 1]` (offset `16..20`).
    pub metallic: f32,
    /// Perceptual roughness factor in `[0.04, 1]` (offset `20..24`).
    pub roughness: f32,
    /// Tangent-space normal map scale (offset `24..28`).
    pub normal_scale: f32,
    /// Ambient occlusion blend strength (offset `28..32`).
    pub occlusion_strength: f32,
    /// Linear RGB emissive factor (offset `32..44`).
    pub emissive: Vec3,
    /// Alpha cutoff for `AlphaMode::Mask` (offset `44..48`).
    pub alpha_cutoff: f32,
    /// Decoded `AlphaMode` (offset `48..52`).
    pub alpha_mode: AlphaMode,
    /// Decoded `CullMode` (offset `52..56`).
    pub cull_mode: CullMode,
    /// Optional client texture ID for base color (`NO_TEXTURE_ID => None`, offset `56..60`).
    pub base_color_tex_id: Option<u32>,
    /// Optional client texture ID for tangent-space normal map (offset `60..64`).
    pub normal_tex_id: Option<u32>,
    /// Optional client texture ID for metallic-roughness map (offset `64..68`).
    pub metallic_roughness_tex_id: Option<u32>,
    /// Optional client texture ID for ambient occlusion map (offset `68..72`).
    pub occlusion_tex_id: Option<u32>,
    /// Optional client texture ID for emissive map (offset `72..76`).
    pub emissive_tex_id: Option<u32>,
}

/// Typed, validated command emitted by `decode_command_stream` and executed sequentially by `Engine`.
#[derive(Debug)]
pub enum DecodedCommand {
    /// Creates a new scene node (`opcode::CREATE_NODE`).
    CreateNode {
        client_id: u32,
        layers: u32,
        visible: bool,
    },
    /// Destroys a scene node (`opcode::DESTROY_NODE`).
    DestroyNode {
        client_id: u32,
    },
    /// Reparents `child_id` under `parent_id`, or detaches it to root if `None` (`opcode::SET_PARENT`).
    SetParent {
        child_id: u32,
        parent_id: Option<u32>,
    },
    /// Updates a node's local TRS transform (`opcode::SET_TRANSFORM_TRS`).
    SetTransformTrs {
        node_id: u32,
        transform: Transform,
    },
    /// Toggles a node's local visibility flag (`opcode::SET_VISIBLE`).
    SetVisible {
        node_id: u32,
        visible: bool,
    },
    /// Sets a node's 32-bit visibility layer bitmask (`opcode::SET_LAYERS`).
    SetLayers {
        node_id: u32,
        layers: u32,
    },
    /// Configures the scene background mode (`opcode::SET_BACKGROUND_COLOR` / `SET_BACKGROUND_MODE`).
    SetBackground {
        mode: BackgroundMode,
    },
    /// Registers a new camera (`opcode::CREATE_CAMERA`).
    CreateCamera {
        cam_id: u32,
        camera: CameraRecord,
    },
    /// Updates an existing camera's projection, pose, and layers (`opcode::UPDATE_CAMERA`).
    UpdateCamera {
        cam_id: u32,
        camera: CameraRecord,
    },
    /// Destroys a camera (`opcode::DESTROY_CAMERA`).
    DestroyCamera {
        cam_id: u32,
    },
    /// Uploads validated interleaved `VertexPbr` geometry (`opcode::CREATE_GEOMETRY`).
    CreateGeometry {
        geo_id: u32,
        data: GeometryData,
    },
    /// Destroys a geometry handle (`opcode::DESTROY_GEOMETRY`).
    DestroyGeometry {
        geo_id: u32,
    },
    /// Binds a geometry and material to a node (`opcode::ATTACH_MESH`).
    AttachMesh {
        node_id: u32,
        geo_id: u32,
        mat_id: u32,
        flags: u32,
    },
    /// Detaches any bound mesh from a node (`opcode::DETACH_MESH`).
    DetachMesh {
        node_id: u32,
    },
    /// Destroys a texture created via `Engine::create_texture_rgba8` (`opcode::DESTROY_TEXTURE`).
    DestroyTexture {
        tex_id: u32,
    },
    /// Creates an unlit baseline material (`opcode::CREATE_BASIC_MATERIAL`).
    CreateBasicMaterial {
        mat_id: u32,
        material: BasicMaterialData,
    },
    /// Creates a Metallic-Roughness PBR material (`opcode::CREATE_PBR_MATERIAL`).
    CreatePbrMaterial {
        mat_id: u32,
        material: WirePbrMaterial,
    },
    /// Updates an existing PBR material's uniform buffer and texture bindings (`opcode::UPDATE_PBR_MATERIAL`).
    UpdatePbrMaterial {
        mat_id: u32,
        material: WirePbrMaterial,
    },
    /// Destroys a material (`opcode::DESTROY_MATERIAL`).
    DestroyMaterial {
        mat_id: u32,
    },
    /// Updates one `vec4<f32>` uniform slot on a `CustomShaderMaterial` (`opcode::UPDATE_CUSTOM_UNIFORM`).
    UpdateCustomUniform {
        mat_id: u32,
        slot: u32,
        value: [f32; 4],
    },
    /// Creates an analytical light (`opcode::CREATE_LIGHT`).
    CreateLight {
        light_id: u32,
        enabled: bool,
        kind: LightKind,
    },
    /// Updates an existing analytical light (`opcode::UPDATE_LIGHT`).
    UpdateLight {
        light_id: u32,
        enabled: bool,
        kind: LightKind,
    },
    /// Destroys an analytical light (`opcode::DESTROY_LIGHT`).
    DestroyLight {
        light_id: u32,
    },
    /// Updates scene IBL intensity and Y-axis rotation (`opcode::SET_ENV_PARAMS`).
    SetEnvParams {
        intensity: f32,
        rotation_rad: f32,
    },
    /// Allocates a new GPU-driven instanced object pool (`opcode::CREATE_INSTANCED_POOL`).
    CreateInstancedPool {
        pool_id: u32,
        geo_id: u32,
        mat_id: u32,
        capacity: u32,
        transform_mode: TransformMode,
        gpu_culling: bool,
    },
    /// Grows an instanced pool's capacity while preserving existing slots (`opcode::RESERVE_INSTANCED_POOL`).
    ReserveInstancedPool {
        pool_id: u32,
        new_capacity: u32,
    },
    /// Sets the active instance count of an instanced pool (`opcode::SET_POOL_COUNT`).
    SetPoolCount {
        pool_id: u32,
        active_count: u32,
    },
    /// Marks a channel-masked instance range dirty for partial GPU upload (`opcode::MARK_POOL_DIRTY_RANGE`).
    MarkPoolDirtyRange {
        pool_id: u32,
        start: u32,
        count: u32,
        mask: u32,
    },
    /// Updates pool-level culling, visibility, layer mask, and shadow flags (`opcode::SET_POOL_FLAGS`).
    SetPoolFlags {
        pool_id: u32,
        gpu_culling: bool,
        visible: bool,
        layers: u32,
        shadow_flags: u32,
    },
    /// Destroys an instanced object pool and releases its GPU buffers (`opcode::DESTROY_INSTANCED_POOL`).
    DestroyInstancedPool {
        pool_id: u32,
    },
    /// Updates shadow flags on a node's attached mesh (`opcode::SET_MESH_FLAGS`).
    SetMeshFlags {
        node_id: u32,
        flags: u32,
    },
    /// Configures directional light shadow frustum bounds, resolution, and biases (`opcode::SET_LIGHT_SHADOW`).
    SetLightShadow {
        light_id: u32,
        config: DirectionalShadowConfig,
    },
    /// Updates global HDR/MSAA/Bloom/ToneMapping configuration (`opcode::SET_RENDER_CONFIG`).
    SetRenderConfig {
        config: RenderConfig,
    },
    /// Toggles debug frustum-culling freeze mode (`opcode::SET_FREEZE_CULLING`).
    SetFreezeCulling {
        enabled: bool,
    },
}

/// Bounds-checked little-endian binary reader operating over a command stream or packet payload.
struct Cursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.offset)
    }

    fn read_u32(&mut self) -> MojingResult<u32> {
        if self.remaining() < 4 {
            return Err(MojingError::CommandDecodeError(
                "Unexpected EOF reading u32".into(),
            ));
        }
        let val = u32::from_le_bytes(self.bytes[self.offset..self.offset + 4].try_into().unwrap());
        self.offset += 4;
        Ok(val)
    }

    fn read_opt_id(&mut self) -> MojingResult<Option<u32>> {
        let v = self.read_u32()?;
        Ok((v != NO_TEXTURE_ID).then_some(v))
    }

    fn read_f32(&mut self) -> MojingResult<f32> {
        Ok(f32::from_bits(self.read_u32()?))
    }

    fn read_vec3(&mut self) -> MojingResult<Vec3> {
        Ok(Vec3::new(
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
        ))
    }

    fn read_vec4(&mut self) -> MojingResult<Vec4> {
        Ok(Vec4::new(
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
            self.read_f32()?,
        ))
    }

    fn read_slice(&mut self, len: usize) -> MojingResult<&'a [u8]> {
        if self.remaining() < len {
            return Err(MojingError::CommandDecodeError(format!(
                "Truncated payload: expected {len} bytes, {} remaining",
                self.remaining()
            )));
        }
        let slice = &self.bytes[self.offset..self.offset + len];
        self.offset += len;
        Ok(slice)
    }
}

/// Decodes the 76-byte `WirePbrMaterial` tail shared by `CREATE_PBR_MATERIAL` and `UPDATE_PBR_MATERIAL`.
fn read_wire_pbr(p: &mut Cursor<'_>) -> MojingResult<WirePbrMaterial> {
    let base_color = p.read_vec4()?;
    let metallic = p.read_f32()?;
    let roughness = p.read_f32()?;
    let normal_scale = p.read_f32()?;
    let occlusion_strength = p.read_f32()?;
    let emissive = p.read_vec3()?;
    let alpha_cutoff = p.read_f32()?;
    let alpha_mode = AlphaMode::from_u32(p.read_u32()?);
    let cull_mode = CullMode::from_u32(p.read_u32()?);
    let base_color_tex_id = p.read_opt_id()?;
    let normal_tex_id = p.read_opt_id()?;
    let metallic_roughness_tex_id = p.read_opt_id()?;
    let occlusion_tex_id = p.read_opt_id()?;
    let emissive_tex_id = p.read_opt_id()?;
    Ok(WirePbrMaterial {
        base_color,
        metallic,
        roughness,
        normal_scale,
        occlusion_strength,
        emissive,
        alpha_cutoff,
        alpha_mode,
        cull_mode,
        base_color_tex_id,
        normal_tex_id,
        metallic_roughness_tex_id,
        occlusion_tex_id,
        emissive_tex_id,
    })
}

/// Decodes the 68-byte unified light payload shared by `CREATE_LIGHT` and `UPDATE_LIGHT`.
fn read_wire_light(p: &mut Cursor<'_>) -> MojingResult<(u32, bool, LightKind)> {
    let light_id = p.read_u32()?;
    let kind_tag = p.read_u32()?;
    let enabled = p.read_u32()? != 0;
    let cast_shadow = p.read_u32()? != 0;
    let position = p.read_vec3()?;
    let direction = p.read_vec3()?;
    let color = p.read_vec3()?;
    let intensity = p.read_f32()?;
    let range = p.read_f32()?;
    let inner_cone_cos = p.read_f32()?;
    let outer_cone_cos = p.read_f32()?;

    let kind = match kind_tag {
        0 => LightKind::Directional {
            direction,
            color,
            intensity,
            cast_shadow,
        },
        1 => LightKind::Point {
            position,
            color,
            intensity,
            range,
        },
        _ => LightKind::Spot {
            position,
            direction,
            color,
            intensity,
            range,
            inner_cone_cos,
            outer_cone_cos,
        },
    };
    Ok((light_id, enabled, kind))
}

/// Decodes a complete 4-byte-aligned binary command stream into a vector of validated
/// `DecodedCommand`s.
///
/// Each packet is bounded strictly by its declared `payload_len` sub-slice so a truncated or
/// malformed packet cannot desynchronize subsequent reads.
///
/// # Errors
/// - `MojingError::CommandDecodeError` if the stream or any packet payload is not 4-byte aligned,
///   truncated, overflows size calculations, or contains an unrecognized opcode.
/// - `MojingError::BufferLayoutError` / `OutOfBounds` propagated from `GeometryData::from_attributes`
///   when decoding `opcode::CREATE_GEOMETRY`.
pub fn decode_command_stream(bytes: &[u8]) -> MojingResult<Vec<DecodedCommand>> {
    if bytes.len() % 4 != 0 {
        return Err(MojingError::CommandDecodeError(format!(
            "Command buffer byte length ({}) must be 4-byte aligned",
            bytes.len()
        )));
    }

    let mut reader = Cursor::new(bytes);
    let mut commands = Vec::new();

    while reader.remaining() > 0 {
        let op = reader.read_u32()?;
        let payload_len = reader.read_u32()? as usize;
        if payload_len % 4 != 0 {
            return Err(MojingError::CommandDecodeError(format!(
                "Opcode 0x{op:02x} payload length ({payload_len}) is not 4-byte aligned"
            )));
        }
        // Isolate each command in its own sub-cursor so malformed payloads fail cleanly at packet bounds.
        let payload_bytes = reader.read_slice(payload_len)?;
        let mut p = Cursor::new(payload_bytes);

        let cmd = match op {
            opcode::CREATE_NODE => DecodedCommand::CreateNode {
                client_id: p.read_u32()?,
                layers: p.read_u32()?,
                visible: p.read_u32()? != 0,
            },
            opcode::DESTROY_NODE => DecodedCommand::DestroyNode {
                client_id: p.read_u32()?,
            },
            opcode::SET_PARENT => {
                let child_id = p.read_u32()?;
                let raw_parent = p.read_u32()?;
                DecodedCommand::SetParent {
                    child_id,
                    parent_id: if raw_parent == u32::MAX {
                        None
                    } else {
                        Some(raw_parent)
                    },
                }
            }
            opcode::SET_TRANSFORM_TRS => {
                let node_id = p.read_u32()?;
                let position = p.read_vec3()?;
                let rot_v4 = p.read_vec4()?;
                let scale = p.read_vec3()?;
                DecodedCommand::SetTransformTrs {
                    node_id,
                    transform: Transform {
                        position,
                        rotation: Quat::from_vec4(rot_v4).normalize(),
                        scale,
                    },
                }
            }
            opcode::SET_VISIBLE => DecodedCommand::SetVisible {
                node_id: p.read_u32()?,
                visible: p.read_u32()? != 0,
            },
            opcode::SET_LAYERS => DecodedCommand::SetLayers {
                node_id: p.read_u32()?,
                layers: p.read_u32()?,
            },
            opcode::SET_BACKGROUND_COLOR => DecodedCommand::SetBackground {
                mode: BackgroundMode::Solid(p.read_vec4()?.to_array()),
            },
            opcode::SET_BACKGROUND_MODE => {
                let tag = p.read_u32()?;
                let color = p.read_vec4()?.to_array();
                let blur = p.read_f32()?;
                let intensity = p.read_f32()?;
                let mode = match tag {
                    1 => BackgroundMode::Skybox { blur, intensity },
                    2 => BackgroundMode::Transparent,
                    _ => BackgroundMode::Solid(color),
                };
                DecodedCommand::SetBackground { mode }
            }
            opcode::CREATE_CAMERA | opcode::UPDATE_CAMERA => {
                let cam_id = p.read_u32()?;
                let kind_tag = p.read_u32()?;
                let layers = p.read_u32()?;
                let position = p.read_vec3()?;
                let rot = Quat::from_vec4(p.read_vec4()?).normalize();
                let p0 = p.read_f32()?;
                let p1 = p.read_f32()?;
                let p2 = p.read_f32()?;
                let p3 = p.read_f32()?;
                let p4 = p.read_f32()?;
                let p5 = p.read_f32()?;
                let kind = if kind_tag == 0 {
                    CameraKind::Perspective {
                        fov_y_rad: p0,
                        aspect: p1,
                        near: p2,
                        far: p3,
                    }
                } else {
                    CameraKind::Orthographic {
                        left: p0,
                        right: p1,
                        bottom: p2,
                        top: p3,
                        near: p4,
                        far: p5,
                    }
                };
                let camera = CameraRecord {
                    kind,
                    position,
                    rotation: rot,
                    layers,
                };
                if op == opcode::CREATE_CAMERA {
                    DecodedCommand::CreateCamera { cam_id, camera }
                } else {
                    DecodedCommand::UpdateCamera { cam_id, camera }
                }
            }
            opcode::DESTROY_CAMERA => DecodedCommand::DestroyCamera {
                cam_id: p.read_u32()?,
            },
            opcode::CREATE_GEOMETRY => {
                let geo_id = p.read_u32()?;
                let vert_count = p.read_u32()? as usize;
                let idx_count = p.read_u32()? as usize;
                let vert_bytes_len = vert_count
                    .checked_mul(std::mem::size_of::<VertexPbr>())
                    .ok_or_else(|| MojingError::CommandDecodeError("vertex size overflow".into()))?;
                let idx_bytes_len = idx_count
                    .checked_mul(4)
                    .ok_or_else(|| MojingError::CommandDecodeError("index size overflow".into()))?;

                let vert_bytes = p.read_slice(vert_bytes_len)?;
                let idx_bytes = p.read_slice(idx_bytes_len)?;

                let mut positions = Vec::with_capacity(vert_count);
                let mut normals = Vec::with_capacity(vert_count);
                let mut uvs = Vec::with_capacity(vert_count);
                let mut tangents = Vec::with_capacity(vert_count);
                // Wire vertices are pre-interleaved in exact 48-byte `VertexPbr` layout (12 x f32).
                for chunk in vert_bytes.chunks_exact(48) {
                    let floats: [f32; 12] = *bytemuck::from_bytes(chunk);
                    positions.push([floats[0], floats[1], floats[2]]);
                    normals.push([floats[3], floats[4], floats[5]]);
                    uvs.push([floats[6], floats[7]]);
                    tangents.push([floats[8], floats[9], floats[10], floats[11]]);
                }
                let mut indices = Vec::with_capacity(idx_count);
                for chunk in idx_bytes.chunks_exact(4) {
                    indices.push(u32::from_le_bytes(chunk.try_into().unwrap()));
                }
                let data = GeometryData::from_attributes(
                    &positions,
                    Some(&normals),
                    Some(&uvs),
                    Some(&tangents),
                    Some(&indices),
                )?;
                DecodedCommand::CreateGeometry { geo_id, data }
            }
            opcode::DESTROY_GEOMETRY => DecodedCommand::DestroyGeometry {
                geo_id: p.read_u32()?,
            },
            opcode::ATTACH_MESH => DecodedCommand::AttachMesh {
                node_id: p.read_u32()?,
                geo_id: p.read_u32()?,
                mat_id: p.read_u32()?,
                flags: p.read_u32()?,
            },
            opcode::DETACH_MESH => DecodedCommand::DetachMesh {
                node_id: p.read_u32()?,
            },
            opcode::SET_MESH_FLAGS => DecodedCommand::SetMeshFlags {
                node_id: p.read_u32()?,
                flags: p.read_u32()?,
            },
            opcode::DESTROY_TEXTURE => DecodedCommand::DestroyTexture {
                tex_id: p.read_u32()?,
            },
            opcode::CREATE_BASIC_MATERIAL => {
                let mat_id = p.read_u32()?;
                let base_color = p.read_vec4()?;
                let cull_mode = CullMode::from_u32(p.read_u32()?);
                DecodedCommand::CreateBasicMaterial {
                    mat_id,
                    material: BasicMaterialData {
                        base_color,
                        cull_mode,
                    },
                }
            }
            opcode::CREATE_PBR_MATERIAL => {
                let mat_id = p.read_u32()?;
                let material = read_wire_pbr(&mut p)?;
                DecodedCommand::CreatePbrMaterial { mat_id, material }
            }
            opcode::UPDATE_PBR_MATERIAL => {
                let mat_id = p.read_u32()?;
                let material = read_wire_pbr(&mut p)?;
                DecodedCommand::UpdatePbrMaterial { mat_id, material }
            }
            opcode::DESTROY_MATERIAL => DecodedCommand::DestroyMaterial {
                mat_id: p.read_u32()?,
            },
            opcode::UPDATE_CUSTOM_UNIFORM => DecodedCommand::UpdateCustomUniform {
                mat_id: p.read_u32()?,
                slot: p.read_u32()?,
                value: p.read_vec4()?.to_array(),
            },
            opcode::CREATE_LIGHT => {
                let (light_id, enabled, kind) = read_wire_light(&mut p)?;
                DecodedCommand::CreateLight {
                    light_id,
                    enabled,
                    kind,
                }
            }
            opcode::UPDATE_LIGHT => {
                let (light_id, enabled, kind) = read_wire_light(&mut p)?;
                DecodedCommand::UpdateLight {
                    light_id,
                    enabled,
                    kind,
                }
            }
            opcode::DESTROY_LIGHT => DecodedCommand::DestroyLight {
                light_id: p.read_u32()?,
            },
            opcode::SET_ENV_PARAMS => DecodedCommand::SetEnvParams {
                intensity: p.read_f32()?,
                rotation_rad: p.read_f32()?,
            },
            opcode::SET_LIGHT_SHADOW => DecodedCommand::SetLightShadow {
                light_id: p.read_u32()?,
                config: DirectionalShadowConfig {
                    map_size: p.read_u32()?,
                    left: p.read_f32()?,
                    right: p.read_f32()?,
                    bottom: p.read_f32()?,
                    top: p.read_f32()?,
                    near: p.read_f32()?,
                    far: p.read_f32()?,
                    depth_bias: p.read_f32()?,
                    normal_bias: p.read_f32()?,
                }
                .sanitized(),
            },
            opcode::CREATE_INSTANCED_POOL => DecodedCommand::CreateInstancedPool {
                pool_id: p.read_u32()?,
                geo_id: p.read_u32()?,
                mat_id: p.read_u32()?,
                capacity: p.read_u32()?,
                transform_mode: TransformMode::from_u32(p.read_u32()?),
                gpu_culling: p.read_u32()? != 0,
            },
            opcode::RESERVE_INSTANCED_POOL => DecodedCommand::ReserveInstancedPool {
                pool_id: p.read_u32()?,
                new_capacity: p.read_u32()?,
            },
            opcode::SET_POOL_COUNT => DecodedCommand::SetPoolCount {
                pool_id: p.read_u32()?,
                active_count: p.read_u32()?,
            },
            opcode::MARK_POOL_DIRTY_RANGE => DecodedCommand::MarkPoolDirtyRange {
                pool_id: p.read_u32()?,
                start: p.read_u32()?,
                count: p.read_u32()?,
                mask: p.read_u32()?,
            },
            opcode::SET_POOL_FLAGS => DecodedCommand::SetPoolFlags {
                pool_id: p.read_u32()?,
                gpu_culling: p.read_u32()? != 0,
                visible: p.read_u32()? != 0,
                layers: p.read_u32()?,
                shadow_flags: p.read_u32()?,
            },
            opcode::DESTROY_INSTANCED_POOL => DecodedCommand::DestroyInstancedPool {
                pool_id: p.read_u32()?,
            },
            opcode::SET_RENDER_CONFIG => DecodedCommand::SetRenderConfig {
                config: RenderConfig {
                    msaa_samples: p.read_u32()?,
                    tone_mapping: ToneMappingMode::from_u32(p.read_u32()?),
                    exposure: p.read_f32()?,
                    bloom: BloomConfig {
                        enabled: p.read_u32()? != 0,
                        threshold: p.read_f32()?,
                        knee: p.read_f32()?,
                        intensity: p.read_f32()?,
                        radius: p.read_f32()?,
                    },
                }
                .sanitized(),
            },
            opcode::SET_FREEZE_CULLING => DecodedCommand::SetFreezeCulling {
                enabled: p.read_u32()? != 0,
            },
            unknown => {
                return Err(MojingError::CommandDecodeError(format!(
                    "Unknown command opcode 0x{unknown:02x}"
                )));
            }
        };

        commands.push(cmd);
    }

    Ok(commands)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_cmd(buf: &mut Vec<u8>, op: u32, payload: &[u8]) {
        buf.extend_from_slice(&op.to_le_bytes());
        buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        buf.extend_from_slice(payload);
    }

    #[test]
    fn roundtrip_node_transform_and_material_commands() {
        let mut buf = Vec::new();
        let mut p1 = Vec::new();
        p1.extend_from_slice(&7u32.to_le_bytes());
        p1.extend_from_slice(&1u32.to_le_bytes());
        p1.extend_from_slice(&1u32.to_le_bytes());
        push_cmd(&mut buf, opcode::CREATE_NODE, &p1);

        let mut p2 = Vec::new();
        p2.extend_from_slice(&7u32.to_le_bytes());
        for f in [1.0f32, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0] {
            p2.extend_from_slice(&f.to_le_bytes());
        }
        push_cmd(&mut buf, opcode::SET_TRANSFORM_TRS, &p2);

        let cmds = decode_command_stream(&buf).unwrap();
        assert_eq!(cmds.len(), 2);
        match &cmds[1] {
            DecodedCommand::SetTransformTrs { node_id, transform } => {
                assert_eq!(*node_id, 7);
                assert_eq!(transform.position, Vec3::new(1.0, 2.0, 3.0));
                assert_eq!(transform.scale, Vec3::splat(2.0));
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[test]
    fn truncated_or_unaligned_stream_returns_command_decode_error() {
        assert_eq!(
            decode_command_stream(&[1, 2, 3]).unwrap_err().code(),
            "COMMAND_DECODE_ERROR"
        );
        let mut bad = Vec::new();
        bad.extend_from_slice(&opcode::CREATE_NODE.to_le_bytes());
        bad.extend_from_slice(&16u32.to_le_bytes());
        bad.extend_from_slice(&1u32.to_le_bytes());
        assert_eq!(
            decode_command_stream(&bad).unwrap_err().code(),
            "COMMAND_DECODE_ERROR"
        );
    }

    #[test]
    fn roundtrip_render_config_shadow_and_mesh_flags_commands() {
        let mut buf = Vec::new();

        // 0x60 SET_RENDER_CONFIG (32 bytes)
        let mut p_cfg = Vec::new();
        p_cfg.extend_from_slice(&4u32.to_le_bytes()); // msaa_samples
        p_cfg.extend_from_slice(&1u32.to_le_bytes()); // tone_mapping = Agx
        p_cfg.extend_from_slice(&1.35f32.to_le_bytes()); // exposure
        p_cfg.extend_from_slice(&1u32.to_le_bytes()); // bloom_enabled
        p_cfg.extend_from_slice(&0.85f32.to_le_bytes()); // threshold
        p_cfg.extend_from_slice(&0.4f32.to_le_bytes()); // knee
        p_cfg.extend_from_slice(&0.6f32.to_le_bytes()); // intensity
        p_cfg.extend_from_slice(&1.25f32.to_le_bytes()); // radius
        push_cmd(&mut buf, opcode::SET_RENDER_CONFIG, &p_cfg);

        // 0x24 SET_MESH_FLAGS (8 bytes): node 12, cast=false, receive=true (0b10)
        let mut p_flags = Vec::new();
        p_flags.extend_from_slice(&12u32.to_le_bytes());
        p_flags.extend_from_slice(&2u32.to_le_bytes());
        push_cmd(&mut buf, opcode::SET_MESH_FLAGS, &p_flags);

        // 0x44 SET_LIGHT_SHADOW (40 bytes)
        let mut p_shadow = Vec::new();
        p_shadow.extend_from_slice(&3u32.to_le_bytes()); // light_id
        p_shadow.extend_from_slice(&4096u32.to_le_bytes()); // map_size
        for f in [-20.0f32, 20.0, -18.0, 18.0, 0.25, 80.0, 0.0008, 2.0] {
            p_shadow.extend_from_slice(&f.to_le_bytes());
        }
        push_cmd(&mut buf, opcode::SET_LIGHT_SHADOW, &p_shadow);

        let cmds = decode_command_stream(&buf).unwrap();
        assert_eq!(cmds.len(), 3);

        match &cmds[0] {
            DecodedCommand::SetRenderConfig { config } => {
                assert_eq!(config.msaa_samples, 4);
                assert_eq!(config.tone_mapping, ToneMappingMode::Agx);
                assert!((config.exposure - 1.35).abs() < 1e-6);
                assert!(config.bloom.enabled);
                assert!((config.bloom.threshold - 0.85).abs() < 1e-6);
                assert!((config.bloom.knee - 0.4).abs() < 1e-6);
                assert!((config.bloom.intensity - 0.6).abs() < 1e-6);
                assert!((config.bloom.radius - 1.25).abs() < 1e-6);
            }
            other => panic!("expected SetRenderConfig, got {other:?}"),
        }

        match &cmds[1] {
            DecodedCommand::SetMeshFlags { node_id, flags } => {
                assert_eq!(*node_id, 12);
                assert_eq!(*flags, 2);
            }
            other => panic!("expected SetMeshFlags, got {other:?}"),
        }

        match &cmds[2] {
            DecodedCommand::SetLightShadow { light_id, config } => {
                assert_eq!(*light_id, 3);
                assert_eq!(config.map_size, 4096);
                assert_eq!(config.left, -20.0);
                assert_eq!(config.right, 20.0);
                assert_eq!(config.bottom, -18.0);
                assert_eq!(config.top, 18.0);
                assert_eq!(config.near, 0.25);
                assert_eq!(config.far, 80.0);
                assert!((config.depth_bias - 0.0008).abs() < 1e-6);
                assert!((config.normal_bias - 2.0).abs() < 1e-6);
            }
            other => panic!("expected SetLightShadow, got {other:?}"),
        }

        // Truncated SET_RENDER_CONFIG payload must fail cleanly with COMMAND_DECODE_ERROR.
        let mut bad = Vec::new();
        push_cmd(&mut bad, opcode::SET_RENDER_CONFIG, &[0u8; 16]);
        assert_eq!(
            decode_command_stream(&bad).unwrap_err().code(),
            "COMMAND_DECODE_ERROR"
        );
    }
}
