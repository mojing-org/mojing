//! Self-contained binary asset loaders that import directly into `Engine`.
//!
//! Decoding happens entirely in Rust (both native and WASM) so embedded mesh buffers, textures,
//! PBR materials, and scene hierarchies are uploaded to the GPU without round-tripping through
//! JavaScript object graphs.

/// Binary glTF 2.0 (`.glb`) scene, geometry, texture, and PBR material importer.
pub mod gltf_loader;
