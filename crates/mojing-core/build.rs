use std::env;
use std::fs;
use std::path::Path;

include!("src/shader/minify.rs");

fn process_dir(src_root: &Path, dir: &Path, out_root: &Path) {
    let entries = fs::read_dir(dir).expect("failed to read shaders directory");
    for entry in entries {
        let entry = entry.expect("failed to read dir entry");
        let path = entry.path();
        if path.is_dir() {
            process_dir(src_root, &path, out_root);
        } else if path.extension().and_then(|e| e.to_str()) == Some("wgsl") {
            println!("cargo:rerun-if-changed={}", path.display());
            let rel = path.strip_prefix(src_root).unwrap();
            let dst = out_root.join(rel);
            if let Some(parent) = dst.parent() {
                fs::create_dir_all(parent).expect("failed to create OUT_DIR shader parent");
            }
            let raw = fs::read_to_string(&path).expect("failed to read wgsl file");
            let minified = minify_wgsl(&raw);
            fs::write(&dst, minified).expect("failed to write minified wgsl file");
        }
    }
}

fn main() {
    println!("cargo:rerun-if-changed=src/shader/minify.rs");
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap();
    let out_dir = env::var("OUT_DIR").unwrap();
    let src_root = Path::new(&manifest_dir).join("src/shaders");
    let out_root = Path::new(&out_dir).join("shaders");
    println!("cargo:rerun-if-changed={}", src_root.display());
    process_dir(&src_root, &src_root, &out_root);
}
