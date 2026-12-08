/// Strips WGSL line comments (`// ...`), multi-line block comments (`/* ... */`),
/// redundant indentation, and blank lines while preserving preprocessor directives
/// (`#import`, `#ifdef`, `#ifndef`, `#else`, `#endif`) and internal splice markers
/// (`// __GPUJS_...`).
pub fn minify_wgsl(src: &str) -> String {
    // 1. Strip /* ... */ block comments (preserving newlines so line structure stays valid).
    let bytes = src.as_bytes();
    let mut no_blocks = String::with_capacity(src.len());
    let mut i = 0;
    let mut depth = 0usize;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            depth += 1;
            i += 2;
            continue;
        }
        if depth > 0 {
            if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                depth -= 1;
                i += 2;
            } else {
                if bytes[i] == b'\n' {
                    no_blocks.push('\n');
                }
                i += 1;
            }
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        no_blocks.push(ch);
        i += ch.len_utf8();
    }

    // 2. Process line by line: preserve `// __GPUJS_` markers & `#...` directives; strip other `//` comments.
    let mut out = String::with_capacity(no_blocks.len());
    for raw_line in no_blocks.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.starts_with("// __GPUJS_") {
            out.push_str(trimmed);
            out.push('\n');
            continue;
        }
        let code_part = match trimmed.find("//") {
            Some(idx) => trimmed[..idx].trim_end(),
            None => trimmed,
        };
        if code_part.is_empty() {
            continue;
        }
        // Collapse consecutive internal spaces/tabs (preserving string literals in #import)
        if code_part.starts_with('#') {
            out.push_str(code_part);
        } else {
            let mut prev_space = false;
            for ch in code_part.chars() {
                if ch == ' ' || ch == '\t' {
                    if !prev_space {
                        out.push(' ');
                        prev_space = true;
                    }
                } else {
                    out.push(ch);
                    prev_space = false;
                }
            }
        }
        out.push('\n');
    }
    out
}
