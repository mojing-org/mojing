# Contributing to Mojing (`《墨经》`)

Thank you for your interest in contributing to **Mojing**!

## Development Methodology

This repository strictly follows **Spec-Driven Development (SDD)**, **Test-Driven Development (TDD)**, and **Conventional Commits v1.0.0**:

1. **Spec-Driven Development (SDD)**: Every non-trivial feature starts with `specs/<NNN>-<feature>/{spec.md,plan.md,tasks.md}` complying with [`specs/constitution.md`](./specs/constitution.md).
2. **Test-Driven Development (TDD)**: Always author unit tests, layout assertions, error-code checks, and (for rendering changes) Native Headless Golden Image tests *before* writing implementation code (Red → Green → Refactor).
3. **Conventional Commits v1.0.0**: All commit messages follow `<type>(<scope>): <description>` (e.g., `feat(core): add frustum plane extraction`, `fix(renderer): snap shadow texels`).

## Local Verification Commands

Before opening a Pull Request, verify all quality gates pass locally:

```bash
# 1. Run all workspace unit tests + 7 Native Headless Golden Image tests
cargo test --workspace

# 2. Verify zero OS-specific leakage on wasm32-unknown-unknown
cargo check -p mojing --target wasm32-unknown-unknown

# 3. Verify optional native feature & interactive desktop example compile
cargo check -p mojing --features native
cargo check -p mojing-native --example desktop_demo

# 4. Verify zero Rustdoc warnings across the workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

# 5. Verify crates.io package manifests & file lists
cargo package --list --allow-dirty -p mojing-core
cargo package --list --allow-dirty -p mojing-native
cargo package --list --allow-dirty -p mojing
```

> To refresh Native Headless Golden Image baselines after an intentional visual change, run:
> `UPDATE_GOLDEN=1 cargo test -p mojing-native`
