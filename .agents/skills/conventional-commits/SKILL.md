---
name: conventional-commits
description: >-
  Enforces Conventional Commits v1.0.0 (https://www.conventionalcommits.org/zh-hans/v1.0.0/)
  for all git commits in this repository. Activate before crafting any commit
  message or executing `git commit`.
---

# Conventional Commits v1.0.0 Skill

All commits in this repository MUST strictly conform to **Conventional Commits v1.0.0**.

## Specification Format

```text
<type>[optional (<scope>)][optional !]: <description>

[optional body]

[optional footer(s)]
```

## Allowed `<type>` Values
- **`feat`**: Introduces a new feature (correlates with SemVer `MINOR`).
- **`fix`**: Patches a bug (correlates with SemVer `PATCH`).
- **`docs`**: Documentation, ADRs, SDD specs, or briefing-only changes.
- **`refactor`**: Code change that neither fixes a bug nor adds a feature.
- **`perf`**: Code change that improves performance.
- **`test`**: Adding missing tests or correcting existing tests (including Golden Image baselines).
- **`build`**: Changes affecting the build system, Cargo/npm workspaces, or external dependencies.
- **`ci`**: Changes to CI configuration files and scripts.
- **`style`**: Formatting, whitespace, lint-only changes with no semantic impact.
- **`chore`**: Maintenance tasks, tooling, repo skills, or `.gitignore` updates.
- **`revert`**: Reverts a previous commit (include `Refs: <sha>` in footer).

## Repository `<scope>` Conventions
Use concise, self-explanatory lowercase domain or module names that any external contributor can immediately understand:
- Crates / packages: `core`, `renderer`, `scene`, `geometry`, `native`, `wasm`, `sdk`, `playground`
- Meta / tooling: `repo`, `docs`, `specs`, `skills`, `deps`, `ci`

**Forbidden in Headers & Scopes**: NEVER put internal spec numbers (`001`, `002`), task IDs (`T001`), sprint/week labels (`Week 1`), or workflow gate names (`Gate 4`, `approve specs`) in the commit `<scope>` or `<description>`. If referencing a spec document, place it only in an optional git footer (`Spec: ...`).

## Mandatory Rules (v1.0.0)
1. `<type>` MUST be lowercase, followed immediately by optional `(<scope>)`, optional `!` (for breaking changes), `:`, and **exactly one space** before `<description>`.
2. `<description>` MUST be concise, imperative, and MUST NOT end with a period.
3. For **BREAKING CHANGES**, include `!` before `:` AND/OR a `BREAKING CHANGE: <explanation>` footer (uppercase `BREAKING CHANGE` or `BREAKING-CHANGE`).
4. Separate `<body`> from the header by one blank line; wrap body lines cleanly and explain *what* changed and *why* for non-trivial commits.
5. Footers follow `git trailer` syntax (`Token: value` or `Token #value`), using `-` instead of spaces in tokens (except `BREAKING CHANGE`).
6. Always run `git diff --cached --stat` before committing to verify staged scope matches the commit type and scope accurately.

## Examples

Feature commit with body and spec trailer:
```text
feat(core): implement GPU compute frustum culling for InstancedPool

Add compact TRS transform assembly and 6-plane Reverse-Z sphere culling
in compute shader, writing surviving instance indices for indirect draw.

Spec: 003-gpu-driven-instancing
```

Breaking API change:
```text
feat(sdk)!: make WebGPURenderer initialization asynchronous via static create()

BREAKING CHANGE: Removed synchronous `new WebGPURenderer()` constructor;
call `await WebGPURenderer.create(canvas, options)` instead.
```
