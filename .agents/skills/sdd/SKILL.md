---
name: sdd
description: >-
  Enforces Spec-Driven Development (SDD) methodology combining GitHub Spec Kit
  gated workflows and OpenSpec living specifications. Activate whenever
  planning, clarifying, designing, implementing, or modifying any feature in
  this repository so Markdown specifications remain the single source of truth.
---

# Spec-Driven Development (SDD) Skill

Specifications are the **single source of truth**. Code is a downstream artifact derived from approved specifications. Never jump directly from a vague request to code generation.

## Directory Layout

```text
specs/
├── constitution.md              # Global non-negotiable engineering laws & tech stack
└── <NNN>-<feature-slug>/        # One directory per feature/capability
    ├── spec.md                  # WHAT & WHY: user behavior, functional requirements, edge cases, acceptance criteria
    ├── plan.md                  # HOW: technical architecture, data layouts, API & wire contracts, test strategy
    └── tasks.md                 # ATOMIC QUEUE: ordered, verifiable micro-tasks with checkboxes
```

## Mandatory Gated Workflow

Execute phases strictly in order. **Do NOT cross a gate without explicit user approval.**

### Gate 1: Constitution (`specs/constitution.md`)
- Define global non-negotiable principles, tech stack, performance budgets, quality gates, and forbidden anti-patterns.
- Every downstream `plan.md` and code change MUST comply with `constitution.md`.
- Any exception requires updating `constitution.md` first via explicit approval.

### Gate 2: Specify (`specs/<NNN>-<feature>/spec.md`)
- Capture **WHAT** the system must do and **WHY**, from an observable user/API standpoint.
- **Strict Separation Rule**: Do NOT embed premature internal implementation details in `spec.md`. Focus on:
  - User stories & primary usage flows
  - Functional requirements (`FR-001`, `FR-002`, ...) with exact inputs, outputs, and constraints
  - Non-functional requirements (`NFR-001`, ...: FPS, latency, memory, package size)
  - Explicit **Out of Scope** boundaries
  - Edge cases & error handling behavior
  - Concrete, testable Acceptance Criteria (`Given / When / Then`)

### Gate 3: Clarify (`/clarify` Interrogation Loop)
- Before writing `plan.md`, actively interrogate the user to resolve **every ambiguity, hidden edge case, boundary condition, and behavioral trade-off** in `spec.md`.
- Mark unresolved items as `[NEEDS CLARIFICATION]` and ask focused multiple-choice questions until **zero** `[NEEDS CLARIFICATION]` markers remain.
- Update `spec.md` with the confirmed answers and obtain user sign-off.

### Gate 4: Plan (`specs/<NNN>-<feature>/plan.md`)
- Read `specs/constitution.md` and the signed-off `spec.md`.
- Design the technical architecture: module boundaries, Rust types / WGSL layouts, TS public API signatures, binary protocols, error types, and verification strategy (unit tests + Native Golden Image tests + WASM checks).
- Run a **Constitution Compliance Check** inside `plan.md` verifying zero violations.
- Obtain user sign-off on `plan.md`.

### Gate 5: Tasks (`specs/<NNN>-<feature>/tasks.md`)
- Decompose `plan.md` into small, ordered, independently verifiable atomic tasks (`T001`, `T002`, ...), explicitly mapping each task to its requirement IDs (`FR-xxx`) and verification command/test.
- Obtain user sign-off before coding starts.

### Gate 6: Implement & Converge (Strict TDD Required)
- Execute `tasks.md` sequentially using strict **Test-Driven Development (Red -> Green -> Refactor)**:
  1. **Write All Tests First (Red)**: Before writing ANY implementation code for a task (`T00x`), write ALL unit tests, boundary/edge-case tests, error-handling tests, compile-time layout assertions, and (for rendering tasks) Native Headless Golden Image tests covering every requirement (`FR-xxx`, edge case, `AC-xxx`) mapped to that task. Run them to confirm the failing baseline (Red).
  2. **Implement Minimal Passing Code (Green)**: Implement the feature cleanly until **100% of the authored test cases pass** (`cargo test`, TS typecheck/tests, Golden Image checks, WASM build). Never skip, weaken, or comment out a failing test.
  3. **Refactor & Document**: Clean up code structure and add thorough Rustdoc/TSDoc/WGSL comments while keeping 100% of tests green.
  4. Only after **all** test cases for the task pass may you update `[ ]` -> `[x]` in `tasks.md`.
- Never silently deviate from `spec.md` or `plan.md`. If reality invalidates a spec assumption, **stop**, update the spec/plan with user approval, and then resume.
- At feature completion, run a **Convergence Audit**: verify every `FR-xxx`, `NFR-xxx`, and Acceptance Criterion in `spec.md` is satisfied by passing tests and observable behavior (including live Chrome WebGPU validation with zero warnings).

## Templates

Always follow the exact document schemas defined in [templates.md](./references/templates.md).
