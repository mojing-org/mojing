# SDD Document Templates

## 1. `specs/constitution.md` Template

```markdown
# Project Constitution

## 1. Core Principles (Non-Negotiable)
- Principle 1 ...

## 2. Locked Technology Stack & Conventions
- Language / Runtime / Coordinate System / Memory Alignment ...

## 3. Performance & Size Budgets
- Frame time / Memory / WASM gzip budget ...

## 4. Quality Gates & Testing Mandates
- Unit tests / Golden Image visual regression / Build matrix ...

## 5. Forbidden Anti-Patterns
- Explicit list of patterns banned from the codebase ...

## 6. Amendment Protocol
- How this constitution may be amended ...
```

---

## 2. `specs/<NNN>-<feature>/spec.md` Template

```markdown
# Feature Spec: <NNN> <Feature Name>

- **Status**: Draft | Clarifying | Approved | Implemented
- **Milestone**: v0.1 / Week N
- **Related ADRs**: ADR-xxx

## 1. Overview & Goals
- What problem this feature solves and why it matters.

## 2. User Scenarios & Observable Flows
- Primary workflows from the perspective of a TypeScript / Rust user.

## 3. Functional Requirements
- **FR-001**: ...
- **FR-002**: ...

## 4. Non-Functional Requirements
- **NFR-001**: ...

## 5. Edge Cases & Error Semantics
- Invalid inputs, device loss, memory limits, boundary values ...

## 6. Out of Scope (Explicit Exclusions)
- What this feature explicitly will NOT do in this iteration.

## 7. Acceptance Criteria
- **AC-001**: Given ..., When ..., Then ...

## 8. Open Clarifications
- (Must be empty before moving to `plan.md`)
```

---

## 3. `specs/<NNN>-<feature>/plan.md` Template

```markdown
# Technical Plan: <NNN> <Feature Name>

- **Spec**: ./spec.md
- **Status**: Draft | Approved

## 1. Constitution Compliance Check
- Confirm compliance with all rules in `specs/constitution.md`.

## 2. Module & File Changes
- Exact crates, files, and responsibilities.

## 3. Data Structures, Shader Layouts & Wire Contracts
- Rust structs, WGSL uniform/storage layouts, TS public API types, binary opcodes.

## 4. Key Algorithms & Control Flow
- Step-by-step execution flow, error handling, resource lifetimes.

## 5. Verification & Test Strategy
- Unit tests, Native Golden Image tests, Browser/WASM checks, benchmarks.
```

---

## 4. `specs/<NNN>-<feature>/tasks.md` Template

```markdown
# Task Breakdown: <NNN> <Feature Name>

- **Plan**: ./plan.md

## Phase 1: Foundation
- [ ] **T001** [FR-001] Description of atomic task — *Verify*: `cargo test ...`
- [ ] **T002** [FR-002] Description of atomic task — *Verify*: `...`

## Phase 2: Integration & Convergence
- [ ] **T00N** [AC-001] End-to-end verification & Golden Image check
```
