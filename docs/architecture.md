# Architecture & System Design Guidelines

Project-agnostic early architectural principles and hard-to-reverse structural seams. Each guideline states a concrete, observable criterion. Treat these as engineering defaults—when a real constraint conflicts with a rule, make the trade-off explicit.

Prerequisites: [Code Style & Structural Guidelines](code-style.md) (specifically [1.1–1.5](code-style.md#1-core-principles), [3.1–3.3](code-style.md#3-factoring--module-structure), [4.1–4.3](code-style.md#4-interfaces-visibility--dataflow), and [5](code-style.md#5-invariants--error-handling)).

---

## 1. Core Architectural Principles

### 1.1 Anticipate evolution, never materialize prematurely (Open-Closed)
Keep the codebase **open to planned evolution without building speculative machinery upfront**. Distinguish between *preserving a cheap seam* and *implementing a future mechanism*:
- **Decide now (irreversible / expensive to retrofit):** Canonical data and wire/layout conventions, pure-core vs. I/O/UI shell separation, explicit resource ownership, and acyclic inward dependencies.
- **Defer until triggered (reversible behind a seam):** Package/workspace splits, plugin layers, custom allocators, multi-queue/distributed scheduling, hot-reloading, specialized caching/virtualization, and advanced interop or verification harnesses.
- **The materialization rule:** Record anticipated future mechanisms with concrete adoption triggers in a project-specific backlog. Do not implement a deferred mechanism until real workload friction, profiling data, or the active phase triggers it—and never add speculative extension points "just in case" when a narrow boundary already keeps the future change localized.

### 1.2 Data-oriented boundaries
Model subsystems around **explicit input data → transformation or stage → output data**, not deep object hierarchies or pointer-linked graphs (`Box`/`Arc<Mutex<...>>` webs). Define boundaries by the data flowing across them rather than by behavioral class hierarchies.

### 1.3 System-scale Functional Core, Imperative Shell
Extend [code-style.md 4.1](code-style.md#41-functional-core-imperative-shell) to subsystem boundaries: keep pure domain logic—math, planning, scheduling, rules, and state transitions—free of UI, OS, network, filesystem, and hardware-API side effects so core logic stays fast to reason about and unit-test headlessly. Keep external I/O, UI, and platform execution in thin outer shells driven by explicit inputs.

### 1.4 Explicit ownership and acyclic inward flow
- **Explicit ownership (deferred until clear):** Every resource, allocation, and external handle needs a deterministic cleanup path rather than hidden global singletons or ambient mutable state. Treat fine-grained ownership placement as expensive to guess wrong early: while the true owning subsystem is still uncertain during initial implementation, keep shared state explicitly in a root application state struct (e.g., `AppState`) passed where needed, then narrow ownership to its actual owner once working during the thorough structure/style review pass ([code-style.md 1.5](code-style.md#15-maintenance-trade-offs-and-review-discipline)).
- **Acyclic inward dependencies:** Dependencies flow strictly inward from outer orchestration/UI layers toward pure domain foundations ([code-style.md 1.1](code-style.md#11-dependency-order-docs-modules-and-code), [3.2](code-style.md#32-cohesion-coupling-and-dependency-flow)).

### 1.5 Lightweight design checks (proportional to irreversibility)
Before locking in a hard-to-reverse boundary (data schema, cross-subsystem contract, or concurrency split), sketch three things briefly: **who owns the data**, **valid lifecycle states and transitions**, and **back-of-the-envelope resource cost** (memory, bandwidth, latency). Skip heavy design ceremony for reversible internal choices.

---

## 2. Essential Early Decisions

These six foundations are cheap to maintain from Day 1 and prevent costly rewrites as any system grows.

### 2.1 Start flat, keep module boundaries extractable
Stay in a single crate/package with cohesive modules while build times remain fast—do not split into a multi-package workspace prematurely. Enforce inward-only module edges and confine heavy external dependencies to their owning module so extracting any subsystem into its own crate or library later is mechanical.

### 2.2 Headless-ready core seam
Keep core execution decoupled from interactive UI, windowing, and platform event loops by operating against explicit inputs and output targets. This keeps headless automation, deterministic regression tests, CLI/batch tools, and future UI decoupling open at near-zero upfront cost.

### 2.3 Single canonical schema and centralized config
- **Canonical data truth:** Document coordinate, unit, serialization, and binary layout conventions once in core ([code-style.md 1.3](code-style.md#13-single-source-of-truth)).
- **Centralized config:** Maintain one hierarchical root config schema separated from concrete defaults and presets ([code-style.md 3.3](code-style.md#33-separate-noisy-definitions-and-data-from-interfaces-and-logic)). Outer UI/CLI layers read and emit config values and read-only telemetry rather than mutating core internals directly.

### 2.4 Explicit resource lifetimes and safe baseline concurrency
- Start with the simplest bounded buffering and synchronization baseline that guarantees correctness and predictable latency before introducing multi-queue, lock-free, or work-stealing machinery.
- Never free shared or asynchronous resources while still referenced by in-flight work, and avoid coarse global sync drains inside steady-state execution loops (reserve full drains for teardown or explicit resets).

### 2.5 Externalize volatile runtime assets and validate early
- Keep runtime assets, external schemas, and independently compiled artifacts decoupled from host code compilation during development so editing data never triggers unnecessary host rebuilds.
- Enable API validation layers, sanitizers, and invariant checks by default in debug and automated test runs so protocol hazards are caught while the system is small.

### 2.6 Isolate experiments from the baseline
Keep exploratory algorithms or prototypes behind narrow boundaries—or on separate branches—so abandoned experiments never leave dead flags or complexity on the main path ([code-style.md 1.5](code-style.md#15-maintenance-trade-offs-and-review-discipline)).
