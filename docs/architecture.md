# Architecture & System Design Guidelines

Minimal early architectural principles and hard-to-reverse structural seams for the Vulkan raytracer. Each guideline states a concrete, observable criterion. Treat these as engineering defaults—when a real constraint conflicts with a rule, make the trade-off explicit.

Prerequisites: [Code Style & Structural Guidelines](code-style.md) (specifically [1.1–1.5](code-style.md#1-core-principles), [3.1–3.3](code-style.md#3-factoring--module-structure), [4.1–4.3](code-style.md#4-interfaces-visibility--dataflow), and [5](code-style.md#5-invariants--error-handling)) and [Implementation & Build Conventions](implementation.md). Deferred architectural mechanisms live in [Architecture Evolution Backlog](architecture-backlog.md) and are materialized only when their triggers fire. For performance work, see [Performance Engineering Guidelines](performance.md) and [Performance Analysis Model](performance-model.md).

---

## 1. Core Architectural Principles

### 1.1 Anticipate evolution, never materialize prematurely (Open-Closed)
Keep the codebase **open to planned evolution without building speculative machinery upfront**. Distinguish between *preserving a cheap seam* and *implementing a future mechanism*:
- **Decide now (irreversible / expensive to retrofit):** Coordinate and layout conventions, pure-core vs. GPU/window separation, explicit ownership, and acyclic inward dependencies.
- **Defer to the backlog (reversible behind a seam):** Crate splits, render graphs, transient memory aliasing, async compute queues, decoupled UI/scene threading, bindless descriptor buffers, shader hot-reload, budgeting systems, and neural Vulkan–CUDA interop ([architecture-backlog.md](architecture-backlog.md)).
- **The materialization rule:** Do not implement a deferred architecture item until concrete workload friction, profiling data, or the active project phase triggers it—and never add speculative extension points "just in case" when a narrow boundary already keeps the future change localized.

### 1.2 Data-oriented boundaries
Model subsystems around **explicit input data → transformation or pass → output data**, not deep object hierarchies or pointer-linked graphs (`Box`/`Arc<Mutex<...>>` webs). Keep hot simulation, scene, and rendering data in flat, contiguous, handle-indexed collections so CPU caches, serialization, and GPU uploads stay direct.

### 1.3 System-scale Functional Core, Imperative Shell
Extend [code-style.md 4.1](code-style.md#41-functional-core-imperative-shell) to subsystem boundaries: keep pure math, camera, scene, physics, layout, and planning logic free of `winit`, `ash`, filesystem, and GPU execution so core logic stays fast to unit-test and reason about **without a GPU or window**. Keep OS, UI, and Vulkan execution in thin outer shells driven by explicit inputs.

### 1.4 Explicit ownership and acyclic inward flow
- **Single clear owner:** Every CPU buffer, GPU allocation, and Vulkan handle has one authoritative owner and a deterministic cleanup path—no hidden global state or implicit cross-thread sharing.
- **Acyclic inward dependencies:** Dependencies flow strictly inward from app/UI orchestration toward pure core types and math ([code-style.md 1.1](code-style.md#11-dependency-order-docs-modules-and-code), [3.2](code-style.md#32-cohesion-coupling-and-dependency-flow)).

### 1.5 Lightweight design checks (proportional to irreversibility)
Before locking in a hard-to-reverse boundary (data layout, cross-subsystem contract, or concurrency split), sketch three things briefly: **who owns the data**, **valid lifecycle states/transitions**, and **back-of-the-envelope memory/bandwidth cost** ([performance-model.md](performance-model.md)). Skip heavy design ceremony for reversible internal choices.

---

## 2. Essential Early Decisions

These six foundations are cheap to maintain from Day 1 and prevent costly rewrites as the renderer grows.

### 2.1 Start flat, keep module boundaries crate-ready
Stay in a single crate with cohesive modules while compile times remain fast—do not split into a multi-crate workspace prematurely. Enforce inward-only module edges now so any subsystem can be extracted into a workspace crate later with minimal churn:
- Pure domain logic (`camera`, `scene`, `physics`, `config`, math) must not import `ash`, `winit`, or `egui`.
- Rendering logic (`renderer`) must not import `winit` or `egui`.
- Heavy external dependencies stay confined to their owning module ([implementation.md 2](implementation.md#2-build-performance-hygiene-rust)).

### 2.2 Window- and UI-free rendering seam (headless-ready)
Keep rendering passes decoupled from `winit` and `egui` by targeting an explicit output image/extent rather than reaching into the window event loop or swapchain directly. This keeps headless rendering, deterministic visual regression tests, and future UI/scene decoupling open at near-zero upfront cost.

### 2.3 Single canonical scene, layout, and config truth
- **Coordinate & layout truth:** Document coordinate/matrix conventions once in core; define every shared CPU/GPU struct once with `#[repr(C)]`, `bytemuck::Pod`, `Zeroable`, and `const` size/offset assertions ([implementation.md 1](implementation.md#1-cpugpu-data-layouts)).
- **Centralized config:** Keep one hierarchical `AppConfig` schema separated from defaults/presets ([code-style.md 3.3](code-style.md#33-separate-noisy-definitions-and-data-from-interfaces-and-logic)). UI reads/edits config values and read-only metrics rather than mutating renderer internals directly.

### 2.4 Clean baseline GPU synchronization and lifetimes
- Standardize on **`VK_KHR_synchronization2`** (`vkCmdPipelineBarrier2`, `vkQueueSubmit2`) from the first real GPU pass so barrier logic stays clear and composable.
- Start with simple double buffering (**`MAX_FRAMES_IN_FLIGHT = 2`**) and frame-safe resource lifetimes: never free GPU handles while still referenced by in-flight command buffers, and avoid `vkDeviceWaitIdle` in the steady-state frame loop (reserve full drains for teardown/resize).

### 2.5 External shaders and validation-first development
- Compile shaders externally (`slangc`/`glslc`) rather than embedding them into Rust compilation units during development ([implementation.md 2](implementation.md#2-build-performance-hygiene-rust)).
- Keep Vulkan validation layers enabled in debug and automated GPU test runs so API and synchronization hazards are caught immediately while the pipeline is still small.

### 2.6 Isolate experiments from the baseline
Keep exploratory rendering algorithms or research prototypes behind narrow pass boundaries—or on separate branches—so abandoned experiments never leave dead flags or complexity on the main path ([code-style.md 1.5](code-style.md#15-maintenance-trade-offs-and-review-discipline)).

---

## 3. Deferred Architectural Evolution

Anticipated mechanisms—workspace crate splits, decoupled UI/scene threading, presentation pacing, multi-queue async compute/transfer, declarative render graphs with memory aliasing, bindless/pooled GPU allocators, shader hot-reloading, Perf/Quality budgeting modes, neural Vulkan–CUDA interop, and advanced verification suites—are documented with explicit adoption triggers in [Architecture Evolution Backlog](architecture-backlog.md). Materialize an item only when its trigger is met.
