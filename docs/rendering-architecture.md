# Rendering Architecture Decisions

Project-specific early Vulkan and rendering structural seams for the hybrid raytracer. These specialize the project-agnostic principles in [Architecture & System Design Guidelines](architecture.md) to this renderer's stack (`ash`, `winit`, `egui`, Slang) without prematurely materializing future pipeline machinery.

Prerequisites: [Architecture & System Design Guidelines](architecture.md), [Code Style & Structural Guidelines](code-style.md), and [Implementation & Build Conventions](implementation.md). Deferred rendering and engine mechanisms live in [Architecture Evolution Backlog](architecture-backlog.md) and are materialized only when their triggers fire.

---

## 1. Crate-Ready Rendering Module Boundaries

Apply [architecture.md 2.1](architecture.md#21-start-flat-keep-module-boundaries-extractable) to the renderer's module graph while staying in a single crate:
- Pure domain modules (`camera`, `scene`, `physics`, `config`, math) must not import `ash`, `winit`, or `egui`.
- Rendering logic (`renderer`) must not import `winit` or `egui`.
- Heavy external dependencies (`ash`, `winit`, `egui`, `gltf`, `image`/`exr`) remain confined to their owning module ([implementation.md 2](implementation.md#2-build-performance-hygiene-rust)).

## 2. Window- and UI-Free Rendering Seam (Headless-Ready)

Apply [architecture.md 2.2](architecture.md#22-headless-ready-core-seam): keep rendering passes decoupled from `winit` and `egui` by rendering into an explicit output image/extent target rather than reaching into the window event loop or swapchain directly. This keeps headless rendering, deterministic visual regression tests, and future UI/scene decoupling open at near-zero upfront cost.

## 3. Canonical Scene, Coordinate, and GPU Layout Truth

Apply [architecture.md 2.3](architecture.md#23-single-canonical-schema-and-centralized-config):
- Document coordinate and matrix conventions once in core.
- Define every shared CPU/GPU struct once with `#[repr(C)]`, `bytemuck::Pod`, `Zeroable`, and `const` size/offset assertions ([implementation.md 1](implementation.md#1-cpugpu-data-layouts)).
- Drive rendering parameters from one hierarchical `AppConfig` separated from defaults/presets; UI reads/edits config values and read-only metrics rather than mutating renderer internals directly.

## 4. Baseline Vulkan Synchronization and Lifetimes

Apply [architecture.md 2.4](architecture.md#24-explicit-resource-lifetimes-and-safe-baseline-concurrency):
- Standardize on **`VK_KHR_synchronization2`** (`vkCmdPipelineBarrier2`, `vkQueueSubmit2`) from the first real GPU pass so barriers stay explicit and composable.
- Start with simple double buffering (**`MAX_FRAMES_IN_FLIGHT = 2`**) and frame-safe lifetimes: never destroy GPU handles while still referenced by in-flight command buffers, and avoid `vkDeviceWaitIdle` in the steady-state frame loop (reserve full drains for teardown/resize).

## 5. External Shaders and Validation-First Development

Apply [architecture.md 2.5](architecture.md#25-externalize-volatile-runtime-assets-and-validate-early):
- Compile shaders externally (`slangc`/`glslc`) rather than embedding them into Rust compilation units during development ([implementation.md 2](implementation.md#2-build-performance-hygiene-rust)).
- Keep Vulkan validation layers enabled in debug and automated GPU test runs so API and synchronization hazards are caught while the pipeline is still small.

## 6. Deferred Rendering & Engine Evolution

Anticipated rendering and engine mechanisms—workspace crate splits, decoupled UI/scene threading, presentation pacing, multi-queue async compute/transfer, declarative render graphs with memory aliasing, hybrid pipeline contracts (raster, HWRT, SSRT, SDF, voxel, neural) & Perf/Quality budgeting, bindless/pooled GPU allocators, shader hot-reloading, neural Vulkan–CUDA interop, and advanced verification (`GPU_ASSERT`, fuzzing, differential suites)—live in [Architecture Evolution Backlog](architecture-backlog.md). Materialize an item only when its documented trigger is met.
