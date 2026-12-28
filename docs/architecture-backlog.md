# Architecture Evolution Backlog

Deferred architectural mechanisms anticipated from `doc.md`. **Do not implement any item below proactively** ([architecture.md 1.1](architecture.md#11-anticipate-evolution-never-materialize-prematurely-open-closed)). Materialize an item only when its documented **trigger** fires, and re-verify the proposed design against actual measured constraints at that time.

Prerequisites: [Architecture & System Design Guidelines](architecture.md), [Rendering Architecture Decisions](rendering-architecture.md), [Performance Engineering Guidelines](performance.md), [Rendering & GPU Performance Guidelines](rendering-performance.md), [Performance Analysis Model](performance-model.md), and [Rendering & GPU Performance Model](rendering-performance-model.md).

---

## Quick Trigger Index

| Backlog Item | Materialize Only When... |
| --- | --- |
| [1. Workspace Crate Split](#1-workspace-crate-split-framework-vs-app) | Incremental rebuilds hurt iteration (`cargo build --timings`) or a second binary/tool needs shared subsystems |
| [2. Decoupled UI / Scene / Input Loops & Pausable Renderer](#2-decoupled-ui--scene--input-loops--pausable-renderer) | Heavy rendering/path tracing drops below interactive UI rates or asset loads block input |
| [3. Presentation Pacing & Queue-Depth Tuning](#3-presentation-pacing--queue-depth-tuning) | `PresentMon`/Tracy shows frame-pacing jitter or excess input-to-photon latency |
| [4. Multi-Queue GPU Execution & Timeline Semaphores](#4-multi-queue-gpu-execution--timeline-semaphores) | Independent compute passes (> ~1–1.5 ms) or streaming uploads stall graphics, confirmed via Nsight Systems |
| [5. Host Threading Topology](#5-host-threading-topology) | CPU asset loading, shader compilation, BVH builds, or physics stall frame submission |
| [6. Declarative Render Graph DAG & Transient Aliasing](#6-declarative-render-graph-dag--transient-aliasing) | Manual barriers across passes (> ~5–6 passes) become error-prone or transient VRAM becomes tight |
| [7. Hybrid Pipeline Contracts & Perf/Quality Budgeting](#7-hybrid-pipeline-contracts--perfquality-budgeting) | Multiple rendering backends coexist for A/B comparison or adaptive frame-time/variance budgets are needed |
| [8. GPU-Driven & Bindless Resource Model](#8-gpu-driven--bindless-resource-model) | Scene complexity causes descriptor churn, driver overhead, or VRAM allocation fragmentation |
| [9. Safe Shader Hot-Reloading & Pipeline Caching](#9-safe-shader-hot-reloading--pipeline-caching) | Shader edit–restart latency slows iteration or pipeline-compile P99 hitches appear |
| [10. Neural Rendering & Vulkan–CUDA Interop](#10-neural-rendering--vulkancuda-interop) | Neural shading, denoising, or upscaling experiments begin (Phase 10) |
| [11. Built-In Observability, Advanced Verification & ADRs](#11-built-in-observability-advanced-verification--adrs) | Stateful cores (allocator, render graph, BVH, path tracer, neural passes) are actually implemented |

---

## 1. Workspace Crate Split (Framework vs. App)

**Trigger:** Heavy external dependencies (`ash`, `winit`, `egui`, `gltf`, `image`/`exr`, CUDA/TensorRT) noticeably slow incremental builds in `cargo build --timings`, or standalone binaries (headless regression runner, offline asset preprocessor, benchmarks) need subsystems independently.

**Target boundary:**
```text
App Crate        (renderer algorithms, app state, budgets, experiments)
     |
     v
Framework Crates (gpu, shaders, assets, gui, optional neural, profiling)
     |
     v
Core Crate       (glam, bytemuck Pod layouts, handles, config types, errors — zero GPU/OS deps)
```

| Subsystem / Crate | Responsibility | Isolated External Dependencies | Must Not Depend On |
| --- | --- | --- | --- |
| **Core** | Handles, math conventions, `#[repr(C)]` GPU structs, config types | `glam`, `bytemuck`, `thiserror` | `ash`, `winit`, `egui`, `gltf`, CUDA |
| **GPU (`gpu`)** | Vulkan device/queues, sub-allocator, buffers/images, BLAS/TLAS, render graph, swapchain | `ash`, `ash-window` | `egui`, `gltf`, `renderer`, `physics` |
| **Shaders (`shaders`)** | External `slangc`/`glslc`, include graph, content cache, `spirv-val`, SPIR-V reflection | `notify`, reflection crate | `winit`, `egui`, `renderer` |
| **Assets (`assets`)** | glTF/GLB loading, texture/EXR decoding, `meshopt`, LOD generation | `gltf`, `image`, `exr`, meshopt | `ash`, `winit`, `egui` |
| **Scene / Physics / Camera** | Scene graph, transforms, materials, lights, physical camera/lens/shutter, rigid bodies | `glam`, `rayon` (if needed) | `ash`, `winit`, `egui` |
| **Renderer (`renderer`)** | Hybrid passes (raster, HWRT, SSRT, SDF, voxel, neural), sampling, denoising, reconstruction | Core + GPU + Neural interfaces | `winit`, `egui` |
| **Neural (`neural`, opt.)** | TensorRT / CUDA inference, external memory/semaphore interop | CUDA / TensorRT bindings | `winit`, `egui`, `gltf` |
| **GUI / Window (`gui`, `app`)** | Window loop, input capture, floating settings tabs, progress bars | `winit`, `egui`, `egui-ash-renderer` | Internal shader/physics math |
| **Profiling** | Tracy integration, Vulkan timestamps, NVML telemetry, JSON/CSV/HTML export | `tracing`, Tracy/NVML bindings | Renderer pass internals |

---

## 2. Decoupled UI / Scene / Input Loops & Pausable Renderer

**Trigger:** Scene rendering slows below interactive refresh rates (e.g., high-SPP path tracing or Quality-priority mode), asset loading blocks the window, or inspecting/debugging requires releasing renderer VRAM/compute while keeping UI open.

**Target design:**
- **Decoupled UI compositor:** Input/window/UI runs at interactive display refresh rates and composites UI over the latest completed scene image, never blocked by slow scene rendering or GPU fences.
- **Fresh input & fixed-step sim:** Sample the latest camera/input snapshot as late as possible before submission; step rigid-body physics at a fixed deterministic `dt` with bounded catch-up and interpolate visual transforms.
- **Pausable renderer:** Halts scene render passes and releases recreatable heavy transient GPU buffers while keeping UI, settings, and last frame responsive.
- **Non-blocking loaders:** Run asset loading/preprocessing off-thread with structured phase + percentage progress and cancellation.
- **Declarative UI coupling:** Group mutually affecting settings together and drive enable/visibility predicates directly from `AppConfig`.

---

## 3. Presentation Pacing & Queue-Depth Tuning

**Trigger:** `PresentMon` or Tracy reveals frame-pacing jitter, input lag from deep swapchain queues, or CPU submission spikes starving the GPU ([rendering-performance-model.md 1](rendering-performance-model.md#1-gpu-machine-parameters--hardware-specializations)).

**Target design:**
- Keep `MAX_FRAMES_IN_FLIGHT = 2` by default for latency; raise to `3` only when profiling proves CPU spikes starve the GPU.
- Prefer `MAILBOX` for low-latency tear-free interactive use (capped under Perf budget to avoid wasted power), `FIFO` with minimal `minImageCount` for guaranteed tear-free pacing, and `IMMEDIATE` only for uncapped throughput benchmarks.
- Adopt `VK_KHR_present_wait` (or `VK_EXT_present_timing`) to wake CPU submission just-in-time before scanout and collapse queue latency $Q_{\text{queue}} \to 0$.

---

## 4. Multi-Queue GPU Execution & Timeline Semaphores

**Trigger:** Nsight Systems confirms independent compute work (BLAS/TLAS builds, denoising, SDF/voxel clipmap & light-tree updates) exceeds ~1–1.5 ms and can overlap cleanly with graphics/transfer without saturating shared DRAM ([rendering-performance-model.md 2.3](rendering-performance-model.md#23-gpu-async-compute--transfer-overlap-model)), or asset streaming stalls rendering.

**Target design:**
- Standardize internal cross-pass/cross-queue synchronization on **`VK_KHR_timeline_semaphore`** + `VK_KHR_synchronization2`, keeping binary semaphores strictly at the WSI swapchain acquire/present boundary.
- Route heavy independent compute to an **Async Compute Queue** and streaming uploads to a **Dedicated Transfer Queue**; avoid bouncing sub-millisecond passes across queues.
- Retire destroyed GPU handles through a timeline-indexed deferred-destruction queue instead of synchronous CPU waits.

---

## 5. Host Threading Topology

**Trigger:** CPU-side asset decoding, `meshopt`, shader compiles, BVH builds, or physics cause frame drops or thread oversubscription.

**Target design:**
- Divide threads by role with bounded counts: Main/UI thread (never blocks on I/O, compiles, or GPU waits), render submission thread (if decoupled), `rayon` compute pool (bounded to physical cores minus reserved threads), and a low-priority background I/O & shader-compile worker pool communicating via bounded lock-free queues ([data-structures.md 4.2](data-structures.md#42-queues-deques--schedulers)).

---

## 6. Declarative Render Graph DAG & Transient Aliasing

**Trigger:** The pipeline grows past ~5–6 passes where hand-written barriers and image layout transitions become error-prone, or peak transient render-target VRAM constrains resolution/features.

**Target design:**
1. **Declarative passes:** Each pass declares resource reads/writes (usage, stage, format/extent, transient vs. imported persistent).
2. **Dead-pass culling:** Prune passes unreachable from active frame outputs (swapchain, headless export, selected debug view).
3. **Topological scheduling & queue splitting:** Order dependencies and synthesize batched `VkImageMemoryBarrier2` / `VkBufferMemoryBarrier2` transitions automatically.
4. **Transient heap aliasing:** Compute `[birth_pass, death_pass]` lifetimes and alias non-overlapping transient resources onto persistent pooled device-memory heaps via interval coloring, emitting aliasing barriers and `LOAD_OP_CLEAR`/`LOAD_OP_DONT_CARE` discards ([data-structures.md 3](data-structures.md#3-arenas-slot-maps--allocators)).

---

## 7. Hybrid Pipeline Contracts & Perf/Quality Budgeting

**Trigger:** Multiple rendering techniques (raster G-buffer, HWRT, SSRT, SDF raymarch, voxel ray/cone tracing, neural reconstruction) need to compose or A/B benchmark on identical scenes, or adaptive budgeting modes are added.

**Target design:**
- Standardize intermediate pass contracts (visibility/G-buffer, motion vectors, ray reservoirs, direct/indirect radiance, denoised HDR, LDR output) over one canonical scene (PBR materials, meshes/LODs, hierarchical transforms, emissive/punctual/HDR-env lights, physical camera with projection/aperture/lens/shutter/bloom/exposure/tonemap), allowing voxel representations (64-trees/brickmaps/SVDAGs/radiance clipmaps) to serve either as primary geometry or as far-field/multi-bounce GI & shadow fallbacks alongside raster/HWRT/SSRT/SDF.
- Support explicit **Perf-priority** (meet frame-time & VRAM ceilings; never stall presentation) and **Quality-priority** (accumulate until variance/HDR-FLIP & resolution targets are met) budgeting contracts ([rendering-performance-model.md 2.5](rendering-performance-model.md#25-stochastic-rendering-qualitycost-efficiency--temporal-outlier-pareto)).

---

## 8. GPU-Driven & Bindless Resource Model

**Trigger:** Large scenes or multi-material ray tracing cause CPU descriptor-set churn, high Vulkan driver overhead, or raw `vkAllocateMemory` count/fragmentation issues.

**Target design:**
- Move geometry, instance, material, and BVH storage buffers to `VK_KHR_buffer_device_address` (BDA) and textures/samplers to `VK_EXT_descriptor_buffer` (or `VK_EXT_descriptor_indexing` bindless arrays) with compact push-constant root indices.
- Sub-allocate device memory from persistent pooled slabs via TLSF / `OffsetAllocator` plus per-frame linear staging rings ([data-structures.md 2](data-structures.md#2-cyclic--ring-buffers), [3](data-structures.md#3-arenas-slot-maps--allocators)).

---

## 9. Safe Shader Hot-Reloading & Pipeline Caching

**Trigger:** Frequent shader iteration becomes painful or runtime shader compilation produces P99 frame hitches.

**Target design:**
- Watch shader directories off-thread (`notify`), track include dependencies, hash preprocessed inputs + flags for a content-addressed SPIR-V cache, compile in parallel (`slangc`/`glslc`), validate with `spirv-val`, verify bindings/layouts via SPIR-V reflection, build replacement pipelines off-thread, and swap atomically between frames—keeping the previous valid pipeline active on any error.
- Persist `VkPipelineCache` across runs; reserve `include_bytes!` precompiled SPIR-V strictly for release distribution builds.

---

## 10. Neural Rendering & Vulkan–CUDA Interop

**Trigger:** Phase 10 neural shading, radiance caching, denoising, or upscaling experiments ([rendering-performance-model.md 2.4](rendering-performance-model.md#24-neural-rendering-and-vulkancuda-offload-breakeven)).

**Target design (choose execution tier by network scale):**

| Neural Workload Scale | Preferred Architecture | Synchronization & Memory Pattern |
| --- | --- | --- |
| **Inline / micro-networks** (neural materials, 16–64 wide MLPs, per-pixel/ray caches) | Native Vulkan compute/RT shaders via `VK_KHR_cooperative_matrix` / Cooperative Vectors (Slang) | Zero cross-API boundary; runs inline with zero external sync cost |
| **Heavy global networks** (upscaling, deep denoising/reconstruction) | Isolated `neural` crate running pre-serialized **TensorRT** engines (FP16/INT8) in **CUDA Graphs** | Zero-copy `VK_KHR_external_memory` (Vulkan retains ownership) + `VK_KHR_external_semaphore` timeline handoffs; zero mid-frame CPU sync |

- Match tensor layouts (`NHWC`, multiples of 8/16 for Tensor Cores) directly at the Vulkan shader write boundary to avoid transpose copies.
- Keep PyTorch/training pipelines completely outside the Rust runtime; exchange versioned ONNX / serialized TensorRT engine artifacts with recorded weight hashes and precision metadata.

---

## 11. Built-In Observability, Advanced Verification & ADRs

**Trigger:** Introduce each mechanism as its corresponding subsystem matures—do not build test harnesses for nonexistent subsystems.

- **Observability:** Tracy / `tracing` CPU spans, async ring-buffered Vulkan timestamp queries + `VK_EXT_debug_utils` labels, selectable debug-buffer visualizations, and an optional verification-build **`GPU_ASSERT`** diagnostic buffer recording shader invariant failures (`assert_id`, `shader_id`, `pixel_xy`, `ray_idx`, `bounce`, offending values, `seed`).
- **Verification layers:**
  - *Stateful model-based `proptest`* on pure cores once built (allocator, render graph, resource lifetimes, state machines).
  - *Fuzzing (`cargo-fuzz`)* on complex parsers/planners (glTF, EXR/image, shader reflection, BVH/render-graph compilers).
  - *Differential & metamorphic testing* once multiple backends exist (CPU vs. HWRT, brute-force vs. NEE/MIS/ReSTIR, FP32 vs. FP16, PyTorch vs. TensorRT, lighting/transform/variance invariances) with `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT` failing automated GPU tests on any error.
  - *Permanent regression rule:* Every confirmed defect leaves behind a deterministic regression test.
- **Architectural fitness & ADRs:** Add automated `xtask`/CI dependency-graph checks (`cargo tree -d`, `cargo machete`, module-layer lints) as modules grow. Write short one-page ADRs (Context, Decision, Alternatives, Consequences, Revisit Trigger) only for genuinely hard-to-reverse decisions once taken.
