# Architecture & System Design Guidelines

System-level design, modeling, execution, and verification guidelines for the Vulkan hybrid raytracer. Each guideline states a concrete, observable architectural criterion rather than subjective preference. Treat these as engineering defaults to exercise judgment with—when a real hardware or domain constraint conflicts with a rule, record the trade-off explicitly (2.2).

Prerequisites: [Code Style & Structural Guidelines](code-style.md) (specifically [1.1–1.5](code-style.md#1-core-principles), [3.1–3.3](code-style.md#3-factoring--module-structure), [4.1–4.3](code-style.md#4-interfaces-visibility--dataflow), and [5](code-style.md#5-invariants--error-handling)) and [Implementation & Build Conventions](implementation.md). For quantitative cost models, profiling, and concrete data structures, see [Performance Engineering Guidelines](performance.md), [Performance Analysis Model](performance-model.md), and [Performance Techniques & Data Structures](performance-techniques.md).

---

## 1. Core Architectural Principles

### 1.1 Data-oriented, hardware-sympathetic architecture
Design subsystems around **data transformations, memory ownership, and hardware execution pipelines** first—not object-oriented entity hierarchies or deep virtual call graphs.
- Model every major subsystem as explicit input data → pure transformation or scheduled GPU pass → output data.
- Keep hot simulation, scene, and rendering data in flat, contiguous, handle-indexed arrays rather than pointer-linked graphs (`Box`/`Arc<Mutex<...>>` webs) so both CPU caches and GPU uploads stay predictable ([performance-techniques.md 6](performance-techniques.md#6-memory-layouts-simd--dynamic-lists)).

### 1.2 System-scale Functional Core, Imperative Shell
Extend [code-style.md 4.1](code-style.md#41-functional-core-imperative-shell) to every architectural boundary: separate **decision, planning, and state-transition logic** from **OS, windowing, filesystem, and GPU API execution**.
- Subsystems that must run and pass full test suites **without a physical GPU or window**: render-graph compilation (culling, topological sort, lifetime analysis, barrier/aliasing plans), GPU sub-allocation metadata, resource-lifetime state machines, camera/projection/shutter math, rigid-body physics, BVH/scene processing, asset parsing, budgeting controllers, and shader reflection validation.
- Keep the imperative shell (`ash`, `winit`, `egui` backend, CUDA/TensorRT runtime, filesystem watchers) thin, explicit, and driven by validated plans or value snapshots emitted by the core.

### 1.3 Explicit ownership, lifetime, and synchronization boundaries
Every CPU buffer, GPU allocation, Vulkan handle, acceleration structure, and neural tensor must have **one authoritative owner** and a deterministic destruction path.
- **No hidden global state or implicit cross-thread sharing:** Pass capabilities, handles, and channels explicitly down the ownership tree.
- **Frame-safe resource lifetimes:** GPU resources still referenced by in-flight command buffers must never be destroyed synchronously on the CPU; retire them through a timeline-indexed deferred-destruction queue tied to the GPU timeline semaphore (4.3).
- **Single source of layout & schema truth:** Follow [code-style.md 1.3](code-style.md#13-single-source-of-truth) and [implementation.md 1](implementation.md#1-cpugpu-data-layouts) for CPU/GPU structs, resource bindings, and scene schemas.

### 1.4 Acyclic layered workspace and dependency isolation
Keep the crate and module dependency graph strictly acyclic, flowing inward from orchestration/UI toward pure domain/core foundations ([code-style.md 1.1](code-style.md#11-dependency-order-docs-modules-and-code), [3.2](code-style.md#32-cohesion-coupling-and-dependency-flow)).
- **Isolate volatile and heavy dependencies:** Bindings and heavy external libraries (`ash`, `winit`, `egui`, `gltf`, `image`/`exr`, CUDA/TensorRT) live inside dedicated owning crates so edits to rendering algorithms or app logic never trigger their recompilation ([implementation.md 2](implementation.md#2-build-performance-hygiene-rust)).
- **Isolate experiments from the baseline:** Keep speculative rendering algorithms, research papers, or alternate neural backends behind narrow subsystem interfaces—or on separate git branches—so abandoned experiments never leave dead toggles in the core pipeline ([code-style.md 1.5](code-style.md#15-maintenance-trade-offs-and-review-discipline)).

### 1.5 Budgets, responsiveness, and graceful degradation
Treat **responsiveness, frame-time ceilings, VRAM caps, and error/variance targets** as first-class architectural inputs rather than afterthoughts.
- Support explicit **Perf-priority** (hit frame-time and memory targets; never stall UI/presentation waiting for convergence) and **Quality-priority** (accumulate until variance/error and resolution targets are met before finalizing) budgeting modes.
- Keep user interaction (controls, settings UI, cancellation, pause/resume) responsive regardless of scene rendering or asset-loading latency (4.1, 4.5).

### 1.6 Architectural discipline and trade-off evolution
Apply [code-style.md 1.2](code-style.md#12-kiss-and-least-accidental-complexity) and [1.5](code-style.md#15-maintenance-trade-offs-and-review-discipline) at system scale:
- Introduce a new crate, worker thread, GPU queue, or indirection layer only when it solves a concrete coupling, build-time, responsiveness, or measured throughput constraint.
- Re-evaluate architectural compromises whenever major hardware capabilities, rendering passes, or workload profiles shift; prune obsolete abstraction layers aggressively.

---

## 2. Architecture Design & Modeling Methodology

Before implementing a new subsystem, crate boundary, concurrency protocol, or GPU pipeline stage, produce lightweight written models covering the four views below. Modeling catches synchronization deadlocks, ownership conflicts, and memory-bandwidth ceilings when changes cost minutes instead of weeks.

### 2.1 Four required modeling views

| Model View | What It Specifies | Observable Failure It Prevents |
| --- | --- | --- |
| **Dataflow & Ownership** | Producers, consumers, memory domains (Host / Staging / Device-Local / External CUDA), data volumes per frame, and single owner per resource | Hidden copies, double-owned GPU handles, PCIe bandwidth saturation, stale mirrored state |
| **Execution & Concurrency** | OS threads, GPU queues (graphics, async compute, transfer, CUDA stream), sync primitives, wait edges, and blocking bounds | Deadlocks, priority inversion, UI stalls, CPU-GPU pipeline bubbles, oversubscription |
| **State Machine & Lifetimes** | Explicit states, legal transitions, terminal cleanup, and failure fallbacks (swapchain, renderer pause/resume, shader hot-reload, allocator slots) | Use-after-free, invalid Vulkan layouts, stuck loading states, broken pipelines after bad edits |
| **Analytical Cost Budget** | Back-of-the-envelope VRAM, bandwidth, pass time, and input-to-photon latency targets ([performance-model.md](performance-model.md)) | Building architectures that cannot physically meet frame-time or VRAM targets |

**Modeling conventions:**
- Encode **legal states and transitions in the Rust type system** (enums, typestates, generational handles) whenever they pass the low unwrap-tax gate ([code-style.md 2.2](code-style.md#22-naming-and-type-encoded-distinctions)); enforce remaining protocol invariants with runtime assertions ([code-style.md 5](code-style.md#5-invariants--error-handling)).
- Prefer small, concrete diagrams (ASCII or Mermaid DAGs/state diagrams) and numerical tables over long prose descriptions.
- Keep models adjacent to the design or in `docs/` so they evolve alongside the code rather than rotting in chat logs.

### 2.2 Architecture Decision Records (ADRs)
Record a brief ADR (in `docs/adr/` or the relevant `docs/*.md` design doc) whenever a decision is **costly to reverse**—such as crate boundaries, GPU resource/descriptor architecture, render-graph synchronization model, Vulkan–CUDA interop, or scene/asset binary formats.

Keep each ADR to one page with five fields:
1. **Context & Constraints:** The problem, workload numbers, and hard hardware/API constraints.
2. **Decision:** Concrete choice made.
3. **Alternatives Rejected:** 1–3 realistic alternatives and the specific reason each lost.
4. **Consequences & Trade-offs:** Expected costs (complexity, VRAM, latency, portability) accepted knowingly.
5. **Revisit Trigger:** The observable condition under which this decision should be reconsidered (e.g., *"revisit if neural pass time drops below 0.3 ms or Cooperative Vectors reach full target-hardware support"*).

---

## 3. Workspace, Crate & Subsystem Boundaries

### 3.1 Framework vs. App separation
Split workspace responsibilities along a clean **Framework vs. App** seam so rendering algorithms and application state stay concise and readable while low-level plumbing stays reusable and isolated:

```text
+-------------------------------------------------------------------+
|  App Crate (renderer algorithms, app state, budgets, experiments) |
|  app/  renderer/  scene/  camera/  physics/  input/  config/      |
+----------------------------------+--------------------------------+
                                   | depends inward on
                                   v
+-------------------------------------------------------------------+
|  Framework Crates (plumbing & infrastructure, isolated heavy deps)|
|  gpu (ash, alloc, render graph, sync) | shaders (slangc, reflect) |
|  assets (gltf, image, exr, meshopt)   | gui (egui backend)        |
|  neural (CUDA, TensorRT interop)      | profiling (Tracy, NVML)   |
+-------------------------------------------------------------------+
                                   | depends inward on
                                   v
+-------------------------------------------------------------------+
|  Core / Math / Shared Schemas (pure, zero GPU/OS dependencies)    |
|  glam, bytemuck Pod layouts, handles, config types, error enums   |
+-------------------------------------------------------------------+
```

- **Start flat, split on measured friction:** While a subsystem is small and fast to compile, keep it as a cleanly bounded module with inward-only imports (`src/gpu/`, `src/assets/`, etc.). Promote it into its own workspace crate as soon as heavy dependencies hurt incremental rebuild times (`cargo build --timings`) or multiple binaries/tools (headless runner, benchmarks, asset preprocessor) need it independently.

### 3.2 Subsystem and dependency isolation matrix
Keep heavy crates pinned to their owning subsystem ([implementation.md 2](implementation.md#2-build-performance-hygiene-rust)):

| Subsystem / Owning Layer | Responsibility | Isolated External Dependencies | Must Not Depend On |
| --- | --- | --- | --- |
| **Core / Schemas** | Handles, math conventions, `#[repr(C)]` GPU structs, config types, pure traits | `glam`, `bytemuck`, `thiserror` | `ash`, `winit`, `egui`, `gltf`, CUDA |
| **GPU (`gpu`)** | Vulkan device/queues, sub-allocator, buffers/images, BLAS/TLAS, render graph, swapchain, timestamps | `ash`, `ash-window` | `egui`, `gltf`, `renderer`, `physics` |
| **Shaders (`shaders`)** | External `slangc`/`glslc` invocation, include graph, content cache, `spirv-val`, SPIR-V reflection | `notify` (watch), reflection crate | `winit`, `egui`, `renderer` |
| **Assets (`assets`)** | glTF/GLB loading, texture/EXR decoding, `meshopt` optimization, LOD generation | `gltf`, `image`, `exr`, meshopt | `ash`, `winit`, `egui` |
| **Scene / Physics / Camera** | Scene graph, transforms, materials, lights, physical camera/lens/shutter, rigid-body sim | `glam`, `rayon` (if needed) | `ash`, `winit`, `egui` |
| **Renderer (`renderer`)** | Hybrid passes (raster, HWRT, SSRT, SDF, neural), sampling, denoising, reconstruction, budgets | Core + GPU + Neural interfaces | `winit`, `egui` |
| **Neural (`neural`, optional)** | TensorRT / CUDA inference, external memory/semaphore interop, weight loading | CUDA / TensorRT bindings | `winit`, `egui`, `gltf` |
| **GUI / Window (`gui`, `app`)** | Window loop, input capture, floating settings tabs, progress bars, debug views | `winit`, `egui`, `egui-ash-renderer` | Internal shader/physics math |
| **Profiling / Telemetry** | Tracy integration, Vulkan timestamps, NVML telemetry, JSON/CSV/HTML report export | `tracing`, Tracy/NVML bindings | Renderer pass internals |

### 3.3 Headless and deterministic execution seam
The renderer must operate identically **with or without a window/swapchain**.
- Abstract the final presentation target behind a minimal target interface (swapchain image vs. offscreen readback/export image).
- Headless mode executes the exact same scene, camera, render graph, and shaders with fixed seeds and deterministic frame-step clocks so visual regression tests, convergence sweeps, and automated benchmarks never diverge from interactive execution.

### 3.4 Centralized config and decoupled UI architecture
- Maintain a single hierarchical `AppConfig` schema separated from defaults and presets ([code-style.md 3.3](code-style.md#33-separate-noisy-definitions-and-data-from-interfaces-and-logic)).
- UI operates strictly on config snapshots, commands, and read-only telemetry/progress structs—never holding locks on renderer internals or driving simulation stepping directly.
- Group mutually dependent controls together and represent enable/visibility predicates declaratively from the config schema so UI state cannot contradict engine behavior.

---

## 4. Execution, Concurrency & Frame-Pacing Architecture

### 4.1 Decoupled Input, Simulation, Scene Rendering, UI, and Presentation
Avoid monolithic lockstep `poll_input -> simulate -> render_scene -> render_ui -> present` loops where heavy path-tracing or shader stalls freeze camera controls and UI tabs.

```text
  [Input / Window / UI Thread (high-rate, never blocked by heavy RT)]
       |  atomic/lock-free input & config commands
       v
  [Simulation / Physics Step (fixed timestep + camera pose interpolation)]
       |  immutable FrameSnapshot (camera, transforms, config, UI draw list)
       v
  [Render Thread / GPU Submission] -----> [GPU: Graphics + Async Compute + Transfer]
       |                                        |  latest completed SceneImage
       |  independent UI composite pass <-------+  (or paused cached image)
       v
  [Swapchain Present (always composites crisp UI + freshest available scene)]
```

**Architectural criteria:**
- **Decoupled UI and scene rendering:** When scene rendering runs slower than the display refresh rate (e.g., high-SPP Quality-priority mode or heavy path tracing) or is paused, the UI compositor still redraws and presents at interactive frame rates over the latest completed scene texture.
- **Fresh input at presentation/submission:** Sample the latest camera/input snapshot as late as possible before command-buffer submission; run rigid-body physics on a fixed deterministic `dt` with bounded catch-up steps (preventing spiral-of-death) and interpolate visual transforms for rendering.
- **No cross-boundary blocking:** Neither input/UI nor background asset/shader threads may block waiting on a GPU fence or a mutex held across GPU submission.

### 4.2 Frames-in-flight and presentation pacing
Control queue depth deliberately to balance **input-to-photon latency** against **GPU throughput** ([performance-model.md 2.2](performance-model.md#22-input-to-photon-latency-model-queueing-depth)):
- **Frames in flight (`MAX_FRAMES_IN_FLIGHT`):** Default to **2** (double-buffered per-frame command pools, staging rings, descriptor/uniform rings, and timestamp pools) to minimize latency; allow **3** only when profiling proves CPU submission spikes starve the GPU.
- **Swapchain presentation modes:**
  - Prefer `MAILBOX` when available for low-latency tear-free interactive use (overwrites un-displayed frame with freshest output; cap frame rate under Perf budget to avoid wasted power).
  - Fall back to `FIFO` with minimal `minImageCount` (typically 2) for guaranteed tear-free pacing without excess queue latency.
  - Use `IMMEDIATE` only for uncapped throughput benchmarking where tearing is irrelevant.
- **Display-synchronized wake-up:** Use `VK_KHR_present_wait` (or `VK_EXT_present_timing` where available) to pace CPU frame start to actual scanout rather than letting frames pile up in driver queues.
- **Zero mid-loop `vkDeviceWaitIdle`:** Full device drains are permitted only during teardown, swapchain recreation fallback, or explicit renderer pause/reset—never inside steady-state frame execution.

### 4.3 Multi-queue GPU execution and timeline synchronization
- **Standardize on `VK_KHR_synchronization2` and `VK_KHR_timeline_semaphore`:** Express all internal cross-pass and cross-queue dependencies via `vkCmdPipelineBarrier2`, `vkQueueSubmit2`, and monotonically increasing 64-bit timeline values. Use binary semaphores **strictly** at the WSI swapchain acquire/present boundary (where Vulkan WSI requires them).
- **Queue specialization:**
  - **Graphics/Primary Queue:** Primary render graph, raster G-buffer, ray tracing, UI composite, presentation.
  - **Async Compute Queue:** Heavy independent compute/RT work (BLAS/TLAS builds, denoising, SDF/light-tree updates, post-processing) **only when pass duration exceeds ~1–1.5 ms** or overlaps cleanly with raster/transfer work—avoid bouncing tiny passes across queues where semaphore/cache-flush overhead exceeds overlap gain.
  - **Dedicated Transfer Queue:** Asynchronous staging-to-device uploads for textures, meshes, and streaming LODs without stalling rendering queues.
- **Queue-family ownership:** Prefer `VK_SHARING_MODE_CONCURRENT` for resources legitimately shared across a small fixed queue set where hardware penalty is negligible (verify via profiling), or generate explicit release/acquire ownership barriers automatically inside the render graph.

### 4.4 Host threading topology
Prevent thread oversubscription and priority inversion by dividing host threads by role rather than spawning ad-hoc threads:
- **Main / Window / UI thread:** OS event pump, input capture, UI layout, lightweight state dispatch. Never executes blocking disk I/O, mesh processing, shader compilation, or GPU waits.
- **Render submission thread (or non-blocking tick):** Compiles/executes render graph and submits Vulkan command buffers.
- **Compute worker pool (`rayon`):** Bounded to physical/logical cores minus reserved main/render threads for data-parallel CPU bursts (BVH builds, meshopt, physics broadphase/solver, offline image metrics).
- **Dedicated background I/O & compilation workers:** Bounded low-priority worker pool for asset loading, texture decoding, shader compilation, and disk export, communicating progress via atomic counters / lock-free queues ([performance-techniques.md 11](performance-techniques.md#11-queues-channels--schedulers)).

### 4.5 Non-blocking lifecycle operations
- **Pausable renderer:** Pausing halts scene render passes and releases transient/recreatable heavy GPU buffers (e.g., scratch buffers, high-res temporal history if configured) while keeping UI, inspection controls, and last frame visible.
- **Non-blocking loaders with real progress:** Long-running asset/scene loads and preprocessing run off the UI/render threads, exposing structured phase + percentage progress and supporting cancellation.
- **Safe shader hot-reloading:** Watch shader source directories off-thread (`notify`), compile changed targets externally (`slangc`/`glslc`), validate with `spirv-val`, verify bindings/layouts via SPIR-V reflection, build replacement pipelines in the background, and atomically swap pipelines between frames. On any error, log structured diagnostics and **keep the previous valid pipeline active**.

---

## 5. Rendering, Scene, Data & Neural Interop Architecture

### 5.1 Declarative Render Graph DAG
Every frame executes through a **declarative Render Graph** rather than ad-hoc manual barriers scattered across rendering passes:
1. **Declaration:** Each pass declares logical resource reads/writes (usage, stage, format/extent, transient vs. imported persistent).
2. **Dead-Pass Culling:** Traverse backward from frame outputs (swapchain, headless export, active debug buffers) and prune passes with no live consumers.
3. **Topological Scheduling & Queue Assignment:** Order passes respecting data dependencies and split command streams cleanly across graphics / async compute / transfer queues.
4. **Lifetime Analysis & Transient Memory Aliasing:** Compute `[birth_pass, death_pass]` for every transient resource; alias non-overlapping resources onto persistent pooled device-memory heaps via interval coloring, emitting required aliasing barriers and `LOAD_OP_CLEAR` / `LOAD_OP_DONT_CARE` discards ([performance-techniques.md 7](performance-techniques.md#7-arenas--custom-allocators-cpu--gpu)).
5. **Automatic Barrier Synthesis:** Emit minimal batched `VkImageMemoryBarrier2` / `VkBufferMemoryBarrier2` transitions from consecutive resource state transitions; coalesce redundant barriers.

### 5.2 Unified Scene and Hybrid Rendering Architecture
Maintain **one canonical scene representation** shared across all rendering backends so raster, HWRT, SSRT, SDF raymarching, and neural passes never drift in coordinates, lighting, or materials:
- **Canonical Scene Contract:** Right-handed coordinate conventions and matrix layouts documented once in Core; PBR materials, meshes/LODs, instances with hierarchical transforms, emissive surfaces, punctual lights, HDR environment maps, and physical camera model (projection: ortho/perspective/panini/fisheye; aperture texture/shape/size; multi-lens config; shutter response/time/angle; bloom/exposure/tonemapping).
- **Composable Hybrid Pipeline:** Structure passes around standardized intermediate contracts (e.g., visibility/G-buffer, motion vectors, primary/secondary ray reservoirs, direct/indirect radiance buffers, denoised HDR buffer, LDR tonemapped output) so techniques (raster primary vs. ray-traced primary, HWRT vs. SSRT vs. SDF secondary, analytic NEE/MIS vs. ReSTIR, classical denoiser vs. neural reconstruction) compose cleanly and can be A/B benchmarked on identical inputs.

### 5.3 GPU-driven and bindless resource model
Design GPU resource access to scale to large scenes without CPU descriptor churn:
- **Bindless & Device Addresses:** Prefer `VK_KHR_buffer_device_address` (BDA) for geometry, instance, material, and BVH storage buffers, and `VK_EXT_descriptor_buffer` (or `VK_EXT_descriptor_indexing` bindless arrays) for textures/samplers. Pass root table pointers/indices via small push constants.
- **Persistent GPU Sub-Allocation:** Back buffers and images with a pooled device allocator (TLSF / `OffsetAllocator` / buddy pools) plus per-frame linear staging rings—never issue raw `vkAllocateMemory` per mesh or per frame ([performance-techniques.md 7](performance-techniques.md#7-arenas--custom-allocators-cpu--gpu)).
- **Explicit Layouts:** Every shared CPU/GPU struct obeys [implementation.md 1](implementation.md#1-cpugpu-data-layouts) (`#[repr(C)]`, `bytemuck::Pod`, `Zeroable`, `const` size/offset assertions, cross-checked against SPIR-V reflection in tests).

### 5.4 Neural Rendering and Vulkan–CUDA Interop Boundary
Choose the execution tier by network scale to avoid spending more time on cross-API synchronization than on inference itself ([performance-model.md 4.4](performance-model.md#44-neural-rendering-and-vulkancuda-offload-breakeven-model)):

| Neural Workload Scale | Preferred Architecture | Synchronization & Memory Pattern |
| --- | --- | --- |
| **Inline / micro-networks** (neural materials, small MLPs 16–64 wide, neural radiance caches evaluated per pixel/ray) | Native Vulkan compute/RT shaders using `VK_KHR_cooperative_matrix` / Cooperative Vectors (via Slang) | Zero cross-API boundary; runs inline inside the render graph with zero external sync overhead |
| **Heavy global networks** (neural upscaling, deep reconstruction/denoising, large feature networks) | Dedicated `neural` crate executing pre-serialized **TensorRT** engines (FP16/INT8) wrapped in **CUDA Graphs** | Zero-copy `VK_KHR_external_memory` (Vulkan retains allocation ownership) + `VK_KHR_external_semaphore` mapped to Vulkan timeline semaphores; never CPU-synchronize mid-frame |

**Interop invariants:**
- Match tensor memory layouts (e.g., channels-last `NHWC`, multiples of 8/16 for Tensor Cores) directly at the Vulkan shader write boundary to eliminate layout-permutation copy passes.
- Keep PyTorch/training pipelines completely outside the Rust runtime; exchange models through versioned ONNX / serialized TensorRT engine artifacts with recorded weight hashes and precision metadata.

### 5.5 Shader compilation and pipeline caching architecture
- Keep shader compilation strictly external to Cargo during development ([implementation.md 2](implementation.md#2-build-performance-hygiene-rust)): track `#include`/`import` dependencies, hash preprocessed inputs + compiler flags for content-addressed SPIR-V caching, compile in parallel, and persist `VkPipelineCache` across runs to avoid shader-compile frame hitches.
- Reserve `include_bytes!` of precompiled SPIR-V strictly for self-contained release distributions.

---

## 6. Architectural Verification, Observability & Analysis

Design verification and diagnostic seams directly into the architecture rather than retrofitting them after bugs or regressions appear.

### 6.1 Built-in observability seams
- **Execution instrumentation:** Wrap every major CPU phase in Tracy / `tracing` spans and every render-graph pass in Vulkan timestamp queries (async ring readback) + debug labels (`VK_EXT_debug_utils`) so Nsight Graphics, Nsight Systems, and RenderDoc display human-readable pass hierarchies automatically.
- **GPU diagnostic assertion buffer (`GPU_ASSERT`):** Provide an optional verification-build GPU storage buffer where shaders record structured invariant violations (`assert_id`, `shader_id`, `pixel_xy`, `ray_idx`, `bounce`, offending values, `seed`) for checks such as `isFinite(radiance)`, `pdf >= 0.0`, `materialId < materialCount`, and `bounce <= maxBounces`. Read back after test frames and fail automated GPU tests immediately on any hit.
- **Debug visualization outputs:** Route intermediate buffers (albedo, normals, motion vectors, ray counts, bounce heatmaps, BVH traversal steps, variance, FLIP error maps) cleanly through the render graph as selectable debug views with zero cost when culled (5.1).

### 6.2 Model-based, differential, and metamorphic verification
Verify architectural invariants across four complementary testing layers:
- **Stateful / model-based property testing (`proptest`):** Generate arbitrary sequences of API operations against pure architectural cores (render-graph pass additions/culling, GPU allocator alloc/free/coalesce, resource lifetime retirement, camera/UI state transitions) and assert invariants after every step (no overlap, no use-after-free, no uninitialized reads, no leaks, no unexpected panics).
- **Fuzzing (`cargo-fuzz`):** Fuzz untrusted/complex parsing and planning boundaries (glTF/GLB, image/EXR decoders, shader reflection, BVH builders, render-graph compilation, allocator logic).
- **Differential testing:** Maintain reference implementations and compare outputs within tolerance across architectural seams: CPU ray intersection vs. HWRT, brute-force lighting vs. NEE/MIS/ReSTIR, FP32 vs. FP16, PyTorch vs. TensorRT, reference path tracer vs. hybrid renderer.
- **Metamorphic & GPU validation tests:** Verify physical/structural invariances (light-intensity scaling, rigid scene+camera translation, instance reordering, environment+camera rotation, Monte Carlo variance decay). Run all automated GPU tests with `VK_LAYER_KHRONOS_validation` + `VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT`; any validation error fails the test.
- **Permanent regression rule:** Every confirmed defect—whether found by fuzzing, property testing, GPU assertions, or visual inspection—must leave behind a deterministic regression test.

### 6.3 Architectural analysis and fitness checks
Continuously audit architectural health rather than relying on periodic big-bang rewrites:
- **Dependency & boundary fitness:** Enforce acyclic module/crate dependencies and prohibited cross-layer imports via automated `xtask` / CI checks (`cargo tree -d`, `cargo machete`, module-graph lints).
- **Build-time & binary fitness:** Track incremental and clean build timings (`cargo build --timings`) and generic expansion (`cargo llvm-lines`) to catch leaky abstractions or misplaced heavy dependencies early ([implementation.md 2](implementation.md#2-build-performance-hygiene-rust)).
- **Periodic coupling & debt review:** Inspect git churn and cross-file change fan-out—when single conceptual changes repeatedly span unrelated crates or deep folders, refactor the boundary ([code-style.md 3.1](code-style.md#31-semantic-compression), [3.2](code-style.md#32-cohesion-coupling-and-dependency-flow)) and update the corresponding ADR.
