# Performance Engineering Guidelines

Quantitative modeling, benchmarking, profiling, implementation, and analysis guidelines for the Vulkan hybrid raytracer. Each guideline states a concrete, observable criterion rather than vague optimization lore. Treat these as engineering defaults—when a workload or hardware constraint calls for a different compromise, record the measurement and trade-off explicitly.

Prerequisites: [Code Style & Structural Guidelines](code-style.md) (specifically [1.2](code-style.md#12-kiss-and-least-accidental-complexity), [1.5](code-style.md#15-maintenance-trade-offs-and-review-discipline), [2.4](code-style.md#24-comments-on-contracts-and-deviations), and [4.2](code-style.md#42-two-tier-discipline-systemhot-path-vs-domainapp-code)), [Implementation & Build Conventions](implementation.md), [Architecture & System Design Guidelines](architecture.md), and [Rendering Architecture Decisions](rendering-architecture.md). For formal analytical equations, calibration, and residual diagnosis, see [Performance Analysis Model](performance-model.md). For concrete patterns and structures, see [Performance Techniques](performance-techniques.md) and [Data Structures Catalog](data-structures.md).

---

## 1. Core Performance Principles & Hardware Cost Model

### 1.1 Measure-first, hypothesis-driven optimization loop
Never optimize from intuition alone, and never keep complexity that does not produce a verified improvement ([code-style.md 1.2](code-style.md#12-kiss-and-least-accidental-complexity)):
1. **Model:** Estimate the theoretical hardware floor and identify the expected bottleneck (2).
2. **Baseline:** Capture statistically valid baseline timings, VRAM, and image-quality metrics (3).
3. **Profile:** Localize the binding bottleneck top-down before touching code (4).
4. **Hypothesize & Change:** State the expected metric shift, apply one focused change (5), and verify correctness + image quality.
5. **Decide:** Keep the change only if it clears measurement noise and improves the target objective without unacceptable regressions on memory, tail latency, quality, or maintainability; otherwise revert.

### 1.2 Binding-bottleneck focus and mechanical sympathy
Optimize the **binding resource on the critical path**—speeding up an off-critical-path pass or non-binding unit produces zero wall-clock gain.
- On modern CPUs and GPUs, **data movement dominates arithmetic**: prioritize reducing working-set size, memory traffic, cache misses, pointer chasing, branch/warp divergence, and synchronization stalls before micro-optimizing ALU ops.
- Always check whether an optimization merely shifts work to another constrained resource (e.g., shrinking ray-tracing ALU at the cost of doubling VGPR spills or VRAM bandwidth).

### 1.3 Multi-objective Pareto discipline
Performance in a stochastic renderer is never a single scalar. Evaluate every technique on the **5-axis trade-off space**:
1. **Execution time & pacing** (median, P95/P99/P99.9 frame time, input-to-photon latency).
2. **Image & temporal quality** (HDR-FLIP, RMSE, SSIM, LPIPS, temporal stability, variance).
3. **Memory footprint** (peak VRAM, host RAM, acceleration structures, neural weights).
4. **Power & efficiency** (GPU power draw, Joules per frame).
5. **Engineering & build cost** (code complexity, portability, compile time).

Respect the active budgeting contract when enabled ([architecture-backlog.md 7](architecture-backlog.md#7-hybrid-pipeline-contracts--perfquality-budgeting)): **Perf-priority** optimizes quality subject to strict frame-time and VRAM ceilings; **Quality-priority** minimizes wall-clock time and energy to reach a target error/variance threshold.

### 1.4 The 10-point hardware cost checklist
Account explicitly for all ten hardware costs when designing or reviewing any hot subsystem or GPU pass:

| Hardware Cost | Concrete Observable Metric | Primary Failure Mode |
| --- | --- | --- |
| **1. Memory usage** | Peak VRAM & host RAM (bytes), per-pass transient peak | OOM, PCIe paging fallback (catastrophic frame-time collapse) |
| **2. Memory bandwidth** | Achieved DRAM/L2/PCIe GB/s vs. hardware peak (% SOL) | Memory-bound shaders/loops stalling on VRAM or host RAM |
| **3. Memory traffic** | Bytes moved per pixel/ray/frame, L1/L2/LLC hit rates, coalescing efficiency | Scattered AoS loads, uncoalesced warps, redundant staging uploads |
| **4. Utilization** | CPU core %, GPU SM/ALU %, RT Core %, Tensor Core % | Idle hardware due to CPU starvation, barriers, or undersized dispatches |
| **5. Throughput** | Rays/s, samples/s, frames/s, primitives/s, inferences/s | Algorithmic inefficiency ($O(N)$ scans, poor BVH SAH, wasted rays) |
| **6. Latency** | Input-to-photon ms, frame pacing P99/P99.9, submission & readback delay | Deep swapchain queues, mid-frame stalls, blocking I/O or compiles |
| **7. Parallelization** | Speedup vs. thread/queue count, active thread/lane efficiency | Serial bottlenecks, tiny workgroups, unoverlapped async compute/transfer |
| **8. Synchronization** | Barrier/fence/semaphore wait time, mutex contention, pipeline bubbles | Over-strict barriers, `vkDeviceWaitIdle`, Vulkan–CUDA host syncs, false sharing |
| **9. Occupancy** | Active warps/wavefronts vs. hardware max per SM/CU | High VGPR/register pressure, local-memory spills, oversized LDS allocations |
| **10. Driver overhead** | CPU time inside `vkQueueSubmit`, command recording, descriptor updates | Per-draw descriptor churn, unbatched draws, missing `VkPipelineCache` |

---

## 2. Analytical Performance Modeling Discipline

Build a lightweight analytical model *before* writing hot-path code, comparing algorithms, or tuning shaders. The full equations, machine calibration constants, domain sub-models, and residual-diagnosis worksheet live in [Performance Analysis Model](performance-model.md); apply them with these operational rules:

### 2.1 Pre-implementation modeling gate
Before committing to a new pass, hot data structure, multi-queue split, or neural offload, fill out the compact model worksheet ([performance-model.md 5.3](performance-model.md#53-worked-analysis-worksheet-example-1440p-1-bounce-diffuse-gi-pass)) to estimate:
- **Peak memory & aliasing feasibility:** Verify $M_{\text{peak}} \le 0.90 \cdot M_{\text{VRAM,avail}}$ ([performance-model.md 2.3](performance-model.md#23-peak-memory-and-transient-aliasing-model)) so the design never triggers PCIe paging cliffs.
- **Ideal resource floors & binding regime:** Compute the compute/RT/Tensor floor ($T_{\text{comp}}$), hierarchical cache/DRAM bandwidth floor ($T_{\text{mem}}$ via Cache-Aware Roofline / ECM), latency-hiding requirement ($T_{\text{lat}}$ via Little's Law & Volkov occupancy–ILP), and fixed overhead floor ($T_{\text{fixed}}$) ([performance-model.md 3](performance-model.md#3-level-2-pass--kernel-bound-model)).
- **Offload & scaling breakeven:** Explicitly model synchronization tax and resource interference before splitting work across CPU threads, async compute queues, or Vulkan–CUDA/TensorRT boundaries ([performance-model.md 4.3](performance-model.md#43-parallel-scaling-and-multi-queue-overlap-model), [4.4](performance-model.md#44-neural-rendering-and-vulkancuda-offload-breakeven-model)).

### 2.2 Speed-of-Light stopping criterion & residual feedback
- Calibrate sustained hardware ceilings once per target machine/driver ([performance-model.md 1.1](performance-model.md#11-machine-parameter-table-calibrate-once-per-target-hardware), [5.1](performance-model.md#51-calibration-checklist)) rather than relying on datasheet peaks.
- After benchmarking, evaluate the Speed-of-Light efficiency ratio $\rho = T_{\text{ideal\_floor}} / T_{\text{measured}}$ ([performance-model.md 5.2](performance-model.md#52-model-vs-measurement-residual-diagnosis)):
  - **$\rho \ge 0.70$:** Near the hardware floor—stop micro-tuning and pursue algorithmic work/data reduction (compression, pass fusion, sampling/ReSTIR, hybrid fallback).
  - **$\rho < 0.70$:** Use the residual $\Delta T = T_{\text{measured}} - T_{\text{ideal\_floor}}$ to target the specific broken model assumption (traffic amplification, spills, latency/bubbles, or divergence) during profiling (4).

---

## 3. Benchmarking Methodology & Experimental Rigor

### 3.1 Benchmark taxonomy and tooling matrix

| Domain | Primary Tools | What It Measures | Key Guardrail |
| --- | --- | --- | --- |
| **CPU algorithms** | `criterion` (`std::hint::black_box`) | Micro/macro CPU latency distributions, regression deltas | Prevent dead-code elimination; test realistic working-set sizes (cold & warm cache) |
| **GPU passes & workloads** | Vulkan timestamp queries (`VK_EXT_calibrated_timestamps`), Vulkan pipeline statistics | Per-pass GPU execution time, primitive/invocation counts | Async ring readback only; group at pass granularity; calibrate to host monotonic clock |
| **Frame pacing & presentation** | `PresentMon` | App latency, display latency, frame-time jitter, presenter drops | Measure on actual display pipeline, not just internal timer loops |
| **Neural inference** | TensorRT `trtexec`, end-to-end interop harness | FP32/FP16/INT8 kernel latency, Tensor Core throughput, CUDA Graph overhead | Benchmark both isolated engine (`trtexec`) and full Vulkan–CUDA round-trip |
| **Image & temporal quality** | Custom headless harness: **FLIP / HDR-FLIP**, MSE, RMSE, PSNR, SSIM, LPIPS, temporal diff | Perceptual error, HDR accuracy, Monte Carlo variance, flickering, NaN/Inf | Compare against high-SPP ground-truth references; always emit visual diff/FLIP heatmaps |
| **Build & binary performance** | `cargo build --timings`, `cargo llvm-lines`, `cargo bloat`, `cargo tree -d`, `cargo machete`, `hyperfine`, `rustc` self-profile | Clean/incremental compile times, monomorphization bloat, binary size | Track alongside renderer perf so architecture changes do not rot iteration speed |

### 3.2 Mandatory metrics catalog
Capture the applicable subset from these standardized metric groups so experiments remain directly comparable:
- **General runtime:** Median, P95, P99, P99.9 frame time (ms), frame-time variance/MAD, avg FPS (secondary to frame time—frame time is linear and additive, FPS is hyperbolic), CPU submission time, GPU execution time, per-pass GPU timings, startup time, shader compile time, scene load time, peak VRAM (MiB), GPU power (W), energy per frame (mJ/frame).
- **Ray tracing, SDF & voxel traversal:** Rays/second (MRays/s), rays/pixel, average path length, shadow ray count, ray termination distribution, BLAS & TLAS build/refit time (ms), acceleration structure / voxel brick & DAG memory (MiB), traversal efficiency (box/tri tests, SDF steps, or voxel DDA/cone steps per ray), brick/page cache hit rate, dynamic voxelization/clipmap update time (ms), shader/warp divergence.
- **Neural rendering:** Inference latency (ms), training iteration time, Tensor Core utilization (%), FP32 vs. FP16 vs. INT8 speedup & quality delta, model VRAM footprint (MiB), Vulkan–CUDA sync overhead (ms), tensor conversion overhead (ms).
- **Image quality:** Mean & P99 **HDR-FLIP** / **LDR-FLIP** (primary perceptual metrics for graphics/noise), MSE, RMSE, PSNR, SSIM, LPIPS, relative HDR radiance error, Monte Carlo variance, temporal instability error (on animated camera tracks), and NaN/Inf pixel count (must be 0).

### 3.3 Controlled execution protocol
A benchmark without environmental control measures noise, not code:
- **Build & validation hygiene:** Benchmark `--release` builds (with `debug = true` line info only when profiling). **Disable Vulkan validation layers and `GPU_ASSERT` buffers during timed runs**; run them in separate correctness passes.
- **Warmup & steady state:** Discard warmup frames/iterations until GPU pipelines, shader caches, CPU caches, allocators, and thermal/clock states reach steady state before recording samples.
- **Clock & thermal control:** Lock GPU application clocks where supported (`nvidia-smi -lgc` / NVML) and continuously sample GPU temperature, clocks, and power via NVML; flag or reject runs with thermal throttling or clock shifts.
- **Determinism:** Fix all RNG seeds, camera tracks, animation timestamps, resolution, and config presets; keep OS background load minimal and never run timed benchmarks on battery or power-saving governors.

### 3.4 Statistical rigor
- **Never judge by bare averages or single runs:** Frame times and CPU timings are right-skewed with heavy tails. Always report **median**, **MAD or IQR**, **P95 / P99 / P99.9**, sample count $N$, and **bootstrap confidence intervals** (e.g., 95% CI, built into `criterion` for CPU and computed in the harness for GPU/frame benchmarks).
- **Distinguish signal from noise:** A claimed speedup is valid only when confidence intervals separate cleanly across multiple independent runs/re-launches (catching OS page-layout / ASLR / cache-set variance).
- **Stochastic rendering convergence:** When benchmarking Monte Carlo estimators or variance-reduction techniques, evaluate across multiple independent RNG seeds and report both equal-sample and equal-time error curves.

### 3.5 Reproducibility manifest and automated reports
Every saved benchmark result must emit **machine-readable JSON/CSV** alongside a **reproducibility manifest** capturing:
- Git commit SHA + dirty flag, host OS & CPU model, GPU model & driver version.
- Rust toolchain, `slangc`/CUDA/TensorRT versions, and Cargo profile/compiler flags.
- Content hashes of compiled SPIR-V shaders, scene/asset files, and neural weights + precision mode.
- Full serialized `AppConfig`, resolution, RNG seeds, warmup/measured frame counts, and NVML clock/temperature/power summary.
- Generate an **interactive HTML report** pairing timing distributions, per-pass stacked bars, Pareto plots, rendered outputs, and FLIP / pixel-difference heatmaps.

---

## 4. Profiling & Bottleneck Localization Workflow

### 4.1 Strict top-down localization protocol
Never jump directly to shader assembly or micro-optimizations before isolating the bottleneck across all three scopes:

```text
  Stage 1: Macro Timeline (Seconds / Multi-Frame)
    Tools: Tracy, NVIDIA Nsight Systems, Vulkan timestamp queries, PresentMon
    Goal:  Classify frame as CPU-bound, GPU-bound, Sync/Bubble-bound, or Present/Driver-bound.
                          |
                          v
  Stage 2: Meso Pass & Subsystem (Single Frame / Pass)
    Tools: NVIDIA Nsight Graphics (SOL%, Frame Timeline, RT stats), RenderDoc, Tracy zones/allocs
    Goal:  Pinpoint the top 1–2 expensive passes, barriers, draw/dispatch batches, or CPU subsystems.
                          |
                          v
  Stage 3: Micro Kernel & Core (Instruction / Cache / Warp)
    CPU:   Top-Down Microarchitecture Analysis (TMAM: Retiring, Bad Speculation, Frontend, Backend)
           via `perf stat --topdown` / VTune + hardware LLC/branch counters.
    GPU:   Nsight Graphics Shader Profiler / Nsight Compute (Roofline, SM vs DRAM/L2 SOL%,
           warp stall reasons, VGPR/LDS occupancy limiters, ray divergence, Tensor Core %).
```

- **Always inspect Speed-of-Light (SOL%) first on GPU:** If both Compute SOL and Memory SOL are low (< 50%), the kernel is latency-, occupancy-, barrier-, or divergence-bound—inspect **warp stall reasons** (long scoreboard, barrier, wait, math pipe throttle) rather than guessing.
- **Verify Tensor Core utilization directly:** Never assume TensorRT or Cooperative Matrix code runs on Tensor Cores; confirm non-zero Tensor pipe / HMMA utilization in Nsight Compute or Nsight Graphics.

### 4.2 Diagnostic signature table

| Observed Symptom | Confirming Signal / Tool | Likely Root Cause | Primary Fix Direction |
| --- | --- | --- | --- |
| GPU idle gaps between passes or frames | Nsight Systems / Tracy timeline gaps | CPU submission starvation, mid-frame fence/readback, over-strict barriers | Batch/async submissions, remove host waits, relax barriers ([techniques 7](performance-techniques.md#7-asynchronous-work-pipelining--cross-queue-concurrency)) |
| High CPU time in Vulkan calls | Tracy / flamegraph inside `ash` / driver | Descriptor set churn, excessive draws/pipeline switches, uncached PSOs | Bindless/BDA/Descriptor Buffer, indirect dispatch, `VkPipelineCache` ([techniques 8](performance-techniques.md#8-gpu--neural-micro-optimization-techniques-vulkan--slang--cuda)) |
| CPU Backend Memory Bound (TMAM) | `perf` / VTune high LLC miss & DRAM bound | AoS traversal, pointer chasing, false sharing, huge structs | SoA/AoSoA, slot maps/dense arrays, cache-line padding, hot/cold split ([techniques 3](performance-techniques.md#3-memory-layouts-simd--branchless-execution), [data-structures 1](data-structures.md#1-linear-containers-dynamic-lists--bitsets)) |
| CPU Bad Speculation (TMAM) | High branch mispredictions | Data-dependent branches inside inner loops | Branchless/bitwise masks, sorting/partitioning by predicate, lookup tables ([techniques 1](performance-techniques.md#1-precomputation-luts--compression), [2](performance-techniques.md#2-parallel-reductions-scans-sorting--list-updates), [9](performance-techniques.md#9-bitwise-representations-swar--hardware-bit-intrinsics)) |
| GPU high DRAM/L2 SOL%, low Compute SOL% | Nsight Graphics / Compute Roofline | Memory-bandwidth bound pass | Compress payloads/G-buffers (FP16, octahedral), fuse passes, LDS tiling ([techniques 1](performance-techniques.md#1-precomputation-luts--compression), [8](performance-techniques.md#8-gpu--neural-micro-optimization-techniques-vulkan--slang--cuda)) |
| GPU low Occupancy, high Long Scoreboard / spills | Nsight shader stats (VGPRs/thread, local mem) | Oversized ray payload, dynamic local arrays, monolithic megakernel | Shrink payload, split into wavefront passes, short-stack/restart trail ([techniques 4](performance-techniques.md#4-ray-tracing-traversal--coherence-techniques), [data-structures 4.1](data-structures.md#41-stacks--recursion-elimination)) |
| High RT time, low active-lane efficiency | Nsight Graphics RT divergence & traversal stats | Incoherent secondary rays, expensive `any-hit`, degraded refit BVH | SER (`HitObject`), wavefront sort/compact, opaque/OMM flags, rebuild BVH ([techniques 4](performance-techniques.md#4-ray-tracing-traversal--coherence-techniques)) |
| High P99/P99.9 spikes despite low median | PresentMon / Tracy frame histogram | Runtime shader compile, heap resize/alloc, TLAS spike, OS page fault | `VkPipelineCache`, pre-allocated arenas/rings, async BLAS/TLAS builds ([data-structures 2](data-structures.md#2-cyclic--ring-buffers), [3](data-structures.md#3-arenas-slot-maps--allocators)) |
| Neural pass slower than isolated `trtexec` | Nsight Systems Vulkan + CUDA timeline | Cross-API sync stalls, CPU waits, NCHW↔NHWC transpose copies | Shared timeline semaphores, CUDA Graphs, native NHWC shader writes ([architecture-backlog.md 10](architecture-backlog.md#10-neural-rendering--vulkancuda-interop)) |

---

## 5. Performance-Aware Implementation Discipline

Apply the two-tier style boundary from [code-style.md 4.2](code-style.md#42-two-tier-discipline-systemhot-path-vs-domainapp-code): keep cold orchestration code idiomatic and readable, while enforcing the strict runtime invariants below on measured hot paths and per-frame loops.

### 5.1 Hot-path allocation and state invariants
- **Zero per-frame heap allocations on the render/simulation loop:** Pre-allocate scratch `Vec`s (reuse via `clear()`), per-frame bump arenas, fixed-capacity rings, and persistent GPU transient heaps ([data-structures.md 1](data-structures.md#1-linear-containers-dynamic-lists--bitsets), [2](data-structures.md#2-cyclic--ring-buffers), [3](data-structures.md#3-arenas-slot-maps--allocators)). Verify periodically with Tracy memory-allocation tracking.
- **No accidental hidden work:** Watch for implicit `Clone` of collections, `String` formatting on un-emitted logs, repeated `HashMap` hashing of dense integer IDs, and redundant matrix inversions or normalized-vector recomputations inside inner loops.

### 5.2 CPU implementation rules
- **Data layout first:** Choose SoA/AoSoA for SIMD/streaming kernels, dense packed arrays + sparse/generational handles for dynamic entity tables, and hot/cold struct splitting when inner loops touch only a few fields ([performance-techniques.md 3](performance-techniques.md#3-memory-layouts-simd--branchless-execution), [data-structures.md 1](data-structures.md#1-linear-containers-dynamic-lists--bitsets), [3](data-structures.md#3-arenas-slot-maps--allocators)).
- **Eliminate false sharing:** Pad or align independently written per-thread atomics, counters, and SPSC queue indices to 64 bytes (`#[repr(align(64))]`) ([performance-techniques.md 6](performance-techniques.md#6-synchronous-threading--low-contention-synchronization), [data-structures.md 4.2](data-structures.md#42-queues-deques--schedulers)).
- **Work with LLVM, not against it:** Prefer slice-bounded loops or iterators that elide bounds checks cleanly; hoist invariant lengths and divisors out of loops; use `std` bit intrinsics and power-of-two/bitmask representations where arithmetic or branching dominates ([performance-techniques.md 9](performance-techniques.md#9-bitwise-representations-swar--hardware-bit-intrinsics)); avoid `#[inline(always)]` unless profiling proves an inlining miss ([implementation.md 2](implementation.md#2-build-performance-hygiene-rust)); inspect disassembly (`cargo-show-asm` / `godbolt`) only on confirmed hot inner loops.

### 5.3 GPU and Vulkan implementation rules
- **Minimize synchronization and API overhead:** Batch barriers with `vkCmdPipelineBarrier2`, avoid `ALL_COMMANDS` / `MEMORY_READ|WRITE` catch-all masks, prefer BDA + Descriptor Buffer/bindless over per-object descriptor sets, and drive variable-count GPU passes via `vkCmdDispatchIndirect`.
- **Keep ray payloads and register footprints lean:** Pack payloads tightly (FP16 / octahedral normals / quantized IDs), avoid indexing local arrays with dynamic indices (forces local-memory spilling), and prefer inline `VK_KHR_ray_query` or wavefront compute stages when deep multi-bounce state balloons megakernel registers.
- **Exploit hardware hierarchy:** Use subgroup/wave intrinsics (`subgroupAdd`, `subgroupBallot`, `subgroupShuffle`) to aggregate reductions and atomic updates once per subgroup instead of once per thread; pad shared memory (LDS) strides to avoid 32-way bank conflicts ([performance-techniques.md 8](performance-techniques.md#8-gpu--neural-micro-optimization-techniques-vulkan--slang--cuda)).

### 5.4 Precision and approximation budgeting
Treat numerical precision as an explicit engineering budget rather than defaulting blindly to FP32 everywhere:
- **Promote to `f64` / compensated math where cancellation breaks correctness:** World-space triangle edge vectors far from origin ([code-style-examples.md 2.4](code-style-examples.md#24-comments-on-contracts-and-deviations)), large summed-area tables (SAT), long-running energy/PDF accumulation, and simulation clocks.
- **Compress to `f16` / `bf16` / `int8` / quantized formats where bandwidth dominates:** Ray payloads, G-buffer normals (octahedral), albedo/roughness, compressed BVH child bounds, temporal reservoir payloads, and neural network weights/activations.
- **Verify every approximation:** Every precision reduction or fast-math LUT must pass differential and HDR-FLIP regression checks against an FP32/FP64 reference before merging.

### 5.5 Technique and data-structure selection
Before writing custom micro-optimizations, consult [Data Structures Catalog](data-structures.md) and [Performance Techniques](performance-techniques.md) to pick the right asymptotic structure, cache/GPU layout, or concurrency pattern for the access profile.

---

## 6. Performance Analysis, Trade-Offs & Regression Discipline

### 6.1 Pareto frontier and decision questions
Analyze benchmark outputs by plotting **quality (HDR-FLIP / RMSE / temporal error) against cost (frame time ms, VRAM MiB, energy mJ)** rather than comparing isolated tables. Every major rendering experiment should explicitly answer:
1. *Fixed time budget:* Which algorithm produces the lowest HDR-FLIP / temporal error within **8 ms** (or target frame budget)?
2. *Fixed quality target:* Which algorithm reaches target error/variance in the **fewest milliseconds** (and lowest Joules)?
3. *Memory efficiency:* How much VRAM does each technique consume per unit of quality improvement?
4. *Offload justification:* Does neural inference or async compute beat the classical/single-queue baseline after paying full synchronization and conversion overhead?
5. *Dynamic stability:* How do frame time and temporal error behave under rapid camera motion, scene edits, and rigid-body interactions (not just static Cornell Box views)?

### 6.2 Tail latency, variance, and energy analysis
- Investigate **P99 and P99.9 spikes** independently from median frame time: interactive smoothness fails when 1% of frames hitch from pipeline compiles, dynamic reallocations, GC/free-list sweeps, or TLAS rebuilds.
- Track **energy per frame** ($\text{Watts} \times \text{seconds/frame}$) alongside frame time—an optimization that saves 3% frame time while spiking power by 30% (e.g., spinning busy-waits or unthrottled mailbox frames) is often a net regression.

### 6.3 Tiered verification and regression cadence
Separate fast developer feedback from noise-controlled performance gates:

| Tier | Cadence | Checks Run |
| --- | --- | --- |
| **On save / dev** | Continuous | `cargo check`, affected unit tests, shader compile & `spirv-val`, ad-hoc `criterion` micro-benches |
| **Pre-commit** | Every commit | `cargo xtask lint`, unit + fast property tests, regression corpus |
| **CI (PR)** | Every push/PR | Workspace tests, headless correctness + visual/FLIP tolerance checks, Vulkan validation layers, `cargo build --timings` & binary/dependency checks |
| **Dedicated HW / Scheduled** | Nightly / release / experiment | Locked-clock GPU benchmarks, full Pareto quality-vs-time sweeps, PresentMon pacing, `trtexec`/interop profiling, mutation & extended fuzzing |

- **Never gate PRs on noisy shared-runner timings:** Use shared CI for deterministic correctness, build-graph health, and algorithmic instruction/allocation counters; enforce strict wall-clock performance regression budgets on dedicated, clock-locked hardware.

### 6.4 Optimization hygiene and expiry review
- Whenever code deviates from the simplest straightforward implementation for performance, add a 1–2 line comment stating the measured reason ([code-style.md 2.4](code-style.md#24-comments-on-contracts-and-deviations)).
- Periodically re-benchmark historical optimizations after major compiler, driver, GPU, or architecture upgrades; delete any optimization whose measured benefit has vanished ([code-style.md 1.5](code-style.md#15-maintenance-trade-offs-and-review-discipline)).
