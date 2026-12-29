# Rendering & GPU Performance Guidelines

Vulkan, GPU, ray-tracing, SDF/voxel, and neural-rendering performance rules specializing the project-agnostic methodology in [Performance Engineering Guidelines](performance.md).

Prerequisites: [Performance Engineering Guidelines](performance.md), [Rendering Architecture Decisions](rendering-architecture.md), [Implementation & Build Conventions](implementation.md), [Performance Analysis Model](performance-model.md), and [Rendering & GPU Performance Model](rendering-performance-model.md). For concrete structures and GPU/rendering patterns, see [Data Structures Catalog](data-structures.md) and [Performance Techniques](performance-techniques.md).

---

## 1. Rendering Pareto Objectives & Decision Questions

Evaluate rendering techniques on a **4-axis Pareto space**—**frame time & pacing × spatial/temporal image quality × peak VRAM × engineering complexity** (optional power/energy axis when optimizing efficiency, [performance-model.md 8](performance-model.md#8-optional-extensions-deferred)). Respect the active budgeting contract when enabled ([architecture-backlog.md 7](architecture-backlog.md#7-hybrid-pipeline-contracts--perfquality-budgeting)): **Perf-priority** minimizes error within hard frame-time and VRAM caps; **Quality-priority** minimizes wall-clock time to reach target spatial/temporal error.

Every major rendering experiment should explicitly answer:
1. *Fixed time budget:* Which algorithm achieves the lowest spatial and temporal error within **8 ms** (or target frame budget)?
2. *Fixed quality target:* Which algorithm reaches target error/variance in the **fewest milliseconds**?
3. *VRAM efficiency:* How much VRAM does each technique consume per unit of quality improvement?
4. *Offload justification:* Does neural inference or async compute beat the classical/single-queue baseline after paying full synchronization and layout-conversion overhead?
5. *Dynamic stability:* How do frame time and **screen-space tail error** behave under rapid camera motion, scene edits, and rigid-body interactions (not only static Cornell Box views)?

---

## 2. Rendering & GPU Benchmarking Tooling and Metrics

### 2.1 GPU, presentation, neural, and quality tooling matrix

| Domain | Primary Tools | What It Measures | Key Guardrail |
| --- | --- | --- | --- |
| **GPU passes & workloads** | Vulkan timestamp queries (`VK_EXT_calibrated_timestamps`), Vulkan pipeline statistics | Per-pass GPU time, primitive/invocation counts | Async ring readback only; group at pass granularity; calibrate to host monotonic clock |
| **Frame pacing & presentation** | `PresentMon` | App latency, display latency, frame-time jitter, presenter drops | Measure on actual display pipeline, not internal timer loops alone |
| **Neural inference** | TensorRT `trtexec`, end-to-end Vulkan–CUDA harness | FP32/FP16/INT8 latency, Tensor Core %, CUDA Graph overhead | Benchmark both isolated engine (`trtexec`) and full Vulkan–CUDA round-trip |
| **Image & temporal quality** | Custom headless harness: **HDR-FLIP / FLIP**, MSE, RMSE, PSNR, SSIM, LPIPS, per-pixel variance & temporal residual percentiles | Spatial accuracy, perceptual error, Monte Carlo noise, **localized temporal outliers**, NaN/Inf | Compare against high-SPP ground-truth references; always emit diff, FLIP, and outlier heatmaps |
| **GPU clock & thermal control** | NVIDIA NVML / `nvidia-smi -lgc` | Sustained clocks, temperature, throttling detection | Lock GPU application clocks where supported; reject runs with clock/thermal shifts |

### 2.2 Rendering-specific metrics catalog
- **GPU & frame runtime:** Median, P95, P99, P99.9 frame time (ms; prefer frame time over FPS because frame time is linear and additive), frame-time MAD, CPU Vulkan submission time, GPU execution time, per-pass GPU timings, startup/shader-compile/scene-load times, peak VRAM (MiB).
- **Ray tracing, SDF & voxel traversal:** MRays/s, rays/pixel, average path length, shadow ray count, ray termination distribution, BLAS & TLAS build/refit time (ms), acceleration structure / voxel brick & DAG memory (MiB), traversal efficiency (box/tri tests, SDF steps, or voxel DDA/cone steps per ray), brick/page cache hit rate, dynamic voxelization/clipmap update time (ms), shader/warp divergence.
- **Neural rendering:** Inference latency (ms), training iteration time, Tensor Core utilization (%), FP32 vs. FP16 vs. INT8 speedup and quality delta, model VRAM footprint (MiB), Vulkan–CUDA sync overhead (ms), tensor layout-conversion overhead (ms).
- **Image quality & temporal outlier detection:**
  - *Global & perceptual metrics:* Mean **HDR-FLIP** / **LDR-FLIP**, MSE, RMSE, PSNR, SSIM, LPIPS, relative HDR radiance error, and NaN/Inf pixel count (must be `0`).
  - *Screen-space outlier percentiles (temporal & spatial):* Track **screen-space P50, P95, P99, P99.9, and max** across all screen pixels of (1) **per-pixel temporal variance** (over static or motion-reprojected history windows) and (2) **per-pixel error** (frame-to-frame temporal residual and per-pixel HDR-FLIP / relative radiance error against reference). Image-wide means wash out localized fireflies, disocclusion ghosting, specular/shadow boiling, and reprojection failures affecting 0.1–5% of pixels; screen-space P99/P99.9 percentiles catch them immediately.

### 2.3 Rendering benchmark controls & manifest additions
Extending [performance.md 3.2–3.4](performance.md#32-controlled-execution-protocol):
- **Disable Vulkan validation layers and `GPU_ASSERT` buffers during timed runs**; verify both in dedicated correctness passes.
- **Multi-seed stochastic evaluation:** Evaluate Monte Carlo and hybrid estimators across multiple fixed RNG seeds and report both **equal-sample** and **equal-time** convergence curves.
- **Rendering manifest fields:** Record GPU model, driver version, `slangc`/CUDA/TensorRT versions, content hashes of compiled SPIR-V shaders, scene/model files, neural weights + precision mode, full serialized `AppConfig`, resolution, camera track, and NVML clock/temperature summary. Emit interactive HTML reports pairing timings, Pareto plots, rendered outputs, and FLIP / pixel-outlier heatmaps.

---

## 3. GPU & Vulkan Profiling Workflow & Signatures

Apply the 3-stage top-down protocol ([performance.md 4.1](performance.md#41-strict-three-stage-localization-protocol)) with the GPU tool stack:
- **Stage 1 (Macro Timeline):** Tracy GPU zones, NVIDIA Nsight Systems (CPU + Vulkan + CUDA timeline), Vulkan timestamp queries, `PresentMon` → classify CPU-bound vs. GPU-bound vs. sync/bubble-bound vs. present/driver-bound.
- **Stage 2 (Meso Pass):** NVIDIA Nsight Graphics (Frame Timeline, GPU Speed-of-Light SOL%, barriers, RT stats), RenderDoc (resource states, descriptors, bindings) → isolate the top 1–2 expensive passes.
- **Stage 3 (Micro Kernel / Shader & ISA):** Nsight Graphics Shader Profiler & Nsight Compute (Roofline, SM vs. L1/L2/DRAM SOL%, Executed/Issued warp IPC, warp stall reasons, VGPR/LDS occupancy limiters, local-memory spills, ray divergence, Tensor Core pipe %), plus Tier 4 ISA/pipe inspection via NVIDIA `nvdisasm` (FMA/LSU/SFU/HMMA/Uniform instruction mix) or AMD **RGA** / **RGP SQTT** (VALU/SALU/VMEM/LDS, register liveness, and cycle-by-cycle wave timelines) on proven compute-bound hot shaders ([rendering-performance-model.md 1](rendering-performance-model.md#1-gpu-machine-parameters--hardware-specializations)).

**GPU profiling rules:**
- **Check Compute SOL% vs. Memory SOL% first:** When *both* are low (< 50%), the pass is latency-, occupancy-, barrier-, or divergence-bound—inspect **warp stall reasons** (long scoreboard, barrier, wait, math pipe throttle) before changing arithmetic or bandwidth.
- **Verify Tensor Core utilization directly:** Never assume TensorRT or Cooperative Matrix shaders execute on Tensor Cores; confirm active Tensor / HMMA pipe utilization in Nsight Compute or Nsight Graphics.

### 3.1 GPU & rendering diagnostic signatures

| Observed Symptom | Confirming Signal / Tool | Likely Root Cause | Primary Fix Direction |
| --- | --- | --- | --- |
| GPU idle gaps between passes or frames | Nsight Systems / Tracy timeline gaps | CPU submission starvation, mid-frame fence/readback, over-strict barriers | Batch/async submissions, remove host waits, relax barriers ([techniques 7](performance-techniques.md#7-asynchronous-work-pipelining--cross-queue-concurrency)) |
| High CPU time inside Vulkan calls | Tracy / flamegraph inside `ash` / driver | Descriptor set churn, unbatched draws/pipeline switches, uncached PSOs | Bindless/BDA/Descriptor Buffer, indirect dispatch, `VkPipelineCache` ([techniques 8](performance-techniques.md#8-gpu--neural-micro-optimization-techniques-vulkan--slang--cuda)) |
| High DRAM/L2 SOL%, low Compute SOL% | Nsight Graphics / Compute Roofline | Memory-bandwidth bound pass | Compress payloads/G-buffers (FP16, octahedral), fuse passes, LDS tiling ([techniques 1](performance-techniques.md#1-precomputation-luts--compression), [8](performance-techniques.md#8-gpu--neural-micro-optimization-techniques-vulkan--slang--cuda)) |
| High Compute SOL%, low DRAM/L2 SOL% | Nsight Graphics / Compute Roofline | ALU / SFU / math-pipe bound shader | Algorithmic simplification, LUTs, bitwise ops, lower precision, Tensor/RT offload ([techniques 1](performance-techniques.md#1-precomputation-luts--compression), [8](performance-techniques.md#8-gpu--neural-micro-optimization-techniques-vulkan--slang--cuda), [9](performance-techniques.md#9-bitwise-representations-swar--hardware-bit-intrinsics)) |
| Low occupancy, high Long Scoreboard / spills | Nsight shader stats (VGPRs/thread, `Local Memory > 0`) | Oversized ray payload, dynamically indexed local arrays, monolithic megakernel | Shrink payload, split into wavefront passes, short-stack/restart trail ([techniques 4](performance-techniques.md#4-ray-tracing-traversal--coherence-techniques), [data-structures 4.1](data-structures.md#41-stacks--recursion-elimination)) |
| High RT time, low active-lane efficiency | Nsight Graphics RT divergence & traversal stats | Incoherent secondary rays, expensive `any-hit`, degraded refit BVH | SER (`HitObject`), wavefront sort/compact, `OPAQUE`/OMM flags, rebuild BVH ([techniques 4](performance-techniques.md#4-ray-tracing-traversal--coherence-techniques)) |
| High P99/P99.9 frame hitches | PresentMon / Tracy frame histogram | Runtime shader compile, dynamic GPU allocs, TLAS rebuild spike | `VkPipelineCache`, pre-allocated GPU arenas/rings, async BLAS/TLAS builds ([data-structures 2](data-structures.md#2-cyclic--ring-buffers), [3](data-structures.md#3-arenas-slot-maps--allocators)) |
| Neural pass slower than isolated `trtexec` | Nsight Systems Vulkan + CUDA timeline | Cross-API sync stalls, CPU waits, NCHW↔NHWC transpose copies | Shared timeline semaphores, CUDA Graphs, native NHWC shader writes ([architecture-backlog.md 10](architecture-backlog.md#10-neural-rendering--vulkancuda-interop)) |

---

## 4. GPU, Vulkan, RT, Voxel & Neural Implementation Rules

- **Zero per-frame GPU memory allocations:** Back dynamic uploads and transient targets with persistent pooled GPU slabs (TLSF/`OffsetAllocator`), transient heap aliasing, and frame-in-flight staging/uniform rings ([data-structures.md 2](data-structures.md#2-cyclic--ring-buffers), [3](data-structures.md#3-arenas-slot-maps--allocators)).
- **Minimize barriers and API overhead:** Batch barriers with `vkCmdPipelineBarrier2`, avoid `ALL_COMMANDS` / `MEMORY_READ|WRITE` catch-all masks, prefer BDA + Descriptor Buffer/bindless over per-object descriptor sets, and drive variable-count passes via `vkCmdDispatchIndirect`.
- **Keep ray payloads lean and spill-free:** Pack payloads (`f16`, octahedral normals, compact IDs), avoid runtime-indexed local shader arrays that spill to VRAM-backed local memory, mark opaque geometry `OPAQUE` (or use OMM), and prefer inline `VK_KHR_ray_query` or wavefront compute stages when deep multi-bounce state balloons megakernel registers.
- **Exploit subgroup and LDS hierarchy:** Use subgroup/wave intrinsics (`subgroupAdd`, `subgroupBallot`, `subgroupShuffle`) to aggregate reductions and atomic updates once per subgroup instead of per thread; pad 2D shared-memory strides by `+1` to eliminate 32-way bank conflicts ([performance-techniques.md 8](performance-techniques.md#8-gpu--neural-micro-optimization-techniques-vulkan--slang--cuda)).
- **Decouple voxel/SDF traversal from shading attributes:** Keep occupancy bitmasks/64-trees compact and separate from heavy material/radiance attributes fetched once on hit ([performance-techniques.md 5](performance-techniques.md#5-sdf-stepping-voxel-traversal--hybrid-voxelization)).
- **Rendering precision budgeting:**
  - *Promote to `f64` / compensated math* where cancellation breaks geometry or energy: world-space triangle edges far from origin ([code-style-examples.md 2.4](code-style-examples.md#24-comments-on-contracts-and-deviations)), large summed-area tables (SAT), and long radiance/PDF accumulations.
  - *Compress to `f16` / `bf16` / `int8` / quantized formats* where bandwidth dominates: ray payloads, G-buffer normals (octahedral), albedo/roughness, compressed BVH bounds, temporal reservoirs, and neural weights/activations.
  - Verify every precision reduction with differential checks plus mean and **screen-space P99** HDR-FLIP/temporal-variance tolerances.
