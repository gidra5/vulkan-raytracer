# Performance Techniques Catalog

Dedicated reference catalog of high-performance algorithmic, execution, memory-layout, concurrency, GPU/neural, bitwise, virtualization, and caching techniques. Consult this catalog after modeling or profiling identifies a concrete bottleneck ([performance.md 1.1](performance.md#11-measure-first-hypothesis-driven-optimization-loop)). For data structure selection (containers, heaps, BSTs/B-trees, sparse tables, Fenwick/segment trees, binary lifting, tries/suffix arrays, spatial trees, Union-Find, ropes, CRDTs, sketches), see [Data Structures Catalog](data-structures.md).

Prerequisites: [Performance Engineering Guidelines](performance.md), [Rendering & GPU Performance Guidelines](rendering-performance.md), [Performance Analysis Model](performance-model.md) (Roofline, latency hiding, AMAT, and residual diagnosis), [Architecture & System Design Guidelines](architecture.md), [Rendering Architecture Decisions](rendering-architecture.md), and [Code Style & Structural Guidelines](code-style.md) ([1.2 KISS](code-style.md#12-kiss-and-least-accidental-complexity), [1.4 Native-first](code-style.md#14-native-first-and-minimal-dependencies), [4.2 Two-tier discipline](code-style.md#42-two-tier-discipline-systemhot-path-vs-domainapp-code)).

---

## Quick Index by Workload

| If Your Bottleneck or Problem Is... | Consult Section |
| --- | --- |
| Expensive repeated math, quantization, mesh optimization, or memoization | [1. Precomputation, LUTs & Compression](#1-precomputation-luts--compression) |
| GPU/CPU parallel scans, sorting, stream compaction, or partial list updates | [2. Parallel Reductions, Scans, Sorting & List Updates](#2-parallel-reductions-scans-sorting--list-updates) |
| CPU cache misses, SIMD vectorization, false sharing, or branch mispredictions | [3. Memory Layouts, SIMD & Branchless Execution](#3-memory-layouts-simd--branchless-execution) |
| BVH maintenance, ray divergence, wavefront compaction, or visibility invalidation | [4. Ray-Tracing Traversal & Coherence Techniques](#4-ray-tracing-traversal--coherence-techniques) |
| SDF stepping speed, voxel DDA/cone tracing, or dynamic GPU voxelization | [5. SDF Stepping, Voxel Traversal & Hybrid Voxelization](#5-sdf-stepping-voxel-traversal--hybrid-voxelization) |
| CPU thread pools, read-mostly snapshots, lock contention, or Rust atomics | [6. Synchronous Threading & Low-Contention Synchronization](#6-synchronous-threading--low-contention-synchronization) |
| Frame pipelining, async compute/transfer, hot-reload, or Vulkan–CUDA streams | [7. Asynchronous Work, Pipelining & Cross-Queue Concurrency](#7-asynchronous-work-pipelining--cross-queue-concurrency) |
| GPU coalescing, subgroups, LDS bank conflicts, occupancy, bindless, or Tensor Cores | [8. GPU & Neural Micro-Optimization Techniques (Vulkan / Slang / CUDA)](#8-gpu--neural-micro-optimization-techniques-vulkan--slang--cuda) |
| Replacing slow integer/float math, loops, or branches with bitwise/SWAR ops | [9. Bitwise Representations, SWAR & Hardware Bit Intrinsics](#9-bitwise-representations-swar--hardware-bit-intrinsics) |
| Decoupling huge logical assets/worlds/arenas from bounded physical VRAM or RAM | [10. Virtualization & Demand-Paged Systems (GPU & CPU)](#10-virtualization--demand-paged-systems-gpu--cpu) |
| Cache hits/misses (4 C's), dirty/write policies, invalidation, or eviction policies | [11. Cache Theory: Hits/Misses, Coherency, Mutations & Eviction](#11-cache-theory-hitsmisses-coherency-mutations--eviction) |

---

## 1. Precomputation, LUTs & Compression

Trading small, cache-resident reads or offline precomputation for expensive inner-loop ALU, transcendental math, or VRAM bandwidth.

| Technique | Lookup / Cost | Footprint | Best For | Avoid When |
| --- | --- | --- | --- | --- |
| **Static `const` / Texture LUT** | $O(1)$ (hardware bilinear/trilinear on GPU) | Bytes–few MiB | Low-dimensional smooth integrals (1D–3D): BRDF split-sum/energy compensation, LTC area-light tables, transmittance, shutter/aperture kernels, blue noise/FAST/Sobol | High-dimensional ($D \ge 4$) tables that miss L1/L2—on GPUs, 20–40 ALU ops often beat one uncached DRAM read (~300–500 cycles) |
| **Quantization & Bit-Packing** | Few ALU ops per decode | 2×–4× smaller | Normals (octahedral 32-bit), quaternions (smallest-three 32–48-bit), HDR color (`R11G11B10F`/`RGB9E5`/`FP16`), quantized BVH child AABBs | Values requiring full FP32/FP64 range or subject to catastrophic cancellation |
| **Geometry Preprocessing (`meshopt`)** | Offline / asset-load pass | Smaller indices/vertices | Post-transform vertex-cache optimization, overdraw reduction, vertex-fetch reordering, meshlet/LOD generation | Procedural single-frame geometry where build cost exceeds draw savings |
| **Spatial / Temporal Memoization** | $O(1)$ amortized lookup | Bounded screen / hash pool | ReSTIR reservoirs, world-space radiance caches, `VkPipelineCache`, content-hashed SPIR-V cache | High-churn non-stationary data failing cache breakeven $h^*$ ([performance-model.md 4.1](performance-model.md#41-hierarchical-memory-bandwidth-floor-cache-aware-roofline-ecm--amat)) |

- **Benchmark LUT vs. analytic fit:** Always compare a LUT against minimax/Chebyshev polynomial approximations—if the LUT spills out of L1/texture cache, the analytic fit wins cleanly. For discrete probability sampling tables (Vose's Alias Table vs. Fenwick vs. Light BVH vs. ReSTIR), see [data-structures.md 6.3](data-structures.md#63-discrete-probability--many-light-sampling-structures).

---

## 2. Parallel Reductions, Scans, Sorting & List Updates

| Technique | Complexity / Traffic | Mechanism & Key Detail | Best For |
| --- | --- | --- | --- |
| **GPU Subgroup + LDS Reduction** | $O(\log N)$ parallel | Reduce inside registers (`subgroupAdd` / `WaveActiveSum`), write 1 value per subgroup to LDS, then reduce once across subgroups | Frame luminance, MSE/RMSE error sums, AABB bounds |
| **GPU Single-Pass Decoupled Look-Back Scan** | Single-pass (**$\sim 2N$ DRAM ops**, vs. $3N$ Blelloch) | Each workgroup computes local scan, publishes `AGGREGATE` to a global partition table, and looks back to the nearest `INCLUSIVE_PREFIX` predecessor (Merrill & Garland). Requires device-scope coherent atomics; keep 2-pass fallback if target GPU lacks independent workgroup forward progress | Stream compaction, GPU prefix sums, OneSweep radix sort |
| **Stream Compaction** | $O(N)$ parallel | Evaluate predicate → exclusive prefix scan → parallel scatter to dense output indices | Removing dead rays in wavefront path tracing, GPU frustum/occlusion culling |
| **Radix Sort (CPU LSD / GPU OneSweep)** | $O(k N)$ ($k = 4$ passes for 32-bit) | **OneSweep** (Adinets & Merrill) computes all digit histograms up front then fuses per-digit scatter with decoupled look-back (~2–2.5× DRAM traffic/pass). Map IEEE-754 `f32` to sortable `u32` via sign-bit flip (Sec. 9.2) | Morton code sorting (LBVH/PLOC++), ray material/direction sorting, particle/transparency sorting |
| **Frame-Coherent Adaptive Sorting** | $O(N)$ nearly sorted | Insertion sort or Rust std `driftsort` exploits temporal order coherence across consecutive frames | Physics SAP broadphase axes, depth-sorted transparents |
| **Dirty Bitset + Coalesced Scatter Upload** | $O(K)$ ($K$ = dirty items) | Track mutated slots in a flat bitset ([data-structures.md 1](data-structures.md#1-linear-containers-dynamic-lists--bitsets)); upload compact `(dst_idx, payload)` staging buffer + tiny scatter compute pass when $K \ll N$; fall back to full buffer copy once $K > \sim 25\%$ | Dynamic instance transforms, materials, lights on GPU |
| **Amortized Refit vs. Scheduled Rebuild** | $O(N)$ cheap refit + rare rebuild | Track a cheap degradation metric (SAH surface-area bloat or dirty fraction) and rebuild only above threshold | Dynamic BLASs, Light BVHs, sorted spatial indexes |

---

## 3. Memory Layouts, SIMD & Branchless Execution

| Pattern | Memory / Execution Shape | Best For | Avoid When |
| --- | --- | --- | --- |
| **AoS (Array of Structs)** | `[xyz, xyz, ...]` | Random single-entity access touching all fields together | Streaming kernels reading 1–2 fields or SIMD lanes |
| **SoA (Structure of Arrays)** | `[xxx...], [yyy...], [zzz...]` | SIMD auto-vectorization, GPU coalescing, passes reading a subset of fields | Random single-entity lookups across many fields ($F$ cache misses) |
| **AoSoA (Tiled SoA)** | `[xxxx yyyy zzzz], ...` (tile = SIMD/warp width 4/8/16/32) | Combines SIMD-aligned loads with localized cache lines per tile (BVH4/8, ray packets, physics batches) | Variable-length elements or tiny cold lists |
| **Hot / Cold Field Splitting** | Separate `HotData` and `ColdMetadata` arrays (shared index) | Keep debug names, paths, and rare flags out of hot inner-loop cache lines | Small structs already fitting in one cache line |
| **Cache-Line Padding (`#[repr(align(64))]`)** | Isolate independently mutated per-thread slots | Eliminating false sharing on atomics, worker counters, SPSC `head`/`tail` | Large read-only or single-thread arrays |
| **Branchless / Predicated Math** | Replace unpredictable `if` with `min`/`max`, `select`, or bit masks (Sec. 9) | Unpredictable inner loops (BVH slab tests, clamping, SIMD lanes) | Highly predictable branches (rare early-exit/error guards)—branch predictors make them nearly free |
| **Software Prefetching** | Prefetch irregular target address 4–16 iterations ahead | Pointer/index jumps (hash chains, tree/BVH probes) verified via `perf` LLC miss counters | Linear scans (hardware stride prefetchers already win) |

---

## 4. Ray-Tracing Traversal & Coherence Techniques

See [data-structures.md 8](data-structures.md#8-spatial-trees-volumetric-grids--visibility-indexes) for BVH, octree, 64-tree, and Inverse BVH structures.

- **TLAS vs. BLAS maintenance rules:**
  - Always **compact static BLAS** (`VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR` + compacted size query)—typically saves 30–50% VRAM and improves L2 cache hit rate.
  - **Rebuild TLAS every frame** when instances move rather than refitting; TLAS builds are fast and prevent SAH tree collapse.
  - **Refit BLAS** (`PREFER_FAST_BUILD` + `ALLOW_UPDATE`) only for mild deformations/skinning, and schedule periodic async-compute rebuilds as AABBs stretch.
- **`VK_KHR_ray_query` vs. Ray Tracing Pipelines:**
  - Inline `RayQuery` inside compute shaders avoids Shader Binding Table (SBT) management, keeps registers explicit, and composes cleanly with **wavefront path tracing** and hybrid passes.
  - RT pipelines unlock hardware **Shader Execution Reordering (`VK_EXT_ray_tracing_invocation_reorder`)** via `HitObject` (`trace` → `reorderThreadEXT` by material/hit hint → `shade`), typically yielding **20–50%+ speedups** on divergent secondary shading.
- **Wavefront Path Tracing + Compaction:** Split multi-bounce (3+ bounce) heterogeneous path tracing into discrete compute stages (Generate → Trace → Compact/Sort → Shade → Spawn) using indirect dispatches (`vkCmdDispatchIndirect`) and Morton-hashed ray sorting (position + direction + material ID) when hardware SER is unavailable. For simple 1-bounce shadow/AO rays, inline `RayQuery` beats wavefront by avoiding extra ray-queue DRAM round-trips.
- **Aggressive traversal pruning:**
  - Set `RAY_FLAG_TERMINATE_ON_FIRST_HIT` + `RAY_FLAG_SKIP_CLOSEST_HIT_SHADER` on shadow/visibility rays.
  - Mark opaque geometry `OPAQUE` to bypass `any-hit` shaders; use **Opacity Micromaps (`VK_EXT_opacity_micromap`)** for alpha-cutout foliage/fences to avoid severe `any-hit` stalls.
  - Use **Screen-Space Ray Tracing (SSRT + Hi-Z)** for cheap near-field reflections/GI before falling back to HWRT, SDF, or voxel rays.
- **Inverse visibility invalidation rule:** When using an Inverse BVH or VSM dirty-page index ([data-structures.md 8.2](data-structures.md#82-inverse-bvh--visibility-change-invalidation-indexes)), always query **both** $B_{\text{old}}$ (newly unoccluded) and $B_{\text{new}}$ (newly occluded). Once moving geometry exceeds ~25–40% of the scene, clean per-frame re-evaluation or ReSTIR beats selective invalidation.

---

## 5. SDF Stepping, Voxel Traversal & Hybrid Voxelization

See [data-structures.md 8.1](data-structures.md#81-primary-spatial-acceleration-structures) for brickmaps, clipmaps, 64-trees, SVDAG/HashDAG, and NanoVDB layouts.

### 5.1 SDF stepping & generation techniques
- **Empty-space skipping first:** Never sphere-trace across open air—intersect a coarse BVH, brickmap indirection grid (3D DDA), or clipmap first and run fine SDF stepping only inside populated bounds.
- **Enhanced / Over-Relaxed Sphere Tracing (Keinert et al.):** Step by $\omega \cdot d$ with $\omega \in (1.2, 1.6)$; if the new safe sphere does not overlap the previous sphere ($d_{\text{new}} + d_{\text{prev}} < \text{step}$), fall back to $1.0 \cdot d_{\text{prev}}$. Cuts grazing-angle steps 20–40%.
- **Segment Tracing (Local Lipschitz Bounds):** Bound local Lipschitz constant $\lambda \le 1$ along a ray segment instead of assuming global $L = 1$ to take larger guaranteed steps through low-gradient zones.
- **Cone Tracing / Pixel-Footprint Termination:** Terminate when $|d(p)| \le \epsilon(t)$ with $\epsilon(t)$ growing linearly with distance $t$ proportional to pixel solid angle; refine final hits with 1–2 secant/bisection steps.
- **Brickmap 1-voxel apron:** Pad $8^3$ interior bricks to $9^3$ or $10^3$ with neighbor borders so hardware `LINEAR` trilinear filtering never leaks across brick seams.
- **Fast gradients & generation:** Use **4-tap tetrahedron finite differences** (33% fewer taps than 6-tap central differences) or exact **Slang automatic differentiation (`fwd_diff`/`bwd_diff`)**; generate/update GPU Euclidean SDFs in $O(\log R)$ passes via the **Jump Flooding Algorithm (JFA)**.

### 5.2 Voxel traversal, cone tracing & hybrid voxelization
- **Decouple occupancy from attributes:** Keep traversal inside ultra-dense 1-bit occupancy bricks ($4^3$ = one `u64`) or 64-tree bitmasks so empty-space DDA stays L1/L2-resident; fetch heavy palette/PBR/radiance attributes *only once* on final hit.
- **Distance-accelerated / skip-field DDA:** Store an 8-bit Chebyshev/Euclidean empty-space distance per empty macro-cell so coarse DDA leaps open volumes in single steps.
- **Voxel Cone Tracing (VXGI) with 6-face anisotropic mips:** Filter opacity/radiance into 6 directional faces ($\pm X, \pm Y, \pm Z$) inside a toroidal 3D clipmap so diffuse GI, rough glossy reflections, and AO converge in ~6–12 trilinear mip taps ($O(\log(\text{dist}/d_0))$) without thin-wall light leaking.
- **Conservative GPU voxelization + dirty-region injection:** Rasterize dynamic meshes along their dominant axis (`max(|n.x|, |n.y|, |n.z|)`) with `VK_EXT_conservative_rasterization` (or compute triangle–box overlap) strictly into dirty moving AABBs and newly scrolled toroidal clipmap shells—never re-voxelize static world space each frame.
- **Hybrid integration rule:** Pair crisp near-field raster G-buffer + SSRT + near-field HWRT with **far-field / multi-bounce voxel radiance clipmaps or 64-tree proxies** to cap worst-case secondary ray cost in huge dynamic scenes.

---

## 6. Synchronous Threading & Low-Contention Synchronization

| Pattern / Primitive | Reader Cost | Writer Cost | Safety / Ordering | Best For | Avoid When |
| --- | --- | --- | --- | --- | --- |
| **Fork-Join Data Parallelism (`rayon`)** | — | Work-stealing split | Safe Rust | CPU-bound batch bursts (BVH build, `meshopt`, physics, offline metrics) | Tiny loops (< ~10 µs) where dispatch exceeds work |
| **Dedicated Pinned Worker Pools** | — | Bounded queue dispatch | Safe Rust | Heterogeneous roles (UI, render submit, asset IO, shader compile) | Embarrassingly parallel fine-grained loops (`rayon` balances better) |
| **Double / Triple-Buffered Snapshot Swap** | **Wait-free** (1 atomic load) | Wait-free (write inactive slot, `Release` swap) | Safe Rust; zero tearing | Decoupled UI ↔ Sim ↔ Render state (`Camera`, `AppConfig`, telemetry) | Multi-MB scenes (use delta queues instead of whole-scene copies) |
| **Seqlock (Sequence Lock)** | Optimistic lock-free retry loop | Increment odd → write → increment even | **RUST SOUNDNESS WARNING (see below!)** | Ultra-low-latency read-mostly tiny `Copy` structs (clock calibration) | Non-atomic payloads in Rust (UB under LLVM/Miri!), or write-heavy data |
| **RCU / `ArcSwap` / Epoch Reclamation** | Near-zero lock-free pointer load | Clone-on-write + deferred free | Safe via audited crates / EBR | Read-heavy immutable configs, shader/descriptor tables swapped rarely | High-frequency mutations (clone churn) |
| **Sharded Locks & Thread-Local Reduction** | Zero contention during local work | Single merge at barrier/frame end | Safe Rust | Per-thread counters, profiling stats, allocation caches, AABB/histogram folds | Immediate strict global ordering on every op |

- **Rust Seqlock UB trap:** Under Rust/LLVM's memory model, a non-atomic read racing with a write is **immediate Undefined Behavior (data race)**—even if the reader checks the sequence counter afterward and discards the torn value (Miri flags this). Sound Rust seqlocks must store and load payloads strictly via **atomic elements** (e.g., `[AtomicU64; N]` with `Relaxed` ops between `Acquire`/`Release` fences). Prefer a **triple-buffered atomic slot** for general engine structs.
- **Memory ordering & waits:** Default to `Acquire` / `Release` / `AcqRel`; use `Relaxed` only for independent counters or fenced protocols, and `SeqCst` only when a global total order across distinct atomics is required. Never busy-spin indefinitely on an OS thread—bound `std::hint::spin_loop()` backoff to sub-microsecond waits, then park via OS futex; never hold a mutex across disk I/O, compiles, or GPU waits.

---

## 7. Asynchronous Work, Pipelining & Cross-Queue Concurrency

| Pattern | Mechanism | Latency vs. Throughput | Best For | Pitfall / Guardrail |
| --- | --- | --- | --- | --- |
| **Frames-in-Flight Pipelining** | `N = 2` (default) or `3` per-frame pools/rings synced via timeline semaphores | Overlaps CPU frame $k+1$ with GPU frame $k$; adds $(N-1)$ frames latency | Steady-state rendering | Never exceed $N = 3$; pair with `VK_KHR_present_wait` when pacing latency matters ([architecture-backlog.md 3](architecture-backlog.md#3-presentation-pacing--queue-depth-tuning)) |
| **Vulkan Async Compute Queue** | Independent `COMPUTE` queue synced via `VK_KHR_timeline_semaphore` | Overlaps ALU/RT/compute with raster/depth/transfer (10–25% gain on mixed frames) | Heavy independent passes (> ~1–1.5 ms): BLAS/TLAS builds, denoising, SDF/voxel updates | Tiny passes (< 0.5 ms) or DRAM-saturated overlaps lose to semaphore/interference tax ([performance-model.md 5.3](performance-model.md#53-parallel-scaling-and-multi-queue-overlap-model)) |
| **Vulkan Dedicated Transfer Queue** | DMA-engine `TRANSFER` queue copying from staging rings | Zero impact on graphics/compute SMs during streaming | Texture, mesh, and LOD uploads | Respect `VK_SHARING_MODE_CONCURRENT` or explicit queue-family ownership barriers |
| **Async GPU Readback Ring** | Copy timestamps / `GPU_ASSERT` / exposure / captures to `HOST_CACHED` ring; read frame $k - N$ | **Zero mid-frame GPU stalls** (no `vkDeviceWaitIdle` / sync fence wait) | Telemetry, auto-exposure, picking, headless capture | Account for $N$-frame readback lag in consumers |
| **Non-Blocking Asset & Shader Workers** | Background OS thread pool + atomic progress + frame-boundary swap | Interactive 60+ Hz UI during heavy loads/recompiles | glTF/EXR loading, `meshopt`, `slangc` hot-reload, PSO builds | Preserve last-known-good pipeline on compile error; support load cancellation |
| **Vulkan–CUDA Interop + CUDA Graphs** | `VK_KHR_external_memory` + `VK_KHR_external_semaphore` (timeline) + TensorRT `enqueueV3` in CUDA Graph | Zero host copies, zero CPU sync stalls, minimal kernel launch overhead | Heavy neural upscaling/denoising/reconstruction | Verify cross-API wait overhead in Nsight Systems; use inline Vulkan Cooperative Matrices for tiny MLPs ([architecture-backlog.md 10](architecture-backlog.md#10-neural-rendering--vulkancuda-interop)) |
| **OS Thread Pools vs. `async`/Futures** | Blocking pools (`rayon` + IO workers) vs. event-driven `async` executor | Deterministic scheduling, zero async coloring, lean deps | Desktop renderer & compute engine | Do **not** pull a heavy async runtime (e.g., Tokio) unless managing high-concurrency network sockets ([code-style.md 1.4](code-style.md#14-native-first-and-minimal-dependencies)) |

---

## 8. GPU & Neural Micro-Optimization Techniques (Vulkan / Slang / CUDA)

Targeted shader and API techniques verified via Nsight Graphics / Nsight Compute ([rendering-performance.md 3](rendering-performance.md#3-gpu--vulkan-profiling-workflow--signatures)).

| Technique | Target Bottleneck | Concrete Mechanism | Guardrail / Verification |
| --- | --- | --- | --- |
| **Memory Coalescing & 128B Sectors** | DRAM / L2 bandwidth | Lay out SSBOs in SoA (or 16B-aligned `float4` structs) so adjacent lanes in a 32/64-wide subgroup read adjacent addresses within one 128B cache line | Verify L1/L2 sector-per-request efficiency in Nsight |
| **Subgroup / Wave Intrinsics** | Global atomic contention, LDS barriers | Reduce within registers (`subgroupAdd`, `subgroupMin/Max`, `subgroupBallot`, `subgroupShuffle`); elect **one lane (`subgroupElect()`)** to issue one `atomicAdd` per subgroup (32×–64× less contention!) | Ensure control-flow uniformity or use non-uniform ballot masks |
| **Scalarization (`NonUniformResourceIndex` loops)** | Divergent texture/descriptor loads | Loop over unique resource indices per subgroup (`WaveReadLaneFirst` / `subgroupBroadcastFirst`) so matching lanes execute one uniform fetch | Measure divergence first; skip when handles are already uniform |
| **Workgroup Shared Memory (LDS) Tiling & Bank Padding** | Repeated global reads (denoiser filters, matrix tiles, histograms) | Load tile + halo cooperatively into `groupshared`; pad 2D shared row stride by `+1` (e.g., `tile[16][17]`) to eliminate 32-way bank conflicts | Keep LDS per workgroup small enough not to crush SM occupancy |
| **Occupancy vs. Register Pressure (Volkov Balance)** | Low active warps, local-memory spills | Shrink ray payloads (`f16`, octahedral normals, packed IDs); split megakernels into wavefront stages; eliminate dynamically indexed local arrays ([data-structures.md 4.1](data-structures.md#41-stacks--recursion-elimination)) | ~40–66% occupancy with high ILP often beats 100% occupancy ([performance-model.md 4.2](performance-model.md#42-latency-hiding--occupancy-floor-littles-law-hongkim--volkov))—confirm `Local Memory = 0` |
| **Workgroup Sizing** | Tail underutilization & cache locality | Multiples of hardware subgroup size (64, 128, 256); use **2D tiles (`8×8` or `16×8`)** for image/raygen passes (optional Morton tile swizzle) | Avoid tiny (< 32) or needlessly huge (1024) workgroups |
| **Bindless / BDA / Descriptor Buffer + `VkPipelineCache`** | CPU driver overhead & P99 compile hitches | Pass root addresses/indices via push constants (`VK_KHR_buffer_device_address` + `VK_EXT_descriptor_buffer`); persist `VkPipelineCache` to disk | Validate buffer alignment & bounds via `GPU_ASSERT` in verification builds |
| **Tensor Core & Neural Optimization** | Neural latency & interop tax | Align tensor channels to multiples of 8/16 in **NHWC** layout; quantize to **FP16/BF16/INT8** (verified via HDR-FLIP); fuse activations; use **Cooperative Matrices/Vectors** inline for tiny MLPs and **TensorRT + CUDA Graphs** for large networks | Confirm actual Tensor Core pipe activity in Nsight Compute/Graphics |

---

## 9. Bitwise Representations, SWAR & Hardware Bit Intrinsics

Designing data representations so slow divisions, multi-way comparisons, loops, and branches collapse into single-cycle bitwise logic and native CPU/GPU bit instructions.

### 9.1 Arithmetic & comparison replacements

| Replaced Operation | Bitwise Representation / Technique | Mechanism / Idiom (Rust & Slang/SPIR-V) | Typical Win & Use Case |
| --- | --- | --- | --- |
| **Integer `div` / `rem` by $2^k$** | Power-of-two sizing (rings, tiles, hash tables, alignments) | `i & (cap - 1)`, `i >> k`, align-up `(x + a - 1) & !(a - 1)`, align-down `x & !(a - 1)` | Replaces 20–40 cycle `div` with 1-cycle `&`/`>>` |
| **Runtime-constant non-$2^k$ `div` / `rem`** | Strength reduction (**Barrett / Lemire `fastmod`**) | Precompute magic multiplier `m` + shift once; compute quotient/remainder via `u128` multiply-high + shift | Replaces `div` in arbitrary-width grids, hash tables, and tile strides |
| **Two-sided range check (`lo <= x < hi`)** | Unsigned wrap-around subtraction | `x.wrapping_sub(lo) < (hi - lo)` (cast signed `i32` to `u32` after subtracting `lo`) | 1 unsigned compare instead of 2 compares + branch |
| **Multi-value zero / sign / equality checks** | Bitwise OR / XOR coalescing | All zero: `(a \| b \| c) == 0`; any negative: `(a \| b \| c) < 0`; all equal: `((a ^ x) \| (b ^ y)) == 0` | Collapses chained comparisons into 1 branch |
| **Small-domain set loops & membership** | **Bitsets / Bitboards** (64 items per `u64`) | `\|`, `&`, `a & !b`, `(a & b) == a`, `.count_ones()`, iterate set bits via `.trailing_zeros()` + `m &= m - 1` | 64× parallel set ops; $O(\text{popcnt})$ iteration over dirty flags, collision layers, BVH child hitmasks, `4×4×4` voxel occupancy bricks |
| **Radical inverse / bit-order loops** | Hardware bit-reversal | `x.reverse_bits()` (`RBIT` / SPIR-V `bitfieldReverse`) | 1-cycle Van der Corput / Hammersley / Sobol QMC sampling |
| **Multi-step Sobol recomputation** | **Gray-code ordering** (`i ^ (i >> 1)`) | Advance sample state with **one XOR**: `state ^= dir[i.trailing_zeros()]` | $O(1)$ incremental QMC sampling per bounce/pixel |
| **Byte/channel loops without vector setup** | **SWAR** (SIMD Within A Register inside `u64`/`u32`) | Zero-byte check `(w.wrapping_sub(LO) & !w & HI) != 0`; overflow-free packed RGBA8 average `(((a ^ b) >> 1) & 0x7F7F_7F7F) + (a & b)` | 4×–8× sub-word parallelism in scalar GPRs (parsing, packed color blending, tiny histograms) |
| **3D spatial indexing & neighbor decode** | **Morton (Z-order)** interleaving + masked carry | Interleave via magic shifts, LUT, or BMI2 `PDEP`/`PEXT`; increment axis `X` directly via `((m \| !X_MASK).wrapping_add(1) & X_MASK) \| (m & !X_MASK)` | 1D sortable spatial keys (LBVH/PLOC++, spatial hashes, tiled dispatch) with zero-unpack neighbor steps |
| **Warp-wide compaction & election** | **GPU Subgroup Ballot** bitmasks | `subgroupBallot(pred)` + `subgroupBallotExclusiveBitCount` + `subgroupBallotFindLSB` | Pure register bitmask compaction, prefix offsets, and single-lane atomic election with zero LDS/barriers |

### 9.2 IEEE-754 floating-point bit manipulation
Using safe bit-casts (`f32::to_bits` / `f32::from_bits` in Rust; `asuint` / `asfloat` in Slang):
- **Single-mask finite / NaN / Inf check:** `(bits & 0x7F80_0000) != 0x7F80_0000` checks finite in one integer mask + compare (ideal for `GPU_ASSERT` and BVH sanitizers).
- **Sign-bit manipulation:** Same-sign test `((a.to_bits() ^ b.to_bits()) as i32) >= 0`; prefer `.abs()` / `.copysign()` (compilers lower directly to bit 31 ops).
- **Order-preserving float-to-`u32` bijection:** Flip bit 31 for non-negative floats and all 32 bits for negative floats so floats sort monotonically via integer **Radix Sort** and give exact **ULP distance** via `a_ord.abs_diff(b_ord)`.
- **Fast exponent bucket / power-of-two scaling:** Extract biased exponent `(bits >> 23) & 0xFF` (or `x.ilog2()` via `leading_zeros`) for $O(1)$ TLSF size-class indexing, LOD/mip selection, or log histograms; add `(k << 23)` to finite normals to scale by $2^k$.
- **Scale-invariant ray self-intersection offset (Wächter & Binder):** Offset hit points along the geometric normal by adding a small integer ULP delta to `f32::to_bits()` (linear fallback near zero) to avoid shadow/bounce acne across all scene scales.

### 9.3 Hardware intrinsics & modern compiler guardrails
- **Use `std` / SPIR-V bit intrinsics over hand-rolled C tricks:** Rust methods (`.count_ones()`, `.leading_zeros()`, `.trailing_zeros()`, `.ilog2()`, `.is_power_of_two()`, `.next_power_of_two()`, `.reverse_bits()`, `.rotate_left()`) and Slang/SPIR-V intrinsics (`countbits`, `firstbithigh`, `firstbitlow`, `reversebits`, `bitfieldExtract`, `bitfieldInsert`) lower directly to single-cycle hardware instructions.
- **Avoid solved lowers and obsolete hacks:** LLVM/Slang already lower constant divisions, `min`/`max`, `abs`, and simple masks to `CMOV`/magic multiplies; hardware `rsqrt` beats Quake `0x5f3759df`.
- **Microarchitecture & domain-crossing caveats:** BMI2 `PDEP`/`PEXT` are fast (3 cycles) on Intel Haswell+ / AMD Zen 3+ but microcoded (~18 cycles) on AMD Zen 1/2—gate or use magic-shift dilation. Keep FP↔INT bit-casts batched to avoid register-file domain-crossing stalls, and document non-obvious bit invariants ([code-style.md 2.4](code-style.md#24-comments-on-contracts-and-deviations)).

---

## 10. Virtualization & Demand-Paged Systems (GPU & CPU)

Decoupling a **vast logical space** (gigapixel textures, high-res shadow cascades, massive mesh/SDF/voxel worlds, or multi-gigabyte arenas) from a **fixed, bounded physical memory pool** so memory cost scales with *visible/active detail* rather than total scene size.

```text
  Logical / Virtual Space (huge: 64K textures, 16K VSMs, world SDFs/voxels, giant arenas)
          |
          v  translate via Page Table / Indirection Grid
  +-------+---------------------------------------------------+
  | Resident? -> Read/Write Fixed Physical Pool (bounded RAM) |
  | Miss?     -> Fallback to Always-Resident Coarse Level     |
  |              + Record Request in GPU Feedback Buffer      |
  +-----------------------------------------------------------+
          |  async readback / GPU-driven schedule (budget-capped/frame)
          v
  Stream / Bake / Evict (S3-FIFO or Clock residency manager, Sec. 11)
```

### 10.1 GPU & rendering virtualization

| Technique | Virtual Space → Physical Pool | Mechanism | Best For | Pitfall / Guardrail |
| --- | --- | --- | --- | --- |
| **Virtual Texturing (SVT)** | Giant logical mip pyramids → fixed physical tile atlas (`128×128` / 64 KiB pages) | Software indirection page table + physical atlas, or hardware `VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT` + `vkQueueBindSparse` | Large PBR texture libraries & terrain (cuts texture VRAM 4×–20×) | Software SVT needs border gutters (4–8 px) for bilinear/aniso filtering; hardware sparse avoids gutters but adds binding overhead |
| **Virtual Shadow Maps (VSM)** | $16\text{K}^2+$ clipmaps/cascades → shared $128\times 128$ physical depth page pool | Visibility pass marks needed pages; only visible **and dirty** pages render ([data-structures.md 8.2](data-structures.md#82-inverse-bvh--visibility-change-invalidation-indexes)) | Film-sharp shadows at bounded VRAM & per-frame cost | Split static/dynamic casters so dynamic motion does not thrash static pages |
| **Virtual Geometry & Cluster RT (Meshlet DAG / CLAS)** | High-poly meshes → bounded cluster pool + GPU-driven LOD cut | Partition geometry into meshlet/cluster DAGs; stream visible clusters & build **Cluster Acceleration Structures** (`VK_NV_cluster_acceleration_structure`) or LOD proxy BLASs | Millions of triangles exceeding BLAS/VRAM budgets | Crack-free DAG LOD cuts required; keep classic LOD BLAS fallback where CLAS is unsupported |
| **Virtual Volumetric, SDF & Voxel Brickmaps / Clipmaps** | Sparse world 3D grid → fixed physical 3D brick atlas ($4^3$/$8^3$ occupancy + attributes or SDF apron) | Indirection 3D texture/hash/64-tree maps active bricks; GPU feedback streams/voxelizes bricks near camera/rays (Sec. 5) | Global Distance Fields, sparse voxel worlds, VXGI radiance clipmaps, volumes | Always keep a coarse clipmap/analytic fallback when a fine brick is streaming |
| **Virtual Surface / Radiance Caching** | World surfaces → bounded atlas tiles or GPU hash-grid cells | Allocate cache entries strictly on ray-hit surfaces; evict unvisited cells by timestamp | Multi-bounce GI, neural/world-space radiance caches | Hash collisions or rapid camera panning degrade hit rate without fallback tracing |
| **Vulkan Sparse Buffers (`SPARSE_BINDING`)** | Huge contiguous GPU VA range → lazily committed `VkDeviceMemory` pages | Reserve large BDA address span once; commit/decommit 64 KiB pages via `vkQueueBindSparse` without moving data | Growing GPU arenas that must preserve **Buffer Device Addresses (BDA)** | Batch sparse queue binds rather than binding per tiny allocation |

### 10.2 CPU & OS virtual memory virtualization

| Technique | Mechanism | Win & Best For | Pitfall / Guardrail |
| --- | --- | --- | --- |
| **Reserve-Now, Commit-on-Demand Virtual Arena** | Reserve huge contiguous VA span (`mmap(PROT_NONE)` / `VirtualAlloc(MEM_RESERVE)`) and commit physical pages lazily | **Single contiguous `&[T]` slice + pointer stability + zero reallocation copies + zero unused RAM** | Requires 64-bit VA space and OS-page granularity |
| **Virtual-Memory Mirrored Ring Buffer** | Double-map physical pages adjacently in virtual space ([data-structures.md 2](data-structures.md#2-cyclic--ring-buffers)) | Zero-branch contiguous `&[u8]` wrap-around slices | Capacity must be a multiple of OS allocation granularity (4 KiB / 64 KiB) |
| **Memory-Mapped Assets (`mmap`) & CoW** | Map packed binary scene/mesh/weight blobs directly into VA space | Zero double-buffering copy; OS page cache manages eviction & CoW sharing | **Never fault on the render/UI thread** (severe P99 hitches)—prefetch/warm on background I/O workers only |
| **Guard Pages (`PROT_NONE`)** | Place unmapped virtual page after arenas/stacks | Zero-cost hardware trap on buffer overrun in debug/verification builds | Consumes 1 VMA entry per guard |
| **Huge Pages (2 MiB / 1 GiB THP)** | Back massive multi-hundred-MB CPU tables (BVHs, hash grids, suffix arrays) with huge pages | Slashes **dTLB misses** on random spatial/hash traversals | Verify via `perf stat -e dTLB-load-misses`; avoid waste on small allocations |

### 10.3 Virtualization guardrails & anti-thrashing rules
- **Never stall on a residency miss:** Always keep a tiny, always-resident **coarse fallback** (lowest mips, coarsest clipmap cascade, proxy LOD) so misses degrade smoothly for 1–2 frames.
- **Throttle and deduplicate GPU feedback:** Subsample or subgroup-deduplicate (`subgroupBallot`) feedback requests into a bounded ring/bitset, and cap per-frame uploads/bakes to a strict millisecond budget.
- **Size physical pools with headroom:** Keep physical capacity $\ge 1.3\times\text{–}1.5\times$ the visible working set and manage residency with **S3-FIFO or Clock + hysteresis aging** (Sec. 11.4).

---

## 11. Cache Theory: Hits/Misses, Coherency, Mutations & Eviction

Unified principles governing both **hardware caches** (CPU L1/L2/LLC/TLB, GPU L1/L2/texture cache) and **software/rendering caches** (VSM shadow pages, virtual textures, SDF/voxel bricks, radiance caches, cached rays, shader/pipeline caches, asset caches). For AMAT and software-cache breakeven math ($h > h^*$), see [performance-model.md 4.1](performance-model.md#41-hierarchical-memory-bandwidth-floor-cache-aware-roofline-ecm--amat).

### 11.1 Miss taxonomy (the 4 C's) & locality

| Miss Class | Root Cause | Hardware Example | Rendering / Software Cache Example | Primary Remedies |
| --- | --- | --- | --- | --- |
| **Compulsory (Cold)** | First-ever access to an uncached entry | First loop pass over an array | First shader compile, first visit to a region's VSM pages / bricks | Prefetching, larger transfer granularity (bricks/tiles), persistent disk cache (`VkPipelineCache`), warmup |
| **Capacity** | Active working set $W$ exceeds cache size $C$ | Struct array overflows L2/LLC | Visible virtual tiles or bricks exceed physical VRAM pool | Compress/quantize (FP16, SoA, hot/cold split), tile/block loops into L1/LDS, **Morton/cache-oblivious layout**, size pool $\ge 1.3\times W$ |
| **Conflict (Collision)** | Limited associativity or hash/stride aliasing | Power-of-two array stride hitting the same L1 set | GPU spatial-hash bucket collisions or LDS 32-way bank conflicts | Pad strides (`tile[16][17]`), better hash mixing, higher load headroom / open addressing |
| **Coherence (Invalidation)** | Another core/producer mutated shared backing state | MESI invalidation / **false sharing** on a 64B line | Moving object dirties cached VSM shadow pages or cached rays | 64B padding (`#[repr(align(64))]`), static/dynamic splitting, fine-grained invalidation |

- **Cache-oblivious vs. cache-aware blocking:** Fixed tiling (e.g., $16\times16$ LDS tiles) optimizes one explicit tier; **cache-oblivious layouts** (Morton Z-order / recursive block subdivision) exploit spatial and temporal locality across *all* cache tiers simultaneously without per-machine tuning.

### 11.2 Dirty state, write policies & hardware coherency

| Policy / Dimension | Behavior | Trade-off & Best For |
| --- | --- | --- |
| **Write-Through** | Every mutation updates cache **and** backing store immediately | Always clean (zero eviction flush cost, simpler concurrency), higher write bandwidth; good for small rare-write metadata |
| **Write-Back (Dirty Flag)** | Mutation updates cache and sets a **dirty bit**; backing store updates only on eviction, flush, or frame barrier | Coalesces repeated writes into one transfer (huge win for GPU scatter uploads, dirty bricks, CPU caches); requires explicit flush before eviction or cross-domain read |
| **Write-Allocate vs. Write-No-Allocate (Streaming)** | Allocate loads the line on write miss; non-temporal / streaming stores bypass cache | Bypass cache on write-only outputs (full-frame readbacks, bulk staging copies, render target clears) to avoid **cache pollution** |
| **CPU MESI vs. GPU Non-Coherent L1** | CPU cores keep L1 coherent in hardware (at RFO ping-pong cost); **GPU SM/CU L1 caches are typically NOT mutually coherent** | On CPU, isolate per-thread writes to separate 64B lines; on GPU, never rely on another SM seeing L1 writes without `VkMemoryBarrier2` scopes or `coherent`/device-scope atomics via L2 |

### 11.3 Mutations, queries & cache invalidation strategies

Match invalidation strategy to the **read-to-write ratio ($R/W$)** and staleness tolerance (preserving [code-style.md 1.3](code-style.md#13-single-source-of-truth) behind owning mutators):

| Strategy | Mutation Cost | Query Cost | Best For | Pitfall / Guardrail |
| --- | --- | --- | --- | --- |
| **Pull / Lazy Validation (Dirty Flag / Epoch / Version)** | $O(1)$ increment `source_epoch` or set dirty bit | $O(1)$ check `entry.epoch == source_epoch`; recompute on mismatch | **Write-heavy / read-sparse** derived state (scene transforms, AABBs, lazy shader reflection)—zero wasted work on unread mutations | First reader pays recompute latency spike unless pre-warmed |
| **Push / Eager Invalidation (Dirty Bitset / Inverse Index)** | $O(\text{affected})$ via dirty bitset, dependency DAG, or **Inverse BVH** ([data-structures.md 8.2](data-structures.md#82-inverse-bvh--visibility-change-invalidation-indexes)) | **$O(1)$ zero-check read** (or residency bit check) | **Read-heavy / write-sparse** data (VSM shadow pages, irradiance probes, cached rays, GPU scatter uploads) | Over-invalidation thrashes hit rate when too many objects move (split static/dynamic) |
| **Content-Addressed / Immutable Keys** | None (new input produces a new hash key) | Hash lookup | Pure transforms (`(shader_src_hash, flags) → SPIR-V`, asset cook cache)—**eliminates invalidation bugs completely** | Relies on eviction policy to reclaim unreachable old hashes |
| **Bounded Staleness / Temporal Decay (TTL / EMA)** | $O(1)$ frame stamp or blend | $O(1)$ | Stochastic lighting caches (ReSTIR reservoirs, world-space radiance hash grids, auto-exposure) | Accepts controlled lag/bias; hard-invalidate on camera cuts or teleports |

### 11.4 Admission, retention & eviction policies

| Policy | Hit Cost | Scan Resistance | Contention | Best For | Avoid When |
| --- | --- | --- | --- | --- | --- |
| **Bélády's MIN (OPT)** | Offline oracle (evict farthest future use) | Optimal | N/A | **Analytical ceiling** in offline trace simulations to measure how close a real policy is to optimal | Online runtime (requires future knowledge) |
| **FIFO** | Zero hit metadata writes | Poor (Belady's anomaly) | Minimal | Simple queues & building block inside S3-FIFO | Standalone hot-working-set cache |
| **Intrusive Index-Based LRU** | Relink `prev/next: u32` in flat array | **Poor** (1 sequential scan > $C$ evicts entire hot set!) | High on multi-core (every read mutates head!) | Single-threaded recency-dominated small pools | Concurrent access or streaming/panning scans |
| **Clock (Second-Chance)** | Set 1-bit ref flag (lock-free atomic/bit) | Fair | Very low | Fixed GPU physical page pools (VSM pages, SDF/voxel bricks, virtual textures) | Heavy frequency skew needing admission filtering |
| **Aging LFU** | Increment counter + periodic halving/decay | Good | Medium | Frequency-skewed workloads once aging prevents stale-heavy-hitter pollution | Rapidly shifting working sets without fast decay |
| **S3-FIFO** | 3 static FIFOs (Small, Main, Ghost) + 2-bit freq (no relinking on hit!) | **High** (filters one-hit wonders fast) | **Very low** (scales across cores) | Default concurrent asset/texture/VSM-page/brick residency caches under mixed hot + scan traffic | Tiny single-threaded pure-recency caches |
| **W-TinyLFU** | Tiny Count-Min Sketch **admission filter** + window/main segments | **Very high** | Medium | High-miss-cost read-heavy caches (disk texture decode, shader/pipeline caches) | Unsharded high-contention writes (S3-FIFO scales cleaner) |
| **Cost-Aware (GDSF) + Pinning + Hysteresis** | Rank by $\text{freq} \cdot \text{miss\_cost} / \text{size}$ + frame-grace pin | High | Low–Medium | Heterogeneous VRAM/asset caches (keep small slow-to-build PSOs/tiles; pin in-flight GPU pages until timeline completes; keep off-frustum tiles $K$ grace frames against camera jitter) | Uniform-cost uniform-size fixed slots (Clock/S3-FIFO suffices) |

### 11.5 Common cache pathologies & guardrails
- **Flat slot-indexed GPU pools:** Never build an LRU out of heap-allocated pointer nodes (`LinkedList` + `HashMap`). Store residency metadata in a flat array indexed by physical slot ID `u32` (Clock bits, S3-FIFO queues, or intrusive `prev/next: u32` indices) so pool management stays L1-resident and zero-allocation.
- **Thrashing ($W > C$):** Once working set exceeds capacity, hit rate collapses toward 0% and cache overhead makes execution *slower* than uncached. Enforce pool headroom ($\ge 1.3\times\text{–}1.5\times W$), admission filtering (S3-FIFO/W-TinyLFU), or coarse fallback.
- **Cache stampede (thundering herd):** When a cold/invalidated key triggers $N$ simultaneous misses (e.g., parallel workers requesting the same shader or texture), coalesce duplicate in-flight builds via a **single-flight** map so the work executes once.
- **Negative caching:** Cache confirmed misses (or gate with a Bloom/Xor filter, [data-structures.md 11](data-structures.md#11-probabilistic-filters--streaming-sketches)) when probing absent optional assets, sparse bricks, or disk paths repeatedly.
