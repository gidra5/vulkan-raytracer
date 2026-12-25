# Performance Techniques & Data Structures Catalog

Dedicated reference catalog of high-performance algorithms, data structures, concurrency primitives, and GPU/CPU patterns. Consult this catalog after modeling or profiling identifies a concrete bottleneck ([performance.md 1.1](performance.md#11-measure-first-hypothesis-driven-optimization-loop)).

Prerequisites: [Performance Engineering Guidelines](performance.md), [Performance Analysis Model](performance-model.md) (Roofline, latency hiding, and residual diagnosis), [Architecture & System Design Guidelines](architecture.md), and [Code Style & Structural Guidelines](code-style.md) ([1.2 KISS](code-style.md#12-kiss-and-least-accidental-complexity), [1.4 Native-first](code-style.md#14-native-first-and-minimal-dependencies), [4.2 Two-tier discipline](code-style.md#42-two-tier-discipline-systemhot-path-vs-domainapp-code)).

---

## Quick Index by Workload

| If Your Bottleneck or Operation Is... | Consult Section |
| --- | --- |
| Expensive repeated math, discrete sampling, or VRAM/bandwidth pressure | [1. Precomputed LUTs, Compression & Caching](#1-precomputed-lookup-tables-luts-compression--caching) |
| Range sums, prefix scans, CDF sampling, min/max, or parallel reductions | [2. Sums, Prefix Scans & Range Aggregations](#2-sums-prefix-scans--range-aggregations) |
| Ray-scene intersection, BVH build/traversal, shadow rays, or ray divergence | [3. Ray Queries & Spatial Acceleration Structures](#3-ray-queries--spatial-acceleration-structures) |
| Signed Distance Field stepping, empty-space skipping, or volumetric grids | [4. Signed Distance Field (SDF) Evaluation & Acceleration](#4-signed-distance-field-sdf-evaluation--acceleration) |
| Frequent deletions, batch/delta GPU uploads, sorting, or stream compaction | [5. Fast Updates, Mutations & Ordering on Lists](#5-fast-updates-mutations--ordering-on-lists) |
| Cache misses, SIMD vectorization, resizable arrays, or dense/bitmask sets | [6. Memory Layouts, SIMD & Dynamic Lists](#6-memory-layouts-simd--dynamic-lists) |
| Per-frame allocations, fragmentation, handle safety, or GPU transient heaps | [7. Arenas & Custom Allocators (CPU & GPU)](#7-arenas--custom-allocators-cpu--gpu) |
| Fixed-memory streaming history, staging uploads, or wrap-around buffers | [8. Cyclic / Ring Buffers](#8-cyclic--ring-buffers) |
| Key-value lookups, spatial grids, static sets, or ordered/prefix queries | [9. Maps & Associative Lookups](#9-maps--associative-lookups) |
| Deep recursion overhead or GPU BVH traversal VGPR register spills | [10. Stacks & Recursion Elimination](#10-stacks--recursion-elimination) |
| Inter-thread messaging, work stealing, priority scheduling, or deferred frees | [11. Queues, Channels & Schedulers](#11-queues-channels--schedulers) |
| CPU thread pools, read-mostly snapshots, lock contention, or atomics | [12. Synchronous Threading & Low-Contention Synchronization](#12-synchronous-threading--low-contention-synchronization) |
| Frame pipelining, async compute/transfer, hot-reload, or Vulkan–CUDA streams | [13. Asynchronous Work, Pipelining & Cross-Queue Concurrency](#13-asynchronous-work-pipelining--cross-queue-concurrency) |
| Lock-free multi-producer state merging, async UI/network sync, or monoid folds | [14. CRDTs & Conflict-Free Concurrent State Merging](#14-crdts--conflict-free-concurrent-state-merging) |
| GPU coalescing, subgroups, LDS bank conflicts, occupancy, bindless, or ML | [15. GPU & Neural Micro-Optimization Techniques](#15-gpu--neural-micro-optimization-techniques-vulkan--slang--cuda) |
| Replacing expensive integer/float math, loops, or branches with bitwise ops | [16. Bitwise Representations, SWAR & Hardware Bit Intrinsics](#16-bitwise-representations-swar--hardware-bit-intrinsics) |

---

## 1. Precomputed Lookup Tables (LUTs), Compression & Caching

Trading small, cache-resident memory reads or startup precomputation for expensive inner-loop ALU, transcendental math, or VRAM bandwidth.

| Technique | Lookup / Cost | Footprint | Best For | Avoid When |
| --- | --- | --- | --- | --- |
| **Static `const` / Texture LUT** | $O(1)$ (hardware bilinear/trilinear on GPU) | Bytes–few MiB | Low-dimensional smooth integrals (1D–3D): BRDF split-sum/energy compensation, transmittance, shutter curves, blue noise/Sobol | High-dimensional ($D \ge 4$) tables that thrash L1/L2 cache—recomputing ALU is faster than a DRAM miss |
| **Vose's Alias Table** | $O(1)$ sample, $O(N)$ build | $8N$ bytes (`f32` prob + `u32` alias) | Static or rarely-changed discrete PMFs (HDR env maps, fixed area-light sets) | Weights change every frame (use Fenwick/Light BVH/ReSTIR, Sec. 2) |
| **Compact Quantization & Bit-Packing** | Few ALU ops per decode | 2×–4× smaller | Normals (octahedral 32-bit), quaternions (smallest-three 32–48-bit), HDR color (`R11G11B10F`/`RGB9E5`/`FP16`), BVH AABBs | Values requiring full FP32/FP64 range or subject to catastrophic cancellation |
| **Spatial / Temporal Caching** | $O(1)$ amortized lookup | Bounded screen or hash table | ReSTIR reservoirs, world-space radiance hash grids, `VkPipelineCache`, SPIR-V content cache | Highly non-stationary data where cache miss/invalidation cost exceeds recompute |

**Key implementation details & pitfalls:**
- **Cache-footprint rule (Roofline check):** A LUT only wins if it stays hot in L1/L2 (or GPU texture cache with hardware filtering). On modern GPUs, 20–40 ALU instructions often cost less than a single uncached DRAM read (~300–500 cycles). Always benchmark LUT vs. analytic polynomial/rational approximation (e.g., minimax/Chebyshev).
- **Rendering LUT staples:**
  - *BRDF & Multi-Scattering:* Precompute 2D/3D directional albedo $E(\mu, \alpha)$ and LTC (Linearly Transformed Cosines) tables for analytic area lights and energy compensation.
  - *Sampling:* Precomputed blue-noise / FAST spatiotemporal noise textures and Sobol/Owen-scrambled direction matrices cut perceptual denoising error dramatically without extra rays.
  - *Camera & Post:* Precompute 1D shutter-response CDFs and aperture bokeh/diffraction kernels when config changes, never per ray.
- **Vose's Alias Table:** Build in $O(N)$ using two worklists (`small`, `large`) of probabilities scaled by $N$. Sampling draws one uniform $u \in [0, 1)$, picks bin $i = \lfloor uN \rfloor$, and returns `i` if $\text{frac}(uN) < \text{prob}[i]$ else `alias[i]`. For 2D environment maps, build a 1D marginal alias table over rows plus conditional row tables (or one flattened 2D alias table when memory allows).
- **Geometry preprocessing (`meshopt`):** Run vertex-cache optimization, overdraw optimization, vertex-fetch reordering, and index/vertex quantization offline or at asset load to maximize GPU post-transform cache hit rates and minimize VRAM traffic.

---

## 2. Sums, Prefix Scans & Range Aggregations

Accelerating cumulative sums, range queries, dynamic CDF sampling, stream compaction, and parallel reductions on CPU and GPU.

| Data Structure / Algorithm | Query | Point Update | Range Update | Space | Hardware / Use Profile |
| --- | --- | --- | --- | --- | --- |
| **1D Prefix Sum** | $O(1)$ | $O(N)$ rebuild | $O(N)$ | $O(N)$ | Static arrays, 1D CDFs (binary search $O(\log N)$) |
| **2D Summed-Area Table (SAT)** | $O(1)$ (4 taps) | $O(WH)$ rebuild | — | $O(WH)$ | Variable-radius box filters (DoF, glossy/shadow blurs, env regions) |
| **Sparse Table** | $O(1)$ (idempotent: min/max/gcd) | Static | — | $O(N \log N)$ | Static RMQ; **Disjoint Sparse Table** extends $O(1)$ to any associative op |
| **Fenwick Tree (BIT)** | $O(\log N)$ prefix / $O(\log N)$ CDF walk | $O(\log N)$ | $O(\log N)$ (dual BIT) | $O(N)$ | Compact flat array, tiny constant factor; dynamic 1D weighted sampling |
| **Segment Tree (Iterative)** | $O(\log N)$ any monoid | $O(\log N)$ | $O(\log N)$ w/ lazy | $2N$ (`4N` w/ lazy) | Arbitrary associative ops (min, max, sum, bounding-box merge) |
| **Chunked / Sqrt Blocks** | $O(\sqrt{N})$ | $O(1)$ or $O(\sqrt{N})$ | $O(\sqrt{N})$ | $O(N)$ | Simple cache-linear blocks; shines on SIMD/GPU 2-level reductions |
| **GPU Subgroup + LDS Reduction** | $O(\log N)$ parallel | — | — | $O(1)$ shared | Workgroup/frame luminance, error sums (MSE/RMSE), bounding boxes |
| **GPU Decoupled Look-Back Scan** | Single-pass ($\sim 2N$ mem ops) | — | — | $O(N / B)$ status | SOTA GPU prefix sum for stream compaction & OneSweep radix sort |
| **Hierarchical Mip / Hi-Z Pyramid** | $O(1)$ per level | $O(\log \max(W,H))$ | — | $\frac{4}{3}WH$ | Min/max depth culling, SSRT acceleration, auto-exposure luminance |

**Key implementation details & pitfalls:**
- **SAT precision pitfall:** Summing millions of `f32` pixels overflows the 24-bit mantissa, causing catastrophic cancellation in `S(x2,y2) - S(x1,y2) - S(x2,y1) + S(x1,y1)` (even negative results!). Mitigate by subtracting the image mean before building, using `f64` or fixed-point `u64`/`u32` accumulators on GPU, or tiling into bounded blocks.
- **Fenwick tree binary lifting for CDF sampling:** Find the smallest index where $\text{prefix}(i) \ge target$ in a single $O(\log N)$ downward bit-walk without repeated prefix queries (`step = highest_power_of_two(n)` down to `1`)—zero recursion, 1 array, L1-friendly.
- **Many-light sampling trade-off (path tracing):**
  - *Vose Alias Table:* $O(1)$ sample, static/global distribution only (blind to shading-point distance/orientation/visibility). Ideal for HDR env maps and generating initial ReSTIR candidates.
  - *Fenwick Tree:* $O(\log N)$ dynamic weight updates, still global/non-spatial and causes divergent GPU warps.
  - *Light BVH:* $O(\log M)$ spatially-aware importance sampling (distance + normal cone + power), refittable on GPU in < 1 ms for dynamic emissives.
  - *ReSTIR (DI/GI):* Amortizes visibility & many-light importance via spatiotemporal reservoir resampling at $O(1)$ candidates/pixel, often seeded by an Alias Table or Light BVH.
- **GPU Single-Pass Decoupled Look-Back (Merrill & Garland):** Each workgroup computes its local inclusive scan using subgroup ops (`subgroupInclusiveAdd`) + minimal LDS, publishes its local aggregate (`AGGREGATE`) to a global partition status array, then looks backward until it hits a predecessor marked `INCLUSIVE_PREFIX`, writing its own finalized prefix. Cuts global DRAM traffic from $3N$ (two-pass Blelloch) down to $\sim 2N$. Note Vulkan forward-progress caveats: use `VK_KHR_vulkan_memory_model` / coherent device-scope atomics and fallback to a 2-pass scan if targeting GPUs without independent workgroup forward progress.

---

## 3. Ray Queries & Spatial Acceleration Structures

Minimizing ray-primitive tests, memory traffic per traversal step, and SIMT warp divergence.

| Structure / Technique | Build Time | Traversal Quality / Cost | Memory | Best For | Avoid When |
| --- | --- | --- | --- | --- | --- |
| **HWRT TLAS + BLAS (`VK_KHR_acceleration_structure`)** | Fast (driver/GPU) | Hardware RT-core accelerated | Driver-managed (use compaction!) | Primary/secondary triangle ray tracing on RT-capable GPUs | Non-triangle analytic/SDF geometry where custom traversal beats AABB intersection shaders |
| **SAH-BVH / SBVH** | Moderate–Slow (CPU/offline) | Highest traversal quality | Compact | Static/reference CPU raytracer, differential verification baseline | Per-frame dynamic rebuilds on large meshes |
| **Wide Compressed BVH (BVH4/BVH8 / CWBVH)** | Build binary → collapse | Shallow tree, SIMD-friendly, minimal DRAM fetch | Very compact (quantized child AABBs) | Software/compute GPU ray tracing & CPU SIMD traversal | Scenes without compute ray-tracing path |
| **LBVH / HLBVH / PLOC++ / H-PLOC** | Ultra-fast parallel GPU build | LBVH: fair; **PLOC++/H-PLOC: near-SAH** | Compact | Dynamic compute BVHs, Light BVHs, particle/SDF primitive BVHs | Tiny static scenes where simple SAH suffices |
| **Wavefront Path Tracing + Compaction** | N/A | High occupancy, minimal divergence | Ray/payload queues (VRAM) | Deep multi-bounce path tracing (3+ bounces), heterogeneous materials | Simple 1-bounce shadow/AO queries (extra queue DRAM traffic loses to inline `RayQuery`) |
| **Shader Execution Reordering (SER)** | N/A (hardware) | **20–50%+ speedup** on divergent shading | Minimal | `VK_EXT_ray_tracing_invocation_reorder` (`HitObject`) right before material eval | Already-coherent primary rays |
| **Uniform / Multi-Level Grid (3D DDA)** | $O(N)$ trivial | $O(1)$/voxel, suffers from "teapot in a stadium" | High if dense | Uniformly distributed particles, coarse empty-space skipping | High geometric density variance |
| **Screen-Space Ray Tracing (SSRT + Hi-Z)** | Hi-Z mip pass | Very fast for nearby/on-screen hits | Screen-space only | Hybrid primary reflections/GI before falling back to HWRT/SDF | Off-screen/occluded geometry (requires world-space fallback) |
| **SAP / Dynamic AABB Tree** | $O(N)$ incremental | Fast overlap queries | Low | Rigid-body physics broadphase | Deep ray-casting (BVH wins) |

**Key implementation details & pitfalls:**
- **TLAS vs. BLAS update rules:**
  - Always **compact static BLAS** (`VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR` + query compacted size)—typically reclaims 30–50% VRAM and boosts cache hit rate.
  - **Rebuild TLAS every frame** rather than refitting when instances move; TLAS builds are cheap and avoid SAH degradation.
  - **Refit BLAS** (`PREFER_FAST_BUILD` + `ALLOW_UPDATE`) only for mild deformations/skinning, and schedule periodic async-compute rebuilds when AABBs stretch noticeably.
- **Inline `VK_KHR_ray_query` vs. Ray Tracing Pipeline:**
  - `RayQuery` inside compute shaders avoids Shader Binding Table (SBT) management, integrates naturally into **wavefront path tracing** and hybrid passes, and keeps registers explicit.
  - RT pipelines unlock **SER (`VK_EXT_ray_tracing_invocation_reorder`)** via `HitObject` (`trace` → `reorderThreadEXT` by material/hit hint → `shade`) and hardware shader dispatch.
- **Cut traversal overhead aggressively:**
  - Set `RAY_FLAG_TERMINATE_ON_FIRST_HIT` + `RAY_FLAG_SKIP_CLOSEST_HIT_SHADER` on shadow/visibility rays.
  - Mark opaque geometry `OPAQUE` to bypass `any-hit` invocations; for alpha-cutout foliage/fences, use **Opacity Micromaps (`VK_EXT_opacity_micromap`)** where supported to avoid catastrophic `any-hit` stalls.
  - Use **Morton-hashed ray sorting** (quantized hit position + direction + material ID) via GPU radix sort in wavefront pipelines when hardware SER is unavailable.

---

## 4. Signed Distance Field (SDF) Evaluation & Acceleration

Minimizing per-ray evaluation steps, avoiding grazing-angle "crawling," and bounding memory footprint for hybrid SDF rendering.

| Representation / Technique | Eval Speed | Memory | Dynamic Updates | Best For | Avoid When |
| --- | --- | --- | --- | --- | --- |
| **Analytical CSG + Primitive BVH** | Exact; $O(\log P)$ primitives | Tiny | Instant (transform/param edit) | Procedural/CAD geometry, smooth blends, crisp analytical shapes | Arbitrary high-poly triangle meshes |
| **Dense 3D Texture SDF** | 1 hardware trilinear tap | $O(R^3)$ (explodes past $256^3$) | Expensive ($O(R^3)$) | Local per-mesh SDFs at modest resolution ($32^3$–$128^3$) | Large world spaces |
| **Sparse 3D Brickmap** | 1 indirection + 1 hardware trilinear tap | Proportional to surface area $O(R^2)$ | Fast per-brick dirty updates | World-space / high-res mesh SDFs with hardware filtering | Unbounded sparse scenes with huge empty regions (use NanoVDB/clipmap) |
| **Hierarchical Clipmaps (Cascaded SDF)** | $O(1)$ cascade lookup + trilinear | Fixed constant VRAM budget | Incremental toroidal scroll | Camera-centered **Global Distance Fields** (soft shadows, diffuse GI, AO) | Fine specular reflections far from camera |
| **NanoVDB (Linearized VDB Tree)** | Fast shallow tree (3–4 levels), GPU-friendly | Very sparse, compact | Offline/compute rebuild | Huge sparse volumetric & high-detail world SDFs | Small local meshes where a brickmap or dense 3D texture is simpler |
| **Neural SDF (Hash Grid + Tiny MLP)** | Medium (Cooperative Matrix / fused kernel) | Extremely compact | Slow (training) | Neural rendering experiments, compressed complex geometry | Hard real-time dynamic rigid-body geometry |

**Algorithmic stepping & gradient accelerations:**
- **Empty-space skipping first:** Never sphere-trace blindly through empty world space. Intersect a coarse **BVH, brickmap indirection grid (3D DDA), or clipmap** first and invoke fine SDF stepping only inside populated regions.
- **Enhanced / Over-Relaxed Sphere Tracing (Keinert et al.):** Step by $\omega \cdot d$ with $\omega \in (1.0, 2.0)$ (typically $1.2$–$1.6$); if the new sphere does not overlap the previous safe sphere ($d_{\text{new}} + d_{\text{prev}} < \text{step}$), reject the over-step and fall back to $1.0 \cdot d_{\text{prev}}$. Cuts iterations 20–40% near grazing angles.
- **Segment Tracing (Local Lipschitz Bounds):** Bound the local Lipschitz constant $\lambda \le 1$ along a ray segment instead of assuming global $L = 1$, taking larger guaranteed steps through low-gradient regions without overshooting.
- **Cone Tracing / Pixel-Footprint Termination:** Stop stepping when $|d(p)| \le \epsilon(t)$ where $\epsilon(t)$ grows linearly with distance $t$ proportional to pixel/cone solid angle—prevents wasted sub-pixel steps in the distance and naturally enables soft shadows/AO. Refine final hits with 1–2 secant/bisection steps.
- **Brickmap 1-voxel apron:** Store bricks as e.g. $8^3$ interior voxels padded to $9^3$ or $10^3$ with neighbor borders so GPU hardware `LINEAR` filtering never leaks across brick boundaries.
- **Fast gradients (normals):** Use the **4-tap tetrahedron finite difference** instead of 6-tap central differences (33% fewer SDF evaluations), or compute exact analytical derivatives via **Slang automatic differentiation (`fwd_diff`/`bwd_diff`)** for procedural/neural SDFs.
- **Fast GPU SDF generation:** Use the **Jump Flooding Algorithm (JFA)** in $O(\log R)$ fullscreen/3D compute passes to seed and propagate Euclidean distance fields dynamically on GPU.

---

## 5. Fast Updates, Mutations & Ordering on Lists

Eliminating $O(N)$ shifts, full-buffer re-uploads, and cache-hostile pointer chasing during dynamic scene, physics, and ray-queue updates.

| Operation / Problem | Optimal Technique | Time Complexity | Key Property / Trade-off |
| --- | --- | --- | --- |
| **Unordered $O(1)$ delete** | `Vec::swap_remove` | $O(1)$ | Dense contiguous storage; breaks element indices/order |
| **Stable handle + dense iteration + $O(1)$ delete** | **Dense-Sparse Set** or **Slot Map** | $O(1)$ lookup/insert/delete | Dense array for hot loops; sparse/generation indirection translates handle ↔ dense index |
| **Partial CPU→GPU array updates** | **Dirty Bitset / Range Merging + Coalesced Scatter Upload** | $O(K)$ ($K$ = dirty items) | Track dirty indices in a bitset; upload compact `(dst_idx, payload)` staging buffer + tiny GPU scatter compute shader when $K \ll N$; upload full buffer if $K > \sim 25\%$ |
| **Many offline/batched range additions** | **Difference Array** | $O(1)$ range add, $O(N)$ finalize | Apply `diff[l] += v; diff[r+1] -= v`, then one prefix sum |
| **Filtering / dead-item removal (GPU or SIMD)** | **Stream Compaction** | $O(N)$ parallel | Predicate → exclusive prefix scan (Sec. 2) → parallel scatter |
| **Sorting integer/float keys (32/64-bit)** | **Radix Sort** (CPU 8-bit LSD; GPU **OneSweep**) | $O(k N)$ ($k = 4$ passes for 32-bit) | Beats comparison sorts for large $N$; flip IEEE-754 float sign/bits to sort floats monotonically |
| **Sorting nearly-sorted frame-coherent lists** | **Insertion Sort** / **Driftsort** (Rust std) | $O(N)$ nearly sorted | Ideal for physics SAP axes and depth-sorted transparent objects across frames |
| **Frequent middle inserts/deletes in ordered sequence** | **Chunked / Unrolled List**, **Gap Buffer**, or **B-Tree / Rope** | $O(\sqrt{N})$ or $O(\log N)$ | Always beats `std::collections::LinkedList` due to cache locality |

**Implementation notes:**
- **Float-to-sortable-uint trick (Radix Sort):** For IEEE-754 `f32`: `let mask = (-((bits >> 31) as i32) as u32) | 0x8000_0000; bits ^ mask` maps all finite floats into order-preserving `u32` keys (invert with `let mask = (((key >> 31).wrapping_sub(1)) | 0x8000_0000); key ^ mask`).
- **OneSweep GPU Radix Sort (Adinets & Merrill):** Computes all pass histograms up front in one read, then fuses per-digit scatter with single-pass decoupled look-back, cutting DRAM traffic to ~2–2.5× array size per 8-bit pass.
- **Amortized refit vs. rebuild:** For dynamic structures (BVHs, light trees, sorted lists), track a cheap degradation metric (e.g., total surface-area bloat or dirty fraction) and trigger full rebuilds only when quality crosses a threshold rather than every frame.

---

## 6. Memory Layouts, SIMD & Dynamic Lists

### 6.1 Memory layout and vectorization

| Layout / Technique | Memory Pattern | Best For | Avoid When |
| --- | --- | --- | --- |
| **AoS (Array of Structs)** | `[xyz, xyz, ...]` | Random access to all fields of one entity at once | Streaming kernels touching 1–2 fields or SIMD lanes |
| **SoA (Structure of Arrays)** | `[xxx...], [yyy...], [zzz...]` | SIMD vectorization, GPU coalescing, passes reading a subset of fields (e.g., positions only) | Random single-entity lookup across many fields (causes $F$ separate cache misses) |
| **AoSoA (Tiled SoA)** | `[xxxx yyyy zzzz], ...` (width = SIMD/warp width 4/8/16/32) | Best of both: SIMD-aligned loads + localized cache lines per tile (BVH4/8, ray packets, physics batches) | Variable-length elements or tiny cold collections |
| **Hot / Cold Field Splitting** | Separate `HotData` array from `ColdMetadata` array (shared index) | Keep debug names, asset paths, rare flags out of hot inner-loop cache lines | Small structs that already fit inside one cache line |
| **Cache-Line Padding (`#[repr(align(64))]`)** | Isolate independently mutated per-thread slots | Eliminating false sharing on atomics, per-worker stats, SPSC heads/tails | Large arrays of read-only or single-thread items (wastes cache capacity) |

- **Branchless / predicated math:** On unpredictable data (e.g., BVH slab tests, clamping, bit masks), replace `if` branches with `min`/`max`, conditional moves (`select`), or arithmetic masks so CPU branch predictors and GPU warps do not stall. Keep predictable branches (e.g., rare error/early-exit checks)—modern branch predictors make them nearly free.
- **Software prefetching:** Rarely beats hardware stride prefetchers on linear scans; use selectively on irregular pointer/index jumps (hash chains, tree/BVH probes) 4–16 iterations ahead, and always verify with `perf` LLC miss counters.

### 6.2 Dynamic lists and bitsets

| Container | Access | Append / Grow | Pointer Stability | Best For | Avoid When |
| --- | --- | --- | --- | --- | --- |
| **Reusable `Vec<T>`** | $O(1)$ | $O(1)$ amortized (zero alloc after `clear()`) | No (realloc moves) | Default container everywhere; pre-`with_capacity` on hot paths | Need stable references across growth |
| **Small-Buffer `SmallVec` / inline array** | $O(1)$ | Zero heap alloc for $N \le K$ | No | Short per-item lists (triangle neighbors, 1–4 light links, shader bindings) | Large `T` or oversized $K$ bloating parent struct & hurting cache |
| **Segmented / Chunked Vector** | $O(1)$ (bit-shift + mask on pow2 chunks) | $O(1)$ (never copies existing elements!) | **Yes** | Append-only pools/arenas needing stable pointers and zero reallocation latency spikes | Need a single contiguous `&[T]` slice for FFI/GPU upload |
| **Dense-Sparse Set** | $O(1)$ | $O(1)$ | Dense indices shift on delete | Active entity subsets, ECS components, dirty-object lists | Huge sparse key ranges with very few entries (sparse array wastes RAM) |
| **Flat Bitset (`Vec<u64>`)** | $O(1)$ | $O(1)$ | — | Dense membership, dirty flags, visibility masks; iterate set bits in $O(\text{popcnt})$ via `trailing_zeros()` + `w &= w - 1` | Very sparse sets across huge ID ranges ($> 10^7$ IDs, < 0.1% full) |
| **Hierarchical Bitset / Roaring Bitmap** | $O(1)$–$O(\log_{64} N)$ | Fast | — | Skipping huge empty spans (hierarchical 64-way summary bits) or sparse/clustered ID sets (Roaring) | Tiny fixed sets where one `u64` suffices |

---

## 7. Arenas & Custom Allocators (CPU & GPU)

Eliminating general-purpose allocator lock contention, P99 allocation spikes, fragmentation, and redundant VRAM consumption.

| Allocator | Alloc / Free | Fragmentation | Memory Reuse | Best For | Avoid When |
| --- | --- | --- | --- | --- | --- |
| **Linear / Bump Frame Arena** | $O(1)$ (pointer add; **bump-down** simplifies alignment to bitmask `& !(align - 1)`) | Zero | Bulk reset at frame/scope end | Per-frame CPU scratch, render-graph compilation temps, GPU staging/uniform rings | Individual long-lived objects with mixed lifetimes |
| **Pool / Slab / Intrusive Free-List** | $O(1)$ | Zero (fixed size) | Immediate per slot | Fixed-size objects (command buffers, descriptors, BVH nodes, physics contacts) | Variable-size allocations |
| **Generational Arena / Slot Map** | $O(1)$ | Low (`HopSlotMap` skips dead runs) | Immediate w/ generation bump | Safe handle-indexed CPU/GPU resources (meshes, materials, textures, lights) without ABA/use-after-free | Pure append-only or dense contiguous-slice requirements |
| **TLSF / `OffsetAllocator`** | Bounded $O(1)$ worst-case | Very low (< ~5% typical) | Immediate w/ coalescing | **General GPU buffer/heap sub-allocation** (dynamic meshes, TLAS/BLAS scratch, textures) | Static allocations that never free (use linear arena) |
| **Buddy Allocator** | $O(\log(\text{max}/\text{min}))$ | Internal power-of-2 rounding (up to 50%) | Fast XOR coalescing | Power-of-two GPU memory blocks, tiled texture pages | Arbitrary non-power-of-two buffer sizes (TLSF wastes far less) |
| **Render-Graph Transient Heap Aliasing** | Compile-time interval coloring | Minimal (shares physical pages across passes) | Same frame across disjoint `[birth, death]` | Transient G-buffers, radiance/denoiser/temp ping-pong targets—often cuts peak VRAM 30–60% | Persistent cross-frame history buffers (motion/temporal accumulation) |

**Key implementation details & pitfalls:**
- **GPU aliasing safety:** When aliasing two Vulkan resources onto the same `VkDeviceMemory` range, always emit a `VK_KHR_synchronization2` memory barrier between the dying resource's last write and the new resource's first use, and start the new resource with `LOAD_OP_CLEAR` or `LOAD_OP_DONT_CARE` (for images, transition from `UNDEFINED`). Never allocate/free underlying `VkDeviceMemory` pools per frame—pool persistent slabs and sub-allocate transiently inside them.
- **Generational handle layout:** Pack `{ index: u32, generation: u32 }` (or 24-bit index + 8-bit generation/tag for compact 32-bit GPU handles when safe); reserve generation `0` as invalid/null sentinel.

---

## 8. Cyclic / Ring Buffers

Fixed-capacity circular storage providing $O(1)$ push/pop with zero allocation and predictable cache behavior.

| Variant | Key Mechanism | Best For | Pitfall / Guardrail |
| --- | --- | --- | --- |
| **Power-of-Two Monotonic Index Ring** | Store monotonically increasing `u64`/`usize` `head` & `tail`; index via `idx & (cap - 1)`; `len = tail.wrapping_sub(head)` | General queues, input history, frame telemetry, deferred-destruction rings | Uses full `cap` slots (no wasted sentinel slot); `cap` must be a power of two |
| **Virtual-Memory Mirrored Ring Buffer** | Map the same physical backing pages to two adjacent virtual address ranges (`mmap`/`VirtualAlloc2`) | Streaming byte parsers, network/IPC/audio buffers needing a single contiguous `&[u8]` slice across wrap-around | Requires page-size-multiple capacity (4 KiB / 64 KiB) and OS-specific setup—overkill for fixed-size typed items |
| **GPU Frame-in-Flight Staging / Uniform Ring** | Partition one persistently mapped `HOST_VISIBLE` buffer into `N` frame slices (or bump with timeline-guarded tail pointer) | Per-frame camera/instance uniforms, dynamic vertex/index uploads, GPU→CPU timestamp/diagnostic readback | Must wait on the GPU timeline semaphore for slot `frame - N` before overwriting; align offsets to `minUniformBufferOffsetAlignment` / `nonCoherentAtomSize` |
| **Sliding Temporal History Ring** | `history[frame_idx % K]` holding previous frames' motion/radiance/stats | Temporal accumulation, ReSTIR history, rolling P99/variance metrics | Explicitly clear/invalidate ring entries on camera cut, resize, or scene reload |

---

## 9. Maps & Associative Lookups

Choosing the right map often yields 3×–10× speedups over defaulting blindly to `std::collections::HashMap`.

| Map Structure | Lookup | Insert / Delete | Ordering | Cache / Memory Profile | Best For | Avoid When |
| --- | --- | --- | --- | --- | --- | --- |
| **Direct-Indexed Dense Array / Slot Map** | $O(1)$ (1 bounds check + load) | $O(1)$ | Index order | Optimal (zero hashing, zero collisions) | Dense integer IDs, material/mesh/pass handles (always try this first!) | Sparse arbitrary keys (strings, 64-bit hashes, spatial coords) |
| **Linear Scan (`&[(K, V)]`)** | $O(N)$ (branchless SIMD) | $O(1)$ / $O(N)$ | None | L1-resident, zero hash overhead | Tiny maps ($N \le 16$, e.g., pipeline descriptors, material buckets) | $N > \sim 24$ |
| **Sorted Slice + Binary / Eytzinger Search** | $O(\log N)$ | $O(N)$ rebuild | Sorted / range | Contiguous; **Eytzinger (BFS) layout** puts hot top levels in L1 & enables branchless search + prefetch | Static/read-only tables, range queries, interpolation search on uniform keys | Frequent dynamic inserts/deletes |
| **Open-Addressing SwissTable (`std`/`hashbrown`)** | $O(1)$ avg (SIMD 16-way metadata probe) | $O(1)$ amortized | Unordered | Low overhead (1 control byte/slot), high load factor (87.5%) | General dynamic maps; swap `SipHash` for `FxHash`/`ahash`/`wyhash` on **internal trusted keys** (2×–4× faster for integers/small keys) | Untrusted external input with non-cryptographic hash (HashDoS vulnerability!) |
| **Perfect Hash Table (PHF / CHD / PTHash)** | $O(1)$ worst-case (0 collisions) | Static / compile-time | Unordered | Minimal footprint | Static keyword/config/shader-intrinsic tables | Dynamic keys |
| **B-Tree (`BTreeMap`)** | $O(\log_B N)$ | $O(\log_B N)$ | Sorted / range | High branching factor ($B \approx 12$) = cache-line friendly | Ordered maps, range scans, interval lookups (e.g., sorted free-block sizes) | Unordered point lookups (SwissTable wins) |
| **Adaptive Radix Tree (ART)** | $O(k)$ ($k$ = key bytes) | $O(k)$ | Lexicographic / prefix | Adaptive node sizes (4/16/48/256) save RAM | String/path prefix lookups, hierarchical asset keys | Short random integer keys |
| **Spatial Hash Grid** | $O(1)$ expected | $O(1)$ | Spatial cells | Compact flat open-addressing table keyed by Morton/prime-XOR `(ix, iy, iz, lod)` | World-space radiance caches, broadphase particle/fluid neighbors, sparse voxel lookup | Wildly varying object sizes without multi-level/LOD hashing |
| **GPU Hash Table (Linear Probing / Cuckoo)** | $O(1)$ warp-friendly | Atomic CAS insert | Unordered | Flat SSBO, 50–70% load factor | GPU world-space radiance caching, vertex deduplication, sparse brick lookup | Unbounded dynamic resizing mid-kernel (pre-size conservatively + overflow counter) |

---

## 10. Stacks & Recursion Elimination

Removing call-frame overhead, preventing stack overflows, and slashing GPU VGPR pressure during tree traversal.

| Technique | Memory / Register Cost | Speed / Trade-off | Best For |
| --- | --- | --- | --- |
| **Explicit Fixed-Capacity Array Stack** | `N * size_of::<T>()` on stack/struct (e.g., 32–64 entries for BVH) | Eliminates function call prologue/epilogue & enables iterative control flow | CPU BVH/tree traversal, render-graph DFS, expression evaluation |
| **GPU Short-Stack + Restart Trail (Laine / Áfra / Intel CWBVH)** | **4–5 entries** in registers + 1 `u64` bit-trail | Nearly full-stack speed while cutting VGPR count dramatically; on underflow, restarts from root following the bit-trail | Compute GPU traversal of wide BVHs (BVH4/BVH8/CWBVH) where full stacks spill to slow local memory |
| **Stackless / Parent-Pointer / Threaded BVH** | $O(1)$ registers (current node + prev/bitmask) | Zero stack memory, slightly more node revisits/ALU | Extreme register-pressure shaders or secondary shadow rays |
| **LDS-Spilled Traversal Stack** | Workgroup shared memory (`groupshared`) | Keeps per-thread stack out of local DRAM if threads/workgroup are modest | Compute BVH traversal when short-stack restarts are too frequent and LDS is underutilized |
| **LIFO Scoped Scratch Stack Allocator** | Single watermark pointer | $O(1)$ nested scoped allocations with automatic rollback on scope exit | Recursive/nested CPU passes (scene traversal, culling, command building) |

**Critical GPU pitfall:** Never index a shader-local array `uint stack[64]` with a runtime variable `stack[sp++]` if the shader already approaches the SM register limit—compilers cannot map dynamic indices into scalar registers and silently **spill the entire array to Local Memory (VRAM-backed)**, tanking throughput by 2×–10×. Confirm `Local Memory` spills = 0 in Nsight Graphics/Compute!

---

## 11. Queues, Channels & Schedulers

Matching queue semantics (producer/consumer multiplicity, ordering, boundedness) to exact hardware cache behavior.

| Queue / Scheduler | Operations | Contention & Cache Profile | Best For | Avoid When |
| --- | --- | --- | --- | --- |
| **Lock-Free SPSC Bounded Ring (Cached Head/Tail)** | $O(1)$ wait-free; **zero RMW atomics** (Acquire/Release loads/stores only) | Pad `head` & `tail` to separate 64B cache lines; each thread caches the peer's index locally and refreshes only when seemingly full/empty | Dedicated 1-to-1 pipelines (Input→Sim, Sim→Render, Worker→Telemetry) | Multiple producers or multiple consumers |
| **Bounded MPSC / MPMC (Vyukov Sequence Ring)** | $O(1)$ lock-free (`fetch_add` ticket + per-slot sequence number) | Fixed memory, ABA-free, cache-friendly contiguous ring | Bounded job queues, asset-load completion queues, multi-producer event buses | Unbounded dynamic queues (apply backpressure instead!) |
| **Chase-Lev Work-Stealing Deque** | Owner push/pop: $O(1)$ LIFO (cache-warm); Thief steal: $O(1)$ FIFO (coarse load balance) | Minimal contention; owner rarely touches thief's `top` cache line | Fork-join CPU task parallelism (`rayon`, parallel BVH build, parallel physics) | Strict FIFO fairness requirements |
| **$d$-ary Heap ($d = 4$ or $8$)** | Push $O(\log_d N)$, Pop $O(d \log_d N)$ | Half the tree depth of a binary heap; children fit in one cache line (typically 1.5×–2× faster than `BinaryHeap`) | Priority task scheduling, BVH best-first traversal, A*/pathfinding | Need $O(1)$ decrease-key on huge dynamic graphs |
| **Radix Heap** | Amortized $O(\log C)$ for monotone integer keys | Exploits XOR leading-zero bit buckets | Monotone event/time/distance priority queues (Dijkstra, ray distance) | Non-monotone priorities (keys decreasing below last popped) |
| **Hierarchical Timing Wheel** | $O(1)$ insert, cancel, and tick | Nested circular bucket arrays (e.g., frame / second / minute resolution) | Frame-delayed GPU resource destruction, animation/cooldown timers, streaming timeouts | Arbitrary sparse timestamps spanning huge ranges without coarse ticks |
| **GPU Append/Consume & Indirect Dispatch Queues** | Subgroup-aggregated atomic add → `vkCmdDispatchIndirect` | Zero CPU readback to size the next pass | Wavefront path tracing ray queues, GPU culling → `vkCmdDrawIndirectCount` | Naive per-thread global `atomicAdd` (aggregate per subgroup first, Sec. 15!) |

**GPU persistent-kernel warning:** Persistent GPU work-queue kernels (a fixed grid looping over a global lock-free queue) can deadlock on GPUs/drivers that do not guarantee independent forward progress across concurrent workgroups in Vulkan. Prefer explicit **wavefront indirect dispatches** (`vkCmdDispatchIndirect`) unless targeting a verified forward-progress platform and measuring a clear win.

---

## 12. Synchronous Threading & Low-Contention Synchronization

Maximizing CPU parallel scaling while eliminating lock contention, cache-line bouncing, and Rust concurrency UB.

| Pattern / Primitive | Reader Cost | Writer Cost | Memory Safety / Ordering | Best For | Avoid When |
| --- | --- | --- | --- | --- | --- |
| **Fork-Join Data Parallelism (`rayon`)** | — | Work-stealing split | Safe Rust | CPU-bound batch bursts (BVH build, meshopt, physics, offline image metrics) | Tiny loops (< ~10 µs) where dispatch overhead exceeds compute |
| **Dedicated Pinned Worker Pools** | — | Bounded queue dispatch | Safe Rust | Long-lived heterogeneous roles (UI, render submit, asset IO, shader compile) | Embarrassingly parallel fine-grained loops (`rayon` balances better) |
| **Double / Triple-Buffered Snapshot Swap** | **Wait-free** (1 atomic index load) | Wait-free (write inactive slot, `Release` swap) | Safe Rust; zero tearing | Decoupled UI ↔ Sim ↔ Render state (`Camera`, `AppConfig`, telemetry frames) | Giant multi-megabyte scenes (copying whole scene per tick is too costly—use delta queues) |
| **Seqlock (Sequence Lock)** | Optimistic lock-free retry loop | Increment odd → write → increment even | **RUST SOUNDNESS WARNING (see below!)** | Ultra-low-latency read-mostly small `Copy` structs (clock calibration, tiny poses) | Non-atomic payloads in Rust (UB under LLVM/Miri!), or write-heavy workloads (reader starvation) |
| **RCU / `ArcSwap` / Epoch-Based Reclamation** | Near-zero lock-free pointer load | Clone-on-write + deferred reclamation | Safe via audited crates / EBR | Read-heavy shared immutable configs, shader tables, scene descriptors swapped rarely | High-frequency mutations (clone + reclamation churn) |
| **Sharded Locks & Thread-Local Aggregation** | Zero contention during local work | Single merge at barrier/frame end | Safe Rust | Per-thread counters, profiling stats, allocation caches, bounding-box/histogram reductions | Workloads needing immediate global strict ordering on every op |

**Critical Rust soundness & contention rules:**
- **Rust Seqlock UB trap:** Under Rust/LLVM's memory model, a concurrent non-atomic read overlapping a write is immediate **Undefined Behavior (data race)**—even if the reader checks the sequence counter afterward and discards the torn result (Miri flags this). To make a seqlock sound in Rust, the payload must be stored and read exclusively via **atomic elements** (e.g., `[AtomicU64; N]` using `Ordering::Relaxed` loads/stores sandwiched between `Acquire`/`Release` fences on the sequence counter). For most engine structs, a **triple-buffered atomic slot** is strictly safer, simpler, and equally fast.
- **Memory ordering discipline:** Default to `Acquire` (loads) / `Release` (stores) / `AcqRel` (RMW). Use `Relaxed` only for independent counters/telemetry or within an explicitly fenced protocol; reserve `SeqCst` for algorithms requiring a single global total order across multiple distinct atomics (e.g., Dekker/Chase-Lev empty-steal boundary).
- **Wait strategies:** Never busy-spin indefinitely on an OS thread—spin briefly with `std::hint::spin_loop()` (bounded backoff, e.g., tens of iterations) only when expected hold time is sub-microsecond, then yield/park via OS futex (`std::sync::Mutex` / condvar) to avoid burning CPU power and starving peer threads. Never hold a mutex across disk I/O, shader compilation, or GPU waits.

---

## 13. Asynchronous Work, Pipelining & Cross-Queue Concurrency

Hiding latency across CPU, GPU queues, storage, and CUDA/TensorRT without blocking interactive frames.

| Pattern | Mechanism | Latency vs. Throughput Effect | Best For | Pitfall / Guardrail |
| --- | --- | --- | --- | --- |
| **Frames-in-Flight Pipelining** | `N = 2` (default) or `3` per-frame pools/rings synchronized via timeline semaphores | Overlaps CPU frame $k+1$ recording with GPU frame $k$ execution; adds $(N-1)$ frames latency | Steady-state rendering | Never exceed $N = 3$; pair with `VK_KHR_present_wait` when pacing latency matters ([architecture-backlog.md 3](architecture-backlog.md#3-presentation-pacing--queue-depth-tuning)) |
| **Vulkan Async Compute Queue** | Independent `COMPUTE`-family queue synced via `VK_KHR_timeline_semaphore` | Overlaps ALU/RT/compute with raster/depth/transfer passes (10–25% gain on mixed frames) | Heavy independent passes (> ~1–1.5 ms): BLAS/TLAS builds, denoising, SDF/light-tree updates | Tiny passes (< 0.5 ms) lose to semaphore + cache-flush overhead; avoid ping-ponging resources back and forth |
| **Vulkan Dedicated Transfer Queue** | DMA-engine `TRANSFER`-family queue copying from staging rings | Zero impact on graphics/compute SMs during asset/texture/LOD streaming | Streaming textures, meshes, mip uploads | Respect `VK_SHARING_MODE_CONCURRENT` or explicit queue-family ownership release/acquire barriers |
| **Async GPU Readback Ring** | Copy GPU timestamps / `GPU_ASSERT` / exposure / headless images into frame-ring `HOST_CACHED` staging buffers; read frame $k - N$ | **Zero mid-frame GPU stalls** (eliminates `vkDeviceWaitIdle` / synchronous `vkWaitForFences`) | Telemetry, auto-exposure, picking queries, frame capture | Account for $N$-frame readback latency in consumers (e.g., smooth auto-exposure EMA over history) |
| **Non-Blocking Asset & Shader Workers** | Background OS thread pool + atomic progress + atomic swap at frame boundary | Interactive 60+ Hz UI and rendering during heavy loads/recompiles | glTF/EXR loading, `meshopt`, `slangc` hot-reload, pipeline creation | Keep last-known-good pipeline active on compile failure; cancel stale loads cleanly |
| **Vulkan–CUDA Interop + CUDA Graphs** | `VK_KHR_external_memory` + `VK_KHR_external_semaphore` (timeline) + TensorRT `enqueueV3` in CUDA Graph | Zero host copies, zero CPU sync stalls, minimal kernel launch overhead | Heavy neural upscaling/denoising/reconstruction passes | Verify cross-API wait overhead in Nsight Systems; use native Vulkan Cooperative Matrices for tiny MLPs ([architecture-backlog.md 10](architecture-backlog.md#10-neural-rendering--vulkancuda-interop)) |
| **OS Thread Pools vs. `async`/Futures** | Blocking thread pools (`rayon` + IO workers) vs. event-driven `async` executor | OS thread pools give deterministic scheduling, zero async coloring, minimal dependencies | Desktop renderer & compute engine | Do **not** pull a heavy async runtime (e.g., Tokio) unless managing high-concurrency network sockets ([code-style.md 1.4](code-style.md#14-native-first-and-minimal-dependencies)) |

---

## 14. CRDTs & Conflict-Free Concurrent State Merging

Conflict-Free Replicated Data Types (CRDTs) guarantee deterministic convergence across concurrent writers **without locks or central coordination** by ensuring state merges form a **join-semilattice** (commutative, associative, idempotent: $a \sqcup b = b \sqcup a$, $(a \sqcup b) \sqcup c = a \sqcup (b \sqcup c)$, $a \sqcup a = a$).

| CRDT Variant | Merge Semantics | Metadata / Memory Cost | Best For | Avoid When |
| --- | --- | --- | --- | --- |
| **Monoid / Join-Semilattice Reductions (`G-Counter`, `PN-Counter`, `Max/Min`, `AABB Union`)** | Per-worker slot vector + element-wise `max` (or monoid fold) | $O(W)$ ($W$ = workers/nodes) | Lock-free parallel metrics, profiler counters, frame bounds, distributed experiment aggregation | Single-writer counters (plain local integer wins) |
| **Delta-State CvRDT ($\delta$-CRDT)** | Ships only compact incremental delta mutations $\delta$ instead of full state | Low bandwidth; merge remains idempotent & order-independent | Asynchronous UI ↔ engine config sync, live scene-editor / multi-machine parameter replication | Hot 60–120 Hz inner simulation/render loops |
| **LWW-Register / LWW-Element-Set** | Last-Write-Wins via **Hybrid Logical Clock (HLC)** + tie-breaking writer ID | Timestamp + writer ID per field/element | Scalar scene properties, material parameters, camera/UI settings edited from multiple async sources | Operations where concurrent edits must compose rather than overwrite (or unsynchronized wall clocks!) |
| **OR-Set (Observed-Remove Set)** | Tags every add uniquely; remove deletes only observed tags (add-wins semantics) | Per-element tag sets + tombstones | Concurrent entity/tag/selection membership across async producers | Huge dynamic collections without causal-horizon tombstone compaction |
| **Sequence CRDTs (RGA / Fractional Indexing / Fugue)** | Deterministic total order for concurrent inserts/deletes (`Fugue` minimizes interleaving) | High (tree nodes + tombstones) | Collaborative scripts, command consoles, ordered animation tracks or scene-note editing | Real-time physics, transforms, or render arrays (catastrophic cache/memory cost) |

**Architectural rule — Hybrid Boundary Pattern (when to use vs. avoid CRDTs):**
- **Use CRDTs / monoids** for: (1) lock-free parallel worker reductions of counters/histograms/bounds, (2) asynchronous multi-producer configuration/scene-edit synchronization (UI + live script + remote controller) via **Delta-State LWW/OR-Set**, and (3) collaborative or multi-machine benchmark/scene state replication.
- **Never store hot render or physics state directly in CRDT graphs:** Pointer-heavy CRDT metadata and tombstones destroy cache locality and bloat memory. Instead, keep the **CRDT layer strictly at the async synchronization boundary** and periodically flush merged deltas down into contiguous flat CPU/GPU arrays (Sec. 5, 6). Compact tombstones whenever all participating producers advance past a known causal epoch.
- **Prefer simpler alternatives when single-owner suffices:** When a single thread/owner already serializes state (e.g., local single-user app state), a **bounded command queue (Sec. 11) + double-buffered snapshot (Sec. 12)** is far simpler, faster, and lower-memory than a CRDT.

---

## 15. GPU & Neural Micro-Optimization Techniques (Vulkan / Slang / CUDA)

Targeted shader and API techniques verified via Nsight Graphics / Nsight Compute ([performance.md 4](performance.md#4-profiling--bottleneck-localization-workflow)).

| Technique | Target Bottleneck | Concrete Mechanism | Guardrail / Verification |
| --- | --- | --- | --- |
| **Memory Coalescing & 128B Sectors** | DRAM / L2 bandwidth | Lay out SSBOs in SoA (or 16B-aligned `float4` structs) so adjacent lanes in a 32/64-wide subgroup read adjacent addresses within the same 128B cache line | Check L1/L2 sector-per-request efficiency in Nsight Compute/Graphics |
| **Subgroup / Wave Intrinsics** | Global atomic contention, LDS barriers | Use `subgroupAdd`, `subgroupMin/Max`, `subgroupBallot`, `subgroupShuffle` to reduce within registers; elect **one lane (`subgroupElect()`)** to perform a single `atomicAdd` per subgroup (32×–64× less contention!) | Ensure control-flow uniformity across active lanes or use non-uniform ballot masks |
| **Scalarization (`NonUniformResourceIndex` loops)** | Divergent texture/descriptor loads | Loop over unique resource indices in a subgroup (`WaveReadLaneFirst` / `subgroupBroadcastFirst`) so all lanes matching the active handle execute one uniform fetch | Measure divergence first; unnecessary when handles are already uniform |
| **Workgroup Shared Memory (LDS) Tiling & Bank Padding** | Repeated global reads (denoiser filters, matrix tiles, histograms) | Load tile + halo cooperatively into `groupshared`; pad 2D shared row stride by `+1` (e.g., `tile[16][17]`) to eliminate 32-way bank conflicts | Keep LDS per workgroup small enough not to crush SM occupancy |
| **Occupancy vs. Register Pressure Tuning** | Low active warps, local-memory spills | Shrink ray payloads (`f16`, octahedral normals, packed IDs); split megakernels into wavefront compute stages; eliminate dynamically indexed register arrays (Sec. 10) | Stopping at ~50–66% occupancy is often optimal if more warps thrash L1 cache—verify with SOL% & stall reasons |
| **Workgroup Sizing** | Tail underutilization & cache locality | Default to multiples of hardware subgroup size (64, 128, or 256 threads); use **2D tiles (`8×8` or `16×8`)** for image/raygen passes so adjacent threads share texture/BVH spatial locality (optional Morton/tiled dispatch swizzle) | Never use tiny workgroups (< 32 threads) or needlessly huge 1024-thread groups that limit concurrent blocks/SM |
| **Bindless / BDA / Descriptor Buffer + `VkPipelineCache`** | CPU driver overhead & P99 compile hitches | Pass root addresses/indices via push constants (`VK_KHR_buffer_device_address` + `VK_EXT_descriptor_buffer`); persist `VkPipelineCache` to disk | Validate buffer alignment & bounds via `GPU_ASSERT` in verification builds |
| **Tensor Core & Neural Optimization** | Neural inference latency & interop tax | Align tensor channels to multiples of 8/16 in **NHWC** layout; quantize to **FP16/BF16/INT8** (verified with HDR-FLIP); fuse activations; use **Cooperative Matrices/Vectors** inline for tiny MLPs and **TensorRT + CUDA Graphs** for large global networks | Confirm actual Tensor Core pipe activity in Nsight Compute/Graphics; never assume automatic Tensor Core dispatch |

---

## 16. Bitwise Representations, SWAR & Hardware Bit Intrinsics

Designing data representations so slow divisions, multi-way comparisons, loops, and branches collapse into single-cycle bitwise logic and native CPU/GPU bit instructions.

### 16.1 Arithmetic & comparison replacements

| Replaced Operation | Bitwise Representation / Technique | Mechanism / Idiom (Rust & Slang/SPIR-V) | Typical Win & Use Case |
| --- | --- | --- | --- |
| **Integer `div` / `rem` by $2^k$** | Power-of-two sizing (rings, tiles, hash tables, alignments) | `i & (cap - 1)`, `i >> k`, align-up `(x + a - 1) & !(a - 1)`, align-down `x & !(a - 1)` | Replaces 20–40 cycle `div` with 1-cycle `&`/`>>` |
| **Runtime-constant non-$2^k$ `div` / `rem`** | Strength reduction (**Barrett / Lemire `fastmod`**) | Precompute magic multiplier `m` + shift once; compute quotient/remainder via `u128` multiply-high + shift | Replaces `div` in prime/arbitrary-width grids, hash tables, and tile strides |
| **Two-sided range check (`lo <= x < hi`)** | Unsigned wrap-around subtraction | `x.wrapping_sub(lo) < (hi - lo)` (cast signed `i32` to `u32` after subtracting `lo`) | 1 unsigned compare instead of 2 compares + branch |
| **Multi-value zero / sign / equality checks** | Bitwise OR / XOR coalescing | All zero: `(a \| b \| c) == 0`; any negative: `(a \| b \| c) < 0`; all equal: `((a ^ x) \| (b ^ y)) == 0` | Collapses chained comparisons into 1 branch |
| **Small-domain set loops & membership tests** | **Bitsets / Bitboards** (64 items per `u64`) | Union `\|`, intersect `&`, diff `a & !b`, subset `(a & b) == a`, count `.count_ones()`, iterate set bits via `.trailing_zeros()` + `m &= m - 1` | 64× parallel set ops; $O(\text{popcnt})$ iteration over dirty flags, collision layers, BVH child hitmasks, `4×4×4` voxel occupancy bricks |
| **Radical inverse / bit-order loops** | Hardware bit-reversal | `x.reverse_bits()` (`RBIT` / SPIR-V `bitfieldReverse`) | 1-cycle Van der Corput / Hammersley / Sobol QMC sample generation |
| **Multi-step Sobol sequence recomputation** | **Gray-code ordering** (`i ^ (i >> 1)`) | Advance sample state with **one XOR**: `state ^= dir[i.trailing_zeros()]` | $O(1)$ incremental QMC sampling per bounce/pixel |
| **Byte/channel loops without vector setup** | **SWAR** (SIMD Within A Register inside `u64`/`u32`) | Zero-byte check `(w.wrapping_sub(LO) & !w & HI) != 0`; overflow-free packed RGBA8 average `(((a ^ b) >> 1) & 0x7F7F_7F7F) + (a & b)` | 4×–8× sub-word parallelism in scalar GPRs (parsing, packed color blending, tiny histograms) |
| **3D spatial indexing & neighbor decode/encode** | **Morton (Z-order)** bit-interleaving + masked carry | Interleave via magic shifts, LUT, or BMI2 `PDEP`/`PEXT`; increment axis `X` directly via `((m \| !X_MASK).wrapping_add(1) & X_MASK) \| (m & !X_MASK)` | 1D sortable spatial keys (LBVH/PLOC++, spatial hashes, tiled dispatch) with zero-unpack neighbor steps |
| **Warp-wide compaction & leader election** | **GPU Subgroup Ballot** bitmasks | `subgroupBallot(pred)` + `subgroupBallotExclusiveBitCount` + `subgroupBallotFindLSB` | Pure register bitmask compaction, prefix offsets, and single-lane atomic election with zero LDS/barriers |

### 16.2 IEEE-754 floating-point bit manipulation

Using safe bit-casts (`f32::to_bits` / `f32::from_bits` in Rust; `asuint` / `asfloat` in Slang) turns several expensive FP comparisons and scaling operations into single integer instructions:

- **Single-mask finite / NaN / Inf check:** `(bits & 0x7F80_0000) != 0x7F80_0000` checks finite (not NaN and not ±Inf) in one integer mask + compare—cheaper and cleaner than paired FP checks in `GPU_ASSERT` and BVH sanitizers.
- **Sign-bit manipulation:** Same-sign test `((a.to_bits() ^ b.to_bits()) as i32) >= 0`; `abs`/`neg`/`copysign` operate purely on bit 31 (prefer standard `.abs()` / `.copysign()`—compilers emit these bit ops automatically).
- **Order-preserving float-to-`u32` bijection:** Flip bit 31 for non-negative floats and all 32 bits for negative floats (Sec. 5) so IEEE-754 floats sort monotonically via integer **Radix Sort** and yield exact **ULP distance** via `a_ord.abs_diff(b_ord)`.
- **Fast exponent bucket / power-of-two scaling:** Extract biased exponent `(bits >> 23) & 0xFF` (or `x.ilog2()` on integers via `leading_zeros`) for $O(1)$ TLSF size-class indexing, LOD/mip selection, or log-histogram binning; add `(k << 23)` to finite normal bits to scale by $2^k$ without FP multiplication.
- **Scale-invariant ray self-intersection offset (Wächter & Binder):** Offset hit points along the geometric normal by adding a small integer ULP delta directly to `f32::to_bits()` (falling back to a tiny linear offset near zero) to avoid shadow/bounce acne across arbitrary world scales without hand-tuned epsilons.

### 16.3 Hardware intrinsics & modern compiler guardrails

- **Use `std` / SPIR-V bit intrinsics over hand-rolled C bit-twiddling:** Rust methods (`.count_ones()`, `.leading_zeros()`, `.trailing_zeros()`, `.ilog2()`, `.is_power_of_two()`, `.next_power_of_two()`, `.reverse_bits()`, `.rotate_left()`) and Slang/SPIR-V intrinsics (`countbits`, `firstbithigh`, `firstbitlow`, `reversebits`, `bitfieldExtract`, `bitfieldInsert`) lower directly to single-cycle hardware instructions (`POPCNT`, `LZCNT`, `TZCNT`, `RBIT`, `BEXTR`).
- **Don't replicate solved compiler lowers or obsolete hacks:** LLVM and Slang already lower constant power-of-two/non-power-of-two divisions, `min`/`max`, `abs`, and simple ternary masks to `CMOV`/magic multiplies. Classic software tricks like the Quake `0x5f3759df` `rsqrt` are slower and less accurate than hardware `rsqrt` instructions on modern CPUs and GPUs.
- **CPU microarchitecture caveats:** BMI2 `PDEP`/`PEXT` execute in 3 cycles on Intel Haswell+ and AMD Zen 3+, but are microcoded (~18 cycles) on AMD Zen 1/2—benchmark and gate behind runtime feature detection or use magic-shift dilation / small LUTs when targeting older Zen parts.
- **Avoid FP↔INT domain-crossing thrash:** Repeatedly bit-casting back and forth between float and integer registers inside a tight loop can add 1–3 cycle domain-crossing penalties on some cores; keep bit-level phases grouped together and verify wins with `criterion` or Nsight.
- **Document non-obvious bit invariants:** Whenever a bitwise trick trades readability for measured speed, include a 1–2 line comment stating the invariant and benchmark justification ([code-style.md 2.4](code-style.md#24-comments-on-contracts-and-deviations)).
