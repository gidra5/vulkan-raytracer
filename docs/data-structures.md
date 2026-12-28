# Data Structures Catalog

Dedicated reference catalog of high-performance CPU and GPU data structures organized by access pattern and problem domain. Consult this catalog after modeling or profiling identifies a concrete bottleneck ([performance.md 1.1](performance.md#11-measure-first-hypothesis-driven-optimization-loop)). For algorithmic/execution patterns (LUTs, SIMD layouts, GPU micro-optimizations, concurrency, bitwise/SWAR, virtualization, and cache theory), see [Performance Techniques](performance-techniques.md).

Prerequisites: [Performance Engineering Guidelines](performance.md), [Performance Analysis Model](performance-model.md), and [Code Style & Structural Guidelines](code-style.md) ([1.2 KISS](code-style.md#12-kiss-and-least-accidental-complexity), [1.4 Native-first](code-style.md#14-native-first-and-minimal-dependencies), [4.2 Two-tier discipline](code-style.md#42-two-tier-discipline-systemhot-path-vs-domainapp-code)).

---

## Quick Index by Problem / Access Pattern

| If You Need... | Consult Section |
| --- | --- |
| Resizable arrays, inline lists, dense-sparse sets, or compact bitsets | [1. Linear Containers, Dynamic Lists & Bitsets](#1-linear-containers-dynamic-lists--bitsets) |
| Fixed-memory wrap-around buffers, staging rings, or sliding history | [2. Cyclic / Ring Buffers](#2-cyclic--ring-buffers) |
| Per-frame arenas, handle-safe pools, or CPU/GPU sub-allocators | [3. Arenas, Slot Maps & Allocators](#3-arenas-slot-maps--allocators) |
| Traversal stacks, lock-free queues, heaps, indexed priority queues, or timers | [4. Stacks, Queues, Priority Queues & Heaps](#4-stacks-queues-priority-queues--heaps) |
| Key-value lookups, hash maps, balanced BSTs, B-trees, or skip lists | [5. Maps, Search Trees (BST / B-Tree) & Associative Lookups](#5-maps-search-trees-bst--b-tree--associative-lookups) |
| Prefix sums, sparse tables, Fenwick/BIT, segment trees, binary lifting, or CDF sampling | [6. Range Queries, Aggregations & Tree Queries](#6-range-queries-aggregations--tree-queries) |
| Prefix lookup (tries/ART), substring search, suffix trees/arrays, or LCP/LCS | [7. Strings, Prefixes & Substring Indexes](#7-strings-prefixes--substring-indexes) |
| BVHs, quadtrees/octrees, SVDAGs, $k$-d/R-trees, SDF/voxel grids, or inverse BVHs | [8. Spatial Trees, Volumetric Grids & Visibility Indexes](#8-spatial-trees-volumetric-grids--visibility-indexes) |
| Connected components (Union-Find/DSU), flat graphs (CSR), mesh topology, intervals, or ropes | [9. Graphs, Connectivity (Union-Find), Topology, Intervals & Ropes](#9-graphs-connectivity-union-find-topology-intervals--ropes) |
| Lock-free conflict-free multi-producer state merging | [10. CRDTs (Conflict-Free Replicated Data Types)](#10-crdts-conflict-free-replicated-data-types) |
| Sub-linear negative-lookup filters or constant-memory P99/frequency sketches | [11. Probabilistic Filters & Streaming Sketches](#11-probabilistic-filters--streaming-sketches) |

---

## 1. Linear Containers, Dynamic Lists & Bitsets

| Container | Access | Append / Delete | Pointer Stability | Best For | Avoid When |
| --- | --- | --- | --- | --- | --- |
| **Reusable `Vec<T>`** | $O(1)$ | $O(1)$ amortized; `swap_remove` $O(1)$ unordered (zero alloc after `clear()`) | No (realloc moves) | Default container everywhere; pre-`with_capacity` on hot paths | Need stable pointers across growth or ordered mid-deletes |
| **Small-Buffer `SmallVec` / Inline Array** | $O(1)$ | Zero heap alloc for $N \le K$ | No | Short per-item lists (triangle neighbors, 1–4 light links, shader bindings) | Large `T` or oversized $K$ bloating parent struct & cache lines |
| **Segmented / Chunked Vector** | $O(1)$ (bit-shift + mask on $2^k$ chunks) | $O(1)$ (never copies existing elements!) | **Yes** | Append-only pools/arenas needing stable addresses and zero reallocation latency spikes | Need one contiguous `&[T]` slice for FFI/GPU upload |
| **Dense-Sparse Set** | $O(1)$ | $O(1)$ insert/delete | Dense indices shift on delete | Active entity subsets, ECS components, dirty-object lists with dense hot iteration | Huge sparse key ranges with very few live entries |
| **Gap Buffer / Unrolled List** | $O(1)$ at cursor / $O(\sqrt{N})$ | $O(1)$ local edit / $O(\sqrt{N})$ | No | Localized sequential edits in medium-sized sequences (beats `LinkedList` by cache locality) | Random global edits on multi-MB sequences (use a Rope, Sec. 9) |
| **Flat Bitset (`Vec<u64>`)** | $O(1)$ | $O(1)$ | — | Dense membership, dirty flags, visibility masks; iterate set bits in $O(\text{popcnt})$ via `trailing_zeros()` + `w &= w - 1` | Very sparse sets across huge ID ranges ($>10^7$ IDs, < 0.1% full) |
| **Hierarchical Bitset / Roaring Bitmap** | $O(1)$–$O(\log_{64} N)$ | Fast | — | Skipping huge empty spans (64-way summary bit levels) or sparse/clustered integer ID sets | Tiny fixed sets where one `u64` suffices |

---

## 2. Cyclic / Ring Buffers

Fixed-capacity circular buffers providing $O(1)$ push/pop with zero allocation and predictable cache lines.

| Variant | Key Mechanism | Best For | Pitfall / Guardrail |
| --- | --- | --- | --- |
| **Power-of-Two Monotonic Index Ring** | Store monotonically increasing `u64`/`usize` `head` & `tail`; index via `idx & (cap - 1)`; `len = tail.wrapping_sub(head)` | General queues, input history, telemetry, deferred-destruction rings | Uses all `cap` slots (no wasted sentinel slot); `cap` must be a power of two |
| **Virtual-Memory Mirrored Ring Buffer** | Map the same physical OS pages to two adjacent virtual ranges (`mmap`/`VirtualAlloc2`) | Streaming byte parsers, IPC/audio buffers needing one contiguous `&[u8]` across wrap-around | Capacity must be a multiple of OS page/allocation granularity (4 KiB / 64 KiB) |
| **GPU Frame-in-Flight Staging / Uniform Ring** | Partition one persistently mapped `HOST_VISIBLE` buffer into `N` frame slices guarded by timeline semaphores | Per-frame uniforms, dynamic uploads, GPU→CPU timestamp/diagnostic readbacks | Wait on timeline slot `frame - N` before overwriting; align to `minUniformBufferOffsetAlignment` |
| **Sliding Temporal History Ring** | `history[frame_idx % K]` holding prior frames' motion/radiance/stats | Temporal accumulation, ReSTIR history, rolling P99/variance windows | Explicitly invalidate on camera cut, resize, or scene reload |

---

## 3. Arenas, Slot Maps & Allocators

| Structure / Allocator | Alloc / Free | Fragmentation | Memory Reuse | Best For | Avoid When |
| --- | --- | --- | --- | --- | --- |
| **Linear / Bump Frame Arena** | $O(1)$ (pointer add; **bump-down** aligns via `& !(align - 1)`) | Zero | Bulk reset at frame/scope end | Per-frame CPU scratch, render-graph compilation temps, GPU staging rings | Mixed long-lived individual lifetimes |
| **LIFO Scoped Scratch Stack** | $O(1)$ push/rollback watermark | Zero | Nested scope exit | Recursive/nested CPU passes (scene traversal, culling, command recording) | Non-LIFO lifetimes |
| **Pool / Slab / Intrusive Free-List** | $O(1)$ | Zero (fixed size) | Immediate per slot | Fixed-size objects (command buffers, descriptors, BVH nodes, physics contacts) | Variable-size allocations |
| **Generational Arena / Slot Map (`HopSlotMap`)** | $O(1)$ | Low (`HopSlotMap` skips dead runs) | Immediate w/ generation bump | Safe handle-indexed CPU/GPU resources (`{ index: u32, gen: u32 }`) without ABA / use-after-free | Pure append-only or single contiguous-slice requirements |
| **TLSF / `OffsetAllocator`** | Bounded $O(1)$ worst-case | Very low (< ~5% typical) | Immediate w/ coalescing | **General GPU buffer/heap sub-allocation** (dynamic meshes, TLAS/BLAS scratch, textures) | Static allocations that never free |
| **Buddy Allocator** | $O(\log(\text{max}/\text{min}))$ | Power-of-2 internal rounding (up to 50%) | Fast XOR coalescing | Power-of-two GPU memory blocks, tiled texture pages | Arbitrary non-power-of-two sizes (TLSF wastes far less) |
| **Render-Graph Transient Aliased Heap** | Compile-time interval coloring | Minimal (shares physical memory across passes) | Same frame across disjoint `[birth, death]` | Transient G-buffers, radiance/denoiser ping-pong targets (cuts peak VRAM 30–60%) | Persistent cross-frame history targets (must emit aliasing barrier + discard load op) |

---

## 4. Stacks, Queues, Priority Queues & Heaps

### 4.1 Stacks & recursion elimination

| Stack Variant | Memory / Register Cost | Best For | Pitfall / Guardrail |
| --- | --- | --- | --- |
| **Explicit Fixed-Capacity Array Stack** | `N * size_of::<T>()` inline (e.g., 32–64 for BVH) | CPU BVH/tree traversal, render-graph DFS (zero call-frame overhead) | Never index a large local array dynamically in a register-tight GPU shader (triggers local-memory DRAM spills!) |
| **GPU Short-Stack + Restart Trail (Laine / Áfra / CWBVH)** | **4–5 entries** in registers + 1 `u64` bit-trail | Compute GPU traversal of wide BVHs (BVH4/8/CWBVH) without local-memory spills | Slight re-traversal ALU cost on rare short-stack underflows |
| **Stackless / Parent-Pointer / LDS-Spilled Stack** | $O(1)$ regs (stackless) or `groupshared` LDS | Extreme VGPR-pressure shaders, shadow rays, or low-LDS compute passes | Watch LDS occupancy caps and revisits |

### 4.2 Queues, deques & schedulers

| Queue / Scheduler | Operations | Contention & Cache Profile | Best For | Avoid When |
| --- | --- | --- | --- | --- |
| **Lock-Free SPSC Bounded Ring (Cached Head/Tail)** | $O(1)$ wait-free; **zero RMW atomics** (Acquire/Release only) | Pad `head` & `tail` to separate 64B cache lines; cache peer index locally to avoid cache-line bouncing | 1-to-1 pipelines (Input→Sim, Sim→Render, Worker→Telemetry) | Multi-producer or multi-consumer |
| **Bounded MPSC / MPMC (Vyukov Sequence Ring)** | $O(1)$ lock-free (`fetch_add` ticket + per-slot sequence) | Fixed memory, ABA-free, contiguous ring | Bounded job queues, asset completion queues, event buses | Unbounded dynamic queues (apply backpressure instead) |
| **Chase-Lev Work-Stealing Deque** | Owner: $O(1)$ LIFO (cache-warm); Thief: $O(1)$ FIFO (load balance) | Minimal contention between owner `bottom` and thief `top` | Fork-join CPU parallelism (`rayon`, parallel BVH/physics) | Strict global FIFO fairness |
| **Hierarchical Timing Wheel** | $O(1)$ insert, cancel, and tick | Nested circular bucket arrays (frame / sec / min tiers) | Frame-delayed GPU resource retirement, animation/streaming timers | Sparse timestamps spanning huge ranges without coarse ticks |
| **GPU Append/Consume & Indirect Queues** | Subgroup-aggregated atomic add → `vkCmdDispatchIndirect` | Zero CPU readback to size next dispatch | Wavefront path tracing ray queues, GPU culling (`vkCmdDrawIndirectCount`) | Naive per-thread global `atomicAdd` or non-portable persistent queues |

### 4.3 Regular & indexed priority queues / heaps

| Priority Queue / Heap | Push | Pop Min/Max | Peek | Decrease/Update Key & Delete by ID | Best For | Avoid When |
| --- | --- | --- | --- | --- | --- | --- |
| **Binary Heap (`std::collections::BinaryHeap`)** | $O(\log N)$ | $O(\log N)$ | $O(1)$ | $O(N)$ scan (no index map) | Simple priority queues when keys never change after push | Need key updates or large hot priority queues |
| **$d$-ary Heap ($d = 4$ or $8$)** | $O(\log_d N)$ | $O(d \log_d N)$ | $O(1)$ | $O(N)$ without index map | **Faster drop-in replacement for binary heap** (half the height, children fit in one 64B cache line; 1.5×–2× faster!) | Need fast arbitrary key updates without handle tracking |
| **Indexed Priority Queue (Indexed $d$-ary Heap)** | $O(\log_d N)$ | $O(d \log_d N)$ | $O(1)$ | **$O(\log_d N)$** via parallel `pos_in_heap[id]` array! | **Dijkstra / A\*, Kinetic Data Structures (KDS) events, dynamic LOD / virtual-page streaming priority, mesh decimation (QEM edge collapse)** | Static priorities (saves the extra index-map writes) |
| **Min-Max Heap (Dual-Ended PQ)** | $O(\log N)$ | $O(\log N)$ **both min & max** | **$O(1)$ both** | $O(\log N)$ w/ index map | Fixed-size top-$K$ / bottom-$K$ buffers, bounded eviction queues needing instant min & max access in one flat array | Single-ended PQ suffices |
| **Radix Heap** | $O(1)$ | Amortized $O(\log C)$ | $O(1)$ | $O(1)$ amortized (monotone) | Monotone integer priorities (Dijkstra distances, sorted event times, ray buckets) via XOR `leading_zeros` buckets | Non-monotone priorities (keys decreasing below last popped) |
| **Pairing / Fibonacci Heap** | $O(1)$ | $O(\log N)$ amortized | $O(1)$ | $O(1)$ amortized (`merge` also $O(1)$!) | Algorithms dominated by heap merges or extreme decrease-key ratios on huge graphs | Typical CPU workloads—pointer chasing makes **Indexed 4-ary Heap** faster in practice almost every time! |

---

## 5. Maps, Search Trees (BST / B-Tree) & Associative Lookups

| Structure | Lookup | Insert / Delete | Ordered / Range | Cache & Memory Profile | Best For | Avoid When |
| --- | --- | --- | --- | --- | --- | --- |
| **Direct-Indexed Array / Slot Map** | $O(1)$ (1 bounds check + load) | $O(1)$ | Index order | Optimal (zero hashing) | Dense integer IDs, material/mesh/pass handles (**always try first!**) | Sparse arbitrary keys |
| **Linear Scan (`&[(K, V)]`)** | $O(N)$ (branchless SIMD) | $O(1)$ / $O(N)$ | None | L1-resident, zero hash overhead | Tiny maps ($N \le 16$: descriptor bindings, material buckets) | $N > \sim 24$ |
| **Sorted Slice + Binary / Eytzinger Search** | $O(\log N)$ | $O(N)$ rebuild | **Yes** | Contiguous; **Eytzinger (BFS) layout** puts hot top levels in L1 & enables branchless search + prefetch | Static/read-only ordered tables, range queries, interpolation search on uniform keys | Frequent dynamic inserts/deletes |
| **SwissTable (`std::HashMap` / `hashbrown`)** | $O(1)$ avg (16-way SIMD probe) | $O(1)$ amortized | No | 1 control byte/slot, 87.5% load factor; use `FxHash`/`ahash`/`wyhash` on **trusted internal keys** (2×–4× faster) | General dynamic unordered maps | Untrusted external input with non-crypto hash (HashDoS!) |
| **Perfect Hash Table (PHF / CHD / PTHash)** | $O(1)$ worst-case (0 collisions) | Static | No | Minimal footprint | Static keyword, config, or shader-intrinsic tables | Dynamic keys |
| **B-Tree (`std::collections::BTreeMap`)** | $O(\log_B N)$ | $O(\log_B N)$ | **Yes** | High fanout ($B \approx 12$) packs keys into cache lines (**beats pointer BSTs 3×–4× on modern CPUs!**) | Default ordered maps, range scans, free-block size tables | Unordered point lookups (SwissTable wins) |
| **Balanced BSTs (AVL, Red-Black, Treap, Splay)** | $O(\log N)$ | $O(\log N)$ | **Yes** | Pointer-heavy (1 node = 1 cache miss) | **Order-statistic trees** (`rank`/`kth`), **Treaps** ($O(\log N)$ `split`/`join` & implicit dynamic arrays), **Splay trees** (working-set locality), or **persistent functional BSTs** | General in-memory ordered maps (`BTreeMap` wins cleanly on cache locality) |
| **Skip List** | $O(\log N)$ expected | $O(\log N)$ expected | **Yes** | Multi-level forward pointers (cache-unfriendly) | **Lock-free concurrent ordered maps** (far simpler to make lock-free than balanced BSTs/B-trees) | Single-threaded ordered maps (`BTreeMap` wins) |
| **GPU Hash Table (Linear Probing / Cuckoo)** | $O(1)$ warp-friendly | Atomic CAS insert | No | Flat SSBO, 50–70% load factor | GPU world-space radiance caching, vertex dedup, sparse brick lookup | Unbounded dynamic resize mid-kernel (pre-size + overflow counter) |

---

## 6. Range Queries, Aggregations & Tree Queries

### 6.1 Array & grid range structures

| Data Structure | Range / Point Query | Point Update | Range Update | Space | Best For & Hardware Profile |
| --- | --- | --- | --- | --- | --- |
| **1D Prefix Sum** | $O(1)$ sum; $O(\log N)$ CDF binary search | $O(N)$ rebuild | $O(N)$ | $O(N)$ | Static arrays, 1D CDFs |
| **2D Summed-Area Table (SAT)** | $O(1)$ rect sum (4 taps) | $O(WH)$ rebuild | — | $O(WH)$ | Variable-radius box filters (DoF, blurs, env regions); guard against FP32 cancellation via mean-shift / `f64` / `u64` fixed-point |
| **Difference Array** | $O(N)$ finalize via prefix sum | $O(1)$ | **$O(1)$** (`d[l]+=v; d[r+1]-=v`) | $O(N)$ | Batched offline range additions/interval coverage counts |
| **Sparse Table** | **$O(1)$** (idempotent ops: `min`, `max`, `gcd`, `&`, `\|`) | Static | — | $O(N \log N)$ | Static RMQ, **$O(1)$ Euler-Tour LCA**, **$O(1)$ Suffix-Array LCP range min** (Sec. 7) |
| **Disjoint Sparse Table** | **$O(1)$** (any associative monoid: `+`, `*`, matrices) | Static | — | $O(N \log N)$ | Static non-idempotent range queries where `1` combine op beats Segment Tree's $O(\log N)$ |
| **Fenwick Tree / Binary Indexed Tree (BIT)** | $O(\log N)$ prefix sum; **$O(\log N)$ binary-lifting CDF search** | $O(\log N)$ | $O(\log N)$ (dual BIT) | **$O(N)$** (1 flat array!) | Tiny footprint, ultra-low constant factor (L1-friendly); dynamic 1D weighted sampling, dynamic inversions/order stats, 2D BIT |
| **Segment Tree (Iterative Bottom-Up)** | $O(\log N)$ any monoid | $O(\log N)$ | $O(\log N)$ w/ lazy propagation | $2N$ (`4N` w/ lazy) | Arbitrary mutable associative range queries (`min`/`max`/sum/AABB merge); **Persistent Segment Tree** adds $O(\log N)$ historical range/$k$-th queries |
| **Sqrt / Chunked Decomposition** | $O(\sqrt{N})$ | $O(1)$ or $O(\sqrt{N})$ | $O(\sqrt{N})$ | $O(N)$ | Simple cache-linear blocks; maps cleanly to 2-level SIMD/GPU reductions |
| **Hierarchical Mip / Hi-Z Pyramid** | $O(1)$ per level | $O(\log \max(W,H))$ | — | $\frac{4}{3}WH$ | Min/max depth culling, SSRT acceleration, auto-exposure luminance |

### 6.2 Tree path & ancestor query structures (Binary Lifting, Euler Tour, HLD)

| Tree Structure | Build / Space | Query Complexity | Supports Mutations? | Mechanism & Best For |
| --- | --- | --- | --- | --- |
| **Binary Lifting (Jump-Pointer Sparse Table on Trees)** | $O(N \log N)$ | **$O(\log N)$** $k$-th ancestor, **LCA**, and path aggregate (`min`/`max`/sum/transform) | Static (or append-only leaf inserts!) | Precompute `up[k][v]` = $2^k$-th ancestor of `v` (and optional `agg[k][v]` over the $2^k$-edge jump) — the direct tree analogue of a Sparse Table; simple flat table, ideal for hierarchy/scene-graph/BVH ancestor & path queries |
| **Euler Tour + Sparse Table RMQ** | $O(N \log N)$ | **$O(1)$ LCA**; subtree queries reduced to contiguous array ranges! | Static (or **Euler Tour + Fenwick/Segment Tree** for $O(\log N)$ subtree updates!) | Flattens a tree into DFS entry/exit arrays `[tin[v], tout[v])` so any subtree sum/min/update becomes a standard 1D range query |
| **Heavy-Light Decomposition (HLD)** | $O(N)$ | $O(\log^2 N)$ (or $O(\log N)$ w/ Fenwick) path query **and path update** | **Yes** (mutable weights & edges) | Decomposes tree into heavy chains mapped onto a Segment/Fenwick tree; handles dynamic mutable path aggregates across scene/skeleton/BVH trees |

### 6.3 Discrete probability / many-light sampling structures

| Structure | Sample Cost | Update / Build | Spatial Awareness | Best For |
| --- | --- | --- | --- | --- |
| **Vose's Alias Table** | **$O(1)$** (1 uniform draw + 1 branch) | $O(N)$ build ($8N$ bytes) | Global only | Static HDR environment maps, fixed light sets, ReSTIR candidate seeding |
| **Fenwick Tree (BIT) CDF** | $O(\log N)$ downward bit-walk (binary lifting) | $O(\log N)$ point update | Global only | Dynamically changing 1D weight tables (CPU; causes warp divergence on GPU) |
| **Light BVH** | $O(\log M)$ tree walk | Fast GPU refit (< 1 ms) | **Yes** (distance + orientation + power) | Thousands–millions of dynamic emissive area lights |
| **ReSTIR Reservoirs** | $O(1)$ candidates + spatiotemporal reuse | Zero global tree build | **Yes** (learns local visibility) | Real-time many-light direct lighting & GI (often seeded by Alias Table / Light BVH) |

---

## 7. Strings, Prefixes & Substring Indexes

Structures for hierarchical asset/config/shader path lookup, multi-pattern scanning, substring queries, and Longest Common Prefix / Substring (LCP / LCS) problems.

| Structure | Build | Query | Space | Best For | Avoid When |
| --- | --- | --- | --- | --- | --- |
| **Trie (Prefix Tree)** | $O(\sum |s|)$ | $O(|q|)$ prefix/exact lookup | High if uncompressed | Autocomplete, small-alphabet prefix sets | Large sparse string sets (use Compressed Radix/ART) |
| **Compressed Radix Tree (Patricia) & Adaptive Radix Tree (ART)** | $O(\sum |s|)$ | **$O(|q|)$** key-length (independent of $N$!) | Compact (**ART** adapts node widths 4/16/48/256 for L1/L2 cache!) | Hierarchical asset paths, shader `#include` graphs, config keys, lexicographic prefix scans | Short random integer keys (SwissTable/direct array wins) |
| **Double-Array Trie** | Offline build | $O(|q|)$ (2 flat integer arrays) | Compact static | Static high-speed lexer / keyword / command dictionaries | Dynamic inserts/deletes |
| **Suffix Tree (Ukkonen)** | $O(N)$ online | **$O(M)$** substring search, **LCS** of $K$ strings, longest repeated substring | **Heavy** (~20–60 bytes/char, pointer-chasing) | Streaming online suffix queries or theoretical linear-time multi-string ops | Memory- or cache-constrained systems (use Suffix Array + LCP!) |
| **Suffix Array + LCP Array + Sparse Table** | $O(N)$ (**SA-IS** + **Kasai's LCP**) | $O(M \log N)$ / $O(M + \log N)$ search; **$O(1)$ arbitrary LCP** via Sparse Table RMQ; **$O(N)$ Longest Common Substring (LCS)** | **Compact** (4–8 bytes/char, 2 contiguous `u32` arrays!) | **Cache-friendly practical replacement for Suffix Trees:** large shader/log/symbol search, binary asset/mesh diffing, compression dictionaries, multi-string LCS | Tiny strings or single-pattern one-off search (use SIMD `memmem`/Two-Way) |
| **Aho–Corasick Automaton** | $O(\sum |p_i|)$ | **$O(N + Z)$** simultaneous multi-pattern scan ($Z$ = matches) | Trie + failure links | Scanning source/shaders/logs for many keywords/directives in one linear pass | Single pattern (KMP / Boyer–Moore–Horspool / SIMD `memchr` is simpler) |
| **Rolling Hash (Rabin–Karp / Polynomial)** | $O(N)$ | $O(1)$ window slide; $O(N \log N)$ probabilistic LCS via binary search on length | $O(N)$ | Content-defined chunking, fast asset/block deduplication, rolling duplicate detection | Need zero-collision worst-case guarantees without double-hashing or exact verify |

**How Suffix Array + LCP solves LCP & LCS cleanly:**
- **LCP of any two suffixes `sa[i]` and `sa[j]` ($i < j$):** Equals $\min_{k \in [i, j)} \text{lcp}[k]$, answered in **$O(1)$** using a **Sparse Table** (Sec. 6.1) built over the `lcp` array!
- **Longest Common Substring (LCS) of $K$ strings:** Concatenate with unique sentinels (`s1 #1 s2 #2 ...`), build Suffix Array + `lcp`, and slide a two-pointer window containing at least one suffix from each string—the maximum window minimum of `lcp` (maintained in $O(1)$ via a monotonic deque) is the exact LCS in $O(N)$ total time!

---

## 8. Spatial Trees, Volumetric Grids & Visibility Indexes

### 8.1 Primary spatial acceleration structures

| Structure | Build Time | Query / Traversal | Memory | Best For | Avoid When |
| --- | --- | --- | --- | --- | --- |
| **HWRT TLAS + BLAS (`VK_KHR_acceleration_structure`)** | Fast (driver/GPU) | Hardware RT-core accelerated | Driver-managed (compact static BLAS!) | Primary/secondary triangle ray tracing on RT-capable GPUs | Non-triangle analytic/SDF geometry where custom traversal beats AABB shaders |
| **SAH-BVH / SBVH** | Moderate–Slow (CPU/offline) | Highest traversal quality | Compact | Static/reference CPU raytracer, differential verification baseline | Per-frame dynamic rebuilds on large meshes |
| **Wide Compressed BVH (BVH4 / BVH8 / CWBVH)** | Build binary → collapse | Shallow tree, SIMD-friendly, minimal DRAM fetch | Very compact (quantized child AABBs) | Software/compute GPU ray tracing & CPU SIMD traversal | Scenes without compute ray-tracing path |
| **LBVH / HLBVH / PLOC++ / H-PLOC** | Ultra-fast parallel GPU build | LBVH: fair; **PLOC++/H-PLOC: near-SAH** | Compact | Dynamic compute BVHs, Light BVHs, particle/SDF primitive BVHs | Tiny static scenes where simple SAH suffices |
| **Quadtree / Octree (Linear Morton & Loose)** | $O(N \log R)$ (Morton sort) | $O(\log R)$ point/region/frustum/DDA; **Loose ($2\times$ bounds)** inserts moving objects in $O(1)$ without straddling splits | Compact when pointerless (Morton hash / flat array) | 2D terrain/VSM page tables (quadtree), 3D sparse voxels/LOD/culling (octree), dynamic broadphase (loose octree) | Skewed/non-uniform triangle soups (BVH adapts far better to tight AABBs) |
| **64-Tree ($4\times 4\times 4$ Bitmask Tree)** | Fast parallel Morton/bottom-up | Half the depth of octrees; 1 `u64` child mask per node (`trailing_zeros` / `popcnt`) | Very compact, minimal pointer chasing | Primary & secondary voxel ray tracing, destructible/procedural voxel scenes | Per-frame deforming triangle meshes |
| **SVO / SVDAG / HashDAG / SSVDAG** | Offline or GPU merge (**HashDAG**: live edits) | Fast hierarchical bitmask DDA | **10×–100× compression** via identical/mirrored subtree deduplication | Ultra-high-res static or live-editable voxel geometry & baked shadow/visibility volumes | Smooth animated deforming meshes (store geometry DAG separately from attributes) |
| **Uniform / Multi-Level Grid & Spatial Hash Grid** | $O(N)$ trivial | $O(1)$/voxel DDA or $O(1)$ spatial hash | High if dense; compact when hashed | Uniform particles, coarse empty-space skipping, world-space radiance hash grids, broadphase neighbors | High density variance without multi-level/LOD cells |
| **Sparse 3D Brickmap / Clipmap / NanoVDB** | Fast per-brick dirty / toroidal scroll / VDB build | 1 indirection + trilinear tap (brickmap/clipmap) or shallow 3–4 level GPU tree (**NanoVDB**) | Proportional to surface area $O(R^2)$ or fixed clipmap budget | Global Distance Fields, sparse SDFs, VXGI 6-face radiance clipmaps, huge sparse volumes | Small local meshes where a dense $64^3$ 3D texture is simpler |
| **$k$-d Tree / Ball Tree / VP-Tree** | $O(N \log N)$ | $O(\log N)$ $k$-NN & radius search | Compact ($k$-d: flat heap array) | Photon mapping, irradiance probe lookup, point-cloud / Gaussian splatting neighbor queries | Frequently moving primitives (use BVH or spatial hash) |
| **R-Tree / R\*-Tree** | Dynamic balanced insert/delete | $O(\log_B N)$ box overlap & range | High fanout, cache-friendly | Dynamic overlapping 2D/3D regions, world streaming tiles, spatial databases | Primary ray tracing (BVH SAH splits beat R-tree overlap) |
| **SAP / Dynamic AABB Tree** | $O(N)$ incremental | Fast pair-overlap queries | Low | Rigid-body physics broadphase | Deep ray-casting (BVH wins) |

### 8.2 Inverse BVH & visibility-change invalidation indexes

Standard BVHs index *scene geometry* to answer "what does this ray hit?" When caching visibility across frames, use a **reverse spatial index** answering *"object $M$ moved from $B_{\text{old}}$ to $B_{\text{new}}$—which cached queries, probes, shadow pages, or rays changed visibility?"*

| Structure | Indexed Entities | Query Input | Complexity | Best For | Pitfall / Guardrail |
| --- | --- | --- | --- | --- | --- |
| **Inverse / Query-Space BVH** | **Cached queries** (ray-segment AABBs, light frusta, probe influence volumes, VSM shadow-page frusta) | Moving object's union bounds $B_{\text{old}} \cup B_{\text{new}}$ | $O(\log Q + k)$ ($k$ = invalidated entries) | Selective invalidation of cached rays, irradiance probes, reflection captures, and VSM pages | Long diagonal rays have bloated AABBs—split long segments or test oriented shafts/capsules in leaves; always query **both** $B_{\text{old}}$ (unoccluded) and $B_{\text{new}}$ (occluded) |
| **VSM Dirty-Page Quadtree / Clipmap** | $128\times 128$ cached shadow pages | Projected $B_{\text{old}} \cup B_{\text{new}}$ of moving casters | $O(\text{touched pages})$ | High-res cached shadows without redrawing static geometry | Separate static vs. dynamic caster layers so swaying foliage does not thrash static pages |
| **Kinetic Data Structures (KDS)** | Geometric certificates (separating planes / axis-order inequalities) in an **Indexed PQ** (Sec. 4.3) | Trajectories / velocities | $O(\log N)$ only when a certificate fails | Exact visibility/ordering under smooth motion with rare topological flips | High churn under chaotic motion or frequent collisions |
| **Shaft Culling & Portal-Cell PVS** | Convex shaft hulls or cell-to-cell portal graphs | Candidate occluders / camera cell | Fast plane rejection | Indoor architectural scenes, area-light visibility pruning | Requires portal authoring or offline PVS bake |

---

## 9. Graphs, Connectivity (Union-Find), Topology, Intervals & Ropes

| Data Structure | Core Operations & Complexity | Memory / Cache Profile | Best For | Avoid When |
| --- | --- | --- | --- | --- |
| **Disjoint Set Union (DSU) / Union-Find** | `find` & `union`: $O(\alpha(N)) \approx O(1)$ amortized (path halving + union by size/rank) | **1-array compact `Vec<i32>`** (negative = root size, non-negative = parent) | Connected components, rigid-body sleeping/constraint islands, mesh UV/triangle islands, voxel flood-fill, clustering | Arbitrary edge deletions (plain DSU is merge-only; use **Rollback DSU** without path compression for $O(1)$ LIFO undo, or Link-Cut / Euler-Tour trees for dynamic cuts) |
| **GPU Parallel Union-Find / ECL-CC** | Lock-free atomic hook + pointer-jumping compression | Flat `u32` parent SSBO | Large GPU connected components (voxel regions, segmentation, meshlet/BVH clustering) | Tiny graphs where CPU DSU finishes in microseconds |
| **CSR (Compressed Sparse Row) / Forward Star** | Neighbor scan $O(\deg(v))$, 2-pass prefix-sum build $O(V + E)$ | 2 contiguous arrays: `offsets[V+1]` + `edges[E]` (zero per-node heap allocs!) | Immutable/per-frame graphs: render graphs, vertex→face adjacency, physics contact graphs, GPU graph traversal | Frequent random edge insertions |
| **Half-Edge / Directed-Edge / Corner-Table** | $O(1)$ vertex/edge/face ring traversal | Flat index arrays (Corner-Table needs just `opposite[3T]` for manifold triangle meshes) | Mesh subdivision, LOD decimation, silhouette extraction, normal smoothing, manifold validation | Non-manifold soup or direct GPU draw buffers |
| **Interval Tree / Augmented Segment Tree** | Overlap query $O(\log N + k)$, insert/delete $O(\log N)$ | Balanced tree storing `max_end` per subtree | Render-graph `[birth, death]` transient lifetime aliasing, active animation clips, swept-time collision intervals | Static non-overlapping sorted intervals (binary search wins) |
| **Rope / Piece Table / Order-Statistic B-Tree** | Mid-insert, delete, split, concat, rank/select: $O(\log N)$ | B-tree of cache-sized contiguous chunks (256 B–4 KiB) with subtree byte/line/count weights | Large editable shader/script buffers, scene logs, undo/redo command histories, large ordered sequences | Small/read-mostly buffers (< ~16 KiB) where `Vec`/`String` or Gap Buffer wins |
| **Persistent / Copy-on-Write (CoW) Trees & HAMTs** | $O(\log_{32} N)$ lookup/update via path-copying; $O(1)$ full snapshot clone | Immutable structural sharing across versions | Multi-version scene undo/redo, lock-free immutable config/scene snapshots, time-travel debugging | Hot per-frame physics/transform arrays (double-buffered flat arrays win) |

---

## 10. CRDTs (Conflict-Free Replicated Data Types)

Data structures whose merge forms a **join-semilattice** (commutative, associative, idempotent: $a \sqcup b = b \sqcup a$, $(a \sqcup b) \sqcup c = a \sqcup (b \sqcup c)$, $a \sqcup a = a$), guaranteeing lock-free deterministic convergence across concurrent writers.

| CRDT Variant | Merge Semantics | Metadata / Memory Cost | Best For | Avoid When |
| --- | --- | --- | --- | --- |
| **Monoid / Join-Semilattice Counters (`G-Counter`, `PN-Counter`, `Max/Min`, `AABB Union`)** | Per-worker slot vector + element-wise `max` (or monoid fold) | $O(W)$ ($W$ = workers/nodes) | Lock-free parallel metrics, profiler counters, frame bounds, distributed experiment aggregation | Single-writer counters |
| **Delta-State CvRDT ($\delta$-CRDT)** | Ships only compact incremental delta mutations $\delta$ instead of full state | Low bandwidth; idempotent & order-independent merge | Async UI ↔ engine config sync, live scene-editor / multi-machine parameter replication | Hot 60–120 Hz inner simulation/render loops |
| **LWW-Register / LWW-Element-Set** | Last-Write-Wins via **Hybrid Logical Clock (HLC)** + tie-breaking writer ID | Timestamp + writer ID per field/element | Scalar scene properties, material parameters, camera/UI settings edited from multiple async sources | Concurrent edits that must compose rather than overwrite (or unsynchronized wall clocks) |
| **OR-Set (Observed-Remove Set)** | Tags every add uniquely; remove deletes only observed tags (add-wins) | Per-element tag sets + tombstones | Concurrent entity/tag/selection membership across async producers | Large dynamic sets without epoch tombstone compaction |
| **Sequence CRDTs (RGA / Fractional Indexing / Fugue)** | Deterministic total order for concurrent edits (`Fugue` minimizes interleaving) | High (tree nodes + tombstones) | Collaborative scripts, command consoles, ordered scene notes | Real-time physics/transforms/render arrays |

**Boundary rule:** Keep CRDTs strictly at the **async synchronization boundary** and flush merged deltas down into contiguous flat CPU/GPU arrays (Sec. 1) rather than storing hot render/physics state directly in tombstone-heavy CRDT graphs. When a single owner already serializes mutations, prefer a bounded command queue (Sec. 4.2) + double-buffered snapshot ([performance-techniques.md 6](performance-techniques.md#6-synchronous-threading--low-contention-synchronization)).

---

## 11. Probabilistic Filters & Streaming Sketches

Sub-linear and constant-memory structures for negative-lookup short-circuiting and continuous tail-latency / frequency telemetry.

| Structure | Operations & Memory | Accuracy / Trade-off | Best For | Avoid When |
| --- | --- | --- | --- | --- |
| **Bloom / Cuckoo / Xor & Ribbon Filters** | $O(1)$ membership (~9 bits/key static **Xor/Ribbon**; ~10–14 bits/key **Bloom/Cuckoo**) | **Zero false negatives**, tunable low false-positive rate (e.g., 1%); Cuckoo supports deletes, Xor/Ribbon are static | Short-circuiting negative lookups before disk/VRAM/hash probes (shader/asset caches, sparse voxel/brick existence checks) | Need exact membership or value retrieval without a backing store |
| **HDR Histogram / DDSketch / $t$-Digest** | $O(1)$ record, bounded few-KiB footprint; **DDSketch** merges across threads/nodes cleanly | Guaranteed relative error across wide dynamic range (1 µs–10 s) | Continuous **P50 / P95 / P99 / P99.9** frame-time and GPU pass telemetry ([rendering-performance.md 2.2](rendering-performance.md#22-rendering-specific-metrics-catalog)) without unbounded sample vectors | Small offline benchmark runs where keeping exact raw samples is cheap |
| **Count-Min Sketch / HyperLogLog** | $O(1)$ update/query, fixed KiB memory | Bounded overestimate (CMS) / ~1–2% cardinality error (HLL) | Streaming hot-material / hot-shader frequency tracking or distinct ray/page counts | Exact accounting or small bounded ID domains (use a flat counter array) |
