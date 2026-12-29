# Performance Engineering Guidelines

Project-agnostic quantitative methodology for modeling, benchmarking, profiling, implementing, and analyzing software performance. Each guideline states a concrete, observable criterion rather than vague optimization lore. Treat these as engineering defaults—when a real constraint calls for a different compromise, record the measurement and trade-off explicitly.

Prerequisites: [Code Style & Structural Guidelines](code-style.md) (specifically [1.2](code-style.md#12-kiss-and-least-accidental-complexity), [1.5](code-style.md#15-maintenance-trade-offs-and-review-discipline), [2.4](code-style.md#24-comments-on-contracts-and-deviations), and [4.2](code-style.md#42-two-tier-discipline-systemhot-path-vs-domainapp-code)) and [Architecture & System Design Guidelines](architecture.md). For progressive analytical equations and residual diagnosis, see [Performance Analysis Model](performance-model.md). For concrete structures and optimization patterns, see [Data Structures Catalog](data-structures.md) and [Performance Techniques](performance-techniques.md).

---

## 1. Core Performance Principles & Hardware Cost Model

### 1.1 Measure-first, hypothesis-driven optimization loop
Never optimize from intuition alone, and never keep complexity that does not produce a verified improvement ([code-style.md 1.2](code-style.md#12-kiss-and-least-accidental-complexity)):
1. **Model:** Run the simplest sufficient model tier to estimate the hardware floor and expected bottleneck (2).
2. **Baseline:** Capture statistically valid baseline timings, memory usage, and output-quality metrics (3).
3. **Profile:** Localize the binding bottleneck top-down before changing code (4).
4. **Hypothesize & Change:** State the expected metric shift, apply one focused change (5), and verify correctness and output accuracy.
5. **Decide:** Keep the change only if it clears measurement noise and improves the target objective without unacceptable regressions on memory, tail latency, accuracy, or maintainability; otherwise revert.

### 1.2 Binding-bottleneck focus and regime-driven action
Optimize the **binding resource on the critical path**—speeding up an off-critical-path stage or non-binding unit produces zero wall-clock gain. Never assume upfront whether a workload is memory-bound, compute-bound, or stall-bound—**classify the binding regime from measurements first**, then act on the confirmed regime:
- **If memory / data-movement bound:** Shrink working-set size and bytes per element (quantization, SoA, hot/cold splitting), improve spatial/temporal locality (tiling, coalescing, cache-oblivious order), fuse passes to eliminate intermediate memory round-trips, or cut cache/TLB misses.
- **If compute / execution bound:** Reduce algorithmic work, replace costly operations with LUTs, bitwise/SWAR ops, or verified approximations, improve SIMD/ILP utilization, or lower precision / use specialized execution units.
- **If latency, synchronization, or divergence bound:** Expose independent concurrency/MLP/ILP, eliminate serial stalls, lock contention, or unnecessary barriers, and improve branch/lane coherence.
- **Watch for bottleneck migration:** Verify that relieving one limit does not silently shift the workload into a worse cliff (e.g., reducing ALU count at the cost of register spills or cache thrashing).

### 1.3 Multi-objective Pareto discipline
Performance is rarely a single scalar. Evaluate candidate designs across **four default trade-off axes**:
1. **Execution time & pacing** (median, P95/P99/P99.9 latency, throughput).
2. **Output quality / numerical accuracy** (domain error metrics and tail outliers).
3. **Memory footprint** (peak resident and transient memory).
4. **Engineering & build cost** (code complexity, portability, compile time).

*(Add a fifth axis—**power & energy per operation**—only when optimizing thermals, battery, or datacenter efficiency; see [performance-model.md 8](performance-model.md#8-optional-extensions-deferred).)*

### 1.4 General hardware cost checklist
Account explicitly for these ten hardware costs when designing or reviewing any hot subsystem:

| Hardware Cost | Concrete Observable Metric | Primary Failure Mode |
| --- | --- | --- |
| **1. Memory usage** | Peak resident & transient bytes | OOM, paging/swapping cliff |
| **2. Memory bandwidth** | Achieved cache/DRAM/interconnect GB/s vs. sustained ceiling | Bandwidth-bound loops stalling on memory transfers |
| **3. Memory traffic** | Bytes moved per item/op, L1/L2/LLC hit rates, line utilization | Scattered AoS loads, uncoalesced accesses, redundant copies |
| **4. Utilization** | Active core / execution-pipe % vs. peak | Idle hardware from starvation, barriers, or tiny batches |
| **5. Throughput** | Items/s, ops/s, requests/s | Algorithmic inefficiency ($O(N^2)$ scans, poor indexing, wasted work) |
| **6. Latency** | End-to-end latency, P99/P99.9 tail, queue & submission delay | Deep queues, synchronous stalls, blocking I/O |
| **7. Parallelization** | Speedup vs. thread/worker count, active SIMD/lane efficiency | Serial bottlenecks, tiny tasks, load imbalance |
| **8. Synchronization** | Barrier/fence/lock wait time, contention, pipeline bubbles | Over-strict barriers, coarse locks, false sharing |
| **9. Concurrency width** | Active in-flight requests/tasks vs. latency-hiding requirement | Insufficient MLP/ILP, register spills, oversized scratch per task |
| **10. Runtime / API overhead** | Time in OS calls, allocator locks, dispatch, or driver plumbing | Per-item API churn, unbatched calls, cold caches |

---

## 2. Progressive Analytical Modeling Discipline

Use the **model routing rule** and **conservative hardware execution ladder** in [Performance Analysis Model](performance-model.md) rather than running deep models upfront:
- **Pick only the model you need:** Use an independent sub-model alone for relative/offload/caching/tail comparisons, the hardware ladder alone for known $(W, B)$ feasibility/kernel diagnosis, **Domain → Hardware** to evaluate a complex design, or **Hardware → Domain** to invert hardware ceilings into upfront budgets or pivot when $\rho \ge 0.70$ ([performance-model.md 1.1](performance-model.md#11-decision-rule-which-model-to-use)).
- **Start coarse, stop early:** Begin at **Tier 1** (1–2 min memory cliff + minimum bytes/work floor). Escalate to **Tier 2** (system DAG + single-tier Roofline), **Tier 3** (multi-tier Cache-Aware Roofline/ECM + Little's Law latency hiding), and optional **Tier 4** (in-core ISA, IPC & port pressure via `llvm-mca` / `uiCA` / `OSACA` / `uops.info` on proven core-bound hot loops) *only* when simpler tiers pass or leave an unexplained residual $\Delta T$.
- **Calibrate locally once per machine:** Measure sustained hardware ceilings empirically and store them in a gitignored `hardware-profile.toml` at the repo root ([performance-model.md 1.3](performance-model.md#13-local-hardware-profile-convention-gitignored)) rather than guessing from datasheet peaks.
- **Speed-of-Light stopping rule:** After benchmarking, compute $\rho = T_{\text{ideal\_floor}} / T_{\text{measured}}$ ([performance-model.md 7](performance-model.md#7-model-vs-measurement-residual-diagnosis)):
  - **$\rho \ge 0.70$:** Near the hardware floor—stop micro-tuning and pursue algorithmic work or data reduction.
  - **$\rho < 0.70$:** Attribute the residual $\Delta T$ to a specific broken assumption (traffic amplification, spills, stalls, or divergence) during profiling (4).

---

## 3. Benchmarking Methodology & Experimental Rigor

### 3.1 General benchmark taxonomy

| Domain | Typical Tools | What It Measures | Key Guardrail |
| --- | --- | --- | --- |
| **CPU algorithms** | `criterion` (`std::hint::black_box`) | Micro/macro latency distributions, regression deltas | Prevent dead-code elimination; test realistic cold & warm working sets |
| **CLI / end-to-end tasks** | `hyperfine`, custom harness | Wall-clock runtime, throughput, peak RSS | Warm up caches and run across multiple fresh process launches |
| **System timelines & stalls** | Tracy, OS tracers (`perf`, ETW) | End-to-end thread timelines, locks, allocations, wakeups | Keep instrumentation lightweight on hot loops |
| **Build & binary health** | `cargo build --timings`, `cargo llvm-lines`, `cargo bloat`, `cargo tree -d`, `cargo machete`, `rustc` self-profile | Clean/incremental compile times, monomorphization bloat, binary size | Track alongside runtime perf so architecture changes do not rot iteration speed |

### 3.2 Controlled execution protocol
A benchmark without environmental control measures noise, not code:
- **Build & validation hygiene:** Benchmark optimized (`--release`) builds (with `debug = true` line info only when profiling). Disable expensive debug assertions, sanitizers, and API validation layers during timed runs; run them in dedicated correctness passes.
- **Warmup & steady state:** Discard warmup iterations until caches, allocators, branch predictors, and thermal/clock states stabilize before recording samples.
- **Clock & thermal control:** Avoid battery or power-saving governors, keep OS background load quiet, lock clocks where supported, and monitor temperature/frequency so throttled runs are flagged or rejected.
- **Determinism:** Fix RNG seeds, input datasets, and configuration presets so runs are strictly repeatable.

### 3.3 Statistical rigor
- **Never judge by bare averages or single runs:** Timings are right-skewed with heavy tails. Always report **median**, **MAD or IQR**, **P95 / P99 / P99.9**, sample count $N$, and **bootstrap confidence intervals** (e.g., 95% CI).
- **Separate signal from layout noise:** Accept a claimed speedup only when confidence intervals separate cleanly across multiple independent process launches (catching OS page-layout / ASLR / cache-set variance).

### 3.4 Reproducibility manifest and automated reports
Every saved benchmark result must emit **machine-readable JSON/CSV** paired with a **reproducibility manifest** capturing:
- Git commit SHA + dirty flag, host OS, CPU/accelerator model, and driver/kernel version.
- Compiler/toolchain versions and optimization flags.
- Input dataset and configuration hashes, RNG seeds, warmup/measured iteration counts, and clock/thermal summary.
- Generate visual summary reports (distributions, stage breakdowns, Pareto plots) so regressions and trade-offs are inspectable at a glance.

---

## 4. Top-Down Profiling & Bottleneck Localization Workflow

### 4.1 Strict three-stage localization protocol
Never jump straight to assembly or inner-loop micro-tuning before isolating the bottleneck top-down:

```text
  Stage 1: Macro Timeline (Seconds / Multi-Request or Multi-Cycle)
    Goal: Classify execution as compute-thread bound, accelerator/I/O bound,
          sync/bubble bound, or runtime/API-overhead bound.
                          |
                          v
  Stage 2: Meso Subsystem & Stage (Single Cycle / Hot Phase)
    Goal: Pinpoint the top 1–2 expensive stages, locks, allocations, or API batches.
                          |
                          v
  Stage 3: Micro Core & Kernel (Instruction / Cache / Pipeline)
    Goal: CPU Top-Down Microarchitecture Analysis (TMAM: Retiring, Bad Speculation,
          Frontend, Backend -> Memory vs. Core via `perf stat --topdown` / VTune),
          IPC & LLC/TLB/branch counters, static in-core port/dependency analysis
          (`cargo-show-asm` + `llvm-mca` / `uiCA` / `OSACA` + `uops.info`), or
          accelerator kernel hardware counters.
```

### 4.2 General diagnostic signatures

| Observed Symptom | Confirming Signal / Tool | Likely Root Cause | Primary Fix Direction |
| --- | --- | --- | --- |
| Idle gaps between stages or workers | Tracy / timeline profiler gaps | Producer starvation, coarse locks, synchronous waits | Batch/async pipelines, remove blocking waits ([techniques 7](performance-techniques.md#7-asynchronous-work-pipelining--cross-queue-concurrency)) |
| High time in OS/allocator/runtime calls | Flamegraph / Tracy allocs | Per-iteration heap allocs, lock contention, unbatched syscalls | Reusable buffers, arenas, rings, batching ([data-structures 1](data-structures.md#1-linear-containers-dynamic-lists--bitsets), [2](data-structures.md#2-cyclic--ring-buffers), [3](data-structures.md#3-arenas-slot-maps--allocators)) |
| CPU Backend Memory Bound (TMAM) | `perf` / VTune high LLC/TLB miss & DRAM bound | AoS traversal, pointer chasing, false sharing, bloated structs | Flat contiguous layouts, SoA/AoSoA, slot maps, 64B padding, hot/cold split ([techniques 3](performance-techniques.md#3-memory-layouts-simd--branchless-execution)) |
| CPU Bad Speculation (TMAM) | High branch mispredictions | Data-dependent branches inside hot loops | Branchless/bitwise masks, partitioning/sorting by predicate, LUTs ([techniques 1](performance-techniques.md#1-precomputation-luts--compression), [2](performance-techniques.md#2-parallel-reductions-scans-sorting--list-updates), [9](performance-techniques.md#9-bitwise-representations-swar--hardware-bit-intrinsics)) |
| CPU Backend Core / Compute Bound (TMAM) | High retiring/port pressure or low `perf stat` IPC w/ low cache misses (`llvm-mca` / `uiCA` / `OSACA`) | Heavy arithmetic, port contention, long loop-carried $L_{\text{dep}}$ chain, scalar loops | Algorithmic reduction, break $L_{\text{dep}}$ chains (unroll accumulators), SIMD/AoSoA, LUTs, bitwise/SWAR ([techniques 1](performance-techniques.md#1-precomputation-luts--compression), [3](performance-techniques.md#3-memory-layouts-simd--branchless-execution), [9](performance-techniques.md#9-bitwise-representations-swar--hardware-bit-intrinsics)) |
| High P99/P99.9 spikes despite low median | Latency histogram / Tracy | Dynamic heap growth, lazy init/compile, lock convoy, OS page fault | Pre-allocated arenas/rings, eager warmup, lock-free queues ([data-structures 2](data-structures.md#2-cyclic--ring-buffers), [3](data-structures.md#3-arenas-slot-maps--allocators), [4.2](data-structures.md#42-queues-deques--schedulers)) |

---

## 5. Performance-Aware Implementation Discipline

Apply the two-tier style boundary from [code-style.md 4.2](code-style.md#42-two-tier-discipline-systemhot-path-vs-domainapp-code): keep cold orchestration code idiomatic and readable, while enforcing strict runtime invariants on measured hot paths.

### 5.1 Hot-path storage, allocation, and state invariants
- **Flat, contiguous, handle-indexed hot state:** Keep hot domain state in flat, contiguous, handle-indexed collections rather than pointer-linked object graphs so CPU caches, serialization, batching, and cross-boundary uploads stay direct ([data-structures.md 1](data-structures.md#1-linear-containers-dynamic-lists--bitsets), [3](data-structures.md#3-arenas-slot-maps--allocators)).
- **Zero hot-loop heap allocations:** Pre-allocate scratch `Vec`s (reuse via `clear()`), scoped/frame bump arenas, and fixed-capacity rings ([data-structures.md 2](data-structures.md#2-cyclic--ring-buffers), [3](data-structures.md#3-arenas-slot-maps--allocators)). Verify periodically with allocation tracking.
- **No accidental hidden work:** Eliminate implicit collection clones, formatting on disabled logs, hashing dense integer IDs that could index a slice directly, and redundant invariant math inside inner loops.

### 5.2 CPU implementation rules
- **Match layout to access pattern:** Use SoA/AoSoA for streaming/SIMD loops, dense arrays + generational handles for dynamic tables, and hot/cold struct splitting when inner loops read only a few fields ([performance-techniques.md 3](performance-techniques.md#3-memory-layouts-simd--branchless-execution)).
- **Eliminate false sharing:** Pad or align independently written per-thread atomics, counters, and SPSC indices to 64 bytes (`#[repr(align(64))]`) ([performance-techniques.md 6](performance-techniques.md#6-synchronous-threading--low-contention-synchronization), [data-structures.md 4.2](data-structures.md#42-queues-deques--schedulers)).
- **Work with the compiler:** Prefer slice-bounded loops or iterators that elide bounds checks cleanly; hoist loop-invariant values; use `std` bit intrinsics and power-of-two/bitmask representations where arithmetic or branching dominates ([performance-techniques.md 9](performance-techniques.md#9-bitwise-representations-swar--hardware-bit-intrinsics)); avoid `#[inline(always)]` unless profiling proves an inlining miss; inspect disassembly (`cargo-show-asm` + `llvm-mca`/`uiCA`) only on confirmed core-bound hot loops.

### 5.3 Precision, approximation, and structure selection
- **Budget numerical precision deliberately:** Promote to `f64` or compensated sums where cancellation breaks correctness; compress to narrower types (`f16`, quantized ints) only where bandwidth/storage is verified binding, and validate every approximation via differential tests against a higher-precision reference.
- **Algorithm and data structure before micro-tuning:** Consult [Data Structures Catalog](data-structures.md) and [Performance Techniques](performance-techniques.md) to pick the right asymptotic structure, cache layout, or concurrency pattern before hand-tuning instructions.

---

## 6. Performance Analysis & Regression Discipline

### 6.1 Pareto and tail-latency analysis
- Plot **quality/accuracy against cost** (time, memory, complexity) as Pareto frontiers rather than comparing single numbers in isolation.
- Analyze **P99 and P99.9 tails** separately from medians: decompose tail latency into smooth workload variation versus discrete hitches (lazy compilation, heap growth, lock stalls, page faults) because each demands a different fix ([performance-model.md 6.4](performance-model.md#64-tail-latency--variance-decomposition)).

### 6.2 Tiered verification and regression cadence

| Tier | Cadence | Checks Run |
| --- | --- | --- |
| **On save / dev** | Continuous | Fast compile check, affected unit tests, ad-hoc micro-benches |
| **Pre-commit** | Every commit | Lint/format checks, unit + fast property tests, regression corpus |
| **CI (PR)** | Every push/PR | Full workspace tests, correctness & accuracy tolerance checks, build-time & binary/dep tracking |
| **Dedicated HW / Scheduled** | Nightly / release / experiment | Clock-controlled benchmark suites, Pareto sweeps, deep profiling, mutation & extended fuzzing |

- **Never gate PRs on noisy shared-runner wall-clock timings:** Use shared CI for deterministic correctness, build-graph health, and algorithmic instruction/allocation counters; enforce strict timing regression gates on dedicated, controlled hardware.

### 6.3 Optimization hygiene and expiry review
- Whenever code deviates from the simplest straightforward implementation for performance, add a 1–2 line comment stating the measured reason ([code-style.md 2.4](code-style.md#24-comments-on-contracts-and-deviations)).
- Periodically re-benchmark historical optimizations after major compiler, runtime, or hardware changes; delete any optimization whose measured benefit has vanished ([code-style.md 1.5](code-style.md#15-maintenance-trade-offs-and-review-discipline)).
