# Performance Analysis Model

Project-agnostic analytical performance model for estimating hardware limits, diagnosing measured-vs-modeled residuals, and structuring trade-off decisions. Built around **two orthogonal axes**:
1. **Conservative Hardware Execution Ladder (Sec. 2–5):** Escalate sequentially from coarse sanity floors (Tiers 1–3) to optional exact-µarch in-core ISA/port analysis (Tier 4) *only* when simpler tiers pass or leave an unexplained residual.
2. **Independent Workload & Trade-Off Sub-Models (Sec. 6):** Use standalone for algorithmic/offload/tail comparisons, or feed their workload counts $(W, B)$ into the Hardware Ladder.

Prerequisites: [Performance Engineering Guidelines](performance.md) and [Architecture & System Design Guidelines](architecture.md). Domain-specific sub-models (e.g., rendering/GPU, storage, networking) live in separate domain model documents and compose with these tiers.

---

## 1. Model Routing & Machine Calibration

### 1.1 Decision rule: which model to use
Do not run every model on every problem—pick strictly based on the question:

| Question You Need Answered | What to Run | Skip |
| --- | --- | --- |
| **Algorithm / offload / caching / tail comparison** using measured or relative costs (e.g., *"Does caching, parallelizing, or offloading pay off?"*, *"Why is P99 spiking?"*) | **Independent Sub-Model only** (Sec. 6 or domain sub-model) | Hardware Ladder |
| **Feasibility or bottleneck of a known workload** $(W, B)$ (e.g., *"Can we process 4M items in 0.5 ms?"*, *"Why is this loop at 35% hardware limit?"*) | **Hardware Ladder only** (start Tier 1 → escalate to Tier 2/3/4 only if needed) | Domain sub-models |
| **Designing or debugging a domain stage** whose raw work $(W, B)$ depends on domain rules (*Domain → Hardware*) | **Domain → Hardware:** Domain sub-model derives $(W, B)$ → plug into **Tier 1**; after measuring, check $\rho$ (Sec. 7) and escalate to domain inefficiency or Tier 2–4 as counters indicate | Unneeded tiers |
| **Budgeting from fixed hardware/time limits or hitting a hardware floor** (e.g., *"How many ops/bytes/items fit in 8 ms?"*, *"$\rho \ge 0.70$, what now?"*, *"Which algorithm fits this machine?"*) (*Hardware → Domain*) | **Hardware → Domain:** Invert **Tier 1** ceilings ($B_{\max} = \text{BW} \cdot T_{\text{budget}}$, $W_{\max} = R \cdot T_{\text{budget}}$, $M_{\max} = 0.90 M_{\text{avail}}$) or use calibrated traits / $\rho \ge 0.70$ saturation to constrain or select domain algorithms | Deep Tier 2–4 micro-modeling until an algorithm fits inverted budgets |

### 1.2 Conservative hardware execution ladder

| Tier | Effort | What It Checks | Stop Immediately If... | Escalate Only When... |
| --- | --- | --- | --- | --- |
| **Tier 1: Sanity Floor (Sec. 2)** | 1–2 min | Memory capacity cliff, minimum bytes / minimum ops floor, budget sum / inversion | Working set exceeds 90% memory, floor blows budget, or obvious algorithmic/copy bug dominates | Tier 1 passes easily yet measured time misses target |
| **Tier 2: System DAG & Single-Tier Roofline (Sec. 3)** | ~5 min | Critical-path DAG, sync bubbles, queueing latency, single-tier Roofline ($I$ vs. $I^*$), fixed overhead, coarse $\eta_{\text{eff}}$ | Bottleneck cleanly separates into host vs. accelerator vs. bubble vs. bandwidth vs. compute | Measured time still diverges ($\rho < 0.70$) without an obvious coarse cause |
| **Tier 3: Cache, Latency & Occupancy (Sec. 4)** | 10–15 min | Multi-tier Cache-Aware Roofline, traffic amplification ($\alpha$), CPU ECM, Little's Law latency-hiding & occupancy/ILP | Profiler confirms cache amplification, register spills, low MLP/ILP, or cache thrashing | Core is **Retiring / Compute-bound** on a tight hot loop and you need exact instruction/port bottlenecks |
| **Tier 4: In-Core ISA, IPC & Port Pressure (Sec. 5, optional)** | 15–30 min | Exact µop dispatch width, execution-port pressure, loop-carried dependency chain $L_{\text{dep}}$, IPC (`llvm-mca` / `uiCA` / `OSACA`) | Identifies saturated execution port, µop explosion, or serial dependency chain | — *(exact cycles require known microarchitecture + fixed clock)* |

### 1.3 Local hardware profile convention (gitignored)
Never rely on marketing datasheet peaks. Calibrate sustained ceilings once per target machine and store them in a **gitignored `hardware-profile.toml` at the repository root** (listed in `.gitignore` as `/hardware-profile.toml`) so models and scripts can reuse machine-specific numbers without committing them to git:

| Symbol | Parameter | Calibration Source |
| --- | --- | --- |
| $P_{\text{cores}}, f_{\text{clk}}, W_{\text{issue}}, N_{\text{MSHR}}, \text{mcpu}$ | Core count, sustained clock, µop issue/retire width, MSHRs, exact target microarchitecture | OS CPU topology (`lscpu`) + `uops.info` / microarch spec |
| $\text{BW}_{\text{L1/L2/L3/DRAM}}, t_{\text{L1/L2/L3/DRAM}}$ | Sustained cache/DRAM bandwidths (GB/s) and pointer-chase latencies (ns) | Aligned copy/STREAM + cache-line-stride cyclic pointer-chase bench |
| $R_{\text{ALU}}, R_{\text{SIMD}}, R_{\text{accel}}$ | Sustained scalar, vector/SIMD, and specialized-unit throughput | Clock-stable micro-benchmark / hardware profiler peak |
| $\text{BW}_{\text{interconnect}}, t_{\text{dispatch}}, t_{\text{sync}}$ | Host↔accelerator/IO bandwidth, call/launch overhead, and sync barrier cost | Calibrated timestamp micro-benchmark |

---

## 2. Tier 1: Back-of-the-Envelope Sanity Floor

Run these three 1-minute checks before writing hot code or building deeper models:

1. **Memory feasibility (hard cliff check):**
   $$M_{\text{peak}} \le 0.90 \cdot M_{\text{avail}}$$
   Crossing physical memory triggers OS swapping or bus paging (typically a $15\times\text{–}100\times$ collapse).
2. **Ideal resource floor (minimum bytes vs. minimum work):**
   $$T_{\text{floor}} = \max\!\left(\frac{B_{\text{min}}}{\text{BW}_{\text{main}}},\; \frac{W_{\text{min}}}{R_{\text{peak}}}\right)$$
   where $B_{\text{min}}$ is mandatory bytes read/written at least once and $W_{\text{min}}$ is mandatory operations.
3. **Budget sum / inversion gate:**
   - *Forward (Domain → Hardware):* If $\sum_{\text{critical}} T_{\text{floor}} > T_{\text{budget}}$, no micro-optimization can save the design—cut algorithmic work, batch size, or data width *before* implementing.
   - *Reverse (Hardware → Domain):* Given $T_{\text{budget}}$ and calibrated ceilings, invert upfront to derive hard domain caps ($B_{\max} = \text{BW}_{\text{main}} \cdot T_{\text{budget}}$, $W_{\max} = R_{\text{peak}} \cdot T_{\text{budget}}$, $M_{\text{pool,max}} = 0.90 M_{\text{avail}} - M_{\text{persistent}}$) and pick algorithms that fit by construction.

*Stop at Tier 1 if feasibility fails or if measured execution already approaches $T_{\text{floor}}$ ($\rho = T_{\text{floor}} / T_{\text{measured}} \ge 0.70$, Sec. 7).*

---

## 3. Tier 2: System DAG & Single-Tier Roofline

Escalate to Tier 2 when Tier 1 passes on paper yet end-to-end latency or stage runtime misses target.

### 3.1 Critical-path execution DAG & queueing latency
Model a pipeline cycle as a weighted DAG $G = (V, E)$ of stages with durations $T_v$ and synchronization edges $S_{u,v}$:
$$T_{\text{crit}} = \max_{\pi \in \text{paths}(G)} \left(\sum_{v \in \pi} T_v + \sum_{(u,v) \in \pi} S_{u,v}\right), \qquad T_{\text{cycle}} = \max\!\Big(T_{\text{stage\_1}},\; T_{\text{stage\_2}},\; \dots,\; T_{\text{pace\_min}}\Big) + T_{\text{bubble}}$$
- $T_{\text{bubble}}$: idle gaps from upstream starvation, synchronous waits, or over-strict barriers.
- **End-to-end latency with pipelining:** $L_{\text{e2e}} = T_{\text{ingest}} + Q_{\text{queue}} + T_{\text{crit}} + T_{\text{output}}$, where $N$ unpaced in-flight items add $Q_{\text{queue}} \approx (N - 1) T_{\text{cycle}}$ of buffered latency (**Little's Law:** $L = \lambda W$).
- **Peak memory with lifetime reuse:** $M_{\text{peak}} = M_{\text{persistent}} + \max_{s} \sum_{r \in \text{live}(s)} M_r + M_{\text{frag}}$.

### 3.2 Coarse stage bound, single-tier Roofline & fixed overhead
For any single stage, loop, or kernel $v$:
$$T_v = \frac{\max\!\Big(T_{\text{comp}}(v),\; T_{\text{mem}}(v),\; T_{\text{fixed}}(v)\Big)}{\eta_{\text{eff}}(v)}$$
- **Multi-unit compute floor:** $T_{\text{comp}}(v) = \max_u \big(W_u / R_u\big)$ across execution pipes $u$ (scalar, SIMD, specialized units).
- **Single-tier Roofline classification:** Compare operational intensity $I = W / B$ against ridge point $I^* = R_{\max} / \text{BW}_{\text{main}}$:
  - $I < I^*$ → **Memory-bound** (reduce bytes/item, fix layout/locality, fuse stages).
  - $I \ge I^*$ → **Compute-bound** (reduce work, use LUTs/bitwise/SIMD, adjust precision).
- **Fixed overhead floor:** $T_{\text{fixed}}(v) = t_{\text{launch}} + N_{\text{calls}} t_{\text{call}} + N_{\text{sync}} t_{\text{sync}}$ (dominates tiny batches and unbatched API churn).
- **Coarse efficiency factor:** $\eta_{\text{eff}} = \eta_{\text{lane}} \cdot \eta_{\text{tail}} \cdot \eta_{\text{spec}} \cdot \eta_{\text{contention}} \in (0, 1]$ (active SIMD/lane ratio, uneven tail batches, branch misprediction, lock/atomic contention).

---

## 4. Tier 3: Microarchitectural Cache, Latency-Hiding & Occupancy

Escalate to Tier 3 **only** when Tiers 1–2 (and any relevant domain sub-model) confirm the workload is sound yet measured $\rho < 0.70$.

### 4.1 Hierarchical memory-bandwidth floor (Cache-Aware Roofline & ECM)
Evaluate traffic across every memory tier $k \in \{\text{L1},\; \text{L2},\; \text{L3/LLC},\; \text{DRAM},\; \text{interconnect}\}$:
$$T_{\text{mem}}(v) = \max_{k} \frac{B_k(v)}{\text{BW}_k}, \qquad B_k(v) = B_{\text{useful}}(v) \cdot \alpha_{\text{coalesce}} \cdot \alpha_{\text{miss},k} \cdot \alpha_{\text{spill}}$$
- $\alpha_{\text{coalesce}} \ge 1$: wasted cache-line bytes from scattered or strided AoS loads.
- $\alpha_{\text{miss},k} \ge 1$: spillover past tier $k$ capacity (compulsory + capacity + conflict misses).
- $\alpha_{\text{spill}} \ge 1$: register spills to memory (target $= 1.0$).
- **CPU ECM (Execution-Cache-Memory) refinement:** When in-core execution does not fully overlap cache-line transfers:
  $$T_{\text{CPU,ECM}} = \max\!\Big(T_{\text{OL}},\; T_{\text{nOL}} + T_{\text{L1}\leftrightarrow\text{L2}} + T_{\text{L2}\leftrightarrow\text{L3}} + T_{\text{L3}\leftrightarrow\text{DRAM}}\Big)$$

### 4.2 Latency-hiding & concurrency floor (Little's Law & ILP balance)
By **Little's Law** ($L = \lambda W$), saturating tier $k$ across latency $t_{\text{lat},k}$ with request size $b_{\text{req}}$ requires at least $L_{\text{req},k} = \frac{\text{BW}_k \cdot t_{\text{lat},k}}{b_{\text{req}}}$ concurrent in-flight transactions:
- **CPU memory-level parallelism:** $L_{\text{actual}} = \min(L_{\text{MLP}},\; N_{\text{MSHR}})$ (pointer chasing collapses $L_{\text{MLP}} \to 1$).
- **Latency-bound term:** Whenever $L_{\text{actual}} < L_{\text{req},k}$, add $T_{\text{lat}}(v) \approx T_{\text{mem},k}(v) \cdot \frac{L_{\text{req},k}}{L_{\text{actual}}}$ into the Tier 2 $\max(\dots)$.
- **Concurrency vs. per-task resource trade-off:** Raising concurrent tasks past the knee where $L_{\text{actual}} \ge L_{\text{req}}$ gives zero latency-hiding benefit and often hurts throughput by shrinking per-task registers (causing $\alpha_{\text{spill}} > 1$) or per-task cache (causing $\alpha_{\text{miss}} > 1$).

---

## 5. Tier 4: In-Core ISA, IPC & Port-Pressure Refinement (Optional)

Escalate to Tier 4 **only** for proven compute/core-bound tight inner loops (TMAM shows **Retiring** or **Backend Core Bound**, not memory, bubble, or branch-misprediction bound) after Tiers 1–3 are clean.

### 5.1 Processor Iron Law & exact in-core cycle lower bound
From the processor Iron Law:
$$T_{\text{core}} = \frac{N_{\text{inst}}}{\text{IPC} \cdot f_{\text{clk}}} = \frac{C_{\text{core}}}{f_{\text{clk}}}$$
Assuming L1 hits on a known microarchitecture, every iteration of a hot loop has a tight cycle lower bound set by three in-core limits:
$$C_{\text{core}} \ge \max\!\left(\underbrace{\frac{N_{\mu\text{ops}}}{W_{\text{issue}}}}_{\text{front-end / retire width}},\; \underbrace{\max_{p \in \text{ports}} U_p}_{\text{execution port pressure}},\; \underbrace{L_{\text{dep}}}_{\text{loop-carried dependency chain}}\right)$$
- **Width bound ($N_{\mu\text{ops}}/W_{\text{issue}}$):** Total decoded/retired µops per iteration divided by core width → fix by reducing instruction/µop count or vectorizing wider.
- **Port-pressure bound ($\max_p U_p$):** Sum of per-instruction port demands on the most loaded execution port $p$ → fix by replacing port-contending instructions (e.g., shifts/divides/complex bit ops) or rebalancing arithmetic across ports.
- **Critical-path bound ($L_{\text{dep}}$):** Sum of instruction latencies around the longest loop-carried recurrence cycle → fix by unrolling with multiple independent accumulators to expose ILP.
- **ECM bridge:** $C_{\text{core}}$ supplies the exact in-core $T_{\text{OL}}$ / $T_{\text{nOL}}$ terms feeding the Tier 3 ECM model (Sec. 4.1).

### 5.2 Calibration sources, tools & exact-microarchitecture caveats
- **Instruction databases:** **`uops.info`** (empirically measured µop count, port pressure, latency, and reciprocal throughput across Intel/AMD CPUs) and **Agner Fog's Instruction Tables**.
- **Static cycle analyzers (on `cargo-show-asm` / `rustc --emit=asm`):** **`llvm-mca -mcpu=<target>`**, **`uiCA`** (calibrated directly from `uops.info`), and **`OSACA`** (for ECM in-core terms); cross-check against empirical `perf stat` IPC and retired µops.
- **Exact-processor & clock caveat:** Tight absolute cycle/time bounds apply **only when the exact processor microarchitecture (`-mcpu`) and sustained clock $f_{\text{clk}}$ are known** (port tables, µop splits, and latencies vary sharply across generations, and dynamic turbo / wide-SIMD frequency downclocking widens wall-time ranges). When targeting unknown CPUs, run **comparative `llvm-mca` sweeps** across 2–3 representative microarchitectures to catch universal killers (long $L_{\text{dep}}$ chains, accidental scalarization, µop explosions) rather than chasing single-cycle port tweaks.

---

## 6. General Independent Sub-Models (Orthogonal to Tiers 1–4)

Use these standalone on measured/estimated inputs or combine them with the Hardware Ladder.

### 6.1 Parallel scaling & synchronization tax (Amdahl / Gustafson)
For fixed work with parallel fraction $f$ across $p$ workers:
$$T(p) = T_1 \left((1 - f) + \frac{f}{p}\right) + T_{\text{sync}}(p)$$
Stop adding workers once marginal sync/contention cost meets marginal speedup ($\partial T_{\text{sync}}/\partial p \ge f T_1 / p^2$). Under scaled problem size (Gustafson), efficiency holds only if $T_{\text{sync}}(p)$ and per-worker working sets stay bounded.

### 6.2 General offload & pipeline-overlap breakeven
- **Offload breakeven** (moving a stage to an accelerator, coprocessor, or remote worker):
  $$T_{\text{offload}} = S_{\text{in}} + T_{\text{convert}} + T_{\text{exec}} + S_{\text{out}} < T_{\text{baseline}}$$
- **Concurrent queue/worker overlap:** Overlapping $T_B$ alongside $T_A$ saves:
  $$\Delta T_{\text{overlap}} = \min(T_A, T_B) - \big(S_{\text{fork}} + S_{\text{join}} + \Delta T_{\text{interfere}}\big)$$
  where $\Delta T_{\text{interfere}} \ge 0$ is slowdown from competing for the same memory bandwidth or execution cores.

### 6.3 Cache AMAT & software-cache breakeven
For any hardware or software cache with hit rate $h$ and miss rate $m = 1 - h$:
$$\text{AMAT}_k = t_{\text{hit},k} + m_k \cdot t_{\text{miss},k}$$
A software cache beats direct recomputation only when its hit rate clears the invalidation-adjusted breakeven:
$$h > h^* = \frac{t_{\text{hit}} + t_{\text{fill}} + t_{\text{invalidate}}}{t_{\text{compute}} + t_{\text{fill}}}$$
Expect a sharp **working-set cliff** once active working set $W > C$.

### 6.4 Tail-latency & variance decomposition
$$T_{\text{P99}} = T_{\text{median}} + \Delta_{\text{workload}} + \Delta_{\text{hitch}}$$
Separate smooth input-dependent variance ($\Delta_{\text{workload}}$) from discrete outliers ($\Delta_{\text{hitch}}$: lazy compile/init, heap growth, GC/allocator sweeps, lock convoys, OS page faults), since each requires a different class of fix.

---

## 7. Model-vs-Measurement Residual Diagnosis

Compute the **Speed-of-Light efficiency ratio** $\rho = T_{\text{ideal\_floor}} / T_{\text{measured}}$ and **residual gap** $\Delta T = T_{\text{measured}} - T_{\text{ideal\_floor}}$:

| Efficiency $\rho$ | Dominant Residual Cause | Confirming Profiler Signal | Action |
| --- | --- | --- | --- |
| $\rho \ge 0.70$ | Near hardware floor | Compute or Memory utilization $\ge 70\%$ of calibrated peak | Stop micro-tuning; reduce algorithmic work $W$ or useful bytes $B_{\text{useful}}$ |
| $\rho < 0.70$, high memory traffic vs. $B_{\text{useful}}$ | Traffic amplification ($\alpha_{\text{coalesce}}, \alpha_{\text{miss}}, \alpha_{\text{spill}} > 1$) | High LLC/TLB misses, poor line utilization, register spills | Flat/SoA layout, compress structs, tile for cache, eliminate spills |
| $\rho < 0.70$, both Compute & Memory utilization low | Latency-bound ($L_{\text{actual}} < L_{\text{req}}$) or bubbles ($T_{\text{bubble}}$) | Memory-latency stalls, barrier/lock waits, timeline idle gaps | Expose MLP/ILP, balance concurrency vs. resources, remove sync stalls, batch calls |
| $\rho < 0.70$, high active cycles, low useful ops / low IPC | Efficiency loss ($\eta_{\text{lane}}, \eta_{\text{spec}}, \eta_{\text{contention}} \ll 1$) or in-core port/$L_{\text{dep}}$ bottleneck | TMAM Bad Speculation / Core Bound, low `perf stat` IPC, `llvm-mca` port saturation | Branchless/bitwise paths, break $L_{\text{dep}}$ chains (unroll accumulators), rebalance port pressure, reduce contention |

---

## 8. Optional Extensions (Deferred)

### 8.1 Power & energy-per-operation model
Omitted from core modeling by default; enable only when power, thermals, acoustics, or battery efficiency become explicit optimization targets:
$$E_{\text{op}} = P_{\text{avg}} \cdot T_{\text{op}} \quad [\text{Joules/op}]$$
Track $P_{\text{avg}}$ (via OS/hardware power telemetry) alongside $T_{\text{op}}$ as an additional Pareto axis to catch changes that trim latency slightly while spiking power disproportionately (e.g., busy-spin loops or uncapped wasted work).
