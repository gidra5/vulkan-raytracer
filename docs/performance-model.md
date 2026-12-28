# Performance Analysis Model

Conservative, progressive analytical model for estimating hardware limits, diagnosing measured-vs-modeled residuals, and evaluating quality–cost trade-offs. **Always start at Tier 1 and stop as soon as a simpler tier exposes a weakness or capacity cliff**—escalate to finer tiers only once simpler models saturate or fail to explain the measured residual.

Prerequisites: [Performance Engineering Guidelines](performance.md), [Rendering & GPU Performance Guidelines](rendering-performance.md), [Architecture & System Design Guidelines](architecture.md), and [Rendering Architecture Decisions](rendering-architecture.md) (plus [Architecture Evolution Backlog](architecture-backlog.md) for deferred multi-queue, aliasing, and budgeting designs). For concrete structures and optimizations, see [Data Structures Catalog](data-structures.md) and [Performance Techniques](performance-techniques.md).

---

## 1. Progressive Escalation Hierarchy & Machine Calibration

### 1.1 Escalation workflow (coarse first, fine only when needed)

| Tier | Typical Effort | What It Checks | Stop Immediately If... | Escalate Next Only When... |
| --- | --- | --- | --- | --- |
| **Tier 1: Sanity Floor (Sec. 2)** | 1–2 min | Memory capacity cliff, minimum bytes / minimum ops floor, total budget sum | Working set exceeds 90% RAM/VRAM, floor already blows budget, or obvious algorithmic/copy bug dominates | Tier 1 passes easily yet measured time misses target |
| **Tier 2: Coarse DAG & Roofline (Sec. 3)** | ~5 min | Critical-path DAG, sync bubbles, queueing latency, single-tier Roofline ($I$ vs. $I^*$), fixed overhead | Bottleneck cleanly separates into CPU vs. GPU vs. bubble vs. bandwidth vs. compute | Measured time still diverges from Tier 2 ($\rho < 0.70$) without an obvious cause |
| **Tier 3: Cache, Latency & Occupancy (Sec. 4)** | 10–15 min | Multi-tier Cache-Aware Roofline, traffic amplification ($\alpha$), CPU ECM, AMAT / cache breakeven, Little's Law & Volkov Occupancy–ILP | Profiler confirms cache misses, register spills, low MLP/ILP, or cache thrashing | Core hardware floors are understood; bottleneck is domain-specific |
| **Tier 4: Domain Sub-Models (Sec. 5)** | As needed | RT divergence, SDF/voxel traversal & voxelization, multi-queue interference, neural Vulkan–CUDA breakeven, Monte Carlo / P99 quality Pareto, tail hitches | Ready to compare competing rendering/parallel algorithms or diagnose tail spikes | — |

### 1.2 Local hardware profile convention (stored outside git)
Never hardcode marketing datasheet numbers into docs or code. Measure/derive sustained ceilings once per machine and save them locally **outside the git worktree** so models stay reusable across branches without polluting git:
- **Linux / macOS:** `${XDG_DATA_HOME:-$HOME/.local/share}/vulkan-raytracer/hardware-profile.toml`
- **Windows:** `%LOCALAPPDATA%\vulkan-raytracer\hardware-profile.toml`

| Symbol | Parameter | Calibration Source |
| --- | --- | --- |
| $P_{\text{CPU}}, f_{\text{CPU}}, N_{\text{MSHR}}$ | CPU cores, sustained clock, per-core outstanding miss slots | `lscpu` / OS + micro-arch spec |
| $\text{BW}_{\text{CPU,L1/L2/L3/DRAM}}, t_{\text{CPU,L1/L2/L3/DRAM}}$ | Sustained CPU cache/DRAM bandwidths (GB/s) & pointer-chase latencies (ns) | Aligned `memcpy`/STREAM + 64B-stride cyclic pointer-chase bench |
| $R_{\text{ALU}}, R_{\text{RT}}, R_{\text{TC}}, R_{\text{Tex}}$ | Sustained GPU ALU, RT-core, Tensor-Core, and Texture/SFU throughput | Clock-locked micro-bench / Nsight Compute SOL |
| $\text{BW}_{\text{L1/L2/VRAM/PCIe}}, t_{\text{L1/L2/VRAM}}$ | Sustained GPU L1/LDS, L2, VRAM, PCIe bandwidths & round-trip latencies | Aligned copy kernel + PCIe staging bench |
| $N_{\text{SM}}, w_{\text{warp}}, W_{\max}, R_{\text{SM}}, S_{\text{SM}}$ | GPU SMs/CUs, subgroup width, max warps/SM, registers/SM, LDS/SM | `VkPhysicalDeviceProperties2` + vendor arch |
| $t_{\text{submit}}, t_{\text{barrier}}, t_{\text{ext\_sync}}, T_{\text{refresh}}$ | Vulkan submit, barrier, Vulkan–CUDA handoff latency, display refresh interval | Calibrated Vulkan timestamp micro-bench + WSI |

---

## 2. Tier 1: Back-of-the-Envelope Sanity Gate

Run these three 1-minute checks before writing any hot-path code or running deeper models:

1. **Memory feasibility (hard cliff check):**
   $$M_{\text{peak}} \le 0.90 \cdot M_{\text{avail}}$$
   On GPUs, exceeding $M_{\text{VRAM,avail}}$ forces PCIe paging ($\text{BW}_{\text{VRAM}} \to \text{BW}_{\text{PCIe}}$, a $15\times\text{–}40\times$ collapse). On CPUs, exceeding RAM triggers OS swap cliffs.
2. **Ideal resource floor (minimum bytes vs. minimum work):**
   $$T_{\text{floor}} = \max\!\left(\frac{B_{\text{min}}}{\text{BW}_{\text{main}}},\; \frac{W_{\text{min}}}{R_{\text{peak}}}\right)$$
   where $B_{\text{min}}$ is mandatory bytes read/written at least once and $W_{\text{min}}$ is mandatory ops (FLOPs, rays, or MACs).
3. **Budget sum gate:** If $\sum_{\text{critical}} T_{\text{floor}} > T_{\text{budget}}$, no micro-optimization can save the design—reduce algorithmic work, resolution, or data size *before* implementing.

*Stop at Tier 1 if the design fails feasibility or if measured time is already close to $T_{\text{floor}}$ ($\rho = T_{\text{floor}} / T_{\text{measured}} \ge 0.70$, Sec. 6.1).*

---

## 3. Tier 2: Coarse System DAG & Single-Tier Roofline

Escalate to Tier 2 when Tier 1 passes on paper, yet end-to-end frame/stage latency misses target.

### 3.1 Frame / pipeline critical-path DAG
Model execution as a weighted DAG $G = (V, E)$ of stages with durations $T_v$ and synchronization/handoff edges $S_{u,v}$:
$$T_{\text{GPU,crit}} = \max_{\pi \in \text{paths}(G)} \left(\sum_{v \in \pi} T_v + \sum_{(u,v) \in \pi} S_{u,v}\right), \qquad T_{\text{frame}} = \max\!\Big(T_{\text{CPU,total}},\; T_{\text{GPU,crit}},\; T_{\text{present\_min}}\Big) + T_{\text{bubble}}$$
- $T_{\text{present\_min}}$: display-imposed floor ($T_{\text{refresh}}$ under VSync `FIFO`; $0$ uncapped).
- $T_{\text{bubble}}$: idle gaps from CPU starvation, mid-frame host waits, or over-strict barriers.

### 3.2 Input-to-photon latency & transient aliasing footprint
- **Queueing latency:**
  $$L_{\text{i2p}} = T_{\text{input\_poll}} + T_{\text{sim}} + T_{\text{CPU\_submit}} + Q_{\text{queue}} + T_{\text{GPU,crit}} + T_{\text{scanout\_wait}}$$
  Without pacing, $N$ frames in flight add $Q_{\text{queue}} \approx (N - 1) T_{\text{frame}}$ ([architecture-backlog.md 3](architecture-backlog.md#3-presentation-pacing--queue-depth-tuning)); `VK_KHR_present_wait` collapses $Q_{\text{queue}} \to 0$ when $T_{\text{CPU}} + T_{\text{GPU,crit}} < T_{\text{refresh}}$. When UI composites independently ([architecture-backlog.md 2](architecture-backlog.md#2-decoupled-ui--scene--input-loops--pausable-renderer)), UI latency depends on $T_{\text{GPU,UI}} \ll T_{\text{GPU,scene}}$.
- **Aliased peak memory:**
  $$M_{\text{peak}} = M_{\text{persistent}} + \max_{p \in \text{passes}} \left(\sum_{r \in \text{live}(p)} M_r\right) + M_{\text{frag}}$$
  (budget $M_{\text{frag}} \approx 0.05\text{–}0.10 \cdot M_{\text{dynamic}}$ for TLSF/`OffsetAllocator`).

### 3.3 Coarse pass bound, single-tier Roofline & fixed overhead
For any single pass or loop $v$:
$$T_v = \frac{\max\!\Big(T_{\text{comp}}(v),\; T_{\text{mem}}(v),\; T_{\text{fixed}}(v)\Big)}{\eta_{\text{eff}}(v)}$$
- **Multi-pipe compute floor:** $T_{\text{comp}}(v) = \max\!\left(\frac{W_{\text{ALU}}}{R_{\text{ALU}}},\; \frac{W_{\text{RT}}}{R_{\text{RT}}},\; \frac{W_{\text{TC}}}{R_{\text{TC}}},\; \frac{W_{\text{Tex/SFU}}}{R_{\text{Tex/SFU}}}\right)$.
- **Single-tier Roofline classification:** Compare operational intensity $I = W / B$ against hardware ridge point $I^* = R_{\max} / \text{BW}_{\text{main}}$:
  - $I < I^*$ → **Memory-bound** (act on bytes/layout/locality).
  - $I \ge I^*$ → **Compute-bound** (act on work/ALU/SIMD/precision/specialized pipes).
- **Fixed overhead floor:** $T_{\text{fixed}}(v) = t_{\text{launch}} + N_{\text{draws}} t_{\text{draw}} + N_{\text{desc}} t_{\text{desc}} + N_{\text{bar}} t_{\text{barrier}} + t_{\text{sync}}$.
- **Coarse efficiency factor:** $\eta_{\text{eff}} = \eta_{\text{lane}} \cdot \eta_{\text{tail}} \cdot \eta_{\text{spec}} \cdot \eta_{\text{contention}} \in (0, 1]$ (active SIMD/warp lanes, wave-tail quantization, CPU branch speculation, lock/atomic/bank contention).

---

## 4. Tier 3: Hierarchical Cache, Latency-Hiding & Occupancy Refinement

Escalate to Tier 3 **only** when Tier 2 predicts a fast pass yet measured $\rho < 0.70$, indicating cache amplification, register spills, low concurrency, or cache thrashing.

### 4.1 Hierarchical memory-bandwidth floor (Cache-Aware Roofline, ECM & AMAT)
Evaluate traffic across every tier $k \in \{\text{L1/LDS},\; \text{L2/LLC},\; \text{DRAM/VRAM},\; \text{PCIe}\}$:
$$T_{\text{mem}}(v) = \max_{k} \frac{B_k(v)}{\text{BW}_k}, \qquad B_k(v) = B_{\text{useful}}(v) \cdot \alpha_{\text{coalesce}} \cdot \alpha_{\text{miss},k} \cdot \alpha_{\text{spill}}$$
- $\alpha_{\text{coalesce}} \ge 1$: wasted cache-line / 128B-sector bytes from scattered or AoS accesses.
- $\alpha_{\text{miss},k} \ge 1$: spillover past tier $k$ capacity (compulsory + capacity + conflict misses).
- $\alpha_{\text{spill}} \ge 1$: GPU register spills to VRAM-backed local memory (target $= 1.0$).
- **CPU ECM refinement:** When in-core execution does not fully overlap cache-line transfers:
  $$T_{\text{CPU,ECM}} = \max\!\Big(T_{\text{OL}},\; T_{\text{nOL}} + T_{\text{L1}\leftrightarrow\text{L2}} + T_{\text{L2}\leftrightarrow\text{L3}} + T_{\text{L3}\leftrightarrow\text{DRAM}}\Big)$$
- **Cache AMAT & software-cache breakeven:** For any hardware or software cache (VSM pages, bricks, shaders, cached rays) with hit rate $h$ and miss rate $m = 1 - h$:
  $$\text{AMAT}_k = t_{\text{hit},k} + m_k \cdot t_{\text{miss},k}$$
  A software cache beats direct recomputation only when its hit rate clears the invalidation-adjusted breakeven:
  $$h > h^* = \frac{t_{\text{hit}} + t_{\text{fill}} + t_{\text{invalidate}}}{t_{\text{compute}} + t_{\text{fill}}}$$
  Expect a sharp **working-set cliff** once $W > C$ ([performance-techniques.md 11](performance-techniques.md#11-cache-theory-hitsmisses-coherency-mutations--eviction)).

### 4.2 Latency-hiding & occupancy floor (Little's Law, Hong–Kim & Volkov)
By **Little's Law** ($L = \lambda W$), saturating tier $k$ with bandwidth $\text{BW}_k$, latency $t_{\text{lat},k}$, and transaction size $b_{\text{req}}$ requires at least $L_{\text{req},k} = \frac{\text{BW}_k \cdot t_{\text{lat},k}}{b_{\text{req}}}$ in-flight requests:
- **CPU concurrency:** $L_{\text{actual}} = \min(L_{\text{MLP}},\; N_{\text{MSHR}})$ (pointer chasing forces $L_{\text{MLP}} = 1$).
- **GPU concurrency (Hong–Kim TLP × Volkov ILP):**
  $$L_{\text{actual,SM}} = W_{\text{active}} \cdot \text{ILP}_{\text{warp}}, \qquad W_{\text{active}} = \min\!\left(W_{\max},\; \left\lfloor\frac{R_{\text{SM}}}{r_{\text{warp}}}\right\rfloor,\; \left\lfloor\frac{S_{\text{SM}}}{s_{\text{wg}}}\right\rfloor w_{\text{wg}}\right)$$
- **Latency bound:** Whenever $L_{\text{actual}} < L_{\text{req},k}$, add $T_{\text{lat}}(v) \approx T_{\text{mem},k}(v) \cdot \frac{L_{\text{req},k}}{L_{\text{actual}}}$ into the Tier 2 $\max(\dots)$.
- **Volkov's Occupancy Principle:** Pushing $W_{\text{active}}$ past the knee where $L_{\text{actual}} \ge L_{\text{req}}$ gives zero latency gain and often hurts $T_v$ by causing register spills ($\alpha_{\text{spill}} > 1$) or shrinking L1 cache per warp ($\alpha_{\text{miss}} > 1$). High ILP at ~40–66% occupancy often beats 100% occupancy.

---

## 5. Tier 4: Domain-Specific Sub-Models

Escalate to the specific sub-model below only when evaluating specialized rendering passes, multi-queue/parallel offloads, quality–cost trade-offs, or tail spikes.

### 5.1 Ray-tracing traversal and shading model
With $N_{\text{rays}} = W \cdot H \cdot \text{SPP} \cdot \bar{\ell}_{\text{path}} \cdot (1 + \gamma_{\text{shadow}})$ and warp divergence multipliers $D = \text{max-in-warp}/\text{mean-in-warp} \ge 1$:
$$T_{\text{RT}} \approx \frac{N_{\text{rays}}}{N_{\text{SM}} \cdot w_{\text{warp}}} \cdot \Big[ D_{\text{trav}} \big(\bar{n}_{\text{box}} c_{\text{box}} + \bar{n}_{\text{tri}} c_{\text{tri}} + \bar{n}_{\text{ah}} c_{\text{ah}}\big) + D_{\text{shade}}\, c_{\text{shade}} \Big]$$
SER (`HitObject`) or wavefront sorting/compaction wins whenever $(D_{\text{shade}} - 1) \cdot T_{\text{shade,ideal}} > T_{\text{reorder}}$.

### 5.2 SDF & voxel traversal cost model
- **SDF sphere/segment tracing:** $T_{\text{SDF}} \approx \frac{N_{\text{rays}}}{N_{\text{SM}} \cdot w_{\text{warp}}} \cdot D_{\text{march}} \cdot (c_{\text{skip}} + \bar{k}_{\text{steps}} c_{\text{eval}})$ (empty-space skip cuts $\bar{k}_{\text{steps}}$; over-relaxation/Lipschitz/cone termination cut $\bar{k}_{\text{steps}}$ and $D_{\text{march}}$).
- **Voxel hierarchical DDA & cone tracing:** $T_{\text{voxel}} \approx \frac{N_{\text{rays}}}{N_{\text{SM}} \cdot w_{\text{warp}}} \cdot D_{\text{dda}} \cdot (\bar{k}_{\text{coarse}} c_{\text{ind}} + \bar{k}_{\text{leaf}} c_{\text{bit}} + c_{\text{attrib}})$ (decouple 1-bit occupancy $c_{\text{bit}}$ from hit-only attributes $c_{\text{attrib}}$; Voxel Cone Tracing bounds steps to $O(\log(\text{dist}/d_0))$).
- **Dynamic voxelization & clipmap updates:** $T_{\text{vox\_update}} = T_{\text{voxelize}}(\text{dirty tris}) + T_{\text{mip/inject}}(\text{active bricks})$.

### 5.3 Parallel scaling and multi-queue overlap model
- **CPU scaling (Amdahl + sync tax):** $T_{\text{CPU}}(p) = T_1 ((1 - f) + f / p) + T_{\text{sync}}(p)$; stop adding threads once $\partial T_{\text{sync}}/\partial p \ge f T_1 / p^2$.
- **GPU async compute / transfer overlap:** Net savings $\Delta T_{\text{overlap}} = \min(T_{\text{gfx}}, T_{\text{async}}) - (S_{\text{fork}} + S_{\text{join}} + \Delta T_{\text{interfere}})$, where $\Delta T_{\text{interfere}} \ge 0$ captures shared DRAM/L2/SM contention. Overlap wins strongly when passes bind *different* resources.

### 5.4 Neural rendering and Vulkan–CUDA offload breakeven model
$$T_{\text{neural}} = S_{\text{Vk}\to\text{CUDA}} + T_{\text{convert}} + \max\!\left(\frac{W_{\text{MAC}}}{R_{\text{TC}}(\text{prec})},\; \frac{B_{\text{weights}} + B_{\text{act}}}{\text{BW}_{\text{VRAM}}}\right) + S_{\text{CUDA}\to\text{Vk}}$$
Inline Vulkan Cooperative Matrices set $S_{\text{Vk}\leftrightarrow\text{CUDA}} = T_{\text{convert}} = 0$ (winning on micro-MLPs 16–64 wide); TensorRT + CUDA Graphs wins once network $W_{\text{MAC}}$ amortizes cross-API handoffs.

### 5.5 Stochastic rendering quality–cost efficiency model
For unbiased Monte Carlo estimators, compare **equal-time rendering efficiency** $\eta_{\text{MC}} = \frac{1}{T_{\text{frame}} \cdot \sigma^2}$ (invariant to linear SPP scaling). For hybrid/denoised/neural pipelines, capture both global spatial accuracy ($E_{\text{FLIP}}$) and **screen-space tail percentiles of per-pixel temporal variance and error** ($\sigma^2_{\text{px,P99}},\; E_{\text{temp,P99}}$) to catch localized temporal outliers ([rendering-performance.md 2.2](rendering-performance.md#22-rendering-specific-metrics-catalog)):
- **Perf-priority:** $\min_{\theta}\; (E_{\text{FLIP}},\; E_{\text{temp,P99}},\; \sigma^2_{\text{px,P99}})$ subject to $T_{\text{P99}}(\theta) \le T_{\text{budget}}$ and $M_{\text{peak}}(\theta) \le M_{\text{budget}}$.
- **Quality-priority:** $\min_{\theta}\; T_{\text{total}}(\theta)$ subject to $E_{\text{FLIP}} \le E_{\text{target}}$ and $E_{\text{temp,P99}} \le E_{\text{temp,target}}$.

### 5.6 Tail-latency and variance decomposition model
$$T_{\text{P99}} = T_{\text{median}} + \Delta_{\text{scene}} + \Delta_{\text{hitch}}$$
Separate smooth workload variation ($\Delta_{\text{scene}}$: view complexity, divergence) from discrete hitches ($\Delta_{\text{hitch}}$: shader compiles, heap growth, TLAS rebuilds, OS page faults), since each requires a completely different fix.

---

## 6. Residual Diagnosis & Progressive Worked Example

### 6.1 Model-vs-measurement residual diagnosis
Compute the **Speed-of-Light efficiency ratio** $\rho = T_{\text{ideal\_floor}} / T_{\text{measured}}$ and **residual gap** $\Delta T = T_{\text{measured}} - T_{\text{ideal\_floor}}$:

| Efficiency $\rho$ | Dominant Residual Cause | Confirming Profiler Counter | Action |
| --- | --- | --- | --- |
| $\rho \ge 0.70$ | Near hardware floor | Compute SOL% or DRAM/L2 SOL% $\ge 70\%$ | Stop micro-tuning; reduce algorithmic work $W$ or useful bytes $B_{\text{useful}}$ |
| $\rho < 0.70$, high memory traffic vs. $B_{\text{useful}}$ | Traffic amplification ($\alpha_{\text{coalesce}}, \alpha_{\text{miss}}, \alpha_{\text{spill}} > 1$) | Low L1/L2 sector efficiency, high LLC/TLB misses, `Local Memory > 0` | Switch to SoA/AoSoA, shrink payload, tile into LDS, fix register spills |
| $\rho < 0.70$, both Compute & Mem SOL% low | Latency-bound ($L_{\text{actual}} < L_{\text{req}}$) or bubbles ($T_{\text{bubble}}$) | High Long Scoreboard / Barrier / Wait stalls; timeline idle gaps | Improve ILP/MLP or occupancy (Volkov balance), remove sync stalls, batch submits |
| $\rho < 0.70$, high active cycles, low useful ops | Efficiency loss ($\eta_{\text{lane}}, \eta_{\text{tail}}, \eta_{\text{spec}}, \eta_{\text{contention}} \ll 1$) | Low active-lane % / RT divergence, TMAM Bad Speculation, atomic/bank conflicts | SER / wavefront compaction, subgroup atomics, branchless/bitwise paths, LDS padding |

### 6.2 Progressive worked worksheet (example: 1440p 1-bounce diffuse GI pass)

```text
Pass: Diffuse GI HWRT + Shade (2560x1440 = 3.69M px, 1 spp, 1 bounce + 1 NEE shadow ray)
Target Machine (from local hardware-profile.toml): BW_VRAM = 700 GB/s, R_ALU = 30 TFLOP/s, R_RT = 2.0 GRays/s

Tier 1 (Sanity Gate — 1 min):
  - Peak transient targets: 68 MiB << 90% VRAM (PASS).
  - Floors: T_RT = 7.38M / 2.0G = 3.69 ms | T_mem = 0.472 GB / 700 = 0.67 ms | T_ALU = 0.04 ms
  - Ideal floor = 3.69 ms <= 8.0 ms budget (PASS -> proceed to implement & measure).

Measured Baseline (Vulkan timestamps + Nsight Graphics):
  - T_measured = 6.80 ms median / 7.45 ms P99  -> rho = 3.69 / 6.80 = 0.54 (Delta = +3.11 ms -> escalate!).

Tier 3 & Tier 4 Residual Diagnosis (only because rho < 0.70):
  - Counters: Local Mem spills = 16 B/thread (alpha_spill > 1), foliage any-hit = 22% (n_ah > 0),
    active-lane efficiency eta_lane = 0.58 (D_shade >> 1).
  - Targeted fixes: pack payload 96 B -> 40 B (FP16 + octahedral), mark OPAQUE + OMM, add HitObject SER.

Re-Measured Result (same seed, locked clocks, HDR-FLIP & screen-space P99 temp-error delta = 0.000):
  - T_measured = 4.15 ms / 4.40 ms P99 -> rho = 0.89 (-39% pass time).
  - Stop micro-tuning (rho >= 0.70); further gains require fewer rays (SSRT/voxel fallback or ReSTIR).
```

---

## 7. Optional Extensions (Deferred)

### 7.1 Power & energy-per-frame model
Omitted from core modeling by default; enable only when power, thermals, acoustics, or battery efficiency become explicit optimization targets:
$$E_{\text{frame}} = P_{\text{board}} \cdot T_{\text{frame}} \quad [\text{Joules/frame}]$$
Track $P_{\text{board}}$ (via NVML / RAPL) alongside $T_{\text{frame}}$ as a fifth Pareto axis to catch optimizations that cut frame time slightly while spiking power disproportionately (e.g., busy-spin loops or uncapped dropped `MAILBOX` frames).
