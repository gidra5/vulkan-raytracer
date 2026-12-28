# Performance Analysis Model

Formal analytical performance model used to predict execution bounds, localize bottlenecks via measured-vs-modeled residuals, and evaluate quality–cost trade-offs across the Vulkan hybrid raytracer.

Prerequisites: [Performance Engineering Guidelines](performance.md) (measure-first workflow, 10-point hardware cost checklist, profiling tools), [Architecture & System Design Guidelines](architecture.md), and [Rendering Architecture Decisions](rendering-architecture.md) (plus [Architecture Evolution Backlog](architecture-backlog.md) for deferred render-graph, multi-queue, and budgeting designs). For concrete structures and optimization patterns selected from model findings, see [Data Structures Catalog](data-structures.md) and [Performance Techniques](performance-techniques.md).

---

## 1. Model Structure & Calibrated Machine Parameters

The model operates as a **four-level hierarchy**:
1. **System & Frame Level (Sec. 2):** Critical-path DAG frame time, input-to-photon latency, peak aliased VRAM, and energy per frame.
2. **Pass & Kernel Level (Sec. 3):** Hierarchical Roofline / ECM bandwidth bounds, multi-pipe compute floors, Little's Law latency hiding (Volkov occupancy–ILP), fixed overheads, and utilization losses.
3. **Domain Sub-Models (Sec. 4):** Ray-tracing traversal/divergence, SDF & voxel traversal/voxelization, multi-queue/CPU scaling with interference, neural Vulkan–CUDA offload breakeven, Monte Carlo / perceptual quality-cost efficiency, and tail-latency decomposition.
4. **Calibration & Residual Diagnosis (Sec. 5):** Closing the loop between predicted floors and measured counters to isolate root causes.

### 1.1 Machine parameter table (calibrate once per target hardware)
Use **sustained, clock-locked empirical ceilings** rather than marketing datasheet peaks whenever possible (Sec. 5.1):

| Symbol | Parameter | Typical Calibration Source |
| --- | --- | --- |
| $R_{\text{ALU}}, R_{\text{RT}}, R_{\text{TC}}, R_{\text{Tex}}$ | Sustained GPU ALU, RT-core, Tensor-Core, and Texture/SFU throughput | Micro-bench / Nsight Compute peak SOL |
| $\text{BW}_{\text{L1}}, \text{BW}_{\text{L2}}, \text{BW}_{\text{VRAM}}, \text{BW}_{\text{PCIe}}$ | Sustained GPU L1/LDS, L2, VRAM, and host↔device PCIe bandwidth (GB/s) | Copy / bandwidth kernel + PCIe staging bench |
| $t_{\text{L1}}, t_{\text{L2}}, t_{\text{VRAM}}$ | Effective GPU L1, L2, and VRAM round-trip latency (cycles or ns) | Pointer-chase latency kernel / vendor spec |
| $N_{\text{SM}}, w_{\text{warp}}, W_{\max}, R_{\text{SM}}, S_{\text{SM}}$ | GPU SMs/CUs, warp/subgroup width, max warps/SM, registers/SM, LDS/SM | `VkPhysicalDeviceProperties2` + vendor arch |
| $P_{\text{CPU}}, \text{BW}_{\text{CPU,L1/L2/L3/DRAM}}, N_{\text{MSHR}}$ | CPU core count, cache/DRAM bandwidths, per-core outstanding miss slots | STREAM / `criterion` bandwidth & latency benches |
| $t_{\text{submit}}, t_{\text{barrier}}, t_{\text{ext\_sync}}$ | Baseline Vulkan queue submit, pipeline barrier, and Vulkan–CUDA timeline handoff | Calibrated Vulkan timestamp micro-bench |
| $T_{\text{refresh}}, P_{\text{board}}$ | Display refresh interval ($1/\text{Hz}$) and steady-state GPU power draw (W) | WSI mode + NVML telemetry |

---

## 2. Level 1: System & Frame-Level Model

### 2.1 Multi-queue frame DAG and steady-state frame time
Model a frame as a directed acyclic graph $G = (V, E)$ of render-graph passes, CPU stages, and neural inference streams. Each node $v \in V$ has duration $T_v$, and each dependency edge $(u, v) \in E$ has synchronization/barrier/handoff latency $S_{u,v}$.

The GPU/CUDA critical path is the longest weighted path from frame start to presentation:
$$T_{\text{GPU,crit}} = \max_{\pi \in \text{paths}(G)} \left(\sum_{v \in \pi} T_v + \sum_{(u,v) \in \pi} S_{u,v}\right)$$

Steady-state frame interval (throughput limit) is bounded by the slowest pipelined stage plus unhidden pipeline bubbles:
$$T_{\text{frame}} = \max\!\Big(T_{\text{CPU,total}},\; T_{\text{GPU,crit}},\; T_{\text{present\_min}}\Big) + T_{\text{bubble}}$$
- $T_{\text{CPU,total}}$: total critical-path CPU simulation + command recording + submission time.
- $T_{\text{present\_min}}$: display-imposed floor ($T_{\text{refresh}}$ under VSync `FIFO`; $0$ under uncapped `MAILBOX`/`IMMEDIATE`).
- $T_{\text{bubble}}$: GPU idle gaps caused by CPU starvation, mid-frame host waits, or over-strict barriers.

### 2.2 Input-to-photon latency model (queueing depth)
Throughput ($1/T_{\text{frame}}$) and interactive latency are distinct. End-to-end input-to-photon latency is:
$$L_{\text{i2p}} = T_{\text{input\_poll}} + T_{\text{sim}} + T_{\text{CPU\_submit}} + Q_{\text{queue}} + T_{\text{GPU,crit}} + T_{\text{scanout\_wait}}$$
- **Frames-in-flight queue delay:** Without display pacing, $N$ frames in flight create $Q_{\text{queue}} \approx (N - 1) \cdot T_{\text{frame}}$ of buffered latency (Little's Law: $L = \lambda W$, [architecture-backlog.md 3](architecture-backlog.md#3-presentation-pacing--queue-depth-tuning)).
- **Pacing reduction:** Using `VK_KHR_present_wait` / `VK_EXT_present_timing` shifts CPU wake-up just-in-time before the GPU finishes the prior frame, collapsing $Q_{\text{queue}} \to 0$ when $T_{\text{CPU}} + T_{\text{GPU,crit}} < T_{\text{refresh}}$.
- **Decoupled UI latency:** When UI composites independently over the latest completed scene image ([architecture-backlog.md 2](architecture-backlog.md#2-decoupled-ui--scene--input-loops--pausable-renderer)), UI latency follows $L_{\text{i2p,UI}}$ with $T_{\text{GPU,UI}} \ll T_{\text{GPU,scene}}$.

### 2.3 Peak memory and transient aliasing model
Peak device (or host) memory is the sum of persistent allocations, maximum simultaneously live transient render-graph resources, and allocator fragmentation:
$$M_{\text{peak}} = M_{\text{persistent}} + \max_{p \in \text{passes}} \left(\sum_{r \in \text{live}(p)} M_r\right) + M_{\text{frag}}$$
- Without transient heap aliasing, the middle term degrades to $\sum_{\text{all } r} M_r$.
- Under TLSF/`OffsetAllocator` sub-allocation, budget $M_{\text{frag}} \approx 0.05\text{–}0.10 \cdot M_{\text{dynamic}}$.
- **Hard cliff condition:** Whenever $M_{\text{peak}} > M_{\text{VRAM,avail}}$, drivers page across PCIe ($\text{BW}_{\text{VRAM}} \to \text{BW}_{\text{PCIe}}$, a $15\times\text{–}40\times$ collapse). Treat $M_{\text{peak}} \le 0.90 \cdot M_{\text{VRAM,avail}}$ as a hard feasibility constraint.

### 2.4 Energy-per-frame model
$$E_{\text{frame}} = P_{\text{board}} \cdot T_{\text{frame}} \quad [\text{Joules/frame}]$$
Track $E_{\text{frame}}$ alongside $T_{\text{frame}}$ to detect optimizations that burn disproportionate power (e.g., busy-spin loops or unthrottled dropped `MAILBOX` frames).

---

## 3. Level 2: Pass & Kernel Bound Model

For any single CPU loop or GPU/CUDA pass $v$, model execution time as the **maximum of four physical resource floors**, scaled by **execution efficiency**:
$$T_v = \frac{\max\!\Big(T_{\text{comp}}(v),\; T_{\text{mem}}(v),\; T_{\text{lat}}(v),\; T_{\text{fixed}}(v)\Big)}{\eta_{\text{eff}}(v)}$$

The largest term inside $\max(\dots)$ identifies the **binding regime**; optimizing any smaller term yields zero speedup until the binding term drops below it.

### 3.1 Compute & specialized-unit floor
$$T_{\text{comp}}(v) = \max\!\left(\frac{W_{\text{ALU}}}{R_{\text{ALU}}},\; \frac{W_{\text{RT}}}{R_{\text{RT}}},\; \frac{W_{\text{TC}}}{R_{\text{TC}}},\; \frac{W_{\text{Tex/SFU}}}{R_{\text{Tex/SFU}}}\right)$$
where $W_u$ is mandatory useful work on unit $u$ (FLOPs, ray-box/ray-tri queries, Tensor MMA ops, texture taps).

### 3.2 Hierarchical memory-bandwidth floor (Cache-Aware Roofline, ECM & AMAT)
Compute traffic at every memory tier $k \in \{\text{L1/LDS},\; \text{L2/LLC},\; \text{DRAM/VRAM},\; \text{PCIe}\}$:
$$T_{\text{mem}}(v) = \max_{k} \frac{B_k(v)}{\text{BW}_k}, \qquad B_k(v) = B_{\text{useful}}(v) \cdot \alpha_{\text{coalesce}} \cdot \alpha_{\text{miss},k} \cdot \alpha_{\text{spill}}$$
- **Operational Intensity at tier $k$:** $I_k = W / B_k$ vs. hardware **Ridge Point** $I_k^* = R_{\max} / \text{BW}_k$.
  - $I_k < I_k^*$ → **Memory-bound at tier $k$** (compress data, switch AoS→SoA, fuse passes, tile into L1/LDS).
  - $I_k \ge I_k^*$ → **Compute-bound** (reduce work, use LUTs/bitwise ops, shift to FP16/INT8/Tensor Cores).
- **Traffic amplification multipliers ($\ge 1$):**
  - $\alpha_{\text{coalesce}}$: wasted cache-line/128B-sector bytes from scattered or AoS stride loads.
  - $\alpha_{\text{miss},k}$: working-set spillover past tier $k$ capacity (compulsory + capacity + conflict misses).
  - $\alpha_{\text{spill}}$: GPU register spills to VRAM-backed local memory (target $= 1.0$, zero spills).
- **CPU ECM (Execution-Cache-Memory) refinement:** For CPU streaming loops, account for non-overlapping in-core execution ($T_{\text{nOL}}$) plus sequential cache-line transfers when hardware does not hide them completely:
  $$T_{\text{CPU,ECM}} = \max\!\Big(T_{\text{OL}},\; T_{\text{nOL}} + T_{\text{L1}\leftrightarrow\text{L2}} + T_{\text{L2}\leftrightarrow\text{L3}} + T_{\text{L3}\leftrightarrow\text{DRAM}}\Big)$$
- **Cache AMAT & software-cache breakeven:** For any hardware cache tier or software/rendering cache (VSM pages, bricks, shaders, cached rays) with hit rate $h$ and miss rate $m = 1 - h$:
  $$\text{AMAT}_k = t_{\text{hit},k} + m_k \cdot t_{\text{miss},k}$$
  Even a small miss rate ($m = 0.05$) into a $50\times$-slower tier triples effective latency. A software cache beats direct recomputation only when its hit rate clears the **invalidation-adjusted breakeven**:
  $$h \cdot t_{\text{hit}} + (1 - h)(t_{\text{hit}} + t_{\text{compute}} + t_{\text{fill}}) + t_{\text{invalidate}} < t_{\text{recompute}} \implies h > h^* = \frac{t_{\text{hit}} + t_{\text{fill}} + t_{\text{invalidate}}}{t_{\text{compute}} + t_{\text{fill}}}$$
  Expect a sharp **working-set cliff** whenever active working set $W$ crosses cache capacity $C$ (see [performance-techniques.md 11](performance-techniques.md#11-cache-theory-hitsmisses-coherency-mutations--eviction) for miss taxonomy, dirty/invalidation modes, and scan-resistant policies).

### 3.3 Latency-hiding & occupancy floor (Little's Law, Hong–Kim & Volkov)
By **Little's Law** ($L = \lambda W$), sustaining bandwidth $\text{BW}_k$ across latency $t_{\text{lat},k}$ with request size $b_{\text{req}}$ requires at least:
$$L_{\text{req},k} = \frac{\text{BW}_k \cdot t_{\text{lat},k}}{b_{\text{req}}}$$
concurrent in-flight memory transactions (similarly, hiding ALU pipeline latency $t_{\text{pipe}}$ requires $\text{IssueRate} \times t_{\text{pipe}}$ independent instructions).

- **CPU concurrency:** $L_{\text{actual}} = \min(L_{\text{MLP}},\; N_{\text{MSHR}})$. Pointer chasing forces $L_{\text{MLP}} = 1$, collapsing throughput to $b_{\text{req}} / t_{\text{lat}}$ regardless of peak DRAM bandwidth.
- **GPU concurrency (Hong–Kim TLP × Volkov ILP):**
  $$L_{\text{actual,SM}} = W_{\text{active}} \cdot \text{ILP}_{\text{warp}}, \qquad W_{\text{active}} = \min\!\left(W_{\max},\; \left\lfloor\frac{R_{\text{SM}}}{r_{\text{warp}}}\right\rfloor,\; \left\lfloor\frac{S_{\text{SM}}}{s_{\text{wg}}}\right\rfloor w_{\text{wg}}\right)$$
  where $r_{\text{warp}}$ is registers per warp, $s_{\text{wg}}$ is LDS per workgroup, and $w_{\text{wg}}$ is warps per workgroup.
- **Latency-bound regime:** Whenever $L_{\text{actual}} < L_{\text{req},k}$, effective throughput scales down proportionally:
  $$T_{\text{lat}}(v) \approx T_{\text{mem},k}(v) \cdot \frac{L_{\text{req},k}}{L_{\text{actual}}}$$
- **Volkov's Occupancy Principle:** Raising $W_{\text{active}}$ past the knee where $L_{\text{actual}} \ge L_{\text{req}}$ brings no latency-hiding gain and frequently *degrades* $T_v$ by shrinking registers per thread (raising $\alpha_{\text{spill}}$) or shrinking L1 cache per warp (raising $\alpha_{\text{miss}}$). High ILP at moderate occupancy (~40–66%) often beats 100% occupancy.

### 3.4 Fixed overhead floor
$$T_{\text{fixed}}(v) = t_{\text{launch}} + N_{\text{draws}} t_{\text{draw}} + N_{\text{desc}} t_{\text{desc}} + N_{\text{bar}} t_{\text{barrier}} + t_{\text{sync}}$$
Captures non-scalable driver, launch, descriptor-update, barrier, and cross-queue/thread wake-up costs. Dominates tiny dispatches, unbatched draws, and overly fine-grained CPU tasks.

### 3.5 Execution efficiency factor
$$\eta_{\text{eff}}(v) = \eta_{\text{lane}} \cdot \eta_{\text{tail}} \cdot \eta_{\text{spec}} \cdot \eta_{\text{contention}}$$
- $\eta_{\text{lane}}$: mean active SIMD/SIMT lane ratio (falls sharply under ray/branch divergence).
- $\eta_{\text{tail}}$: wave-quantization efficiency $N_{\text{wg}} / (\lceil N_{\text{wg}} / N_{\text{wg,wave}} \rceil \cdot N_{\text{wg,wave}})$ when workgroup count is small or unbalanced.
- $\eta_{\text{spec}}$: CPU retiring fraction after branch mispredictions (TMAM `1 - BadSpeculation`).
- $\eta_{\text{contention}}$: loss from atomic serialization, mutex contention, or LDS 32-way bank conflicts.

---

## 4. Level 3: Domain-Specific Sub-Models

### 4.1 Ray-tracing traversal and shading model
Total rays per frame across $W \times H$ pixels with samples per pixel $\text{SPP}$, mean bounce path length $\bar{\ell}_{\text{path}}$, and shadow/NEE factor $\gamma_{\text{shadow}}$:
$$N_{\text{rays}} = W \cdot H \cdot \text{SPP} \cdot \bar{\ell}_{\text{path}} \cdot (1 + \gamma_{\text{shadow}})$$

Expected ray-tracing pass time splits cleanly into **traversal** and **shading**, each penalized by warp divergence $D \ge 1$ ($D = \text{max-in-warp} / \text{mean-in-warp}$):
$$T_{\text{RT}} \approx \frac{N_{\text{rays}}}{N_{\text{SM}} \cdot w_{\text{warp}}} \cdot \Big[ D_{\text{trav}} \big(\bar{n}_{\text{box}} c_{\text{box}} + \bar{n}_{\text{tri}} c_{\text{tri}} + \bar{n}_{\text{ah}} c_{\text{ah}}\big) + D_{\text{shade}}\, c_{\text{shade}} \Big]$$
- **SAH / BVH quality** governs $\bar{n}_{\text{box}}, \bar{n}_{\text{tri}}$; BLAS compaction cuts $B_{\text{L2/VRAM}}$ per node.
- **`OPAQUE` flags & Opacity Micromaps** eliminate $\bar{n}_{\text{ah}} c_{\text{ah}}$ (`any-hit` interruptions).
- **Shadow ray flags** (`TERMINATE_ON_FIRST_HIT`) shrink $\bar{n}_{\text{box}}$ and $D_{\text{trav}}$.
- **SER (`HitObject` reorder) / Wavefront compaction & ray sorting** drive $D_{\text{shade}} \to 1$ and $\eta_{\text{lane}} \to 1$, paying an explicit reorder/compaction cost $T_{\text{reorder}}$ that wins whenever $(D_{\text{shade}} - 1) \cdot T_{\text{shade,ideal}} > T_{\text{reorder}}$.

### 4.2 SDF & voxel traversal cost model
- **SDF sphere/segment tracing:**
  $$T_{\text{SDF}} \approx \frac{N_{\text{rays}}}{N_{\text{SM}} \cdot w_{\text{warp}}} \cdot D_{\text{march}} \cdot \Big(c_{\text{skip}} + \bar{k}_{\text{steps}} \cdot c_{\text{eval}}\Big)$$
  Empty-space skipping (primitive BVH, sparse brickmap DDA, clipmap, NanoVDB) trades tiny $c_{\text{skip}}$ for large cuts in $\bar{k}_{\text{steps}}$; over-relaxation ($\omega \in (1, 2)$), local Lipschitz segment tracing, and cone termination ($\epsilon(t) \propto t$) reduce both $\bar{k}_{\text{steps}}$ and grazing-angle warp divergence $D_{\text{march}}$.
- **Voxel hierarchical DDA & cone tracing:**
  $$T_{\text{voxel}} \approx \frac{N_{\text{rays}}}{N_{\text{SM}} \cdot w_{\text{warp}}} \cdot D_{\text{dda}} \cdot \Big(\bar{k}_{\text{coarse}} c_{\text{ind}} + \bar{k}_{\text{leaf}} c_{\text{bit}} + c_{\text{attrib}}\Big)$$
  Decoupling 1-bit occupancy bricks/64-tree masks ($c_{\text{bit}}$, L1/L2 resident) from shaded material/radiance attributes ($c_{\text{attrib}}$, fetched once on hit) keeps traversal bandwidth low; distance skip-fields cut $\bar{k}_{\text{coarse}}$, while **Voxel Cone Tracing (VCT)** bounds steps to $\bar{k}_{\text{cone}} = O(\log(\text{dist}/d_0))$ by climbing mip/clipmap cascades as the cone widens.
- **Dynamic voxelization & clipmap maintenance:** Account separately for update cost $T_{\text{vox\_update}} = T_{\text{voxelize}}(\text{dirty tris}) + T_{\text{mip/inject}}(\text{active bricks})$; toroidal clipmap scrolling and dirty-brick bitsets keep static world regions out of per-frame rebuild budgets.

### 4.3 Parallel scaling and multi-queue overlap model
- **CPU scaling (Amdahl + sync tax):** For fixed work with parallel fraction $f$ across $p$ cores:
  $$T_{\text{CPU}}(p) = T_1 \left((1 - f) + \frac{f}{p}\right) + T_{\text{sync}}(p)$$
  Stop adding threads once $\frac{\partial T_{\text{sync}}}{\partial p} \ge \frac{f T_1}{p^2}$. Under scaled resolution/SPP (Gustafson), efficiency holds only if $T_{\text{sync}}(p)$ and per-core cache footprints stay bounded.
- **GPU async compute / transfer overlap gain:** Overlapping an async pass $T_{\text{async}}$ with graphics work $T_{\text{gfx}}$ yields net savings:
  $$\Delta T_{\text{overlap}} = \min(T_{\text{gfx}}, T_{\text{async}}) - \big(S_{\text{fork}} + S_{\text{join}} + \Delta T_{\text{interfere}}\big)$$
  where $\Delta T_{\text{interfere}} \ge 0$ is slowdown from competing for the same DRAM/L2 bandwidth or SM slots. Async compute wins strongly only when the overlapped passes bind **different** resources (e.g., ALU/RT compute overlapping depth/raster/DMA transfer) and $\Delta T_{\text{overlap}} > 0$.

### 4.4 Neural rendering and Vulkan–CUDA offload breakeven model
Total cost of a neural pass using external CUDA/TensorRT inference:
$$T_{\text{neural}} = S_{\text{Vk}\to\text{CUDA}} + T_{\text{convert}} + \max\!\left(\frac{W_{\text{MAC}}}{R_{\text{TC}}(\text{prec})},\; \frac{B_{\text{weights}} + B_{\text{act}}}{\text{BW}_{\text{VRAM}}}\right) + S_{\text{CUDA}\to\text{Vk}}$$
- **Offload breakeven vs. classical pass:** Pure latency win requires $T_{\text{neural}} < T_{\text{classical}}$; Pareto win allows $T_{\text{neural}} \ge T_{\text{classical}}$ only if quality gain ($\Delta\text{HDR-FLIP}$, $\Delta E_{\text{temp}}$) dominates at equal frame time (Sec. 4.5).
- **Inline Cooperative Matrix vs. TensorRT split:** Inline Vulkan Cooperative Matrices/Vectors set $S_{\text{Vk}\to\text{CUDA}} = S_{\text{CUDA}\to\text{Vk}} = T_{\text{convert}} = 0$, winning whenever $T_{\text{infer}}$ is small (micro-MLPs 16–64 wide); TensorRT + CUDA Graphs wins once network $W_{\text{MAC}}$ is large enough to amortize cross-API handoffs.

### 4.5 Stochastic rendering quality–cost efficiency model
Because Monte Carlo variance decays as $\sigma^2 \propto C_{\text{var}} / \text{SPP}$ while linear cost grows as $T \propto c_{\text{spp}} \cdot \text{SPP}$, compare unbiased estimators using **equal-time rendering efficiency**:
$$\eta_{\text{MC}} = \frac{1}{T_{\text{frame}} \cdot \sigma^2}$$
An algorithm that doubles $T_{\text{frame}}$ is a net win if and only if it reduces variance by $> 2\times$ (raising $\eta_{\text{MC}}$).

For **hybrid, denoised, and neural pipelines** (where bias and temporal artifacts matter), decompose error into perceptual spatial error $E_{\text{FLIP}}$ (mean/P99 HDR-FLIP) and temporal stability error $E_{\text{temp}}$, and formulate tuning as constrained Pareto optimization matching the active budget mode ([architecture-backlog.md 7](architecture-backlog.md#7-hybrid-pipeline-contracts--perfquality-budgeting)):
- **Perf-priority:** $\displaystyle \min_{\theta}\; \big(E_{\text{FLIP}}(\theta),\; E_{\text{temp}}(\theta)\big)$ subject to $T_{\text{P99}}(\theta) \le T_{\text{budget}}$ and $M_{\text{peak}}(\theta) \le M_{\text{budget}}$.
- **Quality-priority:** $\displaystyle \min_{\theta}\; \big(T_{\text{total}}(\theta),\; E_{\text{frame}}(\theta)\big)$ subject to $E_{\text{FLIP}}(\theta) \le E_{\text{target}}$ and $E_{\text{temp}}(\theta) \le E_{\text{temp,target}}$.

### 4.6 Tail-latency and variance decomposition model
Decompose tail frame time into steady baseline, continuous scene variance, and discrete hitches:
$$T_{\text{P99}} = T_{\text{median}} + \Delta_{\text{scene}} + \Delta_{\text{hitch}}$$
- $\Delta_{\text{scene}}$: smooth variation from camera angle, visible lights, ray divergence, or rigid-body clusters → mitigated by adaptive budgets, SER/compaction, and balanced BVHs.
- $\Delta_{\text{hitch}}$: sharp outliers ($T_{\text{P99.9}} \gg T_{\text{P95}}$) from pipeline compiles, heap reallocations, TLAS/BLAS rebuild spikes, or OS scheduling → eliminated structurally via `VkPipelineCache`, pre-allocated arenas/rings, and async builds ([performance.md 6.2](performance.md#62-tail-latency-variance-and-energy-analysis)).

---

## 5. Model Calibration, Residual Diagnosis & Worked Example

### 5.1 Calibration checklist
Before trusting absolute predictions on a new machine or driver:
1. Lock GPU clocks via NVML and warm up to steady temperature ([performance.md 3.3](performance.md#33-controlled-execution-protocol)).
2. Measure empirical $\text{BW}_{\text{VRAM}}$ (large aligned buffer copy), $\text{BW}_{\text{PCIe}}$ (staging→device), $t_{\text{submit}}$, $t_{\text{barrier}}$, and $S_{\text{Vk}\leftrightarrow\text{CUDA}}$.
3. Record calibrated parameters in the benchmark machine manifest alongside driver and GPU IDs ([performance.md 3.5](performance.md#35-reproducibility-manifest-and-automated-reports)).

### 5.2 Model-vs-measurement residual diagnosis
After measuring $T_{\text{measured}}$ for a pass or loop, compute the **Speed-of-Light efficiency ratio** and **residual gap**:
$$\rho = \frac{T_{\text{ideal\_floor}}}{T_{\text{measured}}}, \qquad \Delta T = T_{\text{measured}} - T_{\text{ideal\_floor}}$$
where $T_{\text{ideal\_floor}} = \max(T_{\text{comp}}, T_{\text{mem,ideal}}, T_{\text{fixed,min}})$ assumes ideal coalescing, zero spills, and $\eta_{\text{eff}} = 1$.

| Efficiency $\rho$ | Dominant Residual Cause | Confirming Profiler Counter | Action |
| --- | --- | --- | --- |
| $\rho \ge 0.70$ | Near hardware floor | Compute SOL% or DRAM/L2 SOL% $\ge 70\%$ | Stop micro-tuning; reduce **algorithmic work $W$ or bytes $B_{\text{useful}}$** (compression, pass fusion, sampling/ReSTIR, LOD) |
| $\rho < 0.70$, high DRAM/L2 traffic vs. $B_{\text{useful}}$ | Traffic amplification ($\alpha_{\text{coalesce}}, \alpha_{\text{miss}}, \alpha_{\text{spill}} > 1$) | Low L1/L2 sector efficiency, high LLC misses, `Local Memory > 0` | Switch to SoA/AoSoA, shrink ray payload, tile into LDS, eliminate register spills |
| $\rho < 0.70$, both Compute & Mem SOL% low | Latency-bound ($L_{\text{actual}} < L_{\text{req}}$) or bubbles ($T_{\text{bubble}}$) | High Long Scoreboard / Barrier / Wait warp stalls; timeline idle gaps | Increase ILP or occupancy (check Volkov balance), remove sync barriers/stalls, batch submissions |
| $\rho < 0.70$, high active cycles but low useful ops | Efficiency loss ($\eta_{\text{lane}}, \eta_{\text{tail}}, \eta_{\text{spec}}, \eta_{\text{contention}} \ll 1$) | Low active-lane % / RT divergence, TMAM Bad Speculation, atomic/bank conflicts | SER / wavefront compaction, subgroup-aggregated atomics, branchless/bitwise paths, LDS padding |

### 5.3 Worked analysis worksheet (example: 1440p 1-bounce diffuse GI pass)
Use this compact template in design notes or experiment logs before and after optimizing a pass:

```text
Pass: Diffuse GI HWRT + Shade (2560x1440 = 3.69M pixels, 1 spp, 1 bounce + 1 NEE shadow ray)
Target Machine (calibrated): BW_VRAM = 700 GB/s, R_ALU = 30 TFLOP/s, R_RT = 2.0 GRays/s, N_SM = 60

1. Ideal Floors (before divergence/amplification):
   - Rays: 3.69M GI + 3.69M shadow = 7.38M rays  -> T_RT_ideal  = 7.38M / 2.0G     = 3.69 ms (incl. trav)
   - Useful VRAM traffic: ~128 B/pixel (G-buf + mat + reservoir + out) = 472 MB
     -> T_mem_ideal = 0.472 GB / 700 GB/s                                         = 0.67 ms
   - Shading ALU: ~300 FLOPs/px -> 1.11 GFLOPs    -> T_ALU_ideal = 1.11G / 30T    = 0.04 ms
   -> Predicted ideal floor: T_ideal_floor = 3.69 ms (RT-bound, I_DRAM low but RT pipe dominates)

2. Measured Baseline (Nsight Graphics + Vulkan timestamps, median / P99):
   - T_measured = 6.80 ms / 7.45 ms  -> Efficiency rho = 3.69 / 6.80 = 0.54 (Delta = +3.11 ms)
   - Counters: Active lane efficiency eta_lane = 0.58; Local Mem spills = 16 B/thread;
     any-hit invocations on foliage = 22% of rays.

3. Residual Attribution & Targeted Fixes:
   - Fix A (alpha_spill -> 1): Pack ray payload from 96 B -> 40 B (FP16 + octahedral normal).
   - Fix B (n_ah -> 0): Mark opaque geometry OPAQUE + bake OMM for cutout foliage.
   - Fix C (D_shade -> 1): Insert HitObject SER reorderThreadEXT() by material ID before shading.

4. Re-Measured Result (same seed, locked clocks, HDR-FLIP delta = 0.000):
   - T_measured = 4.15 ms / 4.40 ms  -> Efficiency rho = 0.89 (-39% pass time, 0 quality loss).
   - Next bottleneck: now near RT floor (rho = 0.89); further gains require fewer rays (SSRT hybrid
     fallback or half-res / ReSTIR GI), not shader micro-tuning.
```
