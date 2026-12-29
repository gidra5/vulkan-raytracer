# Rendering & GPU Performance Model

Rendering-, Vulkan-, GPU-, ray-tracing-, voxel-, and neural-specific sub-models and hardware specializations. These compose orthogonally with the project-agnostic 3-tier hardware ladder in [Performance Analysis Model](performance-model.md) following its routing rule ([performance-model.md 1.1](performance-model.md#11-decision-rule-which-model-to-use)).

Prerequisites: [Performance Analysis Model](performance-model.md), [Rendering & GPU Performance Guidelines](rendering-performance.md), and [Rendering Architecture Decisions](rendering-architecture.md) (plus [Architecture Evolution Backlog](architecture-backlog.md) for deferred multi-queue, aliasing, and budgeting designs).

---

## 1. GPU Machine Parameters & Hardware Specializations

Calibrate GPU ceilings once per workstation and store them in the gitignored `hardware-profile.toml` at the repo root ([performance-model.md 1.3](performance-model.md#13-local-hardware-profile-convention-gitignored)):

| Symbol | GPU / Vulkan Parameter | Calibration Source |
| --- | --- | --- |
| $R_{\text{ALU}}, R_{\text{RT}}, R_{\text{TC}}, R_{\text{Tex}}$ | Sustained GPU ALU, RT-core, Tensor-Core, and Texture/SFU throughput | Clock-locked micro-bench / Nsight Compute SOL |
| $\text{BW}_{\text{L1}}, \text{BW}_{\text{L2}}, \text{BW}_{\text{VRAM}}, \text{BW}_{\text{PCIe}}$ | Sustained L1/LDS, L2, VRAM, and host↔device PCIe bandwidth (GB/s) | Aligned copy kernel + PCIe staging bench |
| $t_{\text{L1}}, t_{\text{L2}}, t_{\text{VRAM}}$ | Effective GPU L1, L2, and VRAM round-trip latency (cycles or ns) | Pointer-chase kernel / vendor arch spec |
| $N_{\text{SM}}, S_{\text{sched}}, w_{\text{warp}}, W_{\max}, R_{\text{SM}}, S_{\text{SM}}$ | SMs/CUs, warp schedulers/SM, subgroup width, max warps/SM, registers/SM, LDS/SM | `VkPhysicalDeviceProperties2` + vendor arch |
| $t_{\text{submit}}, t_{\text{barrier}}, t_{\text{ext\_sync}}, T_{\text{refresh}}$ | Vulkan submit, barrier, Vulkan–CUDA handoff latency, display refresh interval | Calibrated Vulkan timestamp bench + WSI |

**Rendering specializations of Hardware Tiers 1–4 ([performance-model.md 2–5](performance-model.md#2-tier-1-back-of-the-envelope-sanity-floor)):**
- **VRAM cliff (Tier 1):** Keep $M_{\text{peak}} \le 0.90 \cdot M_{\text{VRAM,avail}}$; exceeding VRAM triggers PCIe paging ($\text{BW}_{\text{VRAM}} \to \text{BW}_{\text{PCIe}}$, a $15\times\text{–}40\times$ collapse). With render-graph transient aliasing, budget $M_{\text{frag}} \approx 0.05\text{–}0.10 \cdot M_{\text{dynamic}}$ for TLSF/`OffsetAllocator`.
- **Swapchain queueing & decoupled UI (Tier 2):** Without pacing, $N$ frames in flight add $Q_{\text{queue}} \approx (N - 1) T_{\text{frame}}$ to input-to-photon latency ([architecture-backlog.md 3](architecture-backlog.md#3-presentation-pacing--queue-depth-tuning)); `VK_KHR_present_wait` collapses $Q_{\text{queue}} \to 0$ when $T_{\text{CPU}} + T_{\text{GPU,crit}} < T_{\text{refresh}}$. When UI composites independently ([architecture-backlog.md 2](architecture-backlog.md#2-decoupled-ui--scene--input-loops--pausable-renderer)), UI latency follows $T_{\text{GPU,UI}} \ll T_{\text{GPU,scene}}$.
- **GPU occupancy & Volkov ILP balance (Tier 3):** Specialize [performance-model.md 4.2](performance-model.md#42-latency-hiding--concurrency-floor-littles-law--ilp-balance) via Hong–Kim TLP × Volkov ILP:
  $$L_{\text{actual,SM}} = W_{\text{active}} \cdot \text{ILP}_{\text{warp}}, \qquad W_{\text{active}} = \min\!\left(W_{\max},\; \left\lfloor\frac{R_{\text{SM}}}{r_{\text{warp}}}\right\rfloor,\; \left\lfloor\frac{S_{\text{SM}}}{s_{\text{wg}}}\right\rfloor w_{\text{wg}}\right)$$
  High ILP at ~40–66% occupancy often outperforms 100% occupancy by avoiding VGPR spills ($\alpha_{\text{spill}} > 1$) and L1 cache pressure ($\alpha_{\text{miss}} > 1$).
- **GPU ISA, warp-IPC & pipe-pressure analysis (Tier 4, optional):** Specialize [performance-model.md 5](performance-model.md#5-tier-4-in-core-isa-ipc--port-pressure-refinement-optional) for proven compute-bound shaders. GPUs execute warps in-order without OoO µop cracking (complex ops are lowered at compile time into multi-instruction SASS/ISA sequences), measure IPC in **warp instructions per cycle per SM** (useful throughput $= \text{IPC} \times \eta_{\text{lane}}$), and hide instruction latency across $W_{\text{active,sched}}$ resident warps per scheduler:
  $$C_{\text{SM}} \ge \max\!\left(\frac{N_{\text{inst}}}{S_{\text{sched}} \cdot W_{\text{issue,sched}}},\; \max_{p \in \text{pipes}} U_p,\; \frac{L_{\text{dep}}}{W_{\text{active,sched}}}\right)$$
  Dependency chains $L_{\text{dep}}$ surface only when low occupancy per scheduler leaves too few warps to cover latency (`Wait` / `Short Scoreboard` stalls).

| Vendor | Throughput / Latency Tables | Disassembly & Static Analysis | Hardware IPC & Stall Counters |
| --- | --- | --- | --- |
| **NVIDIA** | Official throughput: CUDA C++ Guide *Arithmetic Instructions* (ops/clk/SM by `sm_XX`); SASS latencies from community microbenchmarks (e.g., Jia et al.) & SASS control-code stall counts | `nvdisasm` / `cuobjdump`, **Nsight Graphics Shader Profiler** (compiled Vulkan SASS + per-line stalls) | **Nsight Compute / Graphics:** Executed & Issued IPC Active, pipe % (`FMA`, `ALU`, `LSU`, `XU/SFU`, `Tensor HMMA`, `Uniform`, `Tex`), Warp Stall Reasons |
| **AMD** | Official **RDNA / CDNA ISA Reference Guides** (encodings, pipe rates, dual-issue rules, `s_waitcnt`) | **Radeon GPU Analyzer (`RGA`)** (offline Vulkan SPIR-V → ISA, VGPR/SGPR counts & live-register ranges) | **Radeon GPU Profiler (`RGP`)** + **SQTT** (cycle-by-cycle wave instruction timeline) |
| **Intel Xe** | Official Xe ISA manuals | Intel IGC ISA dumps | **Intel GPA / VTune GPU** (EU active/stalled cycles, math/send pipe mix) |

---

## 2. Independent Rendering & GPU Sub-Models

Use standalone for algorithmic/offload/quality comparisons, or feed their workload counts into Hardware Tiers 1–3.

### 2.1 Ray-tracing traversal and shading model
With $N_{\text{rays}} = W \cdot H \cdot \text{SPP} \cdot \bar{\ell}_{\text{path}} \cdot (1 + \gamma_{\text{shadow}})$ and warp divergence multipliers $D = \text{max-in-warp}/\text{mean-in-warp} \ge 1$:
$$T_{\text{RT}} \approx \frac{N_{\text{rays}}}{N_{\text{SM}} \cdot w_{\text{warp}}} \cdot \Big[ D_{\text{trav}} \big(\bar{n}_{\text{box}} c_{\text{box}} + \bar{n}_{\text{tri}} c_{\text{tri}} + \bar{n}_{\text{ah}} c_{\text{ah}}\big) + D_{\text{shade}}\, c_{\text{shade}} \Big]$$
- SAH/CWBVH quality governs $\bar{n}_{\text{box}}, \bar{n}_{\text{tri}}$; `OPAQUE`/OMM flags eliminate $\bar{n}_{\text{ah}} c_{\text{ah}}$.
- SER (`HitObject`) or wavefront sorting/compaction wins whenever $(D_{\text{shade}} - 1) \cdot T_{\text{shade,ideal}} > T_{\text{reorder}}$.

### 2.2 SDF & voxel traversal, cone tracing, and voxelization model
- **SDF sphere/segment tracing:**
  $$T_{\text{SDF}} \approx \frac{N_{\text{rays}}}{N_{\text{SM}} \cdot w_{\text{warp}}} \cdot D_{\text{march}} \cdot \Big(c_{\text{skip}} + \bar{k}_{\text{steps}} \cdot c_{\text{eval}}\Big)$$
  Empty-space skipping cuts $\bar{k}_{\text{steps}}$; over-relaxation ($\omega \in (1, 2)$), local Lipschitz segment tracing, and cone termination ($\epsilon(t) \propto t$) cut both $\bar{k}_{\text{steps}}$ and grazing-angle warp divergence $D_{\text{march}}$.
- **Voxel hierarchical DDA & cone tracing:**
  $$T_{\text{voxel}} \approx \frac{N_{\text{rays}}}{N_{\text{SM}} \cdot w_{\text{warp}}} \cdot D_{\text{dda}} \cdot \Big(\bar{k}_{\text{coarse}} c_{\text{ind}} + \bar{k}_{\text{leaf}} c_{\text{bit}} + c_{\text{attrib}}\Big)$$
  Decoupling 1-bit occupancy bricks/64-tree masks ($c_{\text{bit}}$) from hit-only attributes ($c_{\text{attrib}}$) keeps traversal bandwidth low; Voxel Cone Tracing bounds steps to $\bar{k}_{\text{cone}} = O(\log(\text{dist}/d_0))$.
- **Dynamic voxelization & clipmap updates:** $T_{\text{vox\_update}} = T_{\text{voxelize}}(\text{dirty tris}) + T_{\text{mip/inject}}(\text{active bricks})$ (bounded via toroidal clipmap scrolling and dirty-brick bitsets).

### 2.3 GPU async compute / transfer overlap model
Specializing [performance-model.md 6.2](performance-model.md#62-general-offload--pipeline-overlap-breakeven), overlapping an async compute/transfer pass $T_{\text{async}}$ with graphics work $T_{\text{gfx}}$ yields net savings:
$$\Delta T_{\text{overlap}} = \min(T_{\text{gfx}}, T_{\text{async}}) - \big(S_{\text{fork}} + S_{\text{join}} + \Delta T_{\text{interfere}}\big)$$
where $\Delta T_{\text{interfere}} \ge 0$ captures shared DRAM/L2/SM contention. Overlap wins strongly only when overlapped passes bind *different* units (e.g., ALU/RT compute overlapping depth/raster/DMA transfer).

### 2.4 Neural rendering and Vulkan–CUDA offload breakeven
Specializing [performance-model.md 6.2](performance-model.md#62-general-offload--pipeline-overlap-breakeven):
$$T_{\text{neural}} = S_{\text{Vk}\to\text{CUDA}} + T_{\text{convert}} + \max\!\left(\frac{W_{\text{MAC}}}{R_{\text{TC}}(\text{prec})},\; \frac{B_{\text{weights}} + B_{\text{act}}}{\text{BW}_{\text{VRAM}}}\right) + S_{\text{CUDA}\to\text{Vk}}$$
Inline Vulkan Cooperative Matrices set $S_{\text{Vk}\leftrightarrow\text{CUDA}} = T_{\text{convert}} = 0$ (winning on micro-MLPs 16–64 wide); TensorRT + CUDA Graphs wins once $W_{\text{MAC}}$ amortizes cross-API timeline handoffs.

### 2.5 Stochastic rendering quality–cost efficiency & temporal outlier Pareto
For unbiased Monte Carlo estimators, compare **equal-time rendering efficiency** $\eta_{\text{MC}} = \frac{1}{T_{\text{frame}} \cdot \sigma^2}$ (invariant to linear SPP scaling). For hybrid/denoised/neural pipelines, capture both global spatial accuracy ($E_{\text{FLIP}}$) and **screen-space tail percentiles of per-pixel temporal variance and error** ($\sigma^2_{\text{px,P99}},\; E_{\text{temp,P99}}$) to detect localized temporal outliers ([rendering-performance.md 2.2](rendering-performance.md#22-rendering-specific-metrics-catalog)):
- **Perf-priority:** $\min_{\theta}\; (E_{\text{FLIP}},\; E_{\text{temp,P99}},\; \sigma^2_{\text{px,P99}})$ subject to $T_{\text{P99}}(\theta) \le T_{\text{budget}}$ and $M_{\text{peak}}(\theta) \le M_{\text{budget}}$.
- **Quality-priority:** $\min_{\theta}\; T_{\text{total}}(\theta)$ subject to $E_{\text{FLIP}} \le E_{\text{target}}$ and $E_{\text{temp,P99}} \le E_{\text{temp,target}}$.

---

## 3. Worked Rendering Worksheet (Composing Domain + Hardware Ladder)

```text
Pass: Diffuse GI HWRT + Shade (2560x1440 = 3.69M px, 1 spp, 1 bounce + 1 NEE shadow ray)
Target Machine (from local hardware-profile.toml): BW_VRAM = 700 GB/s, R_ALU = 30 TFLOP/s, R_RT = 2.0 GRays/s

1. Domain Sub-Model (Sec. 2.1) -> feeds Hardware Tier 1 Sanity Gate (1 min):
   - Workload: N_rays = 3.69M GI + 3.69M shadow = 7.38M rays; B_min ~ 128 B/px = 472 MB; W_ALU ~ 1.11 GFLOPs
   - Transient targets: 68 MiB << 90% VRAM (PASS).
   - Tier 1 Floors: T_RT = 3.69 ms | T_mem = 0.67 ms | T_ALU = 0.04 ms -> T_floor = 3.69 ms <= 8.0 ms (PASS).

2. Measured Baseline (Vulkan timestamps + Nsight Graphics):
   - T_measured = 6.80 ms median / 7.45 ms P99  -> rho = 3.69 / 6.80 = 0.54 (Delta = +3.11 ms -> diagnose!).

3. Residual Attribution (Domain Sec. 2.1 + Hardware Tier 3, skipped Tier 2 since single pass):
   - Domain counters: foliage any-hit = 22% (n_ah > 0), active-lane efficiency eta_lane = 0.58 (D_shade >> 1).
   - Hardware Tier 3 counter: Local Mem spills = 16 B/thread (alpha_spill > 1).
   - Targeted fixes: mark OPAQUE + OMM, add HitObject SER, pack payload 96 B -> 40 B (FP16 + octahedral).

4. Re-Measured Result (same seed, locked clocks, HDR-FLIP & screen-space P99 temp-error delta = 0.000):
   - T_measured = 4.15 ms / 4.40 ms P99 -> rho = 0.89 (-39% pass time).
   - Stop hardware micro-tuning (rho >= 0.70); further gains return to Domain Sub-Model to cut rays
     (SSRT/voxel fallback or ReSTIR GI).
```
