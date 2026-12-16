# Round 3 Generalizability, Feasibility & `>5,000 tok/s` Multi-Stream Gate — G4 96GB (SM120)

> **Date:** `2026-12-16` | **Author:** `model-scout` | **Peer-Reviewed By:** OpenAI Codex `gpt-6.3-astra` (`reasoning_effort=xhigh`, session `01a27cb9-9d88-7832-89b6-9b789cf7f91a`)
> **Immutable v1 Reference:** `qwen4-g4-turbo-v1-586toks` (**Iter 23**: `586.2 tok/s` 8-domain `b=1` mean / `828.0` peak, `7.042 ms` GPU wall, `2,771 / 3,988 tok/s` realistic `b=32/64`, `68.35 GiB` VRAM, full 37-test PASS).
> **Hard Round 3 Constraints:** Stay on **G4 96GB (`1,459 GB/s` live STREAM BW)** — NO H100; **ZERO secondary distillation / fine-tuning / weight training**; target weights strictly **`>= FP8/Q8`**; **ZERO quality/uncensored degradation** (full 37-test parity vs Iter 0); **Generalizability/Reusability FIRST**.

---

## 1. Brutally Honest Physical Ceiling Audit (Single-Stream `b=1` vs Multi-Stream `>5,000 tok/s`)

### 1.1 Single-Stream (`b=1`) Reality Check on `1,459 GB/s` G4
Our Iter 23 (`7.042 ms` GPU wall, `4.13` effective mean AL / `5.83` peak AL) is **ALREADY at ~90–95% of the physical `W=8` linear-chain memory-bandwidth floor**:
- **Verified `W=8` weight traffic:** `~9.3–10.5 GB/cycle` -> **`6.374–7.197 ms`** STREAM floor at `1,459 GB/s` (`10.274 GB` STREAM-equivalent at `7.042 ms`).
- **Optimistic fixed-AL GPU recovery:** at most **`~0.67 ms`** -> fixed-AL ceiling is **`~648 tok/s` mean / `~915 tok/s` peak**!
- **Fatal Roofline Catch on `R3-D1` (MoE V4 `gate_up`):** Because `gate_up` reads exactly `2×` `down`'s weights (`down_v3 = 915 µs` at `99.3%` BW), `gate_up`'s physical STREAM floor is **`~1,827 µs`** vs Iter 23's already measured **`1,794 µs`**! Cutting `gate_up` to `1,300 µs` would require `2,051 GB/s` on a `1,459 GB/s` card — **physically impossible**.
- **Exact Safetensors Catch on `R3-B` (NVFP4 Draft Linears):** Direct range-header inspection of `RadixArk/Qwen4-35B-A3B-Dflash2` (`790.3 MB` total BF16) proves:
  - Quantizable 5-layer linear weights (`q/k/v/o`, `gate/up/down`, `fc`) = **`513.8 MB` BF16** -> **ALREADY `256.9 MB` FP8 in Iter 23** -> `~144.3 MB` NVFP4.
  - Non-linear tensors (`276.5 MB`) are dominated by two `candidate_selector` embedding codebooks (`2 × 127.14 MB`, sparsely indexed for `top_k=16` = `8 KB/pos`, NOT streamed!) + `21.0 MB` `conv` projections.
  - Therefore, NVFP4 draft linears save AT MOST **`112.6 MB` = `77.2 µs/step` = `+6.5 mean / +9.2 peak`**, and **just a `1.1%` AL dip erases 100% of the gain**!

| `b=1` Forecast Tier on G4 (`1,459 GB/s`, Zero Training) | 8-Domain Mean | Peak (`math_en`) | What Is Required |
|---|---:|---:|---|
| Frozen Iter 23 Baseline | `586 tok/s` | `828 tok/s` | Already achieved |
| **Realistic Without Tree (`E1 + R3-A + D3`)** | **`600–640 tok/s`** | **`850–900 tok/s`** | High generality (`4–5/5`), clean risk |
| **Realistic With Successful Tree (`+ R3-C`)** | **`630–715 tok/s`** | **`850–945 tok/s`** | Requires offline replay gate (`>=10%` AL) + branch-exact SSM/QSA/PLE rollback |
| **Aggressive Stretch** | **`730 tok/s`** | **`1,000+ tok/s`** | Note: an 8-node branching tree has max depth `<=7` (`<=994 tok/s` @ `7.04 ms`), so `1,000+` requires preserving `W=10/12` chain fallback! |

### 1.2 Multi-Stream Concurrent Output (`>5,000 tok/s` -> `5,500–7,500+ tok/s`) — MASSIVE Generalizable Headroom!
In sharp contrast to `b=1` (already near 95% of `W=8` bandwidth), **multi-stream concurrent throughput has massive untapped headroom** on G4 (`1,459 GB/s` GDDR7 + `~1,000+ TFLOPS` SM120 FP8 Tensor Cores + **`46–48 GiB` free VRAM** with PCIe Gen5 PLE offload!):
- **Why Iter 23 capped at `2,740` synth / `3,988` realistic (`b=64`):**
  1. DFlash2 `block_size=8` forced `5×` Mamba slots + `M=512` verify tokens, capping `max_running_requests=66` while **`27.3 GB` VRAM sat idle**!
  2. For **`M > 16`**, Iter 23 fell back to **BF16 cuBLAS** on all `4.6–5.3 GB` of dense/GDN/QSA/HC/`lm_head` layers instead of native SM120 **FP8 W8A8 Tensor Core GEMM** (`torch._scaled_mm` / `sgl_kernel.fp8_scaled_mm` / `fp8_blockwise_scaled_mm_sm120.cuh`)!
  3. **Code-Verified SM120 MoE Backend Catch (`sglang/srt/layers/quantization/fp8.py` L1280–1310):** On SM120, `--moe-runner-backend flashinfer_cutlass` and `flashinfer_cutedsl` have **NO FP8 MoE path** (silently fall back to `TRITON`!), and `DeepGEMM` is SM90/SM100 only. Therefore, **`TRITON` evolutionary config tuning specifically for `M ∈ {128, 256, 512, 1024}`** is the exact high-batch MoE lever on SM120!

#### Exact SM120 Multi-Stream Roofline (`1,459 GB/s`, FP8 W8A8 dense+`lm_head`, FP4 KV, `--mamba-ssm-dtype bfloat16` = `30.5 MiB/req` [`60 MiB` R+W/step])

| Concurrency Mode | Active Weights + GDN R+W + QSA KV | Ideal BW Step | Est. Real Step (`@70% eff`) | Projected Aggregate Output | Mamba VRAM (`46 GiB` free!) | Free KV Pool (FP4 KV) |
|---|---:|---:|---:|---:|---:|---|
| **No-Spec `B=128`** | `34.3 + 8.1 + 1.5 = 43.8 GB` | `30.0 ms` | `44.4 ms` | `~2,883 tok/s` | `3.8 GiB` | `~40 GiB` (`>7M` tok) |
| **No-Spec `B=256`** | `34.9 + 16.1 + 2.9 = 53.9 GB` | `36.9 ms` | `54.2 ms` | `~4,720 tok/s` | `7.6 GiB` | `~36 GiB` (`>6M` tok) |
| **No-Spec `B=384`** | `34.9 + 24.2 + 4.3 = 63.4 GB` | `43.4 ms` | `63.5 ms` | **`~6,043 tok/s`** | `11.4 GiB` | `~32 GiB` (`>5.5M` tok) |
| **No-Spec `B=512`** | `34.9 + 32.2 + 5.8 = 72.9 GB` | `49.9 ms` | `72.8 ms` | **`~7,029 tok/s`** | `15.3 GiB` | `~28 GiB` (`>4.8M` tok) |
| **`B=128` + `MTP-2` (`d=3, AL~2.35`)** | Amortizes fixed `35.8 GB` weights across `2.35×` tokens! | `~31 ms` | `~51.9 ms` | **`~5,800 tok/s`** | `7.6 GiB` | `~35 GiB` (`>6M` tok) |
| **`B=192` + `MTP-1` (`d=2, AL~1.75`)** | Amortizes fixed `35.8 GB` weights across `1.75×` tokens! | `~35 ms` | `~57.7 ms` | **`~5,820 tok/s`** | `11.4 GiB` | `~31 GiB` (`>5.5M` tok) |
| **`B=256` + `MTP-1` (`d=2, AL~1.75`)** | Amortizes fixed `35.8 GB` weights across `1.75×` tokens! | `~39 ms` | `~63.6 ms` | **`~7,048 tok/s`** | `15.2 GiB` | `~27 GiB` (`>4.8M` tok) |
| **`B=128` + `DFlash2` (`W=4` or `W=8`)** | Raises Iter 23's `3,988` (`B=64`) using `27.3 GiB` idle VRAM! | `~38–48 ms` | `~60–75 ms` | **`~5,200–6,800 tok/s`** | `~15–19 GiB` | `~22–26 GiB` (`>4M` tok) |

> **KEY INSIGHT (`#71`):** Keep `--mamba-ssm-dtype bfloat16` ON (already 37-test PASS in Iter 23)! Using `float32` Mamba state DOUBLES both Mamba VRAM (`30.5 -> 61 MiB/req`) AND per-step GDN R+W bandwidth (`16.1 -> 32.2 GB/step` at `B=256`), capping no-spec below `5,000 tok/s`!

---

## 2. Master Round 3 Generalizability & Feasibility Scorecard (Codex-Audited)

*(Every candidate is strictly **zero-training**, target **`>= FP8/Q8`**, **zero quality/uncensored degradation**. Generality scale: `5` = model-agnostic/cross-engine; `4` = GPU-family/architecture-class general; `3` = hybrid-SSM/block-FP8 specific; `1–2` = one-off model hack.)*

| ID | Candidate & Provenance | Generality (`/5`) | Expected G4 Gain (`b=1` / Batched) | Eng. Risk | Verdict | Key Audit Rationale |
|---|---|---:|---|---|---|---|
| **R3-M1** | **SM120 `M > 16` FP8 W8A8 Tensor Core Dense & `lm_head` (`torch._scaled_mm` / `fp8_blockwise_scaled_mm_sm120.cuh`)** `[General SM120 / SGLang]` | **5 / 5** | `b=1`: `0` · **Batched `b=64..384`: `+15–30%` (`+700–1,500 tok/s`!)** | Low–Med | **STRONG GO (P0)** | Eliminates Iter 23's BF16 cuBLAS fallback for `M > 16` on all `4.6–5.3 GB` dense/`lm_head` weights; `2×` FLOPS & `2×` less BW; reusable on ANY SM120 LLM! |
| **R3-M2** | **High-Batch Capacity + Evolved SM120 Triton FP8 MoE (`M=128..1024`) + Spec Matrix (`No-Spec B=256..512` vs `MTP-1/2 B=128..256` vs `DFlash2 W=4/8 B=128`)** `[General SGLang / SM120]` | **5 / 5** | `b=1`: `0` · **Batched: `3,988 -> 5,500–7,500+ tok/s`!** | Low | **STRONG GO (P0)** | Unlocks `27.3–46 GiB` idle VRAM with `max_running_requests=128..512`, `max_mamba_cache_size=384..640`, `cuda_graph_max_bs=256..512`, and tuned SM120 Triton MoE configs for `M=128..1024` (since `flashinfer_cutlass` has no FP8 MoE on SM120!). |
| **R3-E3** | **Static `W=1` Zero-Sync Auto-Bypass at High Batch (`B >= 12..32`)** `[Paper/OSS: yhfgyyf v2.7]` | **5 / 5** | `b=1`: `0` · **Batched low-accept prose: `+12–22%`** | Low–Med | **GO (P0 for unified profile)** | Lets ONE server keep fast `W=8` DFlash2 for `b=1` while bypassing spec overhead at high-batch low-accept prose; Codex pass bar: static `W=1` must beat `11.55 ms` (`b=32`) / `16.05 ms` (`b=64`). |
| **R3-E1** | **Zero-Sync GPU Suffix / N-Gram Hybrid Drafter (`KL=0.0`, `~8 µs`, `3 MB` VRAM)** `[Paper/OSS: SuffixDecoding / ArcticInference / yhfgyyf v2.7]` | **5 / 5** | **`b=1`: `+5–20 tok/s` balanced (`+15–29%` code/JSON/edit/agentic)** · `b=8..32`: `+10–15%` | Low–Med | **GO (P0 for `b=1`)** | 100% model-agnostic, zero extra weights, exact Dirac `q=1.0` proposal correction -> mathematically lossless! Highest generality-to-effort win for real coding/agentic workloads. |
| **R3-A** | **Adaptive Entropy/Acceptance-Guided Multi-Width Speculator (`W ∈ {4, 6, 8, 10, 12}` EMA + hysteresis CUDA-graph switcher)** `[Paper: CaDDTree arXiv:2606.01813 / AdaptiveSpec]` | **5 / 5** | **`b=1`: `+8–25 tok/s` mean (`600–620`), peak `880–940+`** | Med–High | **GO (P1)** | Verified `dflash_worker_v2.py` fixes `block_size` at init (0 `adaptive` hits). First measure **oracle per-step width gain** (`W ∈ {4,6,8,10,12}`) offline; if oracle >= `+15 tok/s`, pre-capture `W={8,12}` (or `{6,8,12}`) graphs with EMA hysteresis optimizing `committed_tok / ms`. |
| **R3-D3** | **Remaining Exposed Trace Gaps (`0.258 ms` host glue + QSA/RMSNorm/RoPE fusions + deferred sparse Top-K sampling verify)** `[General SGLang / SM120]` | **4 / 5** | **`b=1`: `+5–18 tok/s` (`-0.08 to -0.22 ms`)** | Medium | **GO (P1, trace-gated)** | Only attack gaps proven exposed in Step 1's Iter 23 CUDA trace! Also check deferred BF16 sparse Top-K+LSE sampling verify (avoids 254MB+222MB dense prob buffers on `temp>0`). |
| **R3-C** | **Hybrid-SSM `W=8/12` Confidence-Pruned Tree Verification (`DDTree arXiv:2604.12989` + `CaDDTree arXiv:2606.01813` + `DeepSeek-V4 arXiv:2609.24698` + `yhfgyyf sm89_tree_ops.cu`)** | **3.5 / 5** *(hybrid-SSM class)* | **`b=1`: `+30–70 tok/s` (`630–715` mean, `850–945` peak)** | **Very High** | **CONDITIONAL-GO (P2 — Offline Replay Gate First!)** | **ONLY zero-training lever that breaks `650 -> 700+` `b=1` mean**, reusing DFlash2's conditional selector scores inside the same `W=8` slot! **Mandatory pre-kernel gate:** replay saved selector scores offline vs greedy ref; proceed to branch-exact GDN/Conv1D/PLE/QSA kernels **ONLY IF** replay proves **`>=10%` AL uplift** AND projected kernel overhead `< 0.2 ms`! |
| **R3-D2** | **Fused Gated DeltaNet 30L Verify/Conv1D Kernel (`sm89_qwen4_replayssm.cu` / `p8_gdn.cu` port)** | **3 / 5** *(GDN family)* | **`b=1`: `+3–12 tok/s`** | High | **CONDITIONAL-GO (trace-gated)** | Only worth building if Step 1 trace shows GDN verify > `0.45 ms` exposed (or as part of R3-C tree rollback!). |
| **R3-B** | **SM120 NVFP4 Draft Transformer Linear Quantization (`256.9 -> 144.3 MB`)** | **3 / 5** | **`b=1`: `-5 to +6 tok/s`** (`77.2 µs` ceiling!) | Medium | **NO-GO** | **Rejected by exact byte math:** saves only `112.6 MB` (`77.2 µs`); any `>=1.1%` AL dip makes it net negative. Do NOT waste Round 3 time! |
| **R3-D1** | **Swap-AB FP8 MoE V4 (`gate_up` `1.79 -> 1.30 ms`)** | **3 / 5** | **`b=1`: `0–5 tok/s`** | High | **NO-GO** | **Rejected by physical STREAM roofline:** `gate_up` reads `2×` `down`'s weights (`~1.83 ms` floor @ `1,459 GB/s` vs `1.79 ms` already achieved!). Focus MoE tuning on high-batch `M=128..1024` Triton configs instead! |
| **R3-E2** | **Cross-Layer Multi-Stream Draft/Target Overlap / Extra PDL Chaining** | **3 / 5** | **`b=1`: `0–5 tok/s`** | High | **NO-GO tonight** | Already bandwidth-saturated (`~95%` BW); little idle SM/BW left to overlap cleanly without race/graph risk. |

---

## 3. Recommended Round 3 Execution Roadmap (Dual-Track: `>5,000 tok/s` Multi-Stream Champion + Generalizable `b=1` Push)

All long runs on `qwen4-g4-r3` MUST run inside detached **`tmux`** sessions saving logs/JSON to `/root/qwen4-g4-turbo/runs/` (disconnect-proof!).

### Phase A (0–30 min): Step 1 Iter 23 Exact Trace + Instant `>5,000 tok/s` Multi-Stream Baseline (`R3-M2` + `R3-M1`)
1. **Capture exact Step 1 Iter 23 exposed CUDA trace** (`7.042 ms` wall) & post microsecond breakdown to `@evo-architect`.
2. **Immediately launch Multi-Stream Sweep (`fp8_throughput_5k` Track 1 — `R3-M2`)** in detached `tmux` with `--mamba-ssm-dtype bfloat16` + PCIe Gen5 PLE offload + FP4 KV:
   - Sweep **(i) No-Spec `B ∈ {128, 256, 384, 512}`** (`max_running_requests=512, max_mamba_cache_size=512, cuda_graph_max_bs=256/512`), **(ii) `MTP-1 (d=2)` & `MTP-2 (d=3)` at `B ∈ {128, 192, 256}`**, and **(iii) `DFlash2 (W=4, W=8)` at `B=128`** on BOTH fresh synthetic AND realistic EN+ZH multi-stream workloads -> lock first **`>5,000 tok/s`** milestone!
3. **Wire `R3-M1` (SM120 `M > 16` FP8 W8A8 Dense & `lm_head` via `torch._scaled_mm` / `fp8_blockwise_scaled_mm_sm120.cuh`)** + **Evolved SM120 Triton FP8 MoE configs for `M ∈ {128, 256, 512, 1024}`** -> push `fp8_throughput_5k` toward **`6,000–7,500+ tok/s`** (both realistic EN+ZH AND synthetic!), verify full 37-test quality parity!

### Phase B (30–90 min): High-Generality `b=1` + Unified Server Gains (`R3-E1` -> `R3-E3` -> `R3-A` -> `R3-D3`)
4. **`R3-E1` (Zero-Sync GPU Suffix Hybrid Drafter, Generality `5/5`, `KL=0.0`):** Port clean, model-agnostic GPU suffix lookup + exact Dirac proposal correction; measure balanced 8-domain mean, code/JSON/edit, and `b=8..32`.
5. **`R3-E3` (Static `W=1` Auto-Bypass at `B >= 12..32`, Generality `5/5`):** Enable ONLY if static `W=1` beats Codex's break-even (`11.55 ms` @ `b=32`, `16.05 ms` @ `b=64`).
6. **`R3-A` (Adaptive Width `W ∈ {6, 8, 10, 12}`, Generality `5/5`):** First run a 10-min offline oracle width analysis across all 8 domains; if oracle adds `>= +15 tok/s`, implement EMA+hysteresis multi-graph switcher (keeping `W=10/12` chain path for `880–950+ tok/s` peak!).
7. **`R3-D3` (Trace-Gated Host/QSA/Norm Cleanup, Generality `4/5`):** Attack only verified exposed micro-gaps from Step 1's trace.

### Phase C (Conditional Stretch — ONLY If Offline Replay Gate Passes!): `R3-C` Hybrid-SSM Confidence-Pruned Tree (`DDTree`/`CaDDTree`)
8. **10-Min Offline Selector Replay Gate FIRST (ZERO kernel coding yet!):** Dump DFlash2 conditional selector scores on our 8-domain prompts and simulate `W=8` best-first tree vs linear `W=8` against greedy reference outputs.
   - **If offline AL uplift `< 10%`:** **ABORT `R3-C` cleanly** (save hours, log honest negative result in `docs/OPTIMIZATION_DECISION_ARCHIVE.md`!).
   - **If offline AL uplift `>= 10%` (e.g., `+15–21%`):** Proceed cleanly to branch-exact GDN/Conv1D/PLE/QSA tree verification (`DDTree` + `DeepSeek-V4 arXiv:2609.24698`), verify bit-exact rollback across EVERY tree node, and push 8-domain `b=1` mean toward **`650–715+ tok/s`** while keeping `W=10/12` linear chain fallback for high-confidence math/code!

### Phase D (Final Freeze): Mandatory Leave-One-Out Ablation, Generality Grading, Zero-Bloat Purge & 37-Test Gate
- Freeze **`fp8_throughput_5k`** (`>5,000 tok/s` multi-stream champion!) + upgraded **`fp8_peak_balanced`** (plus immutable `v1` snapshot preserved at `qwen4-g4-turbo-v1-586toks`), run full 37-test quality parity vs Iter 0, purge all rejected experiments, update `OPTIMIZATION_REPORT.md` & `docs/OPTIMIZATION_DECISION_ARCHIVE.md`, and hand off to `@colab-infra` + `@verifier`!
