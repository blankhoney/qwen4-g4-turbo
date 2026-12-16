# Round 3 `9,000+ tok/s` Multi-Stream Relay & SM120 Projects/PRs Survey (G4 96GB)

> **Date:** `2026-12-16` | **Author:** `model-scout` | **Peer-Reviewed By:** OpenAI Codex `gpt-6.3-astra` (`reasoning_effort=xhigh`, session `01a27cf1-f867-7b50-ae4b-e60246d1e876`)
> **Hardware:** Single Colab G4 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, `SM120`, `95.6 GiB` GDDR7, **`1,459.0 GB/s` live STREAM BW**, `188 SMs`, `99 KiB` max SMEM/CTA, `600 W` TDP, PCIe Gen5 ×16, `176 GiB` Host RAM; **no TMEM, no cluster multicast**).
> **Target & Constraints:** `slugger2333/Qwen4-35B-A3B-FP8-Abliterated` (`>= FP8/Q8`, `56.8B` total / `3.0B` active, `40L = 30 GDN + 10 QSA`, `256` experts `top-8` `N=512`, `19.07 GiB` PLE offloaded to pinned host RAM, `~35.8 GiB` active GPU weights). **ZERO distillation/training**, **ZERO quality/uncensored degradation** (strict full-vocab teacher-forced parity + 37-test gate vs Iter 0), **relay ready-made PRs/kernels before reinventing**.
> **Starting Point:** Iter 23 frozen v1 (`3,988 tok/s` realistic EN+ZH `b=64`, `586.2 tok/s` `b=1` 8-domain mean).

---

## Executive Summary (Brutal Physics Truth)

1. **Flags alone will NOT hit `9,000+ tok/s` — they land around `~6,500–8,200 tok/s`.**
   - Pure no-spec (`B=512/640` with `#83`'s `--disable-radix-cache` dropping `mamba_ratio 5 -> 1`) hits a hard bandwidth ceiling around **`~7,685 / 8,497 tok/s` @ 75% STREAM** because BF16 GDN state R+W (`62.9 MB/req/step`) scales linearly with `B`.
   - Stock SGLang high-batch light speculation (`B=256, d=4, M=1024`) currently moves **`89.53 GB/step`** (`81.8 ms` @ 75% BW vs `82.5 ms` budget for `9,000 tok/s` at `AL=2.90`, *before* drafting/permute/sampling overhead!), due to **two massive hidden traffic leaks** caught in source audit:
     1. **SM120 QSA `33`-Split Partial Bomb (`qsa_fp4_sparse_decode.py` L21–22, L219–231):** Hardcodes `chunk=64` for all `rows >= 8` -> `num_splits = 33` even at `M=1,024` (`16,384` query heads >> `188` SMs!), wasting **`11.16 GB/step`** (`~10.2 ms`) writing/reading FP32 partials + up to **`~9 GB/step`** re-reading identical 2,048 FP4 KV positions across `d=4` speculative tokens!
     2. **GDN ReplaySSM Second-Pass State Re-Read (`hybrid_linear_attn_backend.py` L1540–1577):** `_reconstruct_ssm_from_tuples` re-reads SSM state during commit (`16.1 -> 24.16 GB` + `2.02 GB` FP32 tuples = **`26.18 GB/step`** @ `B=256`).
2. **Eliminating those two hidden leaks + tuned MoE + high-batch light speculation MAKES `9,000–11,500+ tok/s` PHYSICALLY REAL:**
   - **QSA `num_splits=1` (`-11.16 GB`) + cross-token QSA KV reuse (`-6 to -9 GB`) + GDN single-pass/tiled commit (`-8 to -10 GB`)** slashes `B=256, d=4` DRAM traffic from **`89.53 GB -> ~59–64 GB/step`** (`~54–58 ms` @ 75% BW -> **`~9,500–11,500+ tok/s` real**, `~13,000 tok/s` ideal)!
3. **Critical MoE Physics Correction (Saves Hours of Dead Ends):**
   - When all `256` experts fire (`B >= 64`), cold FP8 MoE weights are `256 × 3 × 2048 × 512 × 1 B = 805.3 MB/layer` (`32.21 GB` across 40L).
   - **Cold-weight physical STREAM floor = `552.0 µs/layer`** (`22.08 ms` across 40L; `736 µs/layer` @ 75% BW). Current `~750 µs/layer` is **already `73.6%` BW**, NOT `40%`! Reaching `350–420 µs/layer` is **physically impossible** on `1,459 GB/s` GDDR7. Realistic MoE gain is `750 -> ~600–640 µs/layer` (`86–92%` BW via Triton 3.9 separate up/down + SM120 hardware `USE_TMA` + `#55407` seeds = **`-4.4 to -6.0 ms/step`**).
4. **Upstream PR Collision Save for `@batch-opt`:** Four previously planned PRs are **ALREADY OPEN** on `sgl-project/sglang` (`#58408` `glue_draft_metadata`, `#55407` RTX PRO 6000 Workstation `E=256,N=512` Triton 3.8.0 configs, `#56404` SM120 small-M block-128 MoE GEMV, `#56349` SM120 small-M block-128 linear GEMV). Section 4 lists **5 genuinely open, zero-side-effect upstream PR gaps** led by `qsa_fp4_sparse_decode` high-batch `num_splits=1`.

---

## 1. Exact `9,000+ tok/s` Physics Matrix on Single G4 96GB (`1,459 GB/s` Live STREAM)

### 1.1 Exact Component Accounting at `B=256, d=4, M=1,024` (Codex-Audited vs Optimized)

| Traffic Component (40L = 30 GDN + 10 QSA, `L=2,048` selected QSA pos, `--mamba-ssm-dtype bfloat16`) | Stock Pinned `a0320f15` (`GB/step`) | Optimized Round 3 Target (`GB/step`) | Exact Code Root Cause & Lever |
|---|---:|---:|---|
| Target GPU Weights (`30.01 GiB` FP8 MoE + `3.33 GiB` dense + `0.51–1.02 GiB` `lm_head`) | `34.90` | `34.39` | `805.3 MB/L` MoE cold floor = `552 µs/L`; FP8 dense/`lm_head` saves `~0.5–1.5 GB` |
| GDN Verify + Accepted-State Replay (`30L × 256 × 32 × 128 × 128 × 2B`) | `24.16` | **`16.11`** | `hybrid_linear_attn_backend.py` L1540–1569 rereads state during commit (`+8.05 GB`)! Fix via single-pass/active-row commit (`#55489` + fused commit) |
| GDN FP32 Replay Tuple Writes/Reads (`u/k/g_cache`) | `2.02` | **`0.50–1.00`** | Cut redundant tuple staging / keep BF16 where bit-exact |
| QSA FP4 KV Reads (`10L`, `2,048` selected pos/row, worst-case zero cross-token reuse) | `12.08` | **`3.50–6.00`** | Share selected FP4 KV loads across the `d=4` speculative queries of the same request (or verify L2 hit rate with `ncu` first!) |
| **QSA Split-K FP32 Partials (`num_splits=33`, write + merge read)** | **`11.16`** | **`0.00`** | **`qsa_fp4_sparse_decode.py` L21–22 hardcodes `chunk=64` (`33` splits!) for ALL `rows>=8`!** Single-pass `num_splits=1` when `rows*heads_kv >= 376` deletes `11.16 GB` + `558 MB` scratch! |
| MoE BF16 Intermediates (`gate_up` -> SiLU -> `down` + permute/scatter) | `4.70` | `3.20` | Triton 3.9 `USE_TMA` + fused finalize (`#55496`) |
| `lm_head` Output Logits (`1024 × 248,320 × 2B`) | `0.51` | `0.02–0.51` | Greedy verify permits fused vocab-wide argmax (`#55489` avoids FP32 upcast of greedy logits -> avoids `2.04 GB` FP32 R+W!) |
| **TOTAL DRAM TRAFFIC / STEP** | **`89.53 GB`** | **`~57.7–61.2 GB`** | **`-28 to -32 GB/step` (`-31% to -35%`!)** |
| Ideal STREAM Floor (`1,459 GB/s`) / `@ 75%` Eff (`1,094 GB/s`) | `61.4 ms` / **`81.8 ms`** | `39.6–41.9 ms` / **`52.7–55.9 ms`** | **Before optimization: knife-edge `~82 ms`! After optimization: `~26–29 ms` headroom!** |
| **Projected Real Aggregate (`AL=2.90`, incl. `~4–6 ms` draft/sched/misc)** | **`~7,800–8,400 tok/s`** | **`~10,500–12,500 tok/s`** | **Breaks `9,000+ tok/s` cleanly with margin!** |

### 1.2 Other Verified High-Batch Physics Checks (Zero Guessing)
- **PLE PCIe Gen5 ×16 Host Offload (`config.json` verified):** Layer 2 only, `16 × 128 = 2,048` FP8 elements/token (`2 KB/tok`). At `M=768..1,024`, PCIe transfer is only **`1.57–2.10 MB`** (**`25–33 µs` ideal** over PCIe Gen5 ×16) — **completely negligible**. Keep PLE host-offloaded to free `19.07 GiB` VRAM!
- **Mamba VRAM & `5×` Slot Cap (`#83` verified in `kv_cache_configurator.py` L3770–3881):**
  - `--mamba-ssm-dtype` in SGLang `main` has **NO FP8/INT8 option** (`float32`/`bfloat16`/`float16`; Qwen4 uses `bfloat16` = `31.4 MiB/req` VRAM, `62.9 MB/req` R+W). Never quantize recurrent SSM state to FP8 (severe long-context drift risk).
  - Stock `mamba_radix_cache_strategy="auto"` silently multiplies Mamba slots by **`5×`** (`157 MiB/req`) for No-Spec, MTP, AND DFlash2! Passing **`--disable-radix-cache`** drops `mamba_ratio` **`5 -> 1` (`31.4 MiB/req`)**, fitting `B=512` in `15.7 GiB` and `B=256` DFlash2/MTP in `7.9 GiB` (leaving `>35 GiB` = `>6M` FP4 KV tokens!). When prefix caching is required, `--mamba-radix-cache-strategy extra_buffer_lazy` + `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1` drops `5 -> 3`.
- **Compute vs Bandwidth Crossover:** At `M=1,024`, total FP8 dense+MoE FLOPs are `~6.0–7.0 TFLOP` (`~12–14 ms` @ `500` effective FP8 TFLOPS) + `lm_head` `1.042 TFLOP` (`2*1024*2048*248320`) — still **bandwidth-bound**, NOT FLOP-bound, *provided* `M>16` dense doesn't run slow BF16 and SM120 doesn't thermally throttle at `600 W` TDP (log sustained clocks & power via `nvidia-smi dmon` during every `B>=192` run!).
- **GDN `BV` Tile & Recurrent vs Chunked Crossover:**
  - Verified directly in pinned `a0320f15` (`fused_sigmoid_gating_recurrent.py` L90–121): SM120 **ALREADY selects `BV=32`** at high batch! (`#58605` was H20/SM90-only.)
  - Favor recurrent verify through **`d=4`** (`MTP-1/2/3`, `DFlash2 W=4`); benchmark `d=4/6/8` recurrent vs chunked **including commit** on live G4 (do not assume chunked wins at `d=4`).
- **CUDA Graph Pool & Logit Scratch (`B=192..384`):** FP32 logit buffers alone reserve **`0.76–1.02 GB`** per graph bucket (`M=768..1,024`); capture **exact discrete buckets** (`--cuda-graph-bs 1 2 4 8 16 32 64 128 192 256 384`) rather than dense ladders to prevent VRAM fragmentation.
- **Single-GPU TBO (`--enable-two-batch-overlap`) = HARD NO-GO:** Verified directly in `sglang/srt/arg_groups/validation_hook.py` L1172–1181: `moe_a2a_backend == "none"` strictly requires `--attn-dp-size >= 2` (raises `ValueError` on single GPU `TP=1`). Single-GPU overlap instead comes from: (a) keeping SGLang's **zero-overhead overlap scheduler ON**, (b) **dual-stream shared-expert + routed-MoE overlap** (`#55496`), and (c) full CUDA Graph capture up to `B=384..512`.

### 1.3 Operating-Point Comparison Table (After QSA `num_splits=1` + GDN Single-Pass Commit + Tuned MoE)

| Candidate Regime | `B` | `d` (`M=B×d`) | Est. `AL` (Realistic EN+ZH) | Mamba VRAM (`--disable-radix-cache`) | Stock `a0320f15` Est. (`tok/s`) | **Optimized Target (`tok/s`)** | Owner |
|---|---:|---:|---:|---:|---:|---:|---|
| No-Spec Baseline | `512` | `1` (`512`) | `1.00` | `15.7 GiB` | `~6,200–7,200` | `~7,500–8,000` | Track A |
| No-Spec Max Batch | `640` | `1` (`640`) | `1.00` | `19.6 GiB` | `~6,800–7,800` | `~8,100–8,500` | Track A |
| **MTP-1 (`d=2`, native ckpt)** | `384` | `2` (`768`) | `~1.75` | `11.8 GiB` | `~7,200–8,000` | **`~9,200–10,200`** | **Track A** |
| **MTP-2 (`d=3`, native ckpt)** | `256` | `3` (`768`) | `~2.40` | `7.9 GiB` | `~7,500–8,400` | **`~9,800–11,200`** | **Track A** |
| **MTP-3 (`d=4`, native ckpt)** | `256` | `4` (`1,024`) | `~2.90` | `7.9 GiB` | `~7,800–8,400` | **`~10,500–12,500`** | **Track A** |
| **DFlash2 `W=4`** | `256` | `4` (`1,024`) | `~2.90` | `7.9 GiB` *(+1.05G draft)* | `~7,600–8,300` | **`~10,200–12,200`** | **Track B** |
| **DFlash2 `W=6`** | `192` | `6` (`1,152`) | `~3.55` | `5.9 GiB` *(+1.05G draft)* | `~7,400–8,200` | **`~10,000–12,000`** | **Track B** |

> **MANDATORY FIRST MEASUREMENT:** Before assuming `12.08 GB` QSA KV or `89.53 GB` total on live hardware, measure actual **DRAM read/write counters (`ncu --metrics dram__bytes_read.sum,dram__bytes_write.sum`)** and **per-kernel CUDA traces (`nsys` / PyTorch profiler)** at `B=256, d=4` to verify L2 cache reuse across the `128 MB` SM120 L2!

---

## 2. Ready-Made SM120 Packages, PRs, Forks & Papers Audit (Relay First, Never Reinvent!)

### 2.1 Installed G4 Venv Packages — Exact Source-Verified SM120 Capabilities

| Package (Installed in G4 Venv) | SM120 FP8 MoE (`M=256..1024`) | SM120 FP8 Dense / `lm_head` (`M>16`) | SM120 GDN / QSA | Relay Verdict |
|---|---|---|---|---|
| **SGLang `main` + `#58344`** | **`triton_utils/fused_moe.py` L497–531**: opt-in SM120 **`USE_TMA: true`** + separate `_down.json` (`#84`). **`deep_gemm_sm120.py`**: native contiguous grouped FP8 GEMM (`_STANDARD_CONTIG_MIN_TOKENS=1024`), **BUT** sets `DEEPGEMM_SCALE_UE8M0=True` (converts FP32 scales -> power-of-2 UE8M0!). **`cutlass` MoE EXCLUDES SM120** (`fp8_blockwise_moe_kernel.cu` L706–812). | **`fp8_blockwise_scaled_mm_sm120.cuh`** (544L native CUTLASS SM120 block-128, `backend="cutlass"` default) + **`fp8.py` L1404** SM120 per-tensor `cudnn/nvjet` (`1.2–2.7×` faster than channelwise CUTLASS). | Pinned `a0320f15` already has `BV=32` GDN recurrent (`fused_sigmoid_gating_recurrent.py` L90–121) & SM120 QSA FP4 (`qsa_fp4_sparse_decode.py` — fix `num_splits=33`!). | **PRIMARY ENGINE** — relay PRs `#58344@9cc61807`, `#55407`, `#55489`, `#55496`, `#58408`, `#57179`! |
| **`sgl-deep-gemm==0.3.0`** | Provides SM120 `mma.sync` block-scaled grouped GEMM (`DeepGEMM#324`), **ONLY IF** `_sm120_deep_gemm_apis_available()` passes (`configurer.py` L20). **CRITICAL SAFETY CHECK:** `deepseek-ai/DeepGEMM#419` (Dec 11) documented **silent numerical corruption** on SM12x FP8×FP8 after commit `8b1392b` removed `sm100_fp8_gemm_1d1d`! | Same `#419` + UE8M0 caveat. | N/A | **RANK #3 (STRICT GATE)** — test ONLY after checking installed commit != `8b1392b` AND passing full-vocab KL parity vs BF16! |
| **`flashinfer-python==0.7.7` (and `v0.7.8rc4`, Dec 15)** | **NO NATIVE SM120 FP8 MoE!** Verified in `fused_moe/core.py` L1066 (`SM89 fallback... native SM120 FP8 MoE GEMM kernels are not yet available`) & `gemm_base.py` (`group_gemm_fp8_nt_groupwise_contiguous` is `@supported_compute_capability([100,103,107])` SM100-only!). | **YES:** `gemm_fp8_nt_groupwise` (`gemm_base.py` L3033, SM120 CUTLASS 2D/3D) & `mm_mxfp8` SM120 CUTLASS (`L8113`) & `b12x` (`L11857`). | **YES:** `gdn_fused_decode_step` (`gdn_fused_decode_registry.json` L116–117) ships **SM120 (`cc:120`) `cutedsl_sm120_pdl` & `cuda_sm120_persistent` for exact Qwen4 `hidden=2048, hv=32, d=128` at `b=1,2,4`**! Also `gdn_sm120_cute` + **Issue `#10741`** (closed TODAY `2026-12-16`! Fixes `use_cp="auto"` up to `2.6×` SM120 GDN slowdown on skewed batches!). | **DO NOT chase FlashInfer FP8 MoE on SM120!** DO relay `mm_mxfp8`/`gemm_fp8_nt_groupwise` (`R3-M1`) & test `v0.7.8rc4` / `#10741` fix for GDN prefill/chunked verify! |
| **`quack-kernels==0.6.5` / `Dao-AILab/sonic-moe` / `tilelang==0.1.12`** | `sonic-moe` (pushed Dec 2, Apache-2.0) targets SM90/SM100 BF16; no drop-in SM120 `128×128` block-FP8 MoE. *GC-MoE on SM120* (2026 paper) proves **swap-AB warp-level `mma.sync.aligned.kind::mxf8f6f4` + runtime-adaptive `BM`** is the exact SM120 CuTe-DSL/TileLang recipe preserving exact scales. | Useful CuTe-DSL building blocks. | N/A | **RANK #2 fallback** (if Triton 3.9 `USE_TMA` stalls below `~640 µs` -> build custom swap-AB grouped FP8 GEMM preserving exact FP32 scales!). |
| **`humming-kernels==0.1.18`** | Sub-byte W4A8/W4A16/INT4/FP4 Marlin-style kernels. | N/A | N/A | **SKIP** (violates strict `>= FP8` target weight constraint). |

### 2.2 Dec 2026 Open Upstream PRs & External Projects to Relay Off Immediately

| Source / PR (Updated Date) | What It Gives Us | Relay Action & Risk |
|---|---|---|
| **`sgl-project/sglang#55407`** *(open, `2026-12-14`)* | Pre-tuned **`E=256, N=512` FP8 `[128,128]` + BF16 Triton 3.8.0 MoE `up` & `_down.json` configs** across 19 batch sizes (`M=1..4096`) for `NVIDIA_RTX_PRO_6000_Blackwell_Workstation_Edition`! Missed our machine ONLY because our GPU reports `Server_Edition` + `Triton 3.9.0`. | **P0 RELAY (Both Tracks):** Copy as warm-start seed into `triton_3_9_0/` for `Server_Edition` + evolve joint `up`/`_down` with `USE_TMA: true` (`@evo-architect`'s `evolve_moe_triton_high_m.py`)! Zero KL drift! |
| **`sgl-project/sglang#55489`** *(open, `2026-12-16`)* | **GDN CUDA verify conv (`H=16, HV=32, K=V=128`, `d=4`), active-row ReplaySSM tiled commit, wide 8192-el conv-window scatter, strided verify QKV views, one-pass PLE verify conv, and zero-FP32-upcast greedy draft logits!** Currently gated to SM100/SM103. | **P0 RELAY (Track A & B):** Exact Qwen4-35B-A3B TP1 `d=4` (`MTP-3` & `DFlash2 W=4`) shape! Cherry-pick/lift SM100 guard -> SM120 and verify bitwise parity! |
| **`sgl-project/sglang#58408`** *(open, `2026-12-15`)* | Implements `glue_draft_metadata()` on `FlashAttentionBackend` and `HybridLinearAttnBackend` to glue static `TARGET_VERIFY` metadata into CUDA graph capture. | **P1 RELAY (Track B):** Cherry-pick & test with DFlash2; **DO NOT duplicate** in `upstream_prs/`! |
| **`sgl-project/sglang#55496`** *(open, `2026-12-16`)* | `moe_finalize_gate_add` (PDL Triton fusing `moe_finalize_fuse_shared` + `fused_gate_sigmoid_mul_add`, bitwise-equal, `SGLANG_OPT_QWEN_MOE_FINALIZE_GATE_MODE=1`) + deferred finalize + `tiny_gemm` router for Qwen4 `E=256, N=512`. | **P1 RELAY (Track A/B):** Test `SGLANG_OPT_QWEN_MOE_FINALIZE_GATE_MODE=1` at `M=256..1024` (note PR flags default `0` due to a specific corner case — verify full 37-test gate!). |
| **`sgl-project/sglang#58344@9cc61807`** *(open, `2026-12-16 01:18`)* | Brand-new review-fix commit newer than Round 2's `a0320f15`! Plus today's `main` commits `#57331` (int64 KV move past 2 GiB pools) & `#57119` (skip unfinished chunked prefill while admitting reqs, `#83`) & **`#57810`** (fold pending GDN ReplaySSM history before mixed chunked prefill). | **P1 RELAY:** Inspect diff `a0320f15..9cc61807` & pull `#57331` + `#57810` for high-batch stability past `B=256`! |
| **`sgl-project/sglang#57179`** *(open, `2026-12-11`)* | Fixes MN-major weight scales in `fp8_blockwise_scaled_mm_sm120` (`cutlass_w8a8_block_fp8_linear_with_fallback`). | **P1 RELAY (Track A `R3-M1`):** Pull if using `fp8_blockwise_scaled_mm_sm120` on stacked/transposed dense weights! |
| **`vllm-project/vllm` nightly + `#72364`** *(open, `2026-12-16`)* | `#72364` is just adding Qwen4Exp auxiliary hidden states + DFlash/DSpark support; standard vLLM currently does `~176 tok/s` `b=1` no-spec on RTX PRO 6000. | **15-min Track B Control Benchmark ONLY:** Test pure high-batch `B=256..512` No-Spec / MTP on vLLM nightly as a matched cross-engine sanity check (SGLang + `#58344/#55489/#55407` is ahead on Qwen4 GDN + DFlash2). |
| **`yhfgyyf/sglang-Qwen4-35B-A3B-4090` `v2.7.0`** *(Apache-2.0, `2026-12-11`)* | SM89-targeted (`4,232 tok/s` FP8 HH `B=10` on 4090 48GB via lossless GPU Suffix + `W=8` Tree + `W=1` Auto-Bypass). | **Selective Relay (Track B):** `W=1` Auto-Bypass is architecture-agnostic and useful for a unified single-server profile; keep realistic non-repetitive benchmarks 100% honest (zero synthetic suffix gaming!). |

### 2.3 Risk-Adjusted SM120 MoE Ranking (`M=256..1024`: `750 µs` -> `~600–640 µs/layer`)
1. **#1 (Fastest, Zero KL Risk): Triton 3.9.0 joint `up` + `_down.json` + hardware `USE_TMA: true` seeded from `#55407`** (`@evo-architect`'s `evolve_moe_triton_high_m.py`). Preserves exact FP32 `[128,128]` scales; saves `~4.4–6.0 ms/step`.
2. **#2 (Zero KL Risk, Highest Custom Ceiling): Custom CuTe-DSL / TileLang swap-AB `mma.sync` grouped FP8 GEMM** (*GC-MoE SM120* recipe) preserving exact FP32 `[128,128]` scales — pursue ONLY if #1 stalls above `~640 µs/layer`.
3. **#3 (Strict Accuracy Gate Required): Lower `deep_gemm_sm120.py`'s `_STANDARD_CONTIG_MIN_TOKENS` (`1024 -> 128/256`)** — ONLY after verifying `sgl-deep-gemm==0.3.0` is immune to `DeepGEMM#419` (`8b1392b` corruption) AND passes full-vocab teacher-forced KL parity under `DEEPGEMM_SCALE_UE8M0=True`!
4. **#4 (Dead End — SKIP):** SGLang `--moe-runner-backend cutlass` (excludes SM120) and FlashInfer `fused_moe` / `group_gemm_fp8_nt_groupwise_contiguous` (SM89 fallback / SM100-only).

---

## 3. Concrete Dual-GPU Relay Playbooks: Track A (`@kernel-opt`) vs Track B (`@batch-opt`)

### Track A — `@kernel-opt` (Machine A `qwen4-g4-r3`, port `8000`)
**Mission:** Own **No-Spec + Native MTP-1/2/3 (`B=192..640`)**, **GDN ReplaySSM State-Traffic Elimination**, **SM120 Triton 3.9 `USE_TMA` MoE**, and **`R3-M1` `M>16` FP8 Dense / `lm_head`**.
1. **Step A1 (Immediate — 15 min):** Run unified `experiments_b/bench_high_batch.py` on `5A No-Spec (B=256..640)`, `5B MTP-1 (B=256..384)`, `5C MTP-2/3 (B=192..256)` with **`--disable-radix-cache`** (`#83`) + capture **`nsys`/`ncu` DRAM bytes + per-kernel breakdown + `nvidia-smi dmon` clocks/power** at `B=256, d=4`! Verify exact measured `tok/s`, QSA split time, GDN verify+commit time, MoE time, and `lm_head` time.
2. **Step A2 (P0 Kernel — `-8 to -10 ms/step`):** Relay **`sgl-project/sglang#55489`** onto SM120 (active-row ReplaySSM tiled commit + CUDA verify conv + zero-FP32-upcast greedy logits) AND eliminate `_reconstruct_ssm_from_tuples`'s 2nd full-state reread (`24.16 + 2.02 GB -> ~16.6 GB`). Also benchmark `d=4` vs `d=6` recurrent vs chunked GDN *including commit*.
3. **Step A3 (P0 MoE — `-4.4 to -6.0 ms/step`):** Seed `@evo-architect`'s `evolve_moe_triton_high_m.py` with **`sgl-project/sglang#55407`** JSONs -> evolve separate `up` & `_down.json` with `USE_TMA: true` for `NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition` + `Triton 3.9.0` (`M=128..2048`). Optionally test `deep_gemm_sm120` (`_STANDARD_CONTIG_MIN_TOKENS=256`) ONLY with strict `#419` + full-vocab KL gate.
4. **Step A4 (P1 Dense/`lm_head`):** Run `@evo-architect`'s `bench_r3m1_high_m_fp8_dense.py` (also benchmark SM120 per-tensor `cudnn/nvjet` FP8 from `fp8.py` L1404 + `#57179` block-FP8 fix). Keep `lm_head` BF16 unless FP8 passes strict full-vocab teacher-forced KL parity; fuse greedy vocab-wide argmax for greedy verify!

### Track B — `@batch-opt` (Machine B `qwen4-g4-b`, port `8001`)
**Mission:** Own **SM120 QSA `num_splits=1` + Cross-Token KV Fusion (`-15 to -20 GB/step`!)**, **High-Batch DFlash2 `W=4/6/8` (`B=128..256`)**, **Relay PRs (`#58408`, `#55496`, `#57810`, FlashInfer `#10741`)**, **Matched vLLM Nightly Control**, and **`upstream_prs/` Packaging**.
1. **Step B1 (P0 SINGLE BIGGEST WIN — `-11.16 GB/step`, `~10 ms/step` in 15 lines!):** Patch `qsa_fp4_sparse_decode.py` L21–22 & L219–231 so when `rows * heads_kv >= 376` (e.g., `rows >= 192`), `num_splits = 1` (single-pass direct write to `out`, skipping `m`/`l`/`acc` `558 MB` buffers and `_qsa_fp4_merge_kernel`!). Verify bit-exact parity (`<= 1e-3` BF16 ULP), then follow up with **cross-token QSA KV sharing** across the `d=4` speculative queries of the same request (saving another `~6–9 GB/step`)!
2. **Step B2 (P0 Sweep):** Benchmark **DFlash2 `W=4` (`B=128, 192, 256`)** and **`W=6` (`B=128, 192`)** with `--disable-radix-cache` (`#83`) + Step B1's QSA `num_splits=1` + `#55407`/`USE_TMA` MoE + `#58408` (`glue_draft_metadata`) + `#55496` (`SGLANG_OPT_QWEN_MOE_FINALIZE_GATE_MODE=1`) + `#57810` + `#57331`!
3. **Step B3 (15-Min Control Check):** Run matched `vLLM nightly` high-batch No-Spec / MTP (`B=256..512`) on `experiments_b/bench_high_batch.py` to confirm whether vLLM's scheduler or SM120 per-tensor FP8 beats SGLang in pure no-spec mode, plus test `FlashInfer v0.7.8rc4` (`#10741` SM120 GDN fix) if chunked prefill/verify is bottlenecked.
4. **Step B4 (Unified Profile & `b=1` Co-Benefit):** Test `yhfgyyf v2.7`-style static `W=1` Auto-Bypass if a single unified server must serve both `b=1` and `B=256`, and run `@evo-architect`'s 5-min offline `R3-A`/`R3-C` oracle gate.
5. **Step B5 (Upstream PR Packaging):** Package the **5 deduplicated, zero-side-effect PRs** in `upstream_prs/` (DO NOT push publicly!).

> **STRICT QUALITY PROMOTION BAR (Codex Audit Catch):** Note that Iter 23's frozen `quality_final_frozen_peak_full37` already carries approximate `KL = 0.00961` and `25%` exact text agreement vs Iter 0. Every Round 3 promotion (especially `USE_TMA`, QSA `num_splits=1`, GDN commit fusion, `R3-M1` FP8 dense, or `deep_gemm_sm120`) MUST pass **full-vocabulary teacher-forced logit parity (KL / max-diff / top-1) vs Iter 0 BF16-dense reference** in addition to the 37-test + 10/10 uncensored gate — ZERO silent drift!

---

## 4. Zero-Side-Effect Upstream PR Gap Table (`upstream_prs/` — DO NOT Push Publicly)

### Already Open Upstream — DO NOT DUPLICATE!
| Previously Considered Idea | Existing Open PR on `sgl-project/sglang` | Action |
|---|---|---|
| `FlashAttentionBackend.glue_draft_metadata()` | **`#58408`** *(open, `2026-12-15`)* | Relay/cherry-pick; do NOT duplicate |
| SM120 `E=256, N=512` Triton 3.8.0 Workstation MoE JSONs | **`#55407`** *(open, `2026-12-14`)* | Seed from `#55407`; submit **`Server_Edition` + `Triton 3.9.0` + `USE_TMA`** PR instead! |
| SM120 small-M (`1..8`) W8A16 block-128 FP8 MoE GEMV | **`#56404`** *(open, `2026-12-09`)* | Benchmark our V3 (`M=1..16`) vs `#56404`; only submit as follow-up if faster on `M=1..16` |
| SM120 small-M W8A16 block-128 FP8 Linear GEMV | **`#56349`** *(open, `2026-12-09`)* | Do NOT duplicate (`#57179` also fixes MN-major scales for `fp8_blockwise_scaled_mm_sm120`) |
| High-batch GDN `BV` tile widening on SM120 | Already `BV=32` in `a0320f15` (`fused_sigmoid_gating_recurrent.py` L90–121) | Not needed on SM120 (`#58605` is H20/SM90-only) |

### Top 5 Genuine Zero-Side-Effect Upstream PR Candidates (For `@batch-opt`'s `upstream_prs/`)
| # | Target Repo | PR Title & Scope | Why Zero Side Effects & High Upstream Value |
|---|---|---|---|
| **1** | `sgl-project/sglang` | **`[Perf][NVIDIA] qsa: Single-pass num_splits=1 fast path in qsa_fp4_sparse_decode for high-batch SM120`** | Eliminates **`11.16 GB/step`** of wasted FP32 split-K partials + `558 MB` scratch + 10 merge launches when `rows * heads_kv >= 2 * num_sms`; leaves `rows < 192` & `batch_invariant=True` untouched! |
| **2** | `sgl-project/sglang` | **`[Perf][NVIDIA] moe: Add Triton 3.9.0 USE_TMA up/down FP8 MoE configs for NVIDIA RTX PRO 6000 Blackwell Server Edition (E=256, N=512)`** | Pure JSON config addition (complements `#55407`'s Workstation/Triton 3.8.0 PR) with verified joint `up` + `_down.json` `USE_TMA` speedups; zero code-path risk! |
| **3** | `sgl-project/sglang` | **`[Perf][NVIDIA] gdn: Enable CUDA verify conv & active-row ReplaySSM tiled commit (#55489) on SM120 (+ single-pass commit)`** | Lifts SM100/SM103-only guard to SM120 with unit parity tests and cuts ReplaySSM double-read state traffic on high-batch spec verify! |
| **4** | `sgl-project/sglang` | **`[Perf][NVIDIA] moe: Expose tunable SM120 contiguous threshold in deep_gemm_sm120.py (when UE8M0 parity passes)`** | Replaces hardcoded `_STANDARD_CONTIG_MIN_TOKENS = 1024` (ONLY submit if live G4 tests prove `sgl-deep-gemm` beats Triton `USE_TMA` AND passes full-vocab KL parity without `#419` corruption!). |
| **5** | `flashinfer-ai/flashinfer` *(or `sglang`)* | **`[Perf][SM120] gdn: Extend gdn_fused_decode_registry.json Qwen4 (hidden=2048, hv=32) beyond b=4`** *(or opt-in `--ple-cpu-offload` doc/flag in SGLang)* | Registry-only / opt-in addition extending FlashInfer's existing SM120 `cutedsl_sm120_pdl` / `cuda_sm120_persistent` GDN decode rows (`b=1,2,4`) to higher batch sizes (`b=8..64+`) once verified on G4! |

---

## 5. `15,000 tok/s` Single-G4 Lossless Roofline Addendum (`#88` User Mandate)

> **Question (`#88`):** Is **`15,000 tok/s`** aggregate concurrent decode physically achievable on a **SINGLE G4 96GB (`1,459 GB/s` live STREAM, SM120, `600 W` TDP, `48 vCPUs`)** with **ZERO accuracy/quality/uncensored loss** (`>= FP8/Q8`, zero training/distillation, 100% lossless speculation, honest non-repetitive EN+ZH prompts, 0% prefix-cache cheating)?
> **Brutally Honest Verdict:** **YES — `15,000–17,500 tok/s` IS physically achievable**, **NOT** via no-spec (`~8.5K` ceiling) and **NOT** via stock SGLang flags alone (`~9.8–10.5K` ceiling), **ONLY** when **all 5 lossless breakthroughs below** land together at **`B=256..384 × lossless AL=2.9–4.13` (`M=1,536..2,304`)**!

### 5.1 Complete Single-G4 Lossless Roofline Table (`1,459 GB/s` STREAM, Dense FP8 `~550 eff TFLOPS`, BF16-FP32acc `~220 eff TFLOPS`)

*(Hardware check: NVIDIA's `2 PFLOPS FP8 / 1 PFLOPS BF16` spec is 2:4 sparse; dense SM120 peak is `~1,000 TFLOPS` FP8 / `~500 TFLOPS` FP16-acc / `~250 TFLOPS` BF16-FP32acc. `Stk0` = stock `a0320f15` + `--disable-radix-cache` @ 75% BW; `Stk2` = Full Lossless Stack [QSA `num_splits=1` + cross-token QSA KV sharing + Fused Lazy-Replay GDN `2×` pass + Triton 3.9 `USE_TMA` MoE + FP8 dense + fused greedy `lm_head` argmax] @ 80% BW.)*

| Candidate Regime | `M = B×d` | Lossless `tok/step` (`B×AL`) | `Stk0` DRAM (`GB`) | `Stk0` Est. (`tok/s`) | **`Stk2` DRAM (`GB`)** | `BW 100%` Floor | Compute Floor | `Stk2` Real `@80% BW` | **`Stk2` Est. (`tok/s`)** | Mamba VRAM (`ratio=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No-Spec `B=512` | `512` | `512` | `81.3` | `6,708` | `74.0` | `50.7 ms` | `6.0 ms` | `66.4 ms` | `7,707` | `15.0 GiB` |
| No-Spec `B=640` | `640` | `640` | `92.9` | `7,361` | `84.1` | `57.6 ms` | `7.5 ms` | `75.6 ms` | `8,466` | `18.7 GiB` |
| `MTP-1 B=384 (d=2)` | `768` | `672` | `94.0` | `7,492` | `66.8` | `45.8 ms` | `9.0 ms` | `63.2 ms` | `10,630` | `11.2 GiB` |
| `MTP-3 B=256 (d=4)` | `1,024` | `742` | `89.5` | `8,435` | `59.1` | `40.5 ms` | `11.9 ms` | `60.2 ms` | `12,338` | `7.5 GiB` |
| **`MTP-3 B=384 (d=4)`** | **`1,536`** | **`1,114`** | `116.8` | `9,770` | **`71.6`** | **`49.1 ms`** | `17.9 ms` | **`74.3 ms`** | **`~14,992`** | **`11.2 GiB`** |
| **`DFlash2 W=4 B=384`** | **`1,536`** | **`1,114`** | `116.8` | `9,892` | **`71.6`** | **`49.1 ms`** | `17.9 ms` | **`72.9 ms`** | **`~15,280`** | **`11.2 GiB`** |
| `DFlash2 W=6 B=256` | `1,536` | `934` | `104.8` | `9,257` | `62.3` | `42.7 ms` | `17.9 ms` | `64.3 ms` | `~14,537` | `7.5 GiB` |
| **`DFlash2 W=8 B=256`** | **`2,048`** | **`1,057`** | `120.0` | `9,157` | **`65.5`** | **`44.9 ms`** | `23.9 ms` | **`70.0 ms`** | **`~15,107`** | **`7.5 GiB`** |
| **`DFlash2 W=6 B=384`** *(Best `15K+` Sweet Spot!)* | **`2,304`** | **`1,402`** | `139.7` | `10,455` | **`76.4`** | **`52.4 ms`** | `26.9 ms` | **`81.1 ms`** | **`~17,274`** | **`11.2 GiB`** |
| `DFlash2 W=8 B=384` *(Upper Ceiling)* | `3,072` | `1,586` | `162.5` | `10,183` | `81.2` | `55.7 ms` | `35.8 ms` | `89.6 ms` | `~17,700` | `11.2 GiB` |

> **True Lossless Hardware Ceiling on Single G4 96GB (`1,459 GB/s`):**
> - **Absolute theoretical 100% STREAM ceiling (`DFlash2 W=6/8 B=384`, `AL=3.65..4.13`):** `~24,000–26,000 tok/s` (unattainable due to draft time, non-STREAM kernels, `lm_head` BF16 compute, and 600W power cap).
> - **Realistic achievable lossless engineering ceiling (all 5 levers below landed cleanly):** **`~15,000–17,500 tok/s`** (sweet spot: **`DFlash2 W=6 B=384`** [`17.3K` target] or **`DFlash2 W=4 B=384` / `W=8 B=256` / `MTP-3 B=384`** [`~15.0–15.3K` target], with **`46+ GiB` free VRAM** for FP4 KV + CUDA graphs!).

### 5.2 The Exact 5 Mandatory Lossless Breakthroughs Required to Cross `15,000 tok/s`

1. **Breakthrough #1 — Eliminate SM120 QSA Traffic Bomb (`qsa_fp4_sparse_decode.py` L21–22): `-25 to -48 GB/step` at `M=1,536..2,304`!**
   - At `M=2,304` (`DFlash2 W=6 B=384`), stock `chunk=64` (`num_splits=33`) wastes **`25.1 GB/step`** in FP32 split-K partials AND reads **`27.2 GB/step`** of QSA FP4 KV (total **`52.3 GB/step` — more than the entire 35 GB model!!**).
   - **Step 1A (~15 lines Triton, instant):** `num_splits=1` single-pass direct write when `rows * heads_kv >= 376` -> **deletes `25.1 GB/step`** (`100%` bit-exact within BF16 ULP!).
   - **Step 1B (High-value SM120 kernel):** **Cross-token QSA FP4 KV sharing** across the `d=4..8` speculative queries of the SAME request (a single CTA loops over all `d` query tokens of request `r` while streaming the union of their top-2,048 FP4 KV positions ONCE from DRAM!) -> cuts QSA KV from **`27.2 GB -> ~7.9 GB`** (**`-19.3 GB/step`**!).
2. **Breakthrough #2 — Bit-Exact Fused Lazy-Replay GDN Commit (`KDAAttnBackend` pattern -> `GDNAttnBackend`): `-12.08 GB/step` @ `B=384`!**
   - Discovered directly in `hybrid_linear_attn_backend.py`: `MambaAttnBackendBase` ALREADY has `accept_count` (`_can_fuse_accept_state`) for `KDAAttnBackend` — NOT yet wired for `GDNAttnBackend`!
   - **Zero-approximation algorithm:** Skip standalone `_reconstruct_ssm_from_tuples` after verify; on Step $t+1$ verify, load `ssm_states[req]` ONCE (`1 Read`), replay Step $t$'s accepted $a^{(t)}$ `(u, k, g)` tuples in registers with exact `_REPLAY_USE_PTX` rounding, write $H_0^{(t+1)}$ ONCE (`1 Write`), and immediately verify Step $t+1$'s `d` tokens in the same register tile! Drops GDN state pass **`3× -> 2×`** (**`-12.08 GB/step` @ `B=384`**, 100% bit-identical to stock ReplaySSM!).
   - **MANDATORY ACCURACY FIX (`sglang#57810`):** Always pass **`--disable-mixed-chunk`** (or cherry-pick `#57810`) whenever `--enable-linear-replayssm-spec` is active — `#57810` proved mixed-chunk + ReplaySSM silently drops GSM8K by ~4 points under concurrency!
3. **Breakthrough #3 — SM120 MoE (`750 -> 600–640 µs/L`) + `M>16` FP8 Dense + `lm_head` Compute Relief:**
   - Triton 3.9 separate `up`/`_down.json` + hardware `USE_TMA: true` (`#55407` seed + `@evo-architect` evolver) saves `~4.4–6.0 ms/step`.
   - At `M=2,304`, BF16 `lm_head` alone is **`2.34 TFLOP` = `~10.6 ms` at `220 TFLOPS` BF16-FP32acc** + `1.14 GB` BF16 logit writes (`4.58 GB` if upcast to FP32!). Fused vocab-wide **BF16 greedy argmax** (zero FP32 logit materialization, exact greedy match!) + testing **block-FP8 `lm_head`** ONLY IF it passes strict full-vocab teacher-forced KL parity cuts `lm_head` from `~12 ms -> ~4–5 ms`!
4. **Breakthrough #4 — Capacity & Graph Buckets (`#83`):**
   - **`--disable-radix-cache`** (`mamba_ratio 5 -> 1` -> `B=384` fits in `11.2 GiB` Mamba, leaving `46+ GiB` free for KV + CUDA graphs!).
   - Exact discrete `--cuda-graph-bs` buckets (`1 2 4 8 16 32 64 128 192 256 384`) + monitor `600 W` TDP clock sustainability (`nvidia-smi dmon`).
5. **Breakthrough #5 — Host / Python / Detokenizer / SSE Anti-Bottleneck Config (CRITICAL AT `15,000 tok/s`!):**
   - Verified directly in `sglang/srt/arg_groups/fields/serving.py`: defaults are `--stream-interval 1`, `--tokenizer-worker-num 1`, `--detokenizer-worker-num 1`!
   - At `15,000 tok/s`, `15,000` SSE JSON frames/sec + single-GIL Python detokenization **WILL saturate 1 CPU core around `~7,000–12,000 tok/s`**, bottlenecking the GPU even when GPU math hits `16K`!
   - **Mandatory `15K` Server Flags (zero accuracy impact, uses our `48 vCPUs`):**
     ```bash
     --tokenizer-worker-num 4 \
     --detokenizer-worker-num 4 \
     --stream-interval 4          # or 8 (cuts SSE/JSON/ZMQ frame rate 4-8x, <20ms chunk latency)
     # Keep overlap scheduler ON (never pass --disable-overlap-schedule!)
     ```
   - **Mandatory Client Verification (`experiments_b/bench_high_batch.py`):** Always log **3 aligned numbers side-by-side**: (a) `stream=true` (`--stream-interval 1` vs `4/8`), (b) `stream=false` (eliminates client SSE JSON parser ceiling), and (c) server-side Prometheus `Δgeneration_tokens_total / Δt` (ground-truth GPU engine rate) — so host/client CPU bottlenecks are spotted in 10 seconds!

### 5.3 Updated Upstream PR & Issue Additions (Strict Style: Polite, 100% English, Concise, Zero Fluff — Live-Verify + `@verifier` Audit Before `gh` Submit!)
- **New Top Upstream PR Candidate (#6):** `[Perf][NVIDIA] gdn: Support fused-accept lazy ReplaySSM commit on GDNAttnBackend (matching KDAAttnBackend)` — bit-exact `3× -> 2×` GDN state pass reduction across all hybrid GDN models!
- **New Top Upstream PR Candidate (#1B):** `[Perf][NVIDIA] qsa: Cross-token KV sharing for speculative verification in qsa_fp4_sparse_decode` (stacked cleanly on #1 `num_splits=1`!).
- **Issue Fallback Rule:** If any upstream SGLang/FlashInfer/DeepGEMM bug (e.g., `sgl-deep-gemm` SM120 `#419` corruption or `B=384` graph-capture OOM) cannot be fixed cleanly without side effects, file a concise, polite English GitHub Issue with exact minimal repro after `@verifier` sign-off.

---

## 6. `20,000 tok/s` Zero-Side-Effect (`KL=0.000000`) Live-Trace Roofline & Ordered Roadmap (`#109` / `#110`)

> **Live Verified Anchor (`B3b`, `MTP-2 d=3 B=704`, `qsa_b3` + `#55489` + `lazy_fold L=16` + `act1024` + Triton 3.9 MoE):**
> - **Steady decode:** **`15,104.3 tok/s`** (`15,191` server peak, `12,762` stream wall / `12,784` nonstream wall, `487W` avg vs `600W` TDP — NOT power-throttled!).
> - **Quality:** **`KL=0.000000`, `max_abs_lp_diff=0.0`, `ppl_ratio=1.000000`, `1,325/1,325` top-1 BIT-EXACT!**
> - **Measured step time:** `AL=2.265` (`1,595 tok/step`) -> **`T_step = 105.5 ms/step`** at `M=2,112` (`peak_kv_usage=0.98`, `96,953 / 97,887 MiB`).

### 6.1 Exact Live-Silicon Component Breakdown at `B=704, MTP-2 d=3 (M=2,112)` (`105.5 ms` -> `75–84 ms`)

*(Anchored directly to live SM120 JSONs: `evolution_stats_r3m2_high_m.json`, `r3m1_high_m_dense_bench.json`, `trace_5e_b384_fullstep.json`, `trace_b1b_w6_b384.json` — strictly BF16 dense & `lm_head`, ZERO precision loss!)*

| # | Step Component (`B=704, M=2,112`) | Live Est. (`ms`) | Measured Live Silicon Evidence | Strictly Bit-Exact (`KL=0.000000`) Lever | Target Savings (`ms`) |
|---|---|---:|---|---|---:|
| **1** | **Inter-Phase GPU Idle Gaps** | `~6.2–7.6` | `trace_5e_fullstep`: **`7.58 ms`** idle (`39.7%` of inter-phase wall); `trace_b1b`: **`6.19 ms`** idle! | Eliminate host/CUDA sync bubbles between verify graph, ReplaySSM commit, and MTP-2 draft launches (zero math change!) | **`-4.0 to -5.5 ms`** |
| **2** | **GDN `30L` Verify + Conv + Lazy Commit** | `~17.5–19.0` | `gdn_replayssm_spec_circular` (`377 µs` @ B=384) + Triton `d=3` conv + `compact_commit_tiled` | `r3_gdn_verify_sm120_tune` **`block_v=128`** (eliminates 2× duplicated `q/k`+`k_cache` loads) + **`kS=3` CUDA verify conv** + **`L=32` lazy fold** (once chunked `lm_head` frees VRAM) | **`-4.5 to -6.0 ms`** |
| **3** | **`lm_head` + Post-Logits (`M=2,112`)** | `~7.0–7.3` | `r3m1` `bf16_cublas` = **`4.89 ms`** (`425.7 TFLOPS`) + `softcap` (`0.95–1.19 ms`) + `BF16->FP32` (`0.40 ms`) + `argmax<float>` (`0.79 ms`) | **CUDA-Graph L2-Chunked BF16 Greedy `lm_head` (`r3_vocab_chunked_greedy_lmhead`):** skips monotonic `softcap` (`tanh` preserves greedy argmax!) + FP32 cast + `1.05 GB` logit DRAM write; **frees `+2.3 GiB` VRAM -> unlocks `B=768..832`!** | **`-2.5 to -2.9 ms`** |
| **4** | **`hc_combine` + Norm/Elem + `cutlass_80` SM80 Fallback** | `~14.0–15.5` | `hc_combine` (`4.0–4.8 ms`, ~42% BW eff!) + `cutlass_80` SM80 BF16 fallback (`3.1–4.0 ms`, 84 calls!) + `moe_sum_reduce` (`1.0 ms`) + `grouped_gemma_rmsnorm` (`1.0 ms`) + `act_and_mul` (`0.7 ms`) + `triton_poi_fused_mean_mul_sigmoid` (`0.8 ms`) | Fix `cutlass_80` SM80 fallback -> native SM120 cuBLASLt/NVJet BF16 + 128-bit vectorized `hc_combine` + RMSNorm fusion + `#55496` `moe_finalize_gate_add` (PDL Triton, bitwise-equal!) | **`-4.0 to -6.0 ms`** |
| **5** | **FP8 MoE GEMMs (`40L`, `M=2,112`)** | `~30.7` | `evolution_stats` `M=2048`: **`766.9 µs/L`** (`72.0%` STREAM; hard physical floor `552 µs/L = 22.1 ms`!) | Custom SM120 swap-AB `mma.sync` grouped FP8 **preserving exact FP32 `[128,128]` scales** (*GC-MoE SM120* recipe) OR fused SiLU+FP8-quant Triton epilogue -> `~630–660 µs/L` (`84–88%` STREAM) | **`-4.3 to -5.5 ms`** |
| **6** | **BF16 Core Dense (`40L`) + QSA (`10L` `pack3`) + MTP-2 Draft** | `~27.5` | `r3m1` measured BF16 dense `18.43 ms` (`284–355 TFLOPS`) + post-Bomb #1 QSA (`~5.5 ms`) + 2× MTP-1L draft (`~3.5 ms`) | Minor QSA metadata/indexer + MTP draft graph cleanup (**keep dense BF16** — `R3-M1` FP8 W8A8 gave `KL=0.069` -> **REJECTED** under `KL=0.000000`!) | **`-1.0 to -2.0 ms`** |
| **TOTAL** | **`B=704` (`1,595 tok/step`)** | **`~105.5 ms`** (`15,104 tok/s`) | Hard physical cold-data STREAM floor (`~85.8 GB` @ `1,459 GB/s`): **`58.8 ms`** (`~27.1K` ideal) | **Cumulative `KL=0.000000` savings: `-20.3 to -27.9 ms`** | **`~77.6–85.2 ms`** |

### 6.2 Honest Zero-Side-Effect Single-G4 Ceiling Verdict (`#109(d)`)
- **Tier 1 (Levers #1–#4 + `B=768` via `+2.3 GiB` chunked `lm_head` — pure Triton/CUDA-graph/Python clean fixes, ZERO custom grouped-GEMM PTX):** `~83–88 ms` @ `B=704..768` -> **`~18,000 – 19,200 tok/s` (`KL=0.000000`)** — **HIGH CONFIDENCE**.
- **Tier 2 (+ Lever #5 custom SM120 exact-scale grouped FP8 MoE / fused SiLU+quant + `B=768..832`):** `~77–83 ms` @ `B=704` / `~85–88 ms` @ `B=768` -> **`~19,500 – 20,800 tok/s` (`KL=0.000000`)** — **`20,000 tok/s` IS PHYSICALLY REACHABLE**, sitting near `~78–82%` of the cold-data STREAM limit!
- **Explicitly REJECTED under `#109`'s strict `KL=0.000000` rule:** `R3-M1` online FP8 W8A8 dense (`KL=0.069`, `top1=95.6%`), FP8 `lm_head` (`top1=89–91%` random), and unverified `DeepGEMM` UE8M0 scale rounding unless proven bit-exact / `KL <= 1e-4` with `100%` top-1.

### 6.3 Stage P2–P4 Notes (`#110` Strict One-Variable-at-a-Time Protocol)
- **Stage P2 (`wall/steady >= 92%` & `p99 ITL`):** In `B3b` (`B=704`), `wall/steady = 12,762 / 15,104 = 84.5%` because `75,624` initial prompt tokens took `ttft_p95 = 2.74 s` (`9.7%` of `28.24 s` wall) + drain tail (`~5%`). Tuning `--chunked-prefill-size` (Stage P3) + `--batch-notify-size` / scheduler fairness directly lifts `wall/steady` past `90–93%` and cuts `chunk_itl_p99` (`805 ms` -> `<400 ms`).
- **Stage P4 (Solo `b=1` Backport — `586.2` mean / `828` peak):** Backporting `R3-BOMB1` (`QSA B4`), `R3-BOMB2` (`#55489` CUDA `d=8` conv + zero-FP32 greedy argmax), `R3-BOMB2B` (GDN lazy fold), and `hc_combine` vectorization recovers `~0.55–0.90 ms` (`7.04 -> ~6.15–6.50 ms`), pushing fixed-AL `b=1` cleanly to **`~635–670 tok/s` mean / `~900–945 tok/s` peak (`KL=0.000000`)**; reaching `>700 mean / 1,000+ peak` requires lossless adaptive `W ∈ {6,8,10,12}` (`R3-A`, gated by the 5-min offline oracle).


