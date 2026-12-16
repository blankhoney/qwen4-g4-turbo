# 2025–2026 Chinese AI Labs Paper Insights & Off-the-Shelf Ecosystem Audit — Qwen4-35B-A3B-FP8 on G4 (SM120)

> **Date:** 2026-12-15 | **Author:** `model-scout` | **Sanity-Ranked With:** OpenAI Codex `gpt-6.3-astra` (`reasoning_effort=xhigh`, session `01a27bd2-40c1-7722-ad42-ef397887bbd4`)
> **Baseline Anchored Against (`Iter 12C` live on G4 `RTX PRO 6000 96GB`, `1,459 GB/s` STREAM BW, PCIe Gen5 ×16, `176 GiB` Host RAM):**
> - **Throughput & VRAM:** **`467.2 tok/s`** realistic `b=1` mean (`650.5 tok/s` peak, `AL=4.26` @ `W=8`), **`2,050 tok/s`** `b=32`, **`76.06 GiB`** VRAM.
> - **Reconciled Exposed Critical Path (`8.225 ms` GPU / `9.13 ms` e2e):**
>   1. `MoE_V3` (`gate_up` `1,793.7 us` + `down` `915.2 us`): **`2,708.9 us` (32.9%)** *(Crucial PDL catch confirmed by both Codex & `#36` live trace: `quant_act_128` is hidden by PDL with only **`31.5 us`** exposed — DO NOT chase standalone `quant_act_128` fusion unless MoE itself shrinks!)*
>   2. `sm120_pdl_gemv` (unquantized BF16 `shared_expert`, `linear_attn`, `self_attn` dense weights = `3.57 GB`): **`1,940.2 us` (23.6% EXPOSED!)**
>   3. `HC_mix_boundary` (82 Hyper-Connection sites = **244 micro-kernels**!): **`1,162.9 us` (14.1% EXPOSED!)**
>   4. `Target_BF16_lm_head` (`248,320 × 2,048` BF16 = `1.02 GB`): **`678.6 us` (8.3% EXPOSED!)**
>   5. `Other` (427 micro-kernels) + `GDN` + `QSA` + `Draft` + `Host`: **`1,735 us` (21.1%)** + **`0.56–0.90 ms`** host/glue overhead.
> - **Hard Rules:** Target weights **`>= FP8/Q8` ONLY**, **ZERO quality/uncensored regression**, **Apache-2.0 / clean provenance** (`[Upstream/PR]` vs `[Paper-Inspired]` vs `[Original]`).

---

## Part I — Off-the-Shelf Ecosystem Audit (2026-12-15, Honest Benchmark Check)

Before writing any custom kernel, we audited EVERY major open-source engine & Dec 2026 community release for `Qwen4-35B-A3B` (`>= FP8/Q8`) on Blackwell SM120 (`RTX PRO 6000 96GB`):

| Engine / Package (Dec 15, 2026) | SM120 `Qwen4-35B-A3B` (`>=FP8`) Status | Published / Verified Speed on RTX PRO 6000 | Gaps / Why It Doesn't Replace Our Stack (or What to Adopt) |
|---|---|---|---|
| **SGLang `main` + PR `#58344`** *(Our Current Base)* | **Turnkey Production #1** (Apache-2.0, Day-0 DFlash2 + `set_dflash_layers_to_capture` + 12 SM120 kernels) | **`467.2 tok/s`** realistic `b=1` (`650.5` peak), **`2,050 tok/s`** `b=32` (with our `MoE_V3`) | Still leaves **huge custom SM120 gaps**: BF16 dense `pdl_gemv` (`1.94 ms`), tiny-M `M=8` FP8 MoE (`2.71 ms`), 244 HC micro-kernels (`1.16 ms`), `0.56–0.90 ms` host/glue overhead, `W=8` AL ceiling, and `b=32/64` auto-bypass! |
| **`sfumato-ai/seppia v0.7.0`** *(★700, `BUSL-1.1`)* | **⚠️ Fastest Off-the-Shelf Solo `b=1` C++20 Binary!** Supports Official FP8 + DFlash2/DSpark/MTP + OpenAI/Anthropic API | Official FP8 (`dense=int8, kv=seal2`): **MT-Bench `468.3`**, **Math `818.7`**, **Code `1,154.7 tok/s`**, TTFT **`23.9 ms`**; 224K FP8 (`dense=fp8, kv=fp8`) prefill **`30.4K–33.3K`**, VRAM **`36.77 GiB`**! | **3 major disqualifiers for production replacement:** (1) **`BUSL-1.1` commercial-restricted license** + "super early beta"; (2) **Weak batching** (RTX 5090 table: `C=4=600`, `C=8=688 tok/s` — SGLang beats it **3–5× at `b=16..32`**!); (3) Headline `818–1,155` uses lossy `seal2` 2-bit KV! **HOWEVER, it proves 2 massive lossless architectural wins we MUST adopt in SGLang:** **online `>= FP8/Q8` quantization of dense layers (`3.57 -> 1.79 GB`)** and **0-VRAM PCIe Gen5 host-RAM PLE streaming (`76 -> ~37–57 GiB`)**! |
| **`yhfgyyf/sglang-Qwen4-35B-A3B-4090 v2.7.0`** *(Apache-2.0)* | **SM89 (RTX 4090 48GB) only** (not prebuilt for SM120 96GB) | On 1,008 GB/s 4090 FP8: Daily `292.9`, Math `509.9`, Code/Edit `587.5`, High-Hit `652.8` (`b=1`); `4,232` (`b=10`); Prefill `30.7K` | **Richest Apache-2.0 kernel goldmine to port to SM120!** Its PTX (`mma.m16n8k32.f32.e4m3`, `cp.async.cg`, `IMMA.16832`, `<=24 KB` SMEM) compiles cleanly on SM120 (`-arch=sm_120`): `sm89_qwen4_fp8_p2_tc.cu` (Swap-AB 95%-BW FP8 MoE + HC), `sm89_bf16_lt_v2.cu`, `sm89_suffix_draft.cu`, `sm89_qwen4_p7_tree.cu`, `sm89_qwen4_fast_logits.cu`, and `W=1` auto-bypass at `B>=8`! |
| **vLLM Nightly (`0.36.0rc1.dev52+`)** | Production FP8/BF16 + MTP-3 + SM120 NVFP4 KV | `~260–310 tok/s` `b=1` (MTP-3) | Lacks Day-0 Qwen4 DFlash2 wiring (`AL` capped at MTP-3 ~2.9 vs DFlash2 4.3–5.8); cu132 wheel mismatch risk with Colab Driver `580.82` (CUDA 13.0). |
| **NVIDIA TensorRT-LLM** | **Not turnkey on SM120 today:** Qwen4 Modeling V2 (`#23389`, GB300) & SM120 QSA NVFP4 KV (`#23923`) still **OPEN** (Dec 15); HC int32 overflow `#23959` open; no DFlash2 | N/A on SM120 FP8+DFlash2 | Skip tonight; revisit only after `#23389` & `#23923` merge. |
| **LightSeek `TokenSpeed`** *(Qwen4 official partner)* | SM100 (B200/GB200), SM90 (Hopper), AMD MI355X only; MTP-3 only | No SM120 recipe | No RTX PRO 6000 SM120 recipe, no DFlash2. |
| **InternLM `LMDeploy` / Tsinghua `KTransformers`** | `LMDeploy` has 1 open Hopper-only PR (`#5253`, Dec 14); `KTransformers` PR `#2335` (Dec 14) targets CPU/GPU hybrid offload for low-VRAM boxes | N/A for 96GB GPU-resident turbo | Neither targets 96GB SM120 peak speed. |
| **`llama.cpp` / `ik_llama.cpp`** (`Q8_0` GGUF, `59 GB`) | Works on SM120 w/ MTP (`-ctk q8_0 -ctv q8_0 -fa on`) | `~110–135 tok/s` `b=1` | **3.5–4× slower** than our SGLang stack; weak batching, no DFlash2 block-diffusion server. |

**Bottom Line for Provenance (`docs/OPTIMIZATION_DECISION_ARCHIVE.md`):** No Apache-2.0 production serving package beats our SGLang SM120 stack across combined `b=1` + `b=32` + full OpenAI/vision/tool-calling. Every custom optimization below fills a **genuine, verified upstream gap**!

---

## Part II — Top 2025–2026 Chinese AI Labs & Open-Source Breakthroughs Mapped Directly to Our Exposed Bottlenecks

### 1. [Island A / C — **#1 Highest Single-Stream ROI**] Online `FP8` / `INT8` (`>= Q8`) Quantization of Unquantized BF16 Dense Projections + cuBLASLt/GEMV Fusion
- **Targets Exposed Bottleneck:** **`sm120_pdl_gemv` = `1,940.2 us` (23.6% of total GPU time!)** — Qwen4-35B-A3B-FP8 leaves all 40 layers of `linear_attn` (`in_proj_qkv/z/a/b`, `out_proj`), `self_attn` (`q/k/v/o`), and `shared_expert` (`gate/up/down`) in BF16 (`3.57 GB` read EVERY step!).
- **Sources:**
  - `sfumato-ai/seppia v0.7.0` (`dense=fp8` / `dense=int8` on RTX PRO 6000 FP8 -> proves `33.3K` prefill & `818–1,155 tok/s` `b=1` while keeping target weights strictly `>= FP8/Q8`!)
  - `yhfgyyf/sglang-Qwen4-35B-A3B-4090` (`sm89_bf16_lt_v2.cu` eliminating `splitKreduce` launches on `M=8..80`, `860–940 GB/s` on 4090; `sm89_qwen4_p5_hc.cu` FP8 dense path).
- **Expected Gain:** Quantizing `shared_expert` + `in_proj_qkv` + `out_proj` + `q/k/v/o_proj` online to **per-channel INT8 W8A16 or block-128 FP8** cuts dense weight read from **`3.57 GB -> ~1.79 GB`**, saving **`~0.85–1.10 ms/step` EXPOSED** (**`467 -> ~520–540 tok/s` `b=1`**!), plus `1.15–1.35×` prefill TTFT win!
- **Strict Quality Gate & Recipe:** Start selectively with `shared_expert.{gate,up,down}_proj` + `linear_attn.in_proj_qkv` + `self_attn.{q,k,v,o}_proj` (keep `conv1d`, `in_proj_a/b`, routers, norms in BF16!). Run `quality_eval.py` (EN/ZH/code/math/tool/refusal + logprob diff); keep ONLY layers with zero quality/KL degradation!

### 2. [Island A / C — **#2 Exposed MoE Kernel Win**] DeepSeek `DeepGEMM` / `yhfgyyf` Swap-AB `mma.m16n8k32.f32.e4m3` Tiny-M FP8 MoE
- **Targets Exposed Bottleneck:** **`MoE_V3` (`gate_up` `1,793.7 us` + `down` `915.2 us`) = `2,708.9 us` (32.9% EXPOSED!)**
- **Sources:**
  - DeepSeek `DeepGEMM` (block-128×128 FP8 two-level FP32 accumulation & SwiGLU epilogue quantization fusion) + `TileLang` (PKU/MSRA/DeepSeek Chinese systems ecosystem).
  - `yhfgyyf/sglang-Qwen4-35B-A3B-4090`: **`sm89_qwen4_fp8_p2_tc.cu` (`moe_decode_tc_v7`, 984 lines, Apache-2.0!)** — achieves **93–95% HBM BW** on `M <= 16` via: (a) Swap-AB native FP8 `mma.m16n8k32.f32.e4m3` (`A=W[16,32], B=X_q[8,32]`, `18 KB` SMEM -> 5 CTAs/SM, reads `W1` ONCE for `count=1..16`!), and (b) **zero-K-loop single-shot `8 KB` `cp.async.cg` `w2_tc_v7` with overlapped on-the-fly Mid FP8 quant + direct L2-hot `red.global.add.f32`** (`16 KB` SMEM -> 6 CTAs/SM!).
- **Expected Gain:** Lifts `MoE_V3` from ~68–75% BW toward **90–95% BW** (**`-0.45 to -0.80 ms/step` EXPOSED** -> **`+25–50 tok/s` `b=1`**), with **`18 KB` SMEM** comfortably inside SM120's `99 KB` limit and zero quality drift!

### 3. [Island B / D — **#1 Batched `b=32/64 -> 3,000+ tok/s` ROI**] Zero-Sync Static `W=1` Auto-Bypass at `B >= 8` + `B=48/64` & Mamba-Cache Sweep
- **Targets Bottleneck:** **`b=32 = 2,050 tok/s`** -> pushing toward **`3,000+ tok/s`**! (Ranked **#2 overall tonight ROI** by Codex Astra 6.3 xhigh: `15–25 min` effort!)
- **Sources:** `yhfgyyf v2.7.0` (`Lightweight Static W=1 Zero-Sync Auto-Bypass` replacing heavy `RaggedVerifyMode.COMPACT`, which regressed coding/high-hit `-6%..-17%`; boosted `B=10/32` low-accept prose **`+12–22%`** and `B=10` FP8 coding to `1,204 tok/s`, high-hit to **`4,232 tok/s`**!).
- **Expected Gain & Math (Codex verified):** **`+250–650+ tok/s`** aggregate immediately from sweeping `B ∈ {32, 48, 64}` × `{spec off, MTP-3, DFlash2 W=8, W=4, static W=1 auto-bypass}` + raising `--mamba-full-memory-ratio` / `max_mamba_cache_size`. Hitting `3,000 tok/s` at `B=64` requires effective step time `<= 21.33 ms/tok` (physically reachable with `FP8` + `B=64` + adaptive spec bypass!).

### 4. [Island A / C — **#3 Exposed Kernel Win**] DeepSeek `mHC` (`arXiv:2512.24880`) + SGLang `#55227` + `hc_mix_tc_v4` Hyper-Connection Fusion
- **Targets Exposed Bottleneck:** **`HC_mix_boundary` = `1,162.9 us` (14.1% EXPOSED, 244 micro-kernels/step!)**
- **Sources:**
  - DeepSeek **mHC** (*"mHC: Manifold-Constrained Hyper-Connections"*, `arXiv:2512.24880`) + upstream SGLang `deepseek_v4/mhc_post_combine_norm_decode.cuh` + **SGLang PR `#55227`** (proven bit-exact **`4.98 -> 1.46 us`** at `M=8` across 82 sites = **`0.289 ms/step`**!).
  - `yhfgyyf` `sm89_qwen4_fp8_p2_tc.cu` (`hc_mix_tc_v4`, zero-K-loop single-shot `W_up[32,256]` + overlapped `Part` reduce+SiLU) & `sm89_qwen4_p5_hc.cu` (`hc_mix_fp8_small_m`, **`1.42×` faster** than SGLang BF16!).
- **Expected Gain:** **`0.29–0.45 ms/step` EXPOSED** (**`+18–30 tok/s` `b=1`**), collapsing `244 -> ~82` launches cleanly with bit-exact / zero-regression numerics!

### 5. [Island B / C — **Algorithmic Multiplier Breaking the `W=8` `AL=4.26` Ceiling!**] Wider Block / Zero-Sync GPU Suffix Hybrid / DDTree `W=8` Tree Verify
- **Targets Bottleneck:** `AL = 4.26` capped by linear `block_size=8`! (Because hardware bandwidth caps step latency, lifting `AL` from `4.26 -> 5.5–7.2` is the ONLY path to **`600–750+ tok/s` `b=1`**!)
- **Three Ranked Sub-Tracks (Strictly 100% Lossless via Target Rejection Sampling):**
  - **5a. Fast Sweep (10–15 min) — `block_size ∈ {10, 12, 16}` + `incoai/Qwen4-35B-A3B-DFlash2` long-ctx A/B:** Test immediately; note Codex math: `RadixArk` was trained at `W=8`, so if `W=12/16` pushes step time from `9.1 -> 10.0 ms`, it must achieve **`AL > 4.67`** to win (likely helps math/code, may hurt prose!).
  - **5b. Medium Effort (45–60 min, High Real-World ROI, `KL=0.0`) — Zero-Sync GPU Suffix Hybrid Drafter:** `yhfgyyf v2.7` (`sm89_suffix_draft.cu`, `6.6–10.1 us`, `3 MB` VRAM, 64K-token GPU ring per request, `min_match=6`, exact Dirac `q_row=1.0` sampling). Boosts code/JSON/config/doc revision **`+28.7%`**, `b=8` daily **`+14.8%`**, repetition to **`al=8.000`**!
  - **5c. Stretch Breakthrough (90–180 min) — `DDTree` (`arXiv:2604.12989`, Ringel & Romano) + DeepSeek-V4 Branch-Aware Tree Spec-Decode (`arXiv:2609.24698`) + `yhfgyyf` `W=8` Confidence-Pruned Tree Verify (`sm89_qwen4_p7_tree.cu`):** Packs a confidence-pruned branching tree from DFlash2's top-k marginals into the **EXACT SAME `W=8` CUDA Graph slot** (0 extra MoE BW, 0 extra KV VRAM -> **`+20.9%`** measured on `Qwen4-35B-A3B-FP8`!). *Caveat (Codex + DeepSeek-V4 `arXiv:2609.24698`)*: Must implement branch-exact rollback for GDN SSM (`ReplaySSM`), Conv1D, PLE ShortConv, and QSA indexer!

### 6. [Island D / C — **Resource-Saving VRAM Breakthrough (`76.06 -> ~57 GiB`!)**] DeepSeek `Engram` (`arXiv:2601.07372`) + `SlackTier` + `vLLM #73081` PCIe Gen5 PLE Tiering
- **Targets Bottleneck:** **`76.06 GiB` VRAM** (leaving only ~19.5 GiB headroom on 95.6 GiB G4 — limiting `b=64` concurrency & extreme multi-request KV!).
- **Sources:** DeepSeek **Engram** (*"Conditional Memory via Scalable Lookup"*, `arXiv:2601.07372`, `deepseek-ai/Engram`), SGLang **`SlackTier`** (2026 Engram tiering notes: step-start overlapped host lookup + tiny GPU hot-row cache cutting memory 6× at `<1.4%` decode overhead), **`vLLM #73081`** (CUDA VMM `gpu_resident_gib` leading-row hybrid mapping), and **`seppia v0.7.0`** (`--embed-host` streaming 20.5B PLE from host RAM at `0.00 GiB` VRAM while still hitting `818–1,155 tok/s`!).
- **Exact G4 Physics:** G4 has **PCIe Gen5 ×16 (`~64 GB/s`)** and **`176 GiB` Host RAM**! Fetching `M=8` PLE rows (`8 × 8 × 2048 B = 128 KB`) takes **`~2.5 us`** over Gen5 — completely hideable by overlapping with Layers 0–1!
- **Immediate 10-Min Test (Zero Code!):** Benchmark SGLang **default host-pinned PLE (removing `--no-ple-offload-embedding`)** vs `--no-ple-offload-embedding` on G4's PCIe Gen5 ×16! If decode delta is `< 1%`, you instantly free **`19.07 GiB` VRAM (`76.06 -> ~57.0 GiB`!)**, **DOUBLING pure-VRAM KV capacity** and unlocking **`b=64` concurrency**!

### 7. [Island A / C — **P2 `678.6 us` `lm_head` Target**] `FWHT-2048` + 100% Bit-Exact Cauchy-Schwarz INT8 Screening (`sm89_qwen4_fast_logits.cu`) vs Quality-Gated Online FP8 `lm_head`
- **Sources:** `yhfgyyf v2.6` (`sm89_qwen4_fast_logits.cu`: Hadamard-rotated INT8 scan + exact Cauchy-Schwarz upper-bound check + exact BF16 verification on the ~1–16 surviving rows -> 100.000% bit-exact greedy at ~1.8–2× speed, saving `~0.25–0.33 ms/step`).
- **Codex Sanity Verdict:** Exact CS-INT8 screening with softcap/tie-breaking/sampling fallback takes 90–180 min -> **defer CS-INT8 tonight**; instead, test a 15-min **online per-channel FP8 `lm_head`** (`>= FP8`!) strictly gated on `quality_eval.py` (keep ONLY if 0 accuracy/logprob/refusal regression; otherwise keep BF16 `lm_head`!).

### 8. [Explicitly Deferred / Do NOT Chase Tonight]
- **Standalone `quant_act_128` fusion:** `#36` proved PDL already hides it (`31.5 us` exposed — near-zero net win unless MoE kernels shrink first!).
- **`DMTP-FP8`** (`yhfgyyf/Qwen4-35B-A3B-DMTP-FP8`): Only `+4%` at `T=1.0`, *regresses* greedy (`292.9 -> 277.3`), heavy custom integration -> skip!

---

## Part III — Combined Risk-Adjusted Sprint 2 Priority Table (Reconciled with `#36` Live Trace + Codex Astra 6.3 xhigh Audit)

| Rank | Technique & Provenance | Target Island | Tonight Effort | Projected Gain (Exposed) | Exactness / Risk |
|---:|---|---|---:|---|---|
| **1** | **PLE Host-Offload A/B over PCIe Gen5 ×16** (`[Paper-Inspired: DeepSeek Engram arXiv:2601.07372 / SlackTier / seppia]`) | Island D (VRAM) | **10 min** *(flag only!)* | **`-19.07 GiB` VRAM** (`76 -> 57 GiB`), unlocks `b=64` & 2× KV | **100% Bit-Exact**; test if Gen5 decode cost is `<1%`! |
| **2** | **Batched `B=32/48/64` + Static `W=1` Auto-Bypass + Mamba Cache Sweep** (`[Paper/OSS-Inspired: yhfgyyf v2.7]`) | Island B / D (Batched) | **15–25 min** | **`+250–800+ tok/s`** batched (`2,050 -> 2,600–3,200+`) | **100% Lossless**; lowest risk, huge `b=32/64` lift! |
| **3** | **Online `FP8/INT8` (`>=Q8`) Dense Linear Quant (`sm120_pdl_gemv` `1.94 ms` exposed!)** (`[OSS-Inspired: seppia v0.7 / yhfgyyf p5]`) | Island A (Bandwidth) | **30–45 min** | **`-0.85 to -1.10 ms`** -> **`+50–75 tok/s` `b=1`** (`~520–545`) | Strictly `>= FP8/Q8`; **MUST pass `quality_eval.py` per-layer!** |
| **4** | **HC Combine + RMSNorm + Mix Fusion (`1.16 ms` exposed, 244 launches!)** (`[Upstream/Paper: DeepSeek mHC arXiv:2512.24880 + SGLang #55227 + yhfgyyf hc_mix_tc_v4]`) | Island A / C | **25–45 min** | **`-0.29 to -0.45 ms`** -> **`+18–30 tok/s` `b=1`** | **Bit-Exact** (`#55227` verified `4.98->1.46 us` at `M=8`)! |
| **5** | **Swap-AB `mma.m16n8k32.f32.e4m3` + Zero-K-Loop `w2` FP8 MoE V4 (`2.71 ms` exposed!)** (`[Paper/OSS-Inspired: DeepGEMM + yhfgyyf moe_decode_tc_v7]`) | Island A / C | **40–60 min** | **`-0.45 to -0.80 ms`** -> **`+25–55 tok/s` `b=1`** | **Bit-Exact/Lossless**; `18 KB` SMEM fits SM120 (`99 KB`)! |
| **6** | **Break `W=8` AL Cap: `block_size=10/12/16` (10m) + Zero-Sync GPU Suffix Hybrid (45m) + Optional `W=8` DDTree Verify (stretch)** (`[Paper/OSS: DDTree arXiv:2604.12989 / DeepSeek-V4 arXiv:2609.24698 / yhfgyyf v2.7]`) | Island B / C | **10 min (`W` sweep)** / **45–60 min (Suffix)** | `W` sweep: `-5%..+10%`; Suffix: **`+15–29%` code/edit/batched**; Tree: **`+15–21%`** | **100% Lossless** (`KL=0.0`); verify rollback on every position `0..W-1`! |
| **7** | **Online FP8 `lm_head` (`0.68 ms` exposed)** *(defer complex CS-INT8 `FWHT-2048` tonight)* | Island A / C | **15 min** | **`-0.25 to -0.32 ms`** -> **`+15–22 tok/s` `b=1`** | **Strict quality gate** — revert immediately on ANY KL/greedy/refusal drift! |

**Stacked Realistic Sprint 2 Projection (Stacking Ranks 1–6 cleanly with ZERO quality drop):**
- **GPU step time:** `8.23 ms` -> **`~6.0–6.6 ms`** (e2e `9.13 ms` -> **`~6.6–7.2 ms`**)
- **Single-stream `b=1`:** **`~580–650+ tok/s` realistic mean** (and **`750–900+ tok/s`** peak / code+edit with Suffix/Tree!)
- **Batched `b=32/64`:** **`~2,600–3,200+ tok/s`**
- **VRAM:** **`~57–59 GiB`** (down **`~17–19 GiB`** from `76.06 GiB`, doubling KV pool!)
