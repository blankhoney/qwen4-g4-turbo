# H100 80GB (SM90) Optimization Delta & Emergency Plan C Contingency Analysis

> **Date:** 2026-12-15 | **Author:** `model-scout` | **Companion To:** `docs/OPTIMIZATION_BLUEPRINT.md`
> **Purpose:** Equip `@kernel-opt` for zero-friction instant launch if `@colab-infra`'s alternating `G4 -> H100` poller lands an **`H100 80GB` (SM90)** first, and provide an evidence-backed Go/No-Go evaluation of Emergency Plan C (`2× A100 40GB PP=2`).

---

## 1. H100 80GB (SM90) vs G4 RTX PRO 6000 (SM120) — Exact Hardware & Memory Delta

### 1.1 Colab H100 SKU Catch & Bandwidth Roofline
- **Colab H100 Hardware Profile:** Live Google Colab `nvidia-smi` snapshots report **`NVIDIA H100 80GB HBM3`** (`81,559 MiB` = **`79.65 GiB`** usable VRAM), **`SM90`** (`132 SMs`, **`228 KiB` max opt-in SMEM/block** — `2.3×` larger than SM120's `99 KiB`!, WGMMA + TMA, native Hopper FP8 Tensor Cores), **power-capped to `350W`** (vs `700W` on bare-metal SXM5).
  - **Bandwidth note:** `H100 80GB HBM3` carries **`3,350 GB/s` HBM3** (`2.10×` G4 Server Edition's `1,597 GB/s`!). Because single-stream decode is overwhelmingly **memory-bandwidth bound**, the `350W` TDP cap barely impacts `b=1` decode speed (though heavy compute-bound long-prompt prefill may clock-throttle slightly vs 700W). *Fallback case: if Colab ever assigns an H100 PCIe HBM2e (`2,000 GB/s`), still `1.25×` faster than G4 Server Edition.* **Measure actual live DRAM bandwidth in Phase 0 regardless.**

### 1.2 Exact VRAM Fit Math: **100% ON-GPU PLE Fits on H100 80GB (`79.65 GiB`)!**
Target: **`slugger2333/Qwen4-35B-A3B-FP8-Abliterated`** (`56.03 GiB` total) + DFlash2 drafter (`0.50–0.74 GiB`):

| Placement Mode on H100 80GB (`79.65 GiB`) | GPU Weights | Runtime + CUDA Graphs + GDN State | Free KV Cache Pool | Practical Context Capacity (10 QSA Layers) | Recommendation |
|---|---:|---:|---:|---|---|
| **100% On-GPU (`--no-ple-offload-embedding`, incl. 19.07 GiB PLE + DFlash2-FP8)** | **`56.53 GiB`** (`56.77 GiB` w/ BF16 DFlash2) | `~4.5–5.5 GiB` | **`~17.5–18.5 GiB`** | **`~850K–900K` tokens in exact BF16 KV** (`20 KiB/tok`) · **`1M` native in FP8 KV** (`10 KiB/tok` = 10 GiB) | **PRIMARY for `b=1..16`** — ZERO PCIe PLE latency + massive KV headroom! |
| **CPU-Offloaded PLE** *(default if `--no-ple-offload-embedding` omitted)* | `37.45 GiB` *(+19.07 GiB Host RAM)* | `~5.0–6.0 GiB` | **`~36.0 GiB`** | **`1M` native even at `b=32..64` in BF16 KV** | Use ONLY if sweeping extreme concurrency (`b >= 32`) + massive simultaneous contexts! |

*(Note: Full-precision BF16 `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3` at `67.69 GiB` GPU-resident with CPU PLE offloaded ALSO fits tightly on H100 80GB with `~7–9 GiB` headroom for graphs + KV -> `~200K–400K` tokens, `~260–400+ tok/s` w/ MTP-3 or DFlash2.)*

### 1.3 H100 80GB Roofline & Expected Throughput (`Qwen4-35B-A3B-FP8`)
Using the exact uniform-routing expert-union model (`U(M) = 256 × [1 - (248/256)^M]`), with **FP8 draft `lm_head`** (`508 MB` via `#56441`, since NVFP4 is SM100+ only):
- **`M=1` (no spec, `5.60 GB/step`):** Ideal ceiling `3,350 / 5.60 = 598 tok/s` (`357 tok/s` @ 2,000 GB/s) -> realistic **`~220–290 tok/s`**.
- **`M=4` (MTP-3, `8.43 GB` target + `~0.51 GB` FP8 draft head = `8.94 GB/cycle`):** Ideal `2.67 ms/cycle` -> realistic **`~330–430 tok/s`** `b=1`!
- **`M=8` (DFlash2 `block_size=8`, `11.82 GB` target + `0.53 GB` DFlash2-FP8 + `0.51 GB` FP8 draft head = `12.86 GB/cycle`):**
  - **@ `3,350 GB/s` (HBM3):** Ideal cycle **`3.84 ms`** (`~5.1–6.4 ms` at 60–75% effective BW) -> at `AL=3.9–5.8`: **`~600–1,130 tok/s` theoretical / `~420–750+ tok/s` realistic `b=1`**!
  - **@ `2,000 GB/s` (worst-case PCIe):** Ideal cycle `6.43 ms` (`~8.6 ms` at 75% BW) -> **`~380–600 tok/s` realistic `b=1`**!
  - **Batched (`b=16..32`):** **`~2,500–4,500+ tok/s`** aggregate output (consistent with published H100 `3,293–4,515 tok/s` @ `b=64`!).

---

## 2. Exact SGLang `SM90` vs `SM120` Code, PR & Flag Delta (Verified Directly in Repo)

### 2.1 Repo Branch Confirmation (Critical Catch Verified in `qwen4_exp.py`)
- **`sglang` `main` ALREADY CONTAINS `set_dflash_layers_to_capture`** (`python/sglang/srt/models/qwen4_exp.py`, 16 DFlash2 tap hits — **missing from the deprecated `qwen4` branch**!) AND merged **`#55684`** (`fp4_e4m3_block16` KV cache) today.
- **Unified Build for BOTH `G4` (SM120) and `H100` (SM90):** Clone `sglang` `main` + cherry-pick PR `#58344` + PR `#56441` (+ optional `#55227`), then install **`transformers==5.27.1`** *after* `sglang` (overriding `sglang`'s `transformers==5.19.0` pin!).

### 2.2 Exact SM90 vs SM120 PR & Flag Matrix (DO NOT Mix These Up!)

| Knob / PR | `G4` (`RTX PRO 6000 96GB`, **SM120**) | `H100 80GB` (**SM90**) | Why / Verified Source |
|---|---|---|---|
| **PR `#58344`** *(12 SM120 `bs=1` kernels)* | **ACTIVE** (gated `capability == (12,0)`) | **Safe No-Op** (auto-skipped on SM90) | Safe in one unified `sglang` build for both GPUs. |
| **PR `#56441`** (`--speculative-dflash-lm-head-dtype`) | `nvfp4` (`3.56×` smaller) or `fp8` | **`fp8` ONLY** (**`nvfp4` REJECTED on SM90!**) | `#56441` `_resolve_dflash_lm_head_dtype`: `nvfp4` requires SM100+, `fp8` requires SM89+. |
| **PR `#55227`** *(HC combine+RMSNorm `H=2048, M<=32`)* | Adapt SM100 gate to SM120 | Adapt SM100 gate to SM90 (or custom Triton HC) | Open PR targets SM100; SM90 has `228 KiB` SMEM for easy fusion! |
| **FP8 MoE Backend** | FlashInfer CUTLASS / Triton / custom P0 GEMV | **DeepGEMM** (`sgl-deep-gemm==0.2.9`, native SM90 block-128×128 WGMMA!) + custom P0 tiny-M GEMV | DeepGEMM is Hopper SM90's signature block-128×128 FP8 kernel; still leaves tiny-M (`1.11` rows/expert @ `M=8`) speedup on the table! |
| **Attention / QSA / GDN** | `--qsa-indexer-dtype fp8_e4m3`, FlashInfer GDN prefill/decode, **`--linear-attn-verify-backend triton`** | **Exact same flags!** (Official SGLang `h200` SM90 cookbook verified!) + FA3 (`sgl-fa3==0.1.0`) native on SM90 | Setting `--linear-attn-verify-backend triton` explicitly enables lossless `(u,k,g)` GDN ring on BOTH SM90 & SM120! |
| **Target KV Cache (`--kv-cache-dtype`)** | Start `bfloat16` ref -> A/B `fp8_e4m3` & `fp4_e4m3_block16` (`#55684`) | Start **`bfloat16`** ref -> A/B **`fp8_e4m3`** (native SM90 FP8 KV; `fp4_e4m3_block16` native sparse decode is Blackwell/SM100+) | On H100 80GB, exact `bfloat16` KV already holds ~850K tokens with on-GPU PLE! |
| **PLE Placement** | `--no-ple-offload-embedding` (`~38 GiB` free) | `--no-ple-offload-embedding` (`~22.9 GiB` free; `--mem-fraction-static 0.85`) | Zero PCIe latency on both cards! |
| **SMEM / Autotune Guard** | **`SMEM <= 99 KiB`**, `188 SMs`, `stages=1..3` | **`SMEM <= 228 KiB`**, `132 SMs`, `stages=3..5`, larger `BLOCK_N=128` tiles | SM90 has `2.3×` SMEM/block -> unlock deeper Triton/WGMMA pipelining! |

### 2.3 Golden H100 80GB (`SM90`) SGLang Launch Command (DFlash2 + 100% On-GPU PLE)
*(Matches official SGLang `h200` SM90 FP8+DFlash2 recipe flags verbatim, adding `--no-ple-offload-embedding` and `#56441` FP8 draft `lm_head` once verified):*
```bash
HF_HUB_ENABLE_HF_TRANSFER=1 python -m sglang.launch_server \
  --model-path slugger2333/Qwen4-35B-A3B-FP8-Abliterated \
  --trust-remote-code \
  --host 127.0.0.1 --port 8000 \
  --tp 1 \
  --no-ple-offload-embedding \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 8192 \
  --qsa-indexer-dtype fp8_e4m3 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --linear-attn-verify-backend triton \
  --mamba-ssm-dtype bfloat16 \
  --kv-cache-dtype bfloat16 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 \
  --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-use-block-verification \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4
# Phase 2 A/B upgrades on SM90:
#   1) Swap draft to yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8 (and test incoai/Qwen4-35B-A3B-DFlash2 on long ctx)
#   2) Add --speculative-dflash-lm-head-dtype fp8 (via PR #56441 — NEVER nvfp4 on SM90!)
#   3) A/B --kv-cache-dtype fp8_e4m3 (only promote if zero quality/logprob regression)
```

---

## 3. Emergency Plan C Feasibility Audit: `2× Colab A100 40GB` (`PP=2` over Tailscale/SSH)

### Verdict: **HARD NO-GO for `>300 tok/s` (Do NOT Deploy as Automatic Fallback)**

Four independent code-level, architectural, and economic blockers make `2× A100 40GB PP=2` non-viable for our mission:

1. **Hard Code Blocker — SGLang Forbids `DFLASH` with `PP=2`:** Verified directly in `sglang/srt/arg_groups/speculative_hook.py` (`_handle_dflash`):
   ```python
   if cfg.pp_size != 1 and cfg.disaggregation_mode != "prefill":
       raise ValueError(
           "DFLASH pipeline parallelism requires PD prefill; decode and "
           "non-disaggregated serving require pp_size == 1."
       )
   ```
   *(Architecturally, DFlash2 taps layers `[19, 23, 27, 31, 35]` across both PP ranks.)*
2. **Hard Code Blocker — SGLang SM80 Crashes + vLLM PP Spec-Decode Unmerged:**
   - SGLang still has **4 open/unmerged A100 SM80 crash PRs** (`#57721` block-FP8 MoE, `#48759` FP8 PLE gather, `#56286` QSA CuTe MLIR crash, `#55622` FP8 KV pool).
   - In **vLLM**, `vllm-project/vllm#66787` (`[Model] Capture Qwen4Exp auxiliary states for PP speculative decoding`) was **CLOSED UNMERGED**, leaving Qwen4 `PP=2` + MTP-3 unsupported/fragile!
3. **Network Physics Caps `b=1` Far Below 300 tok/s:**
   - Separate Colab VMs have **no shared VPC/internal private routing or InfiniBand/RDMA**. Traffic must traverse **Tailscale WireGuard** (`~1–5 ms` RTT best-case same-GCP-region UDP; `15–40 ms` over DERP relay; `100–300+ ms` if bounced via Mac SSH).
   - Every `PP=2` decode step incurs 2 sequential network hops + TCP/Gloo/NCCL sync overhead (`+2–8 ms` best case, `+20–50 ms` on DERP) on top of Marlin W8A16 compute across 2× A100 40GB (`1,555 GB/s`, `~7–9 ms` no-spec).
   - **Brutally honest realistic `b=1` throughput:** **`~60–110 tok/s` (no spec, vLLM PP=2)** — **3–5× below the `300 tok/s` mandate** (and collapses to `~15–30 tok/s` if Tailscale falls back to DERP!).
4. **Worse Cost & Reliability Than H100:**
   - Burns **`2 × 9.59 = 19.18 CU/hr`** (`460 CU/24h`) — **MORE expensive per hour than a single H100 80GB (`~18.05 CU/hr`)** while delivering **~6–8× lower throughput**, **~7–10× worse CU/1M tokens**, and **2× preemption risk** (either Colab VM dropping kills the cluster).

### Contingency Recommendation
- **Keep polling `G4 (96GB) -> H100 (80GB)` cleanly at `0.00 CU/hr`** until a single 80GB/96GB slot opens (off-peak US hours). Either `G4` or `H100` will trivially smash **`>300 tok/s` (`400–750+ tok/s`)** on `Qwen4-35B-A3B-FP8` with **100% on-GPU PLE + DFlash2**!
- Only consider `2× A100 40GB PP=2` if the user explicitly waives `>300 tok/s` and solely wants a low-speed functional demo.
