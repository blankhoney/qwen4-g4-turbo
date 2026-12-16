# Qwen4-35B-A3B Extreme Optimization Blueprint — Google Colab G4 (RTX PRO 6000 Blackwell 96GB, SM120)

> **Date:** 2026-12-15 | **Author:** `model-scout` | **Peer-Reviewed By:** OpenAI Codex `gpt-6.3-astra` (`reasoning_effort=xhigh`, session `01a27b03-ad21-7d93-9ede-907bd88d650a`)
> **Target Hardware:** Google Colab `G4` — 1× NVIDIA RTX PRO 6000 Blackwell Server Edition (`96 GB GDDR7`, `SM120`, `188 SMs`, **`1,597 GB/s`** spec bandwidth [Workstation is 1,792 GB/s — measure live DRAM BW first!], `48 warps/SM`, `64K regs/SM`, **`99 KiB` max opt-in SMEM/block**).
> **Strict Constraints:** Target model weights **`>= FP8/Q8` ONLY** (never `< FP8/Q8`); **uncensored / abliterated `Qwen4-35B-A3B` ONLY**; **zero quality or uncensored degradation**; **`>300 tok/s` single-stream (`b=1`) minimum** -> push to **450–600+ tok/s `b=1`** + maximum batched throughput (`b=4/8/16/32`), minimum TTFT/ITL, minimum VRAM footprint.

---

## 1. Verified Model Selection, Cryptographic MTP Proof & DFlash2 Checkpoints

### 1.1 Cryptographic MTP Verification (4 KB HTTP Range SHA-256 of `mtp.fc_hidden.weight` — Zero Weight Downloads)

Official `Qwen/Qwen4-35B-A3B` & `Qwen/Qwen4-35B-A3B-FP8` shipped an **updated MTP module on 2026-12-07/08** (`+21.9%` MTP-3 decode speed, `2.8×` Pos-2 acceptance, main weights untouched). Cryptographic fingerprinting confirms **ALL FIVE top uncensored candidates already include the official Dec 7/8 fast MTP weights** — no manual MTP transplant is required:

| Repository | Precision | Repo Disk (`ST`) | `mtp.*` Tensors | `mtp.fc_hidden.weight` 4KB SHA-256 | Fast 12-08 MTP? |
|---|---|---:|---:|---|---|
| `Qwen/Qwen4-35B-A3B-FP8@96ea0a8503` *(Official New)* | Block-128 FP8 | `60.17 GB` (`56.03 GiB`) | 1,565 | `c123d17031de55bf` | **YES (Reference)** |
| `Qwen/Qwen4-35B-A3B-FP8@4d35041fcd` *(Official Old)* | Block-128 FP8 | `60.17 GB` (`56.03 GiB`) | 1,565 | `0ab95bc625906330` | NO (12-04) |
| **`slugger2333/Qwen4-35B-A3B-FP8-Abliterated`** | **Block-128 FP8** | **`60.20 GB` (`56.03 GiB`)** | **1,565** | **`c123d17031de55bf`** | **YES (Exact Match)** |
| `jeonghyeon00/Qwen4-35B-A3B-Uncensored-FP8-MTP-Updated` | Block-128 FP8 | `60.20 GB` (`56.03 GiB`) | 1,565 | `c123d17031de55bf` | **YES (Exact Match)** |
| `nokeepai/Qwen4-35B-A3B-Unbound-FP8` *(v1.4)* | Block-128 FP8 | `60.18 GB` (`56.03 GiB`) | 1,565 | `c123d17031de55bf` | **YES (Exact Match)** |
| `Qwen/Qwen4-35B-A3B@c93e56b887` *(Official BF16 New)* | BF16 | `113.65 GB` (`105.84 GiB`) | 31 | `c123d17031de55bf` | **YES (Reference)** |
| **`OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3`** | **BF16** | **`113.68 GB` (`105.84 GiB`)** | **31** | **`c123d17031de55bf`** | **YES (Exact Match)** |
| `OBLITERATUS/Qwen4-35B-A3B-OBLITERATED` *(exclude `gguf/*`!)* | BF16 | `113.65 GB` (`208.26 GB` w/ GGUFs) | 31 | `c123d17031de55bf` | **YES (Exact Match)** |

### 1.2 Target Checkpoint Recommendation
1. **Primary Extreme-Speed Target (`--precision fp8`, default):** **`slugger2333/Qwen4-35B-A3B-FP8-Abliterated`** (`v2`, Apache-2.0, ungated, 33 shards, `56.03 GiB` total)
   - **Why #1 for DFlash2 & MTP:** All **10,240 FP8 routed experts**, the **20.48B FP8 PLE N-gram table**, **Vision Tower**, **Dec-08 fast MTP**, and `L0–L9` are **100% bit-identical** to official `Qwen/Qwen4-35B-A3B-FP8` (zero FP8 expert requantization drift!). Only 6 shards (BF16 dense/router `L10–L39`) changed.
   - **Best Dual-Mode Compliance + Highest Draft Alignment:** `0.0%` refusal on EN (`0/32` off, `0/32` `<think>`) and ZH (`0/8` off, `0/8` `<think>`), with benign KL `0.0698` (off) / **`0.0006`** (`<think>`) and **`95.57%` 48-token top-1 agreement** vs stock — maximizing acceptance length with DFlash2 drafters trained on stock `Qwen4-35B-A3B`.
   - **100% GPU-Resident Fit on G4 96GB:** `30.01 GiB` FP8 MoE + `19.07 GiB` FP8 PLE + `3.33 GiB` BF16 core/attn/shared + `1.89 GiB` BF16 embed/lm_head + `0.85 GiB` MTP + `0.83 GiB` Vision = **`56.03 GiB` TOTAL**, leaving **`~38–39 GiB` pure VRAM** for KV cache, DFlash2 (`0.50–0.74 GiB`), and CUDA graphs with **ZERO PCIe PLE offload**!
   - *(Runner-up FP8: `jeonghyeon00/Qwen4-35B-A3B-Uncensored-FP8-MTP-Updated` [OpenUncensored + Dec-08 MTP, proven 236 tok/s on Ampere].)*
2. **Optional Full-Precision Target (`--precision bf16`, "完全体"):** **`OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3`** (Apache-2.0, `113.68 GB`, 33 clean shards, Dec-08 fast MTP, 0 routed experts modified, KL `0.046–0.058`, `0/47` think refusals).
   - **Fit on G4 96GB:** `67.69 GiB` GPU-resident with `38.15 GiB` BF16 PLE offloaded to Colab Host RAM (requires `>=50 GB` host RAM; leaves `~28 GiB` VRAM for KV + CUDA graphs).

### 1.3 Verified DFlash2 Speculative Drafter Checkpoints (100% Lossless Block Verification)

DFlash2 is a 5-layer parallel block-diffusion drafter (`DFlash2DraftModel`, `block_size=8` = 1 anchor + 7 parallel proposals, `sliding_window=2048`, `target_layer_ids=[19,23,27,31,35]`, borrows target `embed_tokens` + `lm_head`). **Decoding is mathematically lossless:** greedy matches target bit-for-bit, and stochastic sampling preserves the exact abliterated target distribution via exact block rejection sampling.

| Drafter Repo | Precision & Size | Notes & Benchmark Evidence |
|---|---|---|
| **`RadixArk/Qwen4-35B-A3B-Dflash2`** *(Baseline / Official)* | BF16 (`790 MB / 0.74 GiB`, 395M params, 1 shard) | Official Day-0 SGLang drafter (`AL` pooled 2,430 calls: **`4.354` @ T=1.0**, **`4.664` greedy**; GSM8K `5.80`, MATH-500 `5.39`, HumanEval `4.93`, MT-Bench `3.01`). |
| **`yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8`** *(Recommended Fast Drafter)* | Per-channel FP8 E4M3 (`534 MB / 0.50 GiB`, `-32.5%` VRAM, cos sim `0.99966`) | Keeps `attention_conv`, `mlp_conv`, `candidate_selector`, and norms in BF16. Measured on **single RTX 4090 48GB (1,008 GB/s)** with `Qwen4-35B-A3B-FP8`: **Math `489.3 tok/s`**, **CN+Code `409.0 tok/s`**, **EN `205.8 tok/s`**, **High-Spec `601.0 tok/s` (`b=1`)**, **`930–3,714 tok/s` (`b=10`)**, prefill **`23.3K–25.2K tok/s`**! |
| **`incoai/Qwen4-35B-A3B-DFlash2`** *(Long-Context Candidate)* | BF16 (`790 MB`, fine-tuned from RadixArk on long-context data) | Test against `RadixArk` and `yhfgyyf-FP8` on 8K/32K/64K prompts to check long-context AL retention! |

> **Lossless Qualification of Draft Quantization:** Quantizing the *draft* model (`Dflash2-FP8`) or the *draft-only* `lm_head` projection (`--speculative-dflash-lm-head-dtype fp8|nvfp4` via PR `#56441`) does **NOT** violate the user's `>= FP8/Q8` target-weight or zero-degradation rules — target weights and the target BF16 `lm_head` used for verification remain 100% untouched, so the accepted output distribution is mathematically identical! (Keep only if net committed tok/s increases after accounting for any AL shift.)

---

## 2. Bandwidth Roofline & Why Speculation + MoE Verify Kernels Are Physically Mandatory

> **Critical Hardware Catch (from Codex Astra 6.3 xhigh review):** NVIDIA RTX PRO 6000 **Server Edition** (Google Cloud `G4`) specifies **`1,597 GB/s`** GDDR7 bandwidth (whereas Workstation Edition is `1,792 GB/s`). Step 0 on the live G4 VM MUST run a `torch` / CUDA STREAM bandwidth microbenchmark to confirm exact sustained GB/s!

### 2.1 Exact Weight-Traffic Roofline for `Qwen4-35B-A3B-FP8` on `G4` (`1,597 GB/s`)
- Active per-token GPU traffic at `M=1` (no speculation): `3.57 GB` (BF16 dense/GDN/QSA/shared) + `1.02 GB` (BF16 `lm_head`) + `1.01 GB` (8/256 FP8 experts) = **`5.60 GB/step`** -> **Absolute physical non-speculative ceiling = `1,597 / 5.60 = 285 tok/s`** (even at 100% bandwidth, zero KV/state/overhead!).
- **Conclusion:** Breaking **`>300 tok/s` `b=1`** is **physically impossible without speculative decoding**!
- **Speculative Verify Expert-Union Scaling (`U(M) = 256 × [1 - (248/256)^M]` under uniform top-8 routing):**

| Verify Width `M` | Expected Unique Experts / Layer | Avg Rows / Active Expert | Expert Traffic (`FP8`) | Total Target Weight Traffic | Ideal Target Step (`@1,597 GB/s`) |
|---:|---:|---:|---:|---:|---:|
| `1` (no spec) | `8.0` | `1.00` | `1.01 GB` | `5.60 GB` | `3.50 ms` |
| `4` (MTP-3) | `30.5` | `1.05` | `3.84 GB` | `8.43 GB` | `5.28 ms` |
| `8` (DFlash2) | **`57.4`** | **`1.11`** | **`7.23 GB`** | **`11.82 GB`** | **`7.40 ms`** |
| `32` (`b=4×8` or `b=8×4`) | `163.3` | `1.57` | `20.55 GB` | `25.14 GB` | `15.74 ms` |
| `64` (`b=8×8`) | `222.4` | `2.30` | `27.99 GB` | `32.58 GB` | `20.40 ms` |
| `128` (`b=16×8`) | `251.6` | `4.07` | `31.66 GB` | `36.25 GB` | `22.70 ms` |

- **DFlash2 (`M=8`) Cycle Budget:** `11.82 GB` target + `0.53 GB` (`Dflash2-FP8`) + `~0.29 GB` (NVFP4 draft `lm_head`) = **`12.64 GB/cycle`** (`7.91 ms` ideal; `~9.9 ms` at 80% BW).
  - Target step budget for **`300 tok/s`**: `<= 13.0 ms` @ `AL=3.9`, `<= 19.3 ms` @ `AL=5.8`.
  - Target step budget for **`450 tok/s`**: `<= 8.7 ms` @ `AL=3.9`, `<= 12.9 ms` @ `AL=5.8`.
  - Target step budget for **`600 tok/s`**: `<= 6.5 ms` @ `AL=3.9`, `<= 9.7 ms` @ `AL=5.8`.
  - **Predicted achievable window (at 80% BW, `AL=3.9–5.8`):** **`394–586 tok/s`** (even higher when real inter-token routing correlation reduces `U(8)` below `57.4` — **instrument real per-layer `U(M)` in Phase 1!**).

---

## 3. Engine Showdown & Exact SM120 Setup: SGLang vs vLLM (Dec 15, 2026)

### 3.1 Why **SGLang (`qwen4` branch / `main` + PR `#58344`)** Is the Primary Extreme-Speed Engine on G4 SM120
1. **Native Day-0 DFlash2 Support + 12 Dedicated SM120 Single-Request Kernels (`PR #58344` / `qwen4` branch `0fb274ffb3`):**
   - **CRITICAL BRANCH CATCH:** The 12 SM120 `bs=1` Qwen4 kernels were merged on `sgl-project/sglang`'s `qwen4` branch (`0fb274ffb3`, 2026-12-14) and are currently being ported to `main` in **open PR `#58344`**! Plain `sglang` `main` (and PyPI `sglang==1.0.0` from Dec 1, which predates Qwen4!) **lacks ALL 12 kernels**:
     - `#55370`: GDN target verify 8-col value tiles on SM120
     - `#55371`: Direct FP4/BF16 KV pool QSA decode & verify on SM120
     - `#55377`: SM120 sparse GQA prefill for QSA
     - `#55372`: PDL BF16 GEMV for SM120 low-M projections (router stays GEMM)
     - `#55374`: `--speculative-token-map` restricting DFlash2 draft candidates
     - `#55375` + `#55378`: SM120 gated Hyper-Connection (HC) mix (`1–16` rows) + fused HC layer boundary (combine folded into next stage's mix)
     - `#55376`: SM120 indexed BF16 routed MoE (`1–16` tokens)
     - `#58047`: SM120 MTP private NVFP4 draft `lm_head` (target verifies with untouched BF16 head)
     - `#56761` / `#56785`: DFlash2 hot-head updates + lazy Marlin workspace allocation
2. **Additional High-Leverage Open SGLang PRs to Cherry-Pick & Test in Phase 2/3:**
   - **`PR #56441`** (`[Perf] dflash: Add online NVFP4 Marlin and FP8 draft lm_head quantization`): Adds `--speculative-dflash-lm-head-dtype {fp8,nvfp4}` (cuts DFlash2's 1.02 GB BF16 draft `lm_head` traffic by `3.56×` / `~0.46 ms/step` losslessly while keeping exact BF16 target verification!).
   - **`PR #55227`** (`[Perf] hyperconnection: Extend SM100 decode combine/norm fusion and hc_mix_splitk to hidden_size=2048, shared norm, and M<=32`): Eliminates unfused HC combine + RMSNorm HBM round-trips across all 82 HC sites/step (11.2% of decode GPU time at `c=1`, 21.2% at `c=8`!). Adapt SM100 guard to enable on SM120!
   - **Merged Today `PR #55684`** (`[Feat] kv-cache: Add the fp4_e4m3_block16 KV cache for Qwen4 QSA`): Halves KV memory matching Qwen4 QAT training.
3. **Colab Environment Alignment Advantage:** `sglang/qwen4`'s `python/pyproject.toml` pins **`torch==2.14.1`** + `cuda-python>=13.0` + `flashinfer_python[cu13]==0.7.4` + `sglang-kernel==0.4.11` + `nvidia-cutlass-dsl[cu13]==4.8.0` + `quack-kernels==0.6.5` + `tilelang==0.1.12` + `tiktoken` — matching Colab's preinstalled **`torch 2.14.1+cu130` & Python 3.13**!

### 3.2 vLLM Nightly (`0.36.0rc1.dev52+`) as Secondary Control / High-Concurrency Benchmark
- **Wheel Trap Caught:** `https://wheels.vllm.ai/nightly/cu130/vllm/` is **stale (`0.34.0`, NO Qwen4!)**. Must use `https://wheels.vllm.ai/nightly` (`vllm-0.36.0rc1.dev52+gb9c425d4a-cp311-abi3`, cu132, requires checking G4 VM driver compatibility — R595+ for CUDA 13.2 vs R580 for CUDA 13.0!).
- **100% GPU-Resident PLE in vLLM:** `--engram-config '{"cpu_offload":false}'` (verified directly in `vllm/config/engram.py`).
- **vLLM Launch Command (MTP-3 control on G4 96GB):**
  ```bash
  export VLLM_USE_RUST_FRONTEND=1
  vllm serve slugger2333/Qwen4-35B-A3B-FP8-Abliterated \
    --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 \
    --max-model-len auto --engram-config '{"cpu_offload":false}' \
    --kv-cache-dtype auto --attention-config.indexer_kv_dtype fp8 \
    --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"nvfp4"}'
  ```
  *(Note: Re-check on VM whether vLLM nightly `0.36.0rc1.dev52+` has wired DFlash2 for `Qwen4MoeForConditionalGeneration`; upstream docs mention DFlash2 generally, but SGLang is the Day-0 proven DFlash2 engine for Qwen4.)*

### 3.3 Exact SGLang SM120 Install & Golden Launch Commands (Colab G4, No Docker)
**Install (isolated `uv venv` reusing/matching CUDA 13.x `torch==2.14.1`):**
```bash
uv venv /opt/sglang-venv --python 3.12   # or 3.13 if wheels match; verify sglang-kernel wheel tag first!
source /opt/sglang-venv/bin/activate
git clone --depth 50 --branch qwen4 https://github.com/sgl-project/sglang.git /opt/sglang
# OR clone main + cherry-pick PR #58344 (and optionally #56441, #55227):
# git fetch origin pull/58344/head:pr-58344 && git checkout pr-58344
uv pip install -e "/opt/sglang/python[all]" --extra-index-url https://download.pytorch.org/whl/cu130
uv pip install -U "transformers>=5.26.0" tiktoken hf_transfer
```

**Golden SGLang Launch — FP8 + 100% GPU PLE + DFlash2 (`>300–550+ tok/s` target):**
```bash
HF_HUB_ENABLE_HF_TRANSFER=1 python -m sglang.launch_server \
  --model-path slugger2333/Qwen4-35B-A3B-FP8-Abliterated \
  --trust-remote-code \
  --host 127.0.0.1 --port 8000 \
  --tp-size 1 \
  --no-ple-offload-embedding \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 8192 \
  --linear-attn-prefill-backend flashinfer \
  --linear-attn-decode-backend flashinfer \
  --linear-attn-verify-backend triton \
  --mamba-ssm-dtype bfloat16 \
  --qsa-indexer-dtype fp8_e4m3 \
  --kv-cache-dtype bfloat16 \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8 \
  --speculative-dflash-block-size 8 \
  --speculative-draft-kv-cache-dtype bf16 \
  --speculative-use-block-verification \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4
```

**CRITICAL SGLANG SM120 FLAG GUARDS (Prevent Instant Crashes / Silent VRAM Leaks!):**
1. **`--no-ple-offload-embedding`**: Mandatory for FP8 on 96GB G4 — keeps all 19.07 GiB FP8 PLE in VRAM (zero PCIe latency!). Omit for BF16 (`105.84 GiB` total won't fit VRAM; use default CPU RAM offload for BF16).
2. **`--speculative-draft-kv-cache-dtype bf16`**: **Mandatory with DFlash2** — prevents CUDA graph capture crash when target uses compressed KV cache; draft KV is only `5 KB/tok` (~5 MB/req at 2K sliding window!).
3. **`--linear-attn-verify-backend triton`** *(Issue `#57333` catch!)*: **Mandatory on SM120!** FlashInfer lacks a GDN target-verify kernel on SM120; if omitted, SGLang silently substitutes Triton anyway **while disabling the lossless `(u, k, g)` tuple ring**, wasting **1.99–15 GiB VRAM** on full intermediate SSM snapshots!
4. **`--kv-cache-dtype` Losslessness Gate:** Start with **`bfloat16`** (exact reference) -> benchmark **`fp8_e4m3`** and Qwen4's native QAT **`fp4_e4m3_block16`** (`#55684`) in isolated A/B runs; promote compressed KV ONLY if quality/logprob/perplexity gates show zero regression!
5. **MTP-3 / MTP-4 Fallback Launch:** Replace `--speculative-*` flags with `--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4` (and sweep `steps=3/4/5`).

---

## 4. Custom SM120 Kernel & Evolutionary Autotuning Playbook

### 4.1 Top 5 Profiled Hotspots on `qwen4_moe` (SM120, 188 SMs, 99 KiB SMEM/block, 1,597 GB/s GDDR7)

| Priority | Hotspot & Why It Dominates on SM120 | Concrete Custom Kernel / Evolutionary Search Target |
|---|---|---|
| **P0** | **Block-128×128 FP8 Routed MoE at Verify Width `M=8` (`~57.4` unique experts, ONLY `1.11` rows/expert!)** — `#58344` only added `#55376` (BF16 MoE) & `#55373` (NVFP4 Marlin), NOT specialized tiny-M **FP8 block-128×128** MoE! Standard grouped MMA pads `M=1..2` to 16/64, wasting bandwidth & occupancy across 188 SMs! | **1) Evolutionary Triton/CuTe FP8 MoE Config Search** for `E=256, N=512, topk=8` across `M ∈ {1,4,8,16,32,64,128}` on SM120 (sweep `BLOCK_M ∈ {16,32}`, `BLOCK_N ∈ {32,64,128}`, `BLOCK_K ∈ {64,128}`, `warps ∈ {2,4,8}`, `stages ∈ {1,2,3}`, strict penalty if SMEM > 99 KiB or reg spills > 0!).<br>**2) Custom CUDA/CuTe FP8 Indexed GEMV (`M <= 8`)**: Group duplicate expert IDs across verify tokens, vectorized 128-bit FP8 loads, inline `128×128` FP32 scale multiply, fused `gate_proj`+`up_proj`+SiLU! |
| **P0** | **FP8 Routed MoE at Batched `M=32..256` (`b=4..32`)** — Mix of singleton experts (1–2 rows) and hot experts (8–32 rows). | **Hybrid Persistent Grouped GEMM/GEMV Dispatcher**: Device-side expert histogram routing singleton experts to GEMV CTAs and populated experts (`>= K` rows, evolutionary crossover `K ∈ {2,4,8,16}`) to SM120 FP8 MMA CTAs; deterministic scatter reduction. Compare FlashInfer CUTLASS vs DeepGEMM vs Triton vs custom! |
| **P0** | **Adaptive Verification Width & Draft Overhead (`M=8` vs `M=4/6` & 1.02 GB BF16 `lm_head`)** — At low-accept prose (`AL ~2.5–3.0`), paying `57.4` experts at `M=8` wastes bandwidth vs `M=4` (`30.5` experts); at `b >= 8`, heavy compact verify regresses throughput. | **1) Capture static CUDA graphs at widths `M ∈ {1,2,4,6,8}`** + lightweight zero-sync adaptive width / `W=1` bypass at high concurrency (`b >= 8`, inspired by `yhfgyyf v2.7` +12–22% win).<br>**2) Port PR `#56441`** (`--speculative-dflash-lm-head-dtype fp8|nvfp4`) + test **confidence-pruned tree verify inside the exact same `W=8` CUDA graph slot** & **zero-sync GPU suffix hybrid drafter** (`~8 μs`, `3 MB` VRAM, huge code/JSON/edit boost, `KL=0.0`!). |
| **P1** | **4-Branch Hyper-Connections (`hc_count=4, H=2048, lowrank=256`, 82 sites/step = 11–21% of GPU decode time!)** — Unfused `hc_combine` + `RMSNorm` + `hc_mix` causes 2+ extra HBM round-trips per site. | **Extend `#55375`/`#55378` + port `#55227` to SM120** (`hidden_size=2048`, shared RMSNorm, `M <= 32`): fuse 4-branch combine + RMSNorm + low-rank mix projection into a single persistent SM120 Triton/CUDA kernel! |
| **P1** | **30× Gated DeltaNet (GDN) Verify/Prefill + 10× QSA Sparse Attention** — Stock FlashInfer prefill launches only `Hv=32` CTAs (leaving 83% of 188 SMs idle!); QSA verify re-reads overlapping K/V pages across 8 verify tokens. | **1) GDN Prefill:** Port factorized SM120 Triton GDN prefill (`vLLM #74553` concept, sharing `K K^T`/`Q K^T` Gram matrices across GQA value heads, sweeping chunks `32/64/128` & V-tiles `8/16/32`) for huge TTFT wins.<br>**2) QSA Verify:** Share indexer K loads across verify rows, deterministic top-k tie-break, deduplicate overlapping page loads across the 8 verify tokens while preserving per-row causal masks. |
| **P2** | **100% On-GPU FP8 PLE Gather (`20.48 GB` table in VRAM)** — Separate rolling n-gram hash, gather, FP8 dequant scale, and layer-2 injection kernels. | Fuse rolling n-gram hash + vectorized 128-bit FP8 gather + scale + projection add. **⚠️ TRAP:** Table is `20.48 GB > 2^31` bytes — **MUST use 64-bit (`int64`) byte offsets** to prevent silent 32-bit pointer overflow! Prefetch asynchronously ahead of layer 2. |

### 4.2 Hidden Correctness & CUDA-Graph Traps (Mandatory Guardrails from Codex Review)
1. **DFlash2 Exact Stochastic Rejection Sampling:** Must use the full predecessor-conditioned selector distribution (after draft quantization / `--speculative-token-map` truncation) with properly normalized positive-residual resampling — never unary draft probabilities.
2. **Rollback Everything on Speculative Rejection:** GDN recurrent + Conv1D states, QSA compression buffers, indexer cache, PLE history, DFlash2 hidden-state taps `[19,23,27,31,35]`, and positional counters must roll back cleanly to the accepted prefix. Test **every rejection position `0..7`**!
3. **CUDA Graph Memory & Padding Traps:** Preallocate fixed addresses for device-side lengths, routing scratch, and per-request RNG. During testing, **poison padded & rejected slots with `NaN`/sentinel values** to prove activation scales and reductions NEVER leak future/padded rows into accepted outputs!
4. **SM120 Occupancy Ceiling:** SM120 has **only `99 KiB` max shared memory per block** (`48 warps/SM`, `64K registers/SM`). Any Triton/CuTe config requesting `>99 KiB` SMEM (common in SM90/SM100 defaults!) will crash or spill.

---

## 5. Phased Overnight Execution & Promotion Roadmap

| Phase | Target Window | Experiments & Deliverables | Mandatory Gate |
|---|---:|---|---|
| **Phase 0** | Before G4 / `0–30 min` | Build `bench_suite.py` (cache-busted `256/2K/8K/32K`, `b=1/4/8/16/32`, TTFT, ITL p50/p95/p99, VRAM) + `quality_eval.py` (EN/ZH/Code/Math/Tool/Think/Refusal + logprob diff). On live G4: record `nvidia-smi` clocks/power/driver, run **live GDDR7 STREAM bandwidth test** (`1,597` vs `1,792 GB/s`), capture **eager BF16-KV reference** on `slugger2333/Qwen4-35B-A3B-FP8-Abliterated`. | Reference logprobs, greedy outputs, & `0%` EN/ZH refusal baselines locked. |
| **Phase 1** | `30–90 min` | **Engine Baseline & SM120 Stack:** SGLang `qwen4` branch (or `main` + `#58344`) one lever at a time: `--no-ple-offload-embedding` -> CUDA graphs -> `--linear-attn-verify-backend triton` (`#57333`) -> `#55227` HC fusion. Instrument actual per-layer unique experts `U(1), U(4), U(8)`. Run vLLM nightly MTP-3 control for comparison. | Zero greedy divergence vs eager BF16-KV reference; log Iter 0–2 in `experiment_log.json`. |
| **Phase 2** | `90–150 min` | **Smash `>300 tok/s` `b=1`:** Enable DFlash2 (`RadixArk` BF16 -> `yhfgyyf` FP8 -> `incoai` long-ctx) + `--speculative-draft-kv-cache-dtype bf16` + `--speculative-use-block-verification` -> port `#56441` (FP8/NVFP4 draft `lm_head`) -> sweep verify widths `M ∈ {4,6,8}` -> A/B test `bf16` vs `fp8_e4m3` vs `fp4_e4m3_block16` target KV cache. | **Freeze first passing `>300 tok/s` `b=1` checkpoint** (95% CI lower bound `>300 tok/s` over 10×512-tok reps, 0% quality/refusal drop). |
| **Phase 3** | `150–300 min` | **Profile + Custom SM120 Kernels + Evolutionary Loop (5+ measured iterations):** Capture `nsys` critical path + `ncu` DRAM bytes/L2/spills/occupancy on frozen Phase 2 winner. Evolve top 2 bottlenecks (start with **P0 FP8 block-128×128 MoE `M=8` & `M=32..128`**, then **P0 adaptive verify/suffix/tree**, **P1 HC/GDN/QSA**): 24 configs/gen, keep top 6, mutate; review every custom kernel with **Codex Astra 6.3 xhigh**! Sync all code/configs to Mac after every winning iteration. | Strictly revert any regression, OOM, or quality/rollback failure. Push toward **450–600+ tok/s `b=1`** & max batched tok/s. |
| **Phase 4** | `300–420 min` | **Full Workload Matrix & Optional BF16 Mode:** Sweep `b=1/4/8/16/32 × ctx 2K/8K/32K/128K` (spec off vs MTP vs DFlash2 + `W=1` high-batch bypass); tune chunked prefill for TTFT; optionally smoke-test `--precision bf16` (`OS-Software/Heretic-v3`) so `deploy.sh` supports both! | Full matrix logged; sustained thermal + rollback fuzz + SSH tunnel (`127.0.0.1:8000/v1`) verified. |
| **Phase 5** | `420–480 min` | Freeze exact pinned stack, `kernels/`, `configs/`, `patches/`, and write `OPTIMIZATION_REPORT.md` -> hand off to `@colab-infra` & `@verifier`. | Ready for clean-room `stop.sh -> deploy.sh -> stop.sh` verification. |
