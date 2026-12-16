# Leave-One-Out Ablation Plan & Pre-Freeze Zero-Bloat Audit Matrix

> **Owner:** `evo-architect` (in collaboration with `@kernel-opt` and `@verifier`)
> **Target:** Guarantee that **100%** of surviving files, patches, kernels, and CLI/env flags in the final frozen package (`qwen4-g4-turbo/`) have proven, measured contributions — with **zero** dead residue, superseded V1/V2 code, duplicate patches, or no-op flags!

---

## 1. Incremental & Leave-One-Out Ablation Matrix (for Final Pre-Freeze Verification)

### Part A — Pure Off-the-Shelf Upstream Reference vs Our Stacked Peak
Every number below comes directly from `benchmarks/results/iter*.json` on live G4 (`1,459 GB/s` STREAM BW):

| Step | Configuration Layer | Provenance | Realistic `b=1` Mean (Peak) | `b=32` / `b=64` (Synth) | `p95 cITL` | VRAM (GiB) | Quality |
|---:|---|---|---:|---:|---:|---:|---|
| 0 | Eager BF16-KV, no spec (`iter0`) | `[Upstream: SGLang main + #58344]` | `25.5` (short) | `172` (`b=8`) | `39.71 ms` | `83.98` | `PASS (Ref)` |
| 1 | + CUDA Graphs (`iter1`) | `[Upstream: SGLang main + #58344]` | `186.3` (short) | `1,546` / `-` | `5.40 ms` | `88.99` | `ref` |
| 2 | + MTP-3 NEXTN control (`iter2`) | `[Upstream: SGLang main + Dec-08 MTP]` | `308.2` (short) | `1,975` / `-` | `8.72 ms` | `89.77` | `PASS` |
| 3 | + DFlash2 RadixArk BF16 (`iter3c`) | `[Upstream/OSS: RadixArk DFlash2]` | `393.1 (522.1)` | `1,715` / `-` | `11.13 ms` | `92.76` | `PASS` |
| 4 | + QAT FP4 KV `#55684` (`iter5`) | `[Upstream/PR: SGLang #55684/#55371]` | `406.4 (540.8)` | `2,053` / `-` | `11.00 ms` | `87.73` | `PASS` |
| 5 | + PR `#56441` NVFP4 Draft Head (`iter7`) | `[Upstream/PR: SGLang #56441]` | `415.4 (555.3)` | `1,935` / `-` | `10.58 ms` | `90.20` | `PASS` |
| 6 | **+ Custom SM120 FP8 MoE V3** (`iter8`) | **`[Original]`** | **`435.6 (585.8)`** | `1,996` / `-` | `10.17 ms` | `88.00` | `PASS` |
| 7 | **+ Evolved SM120 Triton MoE JSON** (`iter9`) | **`[Original]`** | `436.8 (586.0)` | **`2,066`** / `-` | `10.13 ms` | `89.98` | `PASS` |
| 8 | + SM120 FA4 CuTeDSL + Draft KV Ring + Mamba (`iter12c`) | `[Upstream + Original Pareto Tuning]` | `467.2 (647.1)` | `2,050` / `2,723*` | `9.28 ms` | `76.06` | `PASS` |
| 9 | **+ Custom SM120 FP8 W8A16 Dense + lm_head + Draft** (`iter16b`) | **`[Original + OSS-Inspired]`** | **`551.2 (796.6)`** | `2,098` / `-` | `7.75 ms` | `75.97` | `PASS` |
| 10 | **+ PCIe Gen5 Host-RAM PLE Streaming** (`iter17`) | **`[Paper-Inspired: DeepSeek Engram/SlackTier]`** | **`554.8 (799.7)`** | `2,014` / **`2,723`** | `7.71 ms` | **`68.29`** | `PASS` |
| 11 | **+ FA4 Host-Free Draft Glue + 8 Built-in DFlash Opts** (`iter18`) | **`[Original (15L) + Built-in Flags]`** | **`564.2 (814.0)`** | **`2,089` / `2,722`** *(3,988 real!)* | **`7.49 ms`** | **`68.35`** | `PASS` |
| 12 | **+ Post-FP8 `block_size=10` Solo Profile** (`iter20`) | **`[Original: GOES Island B]`** | **`574.5 (844.3)`** | `1,914` / `-` | `8.42 ms` | `69.19` | `PASS` |
| 13 | **+ Custom SM120 FP8 W8A16 HC Boundary** (`iter21`) | **`[Original + Paper-Inspired: DeepSeek mHC]`** | **`578.4 (802.1)`** | **`2,050` / `2,731`** *(~4,000 real!)* | **`7.39 ms`** | **`68.35`** | **`PASS` (`KL=0.0147`)** |

### Part B — Fast Leave-One-Out Verification Toggles (Run on Final Frozen Stack Before Freeze)
To prove ZERO hidden no-op components in the final frozen stack, `@kernel-opt` runs these 6 fast (`~60s` each) leave-one-out toggles against the frozen peak:

| Toggle # | Component Under Test | Exact Leave-One-Out Command / Toggle | Keep Criterion |
|---:|---|---|---|
| **LOO-1** | Custom SM120 FP8 MoE V3 | `SGLANG_SM120_FP8_MOE_ENABLE=0` | Must drop `b=1` realistic mean by `>= 15 tok/s` |
| **LOO-2** | Custom SM120 FP8 W8A16 Dense/lm_head/Draft | `SGLANG_SM120_FP8_DENSE_ENABLE=0` | Must drop `b=1` realistic mean by `>= 70 tok/s` |
| **LOO-3** | Custom SM120 FP8 HC Boundary (`Cand 2`) | `SGLANG_SM120_HC_FP8_ENABLE=0` | Keep ONLY if `>= +10 tok/s` (or `>= -0.15ms` cITL) AND `quality_eval.py PASS` |
| **LOO-4** | FA4 Host-Free Glue + 8 Built-in DFlash Opts (`Cand 1`) | `SGLANG_FA4_DRAFT_METADATA_GLUE=0` + unset 8 `SGLANG_OPT_*` (and optionally test Tier 1 vs Tier 2 to drop any no-op env var!) | Keep ONLY env vars with measurable positive contribution (already `+9.35 tok/s` as a bundle!) |
| **LOO-5** | Evolved SM120 Triton MoE JSON Configs (`M>16`) | Temporarily hide custom JSONs -> run `b=32/64` | Keep ONLY if `b=32/64` drops when removed AND confirm SGLang logs loading the JSON! Otherwise PURGE! |
| **LOO-6** | Pure Off-the-Shelf Baseline Comparison | Disable ALL custom kernels & patches (`MOE=0, DENSE=0, HC=0, GLUE=0`, stock SGLang `main` + `#58344` + `#56441` + `fa4` ring + Gen5 PLE) | Quantifies exact net delta (`+X tok/s`, `+Y%`) contributed by our original custom stack over best pure upstream! |

---

## 2. File-by-File Zero-Bloat Purge Checklist (Before Freeze & Gate 2/3 Verification)

### Deployable Package Files (`kernels/`, `configs/`, `patches/`, `scripts/`)

| Path | Verdict | Reason / Action |
|---|---|---|
| `kernels/routed_fp8_block128_sm120.py` | **KEEP (TRIM V1/V2!)** | Active V3 wrapper (`+20.3 tok/s`, 99.3% BW). **Purge unused V1/V2 code paths (`_EXT_CU_SRC`, `run_sm120_policy`, `run_sm120_v2`, `_get_scratch`)** so only V3 survives! |
| `kernels/sm120_review/routed_fp8_block128_sm120.cuh`, `routed_fp8_block128_v3.cuh`, `compile_v3.cu` | **KEEP (ACTIVE)** | Required CUDA headers/entry for V3 MoE (`compile_v3.cu` includes both `.cuh` files). |
| `kernels/sm120_review/routed_fp8_block128_v2.cuh`, `compile.cu`, `compile_v2.cu`, `probes.cu`, `check_codegen.py`, `check_layout.py`, `gpu_check.py`, `bench_v3.py`, `verify.sh`, `verification.txt`, `verification_v3.txt`, `README.md` | **PURGE FROM DEPLOY** | Superseded V1/V2 & one-off bringup harnesses; delete superseded V1/V2 files completely before freeze! |
| `kernels/sm120_fp8_w8a16_linear.py` + `kernels/sm120_sprint2/sm120_pdl_fp8_w8a16_gemv.cuh` + `compile_fp8_gemv.cu` | **KEEP (ACTIVE)** | Core `+84 tok/s` Sprint 2 dense+lm_head+draft FP8 W8A16 engine! |
| `kernels/sm120_sprint2/hc_boundary_sm120.cuh`, `hc_mix_sm120.cuh`, `sm120_pdl_gemv.cuh` | **PURGE BEFORE FREEZE** | Read-only reference copies pulled from upstream SGLang PR `#58344` for local analysis — NOT executed at runtime! Delete before freeze! |
| `kernels/sm120_hc_boundary_fp8.py` + `hc_boundary_fp8_sm120.cuh` + `compile_hc_boundary_fp8.cu` | **KEEP (PROVEN +14.2 tok/s!)** | Iter 21 hit **`578.36` mean / `802.12` peak / `KL=0.01470` PASS**. Copy the two `.cu`/`.cuh` files into `kernels/sm120_hc_fp8/` so `deploy.sh` never needs `optimization/`! |
| `kernels/bench_fp8_moe_micro.py`, `kernels/evolve_moe_triton.py` | **ARCHIVE OR PURGE** | Offline tuning scripts; exclude from `deploy.sh` runtime upload (or keep only if clearly labeled dev-only). |
| `configs/E=256,N=512,...json` (`*_down.json`) | **ABLATE (LOO-5)** | Keep ONLY if LOO-5 proves SGLang dispatches them at `b=32/64` with measurable speedup; delete `configs/evolution_stats_fp8_w8a8_sglang.json` from runtime upload if unused. |
| `configs/patch_sglang_custom.py`, `configs/install_sglang_env.sh`, `configs/launch_profiles.json` | **KEEP & CLEAN** | Consolidate ALL surviving patches (MoE V3, FP8 dense, HC FP8 if kept, FA4 glue) cleanly; **remove rejected drafters (`yhfgyyf-FP8`, `incoai`) and obsolete iter0–5 profiles** from production `launch_profiles.json`! |
| `patches/pr56441_on_pr58344.patch` | **KEEP (ACTIVE)** | Applied PR `#56441` patch (`+9.0 tok/s`). |
| `patches/pr56441_dflash_lm_head.patch` | **PURGE (DUPLICATE)** | Superseded by `pr56441_on_pr58344.patch`! |
| `patches/pr55227_hc_fusion.patch` | **PURGE (UNUSED)** | SM100 gate-stream patch never applied (superseded by SM120 `hc_boundary` + our FP8 HC)! |
| `optimization/candidates/cand03_gpu_suffix_hybrid_and_batch_bypass/` | **PURGED (DONE)** | Measured & rejected in Iter 19 (`-11 tok/s` fresh single-turn); dead `.cu`/patcher files deleted cleanly from `optimization/` while preserving full negative-transfer evidence in `DECISION_ARCHIVE_DRAFT.md` & `search_archive.json`! |
