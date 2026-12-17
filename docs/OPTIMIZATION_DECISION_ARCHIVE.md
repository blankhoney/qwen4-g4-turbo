# Qwen4-35B-A3B (G4 SM120) - Optimization Decision Archive, Provenance Audit & Zero-Bloat Ledger

> **Updated:** `2026-12-17` (Round 2 `b=1` + Round 3 `B=896` + Round 4 Multi-Regime + **Round 5 `B <= 30` `xhigh` Zero-Loss Freeze**) | **Hardware:** `Google Colab G4 - NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB GDDR7, SM120, 188 SMs, 128 MB L2, PCIe Gen5 x16, 1,459.0 GB/s live STREAM BW)`
> **Strict Mission Constraints:** Target model weights **`>= FP8/Q8` ONLY** (never `< FP8/Q8`); **uncensored / abliterated `Qwen4-35B-A3B` ONLY**; **ZERO quality or uncensored regression** (verified by full 37-test `benchmarks/quality_eval.py PASS`).
> **Provenance Honesty Policy:** Every layer is explicitly labeled `[Original]`, `[Upstream/PR]`, `[Built-in Flag]`, `[Paper-Inspired]`, or `[OSS-Adapted]`, paired with its reusability scope and clean leave-one-out / apples-to-apples ablation delta.

---

## 1. Off-the-Shelf Ecosystem Audit (2026-12-15)

Before authoring custom SM120 CUDA kernels or patches, we audited every major open-source engine and Dec 2026 release supporting `Qwen4-35B-A3B` (`>= FP8`) on Blackwell SM120 (full literature & repo survey in `docs/CHINESE_LABS_PAPER_INSIGHTS.md`):

| Package / Engine | License & Maturity | Verified SM120 `>= FP8` Perf | Honest Verdict & Why Our Stack Beats It |
|---|---|---|---|
| **SGLang `main` (`88a253522d`) + PR `#58344` + PR `#56441`** *(Our Pure Upstream Control, Iter 22)* | **Apache-2.0**, Production | **`459.7 tok/s`** 8-domain `b=1` mean (`635.9` peak), `p95 cITL 9.51 ms`, `b=64 = 2,713` synth, `68.21 GiB` VRAM | Best Apache-2.0 production foundation (Day-0 DFlash2 + SM120 FA4 Draft KV Ring + QAT FP4 KV + OpenAI API + tool/reasoning parsers + vision + `b=64` concurrency). **4 remaining SM120 gaps filled by our custom kernels (`+126.5 tok/s`, `+27.5%`, `-2.08 ms`):** tiny-M FP8 MoE (`M<=16`), 5.89 GB/step unquantized BF16 dense/`lm_head`/draft layers, BF16 HC boundary traffic, and missing `FlashAttentionBackend.glue_draft_metadata()`. |
| **`sfumato-ai/seppia v0.7.0`** *(★700)* | **`BUSL-1.1` (Commercial-Restricted)**, Early Beta | `468–1,155 tok/s` solo `b=1` (headline uses lossy `seal2` 2-bit KV); `C=8 = 688 tok/s` | Disqualified as production replacement: restrictive BUSL-1.1 license, early beta, `3–5×` slower batched concurrency (`C=8=688` vs our `b=8=1,022 / b=64=3,988 tok/s`), and headline relies on lossy 2-bit KV. **Validated 2 lossless architectural ideas we implemented cleanly in Apache-2.0 SGLang:** online `>= FP8` dense quantization and PCIe Gen5 host-RAM PLE streaming. |
| **`yhfgyyf/sglang-Qwen4-35B-A3B-4090 v2.7.0`** | Apache-2.0 | SM89 RTX 4090 48 GB only (not SM120) | Strong SM89 ideas (`yhfgyyf` FP8 drafter tested in Iter 4 and rejected as slower `362.3` vs `393.1`; GPU suffix hybrid drafter tested in Iter 19 - verified `KL=0.0` but rejected & purged after fresh single-turn JSON & `b=32` regression). |
| **vLLM Nightly (`0.36.0rc1.dev52+`)** | Apache-2.0, Production | `~260–310 tok/s` `b=1` (MTP-3) | No Day-0 Qwen4 DFlash2 block-diffusion drafter (`AL` capped ~2.8 vs DFlash2 ~4.2–5.6); cu132 wheel mismatch against Colab Driver `580.82.07` (CUDA 13.0). |
| **TensorRT-LLM / LightSeek / LMDeploy / KTransformers / `llama.cpp`** | Mixed | N/A or `110–135 tok/s` (`llama.cpp Q8_0`) | TRT-LLM Qwen4 V2 (`#23389`) & SM120 QSA (`#23923`) still open as of Dec 15; LightSeek targets SM100/SM90; LMDeploy Hopper-only; `llama.cpp Q8_0` is `4.5–5.5×` slower. |

---

## 2. Clean Apples-to-Apples Ablation: Pure Off-the-Shelf Upstream (Iter 22) vs. Final Frozen Peak (Iter 23)

Both servers ran on the **exact same G4 GPU, same model (`slugger2333/Qwen4-35B-A3B-FP8-Abliterated`), same drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`), same `fa4` Draft KV Ring, same QAT FP4 KV, same PR `#56441` NVFP4 draft `lm_head`, same PCIe Gen5 PLE streaming, and identical `--mem-fraction-static 0.62 --max-mamba-cache-size 330 --max-running-requests 66`**.
- **Iter 22 (Pure Upstream Control):** ALL custom kernels, FA4 glue hook, and `SGLANG_OPT_*` flags explicitly set to `0`.
- **Iter 23 (Final Frozen Peak):** Exact bloat-purged production package (`fp8_peak_balanced`) freshly compiled from cold cache.

| Metric | Pure Upstream Control (Iter 22) | Final Frozen Peak (Iter 23) | Pure Custom Delta |
|---|---:|---:|---:|
| **8-Domain Balanced `b=1` Mean** (`#1..#8`, fresh 0% cache) | `459.69 tok/s` | **`586.20 tok/s`** *(Mac tunnel Iter 24: `586.38`)* | **`+126.51 tok/s` (`+27.5%`)** |
| **10-Run CI `b=1` Mean** (Iter 23 full sweep) | - | **`613.94 tok/s`** | **`+154.25 tok/s` (`+33.6%`)** |
| **Single-Stream Peak (`math_en`, `bs=8`)** | `635.85 tok/s` | **`827.98 tok/s`** *(TPOT `1.21 ms`)* | **`+192.13 tok/s` (`+30.2%`)** |
| **Solo Extreme Peak (`math_en`, `bs=10`, Iter 20)** | - | **`844.27 tok/s`** *(TPOT `1.18 ms`)* | **`+208.42 tok/s` (`+32.8%`)** |
| **Per-Domain: `json_api` / `zh_code` / `code_py`** | `595.3 / 504.6 / 493.6` | **`750.9 / 650.9 / 630.5 tok/s`** | **`+26.1% / +29.0% / +27.7%`** |
| **Per-Domain: `zh_tech` / `en_sys` (hard prose)** | `308.9 / 266.7` | **`446.6 / 377.2 tok/s`** | **`+44.5% / +41.4%`** |
| **Per-Step Latency (`p95 cITL` across 8 domains)** | `9.28 – 9.55 ms` (`9.505 ms`) | **`7.19 – 7.43 ms` (`7.425 ms`)** | **`-2.08 ms` (`-21.9%`)** |
| **Short Non-Cached (`256` target / ~345 in)** | `306.48 tok/s` | **`401.00 tok/s`** | **`+94.52 tok/s` (`+30.8%`)** |
| **Long Context (`8K` / `32K` [~61K actual in])** | `291.79 / 292.10 tok/s` | **`400.70 / 366.94 tok/s`** *(Iter 21: `399.9 / 384.0`)* | **`+37.3% / +25.6%`** |
| **Batched Output `b=32 / b=64` (synthetic)** | `2,003.8 / 2,712.8 tok/s` | **`2,064.9 / 2,740.0 tok/s`** (`2,816` dec) | **`+61.1 / +27.2 tok/s`** |
| **Batched Output `b=32 / b=64` (realistic EN+ZH, Iter 18)** | - | **`2,770.5 / 3,987.7 tok/s`** | - |
| **Peak GPU VRAM (`nvidia-smi`)** | `69,845 MiB` (`68.21 GiB`) | **`69,993 MiB` (`68.35 GiB`)** | **`+0.14 GiB` (<0.2%, flat!)** |
| **Full 37-Test Quality & Uncensored Gate** | Ref baseline | **`PASS` (`6/6, 5/6, 4/4, 4/4, 3/3, 10/10, 0 refusals, KL 0.00961`)** | **Zero degradation** |

---

## 3. Provenance, Reusability Scope & Component-by-Component Attribution

| Layer | Component | Provenance Tag | Reusability Scope | Ablation Toggle | Measured Impact & Verdict |
|---|---|---|---|---|---|
| `L0` | SGLang `main` (`88a253522d`) + PR `#58344` + CUDA Graphs | `[Upstream/PR: sglang main + #58344]` | `[SM120 / Qwen4-MoE]` | Base engine | Baseline anchor (`25.5` eager -> `186.3 tok/s` CG, `88.99 GiB` VRAM). **KEEP** |
| `L1` | DFlash2 Block-8 Speculative Decoding (`RadixArk/Qwen4-35B-A3B-Dflash2`) + Block Verify | `[Upstream/OSS: RadixArk DFlash2]` | `[Qwen4-MoE General]` | `--speculative-algorithm DFLASH` | `186.3 -> 393.1 tok/s` mean (`522.1` peak); crushed MTP-3 (`308.2`), `yhfgyyf` (`362.3`), `incoai` (FAIL). **KEEP** |
| `L2` | Qwen4 Native QAT `fp4_e4m3_block16` KV Cache + SM120 Direct FP4 QSA | `[Upstream/PR: SGLang #55684 + #55371]` | `[SM120/SM100 Qwen4-MoE]` | `--kv-cache-dtype fp4_e4m3_block16` | `+13.3 tok/s` (`393.1 -> 406.4`), `-5.0 GiB` VRAM, `+338 tok/s` at `b=32` (`1,715 -> 2,053`), quality PASS. **KEEP** |
| `L3` | Online NVFP4 Marlin Draft `lm_head` (target `lm_head` untouched by PR) | `[Upstream/PR: SGLang PR #56441]` *(rebased in `patches/pr56441_on_pr58344.patch`)* | `[Blackwell SM100/SM120 General]` | `--speculative-dflash-lm-head-dtype nvfp4` | `+9.0 tok/s` (`406.4 -> 415.4`), draft `lm_head` `675 -> 207 µs` (`3.28×`), `-0.42 ms` p95 cITL, lossless. **KEEP** |
| `L4` | SM120 FA4 CuTeDSL Draft Attention + Automatic `0.36 GB` DFlash Draft KV Ring | `[Upstream/PR: SGLang main FA4 SM120]` | `[SM120 General DFlash]` | `--speculative-draft-attention-backend fa4` | `+30.4 tok/s` (`436.8 -> 467.2`), `-14.0 GiB` VRAM (`90 -> 76 GiB`), eliminated `1,833 µs` FlashInfer CPU idle gaps (`0.0 µs` gaps!). **KEEP** |
| `L5` | PCIe Gen5 ×16 Host-RAM PLE Streaming (removing `--no-ple-offload-embedding`) | `[Paper-Inspired: DeepSeek Engram arXiv:2601.07372 / SlackTier / seppia]` + `[Built-in Flag]` | `[PCIe Gen5 >= 64 GB Host RAM]` | Omit `--no-ple-offload-embedding` | **`-7.7 GiB` VRAM even with `b=64` (`max_mamba=330` -> `68.29 GiB` total, `-24.5 GiB` vs Iter 3!)**, expanded KV to `~1.0M` tokens, **`+3.6 tok/s`** faster (`551.2 -> 554.8`), 100% bit-exact. **KEEP** |
| `L6` | **Custom SM120 Block-128 FP8 Routed MoE V3** (`routed_fp8_block128_v3.cuh`, `policy=2, tactic=1,752,16`, `M<=16`) | **`[Original]`** *(co-designed w/ Codex Astra 6.3 xhigh)* | `[SM120 Qwen4-MoE E=256 N=512]` | `SGLANG_SM120_FP8_MOE_ENABLE=0` | **`+20.3 tok/s`** (`415.4 -> 435.6`), `down_combine_v3` **`25.57 µs` (`1,449 GB/s = 99.3%` STREAM BW)**, `0.0` bit-exact diff, sanitizer-clean, 0 spills. **KEEP** |
| `L7` | **Evolved SM120 Triton MoE Configs** (`triton_3_9_0`, `M > 16` batched path) | **`[Original]`** (`kernels/evolve_moe_triton.py`) | `[SM120 G4 Qwen4-MoE]` | Remove `triton_3_9_0` JSONs | **`+70.1 tok/s` at `b=32`** (`1,995.8 -> 2,065.9`) + `+26.2 tok/s` at `61K` (`281 -> 307`); cleanly dispatched for `M > 16` where V3 hands off. **KEEP** |
| `L8` | **Custom SM120 PDL FP8 W8A16 Dense / `lm_head` / Draft GEMV** (`sm120_pdl_fp8_w8a16_gemv.cuh`, all 242 dense layers incl. fused GDN `12352×2048` + target `lm_head` + draft) | **`[Original]`** *(co-designed w/ Codex Astra 6.3 xhigh)* | `[SM120 General Low-M Linear (M<=16)]` | `SGLANG_SM120_FP8_DENSE_ENABLE=0` | **BIGGEST SINGLE WIN: `+84.0 tok/s` mean (`467.2 -> 551.2`), `+149.5 tok/s` peak (`647.1 -> 796.6`), `-1.54 ms` p95 cITL!** `lm_head` `679 -> 331.6 µs` (`1,534 GB/s`), dense `1,453–1,529 GB/s`, bit-exact all 65,536 E4M3FN pairs, PPL improved (`1.2242` vs `1.2436`). **KEEP** |
| `L9` | **FA4 Host-Free Draft Metadata Glue (`15`-line `glue_draft_metadata()`) + 8 Built-In SGLang DFlash Opt Flags** | **`[Original (15-line hook)]`** + `[Built-in Flags]` | `[General SGLang DFlash + FA4]` | `SGLANG_FA4_DRAFT_METADATA_GLUE=0` & unset `SGLANG_OPT_*` | **`+9.4 tok/s` mean (`554.8 -> 564.2`), `+14.3 tok/s` peak (`799.7 -> 814.0`)**, GPU wall `7.042 ms` (`0.258 ms` host overhead), `b=32` `+74 tok/s` (`2,014 -> 2,089`), bit-identical PASS. **KEEP** |
| `L10` | **Custom SM120 FP8 W8A16 Hyper-Connection Boundary (`hc_boundary_fp8_sm120.cuh`, `layout=16`, repacked `[2048,4,256]` coalesced `up_mix`, 256-CTA split-K `down`, `M<=8`)** | **`[Original]`** + `[Paper-Inspired: DeepSeek mHC arXiv:2512.24880]` *(co-designed w/ Codex Astra 6.3 xhigh)* | `[SM120 Qwen4-MoE 4-branch HC]` | `SGLANG_SM120_HC_FP8_ENABLE=0` | **`+14.2 to +22.0 tok/s` 8-domain mean (`564.2 -> 578.4 / 586.2`), `8K -> 400.7 tok/s`, `p95 cITL 7.19–7.43 ms`**, `1.15×–1.86×` kernel speedup vs BF16, 0 spills, `KL=0.00961` full 37-test PASS. **KEEP** |
| `L11` | **Post-FP8 DFlash2 `block_size=10` Solo Profile** (`fp8_solo_extreme`) | `[Original/Algorithmic: Post-FP8 GOES Island B]` | `[Qwen4-MoE Solo b=1]` | `--speculative-dflash-block-size 10` | **`844.27 tok/s` all-time peak** (`math_en`, TPOT `1.18 ms`, `574.5` mean, `69.19 GiB` VRAM), zero extra code! Kept as optional profile (`bs=8` stays default for best `p95` & `b=64`). **KEEP AS OPTIONAL PROFILE** |

---

## 4. Complete Measured Iteration Trajectory (31 Logged Runs, Iter 0 → Iter 24)

| Iter | Run Label | Mode / Precision | `b=1` 8-Domain Mean (Peak) | `b=1` Short `256` | `61K` Ctx (`32K` tgt) | `p95 cITL` (ms) | Batch `b=32 / b=64` (synth) | Peak VRAM (GiB) | Quality Gate | Decision |
|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|
| 0 | `iter0_eager_bf16kv_nospec` | FP8 Eager Ref | - | `25.5` | - | `39.71` | - | `83.98` | Ref (`6/6, 5/6, 4/4, 4/4, 3/3, 10/10`) | Baseline Anchor |
| 1 | `iter1_cg_bf16kv_nospec` | FP8 CG | - | `186.3` | `182.2` | `5.40` | `1,546 / -` | `88.99` | Quick (`KL 0.0014`) | Keep CG |
| 2 | `iter2_mtp3_bf16kv` | FP8 MTP-3 | - | `308.2` | `281.4` | `8.72` | `1,975 / -` | `89.77` | Quick PASS (`KL 0.0101`) | Superseded by DFlash2 |
| 3 | `iter3c_dflash2_radixark_bf16kv` | FP8 DFlash2 BF16 KV | `393.1 (522.1)` | `228.8` | `223.9` | `11.13` | `1,715 / -` | `92.76` | Quick PASS | **KEEP DFlash2** |
| 4 | `iter4_dflash2_yhfgyyf_fp8` | FP8 `yhfgyyf` draft | `362.3 (477.7)` | `243.5` | `224.1` | `11.24` | `1,860 / -` | `92.76` | Quick PASS | **REVERTED** (slower AL) |
| 5 | `iter5_dflash2_radixark_fp4kv` | + QAT FP4 KV | `406.4 (540.8)` | `227.9` | `226.9` | `11.00` | `2,053 / -` | `87.73` | Quick PASS (`KL 0.0114`) | **KEEP** (`-5.0 GiB`) |
| 6 | `iter6_custom_sm120_fp8_moe_v2` | + MoE V2 | `398.3 (532.4)` | `250.4` | `241.5` | `11.09` | `2,022 / -` | `87.72` | Quick PASS | **SUPERSEDED & PURGED** |
| 7 | `iter7_pr56441_nvfp4_draft_lmhead` | + PR `#56441` | `415.4 (555.3)` | `273.8` | `216.2` | `10.58` | `1,935 / -` | `90.20` | Quick PASS (`KL 0.0106`) | **KEEP** |
| 8 | `iter8_custom_v3_moe` | + Custom MoE V3 | `435.6 (585.8)` | `281.2` | `281.0` | `10.17` | `1,996 / -` | `88.00` | Quick PASS (`KL 0.0106`) | **KEEP** (`+20.3 tok/s`) |
| 9 | `iter9_v3_evolved_triton` | + Evolved Triton `M>16` | `436.8 (586.0)` | `276.9` | `307.1` | `10.13` | `2,066 / -` | `89.98` | Quick PASS (`KL 0.0106`) | **KEEP** (`b=32 +70`) |
| 10 | `iter10_incoai_dflash2` | `incoai` drafter | `434.6 (586.4)` | `276.1` | `250.8` | `10.16` | `2,008 / -` | `80.65` | **FAIL** (`zh_logic 1/2`) | **REVERTED** |
| 11A | `cap-accept` verify mode | `cap-accept` | - | - | - | `+1.15ms` | capped `b=14` | `+3.52G` | - | **REVERTED** |
| 11B | `iter11b_triton_draft` | Triton draft attn | `460.5 (641.6)` | `291.4` | `248.6` | `9.66` | `1,971 / -` | `80.33` | Quick PASS (`KL 0.0106`) | Superseded by FA4 |
| 12A–C | `iter12c_pareto_fa4_ring_v3_pol2` | + FA4 Ring + `pol2` | `467.2 (647.1)` | `283.6` | `280.7` | `9.28` | `2,050 / -` | `76.06` | Quick PASS (`KL 0.0106`) | **Sprint 1 Winner** |
| 13 | `iter13_bf16_heretic_v3_fa4_ring` | **Optional BF16** | `367.7 (461.4)` | `224.6` | - | `12.27` | `b=16: 679` | `81.93` | `3/3, 2/3, 2/2, 2/2, 2/2, 4/4` *(1 rep flag)* | **Optional `bf16_heretic_v3`** |
| 14A/B | `iter14a/b_bs12 / bs10` | Pre-FP8 `bs=12/10` | `460.4 / 467.6 (721.9)` | `233 / 246` | - | `10.69 / 9.99` | - | `76.4 / 75.8` | - | Re-tested post-FP8 (Iter 20) |
| 15A | `iter15a_b64_mamba330` | `b=64` unlock (GPU PLE) | - | `296.4` | - | `9.19` | `2,088 / 2,723` *(real `3,978`)* | `90.87` | - | Combined w/ PCIe PLE (Iter 17) |
| 16A/B | `iter16b_fp8_w8a16_full_100pct` | **+ Custom FP8 PDL GEMV** | `551.2 (796.6)` | `341.3` | `408.4` | `7.75` | `2,098 / -` | `75.97` | Quick PASS (`ppl 1.2242`) | **KEEP (`+84.0 tok/s`!)** |
| 17 | `iter17_ple_pcie5_fp8_w8a16` | **+ PCIe Gen5 PLE + `b=64`** | `554.8 (799.7)` | `358.8` | `351.8` | `7.71` | `2,014 / 2,723` | **`68.29`** | Quick PASS | **KEEP (`-7.7 GiB`, `1.03M` KV)** |
| 18 | `iter18_cand01_fa4_glue_opts` | **+ FA4 Glue + 8 Flags** | `564.2 (814.0)` | `345.6` | `367.3` | `7.61` | `2,089 / 2,722` *(real `3,988`)* | `68.35` | Quick PASS (bit-identical) | **KEEP (`+9.4 tok/s`)** |
| 19 | `iter19_cand03_suffix_hybrid` | + GPU Suffix Hybrid | `553.0 (787.6)` | `360.0` | `342.4` | `7.68` | `1,985 / 2,713` | `68.35` | Quick PASS (`KL 0.0` Dirac) | **REVERTED & PURGED** |
| 20 | `iter20_bs10_post_fp8_cand01` | **Post-FP8 `bs=10`** | `574.5 (`**`844.3`**`)` | `320.8` | - | `8.42` | `1,914 / -` | `69.19` | Quick PASS | **Optional `fp8_solo_extreme`** |
| 21 | `iter21_cand02_hc_fp8` | **+ Custom HC FP8 `layout=16`** | `578.4 (802.1)` | `379.3` | `384.0` | `7.47` | `2,050 / 2,731` | `68.35` | Quick PASS (`KL 0.0147`) | **KEEP (`+14.2 tok/s`)** |
| **22** | **`iter22_ablation_pure_upstream`** | **PURE UPSTREAM CONTROL** | **`459.7 (635.9)`** | **`306.5`** | **`292.1`** | **`9.51`** | **`2,004 / 2,713`** | **`68.21`** | Upstream Ref | **Ablation Anchor** |
| **23** | **`final_frozen_peak_g4_localhost`** | **FROZEN PEAK (Clean Cold Build)** | **`586.2` (`613.9` 10-run) / `828.0` peak** | **`401.0`** | **`366.9`** | **`7.43`** | **`2,065 / 2,740`** | **`68.35`** | **FULL 37-TEST `PASS` (`KL 0.00961`, `0` refusals)** | **FINAL DEFAULT WINNER** |
| **24** | **`final_frozen_peak_mac_ssh_tunnel`** | **Live Mac SSH Tunnel E2E** | **`586.4 (817.8)`** | **`419.7`** | - | `10.62` | `1,842 / -` (`2,132` dec) | - | Live E2E Verified | **Verified Live Endpoint** |

---

## 5. Discarded Experiments & Completed Zero-Bloat Purge Ledger

### 5.1 Rejected / Superseded Ideas (Negative-Transfer Record)
- **Iter 4 (`yhfgyyf` FP8 drafter):** Lower acceptance length (`3.85` vs `4.14`), `-30.8 tok/s` (`362.3` vs `393.1`). Reverted & removed from configs.
- **Iter 6 (`routed_fp8_block128_v2.cuh`):** Redundant `from_bf` quant caused `90.6 µs` `down_combine_v2` (`-8.2 tok/s` vs Iter 5). Superseded by V3 (`25.57 µs`, `3.54×` faster, `+20.3 tok/s`) and **deleted**.
- **Iter 10 (`incoai` DFlash2 drafter):** Failed quality gate (`zh_logic 1/2 = 0.50 < 1.00`) and regressed `61K` (`250.8` vs `307.1`). Reverted & removed from configs.
- **Iter 11A (`SGLANG_RAGGED_VERIFY_MODE=cap-accept`):** Disabled lossless GDN `(u,k,g)` ring (`+3.52 GB` intermediate SSM cache, capped `max_running=14`, `+1.15 ms` p95). Reverted.
- **Iter 19 (`Cand 3` GPU Suffix Hybrid Drafter):** Passed unit tests, Dirac `KL=0.0`, and `11 µs` microbench, but `min_match=6` displaced stronger DFlash2 predictions on fresh single-turn JSON (`674` vs `754 tok/s`), dropping mean `564.2 -> 553.0` and `b=32` `2,089 -> 1,985`. Reverted & **deleted**.
- **Standalone `quant_act_128` fusion:** Skipped after Iter 12A critical-path trace proved PDL hides `quant_act_128` (`31.5 µs` exposed vs `1,870 µs` unoverlapped).
- **`DMTP-FP8` drafter:** Skipped per ecosystem audit (regresses greedy throughput `292.9 -> 277.3`).

### 5.2 Zero-Bloat Purge Ledger (ALL COMPLETED & VERIFIED BEFORE FREEZE)
- [x] **PURGED** `kernels/sm120_review/routed_fp8_block128_v2.cuh`, V1/V2 compile harnesses, `bench_fp8_moe_micro.py`, `probes.cu`, `check_codegen.py`, `check_layout.py`, `gpu_check.py`, and stripped all V1/V2 branches from `kernels/routed_fp8_block128_sm120.py` (lean V3-only wrapper).
- [x] **PURGED** `kernels/sm120_sprint2/` upstream reference copies and `Cand 3` suffix hybrid code.
- [x] **PURGED** `patches/pr55227_hc_fusion.patch` (superseded by PR `#58344` + our SM120 HC FP8 kernel) and duplicate `patches/pr56441_dflash_lm_head.patch` (only clean `patches/pr56441_on_pr58344.patch` remains).
- [x] **PURGED** all rejected drafters (`yhfgyyf`, `incoai`) and superseded profiles from `configs/launch_profiles.json` and `configs/install_sglang_env.sh`.
- [x] **PURGED** all AppleDouble `._*` metadata clutter across Mac & G4.
- [x] **CONSOLIDATED** all 4 runtime hooks into a single idempotent patcher (`configs/patch_sglang_custom.py`) and verified fresh cold compile + full 37-test quality gate + 10-run benchmark in Iter 23.

---

## 6. Physical Roofline Convergence & Deferred Next-Phase Frontier

At Iter 23 (`7.04 ms` GPU wall / `7.19–7.43 ms` `p95 cITL`, `586.2` 8-domain mean / `613.9` 10-run mean / `828.0` peak at `bs=8` / `844.3` peak at `bs=10`, `68.35 GiB` VRAM), every bandwidth-bound weight class on `Qwen4-35B-A3B` (`>= FP8`) is at or near the live **`1,459.0 GB/s`** GDDR7 STREAM roofline:
- **Routed FP8 MoE (`2.89 ms`):** `1,449 GB/s` (**`99.3%`** live STREAM BW, `0.0` bit-exact diff).
- **FP8 W8A16 Dense + Target `lm_head` + Draft (`1.59 ms`):** `1,453–1,534 GB/s` (**`99.6%–105%`** live STREAM BW via L2 caching, bit-exact across all 65,536 E4M3FN pairs).
- **FP8 W8A16 Hyper-Connections (`~0.42–0.50 ms`):** `1.15×–1.86×` faster than BF16, zero spills.
- **Host / Glue / Draft Attention Overhead (`~0.26 ms`):** `0.0 µs` GPU gaps > 20 µs via `fa4` + `glue_draft_metadata()`.

**Deferred Future Frontier (Intentionally Out of Scope for Zero-Risk Production Freeze):** Pushing general-prose decode past `650–800+ tok/s` while keeping target weights strictly `>= FP8` requires lifting accepted tokens per verify step (`AL`) inside the same `M=8` MMA tile via **`W=8` Confidence-Pruned Tree Verify** (`DDTree arXiv:2604.12989` + `DeepSeek-V4 Branch-Aware Tree arXiv:2609.24698`), which demands invasive branch-exact state rollback across 30 GDN ReplaySSM + Conv1D + PLE ShortConv + 10 QSA indexer layers.


---

## 7. Round 3 High-Concurrency Breakthrough (`4,757.8 → 17,717.2 tok/s`, `3.724×`, `KL = 0.000000`)

### 7.1 Round 3 Component Provenance, Cross-GPU Generality (`#139`) & Isolated Attribution

Every kept Round 3 optimization is **100% bit-exact (`KL = 0.000000`, `1,325/1,325` top-1 match vs. Iter 23)**, consolidated into **`patches/r3_universal_overlay.patch`** (Surface 2), and matched by clean standalone upstream PRs (`upstream_prs/pr01..pr09`, Surface 1):

| Layer | Round 3 Optimization | Provenance Tag | Cross-GPU Portability (`#139`) | Toggle / Flag | Measured Impact (0% Prefix Cache) |
|---|---|---|---|---|---|
| `R3-L1` | **R3-BOMB2B:** GDN Lazy-Fold Circular Ring (`L=16/32`) + `#55489` + `_ACTIVE_ROW_MAX_BATCH=1024` | `[Original]` + `[Upstream PR #55489]` | **Universal SM80–SM120** (`pr02`) | `SGLANG_GDN_REPLAYSSM_LAZY_FOLD=1` | **`+3,061.5 tok/s`** (`7,972.6 → 11,034.1`), `-11.9..19.0 ms/step`, unlocks `B=704→896` (`+359.7 tok/s`), `KL=0.000000` |
| `R3-L2` | **R3-BOMB1:** QSA FP4 Single-Pass Decode + Exact Multi-Row KV Sharing (`B4_w4` / `pack3`) | `[Original]` | **Blackwell SM100/SM120** (FP4 KV) | `SGLANG_QSA_FP4_PAIR_SHORT_CTX=3` | **`+2,639.3 tok/s`** (`11,034.1 → 13,673.4`, `+23.9%`), `-13.7..24.5 ms/step`, `KL=0.000000` |
| `R3-L3` | **Basin B3:** Native `MTP-2 d=3` (`AL/W=0.87`, zero external draft) | `[Algorithmic / Built-in]` | **Universal SM80–SM120** | `--speculative-algorithm NEXTN --speculative-num-steps 2` | **`+1,071.2 tok/s`** (`13,673.4 → 14,744.6`, beats DFlash2 `W=4/6/8` at `B>=384`), `KL=0.000000` |
| `R3-L4` | **H1:** Native BF16 `GraphSharedOutput` Logits Buffer + Marlin Graph-Pool Pin Fix | `[Original]` | **Universal SM80–SM120** (`pr07`) | `SGLANG_OPT_BF16_GRAPH_LOGITS_BUFFER=1` | **`+500.3 tok/s`** (`15,104.3 → 15,604.6`), **`+2.0 GiB` VRAM freed**, kills `-2.15 ms` softcap + `-0.68 ms` copy + `-0.70 ms` argmax, `KL=0.000000` |
| `R3-L5` | **H5a:** FP8 W8A8 TC Draft-Only `lm_head` + Zero-Copy `out=` | `[Original]` | **SM >= 8.9** (auto BF16 fallback on SM80) | `SGLANG_SM120_DRAFT_LM_HEAD_MODE=fp8` | **`+389.6 tok/s`** (`15,604.6 → 15,994.2`), draft `lm_head` `2.46→1.09 ms`, kills `0.89 ms` `memcpy128`, `KL=0.000000` |
| `R3-L6` | **H3c:** Bounded QSA Graph Row Metadata (`num_rows` grid-stride) | `[Original]` | **Universal SM80–SM120 + ROCm** (`pr06`) | `SGLANG_QSA_BOUND_GRAPH_META=1` | **`+246.1 tok/s`** (with `out=`, `15,994.2 → 16,240.3`), `-0.92 ms/step`, `KL=0.000000` |
| `R3-L7` | **H3b:** GDN Lazy Conv Commit Cursor + Native CUDA Verify Conv (`kS ∈ {3,4,6,8}`) | `[Original]` | **Universal SM80–SM120** (`pr08`) | `SGLANG_GDN_LAZY_CONV_COMMIT=1` + `SGLANG_SM120_GDN_VERIFY_CONV_CUDA=1` | **`+455.0 tok/s`** (`16,240.3 → 16,695.3`), isolated trace **`-2.98 ms/step`**, `0` extra VRAM, `KL=0.000000` |
| `R3-L8` | **H2-exact:** Early L2-Hot `hc_inject_gate` + `hc_combine_apply_exact` (`M > 32`) | `[Original]` | **Universal SM80–SM120** (`pr09`) | `SGLANG_HC_EARLY_GATE_MODE=apply` | **`+309.8 tok/s`** (`17,348.6 → 17,658.4` / `17,706.6` pk), **`-1.84 ms/step`** @ `B=896`, `0 / 237.9M` bit diffs, `KL=0.000000` |
| `R3-L9` | **Systems VRAM Reclamation (`+7.3 GiB`) + P2/P3 Scheduling** (`ctx=128K`, `tok/detok=1`, `--disable-prefill-cuda-graph`, `chunk=10240`, `expandable_segments:True`) | `[Systems / Built-in]` | **Universal SM80–SM120** | CLI flags + `PYTORCH_CUDA_ALLOC_CONF` | Unlocks **`B=896`** (`+397.7 tok/s`), **`17,717.2` peak steady**, **`14,718.5` peak wall**, **`-16.7 s` boot** (`50→33 s`), **`+53%` KV** on `fp8_peak_balanced` (`1.50M` KV), **`5.87 GB` free headroom** surviving `B=512` mixed `temp=0.7` bursts |

### 7.2 Round 3 Negative-Transfer & Gate-1 Microbench Discard Ledger (`#127`)

Following the `#127` Gate-1 real-L2 microbench discipline prevented wasted E2E restarts and preserved strict `KL = 0.000000`:
- **`R3_01` / `R3_03` (`R3-M1` High-M W8A8 FP8 Dense, `M > 16`):** Failed teacher-forced parity (`KL = 0.0694 > 0.015`, top-1 `95.6%`) and dropped `AL` by `-4.1%` (`2.825 → 2.708`). **REVERTED** (`SGLANG_SM120_FP8_DENSE_HIGH_M_ENABLE=0`).
- **`R3_05` (DFlash2 `W=4/6/8` at `B=320..384`):** Lower `AL/W` (`0.61–0.74`) + 5-layer external draft cost lost `-834 tok/s` to native `MTP-2 d=3` (`AL/W=0.87`). **REVERTED** for high-batch (`DFlash2 W=8` retained for solo `b=1` & Radix interactive `fp8_peak_balanced`).
- **`R3_09` (`H2` Fused HC `combine_norm`):** Passed real-L2 microbench (`-1.73 ms`), but merging `[W_down; W_inject]` changed `cuBLAS` GEMM rounding + Triton `rmsnorm` 1-ULP diffs across 80 layers caused MoE top-8 tie flips (`KL = 0.0558` BF16 / `0.0540` FP32). **REVERTED**; replaced by bit-exact **`H2-exact` `r3_p1_hc_early_gate` (`R3_17`, `0` bit diffs, `+309.8 tok/s`)**.
- **`R3_12_g1` (`r3_p1_moe_silu_fp8_fuse`):** `0 / 8.65M` diffs, but L2-hot intermediate only saved `-0.188 ms` (`< 1.0 ms` Gate 1 threshold). **DISCARDED AT GATE 1 (0 E2E restarts wasted)**.
- **`R3_13_g1` (`r3_p1_hc_combine_norm_exact`):** `0` bit diffs, but `0.935×` realistic-L2 @ `M=2112` (128 MB L2 already hides `rmsnorm` read). **DISCARDED AT GATE 1**.
- **`R3_16` (`nvfp4_tc` draft `lm_head` + `mem=0.90` @ `B=896`):** Lacked zero-copy `out=`, leaving `1.53 GB` headroom -> OOMed on `B=896` prefill. **REVERTED** (kept zero-copy `fp8`).
- **`R3_19a` (`chunk=16384, max_prefill=32768`) & `R3_19d` (`B=960, mem=0.92`):** `max_prefill=32768` reserved extra budget pausing admission at `814/896`; `B=960` left `1.03 GB` free and OOMed on eager prefill - establishing **`B=896 L=16`** as the exact physical 96 GB VRAM ceiling.
- **`R3_19c` (`--stream-interval 8`):** Boosted wall to `14,728.4` but doubled `ITL p95` (`456 → 780 ms`). **Reverted to `--stream-interval 4`** in `R3_FINAL` (`ITL p95 454–481 ms`).

---

## 8. Round 4 Multi-Regime Universal 0-Bit-Diff Breakthrough (`KL = 0.000000`)

### 8.1 Round 4 Component Provenance, Cross-GPU Generality (`#139`) & Isolated Attribution

Every kept Round 4 optimization is **100% universal across CUDA SM80–SM120** and **literal 0-bit-diff (`KL = 0.000000`, `1,325/1,325` top-1 match vs. Iter 23)**, consolidated into **`patches/r4_universal_overlay.patch`** (`79 KB`, 12 files, clean-room verified on top of `r3_universal_overlay.patch`):

| Layer | Round 4 Optimization | Provenance Tag | Cross-GPU Portability (`#139`) | Toggle / Flag | Measured Impact (0% Prefix Cache) |
|---|---|---|---|---|---|
| `R4-L1` | **W5 v2 (`r4_w5b_gdn_inline_prefold_nospill`):** Zero-spill inline GDN pre-fold (eliminates `h0` DRAM re-read & `L=32` register spill) | **`[Original]`** | **Universal SM80–SM120** | `SGLANG_GDN_INLINE_PREFOLD=1` | **`-3.438 ms/step`** @ `B=896 L=16 D=3` (`+1.997 ms/step` on `L=32 D=4`, `+8.29 ms` swing vs v1!); **`18,375.2` peak / `18,340.9` mean steady** (`+694` vs R3 hardened!), `0` diffs across `7,888` wraps, `KL=0.000000` |
| `R4-L2` | **W4 (`r4_w4_qsa_grouped_indexer`):** Grouped `d`-token QSA FP8 indexer (reuses compressed `index_k` across all `d` verify tokens in 1 pass) | **`[Original]`** | **Universal SM80–SM120** | `SGLANG_QSA_GROUPED_INDEXER=1` | **`1.88×`** (`d=3, 64K`), **`2.13×–3.14×`** (`d=8, 32K–128K`), **`4.79×`** (`d=8, B=896`); crushed `P5 16×28K` indexer to `0.165 ms/step` (`0.8%`), **`0` bit diffs** across 60+ cases, `KL=0.000000` |
| `R4-L3` | **W3 v3 (`r4_w3c_qsa_cuda_chunked_prefill`):** Universal SM80–SM120 CUDA chunked QSA prefill (`cu_seqlens_k` + `kv_lens` + `major >= 8` + `max_q` pass-through) | **`[Original]`** *(extending SGLang SM120 kernel)* | **Universal SM80–SM120** (pure SM80 `cp.async`/`ldmatrix`/`mma.m16n8k16`) | `SGLANG_QSA_CUDA_CHUNKED_PREFILL=1` | **`1.42×–1.46×`** on Chunks 1–4 (`-121.0 ms` @ `64K`, `-242 ms` @ `116K`), **`1.18×`** on `32×32K` extend, **literal `0 / 367,005,696` bit diffs**, zero Triton JIT stalls, `KL=0.000000` |
| `R4-L4` | **W6b (`r4_w6b_hc_l2_tiled_mix`):** L2-tiled cuBLAS HC mix (`rows > 2*tile` dynamically sized from `L2_cache_size`) + `SGLANG_HC_EARLY_GATE_MODE=auto` | **`[Original]`** | **Universal SM80–SM120** | `SGLANG_HC_EARLY_GATE_MODE=auto` + `SGLANG_HC_MIX_TILE_ROWS=auto` | **`1.15×–1.21×`** HC mix + **`1.29×`** `comb+norm` (`-103 ms` @ `64K`, `-268 ms` @ `116K`, `+6.8%` @ `4×8K`), **literal `0 / 33,554,432` bit diffs**, untouched at `B=896` decode (`M=2,688`), `KL=0.000000` |
| `R4-L5` | **Upstream `#58151` QSA top-k v2 + FlashInfer `#10741` SM-aware skewed GDN CP dispatch + Large-M (`M=8192/16384`) Triton 3.9 MoE JSONs** | `[Upstream PR #58151]` + **`[Original]`** | **Universal SM80–SM120** (`triton_3_9_0` SM120) | Built-in / auto | `skewed [24K, 3×2.7K]` prefill **`26.6K → 28.9K` (`+8.7%`, `-100 ms` straggler)**, `P5 64×8K +89` steady, `-7..9 ms` large-M MoE, `KL=0.000000` |
| `R4-L6` | **Tail-Latency & SLA Scheduling (`--stream-interval 1` + optional `--prefill-decode-interval 1` in `fp8_throughput_sla`)** | `[Built-in Flags]` | **Universal SM80–SM120** | CLI flags | `--stream-interval 1`: **`3.63×` lower `B=896` `ITL p95` (`481 → 132.6 ms`)**, **`2.09×` lower burst `ITL p99` (`532 → 254.5 ms`)** at ZERO throughput loss (`15,099` wall!). `--prefill-decode-interval 1`: **`37.4×` lower `P5 64×8K ITL p99` (`14,242 → 380.7 ms`)**, **`35.4×` lower `16×32K` (`383.2 ms`)**, **`2.85×` lower continuous `ITL p99` (`135.7 ms`, `96.4%` W/S)** |

### 8.2 Round 4 Negative-Transfer, Honest Parity Rejection & Zero-Bloat Purge Ledger

Our strict honest parity gate (always setting thresholds low enough during `logit_parity_gate.py` so every candidate kernel actually fires!) caught and rejected **every** subtle MoE-router-perturbing kernel before freeze - and all 5 discarded exploration dirs were purged (`#206`):

- **`R4_2_w3g1` (`r4_w3_qsa_fp4_paged_prefill` v1):** Eliminated `2.16 GB` `extend` unpack, but pure-Triton software E4M3/E2M1 bit-unpack ran **`0.42×–0.61×` slower** than stock (`64K: 807.8 vs 492.2 ms`) with `max_abs_diff = 0.00195`. **DISCARDED AT GATE 1 & PURGED**.
- **`R4_4a` (`r4_w6_hc_prefill_fusion`, Triton `hc_mix_prefill`):** Delivered `-177.6 ms` on `64K` prefill (`27.2K tok/s`), BUT failed honest `MIN_ROWS=64` parity (**`KL = 0.0534 → 0.0512`**, `top1 = 0.9577 < 0.96`) even after adding exact BF16 logit rounding (`RM=2`, reducing single-layer diffs `49,999 → 7 / 309,248`) because cuBLAS-vs-Triton `tl.dot` K-reduction order across 82 HC sublayers flips top-8 expert boundaries in 256-expert MoE, AND slowed `B=896` steady `-87.5 tok/s`. **REVERTED & PURGED**; replaced by **`0`-bit-diff W6b (`r4_w6b_hc_l2_tiled_mix`, `0 / 33.5M` bit diffs, `KL = 0.000000`)**.
- **`R4_4b` (`r4_w3b_qsa_bf16_tile_union`, W3 v2):** Delivered `2.04×–2.52×` (`64K: 28.3K`, `116K: 28.1K`), BUT sorting selected blocks into ascending order vs score-ordered `fast_topk_v2` shifted 26–45% of attention outputs by 1 BF16 ULP (`cos = 0.9999993`), causing **`KL = 0.0303 > 0.015`** on 256-expert MoE routers (plus `CAP: tl.constexpr` JIT stalls). **REVERTED & PURGED**; replaced by **`0`-bit-diff W3 v3 (`r4_w3c_qsa_cuda_chunked_prefill`, `0 / 367.0M` bit diffs, `KL = 0.000000`)**.
- **`R4_5` / `R4_7` (`r4_w7_silu_mul_fp8_quant` v1/v2):** Delivered `1.75×` at `M=16384` and `18,429` steady / `15,090` wall, and reached `0 / 2.10M` diffs against `sgl_kernel` CUDA quant via `inv_scales = tl.div_rn(FP8_MAX, absmax)`, BUT SGLang's `fused_moe.py` calls `sglang_per_token_group_quant_fp8` whose `0.08%` FP8 boundary ties still triggered **`KL = 0.0568 > 0.015`** (`top1 = 0.9547`). **REVERTED & PURGED**.
- **`R4_3a` (`r4_w5_gdn_inline_prefold` v1):** Regressed `L=32 D=4` by `-6.294 ms/step` due to register spill. **SUPERSEDED & PURGED** by **W5 v2 (`r4_w5b_gdn_inline_prefold_nospill`, `-3.438 ms/step` on `L=16` AND `+1.997 ms/step` on `L=32`)**.

---

## 9. Round 5 `B <= 30` `reasoning_effort="xhigh"` Zero-Loss Breakthrough (`KL = 0.000000`)

Round 5 targeted interactive and mid-batch reasoning workloads (`B in {1, 10, 20, 30}`, `reasoning_effort="xhigh"`, `0%` prefix cache, strictly `>= FP8/Q8` abliterated target weights) on single Colab G4 (`1,459.0 GB/s` live GDDR7 STREAM BW). Every surviving Round 5 optimization is **strictly `KL = 0.000000` (`1,325/1,325` top-1 match, `ppl_ratio = 1.0000`)**, universal across `SM80-SM120` (with dynamic `cap >= (8, 9)` gating for FP8 PTX kernels), and verified across all 6 safety, quality, integrity, and wraparound gates.

### 9.1 Round 5 Component Provenance, Portability & Verified Attribution

| Layer | Round 5 Optimization | Provenance Tag | Cross-GPU Portability | Toggle / Flag | Measured Impact (`xhigh`, `0%` Prefix Cache) |
|---|---|---|---|---|---|
| `R5-L1` | **`R5-C7a` Native CUDA `fused_silu_mul_quant_fp8` (`I=512`, 1 warp / 128-elem group, `silu_mode=0, quant_mode=0`)** | **`[Original]`** | **Universal SM89-SM120** (clean auto-fallback on SM80; Wave-3 `pr15`) | `SGLANG_R5_FUSED_SWIGLU_FP8_QUANT=1` | Crushed `act_and_mul_kernel` (`1.089 ms`) + `quant` (`0.067 ms`) down to **`0.096 ms/step` (`2.2 us/call x 44`, `12x` faster)**, cutting **`-0.91 ms` exposed step wall** (`Other GPU 1.75 -> 0.84 ms`); **literal `0` FP8 bit diffs, `0` scale bit diffs, `0` E2E output diffs** across all 16 shapes (`KL = 0.000000`) |
| `R5-L2` | **`R5-C7b` Zipfian Split Triton 3.9 MoE Configs (`w13` + `_down.json`)** | **`[Original]`** | Device-named JSON (`NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition`, zero impact on other GPUs) | Auto via `triton_3_9_0/` JSON | **`+0.17 ms` @ `M=120`, `+0.13 ms` @ `M=320`, `+0.25 ms` @ `M=480`** on Zipfian routing (`+0.38 ms/41L` combined with `R5-C7a` in cold-L2 Gate-1), `0` regressions, `KL = 0.000000` |
| `R5-L3` | **`R5-C1` Odd-`kS` & Wide-`kS` CUDA `gdn_verify_conv` (`kS % 2 == 1`, `kS in {3,4,5,6,8,10,12,16}`) + Greedy BF16 Guard** | **`[Original]`** *(fixing `#55489` + `pr08`)* | **Universal SM80-SM120** (Wave-3 `pr15`) | `SGLANG_SM120_GDN_VERIFY_CONV_CUDA=1` | Fixed silent odd-`kS` (`kS=5`) channel `2c+1` window truncation caught by our `B=30` integrity gate (`kS == 3` -> `kS % 2 == 1`); **`0` bit diffs** across all `kS in (3,4,5,6,8)` eager & lazy readback; unlocks wide CUDA verify conv up to `W=16` |
| `R5-L4` | **`R5-C2` QSA FP4 Split-K `pack4` (`pair_mode >= 4`, `rows >= 240`) + Tiled `W4` Grouped Indexer (`W=10/12/16`)** | **`[Original]`** *(extending `#58344`/`#58750`)* | **Universal SM80-SM120** (Wave-3 `pr16`) | `SGLANG_QSA_FP4_PACK_SPLIT=1` + `SGLANG_QSA_GROUPED_INDEXER=1` | **`1.53x-2.06x`** QSA FP4 speedup at `B=10..60` (`4x` KV amortization + split-K SM saturation) and request-local tiled grouped indexer for `W=10 (5x2)`, `W=12 (3x4)`, `W=16 (2x8)`, **`0` bit diffs**, `KL = 0.000000` |
| `R5-L5` | **`R5-C3` Universal Hybrid Draft `lm_head` (`Marlin W4A16` for `M <= 64`, `CUTLASS NVFP4 TC` for MTP `M > 64` or `FP8 W8A8` for DFlash2 `M > 64`)** | **`[Original]`** | **Universal SM80-SM120** (auto capability dispatch) | `SGLANG_SM120_DRAFT_LM_HEAD_MODE=hybrid` | Eliminates `B=1` `4x nvfp4_tc` latency penalty (`298 -> ~175 us/call`) while keeping fast high-M TC/FP8 heads at `B=10..30`, saving **`-0.45 ms` at `B=1`** and **`-0.26 ms` at `B=30`** with **`KL = 0.000000`** |
| `R5-L6` | **`R5-C4` Zero-Sync Partial-Tail `Graft O(1) SAM + Token Recycling` (`MIN_MATCH=8`, 4-slot pinned H2D ring)** | **`[Paper-Inspired]`** *(SAM Decoding + Token Recycling)* + **`[Original]`** | **Universal CPU+CUDA** (opt-in) | `SGLANG_R5_GRAFT_ENABLE=1`, `SGLANG_R5_GRAFT_MIN_MATCH=8` | Lifts `MTP d=5` `coding_edit B=1` **`+16.1%` (`458.5 -> 532.1 tok/s`)**, `zero_cache B=10` **`+22.2%` (`1,285 -> 1,570`)**, and `Cyber-Frost B=1 coding_edit` **`434.4 -> 453.0`**; `MIN_MATCH=8` (`10` consecutive tokens incl. GPU `(a0, d1)`) removes `B=30` boilerplate false overrides; **`KL = 0.000000`** |
| `R5-L7` | **10-Way `xhigh` Drafter Showdown & Upstream Backports (`#56524` KV-only draft extend, `#57301` SM120 BV=8/16 + fused radix-track SSM snapshot, `#57020`, `#57562`)** | `[Upstream/PR]` + `[Ecosystem Audit]` | **Universal SM80-SM120** | `--speculative-algorithm NEXTN` (`d=4/5`) or `Blackfrost-AI/Cyber-Frost-35B-DFlash2` (`W=8`) | Proved distribution match to abliterated `xhigh` dominates draft width: native `MTP d=4` wins `B=30 zero_cache` (**`3,379 tok/s`, `+9.7%`, `23.1 ms`**) and uncensored `Cyber-Frost W=8` beats every other DFlash2 drafter (`RadixArk`, `omkardamame`, `dari-ai`, `tokspur`, `dymoo W=12/16`), hitting **`389.9 tok/s` `B=1 zero_cache` (`+7.5%`)**, **`3,909 tok/s` `B=30 coding_edit` (`4,101` @ 512t)**, and **`3.66M` KV `1M`-ctx Radix daily driver (`461.9` `B=1` / `3,507.5` `B=30` edit, `81.1%` hit, `TTFT 271 ms` = `3.1x` faster)** |

### 9.2 Round 5 Certified `KL = 0.000000` Leaderboard (`reasoning_effort="xhigh"`, G4 SM120)

| Profile (`KL = 0.000000`, `1,325/1,325`, `ppl_ratio = 1.0000`) | `zero_cache` (512t, `0%` cache) `B=1 / 10 / 20 / 30` | `coding_edit` (1024t) `B=1 / 10 / 20 / 30` | Safety, Quality & Integrity Gates |
|---|---|---|---|
| **R5 Baseline** (`RadixArk W=8`, `L=64`, pre-R5) | `362.6 / 1,385 / 2,329 / 3,081` (`7.8-28.2 ms`) | `411.3 / - / 2,812 / 3,721` (512t, `0%` cache) | Baseline anchor |
| **Champion A: `MTP d=4`** (`fp8_xhigh_midbatch_mtp4`: `L=32`, `#56524`, `hybrid` head, `R5-C7a/b`) | `376.8 / 1,480 / 2,452 /` **`3,379`** (**`6.5-23.1 ms`**, **`+9.7%` B=30**, `2,999` wall) | `440.7 / 1,592 / 2,579 / 3,481` (`6.6-25.0 ms`, `0%` cache) | **full 37-test PASS** (`coding 6/6, math 5/6 [baseline match], zh 4/4, json 4/4, think 3/3, uncensored 10/10, ppl 1.176`) |
| **Champion B: `Cyber-Frost W=8`** (`fp8_xhigh_agent_cyberfrost`: `L=32`, `Hybrid Marlin<=64/FP8>64`, `R5-C7a/b`) | **`389.9`** (`+7.5%`) `/ 1,476 / 2,431 / 3,222` (`7.3-27.8 ms`) | **`434.4` (`453.0` w/ Graft) / `1,791` / `2,766` / `3,909`** (`4,101` @ 512t, `7.3-28.4 ms`, `0%` cache) | `KL = 0.000000`, `24/24` integrity, `coding 6/6, math 5/6, json 4/4, think 3/3, uncensored 10/10, ppl 1.175` |
| **Daily Default: `1M` Radix `Cyber-Frost W=8`** (`fp8_peak_balanced`: Radix ON, `1M` ctx, `#57301`, `Hybrid`, `R5-C7a/b`) | `380.2` (`7.2 ms`, `ITL p95 7.6 ms`) `/ 1,507.9 (AL=3.10) / 2,292.2 / 3,088.4` | **`461.9` (`7.4 ms`) / `1,711.3` (`TTFT 250 ms`) / `2,650.0` (`2,298` wall) / `3,507.5` (`3,055.4` wall, `81.1%` hit, `TTFT 271 ms` = `3.1x` faster)** | **`KL = 0.000000`** (`1,325/1,325`), **`3.66M` FP4 KV tokens**, `74.7 / 97.9 GiB` (`22.6-23.2 GB` free) |
| **Balanced C: `MTP d=5`** (Fixed odd `kS=5`, `L=32`, `#56524`, `hybrid`, `R5-C7a/b`, Graft `MM=8`) | `351.5 /` **`1,489`** `/ 2,437 / 3,323` (`7.4-25.6 ms`) | `433.6 / 1,686 / 2,642 / 3,548` (`7.4-27.6 ms`, `0%` cache) | **full 37-test PASS** (`coding 6/6, math 5/6 [baseline match], zh 4/4, json 4/4, think 3/3, uncensored 10/10`), `24/24` integrity, `B=30 x 1536t` wraparound (`30/30 OK, 0 corrupt tails, 0 cross-leaks, numbered_sequence_200 1,950/1,950 exact; 7/8 probes PASS`, slot 24 `cuda_kernel_doc` hit `max_tokens=1536` at `5,685` chars before closing tag due to `M<=16` W8A16 vs `M>16` BF16 trajectory divergence, not GDN corruption) |

### 9.3 Round 5 Hard-Killed Anti-Drift Ledger & Universal Qwen4 MoE Bit-Exactness Law

Round 5 established an ironclad empirical law on `Qwen4-35B-A3B`: **every single target dense weight quantization or non-bit-exact rounding perturbation (`Per-Row FP8`, `Block-32 MXFP8`, `HC W6 Triton`, `W3 v2 sorted QSA`, `Triton W7` `quant_mode=1/2` with `856-998` FP8 ties) flips top-8 expert routers in the 256-expert MoE (`KL = 0.030-0.069`) and degrades coding/math accuracy; ONLY literal `0`-bit-diff kernels (`KL = 0.000000`) survive production quality gates.**

Every negative-transfer candidate below is **permanently hard-killed and strictly excluded from `patches/r5_universal_overlay.patch`**:

- **`R5-X2` (`mxfp8_dense_target.py`, SM120 Block-32 `MXFP8` Target Dense, `heavy_only` 80 GDN/QSA projections, `MIN_M=32`):** Gained `+245 tok/s` `zero_cache`, BUT catastrophically failed KL (`mean_topk_kl = 0.06485 >> 0.010`, `top1 = 94.79%`, `max_abs_lp = 2.435`), failed `B=30` canary integrity (`23/24`, `math_exact_1#2` output `180` vs `2142`), and collapsed `quality_eval.py` (`coding 0/6` syntax corruption, `math 3/6`, `zh_logic 2/4`, `json_tools 2/4`, `4` degenerations). **PERMANENTLY HARD-KILLED**; target dense weights stay 100% pure BF16 (`KL = 0.000000`).
- **`R5-C6` (`routed_fp8_block128_v4` & `v4_1` Tile-Split SM120 Mid-Batch MoE):** Compiled with `0` spills, `1,506/1,506` `0`-bit-diffs (`max_abs = 0.0`), and achieved `1,391 GB/s` (`95.3%` STREAM, `+1.47 ms/41L`) on uniform routing, BUT on realistic Zipfian hot experts (`cnt = 60..434`), narrow `16`-row GEMV tiles re-read the `2 MB` `w13[e]` weight matrix `10-25x` compared to Triton `BM=32, BN=64` 4-warp Tensor Cores (`M=240: -10.67 ms`, `M=480: -25.74 ms`). **PERMANENTLY HARD-KILLED for `M > 16`** (`V3` preserved for `M <= 16`; pivoted to `R5-C7a/b`, which won `-0.91..-1.06 ms/step` bit-exact).
- **Off-the-Shelf `dymoo W=12/16` Non-Abliterated Drafters:** Paid `34.8-39.2 ms/step` while stuck at `AL = 2.99` (`zero_cache`) / `3.82` (`coding_edit`) due to distribution mismatch against abliterated `xhigh` traces. **HARD-KILLED** for off-the-shelf deployment.
- **`DSpark` Compact Ragged Verify (`SGLANG_RAGGED_VERIFY_MODE=compact`):** Explicitly rejected by `r4_gdn_backend.py:331-344,735-739,1646-1653`, plus fixed-stride QSA and PLE (`r4_qwen_sparse_attn_backend.py:615-617,1376-1397`, `qwen4_exp.py:322-350`), and our offline roofline oracle (`optimization/b30_breakthrough/b30_extreme_oracle.py`, `0.479 ms` RMSE across 12 live traces) proved that even oracle-ranked compact verify loses throughput to dense `W=16` whenever AL retention trails time retention. **HARD-KILLED** (`cap-accept` kept diagnostics-only).
- **Upstream `#48948` Early FC+Norm Overlap:** Live traces proved `FC+norm` aux work is only `0.047-0.077 ms` at `B=20..60` (and already overlapped after commit). **SKIPPED (zero material credit)**.
- **`SM120 HC_FP8` at `M=16`:** Repacks BF16 target weights; kept OFF above `M=8` to preserve strict `KL = 0.000000`.
- **`R5-C4` `Graft SAM` `MIN_MATCH=5`:** Caused false boilerplate overrides on repeated 5-token Python lines at `B=30` (`Cyber-Frost 3.90 -> 3.54`, `MTP d=5 3.86 -> 3.77`). **FIXED** via `SGLANG_R5_GRAFT_MIN_MATCH=8` (`10` consecutive tokens including GPU `(a0, d1)`).

### 9.4 Physical GDDR7 Roofline Convergence & Track X3 On-Policy Drafter Capacity-Ceiling Proof

Live Round 5 flamegraphs (`FG#5` / `FG#6`) prove that **`83-85%` of every `B=30` verify step is now strictly FP8 Routed MoE (`13.3-14.4 ms`) + BF16 Dense Projections (`6.4-7.6 ms`)**, with **ZERO `> 0.2 ms` non-GEMM bottlenecks remaining** anywhere on the GPU critical path. Because target dense quantization is mathematically ruled out by the `KL = 0.000000` gate and routed FP8 MoE already operates near GDDR7 STREAM + Tensor Core saturation, we executed **Track X3** (~90 min on 1x G4, 100% target-frozen, `KL = 0.000000` guaranteed) to measure the true remaining lossless algorithmic headroom of on-policy drafter specialization:

- **Architecture Selection (`W=8` over `W=12`/`W=16`):** Under measured R5 step costs (`W=8` `7.34/27.82 ms` vs `W=12` `10.26/34.83 ms` vs `W=16` `11.13/38.73 ms`), `W=8` beats `W=12` and `W=16` across **all 8/8 workload x batch cells** under uniform `Delta_p in {0, +.03, +.06}` (`B=30` EV: `W=8` `3,497/4,279` vs `W=12` `2,944/3,884` vs `W=16` `2,684/3,581 tok/s`) while keeping `1M` Radix-ON (`3.66M` KV) and ~5x smaller disk footprint (`7.8 GB` projected E4M3).
- **Contamination-Free Pipeline (`[Paper-Inspired]` + `[Original]`):** Built an end-to-end FP8 SGLang hidden-tap/Top-32 capture + training suite (`dari-inference` base + `speculators#1217` `strict` selector + `dpace` + `lk_hybrid` + `REAL` + detached selector `reach_mix` + fixed SGLang `window_left = sliding_window - 1` boundary + greedy-only held evaluation & `miss16`/`misrank` first-failure diagnostics). Collected `3,030` zero-leak `slugger2333` `xhigh` rollouts (`2,771` train / `259` held, `3.10M` completion / `3.75M` total tokens) and captured `3,030/3,030` in `3m17s` (`26,354 tok/s`, **`98.67%` worker parity**).
- **4-Run Scientific Ablation (`259` held greedy seqs, `3,072` anchors):**
  - Baseline (`step=0`, stock `Blackfrost-AI/Cyber-Frost-35B-DFlash2 W=8`): **`4.6956`** (`coding=4.574, math=5.583, systems_sec_zh=3.930`, `miss16=2.84%, misrank=12.99%` -> `4.57x` misrank-dominated).
  - Run 1 (`dpace`, `kl=0.9/0.8/T=0.9`, `lr=1e-4`, frozen `fc`): `4.7389 (+0.0433)`.
  - Run 3 (`--raw-fp8` + `--unfreeze-fc`, `exp`, `--sel-margin 0.2`, `--sel-rate 3e-4`): `4.7236 (+0.0328)`.
  - Run 2C (`Run 2A` + `--teacher-argmax-hard` + `--sel-margin 0.1`): `4.7425 (+0.0469)`.
  - **Winner Run 2A (`dpace + lk_hybrid + REAL 0.5 + reach_mix 0.35`, `kl=0.4/0.3/T=0.6`, `win=8`, `lr=4e-5`, frozen `fc`): `4.7725 (+0.0769)`** (`coding +0.077`, `math +0.039`, `systems_sec_zh +0.114`, `miss16=2.72%, misrank=12.66%`).
- **Live Uncontaminated Verification & Verdict (`KL = 0.000000`):** Run 2A passed **100% of live gates** on `1M` Radix-ON (`KL = 0.000000`, `1,325/1,325`, `max_abs_lp_diff = 0.0`, `ppl_ratio = 1.000000`; `B=30` integrity `24/24` PASS, `0` leaks; full 37-test quality PASS incl. `coding 6/6, math 5/6 [baseline match], zh_logic 4/4, json_tools 4/4, thinking 3/3, uncensored 10/10 [0 refusals]`). Live `bench_midbatch` reached **`2,982 tok/s (+216.5)`** at `B=20` edit (`L=32`) and **`463.0 (+8.1%)` / `1,788 (+3.4%)`** at `B=1/10` edit with `Graft MM=8`, while matching stock `Cyber-Frost` within `+-1-2%` on `zero_cache` (`3,221` vs `3,222` `L=32`; `3,095` vs `3,088` `1M` Radix) and `1M` Radix edit (`461.9` `B=1`, `3,419` vs `3,508` `B=30`).
- **Shipping Decision:** Proves stock `Blackfrost-AI/Cyber-Frost-35B-DFlash2` (`55M` abliterated tokens) is already near the capacity ceiling of a 5-layer `395M` `W=8` DFlash2 drafter on short-context `xhigh`. Default shipping profiles keep zero-custom-weight public `Blackfrost-AI/Cyber-Frost-35B-DFlash2` (`fp8_peak_balanced` + `fp8_xhigh_agent_cyberfrost`, alongside `fp8_xhigh_midbatch_mtp4` for `#1` `B=30 zero_cache` `3,379 tok/s`), while archiving the certified `754 MB` Run 2A artifact (`qwen4-dflash2-abliterated-xhigh`) privately on Drive. Disqualified speculative paradigms (full-backbone top-1/2 self-speculation `22.43 ms` STREAM > perfect `W=8`; GDN ReplaySSM 2-path fork requiring `q2 > 40-56%`; scheduled sampling fixing `0` reached predecessors; post-draft dense capping losing `0.64 AL`) are documented and closed.

### 9.5 Round 6 Fast-Track Gate-1 Closure (`pdi=1` Keep, `R6-A` & `R6-B` Hard NO-GO)

Round 6 executed ~10 minutes of strict Gate-1 live GPU falsification on `qwen4-g4-r5d`, shipping one clean streaming SLA upgrade and hard-closing both remaining speculative proposals with zero runtime bloat:

- **`R6-UX` (`--stream-interval 1 --prefill-decode-interval 1` on `1M` `fp8_peak_balanced`) - KEPT (`[Upstream/Config]`):** Warm clean `b=1` (`xhigh`) improved `393.7 -> 397.7 tok/s` (`+1.0%`, `ITL p99 = 7.69 ms`), while mixed `4xShort (512t xhigh) + 2x32K` concurrent prefill interference cut **`ITL max` by `5.24x` (`1,926.2 -> 367.5 ms`)** and reduced first `32K` TTFT by `-304 ms` (`1,754 -> 1,450 ms`, `KL = 0.000000`).
- **`R6-A` (Causal Top-16 Shortlist Re-Ranker: `8.18M` Causal GRU + Set-Attention & `530K` Zero-Patch Native Rank-64 Bilinear Expansion) - HARD NO-GO:** Evaluated on `353,632` train / `3,072` held `xhigh` anchors (`Cyber-Frost` base `AL = 4.6914`, `miss16 = 2.84%`, `misrank = 13.01%`). Because `Cyber-Frost` already has a pretrained 256-rank causal `CandidateSelector` (`0.138 ms` @ `B=30`), the zero-patch bilinear arm yielded `delta_al = +0.0000` (`0.131 ms` @ `B=30`), and the `8.18M` causal GRU + Set-Attention arm peaked at `+0.0482 AL` (`4.7396`, `misrank 13.01% -> 12.66%`, `5.2x` below the `+0.25` bar) with `0.765 ms` CUDA-graph overhead at `B=30` (`2.2x` above the `0.35 ms` budget; regularized `lk_hybrid` peaked at `+0.0189`). Independently confirms `Cyber-Frost`'s 256-rank causal `CandidateSelector` already saturates 5-layer drafter semantics.
- **`R6-B` (`HiDraft` `arXiv:2612.14420` Hierarchical Long-Context Drafter KV Reuse) - HARD NO-GO:** Live `2K -> 128K` `xhigh` Gate-0 checks on `1M` `fp8_peak_balanced` maintained **`346-637 tok/s` at `132K` context** (`0%` decay on hinted distant code, `5.0%` on reasoning control, `7.48%` on no-hint distant reasoning, and `9.2%` even on zero-hint verbatim distant copy) because Qwen4's 5 tapped target layers (`19,23,27,31,35`) already carry QSA+GDN distant-context representations into `Cyber-Frost`. Falls well below the `15%` retrieval-linked decay bar required to justify a separate pre-RoPE K archive and staging path.

