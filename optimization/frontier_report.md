# Qwen4-35B-A3B G4 (SM120) — Global Multi-Island Optimization Frontier & Search Archive

> **Updated (UTC):** `2026-12-16 10:55:06` | **Ingested Runs:** `69` | **Live GDDR7 BW:** `1459 GB/s`
> **Constraints:** Target weights strictly `>= FP8/Q8`, ZERO quality / uncensored degradation (`quality_eval.py PASS`).

## 1. NSGA-II Feasible Pareto Front (Rank 0 — FP8)

| Iter | Label | Island | Realistic b=1 Mean (Peak) | Batch Peak (b=32 / b=64) | TTFT (ms) | p95 cITL (ms) | VRAM (GiB) | Quality | Crowding |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|
| 23 | `final_frozen_peak_g4_localhost` | A | **613.9 (828.0)** | 2065 / 2740 | 39.7 | 7.42 | 68.35 | PASS | ∞ |
| 21 | `iter21_cand02_hc_fp8_cand01_fp8_v3` | A | **578.4 (802.1)** | 2050 / 2731 | 38.9 | 7.47 | 68.35 | PASS | 1.51 |
| 17 | `iter17_ple_pcie5_fp8_w8a16_v3_fa4` | C | **554.8 (799.7)** | 2014 / 2723 | 39.2 | 7.71 | 68.29 | PASS | 1.47 |
| 22 | `iter22_ablation_pure_upstream_control` | D | **459.7 (635.9)** | 2004 / 2713 | 40.7 | 9.51 | 68.21 | UNMEASURED | ∞ |
| 4 | `iter4_dflash2_yhfgyyf_fp8_bf16kv` | B | **362.2 (477.7)** | 1860 | 38.9 | 11.23 | 92.76 | PASS | ∞ |

### Rejected / Infeasible Candidates (Negative-Transfer Guard)
- **`iter1_cg_bf16kv_nospec`** (Iter 1, Island D, FP8): `FAIL` — `math regressed: 0.667 < baseline 0.833`
- **`iter10_incoai_dflash2_v3_mem074`** (Iter 10, Island B, FP8): `FAIL` — `zh_logic regressed: 0.500 < baseline 1.000`
- **`iter13_bf16_heretic_v3_fa4_ring`** (Iter 13, Island D, BF16): `FAIL` — `Degeneration detected in 1 outputs`
- **`r3_5a_nospec_r3m1_moe`** (Iter 101, Island E, FP8): `FAIL` — `topk_kl 0.06938 > 0.015; top1_match_rate 0.9562 < 0.96; mean_abs_lp_diff 0.11364 > 0.04`
- **`r3_5e_mtp3_r3m1`** (Iter 103, Island E, FP8): `FAIL` — `topk_kl 0.06938 > 0.015; top1_match_rate 0.9562 < 0.96; mean_abs_lp_diff 0.11364 > 0.04`
- **`R3_19a_P2_Dont_do_it`** (Iter 222, Island E, FP8): `FAIL` — ``
- **`R4_2_w3g1_P3_Cheaper`** (Iter 230, Island E, FP8): `FAIL` — ``
- **`R4_4a_P3/P1_Dont_do_it_again`** (Iter 234, Island E, FP8): `FAIL` — `FAIL(0.0512)`
- **`R4_4b_P3/P5_Do_it_less`** (Iter 235, Island E, FP8): `FAIL` — `FAIL(0.0303)`
- **`R4_5_P3/P1_Dont_do_it_again`** (Iter 237, Island E, FP8): `FAIL` — `FAIL(0.0575)`

## 2. MAP-Elites Behavioral Niche Champions

| Niche (Workload × VRAM Tier) | Champion Label | Island | Niche Score | b=1 Mean | Batch Peak | VRAM (GiB) |
|---|---|---|---:|---:|---:|---:|
| `high_batch_b32__vram_65_80g` | `iter16b_fp8_w8a16_full_100pct` | A | **2097.78** | 551.19 | 2097.78 | 75.97 |
| `high_batch_b32__vram_gt80g` | `iter23_anchor_r3` | E | **3517.01** | - | 4757.77 | - |
| `high_batch_b64__vram_65_80g` | `final_frozen_peak_g4_localhost` | A | **2739.98** | 613.94 | 2739.98 | 68.35 |
| `high_batch_b64__vram_gt80g` | `iter23_anchor_r3` | E | **4757.77** | - | 4757.77 | - |
| `high_batch_peak_5k__vram_65_80g` | `final_frozen_peak_g4_localhost` | A | **2739.98** | 613.94 | 2739.98 | 68.35 |
| `high_batch_peak_5k__vram_gt80g` | `R4_6_P3/P5/P1_Dont_do_it_again` | E | **28079.6** | - | 28079.6 | - |
| `long_ctx_32k__vram_65_80g` | `iter16b_fp8_w8a16_full_100pct` | A | **408.39** | 551.19 | 2097.78 | 75.97 |
| `long_ctx_32k__vram_gt80g` | `iter12a_fa4_sm120_ring_v3_mem074` | A | **322.35** | 469.47 | 2022.9 | 84.41 |
| `low_itl_p95__vram_65_80g` | `final_frozen_peak_g4_localhost` | A | **134.68** | 613.94 | 2739.98 | 68.35 |
| `low_itl_p95__vram_gt80g` | `iter2_mtp3_bf16kv` | B | **114.72** | - | 1974.82 | 89.77 |
| `solo_b1_mean__vram_65_80g` | `final_frozen_peak_g4_localhost` | A | **613.94** | 613.94 | 2739.98 | 68.35 |
| `solo_b1_mean__vram_gt80g` | `final_frozen_peak_mac_ssh_tunnel` | D | **586.38** | 586.38 | 1841.58 | - |
| `solo_b1_peak__vram_65_80g` | `iter20_bs10_post_fp8_cand01` | B | **844.27** | 574.48 | 1914.06 | 69.19 |
| `solo_b1_peak__vram_gt80g` | `final_frozen_peak_mac_ssh_tunnel` | D | **817.8** | 586.38 | 1841.58 | - |

## 3. SM120 Physics Roofline & Saturation Diagnosis (Escape Local Optima!)

| Component | Exposed (us) | Share | Est. Bytes (GB) | Achieved BW | Saturated? | Escape Basin |
|---|---:|---:|---:|---:|---|---|
| `MoE_V3_routed_fp8` | 2708.9 | 29.7% | 4.780 | 99.3% | **YES (99%+)** | Hardware BW-saturated (99.3% STREAM)! Escape ONLY via Island B higher AL per M=8 pass (GPU Suffix Hybrid / W=8 Tree). |
| `sm120_pdl_gemv_bf16_dense` | 1940.2 | 21.3% | 2.910 | 102.8% | No | Online >=FP8 W8A16 quantization cuts bytes 2x (2.91->1.46 GB -> -0.95 to -1.10 ms). IN FLIGHT by @kernel-opt. |
| `HC_mix_boundary_bf16` | 1162.9 | 12.7% | 0.711 | 41.9% | No | ONLY 41.9% BW! 244 launches + 65-CTA underutilization + BF16 weights -> FP8 W8A16 + repacked contiguous up + 129-CTA down cuts 1.163ms -> ~0.40ms (-0.75 ms)! |
| `Target_BF16_lm_head` | 678.6 | 7.4% | 1.017 | 102.7% | No | Online FP8 W8A16 (strict quality gate) cuts 1.017->0.509 GB (-0.33 ms). IN FLIGHT by @kernel-opt. |
| `Draft_5L_BF16_and_Misc` | 1734.4 | 19.0% | 1.250 | 49.4% | No | Draft FP8 (in-flight) or NVFP4 Marlin (100% lossless via target verify -> -0.35 to -0.55 ms) + GDN/QSA micro-optimizations. |
| `Host_Dispatch_and_Glue_Overhead` | 905.0 | 9.9% | 0.000 | 0.0% | No | 100% BIT-EXACT WIN: FlashAttentionBackend.glue_draft_metadata() + 8 hidden SGLang DFlash OPT env flags -> -0.45 to -0.75 ms! |

## 4. Contextual UCB1 Island Controller & Stagnation Detector

| Island | Trials | Best b=1 | Stagnated? | Roofline Prior | UCB Score |
|---|---:|---:|---|---:|---:|
| **C** (Island C: Chinese-Lab Paper & OSS Breakthroughs) | 1 | 554.82 | No | 0.65 | **0.9776** |
| **D** (Island D: Multi-Objective Pareto Runtime & Memory Search) | 7 | 586.38 | No | 0.72 | **0.9291** |
| **B** (Island B: Speculative Decoding & Algorithmic Escape) | 11 | 574.48 | No | 0.82 | **0.7354** |
| **E** (Island E (R3-5): >5,000 tok/s SM120 Tensor Core High-Concurrency) | 38 | - | No | 0.99 | **0.6339** |
| **A** (Island A: Bandwidth, >=FP8 Quant & Kernel Synthesis) | 11 | 613.94 | No | 0.55 | **0.5499** |

## 5. Ranked Orthogonal Next-Batch Mutation Queue (Zero GPU Duplication)

| Priority | ID | Island | Gen (/5) | Status | Risk | Effort | Est. Step Δ (ms) | Est. b=1 Δ | Est. Batch Δ | VRAM Δ | UCB | Path |
|---:|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `P05_HIGH_BATCH_ADAPTIVE_W1_BYPASS_AND_TPE` | D | 5.0 | `READY_FOR_GPU` | `ZERO_BIT_EXACT` | 15m | +0.00..+0.00 | +0%..+1% | +12%..+22% | +0.0 GiB | **22.93** | `optimization/round3_candidates/r3m2_high_batch_5k/` |
| 2 | `R3_AC_OFFLINE_ORACLE_WIDTH_AND_TREE_GATE` | B | 4.5 | `READY_FOR_GPU` | `LOSSLESS_VERIFY` | 10m | -0.40..+0.20 | +4%..+18% | +0%..+5% | +0.0 GiB | **21.72** | `optimization/round3_candidates/r3ac_offline_oracle_gate/` |
| 3 | `R3_M2_HIGH_BATCH_5K_AND_TMA_MOE` | E | 5.0 | `VERIFIED_WIN` | `ZERO_BIT_EXACT` | 25m | -7.00..-4.00 | +0%..+0% | +40%..+100% | +12.0 GiB | **52.67** | `optimization/round3_candidates/r3m2_high_batch_5k/` |
| 4 | `P02_PCIE_GEN5_PLE_OFFLOAD_AB` | C | 4.0 | `COMPLETED` | `ZERO_BIT_EXACT` | 10m | -0.03..+0.00 | +1%..+1% | +15%..+33% | -19.1 GiB | **46.01** | `optimization/candidates/cand01_host_free_glue_and_runtime_opts/ple_gen5_ab_spec.json` |
| 5 | `R3_BOMB1_QSA_FP4_SINGLEPASS` | E | 5.0 | `VERIFIED_WIN` | `ZERO_BIT_EXACT` | 10m | -24.50..-13.70 | +2%..+5% | +20%..+35% | -1.1 GiB | **40.35** | `experiments_b/qsa_fp4_sparse_decode_opt.py` |
| 6 | `R3_BOMB2B_GDN_LAZY_FOLD` | E | 5.0 | `VERIFIED_WIN` | `ZERO_BIT_EXACT` | 15m | -19.00..-9.20 | +0%..+0% | +18%..+35% | +4.5 GiB | **28.62** | `optimization/round3_candidates/r3_gdn_lazy_fold/` |
| 7 | `R3_BOMB2_GDN_PR55489_SM120` | E | 4.5 | `VERIFIED_WIN` | `ZERO_BIT_EXACT` | 15m | -9.50..-5.00 | +0%..+1% | +12%..+24% | -1.0 GiB | **21.46** | `optimization/round3_candidates/r3_gdn_commit_sm120/` |
| 8 | `P07_DENSE_AND_LMHEAD_FP8_W8A16_GEMV` | A | 4.0 | `COMPLETED` | `QUALITY_GATED_FP8` | 30m | -1.54..-1.54 | +18%..+18% | +2%..+2% | -0.1 GiB | **16.6** | `kernels/sm120_sprint2/sm120_pdl_fp8_w8a16_gemv.cuh` |
| 9 | `R3_P1_MTP3_D4_L32_BASIN` | E | 5.0 | `IN_FLIGHT_KERNEL_OPT` | `ZERO_BIT_EXACT` | 15m | -4.00..-3.50 | +0%..+0% | +6%..+15% | +0.0 GiB | **14.29** | `optimization/decision.tsv` |
| 10 | `P01_HOST_FREE_GLUE_AND_DFLASH_OPTS` | A | 4.0 | `COMPLETED` | `ZERO_BIT_EXACT` | 5m | -0.30..-0.25 | +2%..+2% | +3%..+4% | +0.0 GiB | **13.17** | `optimization/candidates/cand01_host_free_glue_and_runtime_opts/` |
| 11 | `R4_W3C_QSA_CUDA_CHUNKED_PREFILL` | E | 5.0 | `COMPLETED` | `ZERO_BIT_EXACT` | 25m | -190.00..-121.00 | +0%..+0% | +8%..+11% | +0.0 GiB | **11.57** | `optimization/round4_candidates/r4_w3c_qsa_cuda_chunked_prefill/` |
| 12 | `R3_P1_MTP2_GDN_BOOST` | E | 5.0 | `VERIFIED_WIN` | `ZERO_BIT_EXACT` | 10m | -2.60..-1.80 | +1%..+2% | +2%..+3% | +0.0 GiB | **10.19** | `optimization/round3_candidates/r3_p1_mtp2_gdn_boost/` |
| 13 | `R4_W6B_HC_L2_TILED_MIX_AUTO_NORM` | E | 5.0 | `COMPLETED` | `ZERO_BIT_EXACT` | 20m | -116.00..-100.00 | +0%..+0% | +5%..+7% | +0.0 GiB | **9.63** | `optimization/round4_candidates/r4_w6b_hc_l2_tiled_mix/` |
| 14 | `R3_P1_QSA_META_BOUND` | E | 5.0 | `VERIFIED_WIN` | `ZERO_BIT_EXACT` | 5m | -0.90..-0.85 | +0%..+1% | +2%..+2% | -0.3 GiB | **9.24** | `optimization/round3_candidates/r3_p1_qsa_meta_bound/` |
| 15 | `R3_P1_LAZY_CONV_COMMIT` | E | 5.0 | `VERIFIED_WIN` | `ZERO_BIT_EXACT` | 15m | -4.53..-2.50 | +0%..+2% | +3%..+3% | +0.0 GiB | **8.75** | `optimization/round3_candidates/r3_p1_lazy_conv_commit/` |
| 16 | `R3_CGRAPH_GREEDY_BF16_LOGITS` | E | 5.0 | `VERIFIED_WIN` | `ZERO_BIT_EXACT` | 20m | -4.25..-3.50 | +0%..+0% | +3%..+4% | -2.0 GiB | **8.73** | `patches/apply_r3_bf16_logits_buffer.py` |
| 17 | `R3_P1_DRAFT_LMHEAD_FAST` | E | 5.0 | `VERIFIED_WIN` | `ZERO_BIT_EXACT` | 10m | -2.28..-1.38 | +0%..+0% | +2%..+4% | -0.2 GiB | **8.46** | `optimization/round3_candidates/r3_p1_draft_lmhead_fast/` |
| 18 | `R4_W4_QSA_GROUPED_INDEXER` | E | 5.0 | `COMPLETED` | `ZERO_BIT_EXACT` | 30m | -1.24..-0.47 | +0%..+2% | +1%..+5% | +0.0 GiB | **7.74** | `optimization/round4_candidates/r4_w4_qsa_grouped_indexer/` |
| 19 | `R3_P1_HC_EARLY_GATE` | E | 5.0 | `VERIFIED_WIN` | `ZERO_BIT_EXACT` | 10m | -1.84..-1.84 | +0%..+0% | +2%..+2% | -0.0 GiB | **7.55** | `optimization/round3_candidates/r3_p1_hc_early_gate/` |
| 20 | `R4_W5B_GDN_INLINE_PREFOLD_V2` | E | 5.0 | `COMPLETED` | `ZERO_BIT_EXACT` | 45m | -3.44..-2.00 | +0%..+0% | +4%..+4% | +0.0 GiB | **7.17** | `optimization/round4_candidates/r4_w5b_gdn_inline_prefold_nospill/` |
| 21 | `R3_M1_SM120_FP8_ALL_M_DENSE` | E | 5.0 | `REJECTED_KL_AND_AL` | `QUALITY_GATED_FP8` | 20m | -3.00..-1.60 | +0%..+0% | +3%..+3% | +0.0 GiB | **7.03** | `optimization/round3_candidates/r3m1_sm120_fp8_all_m_dense/` |
| 22 | `P03_SM120_HC_BOUNDARY_FP8_W8A16` | A | 4.0 | `COMPLETED` | `QUALITY_GATED_FP8` | 20m | -0.18..-0.14 | +2%..+3% | +0%..+0% | +0.0 GiB | **6.55** | `kernels/sm120_hc_boundary_fp8.py` |
| 23 | `R3_B_DRAFT_5L_NVFP4` | B | 3.0 | `NO_GO_ROOFLINE` | `LOSSLESS_VERIFY` | 25m | -0.08..+0.00 | -1%..+1% | +0%..+0% | -0.1 GiB | **6.09** | `docs/ROUND3_GENERALIZABILITY_GATE.md` |
| 24 | `R3_P1_MOE_SILU_FP8_FUSE` | E | 5.0 | `DISCARDED_GATE1` | `ZERO_BIT_EXACT` | 5m | -0.19..-0.19 | +0%..+0% | +0%..+0% | +0.0 GiB | **5.5** | `optimization/round3_candidates/r3_p1_moe_silu_fp8_fuse/` |
| 25 | `R3_GDN_VERIFY_SM120_TUNE` | E | 5.0 | `MEASURED_CEILING` | `ZERO_BIT_EXACT` | 5m | -0.06..+0.00 | +0%..+0% | +0%..+0% | +0.0 GiB | **5.15** | `optimization/round3_candidates/r3_gdn_verify_sm120_tune/` |
| 26 | `R3_P1_HC_COMBINE_NORM_EXACT` | E | 5.0 | `DISCARDED_GATE1` | `ZERO_BIT_EXACT` | 10m | -0.02..+0.29 | +0%..+0% | +0%..+0% | +0.0 GiB | **5.07** | `optimization/round3_candidates/r3_p1_hc_combine_norm_exact/` |
| 27 | `R3_P1_HC_FUSE` | E | 5.0 | `REVERTED_KL` | `QUALITY_GATED_FP8` | 15m | -1.73..-1.73 | +0%..+0% | +0%..+0% | +0.0 GiB | **5.07** | `optimization/round3_candidates/r3_p1_hc_fuse/` |
| 28 | `R3_D1_SWAPAB_MOE_V4_B1` | A | 3.0 | `NO_GO_ROOFLINE` | `ZERO_BIT_EXACT` | 45m | +0.00..+0.00 | +0%..+0% | +0%..+0% | +0.0 GiB | **4.54** | `docs/ROUND3_GENERALIZABILITY_GATE.md` |
| 29 | `P04_GPU_SUFFIX_HYBRID_DRAFTER` | B | 4.0 | `REJECTED` | `ZERO_BIT_EXACT` | 30m | +0.01..+0.02 | -2%..-2% | -5%..-5% | +0.0 GiB | **1.52** | `optimization/candidates/cand03_gpu_suffix_hybrid_and_batch_bypass/` |

## 6. Island D — TPE Surrogate Recommended Runtime Points

| Rank | `mem_fraction` | `max_mamba` | `chunked_prefill` | `block_size` | `ple_gpu` | TPE EI Score |
|---:|---:|---:|---:|---:|---|---:|
| 1 | 0.84 | 512 | 8192 | 10 | False | **26.654** |
| 2 | 0.8 | 330 | 8192 | 10 | False | **9.541** |
| 3 | 0.68 | 512 | 8192 | 10 | False | **8.781** |
| 4 | 0.8 | 256 | 8192 | 10 | False | **5.902** |

## 7. Pre-Freeze Bloat-Purge Watchlist

- **`ALREADY_PURGED`** — `Round 4 discarded exploration dirs: r4_w3_qsa_fp4_paged_prefill, r4_w3b_qsa_bf16_tile_union, r4_w5_gdn_inline_prefold, r4_w6_hc_prefill_fusion, r4_w7_silu_mul_fp8_quant`: Superseded or failed strict KL=0.000000 gate (r4_w3 0.61x Gate-1, r4_w3b KL=0.0303 -> r4_w3c 0-diff, r4_w5 L=32 spill -> r4_w5b 0-diff, r4_w6 KL=0.0512 -> r4_w6b 0-diff, r4_w7 KL=0.0568). All logged permanently in decision.tsv.
- **`DELETE_BEFORE_FREEZE`** — `kernels/sm120_review/routed_fp8_block128_v2.cuh & V1/V2 dispatch paths`: Superseded by V3 (Iter 6 V2 regressed vs Iter 5; Iter 8 V3 won +20.3 tok/s).
- **`VERIFY_AND_PURGE_IF_UNUSED`** — `patches/pr55227_hc_fusion.patch (if unused or superseded by SM120 hc_boundary)`: PR #58344 already provides SM120 hc_boundary_sm120; PR #55227 targets SM100 gate-stream path.
- **`DEDUP_BEFORE_FREEZE`** — `patches/pr56441_dflash_lm_head.patch (duplicate of pr56441_on_pr58344.patch)`: Two PR #56441 patch files exist; keep only the single clean patch applied by deploy.sh.
- **`REMOVE_FROM_PROD_CONFIGS`** — `Rejected drafters: yhfgyyf-FP8 (Iter 4: 362 vs 393), incoai (Iter 10: zh_logic FAIL)`: Measured inferior or failed quality gate; remove from default launch_profiles.json.
- **`SEPARATE_DEV_FROM_DEPLOY`** — `kernels/sm120_review/probes.cu, check_codegen.py, check_layout.py, gpu_check.py (dev harnesses)`: Verify whether needed for unit-test reproducibility or move out of hot deploy upload.
- **`DELETE_BEFORE_FREEZE`** — `optimization/round3_candidates/r3m1_sm120_fp8_all_m_dense/`: Rejected in R3_01 & R3_03 (failed KL=0.0694, dropped AL -4.1%).
- **`DELETE_BEFORE_FREEZE`** — `optimization/round3_candidates/r3_p1_hc_combine_norm_exact/`: Discarded at Gate 1 (0 bit diffs PASS, but 1.002x cold / 0.935x real-L2; superseded by r3_p1_hc_early_gate).
- **`DELETE_BEFORE_FREEZE`** — `optimization/round3_candidates/r3_p1_hc_fuse/`: Reverted in R3_09 (failed KL=0.0540); superseded by 0-bit-diff CUDA r3_p1_hc_early_gate.
- **`DELETE_BEFORE_FREEZE`** — `optimization/round3_candidates/r3_p1_moe_silu_fp8_fuse/`: Discarded at Gate 1 (R3_12_g1: -0.188 ms < 1.0 ms due to L2-hot intermediate_cache2).
- **`DELETE_BEFORE_FREEZE`** — `optimization/round3_candidates/r3_p1_cgraph_greedy_logits/`: Superseded by patches/apply_r3_bf16_logits_buffer.py (R3_08, keeps sampled requests inside CUDA graphs).
- **`DELETE_BEFORE_FREEZE`** — `optimization/round3_candidates/r3_gdn_verify_sm120_tune/`: Measured ceiling (+0.06 ms; stock kernel already 1,143 GB/s live on SM120).
- **`DELETE_BEFORE_FREEZE`** — `optimization/round3_candidates/r3_qsa_fp4_singlepass/`: Superseded by experiments_b/qsa_fp4_sparse_decode_opt.py + upstream_prs/pr01*.
- **`DELETE_BEFORE_FREEZE`** — `optimization/round3_candidates/r3_vocab_chunked_greedy_lmhead/`: Superseded by R3_08 native BF16 GraphSharedOutput logits buffer (pr07); chunked BF16 microbench 5.99ms > 5.73ms stock.
- **`DELETE_BEFORE_FREEZE`** — `optimization/DECISION_ARCHIVE_DRAFT.md & optimization/generate_decision_archive.py`: v1 draft generator superseded by docs/OPTIMIZATION_DECISION_ARCHIVE.md.
- **`ALREADY_PURGED`** — `optimization/candidates/cand03_gpu_suffix_hybrid_and_batch_bypass/`: Rejected in Iter 19 (already removed).
