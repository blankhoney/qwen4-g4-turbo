# Upstream PR Package (`sgl-project/sglang`)

> **Scope & Portability Policy:** Only **universal cross-GPU algorithmic optimizations** (SM80-SM120 safe, dynamic hardware queries, zero single-GPU quirk hacks) plus pure SGLang device-named Triton config JSONs (`pr02`, zero runtime code) are packaged here. Every patch is verified bit-exact (`KL = 0.000000`), deduplicated against open upstream PRs, `ruff` + `git apply --check` clean, uses registered `Envs` flags (zero raw `os.getenv`) and `test/registered/` unit tests, and passed live SM120 GPU `pytest` (**`619 passed, 273 subtests passed, 0 failed`** across all 16 patches). SM120-only custom kernels live in [`../kernels/`](../kernels/) and are intentionally excluded from upstream PR submission.

See [`SUBMITTED_PRS.md`](SUBMITTED_PRS.md) for full Wave 1 + Wave 2 + Wave 3 submission details, branch names, and verification commands.

---

## Deduplication Audit (Already Open Upstream - Do NOT Duplicate)

| Topic | Existing Upstream PR | Action |
|---|---|---|
| `FlashAttentionBackend.glue_draft_metadata()` | `sgl-project/sglang#58408` | Not duplicated |
| RTX PRO 6000 Workstation `E=256, N=512` Triton 3.8.0 MoE JSONs | `sgl-project/sglang#55407` | Complementary **PR 02** ([`#58717`](https://github.com/sgl-project/sglang/pull/58717)) adds **`Server_Edition` + `Triton 3.9.0` (`M=16..16384`)** JSONs only |
| SM120 small-M `128x128` block-FP8 linear/MoE custom kernels | `sgl-project/sglang#56349`, `#56404` | Excluded from upstream PRs (kept as SM120-gated runtime appendix in `kernels/`) |
| GDN active-row commit + wide conv scatter + CUDA verify conv | `sgl-project/sglang#55489` | Not duplicated; **PR 08** stacks cleanly on `#55489` with `kS=3` + opt-in lazy conv-state commit |
| QSA grouped verify MQA decode (`d == 4`, `score_heads == 4`) | `sgl-project/sglang#58030` | **PR 10** ([`#58750`](https://github.com/sgl-project/sglang/pull/58750)) cites `#58030` and generalizes to `d in {2,3,4,8}`, arbitrary `score_heads`, padded rows, dynamic split-K, and SM80–SM120 |
| QSA top-k v2 CUDA kernel | `sgl-project/sglang#58151` | Not duplicated (consumed directly from upstream PR `#58151`) |
| FlashInfer skewed multi-seq GDN CP (D2H inside FlashInfer) | `flashinfer-ai/flashinfer#10741` (closed won't-fix) | **PR 14** ([`#58751`](https://github.com/sgl-project/sglang/pull/58751)) implements the maintainer-recommended caller-side SM-aware dispatch in SGLang with zero D2H sync |

---

## Wave 1 - Universal Cross-GPU PRs (Live & Verified on SM120 GPU, `229 passed`)

| # | Directory | Target Base | Portability | Upstream Status | Summary |
|---|---|---|---|---|---|
| **PR 06** | [`pr06_sglang_qsa_bound_graph_row_metadata/`](pr06_sglang_qsa_bound_graph_row_metadata/PR_DRAFT.md) | `origin/main` (`8457f1b3`) | Universal CUDA/ROCm (`_num_sms`) | **OPEN:** [`sgl-project/sglang#58711`](https://github.com/sgl-project/sglang/pull/58711) (`14 passed`) | Bounds QSA CUDA-graph page-table copies to `active_pages = ceil(seq_len / FULL_PAGE)` with adaptive `_page_grid` (`67,584 -> 2,112` CTAs, `0.922 -> <0.05 ms/step`, zero `b=1` long-context regression) |
| **PR 07** | [`pr07_sglang_bf16_graph_logits_buffer/`](pr07_sglang_bf16_graph_logits_buffer/PR_DRAFT.md) | `origin/main` (`8457f1b3`) | Universal CUDA BF16 (`SM80+`) | **OPEN:** [`sgl-project/sglang#58714`](https://github.com/sgl-project/sglang/pull/58714) (`7 passed`) | Opt-in `SGLANG_OPT_BF16_GRAPH_LOGITS_BUFFER=1` (`Envs`) native BF16 `GraphSharedOutput` with lazy FP32 promotion (`+500.3 tok/s`, `-2.0 GiB` VRAM, `KL = 0.000000`, `0/96` contam) |
| **PR 09** | [`pr09_sglang_hc_early_gate_exact/`](pr09_sglang_hc_early_gate_exact/PR_DRAFT.md) | `origin/main` (`8457f1b3`) | Universal CUDA (`SM80+`, 32B/16B, dynamic PDL) | **OPEN:** [`sgl-project/sglang#58716`](https://github.com/sgl-project/sglang/pull/58716) (`25 passed`) | Precomputes bit-exact FP32 HC inject gates L2-hot in `mix()` and applies them barrier-free after the block (`0` bit diffs, `-1.84 ms/step`, `+309.8 tok/s` @ `B=896`, `KL = 0.000000`) |
| **PR 01** | [`pr01_sglang_qsa_fp4_high_batch_single_pass/`](pr01_sglang_qsa_fp4_high_batch_single_pass/PR_DRAFT.md) | [`sgl-project/sglang#58344`](https://github.com/sgl-project/sglang/pull/58344) | Universal CUDA (`6 * num_sms`) | **Offered on `#58344`:** [comment](https://github.com/sgl-project/sglang/pull/58344#issuecomment-7764451495) (`31 passed`) | Unified `SINGLE_PASS` adaptive split-K + zero-scratch single-pass fast path in `qsa_fp4_sparse_decode.py` (`1.47x–4.31x` microbench, `-1,116 MB/L` scratch @ `M=2048`) |
| **PR 01b** | [`pr01b_sglang_qsa_fp4_per_tile_row_packing/`](pr01b_sglang_qsa_fp4_per_tile_row_packing/PR_DRAFT.md) | Stacked on PR 01 (`#58344`) | Universal CUDA (`rows_per_req`) | **Offered on `#58344`:** [comment](https://github.com/sgl-project/sglang/pull/58344#issuecomment-7764451495) (`31 passed`) | Unified `PACK: tl.constexpr` per-tile exact multi-row KV sharing (`PACK in {2,3,4}`, `2.55x–8.85x` microbench, `+23.9%` E2E, `KL = 0.000000`) |
| **PR 08** | [`pr08_sglang_gdn_lazy_conv_commit/`](pr08_sglang_gdn_lazy_conv_commit/PR_DRAFT.md) | [`sgl-project/sglang#55489`](https://github.com/sgl-project/sglang/pull/55489) | Universal CUDA (`SM80+`, dynamic PDL) | **Offered on `#55489`:** [comment](https://github.com/sgl-project/sglang/pull/55489#issuecomment-7764452980) (`152 passed, 92 subtests`) | Adds `kS=3` CUDA verify conv (`(3, 4, 8)`) and opt-in `SGLANG_GDN_LAZY_CONV_COMMIT=1` (`Envs`) deferred conv commit (`+455.0 tok/s`, `-2.98 ms/step` isolated, `KL = 0.000000`, `24/24` canaries PASS) |

---

## Wave 2 - Round 4 Universal Cross-GPU PRs (Live & Verified on SM120 GPU, `249 passed, 22 subtests`)

All 4 `origin/main` patches (`pr10`, `pr12`, `pr13`, `pr14`) compose with **zero conflicts** alongside `#58716` (`pr09`) on `origin/main` (`95b98424`), and `pr11` composes with **zero conflicts** alongside `pr01` + `pr01b` on `#58344` (`9cc61807`).

| # | Directory | Target Base | Portability | Upstream Status | Summary |
|---|---|---|---|---|---|
| **PR 10** | [`pr10_sglang_qsa_grouped_indexer_general/`](pr10_sglang_qsa_grouped_indexer_general/PR_DRAFT.md) | `origin/main` (`95b98424`) | Universal CUDA (`cap >= (8,9)` FP8 / `(8,0)` BF16) | **OPEN:** [`sgl-project/sglang#58750`](https://github.com/sgl-project/sglang/pull/58750) (`45 passed`) | Generalizes grouped verify MQA decode to `d in {2,3,4,8}`, arbitrary `score_heads`, `0 < page_size <= 64` dividing 64, padded rows, dynamic split-K (`1.83x–4.79x`, `0` bit diffs; cites `#58030`) |
| **PR 11** | [`pr11_sglang_qsa_cuda_chunked_prefill/`](pr11_sglang_qsa_cuda_chunked_prefill/PR_DRAFT.md) | [`sgl-project/sglang#58344`](https://github.com/sgl-project/sglang/pull/58344) (`9cc61807`) | Universal CUDA (`major >= 8`, pure SM80 PTX) | **Offered on `#58344`:** [comment](https://github.com/sgl-project/sglang/pull/58344#issuecomment-7769548465) (`48 passed`) | Extends CUDA sparse GQA prefill to chunked/extend batches (`cu_seqlens_k`, `kv_lens`, `run_chunked`, `max_q` pass-through; `1.42x–1.46x` Chunks 1–4, `0 / 367.0M` bit diffs, `+10.5%–11.1%` 64K/116K) |
| **PR 12** | [`pr12_sglang_hc_l2_tiled_mix/`](pr12_sglang_hc_l2_tiled_mix/PR_DRAFT.md) | `origin/main` (`95b98424`) | Universal CUDA (`L2_cache_size`, SM80–SM120) | **OPEN:** [`sgl-project/sglang#58752`](https://github.com/sgl-project/sglang/pull/58752) (`13 passed`) | Dynamically tiles large-`M` (`rows > 2 * tile_rows`) HC `mix()` up-projection into L2-resident power-of-two slices (`1.15x–1.21x`, `-103..-268 ms` 64K/116K, `0` bit diffs, decode untouched; 0-conflict w/ `#58716`) |
| **PR 13** | [`pr13_sglang_gdn_inline_prefold/`](pr13_sglang_gdn_inline_prefold/PR_DRAFT.md) | `origin/main` (`95b98424`) | Universal CUDA (`SM80–SM120`, zero-spill `BV=32`) | **OPEN:** [`sgl-project/sglang#58753`](https://github.com/sgl-project/sglang/pull/58753) (`131 passed, 13 subtests`) | Opt-in `SGLANG_GDN_INLINE_PREFOLD=1` (`Envs`) zero-spill persistent inline pre-fold for BF16 circular ReplaySSM rings with full drain/invalidation lifecycle (`-3.438 ms/step`, `+700 tok/s` @ `B=896`, `0` bit diffs) |
| **PR 14** | [`pr14_sglang_gdn_flashinfer_skew_cp_dispatch/`](pr14_sglang_gdn_flashinfer_skew_cp_dispatch/PR_DRAFT.md) | `origin/main` (`95b98424`) | Universal CUDA (`_device_sm_count`, SM-aware) | **OPEN:** [`sgl-project/sglang#58751`](https://github.com/sgl-project/sglang/pull/58751) (`12 passed, 9 subtests`) | Caller-side SM-aware `use_cp=True` dispatch for skewed FlashInfer GDN prefill using existing host `extend_seq_lens_cpu` (`0` D2H sync, `+8.7%` skewed prefill, protects 70-SM GPUs; cites FlashInfer `#10741`) |

---

## Wave 3 - Round 5 Universal Cross-GPU PRs (Live & Verified on SM120 GPU, `141 passed, 159 subtests`)

Each Wave-3 directory separates patches cleanly by target base so every `.patch` file passes clean `git apply --check` against its exact upstream branch with zero cross-branch conflicts.

| # | Directory | Target Base | Portability | Upstream Status | Summary |
|---|---|---|---|---|---|
| **PR 15** | [`pr15_sglang_gdn_odd_ks_and_fused_swiglu_fp8_quant/`](pr15_sglang_gdn_odd_ks_and_fused_swiglu_fp8_quant/PR_DRAFT.md) | `0001`: `#55489` + `pr08`; `0002`: `origin/main` (`c2a1e441`) | Universal CUDA (`0001`: SM80-SM120; `0002`: SM89-SM120 w/ fallback) | **OPEN (`0002`):** [`sgl-project/sglang#59023`](https://github.com/sgl-project/sglang/pull/59023) (`26 passed`); **Offered on `#55489` (`0001`):** [comment](https://github.com/sgl-project/sglang/pull/55489#issuecomment-7799316271) (`27 passed, 159 subtests`) | `0001`: Fixes odd-`kS` (`kS % 2 == 1`) `gdn_verify_conv.cuh` window packing (`kS=5` channel `2c+1` bug) & extends widths to `(3,4,5,6,8,10,12,16)`; `0002`: Opt-in `SGLANG_FUSED_SWIGLU_FP8_QUANT=1` (`Envs`) 0-bit-diff CUDA SwiGLU + block-128 FP8 quant (`12x` faster on `I=512`, `0/0/0` bit diffs) |
| **PR 16** | [`pr16_sglang_qsa_fp4_pack4_splitk_and_tiled_w4/`](pr16_sglang_qsa_fp4_pack4_splitk_and_tiled_w4/PR_DRAFT.md) | `0001`: `#58344` + `pr01` + `pr01b`; `0002`: `origin/main` + `#58750` (`pr10`) | Universal CUDA (`SM80-SM120`, dynamic `num_sms`) | **Offered on `#58344` (`0001`):** [comment](https://github.com/sgl-project/sglang/pull/58344#issuecomment-7799317253) (`36 passed`); **Offered on `#58750` (`0002`):** [comment](https://github.com/sgl-project/sglang/pull/58750#issuecomment-7799315227) (`52 passed`) | `0001`: Split-K `pack4` QSA FP4 sparse decode (`rows >= 240`, `pack == 4`, `1.53x-2.06x` at `B=10..60`, protects `W=10`); `0002`: Request-local tiled grouped verify MQA indexer (`W=10/12/16/24/32`, `0` bit diffs) |

---

## Pure Device-Named Triton Config PR (Zero Runtime Code)

| # | Directory | Target Base | Portability | Upstream Status | Summary |
|---|---|---|---|---|---|
| **PR 02** | [`pr02_sglang_sm120_rtx_pro_6000_triton_moe_configs/`](pr02_sglang_sm120_rtx_pro_6000_triton_moe_configs/PR_DRAFT.md) | `origin/main` (`95b98424`) | Pure device-named JSON (zero impact on other GPUs) | **OPEN (Refreshed):** [`sgl-project/sglang#58717`](https://github.com/sgl-project/sglang/pull/58717) (schema PASS, `M=16..16384`) | Pure JSON `triton_3_9_0` separate `up`/`_down` FP8 MoE configs for `NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition` (`M=16..16384`, 19 entries, `68.6%–84.6%` STREAM BW, `-7..9 ms` large-M prefill) |
