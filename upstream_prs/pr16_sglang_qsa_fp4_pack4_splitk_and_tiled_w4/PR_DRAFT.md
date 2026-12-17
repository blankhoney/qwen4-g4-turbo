# `[Perf] [NVIDIA] qsa: Add Split-K pack4 FP4 sparse decode and tiled grouped verify MQA indexer`

## Summary

This Wave-3 pack contains two clean, base-separated universal SM80-SM120 QSA patches for mid-batch and wide-window speculative verification (`B = 10..60`, `W in {8, 10, 12, 16, 24, 32}`):

1. **`0001-perf-qsa-add-split-K-pack4-FP4-sparse-decode.patch`** (stacks on `#58344` + `pr01` + `pr01b`): Adds `_qsa_fp4_pack4_split_kernel` and `_resolve_pack4_splits` to combine 4-row KV amortization (`32` MMA rows/CTA) with split-K SM saturation in the mid-batch regime (`rows >= 240`, `pack == 4`, `base_ctas < 2 * num_sms`), delivering `1.53x-2.06x` QSA FP4 decode speedups at `B = 10..60` while preserving exact per-tile online softmax and divergent/mixed-request fallback.
2. **`0002-perf-qsa-tile-grouped-verify-MQA-indexer-for-wide-d.patch`** (stacks on `origin/main` + `pr10` / `#58750`): Adds `_resolve_grouped_verify_rows` to tile wider speculative verify widths (`W = 10, 12, 16, 24, 32`) into the largest request-local proven TileLang group divisor in `(8, 4, 3, 2)` within CTA shared-memory limits (`W=10 -> 5x2`, `W=12 -> 3x4`, `W=16 -> 2x8`), preserving literal `0` bit differences vs. ungrouped decode.

## Motivation

1. **Mid-batch Split-K `pack4`:** In `pr01b`, single-pass row packing (`_qsa_fp4_packed_single_pass_kernel`) requires `cdiv(rows, pack) * heads_kv >= 2 * num_sms` to fill the GPU. At mid-batch sizes (`B = 15..60`, `W = 8..16`, `rows = 240..480`, `heads_kv = 2`, `num_sms = 188`), single-pass `pack4` launches only `120..240` CTAs (`< 376`), forcing fallback to unpacked split-K (`4x` redundant FP4 KV reads). Splitting `topk` across `2..8` CTAs per 4-row pack saturates all SMs while retaining `4x` KV reuse and reusing `_qsa_fp4_merge_kernel`. Guarding on `pack == 4` (`rows_per_req % 4 == 0`) protects non-multiple-of-4 widths such as `W = 10`, and guarding on `rows >= 240` protects small-batch low-latency launches.
2. **Tiled wide-`W` grouped indexer:** `#58750` (`pr10`) restricted grouped verify MQA indexing to exact `rows_per_request in (2, 3, 4, 8)`, causing wider DFlash2 verify widths (`W = 10, 12, 16`) to fall back to ungrouped per-row K reads. Under fixed-stride `[B * rows_per_request, ...]`, any divisor `g` of `rows_per_request` keeps every group strictly request-local with zero cross-request mixing.

## Changes

### Patch 1 (`#58344` + `pr01` + `pr01b` base)
- `python/sglang/kernels/ops/attention/qsa_fp4_sparse_decode.py`:
  - Adds `_qsa_fp4_pack4_split_kernel` reusing `_load_fp4_rows` and `_qsa_tile_update`, writing `(M_OUT, L_OUT, ACC_OUT)` in the exact layout expected by `_qsa_fp4_merge_kernel`, with vectorized per-tile index agreement and per-row fallback for divergent tiles and mixed-request quads.
  - Adds `_resolve_pack4_splits(rows, heads_kv, num_tiles, num_sms, adaptive_splits=0, min_auto_rows=240)` and dispatches when `fp4 and page == 0 and pack == 4 and group == 8` and `pack_splits >= 2`.
- `test/registered/kernels/ops/attention/qsa/test_qsa_fp4_sparse_decode.py`:
  - Adds CPU unit test `test_qsa_fp4_resolve_pack4_splits_cpu` and CUDA parity/graph test `test_qsa_fp4_pack4_splitk_exact_and_cuda_graph` covering `(240, 8)`, `(320, 16)`, `(480, 8)`, and `W=10` guard `(240, 10)` with all-invalid rows, divergent tiles, mixed-request packs, and CUDA graph replay.

### Patch 2 (`origin/main` + `#58750` base)
- `python/sglang/srt/layers/attention/qsa/mqa.py`:
  - Adds `_PROVEN_GROUPED_VERIFY_DIVISORS = (8, 4, 3, 2)` and `_resolve_grouped_verify_rows(rows_per_request, score_heads, total_rows)`.
  - Uses `grouped_rows` in `tilelang_qsa_mqa_decode` for `use_grouped`, dynamic `_decode_ctas_per_row(q.shape[0] // grouped_rows, q.device)`, and `group_rows=grouped_rows`.
- `test/registered/kernels/ops/attention/qsa/test_qsa_indexer.py`:
  - Extends `test_tilelang_qsa_mqa_decode_grouped_general_bit_exact` to `[2, 3, 4, 8, 10, 12, 16]` and adds CPU test `test_resolve_grouped_verify_rows_cpu`.

## Accuracy and Performance Results

Measured on NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, 188 SMs, 10 QSA layers, `heads_q = 16`, `heads_kv = 2`, `D = 256`, `topk = 2051`):

- **Bit-exactness:** `0` bit differences on grouped tiled MQA indexer across `W in {2, 3, 4, 8, 10, 12, 16}`; exact per-tile online softmax match on Split-K `pack4` FP4 decode; end-to-end Qwen4-35B-A3B-FP8 `KL = 0.000000` (`1,325/1,325` top-1 match, `ppl_ratio = 1.0000`).
- **Mid-batch QSA FP4 speedup (`B = 10..60`):** `1.53x-2.06x` vs. unpacked split-K (`4x` KV amortization with `2..8` K-splits filling SM120), with zero regression on `W = 10` (`pack == 2`) or `rows < 240`.
- **Tiled grouped indexer (`W = 10, 12, 16`):** Reuses compressed `index_k` pages `2x` (`W=10`), `4x` (`W=12`), and `8x` (`W=16`) per request with zero cross-request boundary crossing.

## Verification

```bash
pytest test/registered/kernels/ops/attention/qsa/test_qsa_fp4_sparse_decode.py -v
pytest test/registered/kernels/ops/attention/qsa/test_qsa_indexer.py -v
```

Thank you for reviewing!
