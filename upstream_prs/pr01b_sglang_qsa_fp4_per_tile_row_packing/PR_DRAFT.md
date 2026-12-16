# `[Perf] [NVIDIA] qsa: Add per-tile exact multi-row KV sharing for high-batch FP4 verify`

Depends on #58344 and PR 01 (`0001-perf-nvidia-qsa-fp4-single-pass-high-batch.patch`).

## Summary

This PR packs 2, 3, or 4 consecutive query rows of the same request into one CTA during high-batch speculative verification (`rows_per_req > 1`). Each tile checks whether valid selected positions match across the packed rows; matching tiles share one FP4 K/V load and in-register dequantization (2x to 4x less KV traffic), while divergent tiles and mixed-request packs fall back per-row on-device.

## Motivation

For `GROUP = 8` (and `GROUP = 4`), single-row Triton `tl.dot` pads `M` to 16, leaving half of MMA rows unused while repeating identical FP4 K/V loads across consecutive draft verify tokens of the same request. Packing 2, 3, or 4 rows fills 16 or 32 MMA rows per CTA and reduces FP4 K/V memory traffic 2x to 4x across both short and long contexts (`seq_len = 512` to `4096+`).

## Changes

1. `python/sglang/kernels/ops/attention/qsa_fp4_sparse_decode.py`:
   - Adds `_qsa_fp4_packed_single_pass_kernel(..., PACK: tl.constexpr, PACK_PAD: tl.constexpr)` reusing `_qsa_tile_update`, with vectorized per-tile agreement (`pos_max == pos_min` over valid entries) and exact per-row fallback for divergent tiles or mixed-request packs.
   - Adds optional `rows_per_req: int = 1` argument (defaulting to 1 so existing callers are unchanged), guarding `rows_per_req > 1`, `page == 0`, `group in (4, 8)`, and `pack_pad = max(next_power_of_2(pack), 16 // group)`.
2. `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`:
   - Passes `rows_per_req = int(getattr(forward_batch.spec_info, "draft_token_num", 1) or 1)` during `TARGET_VERIFY` and `1` otherwise.
3. `test/registered/kernels/ops/attention/qsa/test_qsa_fp4_sparse_decode.py`:
   - Adds `test_qsa_fp4_packed_verify_rows_exact` covering `rows_per_req` in `{2, 3, 4}` with shared tiles, an all-invalid row, a single-token row, a divergent tile, and a mixed-request pack, asserting per-row max relative error against single-row reference.

## Benchmark Results

Measured on NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, 188 SMs), cold-L2 (256 MB L2 flush between reps), median of 12 runs per shape, 0 errors (`topk = 2051`, `heads_q = 16`, `heads_kv = 2`, `D = 256`, `warps = 4`; single benchmark sweep per shape):

| `rows` | `seq_len` | Fixed 33-Split (us) | Single-Pass PR 01 (us) | Packed `PACK=4` (us) | Speedup vs 33-Split |
|---:|---:|---:|---:|---:|---:|
| `1024` | `512` | `1417.7` | `338.9` | `218.1` | `6.50x` |
| `1536` | `512` | `2091.5` | `493.6` | `283.6` | `7.37x` |
| `2048` | `512` | `2764.3` | `641.0` | `312.3` | `8.85x` |
| `1024` | `2048` | `1432.6` | `1006.6` | `561.7` | `2.55x` |
| `1536` | `2048` | `2119.2` | `1519.6` | `749.6` | `2.83x` |
| `2048` | `2048` | `2814.0` | `1919.0` | `814.6` | `3.45x` |

- End-to-end on Qwen4-35B-A3B-FP8 (MTP-3 `d=4`, `B=448`, realistic 0%-cache EN+ZH+Code+Math): steady decode throughput increased from `11,034.1` to `13,673.4 tok/s` (`+23.9%`, `KL = 0.000000`, `1,325/1,325` top-1 match); on MTP-2 `d=3`, `B=704` (`15,104.3 tok/s`), QSA step share dropped from 25.8% to 2.9% (`193.7 us/layer`).

## Verification

```bash
pytest test/registered/kernels/ops/attention/qsa/test_qsa_fp4_sparse_decode.py -v
```

Thank you for reviewing!
