# `[Perf] [NVIDIA] qsa: Add adaptive split-K and single-pass path in qsa_fp4_sparse_decode`

Depends on #58344.

## Summary

This PR reduces high-batch memory traffic and temporary scratch allocations in `qsa_fp4_sparse_decode` by scaling `num_splits` down to about 6 CTAs per SM as the batch grows and switching to a zero-scratch single-pass path once `rows * heads_kv >= 6 * num_sms`. It also lifts the single-request row cap for FP4 pools in `QwenSparseAttnBackend` while preserving the positive `sm120_qwen_request_rows() > 0` eligibility gate.

## Problem

`qsa_fp4_sparse_decode` currently uses a fixed `chunk = 64` for all `rows >= 8` (33 splits for `topk = 2051`):

- At `rows = 1024` to `2048` (`heads_q = 16`, `heads_kv = 2`, `D = 256`), 33 splits allocates 558 to 1,116 MB of temporary FP32 split buffers per layer and transfers roughly 11.2 to 22.3 GB per step across 10 QSA layers plus 10 merge launches.
- In end-to-end profiling on RTX PRO 6000 Blackwell (`B = 384`, MTP-3 `d = 4`, `rows = 1536`), `_qsa_fp4_split_kernel` (13.70 ms) and `_qsa_fp4_merge_kernel` (5.66 ms) accounted for 25.8% of total step time.

## Changes

1. `python/sglang/kernels/ops/attention/qsa_fp4_sparse_decode.py`:
   - Keeps the original fixed-chunk split-K path unchanged for `rows <= 15` and `batch_invariant=True`.
   - Adds a shared `_qsa_tile_update` helper and a unified `_qsa_fp4_high_batch_kernel(..., SINGLE_PASS: tl.constexpr)` supporting FP4, BF16, and BF16 HND pools with `int64` row indexing, empty-tile skipping, and coalesced `tl.interleave` stores in single-pass mode.
   - Scales `num_splits = min(num_tiles, cdiv(6 * num_sms, rows * heads_kv))`, shares the scratch allocation and merge tail between original and adaptive split-K paths, and handles `topk == 0`.
2. `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`:
   - Preserves `sm120_qwen_request_rows() > 0` (so deterministic mode, non-auto backends, and non-Qwen models stay excluded) and allows multi-request FP4 pools (`kv_scales is not None`) onto `qsa_fp4_sparse_decode` while keeping the single-request row cap for BF16 pools.
3. `test/registered/kernels/ops/attention/qsa/test_qsa_fp4_sparse_decode.py`:
   - Fixes `_setup` when `rows >= 684` (`TOPK - 3 * r` became negative).
   - Adds high-batch accuracy (`rows` in `{16, 64, 256, 600, 1024}` across FP4, BF16, and BF16 HND with all-invalid and single-token edge rows), cross-threshold `batch_invariant=True`, and mutated CUDA graph replay tests.

## Benchmark Results

Measured on NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, 188 SMs), cold-L2 (256 MB L2 flush between reps), median of 12 runs per shape, 0 errors, FP32 reference max relative error <= 6e-3 (`topk = 2051`, `heads_q = 16`, `heads_kv = 2`, `D = 256`; single benchmark sweep per shape):

| `rows` | `seq_len` | Fixed 33-Split (us) | Adaptive / Single-Pass (us) | FP32 Scratch / Layer | Speedup |
|---:|---:|---:|---:|---:|---:|
| `64` | `512` | `90.1` | `47.1` | `35 MB` to `9.5 MB` | `1.91x` |
| `256` | `512` | `309.2` | `124.9` | `139 MB` to `12.6 MB` | `2.48x` |
| `1024` | `512` | `1417.7` | `338.9` | `558 MB` to `0 MB` | `4.18x` |
| `1536` | `512` | `2091.5` | `493.6` | `837 MB` to `0 MB` | `4.24x` |
| `2048` | `512` | `2764.3` | `641.0` | `1,116 MB` to `0 MB` | `4.31x` |
| `256` | `2048` | `319.5` | `307.2` | `139 MB` to `12.6 MB` | `1.04x` |
| `1024` | `2048` | `1432.6` | `1006.6` | `558 MB` to `0 MB` | `1.42x` |
| `1536` | `2048` | `2119.2` | `1519.6` | `837 MB` to `0 MB` | `1.39x` |
| `2048` | `2048` | `2814.0` | `1919.0` | `1,116 MB` to `0 MB` | `1.47x` |

- Limiter: fixed 33-split FP32 scratch traffic and merge launch (eliminated at `num_splits = 1`); single-pass at `seq_len = 2048` is bound by FP4 KV reads.
- `seq_len = 4096` tracks `seq_len = 2048` within 1% (`1.43x` at `rows = 2048`).
- End-to-end teacher-forced logit parity on Qwen4-35B-A3B-FP8: `KL = 0.000000`, `1,325/1,325` top-1 match, `ppl_ratio = 1.000000`.

## Verification

```bash
pytest test/registered/kernels/ops/attention/qsa/test_qsa_fp4_sparse_decode.py -v
```

Thank you for reviewing!
