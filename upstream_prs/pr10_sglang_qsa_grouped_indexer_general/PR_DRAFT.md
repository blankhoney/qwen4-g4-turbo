# `[Perf] qsa: Generalize grouped verify MQA decode to d in {2,3,4,8} and SM80-SM120`

## Summary

Generalizes the grouped speculative-verify path in `tilelang_qsa_mqa_decode` (`_tilelang_qsa_mqa_decode_grouped_kernel`) so it serves arbitrary `rows_per_request` in `{2, 3, 4, 8}`, arbitrary `score_heads`, padded trailing verify rows, and SM80-SM120 NVIDIA GPUs (`cap >= (8, 9)` for FP8 MMA, `cap >= (8, 0)` for BF16), while removing the redundant `q_pad` copy and scaling split-K CTAs dynamically by request count.

## Motivation

Currently, the grouped verify MQA indexer path in `python/sglang/srt/layers/attention/qsa/mqa.py` is restricted to `(10, 7)` (SM100f/SM107) with `rows_per_request == 4`, `score_heads == 4`, `64 <= rows <= 380`, and exact non-padded multiples of 4. Open PR #58030 widens the `rows_per_request == 4` cap, but other speculative widths (`d = 2, 3, 8`, e.g., MTP-1/2 and DFlash2 W=8), larger batch sizes, padded CUDA-graph buckets, and non-SM107 GPUs (SM80/SM89/SM90/SM100/SM120) still fall back to launching one independent K-stream per verify token.

Because all `d` draft tokens of a request share the exact same compressed `index_k` pages in DRAM, grouping them into one pass cuts compressed-key DRAM reads by up to `d`x while preserving bit-exact ReLU-weighted FP8/BF16 score accumulation.

## Modifications

1. `python/sglang/srt/layers/attention/qsa/mqa.py`:
   - Replaces the hardcoded `(10, 7)` / `rows_per_request == 4` / `score_heads == 4` / `page_size == 16` guard with a general grouped verify kernel parameterized on `(group_rows in {2, 3, 4, 8}, score_heads, num_ctas_per_row)` with `0 < page_size <= 64 and 64 % page_size == 0` and capability-checked via cached `_cuda_device_capability` (`cap >= (8, 9)` for FP8, `cap >= (8, 0)` for BF16).
   - Supports arbitrary batch sizes (`q.shape[0] % rows_per_request == 0`) and trailing padded verify rows (`ContextLens[row] == 0`) without the redundant `q_kernel` head-padding copy when `use_grouped` is active (`kernel_heads = query_heads`).
   - Computes dynamic split-K parallelism `_decode_ctas_per_row(num_reqs, device)` from the request count so small-batch long-context verify saturates all SMs while high-batch verify avoids split-K oversubscription.
2. `test/registered/kernels/ops/attention/qsa/test_qsa_indexer.py`:
   - Adds a CUDA bit-exact parity test comparing grouped verify against ungrouped per-row decode across `d in {2, 3, 4, 8}`, trailing padded verify rows (`ContextLens == 0`), `heads = 4`, and `max_model_len = 1024`.

> **Relationship to #58030:** Strictly generalizes #58030 (`d == 4, score_heads == 4`) to `d in {2, 3, 4, 8}`, arbitrary `score_heads`, padded verify rows, zero-copy Q input, and SM80-SM120 GPUs.

## Accuracy Tests

- Verified **0 bit differences** vs. ungrouped `tilelang_qsa_mqa_decode` across 60+ shapes (`d in {2, 3, 4, 8}`, `B = 1..896`, context lengths `512..128K`, padded and unpadded batches).
- Verified end-to-end on Qwen4-35B-A3B-FP8 (MTP-2 `d = 3` and DFlash2 `d = 8`): `KL = 0.000000`, `1,325/1,325` (`100.0%`) top-1 token match vs. baseline.

## Speed Tests and Profiling

Measured on NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, 188 SMs, 10 QSA layers, FP8 indexer):

| Spec Width `d` | Shape (`B x ctx`) | Ungrouped (ms) | Grouped (ms) | Speedup |
|---:|---|---:|---:|---:|
| `3` | `16 x 64K` | `1.006` | `0.534` | `1.88x` |
| `3` | `32 x 64K` | `1.976` | `1.053` | `1.88x` |
| `3` | `16 x 128K` | `1.995` | `1.090` | `1.83x` |
| `8` | `1 x 64K` | `0.388` | `0.182` | `2.13x` |
| `8` | `16 x 32K` | `0.946` | `0.333` | `2.84x` |
| `8` | `16 x 64K` | `1.859` | `0.592` | `3.14x` |
| `8` | `16 x 128K` | `3.679` | `1.218` | `3.02x` |
| `8` | `128 x 8K` | `1.894` | `0.574` | `3.30x` |
| `8` | `896 x 512` | `1.121` | `0.234` | `4.79x` |

End-to-end on concurrent `16 x 28K` speculative decode (`d = 3`), total QSA indexer overhead dropped to `0.165 ms/step` (`0.8%` of step time).

## Verification

```bash
pytest test/registered/kernels/ops/attention/qsa/test_qsa_indexer.py -v
```

Thank you for reviewing!
