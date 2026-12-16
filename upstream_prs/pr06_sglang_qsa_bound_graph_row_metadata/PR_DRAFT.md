# `[Perf] qsa: Bound graph row metadata page-table copies to active pages`

## Summary

This PR bounds page-table population in `_qsa_graph_row_metadata_kernel` and `_qsa_draft_graph_metadata_kernel` to each row's active pages (`ceil(seq_len / FULL_PAGE)`) and caps the Y-dimension CTA grid to roughly one SM wave (`_page_grid`), eliminating redundant strided DRAM copies over unused context capacity during CUDA-graph replay.

## Problem

`_qsa_graph_row_metadata_kernel` currently launches `(num_rows, cdiv(max_pages, 128))` CTAs and copies every page column up to `max_pages` regardless of each row's `seq_len`:

- For a 262K-context model (`FULL_PAGE = 64`, `max_pages = 4096`), `cdiv(4096, 128) = 32` CTAs are launched per row even when `seq_len <= 8192` (`<= 128` active pages).
- At `B = 704` with MTP-2 (`d = 3`, `num_rows = 2112`), this launches 67,584 CTAs per target-verify refresh and 22,528 CTAs per draft refresh, copying ~44 MiB of unused int32 page entries (~1.1 GB/step of strided 256-byte cache-line read traffic from `req_to_token`) and spending ~0.922 ms/step on RTX PRO 6000 Blackwell (SM120).

## Changes

1. `python/sglang/srt/layers/attention/qsa/graph_metadata.py`:
   - Bounds the page-table copy in `_qsa_graph_row_metadata_kernel` to `active_pages = min(max_pages, row_width_pages, cdiv(max(seq_len, 0), FULL_PAGE))` using a grid-stride loop (`range(tl.program_id(1) * PAGE_BLOCK, active_pages, tl.num_programs(1) * PAGE_BLOCK)`).
   - Computes `page_grid = min(cdiv(max_pages, 128), max(1, num_sms // row_work))` in `launch_graph_metadata` and `launch_draft_graph_metadata` (`num_warps=2`): low-row long-context graphs retain full multi-CTA parallelism across SMs, while high-row graphs use 1 CTA per row without regressing `b = 1` long-context decode.
   - Safe for all QSA page-table consumers: TileLang decode kernels guard every page load by `page_idx * page_size < context_len`, and the persistent `graph_compressed_page_table` buffer is zero-initialized so fallback readers never observe out-of-bounds page indices.
2. `test/registered/kernels/ops/attention/qsa/test_qsa.py`:
   - Updates `test_qsa_graph_metadata_kernels_match_legacy_host_path` and `test_qsa_draft_metadata_multi_step_graph` to assert exact equality over each row's active pages.
   - Adds `test_qsa_graph_metadata_bounds_active_pages` covering both multi-CTA (`num_rows = 2`) and single-CTA (`num_rows = 512`) grids across short, exact-block, and multi-block sequences while confirming inactive tail slots stay untouched.

## Benchmark Results

Measured on NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, 188 SMs, Qwen4-35B-A3B-FP8, `max_model_len = 262144`, `B = 704`, MTP-2 `d = 3`, `num_rows = 2112`):

- `_qsa_graph_row_metadata_kernel` grid: `67,584` CTAs to `2,112` CTAs (`32x` fewer blocks).
- Profiled metadata refresh cost: `0.922 ms/step` to `<0.05 ms/step` (measured end-to-end paired with zero-copy `out=` buffer: `15,994` to `16,240 tok/s`, `+246 tok/s`, `KL = 0.000000` bit-exact).

## Verification

```bash
pytest test/registered/kernels/ops/attention/qsa/test_qsa.py -k "graph_metadata or draft_metadata" -v
```

Thank you for reviewing!
