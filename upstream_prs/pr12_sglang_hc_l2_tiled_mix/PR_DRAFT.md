# `[Perf] hc: Tile large-M HyperConnection mix up-projection to fit GPU L2 cache`

## Summary

Tiles the large-`M` HyperConnection `mix()` up-projection (`F.linear(lowrank_act, input_mix_weight_up)` followed by `sigmoid * x` reduction) along the row dimension using a dynamically sized L2-resident tile (`tile_rows in [512, 4096]` computed from `L2_cache_size`), keeping the `[tile_rows, HC * H]` intermediate gate tensor inside L2 cache instead of spilling to HBM/GDDR during prefill.

> Standalone on `main`; composes cleanly with zero conflicts alongside #58716 (`pr09`).

## Motivation

During large-`M` prefill (`M = 8,192` to `16,384` tokens), `GatedResidual.mix()` runs `self._mix_compute` over the full batch at once:

- For `HC = 4, H = 2048` (`HC * H = 8192`, BF16), the intermediate gate tensor `w = F.linear(lowrank_act, w_up)` has shape `[M, 8192]` = **128 MiB at `M = 8,192`** and **256 MiB at `M = 16,384`**, exceeding GPU L2 cache (e.g., 40-128 MiB on SM80-SM120).
- Because `w` is written out by cuBLAS and immediately read back by the pointwise `sigmoid` + weighted mean reduction, spilling `w` to DRAM adds 256-512 MiB of avoidable memory traffic per sublayer across 82 HC sublayers.
- Replacing cuBLAS with a fused Triton `tl.dot` kernel alters K-reduction rounding order and causes top-8 MoE router flips across deep models, whereas tiling the exact same cuBLAS `F.linear` call preserves **0 bit differences** while eliminating the L2 spill.

## Modifications

1. `python/sglang/srt/layers/hyperconnection.py`:
   - Adds cached `_l2_cache_bytes(device_index)` and `_hc_mix_tile_rows(x)` computing a power-of-two `tile_rows in [512, 4096]` targeting `L2_cache_size // (4 * row_bytes)`.
   - Adds `self._mix_up_compute` (`torch.compile` over the up-projection + sigmoid + mean on each row slice, matching `self._mix_compute` so `hc` and `hs` remain static and cuBLAS + reduction order stays bit-identical) and `self._mix_tiled_up(hyper_input_normed, tile_rows)`.
   - Activates only for eager CUDA 2D inputs when `rows > 2 * tile_rows` and `not is_batch_invariant_mode_enabled()`. Decode batches (e.g., `M <= 4096`) and `torch.compile`/batch-invariant paths remain completely untouched.
2. `test/registered/kernels/ops/gemm/test_hc_mix.py`:
   - Adds CPU unit test verifying `_hc_mix_tile_rows` scales dynamically across simulated L2 sizes (40 MiB A100 through 128 MiB SM120) and clamps to `[512, 4096]`.
   - Adds CUDA bit-exact parity test verifying `self._mix_tiled_up` matches unsliced `self._mix_compute` with **0 bit differences** across `M in {8192, 10000}` (covering both exact-multiple and non-power-of-two tail lengths).

## Accuracy Tests

- Verified **0 / 33,554,432 bit differences** vs. unsliced cuBLAS `self._mix_compute` (`0 / 16,777,216` at `M = 8,192`, `0 / 33,554,432` at `M = 16,384`).
- End-to-end isolated check on Qwen4-35B-A3B-FP8: `KL = 0.000000`, `1,325/1,325` (`100.0%`) top-1 token match.

## Speed Tests and Profiling

Measured on NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, 128 MiB L2, `HC = 4, H = 2048`, 82 HC sublayers):

- Isolated `mix()` microbenchmark:
  - `M = 8,192`: **`1.21x`** (`-56.8 ms` over 64K prefill, `0 / 16.8M` bit diffs).
  - `M = 16,384`: **`1.15x`** (`-39.9 ms` over 64K prefill, `0 / 33.5M` bit diffs).
- End-to-end prefill (0% prefix cache):
  - `64K` prompt: `-103 ms` TTFT (`26.4K tok/s`).
  - `116K` prompt: `-268 ms` TTFT (`26.3K tok/s`).
  - `4 x 8K` batched prefill: `+6.8%` (`28.8K tok/s`).
- High-batch decode (`B = 896`, `M = 2,688 <= 2 * tile_rows`): untouched (`0%` regression).

## Verification

```bash
pytest test/registered/kernels/ops/gemm/test_hc_mix.py -v
```

Thank you for reviewing!
