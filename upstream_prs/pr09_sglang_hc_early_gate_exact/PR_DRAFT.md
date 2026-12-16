# `[Perf] [NVIDIA] hc: Precompute bit-exact inject gates in mix() to skip cold normed_residual read`

## Summary

This PR splits HyperConnection `hc_combine` for `M > 32` into an L2-hot gate precomputation (`hc_inject_gate_exact`) immediately after `mix()` and a barrier-free per-branch combine kernel (`hc_combine_apply_exact`) after the sublayer block. It eliminates a cold DRAM re-read of `normed_residual` across all sublayers (3.70 GB/step at `B = 896`, `d = 3`, 84 sublayers) and frees the `normed_residual` activation buffer immediately while remaining bit-identical (`0` bit diffs) to `hc_combine`.

## Problem

In `HyperConnection`, `mix()` computes `hyper_input_normed` (`[M, HC * H]`, 34–44 MB at high batch) and saves it across the entire Attention or MoE sublayer solely so `combine()` can later compute `gates = 2 * sigmoid((normed_residual @ W_inject^T) / HC)`:

- By the time `combine()` runs, Attention/MoE has evicted `normed_residual` from L2, turning the gate reduction into a cold DRAM read on every sublayer.
- Keeping `normed_residual` live across Attention/MoE also adds 34–44 MB of peak activation memory during forward execution.

## Changes

1. `python/sglang/kernels/jit/csrc/elementwise/hc_early_gate_exact.cuh` & `python/sglang/kernels/ops/elementwise/hc_early_gate_exact.py`:
   - `hc_inject_gate_exact`: preserves `hc_combine.cuh`'s exact 16B stripe layout, FP32 pair accumulation, and serial 8-warp reduction order (`HC * H % 2048 == 0`, zero tail branches), writing `[M, HC]` FP32 gates (`2 * sigmoid(dot / HC)`) while `normed_residual` is L2-hot.
   - `hc_combine_apply_exact`: launches 1 CTA per `(m, c)` branch with zero shared memory and zero `__syncthreads()`, reading only `residual`, `block_output`, and the tiny FP32 gate scalar. Uses 32B loads on Blackwell (`SGL_ARCH_BLACKWELL_OR_GREATER`), 16B x 2 loads on earlier CUDA architectures (SM80/SM89/SM90), dynamic `is_arch_support_pdl()`, raw `data_ptr()` alignment checks (`16B` gate / `32B` apply), and leading-dimension flattening matching `hc_combine`.
2. `python/sglang/srt/layers/hyperconnection.py`:
   - Adds `_EarlyExactGate` (supporting `tensor_split` for microbatch/TBO splits) and routes CUDA BF16/FP16 `M > 32` calls (`hidden_size % 512 == 0`, `hidden_size <= 4096`, `not torch.compiler.is_compiling()`) through `hc_inject_gate_exact` in `mix()` and `hc_combine_apply_exact` in `combine()` / `combine_and_normalize()` (including non-contiguous and 3D inputs, empty TP shards returning `hyper_input` directly, and `_combine_compute`-matched operand dtypes on mixed-dtype fallback).
   - Leaves `M <= 32`, ROCm, NPU, CPU, and SM100 decode-stream paths untouched.
3. `test/registered/kernels/ops/elementwise/test_hc_combine.py`:
   - Adds CUDA-only bitwise parity tests (`torch.equal` on int16 view vs `hc_combine`) across BF16/FP16, `hidden_size in {2048, 2560}`, `num_tokens in {33, 64, 512}`, truly unaligned `data_ptr() % 32 == 2` views, warmed + mutated CUDA graph replay, and `GatedResidual` integration (`M = 32` vs `33`, `combine_and_normalize`, non-contiguous, 3D, empty TP shard; skipped cleanly on ROCm CI).

## Benchmark Results

Measured on NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, 96 GB), Qwen4-35B-A3B-FP8 (`H = 2048`, `HC = 4`, 84 HC sublayers), `B = 896`, MTP-2 (`d = 3`, `M = 2,688`), 0%-prefix-cache EN+ZH+Code+Math concurrent stress benchmark:

| Metric | Stock `hc_combine` | Early Gate (`hc_inject_gate_exact` + `hc_combine_apply_exact`) | Delta |
|---|---:|---:|---:|
| Sublayer HC combine time (84L profiled) | `~6.45 ms/step` | `4.610 ms/step` (`0.996` gate + `3.614` apply) | `-1.84 ms/step` |
| Steady-state decode throughput | `17,348.6` 2-run mean (`17,376` peak) | `17,658.4` 2-run mean (`17,706.6` peak) | `+309.8 tok/s` (`+1.8%`) |
| Bitwise parity vs `hc_combine` | Reference | `0 / 237,895,680` bit diffs (`KL = 0.000000`) | Bit-exact |
| `B = 96` canary cross-request check | Baseline | `24/24` canaries PASS, `0/96` contamination | PASS |

## Verification

```bash
pytest test/registered/kernels/ops/elementwise/test_hc_combine.py -v
```

Thank you for reviewing!
