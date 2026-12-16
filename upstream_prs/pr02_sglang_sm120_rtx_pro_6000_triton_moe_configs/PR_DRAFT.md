# `[Perf] [NVIDIA] moe: Add Triton 3.9.0 FP8 block-128 MoE configs for RTX PRO 6000 Blackwell Server Edition (E=256, N=512)`

## Summary

Adds tuned separate `up` and `_down` `triton_3_9_0` FP8 (`dtype=fp8_w8a8, block_shape=[128, 128]`) MoE configs for `NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition` (`E=256, N=512`), covering `M = 16` to `16384`.

## Motivation

Upstream currently includes BF16 `triton_3_6_0` configs for `NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition` (`E=256, N=512`), while open PR #55407 targets `Workstation_Edition` on `triton_3_8_0`. On Triton 3.9.0 with `NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition`, SGLang falls back to untuned default tiles across both decode (`M = 16..4096`) and large-`M` chunked prefill (`M = 8192, 16384`). In our Triton 3.9.0 sweep on SM120, non-TMA tiles outperformed TMA across `M = 32` to `2560`, and dedicated `GROUP_SIZE_M` / `num_stages` entries at `M = 8192` and `16384` further reduce prefill latency.

## Changes

- Adds `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_9_0/E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8,block_shape=[128, 128].json`
- Adds `python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_9_0/E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8,block_shape=[128, 128]_down.json`
- Pure JSON config addition (no Python or CUDA code changes). All 19 up/down entries (`M = 16..16384`) share matching `BLOCK_SIZE_M` with `BLOCK_SIZE_K` in `{64, 128}` and `num_stages` in `{2, 3, 4}`, so any FP8 block-128 MoE model with `E=256, N=512` on `NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition` matches safely while other GPUs and shapes remain unaffected.

## Benchmark Results

Measured on NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, Triton 3.9.0, 1,459 GB/s live STREAM bandwidth), cold-L2 per-layer FP8 block-128 MoE (`E=256, N=512, K=2048, topk=8`, 55 to 62 unique configs evaluated per `M`, 0 errors):

| `M` | Active Experts | Latency (us) | Achieved BW (GB/s) | % STREAM BW |
|---:|---:|---:|---:|---:|
| `32` | `168` | `457.7` | `1,154.7` | `79.1%` |
| `64` | `224` | `579.6` | `1,215.8` | `83.3%` |
| `128` | `249` | `634.9` | `1,233.8` | `84.6%` |
| `256` | `256` | `660.5` | `1,219.3` | `83.6%` |
| `512` | `256` | `675.8` | `1,191.6` | `81.7%` |
| `1024` | `256` | `699.4` | `1,151.5` | `78.9%` |
| `1536` | `256` | `734.2` | `1,096.8` | `75.2%` |
| `2048` | `256` | `766.9` | `1,050.0` | `72.0%` |
| `2560` | `256` | `804.9` | `1,000.5` | `68.6%` |

- End-to-end on Qwen4-35B-A3B-FP8: `+3.5%` at `b=32` (`1,995.8` to `2,065.9 tok/s`), `+9.3%` at 61K context (`281.0` to `307.1 tok/s`), `-7..9 ms` on large-`M` (`M = 8192/16384`) chunked prefill, and `KL = 0.000000` (`1,325/1,325` top-1 match, `ppl_ratio = 1.000000`).

Thank you for reviewing!
