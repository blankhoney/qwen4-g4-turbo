# `[Perf] [NVIDIA] qsa: Extend CUDA sparse GQA prefill to chunked/extend batches and SM80+`

> **Depends on #58344** (`sparse_gqa_prefill_sm120.cuh` / `.py`). Patch applies cleanly on top of #58344 (and composes with zero conflicts alongside our FP4 decode patches offered on #58344).

## Summary

Extends the CUDA sparse GQA prefill kernel (`sparse_gqa_prefill_sm120`) introduced in #58344 to support chunked/extend prefill batches with non-zero prefix lengths (`cu_seqlens_k`, per-request `kv_lens`, ragged `k_rows`) and enables it across SM80+ NVIDIA GPUs (`major >= 8`, since the kernel uses standard SM80 `cp.async`, `ldmatrix`, and `mma.m16n8k16` instructions). Also forwards pre-computed `max_q` into the Triton fallback to eliminate an unnecessary `.max().item()` D2H synchronization.

## Motivation

In #58344, `can_use_sparse_gqa_prefill_sm120` only handles fresh prefills where `q` and `k` have identical row counts and `kv_lens == q_lens`, and gates exclusively on `SM120`. Consequently:

- Every chunk after Chunk 0 in long-context chunked prefill (e.g., Chunks 1-3 of a 64K prompt, or Chunks 1-7 of a 116K prompt) and every ragged extend batch falls back to the Triton sparse GQA prefill kernel, which is `1.42x-1.46x` slower and incurs per-shape Triton JIT compilation stalls.
- SM80/SM89/SM90/SM100 GPUs cannot use the faster CUDA kernel even though it emits pure SM80 PTX instructions.

## Modifications

1. `python/sglang/kernels/jit/csrc/attention/sparse_gqa_prefill_sm120.cuh`:
   - Adds `cu_seqlens_k` and `kv_lens` support to `Params` and `sparse_gqa_prefill_kernel`, indexing each sequence's KV rows from `cu_seqlens_k[seq_id]` bounded by `kv_lens[seq_id]` while keeping `cu_seqlens_q` for query offsets.
   - Exposes `run_chunked` alongside existing `run` (zero behavioral change for non-chunked callers).
2. `python/sglang/kernels/ops/attention/sparse_gqa_prefill_sm120.py`:
   - Widens `can_use_sparse_gqa_prefill_sm120` from SM120-only to `torch.version.hip is None and current_arch().major >= 8`.
   - Adds `sparse_gqa_prefill_chunked` wrapper validating `cu_seqlens_k`, `kv_lens`, `k_rows`, and calling `run_chunked`.
3. `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`:
   - Routes chunked/extend QSA prefill batches (contiguous and paged-gathered K/V) through `sparse_gqa_prefill_chunked` when supported, and forwards `max_q` to the Triton fallback to avoid a `.max().item()` host sync.
4. `test/registered/kernels/ops/attention/qsa/test_sparse_gqa_prefill_sm120.py`:
   - Widens device skip condition to `major < 8` and adds chunked/ragged extend bit-exact parity tests covering multi-chunk prefixes, skewed ragged batches, and both BF16 and FP4-dequantized KV inputs.

## Accuracy Tests

- Verified **0 / 367,005,696 bit differences** vs. reference across ragged skewed prefills (`0 / 31.5M`), 4x16K sequential chunks (`0 / 67.1M` per chunk), and `32 x 32K + 512` extend batches (`0 / 67.1M`).
- End-to-end on Qwen4-35B-A3B-FP8: `KL = 0.000000`, `1,325/1,325` (`100.0%`) top-1 match, and `21,975/21,976` (`99.9954%`) multi-chunk 22K sparse attention parity.

## Speed Tests and Profiling

Measured on NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, Qwen4-35B-A3B-FP8, 10 QSA layers, `topk = 2048`):

| Workload | Triton Fallback (ms) | CUDA Chunked (ms) | Speedup |
|---|---:|---:|---:|
| 64K Chunk 1 (`16K q / 32K kv`) | `11.56` | `7.92` | `1.46x` |
| 64K Chunk 2 (`16K q / 48K kv`) | `12.39` | `8.72` | `1.42x` |
| 64K Chunk 3 (`16K q / 64K kv`) | `12.39` | `8.72` | `1.42x` |
| 64K Chunk 4 (`16K q / 64K+ kv`) | `12.38` | `8.72` | `1.42x` |
| `32 x 32K + 512` concurrent extend | `11.76` | `9.95` | `1.18x` |

Combined in full long-context prefill (0% prefix cache):
- `64K` prompt: `28.1K tok/s` (`+10.5%`, `-250 ms` TTFT; `-121.0 ms` from Chunks 2-4 alone).
- `116K` prompt: `27.6K tok/s` (`+11.1%`, `-478 ms` TTFT).

## Verification

```bash
pytest test/registered/kernels/ops/attention/qsa/test_sparse_gqa_prefill_sm120.py -v
```

Thank you for reviewing!
