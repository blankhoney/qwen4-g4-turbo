# `[Perf] logits: Add opt-in BF16 GraphSharedOutput logits buffer with lazy FP32 promotion`

## Summary

This PR adds an opt-in `SGLANG_OPT_BF16_GRAPH_LOGITS_BUFFER=1` mode for single-GPU uncapped BF16 models that stores `GraphSharedOutput` logits natively in BF16 and lazily promotes to FP32 only when non-greedy sampling, logprobs, penalties, grammar, watermarking, or custom logit processors are requested.

## Problem

On large-vocabulary models (e.g., `vocab_size = 248,320`) at high speculative verify concurrency (`B = 704`, MTP-2 `d = 3`, `rows = 2112`), `GraphSharedOutput` always allocates an FP32 `(max_rows, vocab_size)` buffer (~2.1 GB per buffer) and casts BF16 LM-head outputs to FP32 on every target-verify and draft-decode step:

- Target verify spends ~2.15 ms casting BF16 to FP32 and doubles memory traffic for greedy `ArgmaxKernel` (~0.71 ms).
- Draft decode (`topk = 1`) spends ~0.68 ms converting BF16 to FP32 and ~0.25 ms reading FP32 in partial argmax.
- For greedy verification/decoding on uncapped BF16 LM heads, `ArgmaxKernel<bfloat16>` is strictly order-preserving (`KL = 0.000000`), making the eager FP32 cast and 2x memory footprint pure overhead.

## Changes

1. `python/sglang/srt/environ.py` & `python/sglang/srt/model_executor/graph_shared_output.py`:
   - Registers `SGLANG_OPT_BF16_GRAPH_LOGITS_BUFFER = EnvBool(False)`.
   - Allocates a BF16 `GraphSharedOutput` buffer only when opted in and eligible (`model_runner.dtype == torch.bfloat16`, CUDA via `is_cuda()` excluding ROCm/HIP, `tp_size == 1`, `attn_dp_size == 1`, no `final_logit_softcapping`, no `enable_lm_head_fp32`, no `enable_lm_head_output_fp32`, no `enable_fp32_lm_head`, no `speculative_use_rejection_sampling`, and `rl_on_policy_target is None`).
2. `python/sglang/srt/layers/logits_processor.py`:
   - Guards `_borrow_logits_buffer_storage` to float/BF16/FP16 `lm_head.weight` tensors and drops non-FP32 `out` buffers before FP32-output `torch.mm`.
   - Keeps LM-head BF16 output directly in the BF16 shared buffer when no FP32-requiring option (`extend_return_logprob`, `return_full_logits`, softcap, bias, etc.) is active, avoiding redundant self-copies when storage is already borrowed.
   - Restricts `_copy_logits_to_buffer`'s identity fast-return to FP32 tensors and safely bypasses a BF16 shared buffer whenever a batch falls back to FP32 output.
3. `python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py`:
   - Supplies the shared BF16 buffer to single-path (`topk == 1`, non-rejection-sampling) draft decode graphs (composable with #56509's shared draft buffer reuse).
4. `python/sglang/srt/sampling/sampling_pipeline.py`, `python/sglang/srt/layers/logprob_processor.py`, `python/sglang/kernels/ops/sampling/__init__.py`, `python/sglang/srt/speculative/eagle_utils.py`, `python/sglang/srt/speculative/eagle_post_verify_graphs.py`, `python/sglang/srt/speculative/dflash_utils.py`:
   - Lazily promotes BF16 logits to FP32 for non-greedy sampling, logit edits, logprobs, watermarking, observers, sparse UNO verify, and non-greedy DFlash verify.
   - Ensures `sampling.softmax` honors its FP32 output contract when `temperatures is None`.
   - Includes `logits_output.next_token_logits.dtype` in `eagle_post_verify_graphs` cache keys.
5. `test/registered/unit/model_executor/test_bf16_graph_logits_buffer.py`:
   - Adds CPU unit tests covering all eligibility guards, buffer borrowing/fallback, `softmax` FP32 promotion, `compute_spec_logprobs`, and `SamplingPipeline` lazy promotion.

## Benchmark Results

Measured on NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, 96 GB), Qwen4-35B-A3B-FP8, `B = 704`, MTP-2 (`d = 3`, `vocab_size = 248,320`), 0%-prefix-cache EN+ZH+Code+Math concurrent stress benchmark:

| Metric | FP32 Shared Buffer | `SGLANG_OPT_BF16_GRAPH_LOGITS_BUFFER=1` | Delta |
|---|---:|---:|---:|
| Steady-state decode throughput | `15,104.3 tok/s` | `15,604.6 tok/s` | `+500.3 tok/s` (`+3.3%`) |
| Shared logits + graph temp VRAM | Baseline | `-2.0 GiB` | `-2.0 GiB` |
| Teacher-forced logit parity | Reference | `KL = 0.000000`, `1,325/1,325` top-1 | Bit-exact |
| Mixed-sampling & `B = 96` canary test | Baseline | `0/96` cross-request contamination | PASS |

## Verification

```bash
pytest test/registered/unit/model_executor/test_bf16_graph_logits_buffer.py -v
```

Thank you for reviewing!
