# `[Perf] gdn: Enable SM-aware context-parallel dispatch for skewed FlashInfer prefill`

## Summary

Enables caller-side, SM-aware context-parallel (`use_cp=True`) selection for skewed multi-sequence FlashInfer GDN prefills in `FlashInferGDNKernel.extend()`, using host sequence lengths already available in `forward_batch.extend_seq_lens_cpu` (zero D2H synchronization).

## Motivation

In FlashInfer's `chunk_gated_delta_rule(..., use_cp="auto")`, FlashInfer enables context parallelism only for single-sequence prefills (`batch_size == 1`) because its heuristic inspects `cu_seqlens.shape[0]` without copying `cu_seqlens` back to host. Upstream FlashInfer PR #10741 (which attempted a D2H copy inside FlashInfer to detect skewed multi-sequence batches) was closed as won't-fix with the recommendation to perform skew detection in the caller where host sequence lengths already exist.

In SGLang's continuous batching, a single long prompt frequently shares a prefill batch with several short prompts (e.g., `[24576, 2730, 2730, 2729]`). Under `use_cp="auto"`, `batch_size = 4` disables CP and schedules the 24K straggler sequentially across only `HV` CTAs, leaving most SMs idle on high-SM GPUs (e.g., 132-188 SMs on H100/B200/RTX PRO 6000) while a naive SM-blind threshold regresses smaller-SM GPUs (e.g., 70 SMs).

## Modifications

1. `python/sglang/srt/layers/attention/linear/gdn_backend.py`:
   - Forwards `extend_seq_lens_cpu=getattr(forward_batch, "extend_seq_lens_cpu", None)` into `self.kernel_dispatcher.extend(...)` (zero D2H copy).
2. `python/sglang/srt/layers/attention/linear/kernels/gdn_flashinfer.py`:
   - Adds cached `_device_sm_count(device_index)` and `_should_force_skew_cp(extend_seq_lens_cpu, num_heads, num_sms, num_state_checkpoints)` returning `True` only when:
     - `2 <= len(seq_lens) <= 64`, `max_seq_len >= 4096`, `num_state_checkpoints == 0`, and
     - `max_seq_len * num_sms > 4.0 * total_seq * num_heads` (straggler wave imbalance ratio exceeds `4.0x` on the current GPU's SM count).
   - Adds `_select_prefill_use_cp(...)` and falls back cleanly to `use_cp="auto"` if an older FlashInfer build raises `ValueError` for `use_cp=True` on multi-sequence inputs.
3. `test/registered/unit/layers/attention/test_gdn_flashinfer_alignment.py`:
   - Adds CPU unit tests `test_skew_cp_policy_sm_aware` (verifying skewed batches trigger on 170-188 SM GPUs, stay `"auto"` on 70-SM GPUs where `ratio = 3.28 < 4.0`, and respect uniform batches, checkpoints, and `max_seq_len < 4096`) and `test_extend_falls_back_to_auto_when_forced_cp_raises`.

## Accuracy Tests

- Uses FlashInfer's existing `use_cp=True` path without modifying kernel math; `KL = 0.000000`, `1,325/1,325` (`100.0%`) top-1 token match on Qwen4-35B-A3B-FP8.

## Speed Tests and Profiling

- On skewed `[24576, 2730, 2730, 2729]` prefill on NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, 188 SMs, `HV = 32`, `ratio = 4.41 > 4.0`):
  - End-to-end skewed prefill throughput improved from `26.6K` to **`28.9K tok/s` (`+8.7%`, `-100 ms` straggler latency)** (consistent with FlashInfer #10741's `2.84 -> 1.09 ms` = `2.6x` GDN kernel speedup on the same shape).
- On a 70-SM GPU (`ratio = 3.28 < 4.0`), policy stays `"auto"`, avoiding the regression reported on smaller-SM GPUs in FlashInfer #10741.
- Uniform batches (`[8192, 8192, 8192, 8192]`) and `B = 1` batches remain on `"auto"` (`0%` overhead).

## Verification

```bash
pytest test/registered/unit/layers/attention/test_gdn_flashinfer_alignment.py -v
```

Thank you for reviewing!
