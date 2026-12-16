# `[Perf] [NVIDIA] gdn: Add kS=3 CUDA verify conv and opt-in lazy conv-state commit`

Depends on #55489.

## Summary

This PR extends the CUDA GDN target-verify conv kernel from #55489 to support `draft_token_num = 3` (MTP-2 `d = 3`) in addition to `(4, 8)`, and adds an opt-in `SGLANG_GDN_LAZY_CONV_COMMIT=1` path that keeps accepted conv history in each request's deduplicated window scratch across consecutive target-verify steps instead of scattering `conv_states` across all 30 GDN layers after every verify step.

## Problem

In high-batch GDN speculative decoding (`B = 704`, 30 GDN layers, `dim = 8192`, BF16 conv states):

1. `gdn_verify_conv` in #55489 currently restricts `_SUPPORTED_DRAFT_TOKENS` to `(4, 8)`, leaving `MTP-2` (`draft_token_num = 3`) on the slower Triton fallback.
2. After every target-verify step, `commit_gdn_replayssm_after_verify` launches `fused_conv_window_scatter_with_mask` to scatter 3-element conv histories from `intermediate_conv_window` back into `conv_states` for all 30 layers (~2.98 ms/step isolated across conv verify, scatter, and commit on RTX PRO 6000 Blackwell), even though the very next step is almost always another target-verify step that only needs that same 3-element slice.

## Changes

1. `python/sglang/kernels/jit/csrc/mamba/gdn_verify_conv.cuh` & `python/sglang/kernels/ops/mamba/gdn_verify_conv.py`:
   - Adds `kS == 3` bit-exact BF16 window packing (`_SUPPORTED_DRAFT_TOKENS = (3, 4, 8)`).
   - Adds an optional `pending_step` cursor (`conv_lazy` wrapper): when `pending_step[wrow] >= 0`, each thread reads the accepted 3-element BF16 history directly from its owned window row using shift/mask extraction (`half_at`, strict-aliasing clean) before overwriting it and skips the speculative writeback to `conv_states`.
2. `python/sglang/kernels/ops/attention/linear/gdn_replayssm_spec_decode.py`:
   - Adds `commit_conv_step`, a single lightweight Triton launch updating (or clearing) per-request-unit pending conv offsets and physical slot mappings.
   - Extends `commit_gdn_replayssm_after_verify` with optional `conv_pending_step`, `conv_pending_slot`, and `defer_conv` arguments to skip the 30-layer conv scatter when deferred and untracked, and to fall back cleanly to eager scatter when tracking or adaptive width changes occur.
3. `python/sglang/srt/environ.py`, `python/sglang/srt/mem_cache/memory_pool.py`, `python/sglang/srt/mem_cache/kv/state_storage.py`, `python/sglang/srt/layers/attention/linear/gdn_backend.py`, `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/speculative/spec_utils.py`:
   - Registers `SGLANG_GDN_LAZY_CONV_COMMIT = EnvBool(False)`.
   - Places lazy-conv eligibility, commit options, and drain helpers directly on `MambaPool` (no cross-layer private imports), gated on static, radix-disabled SM80+ CUDA GDN pools (`disable_radix_cache=True`, non-KDA, BF16 conv, even dim, deduplicated window matching `draft_token_num + 2`).
   - Materializes pending windows before any non-verify decode, prefill, breakable prefill graph replay, Triton fallback (per-step only, reset in `init_forward_metadata_out_graph` and commit so graph replays are never poisoned), `MambaPool.copy_from`, or `MambaPool.get_cpu_copy` (CPU-backed retraction); invalidates matching `pending_slot` cursors on `clear_slots`, `load_cpu_copy`, and `StateStorage.release` / `clear`, and resets unit cursors to `-1` on slot reset/reuse.
4. `test/registered/kernels/ops/mamba/test_gdn_verify_conv_cuda.py` & `test/registered/unit/layers/attention/test_gdn_prefill_backend_policy.py`:
   - Extends bitwise Triton parity, pad-row, CUDA graph replay, layout-gate, and policy tests to `draft in (3, 4, 8)` (unsupported width check updated to `5`).
   - Adds `test_lazy_conv_commit_entry_points_drain_slot_reuse_and_cuda_graph` (exercising `commit_gdn_replayssm_after_verify`, `MambaPool.drain_all_pending_conv`, `invalidate_pending_conv_slots`, and mutated CUDA graph replay) and `TestGdnVerifyConvBitPackingCpu` (64 reordered sequences with stale scratch reuse and mid-stream drains).

## Benchmark Results

Measured on NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, 96 GB), Qwen4-35B-A3B-FP8 (30 GDN layers, `dim = 8192`), `B = 704`, MTP-2 (`d = 3`), 0%-prefix-cache EN+ZH+Code+Math concurrent stress benchmark:

| Metric | Eager Conv Scatter | `SGLANG_GDN_LAZY_CONV_COMMIT=1` + `kS=3` | Delta |
|---|---:|---:|---:|
| Steady-state decode throughput | `16,240.3 tok/s` | `16,695.3` mean / `16,707.1` peak | `+455.0 tok/s` (`+2.8%`) |
| Isolated conv verify + commit time (30L) | Baseline | `-2.98 ms/step` (`1.874 + 0.629 + 0.478 ms`) | `-2.98 ms/step` |
| Teacher-forced logit parity | Reference | `KL = 0.000000`, `1,325/1,325` top-1 | Bit-exact |
| `B = 96` canary cross-request check | Baseline | `24/24` canaries PASS, `0/96` contamination | PASS |

## Verification

```bash
pytest test/registered/kernels/ops/mamba/test_gdn_verify_conv_cuda.py -v
```

Thank you for reviewing!
