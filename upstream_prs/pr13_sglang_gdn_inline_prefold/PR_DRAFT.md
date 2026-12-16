# `[Perf] gdn: Add opt-in zero-spill inline ReplaySSM pre-fold for BF16 circular rings`

## Summary

Adds an opt-in (`SGLANG_GDN_INLINE_PREFOLD=1`, registered in `Envs`, default `False`) zero-spill inline pre-fold path for BF16 circular GDN ReplaySSM speculative decoding (radix-disabled, untracked verifies). Instead of folding every request's BF16 checkpoint in a separate post-verify launch (`fold_every_commit=True`), near-full circular ring rows (`write_pos >= L - 2 * width + 1`) are compacted into a per-step worklist on layer 0 and folded **in place inside the verify kernel** right before projecting the draft window while the freshly folded BF16 checkpoint tile is still live in registers.

## Motivation

For BF16 GDN checkpoints under `--enable-linear-replayssm-spec`, upstream currently forces `fold_every_commit=True` in both `spec_utils.py` and `HybridLinearAttnBackend.update_mamba_state_after_mtp_verify`, triggering a full-pool `commit_gdn_replayssm_circular` launch across all 30 GDN layers after every speculative verify step. At high concurrency (`B = 704-896`, `d = 3`, `L = 16`), this post-verify commit reads and rewrites every active request's `[HV, V, K]` checkpoint every step, costing **~3.4 ms/step** on SM120.

When folding is deferred until a row approaches ring capacity (`write_pos >= L - 2 * width + 1`), only `~1/4` of rows need folding on any given step, and folding them inline inside verify eliminates both the post-verify commit launch and the extra checkpoint DRAM round-trip. Splitting normal rows (Launch 1, stock `gdn_replayssm_spec_circular_kernel` with early exit on prefold rows) from compacted prefold rows (Launch 2, persistent `_gdn_replayssm_prefold_verify_kernel` with `BV = 32`, `num_warps = 1`, `num_stages = 1`, and window gates computed after the K-loop) prevents register spilling across SM80-SM120 and avoids idle CTAs when few rows cross threshold.

## Modifications

1. `python/sglang/srt/environ.py`:
   - Registers `SGLANG_GDN_INLINE_PREFOLD = EnvBool(False)` in `Envs`.
2. `python/sglang/kernels/ops/attention/linear/gdn_replayssm_spec_decode.py`:
   - Adds `SKIP_PREFOLD_WIDTH` early-exit guard to `gdn_replayssm_spec_circular_kernel`.
   - Adds `_prepare_prefold_rows` / `prepare_prefold_rows` / `drain_gdn_replayssm_rows` to compact prefold rows into `(fold_rows, fold_count)` and drain exceptional/flushed or non-verify rows across all layers using `_compact_commit_tile`.
   - Adds zero-spill persistent `_gdn_replayssm_prefold_verify_kernel` reproducing the exact compensated BF16 fold and verify math bit-for-bit.
   - Adds `INLINE_PREFOLD` and optional `TRACK_PENDING_SLOT` cursor updates to `_advance_gdn_spec_cursors_kernel` and skips `commit_gdn_replayssm_circular` inside `commit_gdn_replayssm_after_verify` when `inline_prefold=True`.
3. `python/sglang/srt/mem_cache/memory_pool.py` & `python/sglang/srt/mem_cache/kv/state_storage.py`:
   - Allocates `replayssm_pending_slot` (only when `SGLANG_GDN_INLINE_PREFOLD=1`) before CUDA graph capture.
   - Adds `gdn_inline_prefold_width`, `drain_gdn_replayssm_units`, `drain_all_replayssm_history`, and `invalidate_replayssm_slots` on `MambaPool`, hooked cleanly into `clear_slots`, `copy_from`, `get_cpu_copy`, `load_cpu_copy`, and `StateStorage.{reset_request_rows,release,clear}`.
4. `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/layers/attention/linear/gdn_backend.py`, & `python/sglang/srt/speculative/spec_utils.py`:
   - Drains any deferred ring entries on layer 0 before non-verify `forward_decode` / `forward_extend` / breakable prefill graph replay.
   - Wires graph-safe `(fold_rows, fold_count)` buffers and `prepare_prefold_rows` into `GDNAttnBackend._replayssm_target_verify`, and passes `inline_prefold` / `pending_slot` from both commit entry points (`spec_utils.py` and `HybridLinearAttnBackend.update_mamba_state_after_mtp_verify`).
   - Completely inert (`0` overhead, exact stock code path) when `SGLANG_GDN_INLINE_PREFOLD=0` (default) or when radix cache / mamba tracking / non-BF16 states are enabled.
5. `test/registered/attention/unittests/gdn/test_gdn_replayssm_inline_prefold.py`:
   - Adds CPU unit tests for split worklist dispatch (`n_fold = 0`, lockstep `B = 896`, mixed padding/flush, tracking) and 6x300-step FP64-checked circular ring equivalence (`L = 16, D = 3`, `L = 16, D = 4`, `L = 32, D = 4`).
   - Adds CUDA bit-exact parity tests comparing Triton inline pre-fold + drain against stock lazy-fold across multi-wrap sequences, padding slots (`-1`), and zero-accepted steps.

## Accuracy Tests

- **0 bit differences** across 7,888 wraps (`B = 896, L = 16, D = 3`), 4,540 wraps (`B = 896, L = 32, D = 4`), lockstep `n_fold == B`, and CUDA graph replay.
- End-to-end on Qwen4-35B-A3B-FP8 (MTP-2 `d = 3`, `B = 896`, `L = 16`):
  - `KL = 0.000000`, `1,325/1,325` (`100.0%`) top-1 match vs. baseline.
  - `B = 512 x 1,300`-token multi-wraparound ring stress test: `512/512 OK`, `8/8` probes (`1,660/1,660` exact tokens), `0/504` background corruptions, `0/512` cross-request leaks.

## Speed Tests and Profiling

Measured on NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120, 30 GDN layers, BF16 checkpoints):

| Configuration | Baseline Verify+Commit (ms/step) | Inline Pre-Fold (ms/step) | Savings |
|---|---:|---:|---:|
| `B = 896, L = 16, D = 3` | `31.491` | `28.053` | **`-3.438 ms/step`** |
| `B = 704, L = 16, D = 3` | `25.121` | `22.433` | **`-2.688 ms/step`** |
| `B = 896, L = 32, D = 4` | `35.421` | `33.424` | **`-1.997 ms/step`** |

- End-to-end at `B = 896` (`MTP-2 d = 3, L = 16`): steady decode throughput increased from `17,675` to **`18,375.2 tok/s`** (`+700 tok/s`, `15,098.9 tok/s` wall-clock aggregate).

## Verification

```bash
pytest test/registered/attention/unittests/gdn/test_gdn_replayssm_inline_prefold.py -v
```

Thank you for reviewing!
