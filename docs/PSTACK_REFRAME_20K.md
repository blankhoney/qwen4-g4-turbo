# Reframing the `15,104 -> 20,000 tok/s` (`KL=0.000000`) & `b=1` Single-G4 Problem

> **Method:** `pstack` `reframe` + `principle-attack-the-premise` + `principle-redesign-from-first-principles`.
> **Live Ground Truth Files:** `experiments_b/results/trace_b3b_mtp2_b704_15k.json` (`112.78 ms`, `0.64 ms` idle, `15,104.3 tok/s` @ `B=704`, `MTP-2 d=3`, `KL=0.000000`), `experiments_b/results/hb_B3b_mtp2_d3_b704_qsa_b3_act1024_20261216T055218Z.json`, `benchmarks/results/round3/parity_5a_r3m1.json`, `benchmarks/results/round3/r3m1_high_m_dense_bench.json`, `benchmarks/results/round3/triton_moe_r3_evolved/evolution_stats_r3m2_high_m.json`, and Iter 23 `b=1` (`586.2 tok/s`, `7.042 ms`).

---

## 0. Problem Disambiguation (Which Problem Are We Actually In?)

"Push single-GPU G4 96GB concurrent decode from `15,104` to `20,000 tok/s` (and `b=1` past `586 tok/s`) with `KL=0.000000`" can name three distinct systems problems:

1. **Cold-Weight Roofline Saturation** (*Fixed-Weight Bound*): `T_step(B)` stays flat as `B` grows (`T_0 >> c·B`), and routed MoE weights (`fused_moe_kernel`) consume `>60%` of GPU wall.
2. **Host-Dispatch Starvation** (*Launch / Sync Bound*): `gpu_idle_pct_wall > 10%` with multi-millisecond gaps (`>20 µs`) between kernel bursts while CPU Python scheduling catches up.
3. **Linear Per-Request Materialization Asymptote** (*Pipeline-Breaker Bound*): `T_step(B) = T_0 + c·B` has `c·B >> T_0`, GPU stays `>99%` busy, and per-token/per-request non-weight memory passes (state scans, intermediate buffers, unmerged projections, redundant casts) cap `lim_{B->inf} (B·AL)/(T_0 + c·B) = AL/c`.

**Which one we picked and why:** Live `B3b` data proves concurrent `B=704` is **Problem 3 (Linear Per-Request Materialization Asymptote)** — NOT Problem 1 and NOT Problem 2:
- `trace_b3b_mtp2_b704_15k.json`: `Wall = 112.78 ms`, `GPU Busy = 112.14 ms`, **`GPU_IDLE_HOST_GAP = 0.64 ms (0.57%)`, ZERO gaps `>20 µs`** (eliminates Problem 2).
- `fused_moe_kernel` is `25.74 ms` (`22.8%` of wall) across `41` layers (`627.8 µs/L`) vs `22.63 ms` cold-weight STREAM floor (`41 × 552 µs` @ `1,459 GB/s`) -> already **`87.9%` of physical STREAM** (eliminates Problem 1 at high `B`).
- Across `B ∈ {384, 448, 512, 576, 640, 704}`, live `B3`/`B3b` fits **`T_step(B) ≈ 26.0 ms + 0.128 ms/req · B`**: **`77.6%` (`90.1 ms`) of the step is the linear slope `c·B`**, whose infinite-batch asymptote is `AL / c ≈ 2.48 / 0.000128 = 19,375 tok/s`! Meanwhile, solo `b=1` (`7.042 ms`, `MoE = 2.71 ms = 38.5%` at `99.3%` STREAM) sits in **Problem 1 + Speculative Acceptance Efficiency**.

---

## 0.5 Attack the Premise Audit (5 Refuted Premises Before Writing Code)

| Premise Every Prior Plan Assumed | Direct Observation From Our Live Data | What Changes Immediately |
|---|---|---|
| **P1:** *"Push `B` higher (`704 -> 896`) and shrink fixed MoE weights (`T_0`) to hit `20K`."* | Live `T_step(B) = 26.0 + 0.128·B` asymptotes at **`19,375 tok/s` even at `B = ∞`**; `fused_moe_kernel` (`25.74 ms`) is already `87.9%` of cold STREAM. | **Attack the linear per-request slope `c` (`0.128 -> 0.088 ms/req`)**, not `T_0`! Every `-10 µs/req` cut in `c` lifts the asymptote by `+1,640 tok/s`. |
| **P2:** *"Inter-phase GPU idle gaps (`6.2–7.6 ms`) are a major `B=704` optimization."* | `trace_b3b_mtp2_b704_15k.json` measured **`GPU_IDLE_HOST_GAP = 0.64 ms (0.57%)`** (the earlier `6–7 ms` was a partial profiler window artifact). | **Drop host-gap chasing at `B=704`**; spend zero Hillclimb turns on `0.64 ms`. |
| **P3:** *"Wide speculation (`DFlash2 W=6/8`, higher `AL`) beats narrow native `MTP-2 d=3` at high batch."* | Live Baton 2 Pareto: `DFlash2 W=8 B=320` = `10,626`, `W=6 B=384` = `12,118`, `W=4 B=384` = `12,839` vs **`MTP-2 d=3 B=704` = `15,104 tok/s`**. | Above `M >= 1,280`, **acceptance yield per verified token (`AL/W`)** (`0.87` vs `0.61`) and zero draft-KV footprint beat raw `AL`. Optimize `MTP-2 d=3` (and re-test `MTP-3 d=4` only after cutting `M`-linear cost!). |
| **P4:** *"Online FP8 dense (`R3-M1`) fails `KL=0.0` on just one outlier prompt, and `cutlass_80` (`3.16 ms`) is a cuBLAS bug."* | `parity_5a_r3m1.json` shows drift across **all 6 prompts** (`KL=0.029..0.121`, `top1=92.6..98.0%`). Source inspection of `hyperconnection.py` shows the 84 `cutlass_80` calls are `F.linear([M,256], W_up[8192,256])` materializing a `34.6 MB` intermediate tensor! | **Keep target dense BF16** (`KL=0.000000`). Kill all `84` `cutlass_80` calls + `hc_combine` (`5.01 ms`) + `87` `rmsnorm` (`1.14 ms`) by **eliminating the HyperConnection materialization (`-11.08 GB/step`, `-6.5 to -7.5 ms`)**! |
| **P5:** *"Target `softcap_inplace_logits` (`2.15 ms`) is required math, and MTP draft `lm_head` (`2.44 ms` Marlin NVFP4) can't be touched without KL drift."* | `softcap.py` runs `APPLY_SOFTCAP=False, CAST_TO_FP32=True` (pure wasted `BF16->FP32` cast!). And in lossless speculative decoding, **draft-only quantization CANNOT alter target distribution (`KL=0.000000` guaranteed)**! | Delete all `4.25 ms` target greedy post-GEMM waste (`softcap`+`cast`+`argmax<float>`) with L2-chunked BF16 argmax (`+2.1 GiB` VRAM!), AND replace slow `2.44 ms` Marlin NVFP4 draft `lm_head` with SM120 FP8 TC (`~1.1 ms`, `KL=0.0`)! |

---

## 1. Ten Expert Terms Ranked by Impact on What Gets Built

1. **Late Materialization** — Deferring creation of wide intermediate arrays until after filtering or reduction so dead bytes never touch DRAM.
   - *Names in our trace:* `hyperconnection.py` writing `[M, 8192]` (`34.6 MB × 80 = 2.77 GB` W + `2.77 GB` R = `5.54 GB`) before `sigmoid * x_norm` mean, AND `lm_head` writing `[2112, 248320]` (`1.05 GB` BF16 -> `2.10 GB` FP32) solely to take `argmax`.
   - *Confirmed source:* DuckDB's [late_materialization.cpp](https://github.com/duckdb/duckdb/blob/main/src/optimizer/late_materialization.cpp).
   - *Lets you ask an agent for:* "Replace `[M, 8192]` HyperConnection intermediate and `[M, V]` target logit buffer with late-materialized tiled reductions that only emit the final reduced `[M, 4]` weights and `int64[M]` argmax IDs."

2. **Pipeline Breaker** — Any operator that forces its full output buffer out to global memory before the next consumer can start, breaking register/L2 streaming.
   - *Names in our trace:* `cutlass_80` (`3.16 ms`) -> `triton_poi_fused_mean_mul_sigmoid` (`0.98 ms`) -> `hc_combine` (`5.01 ms`) -> `grouped_gemma_rmsnorm` (`1.14 ms`), and `target_lm_head` (`5.18 ms`) -> `softcap_inplace_logits` (`2.15 ms`) -> `converting_copy` (`0.68 ms`) -> `argmax<float>` (`1.42 ms`).
   - *Confirmed source:* DuckDB's push-based [pipeline.cpp](https://github.com/duckdb/duckdb/blob/main/src/parallel/pipeline.cpp) (`pipeline` / `sink` boundaries).
   - *Lets you ask an agent for:* "Audit every `>0.5 ms` kernel chain in `trace_b3b_mtp2_b704_15k.json` for pipeline breakers and fuse each chain across its L2/register boundary."

3. **Deferred Retirement (Reorder-Buffer Lazy Commit)** — Buffering speculative state deltas in a compact ring and folding them into architectural state only when the ring fills or a serialization barrier occurs, instead of rewriting architectural state every cycle.
   - *Names in our trace:* `gdn_replayssm_compact_commit_tiled_kernel` (`7.41 ms`) + `_fused_conv_window_scatter_with_mask_kernel` (`1.88 ms`) flushing `~19%` of rows at `L=16` (cut in half at `L=32`, or folded inline inside Step `t+1` verify via `KDAAttnBackend`'s `accept_count` pattern!).
   - *Confirmed source:* CPU [Reorder buffer](https://en.wikipedia.org/wiki/Reorder_buffer) (out-of-order speculative retirement) and SGLang [PR #55489](https://github.com/sgl-project/sglang/pull/55489) (`ReplaySSM`).
   - *Lets you ask an agent for:* "Move GDN `ReplaySSM` commit from `L=16` (`19%` flush) to `L=32` (`~9%` flush) or inline lazy retirement inside the next step's verify tile, flushing eagerly only before non-spec barriers."

4. **Asymptotic Slope (`AL / c` Roofline)** — In `T(B) = T_0 + c·B`, throughput saturates at `AL / c`, making per-request cost `c` (not fixed weight floor `T_0`) the binding limit once `c·B > T_0`.
   - *Names in our trace:* `B3`/`B3b` scaling from `B=384 -> 704` (`26.0 ms + 0.128 ms/req · B`), where `c·B = 90.1 ms` (`77.6%`) caps `B -> ∞` at `19.4K` until `c` drops.
   - *Confirmed source:* Williams et al., [Roofline: An Insightful Visual Performance Model](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html).
   - *Lets you ask an agent for:* "Rank every proposed Hillclimb commit by `Δc` (`µs/req` cut) and `Δ(AL/c)`, rejecting `T_0`-only work while `c·B > 3·T_0`."

5. **Draft–Target Precision Asymmetry** — In lossless speculative verification, the target model must remain mathematically exact (`KL=0.000000`), whereas the draft model's weights/GEMMs may use lower precision freely because target rejection sampling corrects any proposal drift exactly.
   - *Names in our trace:* `Marlin` NVFP4 draft `lm_head` (`2.44 ms` at `M=704`) + `_draft_topk1_partial_argmax` (`0.51 ms`) vs SM120 FP8 rowwise draft-only `lm_head` (`~1.1 ms`, `KL=0.000000` guaranteed!).
   - *Confirmed source:* Leviathan et al., [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192) and Gloeckle et al., [Multi-token Prediction](https://arxiv.org/abs/2404.19737).
   - *Lets you ask an agent for:* "Quantize ONLY the MTP draft `lm_head` to SM120 FP8 rowwise while keeping the target `lm_head` exact BF16, verifying `KL=0.000000` and unchanged `AL`."

6. **Epilogue Fusion** — Folding activation, scaling, quantization, or residual reduction directly into the GEMM register store phase so intermediate tiles never round-trip through HBM/GDDR7.
   - *Names in our trace:* `moe_sum_reduce` (`1.49 ms`) + `_fused_gate_sigmoid_mul_add` (`0.53 ms`) + `act_and_mul` (`0.91 ms`) + the `+5.8 ms` MoE non-weight growth from `M=192` (`658 µs`) to `M=2,048` (`767 µs`).
   - *Confirmed source:* NVIDIA [CUTLASS Efficient GEMM (Epilogue)](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html) and SGLang [PR #55496](https://github.com/sgl-project/sglang/pull/55496) (`moe_finalize_gate_add`).
   - *Lets you ask an agent for:* "Enable bitwise-equal `moe_finalize_gate_add` (`#55496`) and prototype fused `gate_up + SiLU + block-FP8 quant` epilogue preserving exact FP32 `[128,128]` scales."

7. **IO-Aware Tiling** — Sizing SRAM/register tiles (`block_v`, vocab chunks, packed query rows) so the large operand streams from DRAM once while small reused operands stay resident in registers or L2.
   - *Names in our trace:* `gdn_replayssm_spec_circular_kernel` (`19.12 ms`) duplicating `q/k` + ring `k_cache` across 2 V-tiles (`block_v=64 -> 128`), `_qsa_fp4_pack3_single_pass_kernel` (`19.4 -> 2.13 ms`!), and 16-slice L2-resident `lm_head` (`65 MB < 128 MB` SM120 L2!).
   - *Confirmed source:* Dao et al., [FlashAttention: IO-Aware Exact Attention](https://arxiv.org/abs/2205.14135) and [SonicMoE](https://github.com/Dao-AILab/sonic-moe).
   - *Lets you ask an agent for:* "Sweep `block_v=128` on `gdn_replayssm_spec_circular_kernel` and size vocab-chunked BF16 `lm_head` slices strictly below SM120's `128 MB` L2."

8. **Transient Resource Aliasing** — Reusing a single scratch VRAM arena across non-overlapping graph phases instead of pinning permanent per-phase buffers.
   - *Names in our trace:* `B=704` hitting `peak_kv_usage = 0.98` (`96,953 / 97,887 MiB`) because FP32 target logits (`2.1 GiB`), CUDA graph workspaces, and `ReplaySSM` ring buffers reserve separate non-aliased memory that crowds out KV slots for `B=768` and `L=32`.
   - *Confirmed source:* Unreal Engine [Render Dependency Graph (Transient Resources)](https://dev.epicgames.com/documentation/en-us/unreal-engine/render-dependency-graph-in-unreal-engine) and vLLM [PagedAttention](https://arxiv.org/abs/2309.06180).
   - *Lets you ask an agent for:* "Eliminate the `2.1 GiB` FP32 logit buffer via chunked argmax and reclaim the VRAM into `--mem-fraction-static 0.85` to unlock `L=32` lazy fold and `B=768`."

9. **Interrupt / Event Coalescing** — Amortizing per-event host/network/IPC framing across small bursts so host CPU stays well below saturation while tail latency stays bounded.
   - *Names in our trace:* `--stream-interval 4`, `--batch-notify-size 64`, `--tokenizer-worker-num 4`, `--detokenizer-worker-num 4`, which kept `stream` (`12,762 tok/s`) within `0.17%` of `nonstream` (`12,784 tok/s`) at `15.1K` steady — while `chunk_itl_p99 = 805 ms` shows coalescing now needs Stage P2 tuning.
   - *Confirmed source:* Linux Kernel [NAPI Polling / Interrupt Coalescing](https://docs.kernel.org/networking/napi.html).
   - *Lets you ask an agent for:* "Sweep `--stream-interval ∈ {2,4}` and `--batch-notify-size ∈ {16,32,64}` in Stage P2 to halve `chunk_itl_p99` (`805 -> <400 ms`) with `<1%` steady throughput cost."

10. **Device-Initiated Graph Control Flow (Conditional Nodes)** — Branching or looping inside a single GPU command graph so dynamic per-step decisions (e.g., adaptive spec width `W` or `b=1` multi-step draft/verify loops) never pay host-sync latency.
    - *Names in our trace:* Solo `b=1` (`7.042 ms`, where `0.26 ms` host glue + multi-graph dispatch IS `3.7%` of wall, unlike `B=704`'s `0.57%`!) and adaptive width switching (`R3-A`).
    - *Confirmed source:* NVIDIA [Dynamic Control Flow in CUDA Graphs with Conditional Nodes](https://developer.nvidia.com/blog/dynamic-control-flow-in-cuda-graphs-with-conditional-nodes/).
    - *Lets you ask an agent for:* "In Stage P4 (`b=1`), replace Python-mediated multi-step draft/verify graph dispatch with a single chained/conditional CUDA graph."

---

## 2. Three Neighboring Fields That Solved the Exact Same Shape of Problem

1. **Columnar Analytical Databases (DuckDB / Velox)**
   - *What carries over:* **Late Materialization** and removing **Pipeline Breakers** map 1-to-1 onto our `12.98 ms` HyperConnection chain (`W_up` `[M, 8192]` -> `sigmoid` -> `hc_combine` -> `rmsnorm`) and `4.25 ms` logit chain (`lm_head` -> `softcap` -> `cast` -> `argmax`). Keeping vectors in registers/L2 instead of materializing wide intermediate tables recovers `~11–12 ms/step` with **zero approximation**.
   - *Where the analogy breaks:* Databases operate on selective predicates (dropping 90%+ of rows), whereas LLM layers process 100% of tokens through dense GEMMs; you cannot skip GEMM FLOPs via row pruning — only eliminate redundant DRAM round-trips and dead casts.
   - *Terms that come back:* Late Materialization, Pipeline Breaker, IO-Aware Tiling.

2. **Speculative CPU Microarchitecture & Kernel Packet Processing (Reorder Buffer / Linux NAPI)**
   - *What carries over:* **Deferred Retirement** (our `ReplaySSM` ring buffer `L=16 -> 32` and KDA-style inline fused-accept) directly mirrors a CPU Reorder Buffer decoupling speculative execution from architectural state writeback; **Event Coalescing** (NAPI) directly mirrors `--stream-interval` / `--batch-notify-size` keeping 48 vCPUs from choking at `15K–20K tok/s`.
   - *Where the analogy breaks:* A CPU ROB is tiny SRAM (`~512` entries), whereas our GDN `ReplaySSM` ring lives in precious GDDR7 (`~4.5 GiB` per `+16` ring depth at `B=704`), creating a hard VRAM trade-off against KV capacity (`peak_kv_usage=0.98`).
   - *Terms that come back:* Deferred Retirement, Draft–Target Precision Asymmetry, Event Coalescing.

3. **Real-Time GPU Rendering Engines (Unreal RDG / Vulkan Command Buffers)**
   - *What carries over:* **Transient Resource Aliasing** solves `B=704`'s `98%` KV pressure by reclaiming `2.1+ GiB` of single-phase FP32 logit/scratch allocations into the persistent KV/ring pool; **Device-Initiated Graph Control Flow** eliminates `b=1`'s host glue overhead (`Stage P4`).
   - *Where the analogy breaks:* Render graphs run mostly uniform per-pixel shaders with deterministic memory lifetimes; dynamic continuous batching has variable sequence lengths and stochastic acceptance lengths (`AL`), so graph buckets must remain discrete and bounded.
   - *Terms that come back:* Transient Resource Aliasing, Device-Initiated Graph Control Flow, Epilogue Fusion.

---

## 3. What Wasn't Mentioned Yet That Will Decide `20K` & Stages P2–P5

1. **`peak_kv_usage = 0.98` at `B=704` (`hb_B3b`) Is Blocking Both `L=32` Lazy Fold AND `B=768`!** Before testing `L=32` or `B=768`, **Prototype 2 (L2-Chunked BF16 Greedy `lm_head`, freeing `+2.1 GiB`) MUST land first** (or raise `--mem-fraction-static 0.80 -> 0.86`), otherwise `L=32` (`+4.5 GiB` ring) will starve KV slots and shrink max `B`!
2. **Draft–Target Asymmetry Is Untapped Gold:** Under `#109`'s strict `KL=0.000000` rule, target dense FP8 (`R3-M1`, `KL=0.069`) is forbidden — **but the MTP draft layer is 100% exempt from KL drift** because the lossless target rejects any bad draft token! Replacing `2.44 ms` Marlin NVFP4 draft `lm_head` with SM120 FP8 rowwise (`~1.1 ms`) is completely lossless.
3. **Greedy vs Non-Greedy (`temp > 0`) Dispatch Guard (`#108` / `#111`):** Skipping `softcap_inplace` (`CAST_TO_FP32`) and running L2-chunked BF16 argmax is bit-exact ONLY when `all_greedy` (and `final_logit_softcapping is None`) — sampled requests (`temp > 0`) MUST cleanly fall back to full logits without altering sampling probabilities.
4. **Stage P2 `wall/steady = 84.5%` Is Prefill + Drain Tail (`ttft_p95 = 2.74 s`, `chunk_itl_p99 = 805 ms`), NOT Decode Speed:** Lifting `wall/steady >= 92%` requires Stage P3 `--chunked-prefill-size` tuning + Stage P2 `--batch-notify-size` / scheduler drain tuning, not just faster decode kernels.

---

## 4. Rewritten Problem Statement & First-Principles Redesign (`20,000 tok/s` Ordered Hillclimb)

> **Rewritten Description:**
> On a single SM120 RTX PRO 6000 96GB (`1,459 GB/s` STREAM, `99.4%` GPU busy), `Qwen4-35B-A3B-FP8` `MTP-2 d=3` (`B=704`, `15,104 tok/s`, `KL=0.000000`) is **not** cold-weight-bound (`fused_moe_kernel` is `22.8%` of wall at `87.9%` STREAM) and **not** launch-bound (`0.57%` idle). It is bounded by a **linear per-request materialization asymptote** (`T_step = 26.0 + 0.128·B`, infinite-`B` ceiling `AL/c = 19,375 tok/s`) dominated by four pipeline breakers: (1) HyperConnection `[M, 8192]` materializations (`12.98 ms`), (2) GDN `block_v=64` duplicate reads + `L=16` commit flush + Triton `d=3` conv (`31.88 ms`), (3) target BF16->FP32 logit materialization (`4.25 ms` + `2.1 GiB`) + compute-bound Marlin NVFP4 draft `lm_head` (`2.95 ms`), and (4) unmerged MoE finalize/elementwise passes (`2.93 ms`). Redesigning these four paths from first principles using **Late Materialization**, **Deferred Retirement**, **IO-Aware Tiling**, **Epilogue Fusion**, and **Draft–Target Precision Asymmetry** cuts `c` from `0.128 -> ~0.088 ms/req` (`112.8 -> ~83–89 ms` @ `B=704`, unlocking `B=768` via **Transient Resource Aliasing**), pushing bit-exact (`KL=0.000000`) throughput to **`~19,000 – 21,000 tok/s`** (near the true `~21K` single-G4 BF16-dense physical ceiling).

### Concrete Lossless First-Principles Hillclimb Sequence (1 Variable at a Time, Mantra-Ordered, `KL=0.000000`)

| Hillclimb Step | Performance Mantra | Concrete First-Principles Prototype (All General / Cross-Model Safe per `#111`) | Live Baseline (`trace_b3b`) | Expected `Δms` @ `B=704` | Cumulative `tok/s` (`B=704` -> `B=768`) |
|---|---|---|---|---:|---:|
| **H0** | Baseline | `B3b` (`MTP-2 d=3`, QSA `pack3`, `#55489`, `lazy_fold L=16`, `act1024`, Evolved MoE) | `112.78 ms` | `0.0` | **`15,104`** |
| **H1 (Proto 1)** | *Don't do it* (Late Materialization) | **L2-Chunked BF16 Greedy `lm_head` (`r3_vocab_chunked_greedy_lmhead`, guarded `all_greedy` + no softcap)** — kills `softcap` (`2.15 ms`), `argmax<float>` (`1.42 ms`), `BF16->FP32` (`0.68 ms`), + frees **`+2.1 GiB` VRAM**! | `9.43 ms` | **`-4.3 to -4.8 ms`** | **`~15,740`** |
| **H2 (Proto 2)** | *Don't do it / Do it less* (Pipeline Breaker Fusion) | **Fused HyperConnection (`r3_p1_hc_fuse`, `@evo-architect`)** — fuses `W_up + sigmoid + mean` (kills all `84` `cutlass_80` calls, `-5.54 GB`), concats `[W_down; inject]` (`-2.77 GB`), generalizes `hc_combine + next_norm` to all `(M, H)` (`-2.77 GB`, kills `87` `rmsnorm` calls)! | `12.98 ms` | **`-6.5 to -7.5 ms`** | **`~16,880`** |
| **H3 (Proto 3A)** | *Do it less* (IO-Aware Tiling + CUDA Conv) | **GDN `block_v=128` (`r3_gdn_verify_sm120_tune`) + `kS=3` CUDA `gdn_verify_conv.cuh`** — cuts 2× duplicated `q/k`+`k_cache` loads (`19.12 ms`) and Triton `conv1d` (`3.69 ms -> ~1.3 ms`)! | `22.81 ms` | **`-4.5 to -6.0 ms`** | **`~17,850`** |
| **H4 (Proto 3B)** | *Do it later* (Deferred Retirement) | **GDN `L=32` Lazy Fold (using VRAM freed in H1 + `--mem-fraction-static 0.85`) OR Inline Fused-Accept** — halves `compact_commit_tiled` (`7.41 -> ~3.5 ms`) + `conv_window_scatter` (`1.88 -> ~0.9 ms`)! | `9.29 ms` | **`-3.5 to -4.8 ms`** | **`~18,720`** |
| **H5 (Proto 4)** | *Cheaper* (Draft–Target Asymmetry) | **Draft-Only SM120 FP8 Rowwise `lm_head` + Fused Argmax** (replaces `Marlin` NVFP4 `2.44` + `0.51 ms`; target untouched -> `KL=0.000000` guaranteed!) + **`#55496` `moe_finalize_gate_add`** (`-1.0 ms`) | `4.95 ms` | **`-2.3 to -2.8 ms`** | **`~19,250`** |
| **H6 (Capacity + MoE)** | *Concurrently / Epilogue Fusion* | **Unlock `B=768..832`** (via H1's `+2.1 GiB` + `--mem-fraction-static 0.86`) + **Exact-Scale MoE Epilogue (`silu+quant`) / re-test `MTP-3 d=4` (`AL=2.76–3.17`)** now that `M`-linear cost dropped `-30%`! | `25.74 ms` MoE | **`-2.0 to -3.5 ms`** (+ `B=768`) | **`~19,800 – 21,000`** |

> **Honest Final Verdict:** With **H1–H5 alone** (zero custom MoE GEMM PTX!), `B=704..768` lands cleanly at **`~18,800 – 19,800 tok/s` (`KL=0.000000`)**. Adding **H6** (exact-scale MoE epilogue fusion + `B=768..832` / post-H2 `MTP-3 d=4` re-check) reaches **`~20,000 – 21,000 tok/s` (`KL=0.000000`)**, right at the true single-G4 BF16-dense hardware ceiling!
> **Stage P4 (`b=1` Backport):** Backporting H1 (chunked greedy `lm_head`), H2 (generalized `hc_combine + next_norm` at `M=8`), H3 (`d=8` CUDA conv + QSA `B4`), and H4 (`lazy_fold`) onto `fp8_peak_balanced` (`7.042 ms`) cleanly targets **`~635–670 tok/s` mean / `~900–945 tok/s` peak (`KL=0.000000`)**, with Device-Initiated CUDA Graph Chaining / lossless `R3-A` adaptive width for `>700` mean.
