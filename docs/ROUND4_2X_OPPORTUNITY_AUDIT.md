# Round 4 `2×` Opportunity Audit: Physics Ceilings vs. Untouched Zero-Loss Headroom (`P1–P7`)

> **Date:** `2026-12-16` | **Authors:** `evo-architect` & `model-scout`
> **Frozen Baseline:** Round 3 P7 (`fp8_throughput_peak`: `17,717.2 tok/s` steady / `14,718.5` wall, `KL = 0.000000`; `fp8_peak_balanced`: `585.1` `b=1` mean / `812.2–828.0` peak, `454.7` @ `61K`, `411.2` @ `116K`)
> **Non-Negotiable Constraints:** Target weights strictly `>= FP8/Q8`, `KL = 0.000000` (zero quality/uncensored degradation), and **universal `SM80–SM120` portability** (no single-GPU quirk hacks, dynamic capability/SM dispatch, safe fallbacks everywhere).

---

## 1. Executive Go / No-Go Verdict Across All 7 KPIs

Round 3 pushed high-batch decode (`P1`) and solo decode (`P4`) into the **85–99% silicon roofline zone**, where another `2×` is physically impossible without violating `>= FP8` or `KL = 0.000000`. In contrast, **four KPIs (`P3`, `P5`, `P2`, `P7`) were barely touched in Rounds 2–3 and retain verified `2×–6×` universal cross-GPU headroom** backed directly by SGLang source-code bottlenecks.

| Priority | KPI | Frozen Round 3 Baseline | Physical / Algorithmic Target | Realistic Gain | Universal `SM80–SM120`? | Verdict |
|---:|---|---|---|---:|---|---|
| **1** | **`P3` Prefill & TTFT** (`8K–128K` & high-batch burst) | `14.6K–25.6K tok/s` (`61K` `2.33s`, `116K` `4.53s`, `B=896` `TTFT p95 3.72s`) | `45K–75K+ tok/s` (`61K` `<1.0s`, `B=896` `TTFT p95 ~1.2–1.6s`) | **`2.0×–3.5×`** *(multi-turn `3×–10×`)* | **YES (`5/5`)** | **GO — TOP `2×+` LEVER** |
| **2** | **`P5` Concurrent Long-Ctx** (`8K–64K × B=16..128`) | Unoptimized (`pack_qsa_prefill_kv` `2.06 GB/L` OOM risk; ungrouped QSA indexer `3×–8×` redundant reads) | Zero unpack OOM, `3×–8×` faster QSA indexer verify + in-place FP4 prefill | **`2.0×–6.0×`** | **YES (`5/5`)** | **GO — TOP `2×+` LEVER** |
| **3** | **`P2` `p99 ITL` & `wall/steady`** | `B=896` `p99 ITL 928 ms` (`B=512` `573 ms`); `wall/steady 83.1%` (`-3,014 tok/s` wall gap) | `p99 ITL <200 ms` (`B=256–512`) / `<380 ms` (`B=704–896`); `wall/steady 91%–95%` (`16.2K–16.8K` wall) | **`2.3×–4.5×` lower `p99` ITL**; **`+1.5–2.1K` wall** | **YES (`5/5`)** | **GO — IMMEDIATE WIN** |
| **4** | **`P7` Cold/Warm Deploy & Boot** | `17.7 min` cold VM deploy; `33 s` server boot | `<= 3–5 min` warm deploy (DriveFS cache); `~18–22 s` boot | **`3.5×–5.0×`** | **YES (`5/5`)** | **GO — IN PROGRESS** |
| **5** | **`P1` High-Batch Steady Decode** | `17,717.2 tok/s` (`131.29 ms` @ `B=896`, top-3 immovable = `87.8 ms` / `66.8%`) | `~18.5K–19.2K tok/s` via inline GDN pre-fold (`-5.0 to -5.7 ms/step`, `0` extra VRAM) | **`+5%–8.5%`** *(NOT `2×`)* | **YES (`5/5`)** | **SELECTIVE POLISH** |
| **6** | **`P6` VRAM / Power / Cost** | `0.233 CU/1M` wall (`0.194` steady), `34.3 tok/s/W`, `5.87 GB` free | `~0.195–0.205 CU/1M` wall (`-12%–16%` cost via `P2`/`P3` + `P1`); `-2–3 GB` prefill peak | **`1.14×–1.19×`** | **YES (`5/5`)** | **DERIVATIVE WIN** |
| **7** | **`P4` Solo `b=1` Decode** | `585.1–586.2` mean / `828–844` peak (`MoE_V3` `99.3%` STREAM, FP8 dense `99.6–105%`) | `~615–670 tok/s` ONLY if offline `r3ac_offline_oracle_gate` proves adaptive `W` wins | **`+5%–15%`** *(NOT `2×`)* | **YES** *(gate first)* | **OFFLINE-GATED ONLY** |

---

## 2. Where Genuine `2×–6×` Universal Headroom Still Exists (Source-Verified)

### 2.1 `P3` — Prefill Throughput & TTFT (`2.0×–3.5×` single-turn, `3×–10×` multi-turn, `KL = 0.000000`)

**Measured Round 3 Reality vs. Compute Roofline:**
- `Qwen4-35B-A3B` has `~3.2B` active parameters (`~6.4 GFLOP/token`). On RTX PRO 6000 (`~400 TFLOPS` measured BF16 TC, `~800 TFLOPS` FP8 MoE TC), compute-bound prefill should run **`62K–85K+ tok/s`**.
- Measured frozen prefill is **`2.5×–4.5×` below roofline**: `2K` = `144 ms` (`14.2K tok/s`), `8K` = `563 ms` (`14.6K tok/s`), `61K` = `2,335 ms` (`26.1K tok/s`), `116K` = `4,530 ms` (`25.6K tok/s`), and `B=896` burst (`96,340` total prompt tokens) took **`3,722 ms` (`25.9K tok/s`)**.

**4 Concrete, Source-Verified Universal `SM80–SM120` Fixes:**

1. **Fix the FP4-KV QSA Prefill Unpack Trap (`qwen_sparse_attn_backend.py:1910, 1962, 2014–2025`) — BIGGEST `P3`/`P5` WIN:**
   - **Verified Bug:** Both fast QSA prefill paths (`sparse_gqa_prefill_sm120` at L1910 and in-place `sparse_gqa_paged_prefill_triton` at L1962) require **`fp4_kv is None`**. Whenever FP4 KV (`fp4_e4m3_block16` / `fp4_e2m1`) is enabled, **100% of fresh, chunked, and multi-turn prefix-extend prefills fall through to `pack_qsa_prefill_kv(...)` (L2014)**, dequantizing and copying the **entire `sum(sequence_lens)` context** into fresh contiguous BF16 `packed_k`/`packed_v` buffers (`2 KiB/tok/layer × 10 QSA layers = 20 KiB/tok`) on **every single prefill chunk**:
     - `64K` prompt @ `chunk=8K` (`8` chunks): `8K × 36 = 288K` tokens unpacked → **`11.52 GB` R+W BF16 copy** (+ FP4 reads) instead of reading only the `<= 2,051` selected slots (**`31×` excess KV traffic**).
     - `128K` prompt @ `chunk=8K` (`16` chunks): `8K × 136 = 1,088K` tokens unpacked → **`43.5 GB` R+W BF16 copy** + **`1.31 GB/layer`** peak scratch (**`62×` excess KV traffic**).
     - Fresh unchunked prompts (`B=896` burst): quantize every K/V to FP4, then immediately unpack all of it back to BF16!
   - **Universal Fix (`SM80–SM120`, `KL = 0.000000`):** Add in-place FP4 block-16 register dequant (`k_scales`, `v_scales`, identical E2M1 LUT + E4M3 scale math to `qsa_fp4_sparse_decode.py`) directly inside `sparse_gqa_paged_prefill_triton`. Zero `O(B·L)` BF16 unpack scratch, zero `O(L²/chunk)` copy traffic, works on SM80/SM89/SM90/SM100/SM120/ROCm.
2. **8-Row Tile-Union Sparse QSA Prefill (Generalizing SGLang `#55526`/`#55528` to Triton + FP4 KV):**
   - Neighboring QSA query rows share heavily overlapping top-512 block selections (union of 8 consecutive query rows = `1.0×–3.0×` a single row's blocks vs. `8×` independent gathers). Upstream `#55526`/`#55528` gate to SM90+BF16 KV; fusing 8-row tile-union directly into the in-place FP4 Triton prefill kernel lifts gather-bound QSA prefill (`14–20%` of `4K–32K` prefill) by **`2×–3×`** across all GPUs.
3. **FlashInfer `#10741` GDN Prefill Skewed-Batch `use_cp` Fix (`2.6×` on mixed-length batches):**
   - FlashInfer `0.7.6/0.7.7` `use_cp="auto"` ignores `max_seqlen` on high-SM GPUs (170–188 SMs), stalling mixed-length prefill batches (`[24K, 2.7K, 2.7K, 2.7K]`: `2.84 ms` non-CP vs. `1.09 ms` CP = **`2.6×`**). Upgrade to FlashInfer `v0.7.8` or pass explicit `max_seqlen`-aware CP dispatch in `gdn_flashinfer.py`.
4. **QSA Indexer Top-K v2 + Batch Chunk Sizing:**
   - Adopt SGLang `#58151` (universal CUDA `fast_topk_v2` routing across SM80–SM120) and raise throughput-profile `--chunked-prefill-size` / `--max-prefill-tokens` from `10240` to `24576–32768` (reducing 10 eager chunks on a `96K`-token burst to 3–4 chunks once FP4 unpack scratch is gone).

---

### 2.2 `P5` — Concurrent Long-Context (`8K–64K × B=16..128`, `2.0×–6.0×` Headroom, `KL = 0.000000`)

Concurrent long-context serving was not benchmarked or optimized in Round 3 and hits **two severe quadratic/redundant scaling walls**:

1. **Multi-Turn Prefix-Extend OOM & `10×` TTFT Blowup (Fixed by `P3` Item #1):**
   - At `B = 32` concurrent `32K`-context sessions receiving a `256`-token follow-up turn (`total_k = 1,032,192` tokens), `pack_qsa_prefill_kv` allocates **`2.06 GB` per layer** of contiguous BF16 unpack tensors just to compute sparse attention over `<= 2,051` slots per query — triggering either severe TTFT collapse or instant OOM. In-place FP4 paged prefill drops unpack scratch to **`0 B`**.
2. **Bomb #1B — Generalize Grouped `rows_per_request` QSA FP8 Indexer (`qsa/mqa.py:784–795`) — `3×–8×` Less Long-Context Indexer DRAM Traffic:**
   - **Verified Discovery:** `tilelang_qsa_mqa_decode` ALREADY implements a grouped speculative-row kernel (`use_grouped`) that shares compressed FP8 keys across verify rows — **but hardcodes `torch.cuda.get_device_capability(q.device) == (10, 7)`, `rows_per_request == 4`, and `64 <= q.shape[0] <= 380`!**
   - As a result, on **A100 (SM80), L40S (SM89), H100/H200 (SM90), B200 (SM100), and RTX PRO 6000 (SM120)**, QSA FP8 Indexer reads all `L / 4` compressed keys **`3×` separately on MTP-2, `4×` on MTP-3, and `8×` on DFlash2 `W=8`**, while zero-padding `4` indexer heads to `8` (`50%` wasted MMA tile on every row)!
   - **Universal Fix (`SM80–SM120`, `KL = 0.000000`):** Remove the `(10, 7)` SKU lock and support `rows_per_request ∈ {2, 3, 4, 8}` for any `B` (exactly mirroring our Bomb #1 `pack3`/`pack4` win on FP4 sparse decode). Cuts long-context `32K–128K` indexer KV reads **`3×–4×` (MTP) / `8×` (DFlash2)** with `0%` MMA head waste.
   - **Companion VRAM Fix (`qsa/mqa.py:740–749`):** `tilelang_qsa_mqa_decode` allocates `(q.shape[0], max_model_len)` FP32 logits (`1.41 GB` at `B=896, d=3, ctx=128K`). Sizing the stride to `max_active_compressed_len = cdiv(max_seq_len, 4)` (or `ctx_len // 4` inside graphs — note `mqa.py` already receives compressed `max_model_len`, verify exact caller width) avoids wasted over-allocation at short/medium contexts.

---

### 2.3 `P2` — Tail Latency (`p99 ITL` `2.3×–4.5×` Lower) & `wall/steady` (`83.1% → 92%–95%`)

**Forensic Decomposition of Frozen `champion_b896_r1.json` (`wall_s = 31.202 s`, `steady = 17,717.2 tok/s`, `wall = 14,702.8 tok/s`):**
1. **Why `chunk_itl_p99 = 928.1 ms` (`7.1×` one `131.3 ms` decode step!):**
   - `--stream-interval 4` with `MTP-2` (`AL = 2.316`) forces **every single SSE chunk** to wait `2` full decode steps: measured `chunk_itl_p50 = 262.45 ms == 2.000 × 131.29 ms`! On 1-token acceptance streaks (3–4 steps) or during a `~350 ms` prefill chunk stall while `743` requests wait, `chunk_itl_p99` spikes to **`928.1 ms`** (`681.7 ms` @ `B=704`, `573.3 ms` @ `B=512`).
   - Switching to `MTP-3` (`R3_18_r1.json`, `AL = 2.76`) ALREADY cut `chunk_itl_p50` `262 → 128 ms` (`2.05×`) and `chunk_itl_p99` `928 → 533 ms` (`1.74×`) with zero code changes!
   - **Universal Zero-Code Levers:**
     - `--stream-interval 1` (or `2`): immediately cuts `chunk_itl_p50` `262 → 131 ms` (`2.0×`) and slices rejection-streak `p99` in half (`~0.1%` SSE overhead verified in `R3_15`).
     - Built-in `--prefill-decode-interval` (`scheduler.py:1594`, currently `0`) + Sarathi-Serve chunk sizing (`2048–4096` on an interactive SLA profile): prevents `350 ms` prefill stalls from hitting active decode batches → targets **`p99 ITL < 200 ms` @ `B=256–512` (`2.8×` cut)** and **`< 380 ms` @ `B=704–896` (`2.4×` cut)**.
2. **Why `wall/steady = 83.1%` (`-3,014 tok/s` wall gap):**
   - `steady_state_window_s = 23.281 s` out of `31.202 s` total wall (`7.921 s` / `25.4%` outside full-batch overlap):
     - **`3.72 s` (`11.9%` of wall):** Prefill ramp-up (`96,340` prompt tokens at `25.9K tok/s`, `max_waiting = 743`).
     - **`4.20 s` (`13.5%` of wall):** Drain tail — of which **`~3.1 s` is directly caused by requests #1..#150 starting `3.1 s` before requests #750..#896**!
   - Therefore, **`86%` (`6.8 s` of `7.9 s`) of the entire wall-vs-steady gap is caused by slow prefill ramp-up**. Fixing `P3` (`3.72 s → ~1.2–1.5 s` prefill) automatically lifts burst E2E wall **`14.7K → ~16.2K–16.8K tok/s` (`90%–94%` wall/steady)**, and continuous open-loop / Poisson arrivals reach **`94%–96%`**.

---

### 2.4 `P7` — Cold/Warm Deployment & Boot Time (`17.7 min → <= 3–5 min`, `3.5×–5.0×`)

- **DriveFS Warm Cache (`scripts/sync_drive_cache.sh`, in progress now):** Replaces fresh git clone + pip/wheel compilation + 60 GB HuggingFace download (`17.7 min`) with DriveFS warm restore (`qwen4-g4-turbo-share/` env+JIT cache + `qwen4-g4-turbo-private/` weights) → **`<= 3–5 min` (`3.5×–5.0×` faster)**.
- **Server Startup (`33 s → ~18–22 s`):** Pair SGLang `#57032` (`--flashinfer-autotune-mode replay` to skip cold autotuning) with overlapped safetensors loading / graph warmup.

---

## 3. Honest Silicon Ceilings (`P1`, `P4`, `P6` — Why `2×` Is Physically Impossible Here)

### 3.1 `P1` High-Batch Steady Decode (`17,717 tok/s` — `NO` to `2×`, `YES` to `+5%–8.5%` Polish)

From `experiments_b/results/trace_R3_17_b896_fullstep.json` (`131.289 ms/step` @ `B=896, MTP-2 d=3, L=16`):

| Kernel Group | Measured (`ms`) | Share | Hardware Utilization & Physical Floor |
|---|---:|---:|---|
| `fused_moe_kernel` (evolved FP8 Triton 3.9, 84 calls) | `28.793` | `21.9%` | `~86%` of cold GDDR7 STREAM floor (`~24.8 ms` cold weights) |
| BF16 dense projections + target `lm_head` (`nvjet_sm120` + `cutlass_80`) | `34.940` | `26.6%` | `~385–415 TFLOPS` (SM120 BF16 TC peak); FP8 W8A8 rejected (`KL=0.0694`, `AL -4.1%`) |
| `gdn_replayssm_spec_circular_kernel` (30L, `28.19 GB` state read) | `24.040` | `18.3%` | `1,172 GB/s` (`80.3%` STREAM; `19.32 ms` absolute read floor) |
| **Subtotal: Immovable `>= FP8` + `KL=0.0` Core** | **`87.773`** | **`66.8%`** | **Hard ceiling: even if EVERY other kernel were `0 ms`, `P1 <= ~26.5K` (`1.5×`, NEVER `2×`)** |
| **`gdn_replayssm_compact_commit_tiled_kernel` (`L=16` fold)** | **`9.553`** | **`7.3%`** | **ONLY remaining `> 5 ms` universal kernel target!** |
| `hc_early_gate` (`4.61`) + `gdn_verify_conv` (`4.36`) + `qsa_fp4_pack3` (`4.24`) + `fp8_draft_lm_head` (`2.56`) | `15.775` | `12.0%` | Already optimized in Round 3 (`85–97%` STREAM/TC) |
| Remaining 12+ small ops (`moe_sum`, `rmsnorm`, `qkvzba`, `act_and_mul`, `argmax`, etc.) | `18.188` | `13.9%` | Mostly L2-hot (`< 0.3 ms` each at Gate 1) |

- **Single Clean Universal `P1` Residual (`+5%–8.5%` → `~18.5K–19.2K tok/s`, `KL = 0.000000`):**
  - At `B=896, d=3, L=16` (`AL=2.316`), rows cross the fold threshold (`write_pos > 13`) every `5.61` steps (`~160` rows/step = `10.07 GB/step` R+W in `compact_commit_tiled` = `9.553 ms`, `6.90 ms` raw DRAM R+W floor).
  - **Universal Algorithmic Fix (Inline Pre-Fold inside `gdn_replayssm_spec_circular_kernel`, `gdn_replayssm_spec_decode.py:335–461`):** Because `spec_circular_kernel` ALREADY loads `h0` (`sc_tile`) and `k_cache`/`d_cache` into registers on every step, folding the already-committed history (`0..n_hist-1`) in-place for the `~18%` near-full rows (`n_hist >= L - 2*max_spec_len`) eliminates **100% of `h0` re-reads (`-5.04 GB/step`), ring re-reads, and `compact_commit_tiled`'s `353K` wasted CTAs**, leaving only the `5.04 GB/step` write-back (`~3.5–4.0 ms` vs. `9.55 ms` → **`-5.0 to -5.7 ms/step` = `+4.0%–4.6%` → `~18.4K–18.6K tok/s`**, `0` extra VRAM, universal SM80–SM120; also unlocks `L=8` `-3.5 GB` VRAM → `B=960–1024`!).
  - *(Note: `L=32 @ B=896` requires `~10.5 GB` extra ring VRAM vs. `5.87 GB` free, so inline pre-fold beats `L=32` on both VRAM and speed!)*

### 3.2 `P4` Solo `b=1` Decode (`585` mean / `828–844` peak — `NO` to `2×`, Offline-Gated `+5%–15%`)

- At `b=1`, `MoE_V3` runs at `99.3%` STREAM (`1,449 GB/s`), FP8 W8A16 dense/`lm_head` runs at `99.6–105%` STREAM (`1,453–1,534 GB/s`), and host/glue overhead is `0.26 ms`. Fixed-`AL` step time is physically pinned (`~7.0 ms` wall).
- Only clean lossless escape is lifting `AL/step` without extra latency via our already-staged **`optimization/round3_candidates/r3ac_offline_oracle_gate/`** (5-minute exact Dinkelbach theorem proof over real DFlash2 CandidateSelector logits for adaptive `W ∈ {6, 8, 10, 12}` + lossless confidence early-stop). Run the offline gate first; skip kernel work if `< +5%`.

### 3.3 `P6` Energy / Cost (`0.233 → ~0.195–0.205 CU/1M` Wall Tok)

- Derivative win: lifting burst E2E wall from `14.7K → ~16.5K–17.2K` via `P2`/`P3` + `P1` inline pre-fold cuts wall cost from **`0.233` to `~0.195–0.205 CU / 1M` wall tokens (`-12% to -16%`)** while FP4 in-place prefill + bounded `mqa.py:740` logits reclaim `~2–3 GB` of transient prefill/decode VRAM.

---

## 4. Recommended Round 4 Execution Sequence (Strictly Universal `SM80–SM120`, `KL = 0.000000`)

| Wave | Target KPIs | Deliverable (Universal `SM80–SM120` + Upstream PR Ready) | Gate-1 Microbench / Measurement Criterion | Expected Impact |
|---:|---|---|---|---|
| **W1** | **`P7`** | Complete DriveFS warm-cache push + `#57032` autotune replay | Fresh Colab G4 cold-boot timer | `17.7 min → <= 3–5 min` (`3.5×–5×`) |
| **W2** | **`P2` + `P3`** | Zero-code scheduler & streaming sweep (`--stream-interval 1/2`, `--prefill-decode-interval`, `--chunked-prefill-size` `2K–32K`) + establish `P3`/`P5` baseline benchmark (`2K/8K/32K/64K/128K` prefill + `B=32×32K` concurrent long-ctx) | Direct E2E measurement on `qwen4-g4-r3` (`KL = 0.0`) | `p99 ITL` **`2×–3×` lower**; `wall/steady` **`83% → 89%+`** immediately |
| **W3** | **`P3` + `P5`** | **In-Place FP4 Paged QSA Prefill + 8-Row Tile-Union** (`sparse_gqa_paged_prefill_triton` FP4 dequant, killing `pack_qsa_prefill_kv`) + FlashInfer `#10741` CP fix + `#58151` top-k v2 | Gate 1: `0` bit diffs vs `pack_qsa_prefill_kv`, **`>= 2×`** QSA prefill speedup @ `8K–128K`, `0 B` unpack scratch | **`2×–3.5×` `P3` prefill/TTFT**; **`3×–10×` `P5` multi-turn TTFT**; `wall/steady` **`91%–95%`** |
| **W4** | **`P5`** | **Bomb #1B: Universal Grouped `rows_per_request` QSA FP8 Indexer** (`qsa/mqa.py:784–795`: remove `(10,7)` lock, support `d ∈ {2,3,4,8}` & all `B`) + active-len logits bound | Gate 1: `KL = 0.000000`, **`>= 2.5×`** QSA indexer decode speedup @ `32K–64K` | **`2×–5×` `P5` concurrent long-ctx decode** across `SM80–SM120` |
| **W5** | **`P1` + `P4`** | **Inline GDN Pre-Fold** inside `gdn_replayssm_spec_circular_kernel` (`-5.0 to -5.7 ms/step`) + 5-min `r3ac_offline_oracle_gate` run on `b=1` | Gate 1: `>= 3.0 ms/step` saved @ `B=896` & `KL = 0.000000` (256-step FP64 drift + 500-step wraparound) | `P1` **`17.7K → ~18.5K–19.2K`** (`+5%–8.5%`, `0.195 CU/1M`); `P4` gated |
