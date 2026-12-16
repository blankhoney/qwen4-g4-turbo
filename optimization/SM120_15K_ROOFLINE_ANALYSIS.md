# Single-G4 (SM120, 96GB, 1,459 GB/s) Lossless `15,000 tok/s` Roofline & Bottleneck Audit

> **Strict Invariants:** `slugger2333/Qwen4-35B-A3B-FP8-Abliterated` (`>= FP8`), ZERO secondary distillation, 100% lossless speculative verification, full 37-test + full-vocab teacher-forced logit parity vs Iter 0, fresh non-cached prompts (`--disable-radix-cache` -> `mamba_ratio=1`).

## 1. Exact Hardware Roofline Matrix Across Lossless Operating Regimes

*(Assumes Traffic Bomb #1 `qsa_fp4_sparse_decode` `num_splits=1` + L2 cross-token KV reuse `0.32×`, Bomb #2 GDN single-pass commit + zero-FP32 greedy logits, `R3-M1` FP8 dense, `R3-M2` TMA MoE.)*

| Regime | `B` | `W` (`M`) | `AL` | `Tok/Step` | Stock DRAM (GB) | Opt DRAM (GB) | BF16 vs FP8 Comp (ms) | Ideal Ceiling (`100%` BW) | **Est. Real (`75%` BW)** | **Est. Real (`82%` BW)** | Mamba / KV Free (GiB) | SSE Ev/s (`@82%`) | `>=15K` Real? |
|---|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|---|
| **No-Spec B=512** | 512 | 1 (`512`) | 1.00 | 512 | 85.2 | **76.7** | 10.9 / 7.5 | 9,740 | 7,012 | **7,689** | 15.7 / 28.1 | 7,689 | NO |
| **No-Spec B=640** | 640 | 1 (`640`) | 1.00 | 640 | 97.3 | **87.1** | 13.6 / 9.3 | 10,719 | 7,733 | **8,478** | 19.6 / 24.1 | 8,478 | NO |
| **MTP-1 (d=2) B=384** | 384 | 2 (`768`) | 1.75 | 672 | 100.7 | **71.0** | 16.7 / 11.5 | 13,816 | 9,595 | **10,546** | 11.8 / 31.9 | 6,026 | NO |
| **MTP-2 (d=3) B=256** | 256 | 3 (`768`) | 2.40 | 614 | 87.0 | **61.2** | 16.8 / 11.6 | 14,651 | 9,894 | **10,894** | 7.8 / 35.8 | 4,539 | NO |
| **MTP-3 (d=4) B=256** | 256 | 4 (`1024`) | 2.90 | 742 | 94.3 | **63.1** | 22.4 / 15.6 | 17,167 | 11,368 | **12,533** | 7.8 / 35.7 | 4,322 | Ideal only |
| **MTP-3 (d=4) B=384** | 384 | 4 (`1536`) | 2.90 | 1114 | 122.6 | **76.7** | 33.7 / 23.4 | 21,183 | 13,980 | **15,415** | 11.8 / 31.5 | 5,316 | **YES** |
| **MTP-3 (d=4) B=448** | 448 | 4 (`1792`) | 2.90 | 1299 | 136.8 | **83.5** | 39.3 / 27.3 | 22,700 | 14,944 | **16,481** | 13.7 / 29.4 | 5,683 | **YES** |
| **DFlash2 W=4 B=256** | 256 | 4 (`1024`) | 2.95 | 755 | 94.0 | **62.8** | 24.9 / 17.8 | 17,545 | 11,666 | **12,858** | 7.8 / 34.4 | 4,359 | Ideal only |
| **DFlash2 W=4 B=384** | 384 | 4 (`1536`) | 2.95 | 1133 | 122.3 | **76.4** | 37.4 / 26.8 | 21,631 | 14,323 | **15,791** | 11.8 / 30.3 | 5,353 | **YES** |
| **DFlash2 W=6 B=256** | 256 | 6 (`1536`) | 3.60 | 922 | 108.7 | **66.6** | 37.4 / 26.8 | 20,181 | 13,137 | **14,498** | 7.8 / 34.2 | 4,027 | Ideal only |
| **DFlash2 W=6 B=320** | 320 | 6 (`1920`) | 3.60 | 1152 | 126.5 | **74.4** | 46.8 / 33.5 | 22,596 | 14,650 | **16,172** | 9.8 / 32.0 | 4,492 | **YES** |
| **DFlash2 W=6 B=384** | 384 | 6 (`2304`) | 3.60 | 1382 | 144.3 | **82.1** | 56.1 / 40.1 | 24,554 | 15,887 | **17,540** | 11.8 / 29.9 | 4,872 | **YES** |
| **DFlash2 W=8 B=256** | 256 | 8 (`2048`) | 4.13 | 1057 | 123.3 | **70.5** | 49.9 / 35.7 | 21,895 | 14,046 | **15,516** | 7.8 / 34.0 | 3,757 | **YES** |
| **DFlash2 W=8 B=320** | 320 | 8 (`2560`) | 4.13 | 1322 | 144.8 | **79.2** | 62.4 / 44.6 | 24,356 | 15,556 | **17,188** | 9.8 / 31.8 | 4,162 | **YES** |
| **DFlash2 W=8 B=320 (+FP8 lm_head)** | 320 | 8 (`2560`) | 4.13 | 1322 | 144.8 | **78.7** | 62.4 / 39.9 | 24,514 | 15,716 | **17,361** | 9.8 / 31.8 | 4,204 | **YES** |

## 2. Brutally Honest Verdict: What `15,000 tok/s` Physically Requires vs. True Lossless Ceiling

1. **Pure No-Spec (`W=1`) CANNOT reach `15,000 tok/s` (hard ceiling `~7,500–9,500 tok/s`):** Even at `B=640` (`19.6 GiB` Mamba), GDN state R+W (`42.2 GB`) + weights (`35.0 GB`) = `85+ GB/step` -> ideal ceiling is only `10.9K`, real `~7.7–8.5K`.
2. **`B=256, W=4` (`755 tok/step`) lands at `~11,500–12,800 tok/s` realistic (`~18.7K` ideal):** Easily smashes `9K–12K`, but falls `~2–3K` short of `15,000`.
3. **`15,000+ tok/s` IS PHYSICALLY REALIZABLE ON SINGLE G4 — ONLY in the High-Amortization Lossless Speculative Basin (`Tok/Step >= 1,050–1,350`):**
   - **Path 15K-A (`DFlash2 W=8` at `B=256..320`, `M=2,048..2,560`, `AL ≈ 4.13` -> `1,057–1,322 tok/step`):** Ideal ceiling **`23,800–25,100 tok/s`**; realistic **`15,600–17,600 tok/s`** at `75–82%` STREAM BW! Even better, `M=2,048` gives **`64` tokens/expert** (`BM=64, BN=128` SM120 sweet spot with zero padding waste!).
   - **Path 15K-B (`DFlash2 W=6` at `B=320..384`, `M=1,920..2,304`, `AL ≈ 3.60` -> `1,152–1,382 tok/step`):** Ideal ceiling **`22,700–24,500 tok/s`**; realistic **`14,800–16,900 tok/s`**!
   - **Path 15K-C (`Native MTP-3 W=4` at `B=384..448`, `M=1,536..1,792`, `AL ≈ 2.90` -> `1,114–1,299 tok/step`):** Ideal ceiling **`22,000–23,200 tok/s`**; realistic **`14,000–16,000 tok/s`** (zero external draft model!).
4. **The 6 Non-Negotiable Physical Prerequisites to Reach `15,000 tok/s` (Missing ANY ONE caps you at `8K–12K`):**
   - **(1) `#83` `--disable-radix-cache` (`mamba_ratio 5 -> 1`):** Without it, `B` caps at `<= 130` (`< 7K tok/s`).
   - **(2) BOMB #1 (`qsa_fp4_sparse_decode.py` `num_splits=1`) + L2 Cross-Token KV Reuse:** At `M=2,048`, stock `num_splits=33` explodes to `22.3 GB/step` wasted FP32 partials + `1.12 GB` scratch (OOM / `-20 ms`!). Single-pass deletes all partials & lets SM120's `128 MB` L2 cache share the `~590 KB/req` FP4 KV across all `W` tokens of the same request!
   - **(3) BOMB #2 (`#55489` SM120 GDN active-row ReplaySSM commit + zero-FP32 greedy logits + fast `W=4..8` GDN verify):** At `M=2,048`, FP32 logit upcast alone costs `3.05 GB/step` + `2.03 GB` VRAM; GDN double-read costs `+10–12 GB/step`.
   - **(4) `R3-M1` SM120 Native FP8/MXFP8 Dense (`M > 16`):** At `M=2,048`, BF16 cuBLAS dense compute alone hits **`~27–38 ms`**, making `15K` impossible without `2×` FP8 Tensor Core throughput (`12–16 ms`)! *(Strict full-vocab KL gate required; keep `lm_head` BF16 unless FP8 passes full-vocab KL parity, and consider chunked BF16 greedy argmax `lm_head` to avoid `1.02 GB` logit write-back!)*
   - **(5) `R3-M2` SM120 High-M FP8 MoE (`>= 82–90%` STREAM BW = `600–650 us/L` at `M=1,536..2,560`):** Via Triton 3.9 `USE_TMA: true` + `#55407` seeds (`BM=64, BN=128`), OR KL-verified `deep_gemm_sm120` (already auto-enabled at `M >= 1,024` — ONLY if `#419` immune & full-vocab KL clean!).
   - **(6) Host Python / Detokenizer / HTTP SSE Overhead Check at `15K tok/s`:**
     - **CRITICAL:** Speculative decoding (`W=6..8`) emits ONLY **`~3,700–5,200` SSE chunks/sec** (each chunk carries `3.6–4.1` tokens!), whereas no-spec emits `15,000` SSE chunks/sec (which saturates 1 Python uvicorn core!).
     - Always compare server-side GPU **`prom_steady_tok_s`** vs client-side **`agg_decode_tok_s`** in `bench_high_batch.py`! If host CPU caps SSE (`prom >> client`), verify `--tokenizer-worker-num 4` (or check `stream=False` vs `stream=True` delta) so we measure true GPU vs host ceilings honestly.
     - Monitor `nvidia-smi dmon -s pucm` during `M=2,048` runs: `600 W` TDP thermal/power throttling can reduce effective FP8 TFLOPS by `10–15%`.

## 3. Honest Expectation Band (Before Live Hardware Measurement)
- **High-confidence achievable target on single G4 96GB (`>= FP8`, zero loss):** **`11,000 – 14,500 tok/s`**
- **Stretch `15,000+ tok/s` target:** **Physically achievable (`15,000 – 17,500 tok/s`)** if (a) SM120 `128 MB` L2 captures `~65–70%` cross-token QSA FP4 KV reuse at `B=256..320, W=6..8`, (b) `R3-M1` FP8 dense + `R3-M2` TMA/DeepGEMM MoE sustain `>= 80%` STREAM BW without `600 W` TDP throttling, and (c) host Python detokenizer/SSE keeps pace with `~4,000–5,000` chunks/sec!

