# Round 5 Paper-Level Auto-Research Dossier (`B = 10..60` Mid-Batch Moonshots)

> **Date:** `2026-12-16` | **Scope:** Exhaustive 2024–2026 Literature, Open-Source Kernel, Hugging Face Drafter, and Upstream SGLang/FlashInfer PR Audit
> **Target System:** `slugger2333/Qwen4-35B-A3B-FP8-Abliterated` (`40L = 30 GDN + 10 QSA`, `E = 256 top-8`, `I = 512`, `H = 2048`) on single NVIDIA RTX PRO 6000 Blackwell Server Edition (`SM120`, `96 GB` GDDR7, `1,459.0 GB/s` live STREAM, `188 SMs`, `128 MB` L2)
> **Hard Constraints:** Target weights strictly `>= FP8/Q8`, **zero secondary distillation/training**, **`KL = 0.000000`** exact target verification (`10/10` uncensored), honest `0%` prefix-cache + real `coding_edit` benchmarks, cross-GPU portable **`SM80–SM120`**.

---

## 1. Executive Summary & Honest Physics Audit of the `2×` Ceiling Challenge

The Round 5 roofline (`optimization/R5_MIDBATCH_ROOFLINE_AND_HYPOTHESES.md`) is locked by **two premises** at `B = 10..60` (`max_running_requests = 64`):

1. **Premise A (Cold-Weight DRAM Floor):** At `B >= 20`, `99.4%–99.95%` of all `256` MoE experts activate per step, sweeping **`32.212 GB` FP8 E4M3 MoE (87.4%)** + **`4.638 GB` BF16 dense & `lm_head` (12.6%)** = **`36.850 GB / 1,459.0 GB/s = 25.257 ms`** from GDDR7.
2. **Premise B (Linear Speculative Depth Cap):** Standard linear `DFlash2 W = 8` caps `AL <= 8.0` (typical `4.2–5.8` mixed / `5.5–8.2` coding), while `B = 20..30` sits **`14×–28×` below SM120 FP8 MoE compute saturation** - meaning wider verify budgets (`Q = 16..32`, `M = 480..960`) add only **`+0.2–1.6 ms`** to MoE time!

### Brutally Honest Physics Verdict (Attacking Both Premises with Verified 2026 Evidence)

| Premise Attacked | Track | Can It Break `#229`? | Honest Magnitude (`B=20..60`, `KL=0`) | Root Physical Reason |
|---|---|---|---:|---|
| **Premise A** (`25.26 ms` DRAM floor) | **X2: Bit-Exact Lossless Weight Compression** (`ZipServ`, `ISCA'26 ANS`, `DFloat11`, `NWC`, `Unweight`, `Binade`, `AmaFloat`) | **MODEST ONLY (NOT `2×`!)** | **`-0.8 to -1.0 ms`** (BF16 dense); **max `-1.0 to -2.5 ms`** net on FP8 E4M3 MoE (strictly Gate-0 entropy-gated!) | **Critical Format Catch:** BF16 compresses `~30–33%` (8-bit exp has `~2.6` bits entropy) and ISCA'26 (`arXiv:2606.15789`) tested **`FP8-E5M2`** (5-bit exp). Our MoE is **`FP8-E4M3`** (only 4-bit exp!). Empirical 2026 GPU measurements (`parda21/NWC` on Qwen3 FP8 E4M3) prove **only `12–13%` lossless byte reduction** (`~6.9–7.0 bits/weight`), where CUDA decode ALU overhead yields `0.85–1.09×` (parity!). `GuyShafir/binade` on RTX PRO 6000 confirms `1.13–1.20×` BF16 dense but only **`1.01×` on MoE**. |
| **Premise B** (`AL = 5.8–8.0` ceiling) | **X1: Deep Lossless Trees + Multi-Source Proposals + D-MTP Drafters** (`DDTree`, `CaDDTree`, SGLang **PR `#57189`**, `DeepSeek-V4 Tree`, `SAM-Decoding`, `Token Recycling`, `D-MTP`) | **YES - PRIMARY `1.5×–2.5×` LEVER!** | **`+15%–45%`** on `0%`-cache mixed/code (`AL = 7..13` via `DMTP`/`B16` + `DDTree`); **`+60%–180%`** on real `coding_edit` (`AL = 10..20+` via `SAM` + `Recycling` -> **`B=20: 250–380/req`**, **`B=30: 220–340/req`**, **`B=60: 9.5K–13.5K`**!) | `B = 20..30` has a massive free-compute window up to `Q = 24..32`. Combining (a) **D-MTP (`T1`-conditioned) & `B16` drafters**, (b) **zero-kernel `SAM` + `Token Recycling` hybrid**, and (c) **oracle-gated device-side `DDTree` (SGLang PR `#57189` already written!) + `arXiv:2609.24698` QSA ancestor masking** attacks `AL` directly with **`KL = 0.000000`**! |
| **Overlap / Pipeline** | **X3: Async/Pipelined Speculation** (`PEARL`, `PipeSpec`, `SwiftSpec`, `NanoFlow`) | **NO-GO on 1× G4** | **`<= 1 ms` (`< 2.5%`)** | Requires disaggregated draft/target GPUs; on 1× G4 target verify saturates `85–97%` GDDR7 BW, and `NanoFlow` microbatch splitting doubles the `32.2 GB` MoE read (`64.4 GB`) unless fused. |
| **Self-Spec / Budgeting** | **X4: Cascade / MoE Budgeting** (`QSpec`, `MoE-Spec`, `TiDAR`) | **HARD NO-GO** | **Regresses or violates `KL=0`** | `QSpec` NVFP4 draft still sweeps all 256 experts (`~16 GB` = `~12 ms/step` -> worse than `2.5 ms` DFlash2); `MoE-Spec` drops target experts (**violates `KL = 0.000000`**); `TiDAR` requires architecture training. |

### Four Surprise High-Value Discoveries from Today's Live Sweep (`2026-12-16`)

1. **Upstream SGLang PR `#57189` (`[Feat] [NPU] speculative: Add static-template DDTree builder and greedy tree verify for DFlash`, updated `2026-12-16`)**:
   - **446 lines of loop-free, zero-D2H-sync, graph-capturable device-side `DDTree` (`dflash_ddtree.py`) ALREADY EXIST in an open SGLang PR!** Using the dominance-closure theorem $\sum_{k=1}^{d}\prod_{j=0}^{k-1}(r_j+1) \le \text{budget}$, it builds exact batched `DDTreeVerifyPlan` tensors (`draft_tokens`, `position_offsets`, `anc_mask`, `parent_row`, `retrieve_index`, `retrieve_next_token`, `retrieve_next_sibling`) via one batched GEMM + `topk` + vectorized gather, plus a `gap_threshold` linear fast-path! Only QSA ancestor-masking (`qwen_sparse_attn_backend.py`) + worker hookup remain!
2. **Live Hugging Face Qwen4-35B-A3B D-MTP (`arXiv:2611.37561`) & Abliterated Drafter Ecosystem:**
   - [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) (`3,379` dl, official SGLang DMTP format PR `#50270`, `685 MiB`, `block_size=8`, native MTP `T1` + rank-256 `h_MTP` residual)
   - [`saddestmartiian/Qwen4-35B-A3B-Abliterated-v3-dmtp`](https://huggingface.co/saddestmartiian/Qwen4-35B-A3B-Abliterated-v3-dmtp) (**self-distilled on abliterated Qwen4 thinking tokens**, `685 MiB` drop-in DMTP!)
   - [`yhfgyyf/Qwen4-35B-A3B-DMTP-FP8`](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8) (**pre-quantized MSE-optimal FP8 `compressed-tensors` DMTP** for SGLang!)
   - [`incoai/Qwen4-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) (`26,152` dl, long-context fine-tuned drop-in `DFlash2DraftModel`)
   - [`karwin7664/Qwen4-35B-A3B-KO-DMTP-B16`](https://huggingface.co/karwin7664/Qwen4-35B-A3B-KO-DMTP-B16) (ONLY native **`block_size=16`** `T1`-conditioned DMTP checkpoint; `Qwen4DMTPT1DraftModel`, `target_layer_ids=[19,23,27,31,35]`, `807 MB` - needs key-mapping check vs SGLang PR `#50270`)
3. **Four Live Upstream SGLang Qwen4/SM120 Perf & Bugfix PRs (`2026-12-11` to `2026-12-16`):**
   - [`sglang#57301`](https://github.com/sgl-project/sglang/pull/57301): SM120 GDN `target_verify` register-spill fix (`BV=32` spills `248–255` regs/thread -> `BV=8` for `n<=16`, `BV=16` for `17<=n<=64`, zero `BV=4` rounding drift!) + fused lossless tuple commit.
   - [`sglang#57020`](https://github.com/sgl-project/sglang/pull/57020): Fixes QSA `DFLASH_VERIFY` host graph replay prefix length off-by-window bug.
   - [`sglang#56524`](https://github.com/sgl-project/sglang/pull/56524) & [`sglang#55533`](https://github.com/sgl-project/sglang/pull/55533): KV-only fast path for non-last tokens in Qwen4 QSA MTP (`DRAFT_EXTEND_V2`), cutting `MTP_EXTEND` by `~500 µs/step` (`+4.0%` interactivity / `+5.3%` agg on DMTP/MTP!).
   - [`sglang#36978`](https://github.com/sgl-project/sglang/pull/36978) / [`#44496`](https://github.com/sgl-project/sglang/pull/44496) / [`#45054`](https://github.com/sgl-project/sglang/pull/45054): In-tree SGLang Suffix Automaton (`ngram` SAM) match-length expansion & per-request prompt drafting!
4. **Dec 2026 Lossless Weight-Compression Reality Check (`NWC`, `Binade`, `Unweight`, `ZipServ`, `ISCA'26 ANS`):**
   - Prevents burning `12–24 hrs` on a blind FP8 compression kernel without first checking empirical Qwen4 FP8 E4M3 Shannon entropy (60-second Gate-0 probe on live safetensors!).

---

## 2. Exhaustive 2024–2026 Paper & Open-Source System Matrix (X1–X4)

### Track X1 - Deep Lossless Speculative Trees, Multi-Source Proposals & Drafters (`AL = 10..20+`)

| # | Paper / System | Exact arXiv / GitHub Link | Open-Source Code Today? | Exact `KL=0`? | Honest `B=20..60` Impact (`AL` / `ms`) | Build Hrs Tonight | Verdict |
|---|---|---|---|---|---|---:|---|
| 1 | **DDTree** (Ringel & Romano, Apr 2026) + **SGLang PR `#57189`** | [arXiv:2604.12989](https://arxiv.org/abs/2604.12989) · [liranringel/DDTree](https://github.com/liranringel/DDTree) (★398) · [sglang#57189](https://github.com/sgl-project/sglang/pull/57189) | **YES** (PyTorch + **446-line SGLang CUDA-graph-ready `dflash_ddtree.py`**!) | **YES (`KL=0`)** | `+15–30%` `AL` on `D=8` (`Q=16`, capped `<=8.0`); **`+25–50%` `AL` (`8..13+`) on `D=16` (`Q=24..32`)** if QSA tree verify unlocked (`+4–8 ms` verify) | **0.5 hr oracle**; **5–8 hrs** full QSA+GDN wire | **ORACLE-GATED MOONSHOT #1** |
| 2 | **CaDDTree** (Zhang et al., Jun 2026) | [arXiv:2606.01813](https://arxiv.org/abs/2606.01813) · [ZhangShuai1230/CaDDTree](https://github.com/ZhangShuai1230/CaDDTree) | **YES** (Python cost model + unimodal budget selector) | **YES (`KL=0`)** | Per-round optimal budget `Q_t ∈ {8,16,24,32}` (matches/beats oracle fixed budget); merges naturally with PR `#57189` `gap_threshold` & batch-adaptive `W(B)` | **1–2 hrs** (on top of DDTree) | **PAIR WITH DDTREE** |
| 3 | **DeepSeek-V4 Branch-Aware Tree** (Liu & Li, Sep 2026) | [arXiv:2609.24698](https://arxiv.org/abs/2609.24698) | Blueprint only (paper recipe) | **YES (`KL=0`)** | **Exact architectural recipe** to lift `qwen_sparse_attn_backend.py:507` `topk==1` guard: ancestor-masked compressed-sparse verify + temp compressed-key scratchpad + accepted-path commit (`+18.5%` E2E on DeepSeek-V4-Flash at `D=8`) | **4–6 hrs** (core QSA tree kernel) | **ENABLER FOR X1c** |
| 4 | **D-MTP** (*DMTP: Better First Token for Block Drafting via MTP*, Nov 2026) | [arXiv:2611.37561](https://arxiv.org/abs/2611.37561) · [Sylvan820/sglang-dmtp](https://github.com/Sylvan820/sglang-dmtp) · [sglang#50270](https://github.com/sgl-project/sglang/pull/50270) · [Piggy12 HF](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) | **YES** (SGLang PR + 4 live HF checkpoints incl. **Abliterated-v3**, **FP8**, **KO-B16**) | **YES (`KL=0`)** | Higher `T1` + cascading `T2..T15` survival (`+10–35%` `AL` over standalone DFlash2; `+0.8–1.2 ms` MTP-T1 cost after PR `#56524` KV-only skip) | **1–2 hrs** (swap & benchmark!) | **IMMEDIATE GO (TONIGHT)** |
| 5 | **SAM-Decoding** (Hu et al., Nov 2024) + SGLang `ngram` SAM PRs | [arXiv:2411.10666](https://arxiv.org/abs/2411.10666) · [hyx1999/SAM-Decoding](https://github.com/hyx1999/SAM-Decoding) (★53) · [sglang#36978](https://github.com/sgl-project/sglang/pull/36978) | **YES** (Python/C++ SAM + SGLang in-tree `ngram` SAM + `r5_c4` already staged!) | **YES (`KL=0`)** | **`+35%–150%` `AL` (`AL = 10..20+`!)** on `coding_edit` / multi-turn repo refactoring (`O(1)` lookup `< 0.1 ms`); `0.00%` regression on `0%`-cache prompts via `TAIL_APPEND` | **2–3 hrs** (upgrade `r5_c4` to O(1) SAM) | **IMMEDIATE GO (TONIGHT)** |
| 6 | **Token Recycling** (Luo et al., ACL 2025 Oral) | [arXiv:2408.08696](https://arxiv.org/abs/2408.08696) · [Luowaterbi/TokenRecycling](https://github.com/Luowaterbi/TokenRecycling) (★30) | **YES** (lightweight `[V, 8]` adjacency matrix updated from target top-k logits) | **YES (`KL=0`)** | **Model-free, `0 ms` extra GPU draft**: harvests rejected & top-k target tokens across verify steps -> **`+8–20%` `AL`** on general/math/code when fused into `Q=16..24` tail/tree! | **2–3 hrs** (GPU tensor adjacency table) | **STRONG GO (TONIGHT)** |
| 7 | **Ouroboros** (Zhao et al., Feb 2024) | [arXiv:2402.13720](https://arxiv.org/abs/2402.13720) · [thunlp/Ouroboros](https://github.com/thunlp/Ouroboros) | **YES** (Python phrase pool) | **YES (`KL=0`)** | Phrase-level verification recycling; largely subsumed by **SAM-Decoding + Token Recycling** with cleaner GPU memory footprint | - | **SUBSUMED BY #5+#6** |
| 8 | **OPT-Tree** (Wang et al., 2024) & **Sequoia** (Chen et al., NeurIPS 2024) | [Jikai0Wang/OPT-Tree](https://github.com/Jikai0Wang/OPT-Tree) · [Infini-AI-Lab/Sequoia](https://github.com/Infini-AI-Lab/Sequoia) | **YES** (Python dynamic tree builders) | **YES (`KL=0`)** | Designed for autoregressive drafters (MTP/EAGLE); for parallel DFlash2/DMTP, **DDTree + CaDDTree** is strictly tighter (direct product of marginal probs in 1 shot). Useful only if combining `MTP` leaf extensions. | - | **SUBSUMED BY #1+#2** |
| 9 | **SpecExec** (Svirschevski et al., ICML 2024) | [arXiv:2406.02532](https://arxiv.org/abs/2406.02532) · [yandex-research/specexec](https://github.com/yandex-research/specexec) | **YES** (Python/CUDA cache tree) | **YES (`KL=0`)** | Targets CPU-offloaded `128–256` node trees at `B=1` (`~1000 ms` target); at `B=30`, `Q=128` (`M=3840`) blows up BF16 dense (`>60 ms` compute-bound!). | - | **NO-GO AT `B=20..60`** |
| 10 | **Lookahead Decoding** (Fu et al., ICML 2024) & **Medusa-2** (Cai et al., 2024) | [hao-ai-lab/LookaheadDecoding](https://github.com/hao-ai-lab/LookaheadDecoding) · [FasterDecoding/Medusa](https://github.com/FasterDecoding/Medusa) | **YES** | Lookahead `KL=0`; Medusa needs trained heads | Lookahead wastes huge verify slots (`AL ~ 1.8–2.5`, strictly dominated by DFlash2 `4.2–8.2` + SAM); Medusa-2 requires training new heads (violates zero-training). | - | **NO-GO** |
| 11 | **TiDAR** (*Think in Diffusion, Talk in Autoregression*, Nov 2025) | [arXiv:2511.08923](https://arxiv.org/abs/2511.08923) | Paper / custom trained weights | Requires trained hybrid backbone | Requires joint AR+diffusion training of the target model itself -> **violates zero-training constraint**. | - | **HARD REJECT** |

### Track X2 - Lossless Weight Compression & Memory-Bandwidth Floor Breakers (`KL = 0.000000`)

| # | Paper / System | Exact arXiv / GitHub Link | Open-Source CUDA Today? | Exact `KL=0`? | Honest `B=20..60` Impact on Qwen4-35B-A3B-FP8 | Build Hrs Tonight | Verdict |
|---|---|---|---|---|---|---:|---|
| 12 | **ZipServ** (Fan et al., **ASPLOS 2026**) - TCA-TBE + `ZipGEMM` | [HPMLL/ZipServ_ASPLOS26](https://github.com/HPMLL/ZipServ_ASPLOS26) (★64, Apache 2.0, updated Nov 2026) | **YES** (`csrc/*.cu/.cuh`, `SM80+` `mma.sync` BF16/FP16, explicitly targets **RTX 6000 Pro** GDDR!) | **YES (`0` bit diff)** | **BF16 dense+`lm_head` (`4.64 GB`):** `-30%` bytes -> **`-0.8 to -1.0 ms/step`**! **FP8 E4M3 MoE (`32.21 GB`):** Not built in repo; extending TCA-TBE to FP8 E4M3 faces **hard `~12–18%` Shannon cap** (`max -1.0 to -2.5 ms` net after warp decode, unless Gate-0 proves `< 5.8 bits/wt`!) | **60s Gate-0 entropy probe**; 4–6h BF16 dense; **14–24h** FP8 grouped-MoE | **GATE-0 ENTROPY CHECK FIRST; BF16 POLISH ONLY** |
| 13 | **Shannon-Bound Tile-Level ANS in SGLang** (Tan et al., **ISCA 2026**, NUS + ETH Zurich) | [arXiv:2606.15789](https://arxiv.org/abs/2606.15789) (ref: [facebookresearch/dietgpu](https://github.com/facebookresearch/dietgpu)) | **NO** (official ISCA'26 SGLang repo not yet public as of `2026-12-16`; DietGPU rANS is public) | **YES (`0` bit diff)** | Achieves within `0.01–0.1` bits of Shannon bound & `1.2–1.6×` on HBM-capacity-bound BF16/FP8-E5M2 batches (`Mixtral-176B`). **Critical catch:** Paper evaluated **`FP8-E5M2`** (5-bit exp), NOT Qwen4's **`FP8-E4M3`** (4-bit exp), and its `1.6×` came primarily from increasing max batch size `20 -> 95` when VRAM-starved (we have `+20–25 GiB` FREE VRAM at `B<=60`!). | **16–30+ hrs** from scratch | **NO-GO TONIGHT (UNLESS GATE-0 < 5.5 bpw)** |
| 14 | **NWC** (*Neural Weight Compression*, Sep 2026) | [parda21/NWC](https://github.com/parda21/NWC) (Apache 2.0, `csrc/nwc_ops.cu`, SM75+) | **YES** (PyPI + CUDA matvec, **both BF16 & FP8 E4M3**!) | **YES (`0` bit diff)** | **Ground-truth FP8 E4M3 proof:** BF16 `0.69×` bytes (`1.22×` faster), **FP8 E4M3 `0.87–0.88×` bytes (`12–13%` smaller) at `0.85–1.09×` speed (parity!)** on matvec (`b=1`), and not a grouped Tensor-Core GEMM for `M=240..960`. | Reference only | **EMPIRICAL PROOF FOR X2 BOUND** |
| 15 | **DFloat11** (Zhang et al., NeurIPS 2025) | [arXiv:2504.11651](https://arxiv.org/abs/2504.11651) · [LeanModels/DFloat11](https://github.com/LeanModels/DFloat11) (★674) | **YES** (`dfloat11/decode.cu`, PyPI) | **YES (`0` bit diff)** | **BF16 only** (`~30%` smaller); **decoupled** block decompression to global memory (adds global write+read round-trip -> slower than cuBLAS when VRAM isn't full!). | - | **NO-GO (UNFUSED, BF16-ONLY)** |
| 16 | **Unweight** (Cloudflare Research, Apr 2026) & **Binade** (Dec 2026) & **AmaFloat** (Dec 2026) | [cloudflareresearch/unweight-kernels](https://github.com/cloudflareresearch/unweight-kernels) · [GuyShafir/binade](https://github.com/GuyShafir/binade) · [AmaLS367/AmaFloat](https://github.com/AmaLS367/AmaFloat) | **YES** (Unweight: SM90a Hopper only; Binade: MLX CUDA **tested on RTX PRO 6000**; AmaFloat: Rust `sm_75+`) | **YES (`0` bit diff)** | All **BF16-only** (`8-bit exp -> 4-bit rank`). Crucially, **Binade benchmarked on RTX PRO 6000 96GB** shows `1.13–1.20×` BF16 dense vs **`1.01×` on MoE (`Gemma 4 26B-A4B`)**! Confirms lossless BF16 coding helps `4.64 GB` dense by `< 1 ms` and cannot unlock `2×` on FP8 MoE. | Reference only | **CONFIRMS X2 CEILING** |
| 17 | **NanoFlow** (Zhu et al., OSDI 2025) | [arXiv:2408.12757](https://arxiv.org/abs/2408.12757) · [efeslab/Nanoflow](https://github.com/efeslab/Nanoflow) | **YES** | **YES (`KL=0`)** | Splitting `B=30` into `2×15` microbatches **doubles the `32.2 GB` MoE read (`64.4 GB` = `44 ms` floor!)** unless MoE stays unified - leaving only `~5–6 ms` non-MoE to overlap after `r5_c1..c3`, and SGLang `--enable-two-batch-overlap` requires `attn_dp_size >= 2`. | - | **NO-GO ON 1× G4 `B<=60`** |

### Track X3 - Async / Pipelined Parallel Speculation & Track X4 - Cascade / Expert Budgeting

| # | Paper / System | Exact arXiv / GitHub Link | Open-Source Code Today? | Exact `KL=0`? | Honest `B=20..60` Impact on 1× G4 | Build Hrs | Verdict |
|---|---|---|---|---|---|---:|---|
| 18 | **PEARL** (Liu et al., ICLR 2025) | [arXiv:2408.11850](https://arxiv.org/abs/2408.11850) · [ParallelSpeculativeDecoding](https://github.com/smart-lty/ParallelSpeculativeDecoding) (★177) · [nano-PEARL](https://github.com/smart-lty/nano-PEARL) (★229) | **YES** | **YES (`KL=0`)** | Assumes draft & target run on **separate GPUs** (disaggregated). On 1× G4, target verify saturates `85–97%` GDDR7 BW & `99.4%` GPU busy -> dual-stream overlap hides `<= 1 ms` of a `2.4 ms` draft while adding contention & wasted pre-verify draft work! | - | **NO-GO (NEEDS >= 2 GPUS)** |
| 19 | **PipeSpec** (McDanel et al., May 2025) & **SwiftSpec** (Jun 2025) | [arXiv:2505.01572](https://arxiv.org/abs/2505.01572) · [BradMcDanel/PipeSpec](https://github.com/BradMcDanel/PipeSpec) · [arXiv:2506.11309](https://arxiv.org/abs/2506.11309) | PipeSpec: YES; SwiftSpec: NO | **YES (`KL=0`)** | Same single-GPU physics bottleneck: pipeline parallelism between draft/target stages needs distinct physical devices (or idle SM/BW headroom we do NOT have during `36.85 GB` MoE sweep). | - | **NO-GO ON 1× G4** |
| 20 | **QSpec** (Zhao et al., EMNLP 2025) | [arXiv:2410.11305](https://arxiv.org/abs/2410.11305) · [hku-netexplo-lab/QSpec](https://github.com/hku-netexplo-lab/QSpec) | **YES** (CUDA W4A4/W4A16) | **YES (`KL=0`)** | **Self-speculation (NVFP4 draft -> FP8 verify) FAILS at `B=30`:** Even NVFP4 MoE sweeps all 256 experts (`~16.1 GB` -> `~12 ms` per draft step!). `2` NVFP4 steps + `1` FP8 verify = `~65 ms` for `~4–6` tokens, crushed by `1.25 GB` (`2.4 ms`) 1-shot `DFlash2`/`DMTP`! | - | **HARD NO-GO** |
| 21 | **MoE-Spec** (Feb 2026) | [arXiv:2602.16052](https://arxiv.org/abs/2602.16052) | Paper only | **NO (`KL > 0`!)** | Caps/drops low-probability experts during target MoE verification -> **alters target logits, VIOLATES `KL = 0.000000`**! Cannot touch target verify; DFlash2 draft is dense so no draft MoE to budget either. | - | **HARD REJECT** |

---

## 3. Quantitative Blueprints for the Top 3 Actionable Tonight Moonshots (Ordered by ROI / Risk)

Every moonshot below preserves **`KL = 0.000000`**, **zero training**, **`>= FP8` target weights**, and **universal `SM80–SM120` portability**.

### Moonshot #1 (IMMEDIATE GO, 2–4 hrs, ZERO QSA Tree Rewrite): **Multi-Source `D-MTP` / `B16` + `O(1)` SAM-Decoding + GPU Token Recycling (`W = 16..24`, `topk = 1`)**

1. **Why it wins immediately:** Attacks Premise B without touching QSA's `topk == 1` barrier! Combines **three complementary, `KL = 0.000000` token sources** inside the `W = 16..24` linear verify window (already supported by `@evo-architect`'s staged `r5_c1` GDN conv `kS=16` and `r5_c2` tiled `W4` QSA indexer!):
   - **Source 1 - Best 1-Shot Neural Drafter (1–2 hr A/B sweep on live G4):**
     - Benchmark our baseline `RadixArk/Qwen4-35B-A3B-Dflash2` (`W=8/12/16`) vs **`incoai/Qwen4-35B-A3B-DFlash2`** (long-context fine-tuned drop-in), **`Piggy12/Qwen4-35B-A3B-dmtp`** (official SGLang `D-MTP`, `arXiv:2611.37561`), **`saddestmartiian/Qwen4-35B-A3B-Abliterated-v3-dmtp`** (abliterated-matched DMTP!), **`yhfgyyf/Qwen4-35B-A3B-DMTP-FP8`** (MSE-optimal FP8 DMTP!), and **`karwin7664/Qwen4-35B-A3B-KO-DMTP-B16`** (native `W=16` `T1`-conditioned DMTP!).
     - Cherry-pick upstream SGLang **PR `#56524`/`#55533`** (QSA MTP KV-only fast path, `-500 µs/step` on DMTP `MTP_EXTEND`), **PR `#57020`** (QSA `DFLASH_VERIFY` committed prefix length fix), and **PR `#57301`** (SM120 GDN `BV=8/16` verify tile fix).
   - **Source 2 - `O(1)` Suffix Automaton (`SAM-Decoding`, `arXiv:2411.10666`, upgrading `r5_c4`):**
     - Replace `O(L)` suffix scanning in `r5_c4_suffix_tail_hybrid` with an incremental **`O(1)`-amortized per-token Suffix Automaton** per active request (`max_running_requests = 64` -> `< 8 MB` host RAM total, `< 50 µs` CPU step, or leverage SGLang's in-tree `ngram` SAM + PR `#36978`/`#45054`!), plus optional shared session-repo SAM (strictly opt-in, disabled for `0%`-cache honesty runs!).
     - Uses `r5_c4`'s non-destructive `TAIL_APPEND` default (plus `STRICT_OVERRIDE` when SAM match length `>= 8` tokens!) -> **`0.00%` fresh-text regression**, **`AL = 10..18+`** on real `coding_edit` / multi-file refactors!
   - **Source 3 - Zero-Cost GPU Token Recycling (`arXiv:2408.08696`):**
     - Maintain a tiny per-request (or `[V_active, 8]`) adjacency transition table updated from the target's top-8 logits at *every* verified position (both accepted AND rejected!) at near-zero cost. When `DFlash2` ends at slot `7` (or `SAM` has no match), extend linear slots `8..15` via greedy high-confidence recycled transitions - pure **`0%`-cache intra-response boost** (`+8–15%` free `AL` on repetitive code/JSON/math derivations!).
2. **Projected Live Impact (`B = 20..60`, stacked on `r5_c1..c3`):**
   - **`0%`-cache mixed/code:** `B=20: 155–230 tok/s/req`, `B=30: 140–195 tok/s/req` (`4.2K–5.9K agg`), `B=60: 6.0K–8.2K agg`.
   - **Real `coding_edit` (`switch-cc`, `W=16..24`, `AL = 11..18`):** **`B=20: 250–380+ tok/s/req`**, **`B=30: 220–340+ tok/s/req` (`6.6K–10.2K agg`)**, **`B=60: 9.5K–13.5K+ agg`**!

---

### Moonshot #2 (ORACLE-GATED, 0.5 hr Oracle -> 5–8 hrs Full Build): **Device-Side Static `DDTree` (SGLang PR `#57189`) + `CaDDTree` Budget Selector + `DeepSeek-V4` Branch-Aware QSA Tree Verify (`Q = 16..32`)**

1. **Why SGLang PR `#57189` Changes the Build Math Tonight:**
   - Previously (`#229`), `R5-H8` looked like a risky 10+ hr greenfield rewrite. Today we discovered **`sgl-project/sglang#57189`** ALREADY implements the complete **zero-D2H-sync, CUDA-graph-capturable, device-side static-template `DDTree` builder + greedy tree verifier + KV slot compactor (`dflash_ddtree.py`, 446 lines)**!
   - Exact dominance-closure template counts ($\sum_{k=1}^{d}\prod_{j=0}^{k-1}(r_j+1) \le Q$, computed directly):
     - `D = 8, top_b = 3`: `Q = 16` -> **`170` templates**; `Q = 24` -> `366` templates.
     - `D = 16, top_b = 2`: `Q = 16` -> **`140` templates**; `Q = 24` -> **`401` templates**; `Q = 32` -> **`828` templates**!
     - `D = 16, top_b = 3`: `Q = 16` -> **`233` templates**; `Q = 24` -> **`755` templates**; `Q = 32` -> **`1,744` templates**!
   - Scoring `[B=30, 828]` templates is a single `< 30 µs` batched matrix multiply on GPU - 100% CUDA-graph safe!
   - **Bonus Multi-Source Synergy:** A `Q = 24..32` tree can carry **BOTH** the `DFlash2`/`DMTP` top-`B` branches **AND** a `SAM` / `Token Recycling` branch off the root simultaneously - eliminating any heuristic `TAIL_APPEND` vs `STRICT_OVERRIDE` guessing!
2. **Remaining GPU Engineering (Following `arXiv:2609.24698` DeepSeek-V4 Tree Blueprint):**
   - `hybrid_linear_attn_backend.py:450,644,1073` ALREADY plumbs `retrieve_next_token / sibling / parent` tree metadata.
   - Lift `qwen_sparse_attn_backend.py:507,2874` (`topk == 1` guard) with **branch-aware ancestor-masked QSA verify**:
     1. Apply tree `anc_mask` (ancestor-only causal visibility within the `Q` draft slots; committed prefix `0..L-1` shared by all nodes).
     2. Isolate QSA compressed-key / pending-ring writes into a per-step **temporary scratchpad** (no cross-branch contamination!), then compact only the single accepted path back into the live QSA ring & GDN ReplaySSM checkpoint (`arXiv:2609.24698` Section 3).
   - Add `CaDDTree` (`arXiv:2606.01813`) per-round unimodal cost-aware budget (`gap_threshold` fast-path to linear `Q=8` when confidence is high, branching to `Q=24..32` when top-1 margin is narrow!).
3. **Mandatory 30-Minute Offline Oracle Gate (BEFORE writing ANY QSA tree CUDA/Triton code!):**
   - Log real per-position `top_b=4` log-probs + ground-truth target greedy tokens across our `0%`-cache EN/ZH/code/math suite for `RadixArk`, `Piggy12/dmtp`, and `KO-DMTP-B16`.
   - Simulate exact `DDTree` (`Q = 12, 16, 24, 32`) & `CaDDTree` vs best linear path using measured Flamegraph #0 verify latency $T_{\text{verify}}(B, Q)$.
   - **Hard Go/Kill Rule:** Proceed to the 5–8 hr QSA tree backend **ONLY if the offline oracle proves `>= +20% AL/ms` net gain on `0%`-cache mixed/code** over the best linear `W`! (If `D=8` tree saturates at `< +12%` and `KO-DMTP-B16` proves weak on EN/code, pivot immediately instead of burning 8 hours!)

---

### Moonshot #3 (60-Second Gate-0 First! Strictly Entropy-Gated): **Bit-Exact Lossless Weight Compression (`ZipServ` TCA-TBE + FP8 E4M3 Entropy Audit)**

1. **60-Second Gate-0 Probe on Live Qwen4 Safetensors (ZERO Kernel Risk):**
   - Measure per-layer Shannon entropy $H(W)$ (bits/weight), top-4 exponent coverage, and top-8 exponent coverage across Qwen4's **actual block-128 scaled FP8 E4M3 MoE weights (`32.212 GB`)** and **BF16 dense + `lm_head` (`4.638 GB`)**.
2. **Decision Matrix (Hard Math, Zero Wishful Thinking):**
   - **Case A (Expected: FP8 E4M3 MoE $H \in [6.5, 7.2]\text{ bpw}$, i.e., only `10–19%` theoretical headroom):**
     - **KILL FP8 MoE compression immediately** (saves 16+ hours of futile PTX work; matches `parda21/NWC`'s empirical `12–13%` FP8 E4M3 parity result!).
     - Optionally apply **off-the-shelf `HPMLL/ZipServ_ASPLOS26` (`SM80+` Apache-2.0)** ONLY to the **`4.638 GB` BF16 dense + `lm_head`** (`~30%` lossless compression -> `3.25 GB`, saving **`~0.8–1.0 ms/step`**, 4–6 hrs) ONLY if Flamegraph #0 confirms BF16 dense/LM is still bandwidth-bound (not BF16 TC compute-bound at `M = 480`).
   - **Case B (Black-Swan Upside: Block-128 FP8 E4M3 MoE $H < 5.6\text{ bpw}$ / top-4 exponents cover `>= 97%` of weights -> `>= 28%` lossless compression!):**
     - **GREENLIGHT FP8 TCA-TBE (`ZipServ`-style 6-bit packed E4M3 + outlier bitmap) fused into SM120 MoE!** Shrinking `32.21 GB -> ~23.2 GB` cuts the `22.08 ms` MoE STREAM wall to **`~15.9 ms` (`-6.2 ms/step`!)** with `KL = 0.000000` - genuinely breaking `#229`'s `25.26 ms` floor!

---

## 4. Recommended Overnight Execution Sequence (Coordinating Track A + Track X)

1. **Minute 0 (on `[GPU_FREE]`):** `@batch-opt` captures Stage-0 Baseline + Flamegraph #0 (`B = 10, 20, 30, 60`, both `zero_cache` and `coding_edit`). In parallel (60 sec, zero interference), run **X2 Gate-0 FP8 E4M3 Shannon Entropy Probe** on Qwen4's safetensors.
2. **Hours 0–2 (Track A + Moonshot #1a - High-Certainty Wins):**
   - Land `@evo-architect`'s pre-verified `r5_c1..c3` (`ReplaySSM L=64` + `kS=16` conv + Split-K QSA `pack4` + tiled `W4` + draft-private FP8 head/backbone) + cherry-pick SGLang **PR `#57020`** & **`#57301`**.
   - Run **Drafter Zoo A/B** (`RadixArk`, `incoai/DFlash2`, `Piggy12/dmtp`, `saddestmartiian/Abliterated-v3-dmtp`, `yhfgyyf/DMTP-FP8`, `karwin7664/KO-DMTP-B16`) + SGLang **PR `#56524`** (QSA MTP KV-only fast path) to lock the highest-`AL/ms` neural drafter at `B=20..60`.
3. **Hours 2–4 (Moonshot #1b + Moonshot #2 Oracle):**
   - Wire **`O(1)` SAM-Decoding + GPU Token Recycling** (`r5_c4` upgraded, `W=16..24`, `topk=1`) -> immediately unlocks `250–380+ tok/s/req` (`B=20..30`) and `9.5K–13.5K+` (`B=60`) on `coding_edit` with `0.00%` fresh-text regression.
   - Run the **30-minute Offline `DDTree`/`CaDDTree` Oracle** (`Q=16, 24, 32`) on real logged logits from the winning drafter(s).
4. **Hours 4–10 (Conditional Moonshot Execution):**
   - If **Moonshot #2 Oracle `>= +20% AL/ms`**: Adapt SGLang **PR `#57189` (`dflash_ddtree.py`)** + implement **`arXiv:2609.24698` branch-aware QSA tree verify** + `CaDDTree` dynamic budget!
   - If **X2 Gate-0 FP8 Entropy `< 5.6 bpw`**: Prototype FP8 TCA-TBE (`ZipServ` layout) fused MoE kernel; otherwise skip FP8 MoE compression and optionally evaluate `ZipServ` on `4.64 GB` BF16 dense+`lm_head` only if BW-bound.
5. **Hard-Killed Dead Ends (Spend ZERO Hours Tonight):** `PEARL` / `PipeSpec` / `SwiftSpec` (1× G4), `NanoFlow` microbatch splitting, `QSpec` NVFP4->FP8 self-spec, `MoE-Spec` target budgeting (`KL > 0`), `TiDAR` (requires training), `DFloat11` unfused decode, `2-step chained DFlash2` (`W=8+8`).
