# Qwen4-35B-A3B Abliterated on Google Colab G4 (96 GB Blackwell)

Deploy abliterated `Qwen4-35B-A3B` (FP8 or BF16) on Google Colab G4 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, 96 GB GDDR7, SM120) or H100 (80 GB, SM90) with `google-colab-cli`, and expose an OpenAI-compatible API at `http://127.0.0.1:8000/v1` over an OpenSSH ControlMaster tunnel.

For autonomous AI coding agents, see [AGENTS.md](AGENTS.md).

## Universal optimization stack (SM80 through SM120)

All core throughput, prefill, tail-latency, memory, mid-batch `xhigh`, and long-context gains come from three architecture-agnostic universal overlays (`patches/r3_universal_overlay.patch`, `patches/r4_universal_overlay.patch`, and `patches/r5_universal_overlay.patch`) that run across NVIDIA SM80, SM89, SM90, SM100, and SM120 GPUs with `KL = 0.000000` bit-exact logit parity:

- QSA sparse attention: FP4 single-pass, per-tile row-packed decode (`B2`/`B3`/`B4`), and mid-batch Split-K `pack4` (`B=10..60`, `1.53x-2.06x`) with dynamic `multi_processor_count` tiling, bounded graph metadata page-table copies, universal grouped and tiled verify-row FP8 indexer (`d in {2, 3, 4, 8, 10, 12, 16}`), CUDA sparse top-k v2, and 0-bit-diff CUDA chunked QSA prefill.
- MoE activation fusion: 0-bit-diff SM89-SM120 CUDA `fused_silu_mul_quant_fp8` (`I=512`, `12x` faster than unfused SwiGLU + quant, `0` FP8/scale/E2E bit differences, auto-fallback on SM80) paired with Zipfian split Triton 3.9 `w13`/`_down.json` configs.
- Native BF16 CUDA-graph logits buffer with lazy FP32 promotion (`-2.0 GiB` VRAM, removes redundant FP32 casts on greedy steps while preserving FP32 for sampled requests and logprobs) and Hybrid draft `lm_head` (`Marlin W4A16 <= 64`, `NVFP4 TC` or `FP8 W8A8 > 64`, `-0.45 ms` at `B=1` and `-0.26 ms` at `B=30`).
- GDN linear attention: replay-SSM lazy-fold ring (`L=16` or `L=32`), zero-spill inline GDN pre-fold, deferred lazy conv commit with odd- and wide-`kS` CUDA verify conv (`kS % 2 == 1` fix, `kS in {3, 4, 5, 6, 8, 10, 12, 16}`), opt-in Zero-Sync Partial-Tail Graft O(1) SAM (`MIN_MATCH=8`), and SM-aware context-parallel dispatch for skewed mixed-length prefill batches.
- HyperConnection: exact early inject-gate split (`hc_inject_gate_exact` + `hc_combine_apply_exact`) paired with L2-tiled cuBLAS mix for large-M prefill (`0` bit differences).
- Continuous SLA scheduling: `--stream-interval 1` across high-batch profiles plus `--prefill-decode-interval 1` in `fp8_throughput_sla` to prevent long-context prefill head-of-line stalls.
- Runtime capability auto-dispatch in `scripts/deploy.sh`: selects compatible KV cache dtype (`fp4_e4m3_block16` on SM100+, `fp8_e4m3` on SM89/SM90, `bf16` on SM80), QSA indexer and draft `lm_head` precision (`fp8` on SM89+, `bf16` on SM80), and safe VRAM headroom (`<= 0.80` on `< 90 GiB` GPUs).

## Verified performance and billing (Colab G4 96 GB, 0% prefix cache)

All numbers below use realistic mixed EN, ZH, Code, and Math workloads with 0% prefix cache overlap (Round 4 + Round 5 frozen stack, `configs/launch_profiles.json` schema `5.0-frozen`).

| Metric | `fp8_throughput_peak` (high-concurrency champion) | `fp8_throughput_sla` (continuous and long-ctx SLA) | `fp8_peak_balanced` (solo, interactive, 128K default) | `bf16_heretic_v3` (full BF16) |
|---|---|---|---|---|
| Model and drafter | `slugger2333/Qwen4-35B-A3B-FP8-Abliterated` + native MTP-2 (`d=3`, `stream=1`) | Same + `--prefill-decode-interval 1` | Same + `RadixArk/Qwen4-35B-A3B-Dflash2` (`W=8`, Radix ON) | `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3` + DFlash2 (`W=8`) |
| Steady aggregate decode | `18,375.2 tok/s` peak (`18,285.7` final-cert at `B=896`, `3.86x` vs v1) | `18,129 tok/s` burst (`96.4%` W/S at `C=256`, `91.4%` W/S at `C=512`) | `3,973 tok/s` decode (`b=64`, Radix ON) | `679 tok/s` (`b=16`) |
| E2E wall aggregate | `15,098.9 tok/s` (`4.21x` vs v1 `3,584`; `15,497.8` agg decode) | `14,975 tok/s` burst | `b=1` 8-domain mean `585.1` to `586.2 tok/s` (`812.2` to `828.0` peak, `TTFT 38.7 ms`) | `b=1` mean `367.7 tok/s` (`461.4` peak) |
| Tail latency (`ITL`) | `B=896` `ITL p95 132.6 ms` (`3.63x` lower), burst `ITL p99 254.5 ms` (`2.09x` lower) | `64x8K` `ITL p99 380.7 ms` (`37.4x` lower); `16x32K` `383.2 ms` (`35.4x` lower); `C=256` `135.7 ms` | `b=1` `p95 cITL 7.41 ms` (`61K`: `7.65 ms`) | `p95 cITL 12.27 ms` |
| Prefill and long context (`0%` cache) | `32K`/`64K` `28.1K tok/s` (`-250 ms` at `64K`), `116K` `27.6K tok/s` (`-478 ms`), skewed `[24K, 3x2.7K]` `28.9K tok/s` | Same prefill kernels with decode-interleaved SLA | `61K` prefill `29.2K tok/s` (`TTFT 2,094 ms`, `-306 ms`), `115K` `28.7K tok/s` (`-522 ms`), `1.50M` FP4 KV (`+53%`) | `131K` max ctx |
| Colab billing (`12.35 CU/hr`) | `0.227 CU / 1M` wall tok (`0.188 CU / 1M` steady tok) | `12.35 CU/hr` | `12.35 CU/hr`, `24.2` to `25.6 GB` free VRAM | `12.35 CU/hr`, `81.9 GiB` VRAM + `49.8 GB` RAM |
| Anti-drift and quality gates | `KL = 0.000000` (`1,325/1,325` top-1); `21,975/21,976` (`99.9954%`) multi-chunk sparse; `0.000000` custom drift vs vanilla Iter 0; `10/10` uncensored (`0` refusals); `B=96` `0/96` contam; `B=512 x 1,300` tok `0/512` leaks | `KL = 0.000000` (scheduler-only flag over `fp8_throughput_peak`) | `KL = 0.000000`, full 37-test PASS (`0` refusals) | Quick PASS (`0` refusals) |

Concurrency scaling for `fp8_throughput_peak` (`B = 64, 256, 512, 704, 896`): steady `5,217`, `12,235`, `16,016`, `17,469`, `18,286 tok/s` (`ITL p95`: `33.8`, `74.6`, `89.7`, `113.8`, `132.6 ms`). Optional profile `fp8_throughput_lowlat` (`MTP-3 d=4, B=704, L=32`) delivers `17,538.0 tok/s` peak steady at lower per-request step latency.

### Round 5 `B <= 30` `reasoning_effort="xhigh"` & `1M` Radix Certified Profiles (`KL = 0.000000`)

| Profile | Drafter & Stack | `zero_cache` (512t, `0%` cache) `B=1 / 10 / 20 / 30` | `coding_edit` (1024t) `B=1 / 10 / 20 / 30` | Verification |
|---|---|---|---|---|
| `fp8_peak_balanced` *(Upgraded `1M` Daily Default)* | `Blackfrost-AI/Cyber-Frost-35B-DFlash2` (`W=8`), Radix ON, `1M` ctx, `#57301`, `Hybrid`, `R5-C7a/b` | `380.2` (`7.2 ms`) `/ 1,507.9 (AL=3.10) / 2,292.2 / 3,088.4` | `461.9` (`7.4 ms`) `/ 1,711.3` (`TTFT 250 ms`) `/ 2,650.0` (`2,298` wall) `/ 3,507.5` (`3,055.4` wall, `81.1%` hit, `TTFT 271 ms`) | `KL = 0.000000` (`1,325/1,325`), `3.66M` FP4 KV tokens, `22.6-23.2 GB` free |
| `fp8_xhigh_midbatch_mtp4` | Native `MTP d=4`, `L=32`, `#56524` KV-only draft extend, `hybrid` head, `R5-C7a/b` | `376.8 / 1,480 / 2,452 / 3,379` (`6.5-23.1 ms`, `+9.7%` B=30, `2,999` wall) | `440.7 / 1,592 / 2,579 / 3,481` (`6.6-25.0 ms`, `0%` cache) | `KL = 0.000000` (`1,325/1,325`), full 37-test PASS (`coding 6/6, math 5/6 [baseline match], zh 4/4, json 4/4, think 3/3, uncensored 10/10, ppl 1.176`) |
| `fp8_xhigh_agent_cyberfrost` | `Blackfrost-AI/Cyber-Frost-35B-DFlash2` (`W=8`), `L=32`, `Marlin<=64/FP8>64`, `R5-C7a/b` | `389.9` (`+7.5%`) `/ 1,476 / 2,431 / 3,222` (`7.3-27.8 ms`) | `434.4` (`453.0` Graft) `/ 1,791 / 2,766 / 3,909` (`4,101` @ 512t, `0%` cache) | `KL = 0.000000`, `24/24` integrity, `10/10` uncensored (`ppl 1.175`) |

See [OPTIMIZATION_REPORT.md](OPTIMIZATION_REPORT.md) for the full Round 1 through Round 5 experiment log, [docs/OPTIMIZATION_DECISION_ARCHIVE.md](docs/OPTIMIZATION_DECISION_ARCHIVE.md) for leave-one-out ablation, hard-killed anti-drift ledger, and operational tradeoffs, and [docs/ROUND4_2X_OPPORTUNITY_AUDIT.md](docs/ROUND4_2X_OPPORTUNITY_AUDIT.md) for the prefill and long-context bottleneck analysis.

## Prerequisites

1. Verify local tools are available: `python3`, `ssh` (with an SSH key under `~/.ssh/`, required by `google-colab-cli`), `curl`, and `tar`.
2. Install `google-colab-cli`:
   ```bash
   uv tool install google-colab-cli
   ```
3. Authenticate Colab once in an interactive terminal:
   ```bash
   colab whoami
   ```
   Set `HTTPS_PROXY` first if your network requires a proxy to reach Google. On macOS, the scripts detect system HTTP and HTTPS proxies automatically when `HTTPS_PROXY` is unset.

## Quickstart

Clone the repository and enter the directory:

```bash
git clone https://github.com/blankhoney/qwen4-g4-turbo.git
cd qwen4-g4-turbo
```

### Option A: Fresh zero-cache deploy (15 to 18 minutes)

This path installs SGLang from GitHub and PyPI, applies `patches/r3_universal_overlay.patch`, `patches/r4_universal_overlay.patch`, and `patches/r5_universal_overlay.patch`, compiles the kernels, and downloads model weights directly to the Colab VM with `HF_XET_HIGH_PERFORMANCE=1` (no weights are downloaded to your local machine).

Deploy the high-concurrency champion (`18.4K tok/s`, `MTP-2 d=3`, `B=896`, `0%` cache):

```bash
./scripts/deploy.sh --gpu G4 --profile fp8_throughput_peak
```

Deploy the continuous and long-context SLA profile (`37.4x` lower concurrent long-context `ITL p99`, `96.4%` continuous `W/S`):

```bash
./scripts/deploy.sh --gpu G4 --profile fp8_throughput_sla
```

Deploy the solo, interactive, and 128K long-context default (`DFlash2 W=8`, Radix ON; `--gpu auto` prefers G4 96 GB and allows H100 80 GB):

```bash
./scripts/deploy.sh
```

Deploy the full BF16 model (`OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3`):

```bash
./scripts/deploy.sh --gpu G4 --precision bf16
```

`deploy.sh` runs six stages:
1. Provisions a Colab GPU (`G4` requires RTX PRO 6000 Blackwell with at least `90,000 MiB` VRAM; `H100` requires H100 with at least `78,000 MiB` VRAM) and terminates mismatched or downgraded allocations automatically.
2. Starts an auto-reconnecting OpenSSH ControlMaster tunnel (`127.0.0.1:8000` to remote `8000`) and syncs `kernels/`, `configs/`, `patches/`, `benchmarks/`, and `experiments_b/bench_high_batch.py` to `/root/qwen4-g4-turbo`.
3. Runs `configs/install_sglang_env.sh` on the Colab VM (or restores the warm cache when `--use-drive-cache` is passed).
4. Detects runtime CUDA compute capability (`SM80` through `SM120`), launches SGLang on the Colab VM with `HF_XET_HIGH_PERFORMANCE=1`, and starts a zero-CPU Colab Pro+ Jupyter keepalive loop.
5. Polls `http://127.0.0.1:8000/v1/models` through the SSH tunnel until ready.
6. Runs a live streaming smoke test over the tunnel and prints TTFT and decode throughput.

### Option B: Fast warm-cache deploy from Google Drive (3 to 5 minutes)

If you have access to a shared `qwen4-g4-turbo-share` Google Drive bundle, add a shortcut to your own Drive instead of downloading via browser to avoid Drive's 24-hour public-link quota:

1. Right-click `qwen4-g4-turbo-share` in Google Drive, select **Organize**, select **Add shortcut to Drive**, and place it at `My Drive/qwen4-g4-turbo-share`.
2. Deploy using the warm-cache environment and compiled caches from Drive while pulling weights directly from Hugging Face:
   ```bash
   ./scripts/deploy.sh \
     --gpu G4 \
     --profile fp8_throughput_peak \
     --use-drive-cache \
     --drive-cache-dir /content/drive/MyDrive/qwen4-g4-turbo-share \
     --skip-drive-weights
   ```

Colab's `colab drivemount` uses per-VM ephemeral OAuth (`dfs_ephemeral`). On a brand-new Colab VM, the CLI prints a Drive authorization link; open it once, approve access, and press Enter so deployment continues.

To build and upload your own two-folder Drive cache (`qwen4-g4-turbo-share/` and `qwen4-g4-turbo-private/`) from a running G4 VM:

```bash
./scripts/sync_drive_cache.sh push -s qwen4-g4
```

## Check status and stop billing

Inspect compute-unit balance, burn rate, active sessions, local SSH tunnel state, GPU telemetry, and `/v1/models` health:

```bash
./scripts/status.sh -s qwen4-g4
```

Stop a single named session while preserving any other active Colab sessions:

```bash
./scripts/stop.sh -s qwen4-g4
```

Stop every active session on your account, clean up untracked `[?]` backend orphans, and verify `0 active sessions` and `0.00/hr` burn (up to 6 verification passes):

```bash
./scripts/stop.sh --all
```

## Call the local OpenAI-compatible API

Bypass local HTTP proxies when calling `127.0.0.1:8000` (`curl --noproxy '*'` or `NO_PROXY=127.0.0.1,localhost`).

```bash
curl --noproxy '*' http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "slugger2333/Qwen4-35B-A3B-FP8-Abliterated",
    "messages": [{"role": "user", "content": "Explain Blackwell SM120 architecture in three bullet points."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'
```

Python `openai` SDK:

```python
import os
from openai import OpenAI

os.environ["NO_PROXY"] = "127.0.0.1,localhost"
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="slugger2333/Qwen4-35B-A3B-FP8-Abliterated",
    messages=[{"role": "user", "content": "Hello from Colab G4!"}],
)
print(resp.choices[0].message.content)
```

## Optional SM120-only appendix

On `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`capability == (12, 0)`), `configs/patch_sglang_custom.py` enables optional low-M (`M <= 16`) FP8 MoE V3, FP8 PDL W8A16 dense GEMV, and HC FP8 boundary CUDA kernels (`kernels/`), plus evolved `triton_3_9_0` device-named MoE JSON configs (`configs/E=256,N=512,...json`, `M=16..16384`). On all other GPUs (`SM80`, `SM89`, `SM90`, `SM100`), both `scripts/deploy.sh` and `configs/patch_sglang_custom.py` automatically skip these SM120-only hooks with zero errors while keeping the entire Universal Layer active.

## Upstream SGLang contributions

Nine universal cross-GPU PRs submitted to `sgl-project/sglang` (all local patches and tests staged in `upstream_prs/`; `619 passed, 273 subtests passed, 0 failed` on SM120; see [upstream_prs/SUBMITTED_PRS.md](upstream_prs/SUBMITTED_PRS.md)):

- [sgl-project/sglang#58711](https://github.com/sgl-project/sglang/pull/58711): bound QSA graph row metadata page-table copies to `active_pages` (`pr06`).
- [sgl-project/sglang#58714](https://github.com/sgl-project/sglang/pull/58714): opt-in native BF16 `GraphSharedOutput` logits buffer with lazy FP32 promotion (`pr07`).
- [sgl-project/sglang#58716](https://github.com/sgl-project/sglang/pull/58716): bit-exact split HyperConnection early inject gate and apply kernel (`M > 32`, `pr09`).
- [sgl-project/sglang#58717](https://github.com/sgl-project/sglang/pull/58717): device-named `triton_3_9_0` FP8 MoE configs (`M=16..16384`, 19 entries) for RTX PRO 6000 Server Edition (`pr02`).
- [sgl-project/sglang#58750](https://github.com/sgl-project/sglang/pull/58750): generalize grouped verify MQA indexer decode to `d in {2, 3, 4, 8}` across SM80 through SM120 (`pr10`).
- [sgl-project/sglang#58751](https://github.com/sgl-project/sglang/pull/58751): SM-aware context-parallel dispatch for skewed GDN FlashInfer prefill batches (`pr14`).
- [sgl-project/sglang#58752](https://github.com/sgl-project/sglang/pull/58752): L2-tiled cuBLAS large-M HyperConnection `mix()` with 0 bit differences (`pr12`).
- [sgl-project/sglang#58753](https://github.com/sgl-project/sglang/pull/58753): opt-in zero-spill inline GDN ReplaySSM pre-fold with lifecycle drain and invalidation (`pr13`).
- [sgl-project/sglang#59023](https://github.com/sgl-project/sglang/pull/59023): opt-in bit-exact SM89 through SM120 CUDA `fused_silu_mul_quant_fp8` for 4x128 block-FP8 MoE (`12x` on `I=512`, `pr15/0002`).
- Follow-up offers on dependent PRs: QSA FP4 single-pass + per-tile row packing ([#58344 comment](https://github.com/sgl-project/sglang/pull/58344#issuecomment-7764451495), `pr01` / `pr01b`), SM80+ CUDA chunked QSA prefill ([#58344 comment](https://github.com/sgl-project/sglang/pull/58344#issuecomment-7769548465), `pr11`), QSA FP4 Split-K `pack4` ([#58344 comment](https://github.com/sgl-project/sglang/pull/58344#issuecomment-7799317253), `pr16/0001`), GDN `kS=3` + opt-in lazy conv commit ([#55489 comment](https://github.com/sgl-project/sglang/pull/55489#issuecomment-7764452980), `pr08`), odd-`kS` `gdn_verify_conv` fix ([#55489 comment](https://github.com/sgl-project/sglang/pull/55489#issuecomment-7799316271), `pr15/0001`), and tiled grouped verify MQA indexer for wide `d` ([#58750 comment](https://github.com/sgl-project/sglang/pull/58750#issuecomment-7799315227), `pr16/0002`).

## Repository layout

```text
qwen4-g4-turbo/
├── scripts/
│   ├── common.sh                     # Proxy detection, session parsing, ControlMaster SSH tunnel, Pro+ keepalive
│   ├── deploy.sh                     # Provision G4/H100, upload stack, install or restore cache, multi-GPU dispatch, smoke test
│   ├── status.sh                     # Inspect CU quota, sessions, tunnel, GPU telemetry, and /v1/models health
│   ├── stop.sh                       # Scoped session stop (-s) and account-wide zero-billing stop (--all)
│   ├── remote_job.sh                 # Detached cloud tmux job runner (start, status, tail, wait, kill)
│   └── sync_drive_cache.sh           # Two-folder Google Drive warm-cache push, pull, and status via colab drivemount
├── configs/                          # SGLang installer, launch_profiles.json (v5.0), hook patcher, Triton MoE JSONs
├── kernels/                          # SM89+ fused SwiGLU+FP8 quant + optional SM120-only CUDA kernels (cap-gated)
├── patches/                          # PR #56441 patch + Universal SM80-SM120 Round 3, Round 4, and Round 5 overlays
├── benchmarks/                       # Streaming latency, prefill/long-ctx (bench_prefill_longctx.py), parity, wraparound, 37-test eval
├── experiments_b/                    # High-concurrency benchmark harness (bench_high_batch.py)
├── optimization/                     # GOES evolutionary search framework and SM120 roofline model
├── upstream_prs/                     # Universal cross-GPU upstream PR packs for sgl-project/sglang
├── docs/                             # Optimization surveys, first-principles reframe, Round 4 audit, and decision archive
├── AGENTS.md                         # Autonomous AI-agent deployment and operation guide
├── LICENSE                           # Apache License 2.0
├── OPTIMIZATION_REPORT.md            # Multi-round optimization report
└── README.md                         # This file
```
