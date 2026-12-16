# Qwen4-35B-A3B Abliterated on Google Colab G4 (96 GB Blackwell)

Deploy abliterated `Qwen4-35B-A3B` (FP8 or BF16) on Google Colab G4 (`NVIDIA RTX PRO 6000 Blackwell Server Edition`, 96 GB GDDR7, SM120) or H100 (80 GB, SM90) with `google-colab-cli`, and expose an OpenAI-compatible API at `http://127.0.0.1:8000/v1` over an OpenSSH ControlMaster tunnel.

For autonomous AI coding agents, see [AGENTS.md](AGENTS.md).

## Universal optimization stack (SM80 through SM120)

All core throughput, latency, memory, and long-context gains come from an architecture-agnostic universal overlay (`patches/r3_universal_overlay.patch`) that runs across NVIDIA SM80, SM89, SM90, SM100, and SM120 GPUs with `KL = 0.000000` bit-exact logit parity:

- QSA FP4 single-pass and per-tile row-packed decode (`B2`/`B3`/`B4`) with dynamic `multi_processor_count` tiling and bounded graph metadata page-table copies.
- Native BF16 CUDA-graph logits buffer with lazy FP32 promotion (`-2.0 GiB` VRAM, removes redundant FP32 cast and softcap overhead on greedy steps while preserving FP32 for sampled requests and logprobs).
- GDN replay-SSM lazy-fold ring (`L=16` or `L=32`) paired with deferred lazy conv commit and CUDA verify conv (`kS in {3, 4, 8}`).
- Exact HyperConnection early-gate split (`hc_inject_gate_exact` + `hc_combine_apply_exact`), eliminating cold residual DRAM re-reads with `0` bit differences.
- Runtime capability auto-dispatch in `scripts/deploy.sh`: automatically selects compatible KV cache dtype (`fp4_e4m3_block16` on SM100+, `fp8_e4m3` on SM89/SM90, `bf16` on SM80), draft `lm_head` precision (`fp8` on SM89+, shared `bf16` on SM80), and safe VRAM headroom (`<= 0.80` on `< 90 GiB` GPUs).

## Verified performance and billing (Colab G4 96 GB, 0% prefix cache)

All throughput numbers use realistic mixed EN, ZH, Code, and Math workloads with 0% prefix cache overlap.

| Metric | `fp8_throughput_peak` (high-concurrency champion) | `fp8_throughput_lowlat` (low-latency batch) | `fp8_peak_balanced` (solo, interactive, 128K default) | `bf16_heretic_v3` (full BF16) |
|---|---|---|---|---|
| Model and drafter | `slugger2333/Qwen4-35B-A3B-FP8-Abliterated` + native MTP-2 (`d=3`) | Same + native MTP-3 (`d=4`) | Same + `RadixArk/Qwen4-35B-A3B-Dflash2` (`W=8`, Radix ON) | `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3` + DFlash2 (`W=8`) |
| Steady aggregate decode | `17,717.2 tok/s` peak (`17,674.8` mean; hardened `17,663.3` peak at `B=896`) | `17,538.0 tok/s` peak (`17,524.2` mean at `B=704`) | `3,973 tok/s` decode (`b=64`, Radix ON) | `679 tok/s` (`b=16`) |
| E2E wall aggregate | `14,718.5 tok/s` (`4.11x` vs v1 `3,584`) | `13,996 tok/s` (`TTFT p95 2,984 ms`, `ITL p95 387 ms`) | `b=1` 8-domain mean `585.1` to `586.2 tok/s` (`812.2` to `828.0` peak, `TTFT 38.7 ms`) | `b=1` mean `367.7 tok/s` (`461.4` peak) |
| Long context (`61K` / `116K`) | `131K` max ctx, `625K` to `685K` FP4 KV slots | `131K` max ctx | `454.7 tok/s` at `61K` (`+24%`), `411.2 tok/s` at `116K`, `1.50M` FP4 KV slots (`+53%`) | `131K` max ctx |
| Power and Colab billing | `516` to `532 W` (`34.3 tok/s/W`), `12.35 CU/hr` (`0.233 CU / 1M` wall tok; `0.194 CU / 1M` steady tok) | `12.35 CU/hr` | `12.35 CU/hr`, `25.6 GB` free VRAM | `12.35 CU/hr`, `81.9 GiB` VRAM + `49.8 GB` RAM |
| Anti-drift and quality gates | `KL = 0.000000` vs v1 (`1,325/1,325` top-1); `0.000000` custom drift vs vanilla Iter 0; `10/10` uncensored (`0` refusals); `B=96` `0/96` contam; `B=512 x 1,300` tok (`81x` wraparound) `0/512` leaks | `KL = 0.000000` (`1,325/1,325` top-1) | `KL = 0.000000`, full 37-test PASS (`0` refusals) | Quick PASS (`0` refusals) |

Concurrency scaling for `fp8_throughput_peak` (`B = 64, 256, 512, 704, 896`): steady `5,211`, `11,894`, `15,462`, `16,876`, `17,717 tok/s` (E2E wall `4,428`, `9,871`, `12,604`, `13,988`, `14,719 tok/s`).

See [OPTIMIZATION_REPORT.md](OPTIMIZATION_REPORT.md) for the full experiment log and [docs/OPTIMIZATION_DECISION_ARCHIVE.md](docs/OPTIMIZATION_DECISION_ARCHIVE.md) for leave-one-out ablation and operational tradeoffs (including when to choose `--disable-radix-cache` batch throughput vs Radix prefix-cached interactive serving).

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

This path installs SGLang from GitHub and PyPI, compiles the kernels, and downloads model weights directly to the Colab VM with `HF_XET_HIGH_PERFORMANCE=1` (no weights are downloaded to your local machine).

Deploy the high-concurrency champion (`17.7K tok/s`, `MTP-2 d=3`, `B=896`, `0%` cache):

```bash
./scripts/deploy.sh --gpu G4 --profile fp8_throughput_peak
```

Deploy the low-latency high-batch profile (`17.5K tok/s`, `MTP-3 d=4`, `B=704`):

```bash
./scripts/deploy.sh --gpu G4 --profile fp8_throughput_lowlat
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
2. Starts an auto-reconnecting OpenSSH ControlMaster tunnel (`127.0.0.1:8000` to remote `8000`) and syncs `kernels/`, `configs/`, `patches/`, `benchmarks/`, and `experiments_b/` to `/root/qwen4-g4-turbo`.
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

On `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`capability == (12, 0)`), `configs/patch_sglang_custom.py` enables optional low-M (`M <= 16`) FP8 MoE V3, FP8 PDL W8A16 dense GEMV, and HC FP8 boundary CUDA kernels (`kernels/`), plus evolved `triton_3_9_0` device-named MoE JSON configs (`configs/E=256,N=512,...json`). On all other GPUs (`SM80`, `SM89`, `SM90`, `SM100`), both `scripts/deploy.sh` and `configs/patch_sglang_custom.py` automatically skip these SM120-only hooks with zero errors while keeping the entire Universal Layer active.

## Upstream SGLang contributions

Universal cross-GPU fixes submitted to `sgl-project/sglang` (all local patches and tests staged in `upstream_prs/`; see [upstream_prs/SUBMITTED_PRS.md](upstream_prs/SUBMITTED_PRS.md)):

- [sgl-project/sglang#58711](https://github.com/sgl-project/sglang/pull/58711): bound QSA graph row metadata page-table copies to `active_pages` (`pr06`).
- [sgl-project/sglang#58714](https://github.com/sgl-project/sglang/pull/58714): opt-in native BF16 `GraphSharedOutput` logits buffer with lazy FP32 promotion (`pr07`).
- [sgl-project/sglang#58716](https://github.com/sgl-project/sglang/pull/58716): bit-exact split HyperConnection early inject gate and apply kernel (`M > 32`, `pr09`).
- [sgl-project/sglang#58717](https://github.com/sgl-project/sglang/pull/58717): device-named `triton_3_9_0` FP8 MoE configs (`M=16..4096`) for RTX PRO 6000 Server Edition (`pr02`; local `configs/` covers `M=1..2560`).
- Follow-up offers on open dependent PRs: QSA FP4 single-pass + per-tile row packing on [#58344](https://github.com/sgl-project/sglang/pull/58344#issuecomment-7764451495) (`pr01` / `pr01b`), and GDN `kS=3` + opt-in lazy conv commit on [#55489](https://github.com/sgl-project/sglang/pull/55489#issuecomment-7764452980) (`pr08`).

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
├── configs/                          # SGLang installer, launch_profiles.json (v3.0), hook patcher, Triton MoE JSONs
├── kernels/                          # Optional SM120-only CUDA kernels (dynamically gated on cap == (12, 0))
├── patches/                          # PR #56441 patch + Universal SM80-SM120 Round 3 overlay (r3_universal_overlay.patch)
├── benchmarks/                       # Streaming latency (bench_suite.py), parity, wraparound, and 37-test quality eval
├── experiments_b/                    # High-concurrency benchmark harness (bench_high_batch.py)
├── optimization/                     # GOES evolutionary search framework and SM120 roofline model
├── upstream_prs/                     # Universal cross-GPU upstream PR packs for sgl-project/sglang
├── docs/                             # Optimization surveys, first-principles reframe, and decision archive
├── AGENTS.md                         # Autonomous AI-agent deployment and operation guide
├── LICENSE                           # Apache License 2.0
├── OPTIMIZATION_REPORT.md            # Multi-round optimization report
└── README.md                         # This file
```
