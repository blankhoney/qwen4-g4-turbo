# Agent deployment guide

Use this guide to deploy and operate Qwen4-35B-A3B Abliterated (FP8 or BF16) on Google Colab G4 (NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM, SM120). The scripts expose an OpenAI-compatible API at `http://127.0.0.1:8000/v1` over an OpenSSH ControlMaster tunnel managed by `google-colab-cli`.

## Prerequisites

1. Verify local tools are installed: `python3`, `ssh` (with an SSH key under `~/.ssh/` required by `google-colab-cli`), `curl`, and `tar`.
2. Install `google-colab-cli` with `uv tool install google-colab-cli` or `pip install google-colab-cli`.
3. Authenticate Colab once in an interactive terminal:
   ```bash
   colab whoami
   ```
   Never bypass OAuth login prompts or CAPTCHAs. If `colab whoami` is unauthenticated, ask the user to sign in once before continuing.
4. On macOS, `scripts/common.sh` detects system HTTP and HTTPS proxy settings with `scutil --proxy` when `HTTPS_PROXY` is unset. Always bypass proxies when calling `127.0.0.1:8000` by passing `--noproxy '*'` to `curl` or setting `NO_PROXY=127.0.0.1,localhost`.

## Deploy a Colab G4 server

Choose one of the two bootstrap paths below.

### Fresh zero-cache deploy

This path builds SGLang from GitHub and PyPI, compiles the SM120 kernels, and downloads model weights directly to the Colab VM with `HF_XET_HIGH_PERFORMANCE=1`. It downloads no weights to the local machine and takes 15 to 18 minutes.

```bash
./scripts/deploy.sh --gpu G4 --profile fp8_throughput_peak
```

Pass `--profile <name>` to pick a profile from `configs/launch_profiles.json` (`fp8_peak_balanced` for the upgraded Round 5 `1M`-context Radix-ON daily interactive and coding-agent default with `3.66M` FP4 KV tokens and `Cyber-Frost W=8`, `fp8_xhigh_midbatch_mtp4` for Round 5 `B <= 30` `xhigh` zero-cache reasoning at `3,379 tok/s`, `fp8_xhigh_agent_cyberfrost` for Round 5 `B <= 30` `xhigh` coding and agent workflows at `389.9` `B=1` / `3,909` `B=30` edit, `fp8_throughput_peak` for 18.4K tok/s high-concurrency, `fp8_throughput_sla` for continuous and long-context SLA with 37x lower `ITL p99`, `fp8_throughput_lowlat` for 17.5K low-latency batch, `fp8_solo_extreme`, or `bf16_heretic_v3`). The default `--gpu auto` prefers G4 (RTX PRO 6000 Blackwell, at least 90,000 MiB VRAM) and allows H100 (at least 78,000 MiB VRAM). At launch, `deploy.sh` detects the GPU's CUDA compute capability (`SM80` through `SM120`) automatically, keeping the Universal Layer (Round 3, Round 4, and Round 5 `KL = 0.000000` overlays plus SM89+ `fused_silu_mul_quant_fp8`) active across all compatible GPUs while skipping SM120-only extras on non-SM120 hardware and adapting KV cache and draft `lm_head` dtypes cleanly. After allocation, `deploy.sh` checks `nvidia-smi` for both GPU model family and minimum VRAM, and terminates any mismatched or downgraded runtime automatically. If installation, launch, or smoke testing fails on a newly allocated session, `deploy.sh` stops that session on exit.

### Fast warm-cache deploy from Google Drive

Add a shortcut to the shared `qwen4-g4-turbo-share` folder under `My Drive` in Google Drive, then run:

```bash
./scripts/deploy.sh \
  --gpu G4 \
  --precision fp8 \
  --use-drive-cache \
  --drive-cache-dir /content/drive/MyDrive/qwen4-g4-turbo-share \
  --skip-drive-weights
```

This path restores the prebuilt virtual environment and compiled SM120 caches from Google Drive while pulling weights from Hugging Face. Cold start drops to 3 to 5 minutes.

Colab's `colab drivemount` uses ephemeral OAuth scoped to each new VM endpoint (`dfs_ephemeral`). When the CLI prints a Drive authorization URL for a new VM, ask the user to open the link, approve access, and press Enter so deployment continues. Omit `--skip-drive-weights` only when restoring weights from your own private `qwen4-g4-turbo-private/hf_models.tar` archive.

## Operate a live runtime

- Check account quota, active sessions, GPU telemetry, tunnel state, and `/v1/models` health:
  ```bash
  ./scripts/status.sh -s qwen4-g4 -p 8000
  ```
- Reuse the ControlMaster SSH socket at `/tmp/qwen4-colab-<session>.ctl` for remote commands. Colab limits each runtime to one active `colab ssh` WebSocket and returns HTTP 429 on concurrent connections:
  ```bash
  ssh -S /tmp/qwen4-colab-qwen4-g4.ctl root@colab "nvidia-smi"
  ```
- Run long benchmarks or builds inside detached cloud `tmux` sessions so local sleep or network drops do not interrupt remote work:
  ```bash
  ./scripts/remote_job.sh start -s qwen4-g4 -n bench --cmd "python3 /root/qwen4-g4-turbo/benchmarks/bench_suite.py --quick --no-log"
  ./scripts/remote_job.sh wait -s qwen4-g4 -n bench
  ```
- Keep Colab Pro+ background execution active. `deploy.sh` launches a zero-CPU Jupyter keepalive loop so Colab does not reap the VM when the laptop sleeps. Use SSH rather than `colab exec` while the server runs. `scripts/sync_drive_cache.sh` pauses and restarts the keepalive loop automatically around `colab drivemount`.
- Do not install or run `rclone` on Colab VMs, because Colab revokes GPU sessions when it detects `rclone`. Use `scripts/sync_drive_cache.sh` with native `colab drivemount`.

## Stop runtimes and confirm zero billing

Stop one named session while leaving any other active Colab sessions running:

```bash
./scripts/stop.sh -s qwen4-g4
```

Stop every active session on the account, clean up untracked `[?]` backend orphans, and verify that `colab sessions` reports no active sessions and `colab usage` reports `0.00/hr` (up to 6 verification passes):

```bash
./scripts/stop.sh --all
```

## Repository layout

- `scripts/`: deployment, status, stop, remote `tmux` runner, and Google Drive warm-cache sync scripts.
- `configs/`: SGLang launch profiles (`launch_profiles.json`), installer (`install_sglang_env.sh`), hook patcher, and tuned SM120 Triton MoE configs.
- `kernels/`: SM89+ 0-bit-diff `fused_silu_mul_quant_fp8` and optional SM120-only CUDA and Triton kernels.
- `patches/`: upstream SGLang PR patches and Universal SM80-SM120 Round 3, Round 4, and Round 5 overlays.
- `benchmarks/`: streaming latency, logit parity, and quality evaluation scripts.
- `experiments_b/`: high-concurrency benchmark harness (`bench_high_batch.py`).
- `optimization/`: GOES evolutionary search framework and SM120 roofline model.
- `upstream_prs/`: upstream PR drafts for `sgl-project/sglang`.
- `docs/`: design notes and decision archives.
