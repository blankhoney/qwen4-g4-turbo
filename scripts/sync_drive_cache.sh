#!/usr/bin/env bash
# Google Drive Warm-Cache Backup & Fast-Restore for Qwen4-G4-Turbo on Colab G4 (96GB).
# Isolated 2-folder layout:
#   1) /content/drive/MyDrive/qwen4-g4-turbo-share/   (sanitized, share-safe)
#      - qwen4-g4-turbo-code.tar.{zst|gz}             (scripts, kernels, configs, patches, docs, upstream_prs)
#      - qwen4-g4-env-sm120-cu130-py313.tar.{zst|gz}  (pre-built /opt/sglang + /opt/sglang-venv + SM120/JIT caches)
#      - manifest.json, SHARE_GUIDE.md
#   2) /content/drive/MyDrive/qwen4-g4-turbo-private/ (owner personal only)
#      - hf_models.tar (optional 60 GB HF weights mirror), personal_runs.tar.gz
#
# Uses native `colab drivemount` (/content/drive/MyDrive) — never runs `rclone` on Colab.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

DRIVE_MOUNT="/content/drive"
SHARE_DIR="/content/drive/MyDrive/qwen4-g4-turbo-share"
PRIVATE_DIR="/content/drive/MyDrive/qwen4-g4-turbo-private"
INCLUDE_WEIGHTS=true
WAIT_DONE=true

usage() {
  cat <<'EOF'
Usage: sync_drive_cache.sh <push|pull|status> [OPTIONS]

Commands:
  push    Build & upload sanitized shareable package (code + pre-built env + SM120/JIT
          caches + manifest.json + SHARE_GUIDE.md) to qwen4-g4-turbo-share/, and owner
          personal weights/runs (unless --skip-weights) to qwen4-g4-turbo-private/.
  pull    Mount Google Drive on a Colab G4 VM and restore pre-built env + SM120/JIT
          caches from --cache-dir (and optionally weights from --private-dir unless
          --skip-weights).
  status  Mount Google Drive (if needed) and inspect both share/ and private/ directories.

Options:
  -s, --session NAME     Colab session name (default: qwen4-g4 or $COLAB_SESSION)
  --cache-dir PATH       Shareable Drive cache dir (default: /content/drive/MyDrive/qwen4-g4-turbo-share)
  --private-dir PATH     Owner private Drive dir   (default: /content/drive/MyDrive/qwen4-g4-turbo-private)
  --skip-weights         Skip backing up / restoring the 60GB HF model weights archive
  --no-wait              Start push/pull inside remote tmux and return immediately
  -h, --help             Show this help
EOF
}

if [[ $# -lt 1 ]]; then
  usage; exit 2
fi

SUBCMD="$1"; shift

while [[ $# -gt 0 ]]; do
  case "$1" in
    -s|--session)   SESSION_NAME="$2"; shift 2 ;;
    --cache-dir)    SHARE_DIR="$2"; shift 2 ;;
    --private-dir)  PRIVATE_DIR="$2"; shift 2 ;;
    --skip-weights) INCLUDE_WEIGHTS=false; shift ;;
    --no-wait)      WAIT_DONE=false; shift ;;
    -h|--help)      usage; exit 0 ;;
    *)              log_error "Unknown argument: $1"; usage; exit 2 ;;
  esac
done

verify_colab_auth

ensure_drive_mounted() {
  local sess="$1"
  "${SCRIPT_DIR}/remote_job.sh" ensure-tunnel -s "${sess}" -p "${LOCAL_PORT}" >/dev/null
  if remote_exec_ssh "${sess}" "test -d '${DRIVE_MOUNT}/MyDrive'"; then
    log_info "Google Drive already mounted at ${DRIVE_MOUNT}/MyDrive on '${sess}'."
    return 0
  fi
  stop_kernel_keepalive "${sess}" >/dev/null 2>&1 || true
  log_info "Mounting Google Drive at ${DRIVE_MOUNT} on '${sess}' (1-click per-VM DriveFS OAuth if prompted)..."
  if [[ -t 0 ]]; then
    colab drivemount -s "${sess}" "${DRIVE_MOUNT}"
  else
    colab drivemount -s "${sess}" "${DRIVE_MOUNT}" < /dev/null
  fi
  if ! remote_exec_ssh "${sess}" "test -d '${DRIVE_MOUNT}/MyDrive'"; then
    log_error "Google Drive mount verification failed (${DRIVE_MOUNT}/MyDrive missing)."
    return 1
  fi
  start_kernel_keepalive "${sess}" || true
  log_info "Google Drive mounted successfully."
}

case "${SUBCMD}" in
  status)
    ensure_drive_mounted "${SESSION_NAME}"
    remote_exec_ssh "${SESSION_NAME}" "
      df -h '${DRIVE_MOUNT}/MyDrive' || true
      echo '=== Share-Safe Folder (${SHARE_DIR}) ==='
      ls -lh '${SHARE_DIR}' 2>/dev/null || echo '(not created yet)'
      if [[ -f '${SHARE_DIR}/manifest.json' ]]; then
        echo '--- manifest.json ---'
        cat '${SHARE_DIR}/manifest.json'
      fi
      echo '=== Private Owner Folder (${PRIVATE_DIR}) ==='
      ls -lh '${PRIVATE_DIR}' 2>/dev/null || echo '(not created yet)'
    "
    ;;

  push)
    ensure_drive_mounted "${SESSION_NAME}"

    # Sync sanitized project source (prefer `git archive HEAD` when in a git repo;
    # otherwise exclude local state, results, logs, and credential files explicitly).
    log_info "Syncing sanitized project tree to /tmp/qwen4-share-stage..."
    remote_exec_ssh "${SESSION_NAME}" "rm -rf /tmp/qwen4-share-stage && mkdir -p /tmp/qwen4-share-stage"
    CTL_SOCK="/tmp/qwen4-colab-${SESSION_NAME}.ctl"
    if git -C "${PROJECT_ROOT}" rev-parse --verify HEAD >/dev/null 2>&1; then
      git -C "${PROJECT_ROOT}" archive --format=tar HEAD | gzip -1 | \
        ssh -S "${CTL_SOCK}" -o LogLevel=ERROR root@colab "tar -xzf - -C /tmp/qwen4-share-stage"
    else
      COPYFILE_DISABLE=1 tar -C "${PROJECT_ROOT}" --no-xattrs \
        --exclude='.git' \
        --exclude='.runtime' \
        --exclude='runs' \
        --exclude='benchmarks/results' \
        --exclude='benchmarks/experiment_log.json' \
        --exclude='experiments_b/results' \
        --exclude='optimization/decision.tsv' \
        --exclude='__pycache__' \
        --exclude='*.pyc' \
        --exclude='*.log' \
        --exclude='.env' \
        --exclude='.env.*' \
        --exclude='*auth*.json' \
        --exclude='client_secret*.json' \
        --exclude='credentials*.json' \
        --exclude='*.pem' \
        --exclude='*.key' \
        -czf - . 2>/dev/null | \
        ssh -S "${CTL_SOCK}" -o LogLevel=ERROR root@colab "tar -xzf - -C /tmp/qwen4-share-stage"
    fi

    # Trailing X template is required by macOS/BSD mktemp.
    TMP_SCRIPT="$(mktemp /tmp/drive_push_XXXXXX)"
    cat > "${TMP_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
SHARE_DIR="${SHARE_DIR}"
PRIVATE_DIR="${PRIVATE_DIR}"
INCLUDE_WEIGHTS="${INCLUDE_WEIGHTS}"
mkdir -p "\${SHARE_DIR}" "\${PRIVATE_DIR}"

if command -v zstd >/dev/null 2>&1; then
  EXT="tar.zst"
  COMP="zstd -T0 -3 -q"
elif command -v pigz >/dev/null 2>&1; then
  EXT="tar.gz"
  COMP="pigz -1 -p 16"
else
  EXT="tar.gz"
  COMP="gzip -1"
fi

T_ALL=\$(date +%s)
echo "[\$(date '+%H:%M:%S')] Starting isolated 2-folder Google Drive backup (ext=\${EXT}, comp=\${COMP})"

# 1. SHARE-SAFE: Source tree (scripts, kernels, configs, patches, benchmarks, docs, upstream_prs)
T0=\$(date +%s)
CODE_ARC="qwen4-g4-turbo-code.\${EXT}"
echo "[\$(date '+%H:%M:%S')] [1/4] Building share-safe \${CODE_ARC}..."
tar -C /tmp/qwen4-share-stage -cf - . | \${COMP} > "\${SHARE_DIR}/\${CODE_ARC}.tmp"
mv -f "\${SHARE_DIR}/\${CODE_ARC}.tmp" "\${SHARE_DIR}/\${CODE_ARC}"
rm -rf /tmp/qwen4-share-stage
echo "[\$(date '+%H:%M:%S')] [1/4] Done in \$(( \$(date +%s) - T0 ))s: \$(ls -lh "\${SHARE_DIR}/\${CODE_ARC}" | awk '{print \$5}')"

# 2. SHARE-SAFE: Pre-built /opt/sglang + /opt/sglang-venv + compiled SM120 .so + JIT caches
#    Excludes .git and credential files, while keeping tokenizers/tiktoken/tokenizer modules intact.
T0=\$(date +%s)
ENV_ARC="qwen4-g4-env-sm120-cu130-py313.\${EXT}"
echo "[\$(date '+%H:%M:%S')] [2/4] Building share-safe \${ENV_ARC}..."
cd /
ENV_ITEMS=(opt/sglang opt/sglang-venv)
for p in tmp/sglang_sm120_* root/.cache/sglang root/.triton tmp/torchinductor_root root/.cache/flashinfer; do
  if [ -e "/\${p}" ]; then
    ENV_ITEMS+=("\${p}")
  fi
done
tar -C / \
  --exclude='.git' \
  --exclude='.git-credentials' \
  --exclude='__pycache__' \
  --exclude='*.pyc' \
  -cf - "\${ENV_ITEMS[@]}" | \${COMP} > "\${SHARE_DIR}/\${ENV_ARC}.tmp"
mv -f "\${SHARE_DIR}/\${ENV_ARC}.tmp" "\${SHARE_DIR}/\${ENV_ARC}"
echo "[\$(date '+%H:%M:%S')] [2/4] Done in \$(( \$(date +%s) - T0 ))s: \$(ls -lh "\${SHARE_DIR}/\${ENV_ARC}" | awk '{print \$5}') (items: \${ENV_ITEMS[*]})"

# 3. SHARE-SAFE: SHARE_GUIDE.md + manifest.json
cat > "\${SHARE_DIR}/SHARE_GUIDE.md" <<'GUIDEEOF'
# Qwen4-35B-A3B SM120 (Google Colab G4 96GB) — Shared warm-cache guide

This folder (\`qwen4-g4-turbo-share\`) contains only share-safe code, pre-built Python/SGLang dependencies, and compiled SM120 caches.

## Fast deployment from Google Drive (3 to 5 minutes)

Add a shortcut to your own Google Drive instead of downloading directly in a browser so you avoid Drive's 24-hour public-link download quota:

1. In Google Drive, right-click \`qwen4-g4-turbo-share\`, select **Organize**, select **Add shortcut to Drive**, and save it under **My Drive** as \`My Drive/qwen4-g4-turbo-share\`.
2. On a machine with \`google-colab-cli\` authenticated (\`colab whoami\`), unpack \`qwen4-g4-turbo-code.tar.*\` or clone the GitHub repository.
3. Run \`deploy.sh\` with \`--use-drive-cache --skip-drive-weights\` to restore the pre-built SM120 environment and JIT caches from Drive while pulling model weights directly from Hugging Face (\`HF_XET_HIGH_PERFORMANCE=1\`):

\`\`\`bash
./scripts/deploy.sh \\
  --gpu G4 \\
  --precision fp8 \\
  --use-drive-cache \\
  --drive-cache-dir /content/drive/MyDrive/qwen4-g4-turbo-share \\
  --skip-drive-weights
\`\`\`

Colab's \`colab drivemount\` uses ephemeral per-VM OAuth (\`dfs_ephemeral\`). On a brand-new Colab VM, the CLI prints a Google Drive authorization URL. Open it once, approve access, and press Enter to continue. Omit \`--use-drive-cache\` for a zero-click fresh build directly from GitHub, PyPI, and Hugging Face (15 to 18 minutes).

4. Check status or stop billing when finished:
\`\`\`bash
./scripts/status.sh
./scripts/stop.sh --all
\`\`\`

## Contents
- \`manifest.json\`: build metadata (GPU, Python version, archive names, byte sizes, UTC timestamp).
- \`qwen4-g4-turbo-code.tar.*\`: scripts, custom SM120 kernels, configs, PR patches, benchmarks, docs, and upstream PR drafts.
- \`qwen4-g4-env-sm120-cu130-py313.tar.*\`: pre-built SGLang, Python 3.13 venv, compiled SM120 CUDA extensions, and FlashInfer/Triton/CuTeDSL JIT caches.
GUIDEEOF

echo "[\$(date '+%H:%M:%S')] [3/4] Writing manifest.json..."
python3 - "\${SHARE_DIR}" "\${CODE_ARC}" "\${ENV_ARC}" <<'PYEOF'
import json, os, subprocess, sys, time
share_dir, code_arc, env_arc = sys.argv[1:4]
gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv,noheader"]).decode().strip()
files = {}
for fn in (code_arc, env_arc):
    fp = os.path.join(share_dir, fn)
    files[fn] = {"size_bytes": os.path.getsize(fp), "size_gib": round(os.path.getsize(fp) / (1024**3), 3)}
manifest = {
    "schema": "qwen4-g4-turbo-share-v1",
    "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "gpu": gpu,
    "python": subprocess.check_output(["python3", "--version"]).decode().strip(),
    "code_archive": code_arc,
    "env_archive": env_arc,
    "files": files,
}
with open(os.path.join(share_dir, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=2)
print(json.dumps(manifest, indent=2))
PYEOF

# 4. OWNER PRIVATE ONLY: 60 GB HF weights warm-mirror + raw runs
if [ "\${INCLUDE_WEIGHTS}" = "true" ] && [ -d /root/.cache/huggingface/hub ]; then
  T0=\$(date +%s)
  echo "[\$(date '+%H:%M:%S')] [4/4] Backing up owner private HF weights -> \${PRIVATE_DIR}/hf_models.tar..."
  tar -C / -cf "\${PRIVATE_DIR}/hf_models.tar.tmp" root/.cache/huggingface/hub
  mv -f "\${PRIVATE_DIR}/hf_models.tar.tmp" "\${PRIVATE_DIR}/hf_models.tar"
  echo "[\$(date '+%H:%M:%S')] [4/4] Private weights done in \$(( \$(date +%s) - T0 ))s: \$(ls -lh "\${PRIVATE_DIR}/hf_models.tar" | awk '{print \$5}')"
else
  echo "[\$(date '+%H:%M:%S')] [4/4] Skipping private HF weights mirror (INCLUDE_WEIGHTS=\${INCLUDE_WEIGHTS})."
fi
if [ -d /root/qwen4-g4-turbo/runs ]; then
  tar -C /root/qwen4-g4-turbo -czf "\${PRIVATE_DIR}/personal_runs.tar.gz" runs 2>/dev/null || true
fi

sync
echo "[\$(date '+%H:%M:%S')] DRIVE_PUSH_COMPLETE total_elapsed=\$(( \$(date +%s) - T_ALL ))s"
EOF

    "${SCRIPT_DIR}/remote_job.sh" start -s "${SESSION_NAME}" -n drive_push --script "${TMP_SCRIPT}"
    rm -f "${TMP_SCRIPT}"
    if [[ "${WAIT_DONE}" == "true" ]]; then
      "${SCRIPT_DIR}/remote_job.sh" wait -s "${SESSION_NAME}" -n drive_push --poll 10 --timeout 3600
    fi
    ;;

  pull)
    ensure_drive_mounted "${SESSION_NAME}"
    TMP_SCRIPT="$(mktemp /tmp/drive_pull_XXXXXX)"
    cat > "${TMP_SCRIPT}" <<EOF
#!/usr/bin/env bash
set -euo pipefail
SHARE_DIR="${SHARE_DIR}"
PRIVATE_DIR="${PRIVATE_DIR}"
INCLUDE_WEIGHTS="${INCLUDE_WEIGHTS}"
if [ ! -f "\${SHARE_DIR}/manifest.json" ]; then
  echo "ERROR: Drive cache manifest not found at \${SHARE_DIR}/manifest.json" >&2
  exit 1
fi

extract_archive() {
  local arc="\$1"
  local dest="\$2"
  case "\${arc}" in
    *.tar.zst) zstd -dc -T0 "\${arc}" | tar -xf - -C "\${dest}" ;;
    *.tar.gz)
      if command -v pigz >/dev/null 2>&1; then
        pigz -dc -p 16 "\${arc}" | tar -xf - -C "\${dest}"
      else
        gzip -dc "\${arc}" | tar -xf - -C "\${dest}"
      fi
      ;;
    *.tar) tar -xf "\${arc}" -C "\${dest}" ;;
    *) echo "Unknown archive format: \${arc}" >&2; return 1 ;;
  esac
}

T_ALL=\$(date +%s)
echo "[\$(date '+%H:%M:%S')] Restoring share-safe warm cache from \${SHARE_DIR}..."
cat "\${SHARE_DIR}/manifest.json"

ENV_ARC=\$(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("env_archive",""))' "\${SHARE_DIR}/manifest.json")
if [ -n "\${ENV_ARC}" ] && [ -f "\${SHARE_DIR}/\${ENV_ARC}" ]; then
  T0=\$(date +%s)
  echo "[\$(date '+%H:%M:%S')] [1/2] Restoring \${ENV_ARC} (/opt/sglang, /opt/sglang-venv, SM120 .so & JIT caches)..."
  extract_archive "\${SHARE_DIR}/\${ENV_ARC}" "/"
  echo "[\$(date '+%H:%M:%S')] [1/2] Restored env + JIT caches in \$(( \$(date +%s) - T0 ))s"
else
  echo "ERROR: env_archive missing in \${SHARE_DIR}" >&2
  exit 1
fi

if [ "\${INCLUDE_WEIGHTS}" = "true" ] && [ -f "\${PRIVATE_DIR}/hf_models.tar" ]; then
  T0=\$(date +%s)
  echo "[\$(date '+%H:%M:%S')] [2/2] Restoring owner private HF weights from \${PRIVATE_DIR}/hf_models.tar..."
  extract_archive "\${PRIVATE_DIR}/hf_models.tar" "/"
  echo "[\$(date '+%H:%M:%S')] [2/2] Restored HF weights in \$(( \$(date +%s) - T0 ))s"
else
  echo "[\$(date '+%H:%M:%S')] [2/2] Skipping Drive weights restore (INCLUDE_WEIGHTS=\${INCLUDE_WEIGHTS}); server pulls via HF_XET_HIGH_PERFORMANCE=1."
fi

echo "[\$(date '+%H:%M:%S')] DRIVE_PULL_COMPLETE total_elapsed=\$(( \$(date +%s) - T_ALL ))s"
EOF

    "${SCRIPT_DIR}/remote_job.sh" start -s "${SESSION_NAME}" -n drive_pull --script "${TMP_SCRIPT}"
    rm -f "${TMP_SCRIPT}"
    if [[ "${WAIT_DONE}" == "true" ]]; then
      "${SCRIPT_DIR}/remote_job.sh" wait -s "${SESSION_NAME}" -n drive_pull --poll 10 --timeout 3600
    fi
    ;;

  *)
    log_error "Unknown subcommand: ${SUBCMD}"
    usage; exit 2
    ;;
esac
