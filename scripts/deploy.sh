#!/usr/bin/env bash
# 1-Click Deployment Script for Qwen4-35B-A3B Abliterated on Google Colab G4 (96GB Blackwell).
# Provisions verified G4 96GB (or H100 80GB with --gpu auto, strict VRAM + GPU-model guard) ->
# uploads kernels/, configs/, patches/, benchmarks/ -> runs configs/install_sglang_env.sh (or restores
# Google Drive warm cache) -> downloads weights directly on Colab via HF_XET_HIGH_PERFORMANCE=1 ->
# launches profile from configs/launch_profiles.json -> keeps auto-reconnecting ControlMaster SSH
# tunnel at http://127.0.0.1:8000/v1 -> verifies live OpenAI streaming health & tok/s.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

PRECISION="fp8"
PROFILE=""
GPU_TYPE="auto"
MAX_WAIT_MIN=90
RETRY_SLEEP_SEC=180
REUSE_SESSION=false
SKIP_INSTALL=false
SKIP_SMOKE=false
USE_DRIVE_CACHE=false
DRIVE_SKIP_WEIGHTS=false
DRIVE_CACHE_DIR="/content/drive/MyDrive/qwen4-g4-turbo-share"
DRIVE_PRIVATE_DIR="/content/drive/MyDrive/qwen4-g4-turbo-private"
REMOTE_ROOT="/root/qwen4-g4-turbo"
SERVER_LOG="/root/qwen4-server.log"
SERVER_PID_FILE="/root/qwen4-server.pid"

usage() {
  cat <<'EOF'
Usage: deploy.sh [OPTIONS]

1-click deployment of Qwen4-35B-A3B Abliterated (FP8 or BF16) on Google Colab G4
(RTX PRO 6000 96GB Blackwell) or H100 (80GB), exposed locally at
http://127.0.0.1:8000/v1 via an OpenSSH ControlMaster tunnel.

Options:
  --precision fp8|bf16     Shortcut selecting profile (default: fp8):
                             fp8  -> fp8_peak_balanced
                             bf16 -> bf16_heretic_v3
  --profile NAME           Explicit profile from configs/launch_profiles.json:
                             fp8_peak_balanced          (1M-ctx Radix ON daily default, Cyber-Frost W=8)
                             fp8_xhigh_midbatch_mtp4    (xhigh B<=30 zero-cache/lowest-ITL, MTP-3 d=4)
                             fp8_xhigh_agent_cyberfrost (xhigh B<=30 coding-agent/B=1 peak, Cyber-Frost W=8)
                             fp8_throughput_peak        (18.4K tok/s concurrent, B=896, MTP-2)
                             fp8_throughput_sla         (continuous & long-ctx SLA, 37x lower P5 ITL p99)
                             fp8_throughput_lowlat      (17.5K tok/s low-lat, B=704, MTP-3)
                             fp8_solo_extreme           (b=1 block_size=10 peak)
                             bf16_heretic_v3            (full BF16 precision)
  --gpu auto|G4|H100       Target Colab GPU (default: auto -> prefers G4, then H100;
                           rejects & terminates downgraded GPUs automatically)
  -s, --session NAME       Colab session name (default: qwen4-g4)
  -p, --port PORT          Local OpenAI API port (default: 8000)
  --max-wait-min MIN       Max minutes to poll Colab for GPU capacity (default: 90)
  --retry-sleep-sec SEC    Seconds between polling cycles (default: 180)
  --use-drive-cache        Mount Google Drive (/content/drive) and restore pre-built
                           env + compiled SM120/JIT caches from --drive-cache-dir
                           (cuts ~15-18m cold start to ~3-5m)
  --drive-cache-dir PATH   Shareable Drive cache path or shortcut
                           (default: /content/drive/MyDrive/qwen4-g4-turbo-share)
  --drive-private-dir PATH Owner private Drive weights dir
                           (default: /content/drive/MyDrive/qwen4-g4-turbo-private)
  --skip-drive-weights     With --use-drive-cache, restore env + JIT caches from Drive
                           and pull model weights via HF_XET_HIGH_PERFORMANCE=1
  --reuse-session          Reuse an already-running verified G4/H100 session
  --skip-install           Skip configs/install_sglang_env.sh (when reusing warm VM)
  --skip-smoke             Skip final live streaming tok/s smoke check
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --precision)          PRECISION="$2"; shift 2 ;;
    --profile)            PROFILE="$2"; shift 2 ;;
    --gpu)                GPU_TYPE="$2"; shift 2 ;;
    -s|--session)         SESSION_NAME="$2"; shift 2 ;;
    -p|--port)            LOCAL_PORT="$2"; shift 2 ;;
    --max-wait-min)       MAX_WAIT_MIN="$2"; shift 2 ;;
    --retry-sleep-sec)    RETRY_SLEEP_SEC="$2"; shift 2 ;;
    --use-drive-cache)    USE_DRIVE_CACHE=true; shift ;;
    --drive-cache-dir)    DRIVE_CACHE_DIR="$2"; shift 2 ;;
    --drive-private-dir)  DRIVE_PRIVATE_DIR="$2"; shift 2 ;;
    --skip-drive-weights) DRIVE_SKIP_WEIGHTS=true; shift ;;
    --reuse-session)      REUSE_SESSION=true; shift ;;
    --skip-install)       SKIP_INSTALL=true; shift ;;
    --skip-smoke)         SKIP_SMOKE=true; shift ;;
    -h|--help)            usage; exit 0 ;;
    *)                    log_error "Unknown argument: $1"; usage; exit 2 ;;
  esac
done

case "${PRECISION}" in
  fp8|bf16) ;;
  *) log_error "Invalid --precision '${PRECISION}'. Allowed: fp8, bf16."; exit 2 ;;
esac

if [[ -z "${PROFILE}" ]]; then
  if [[ "${PRECISION}" == "bf16" ]]; then
    PROFILE="bf16_heretic_v3"
  else
    PROFILE="fp8_peak_balanced"
  fi
fi

case "${GPU_TYPE}" in
  auto|G4|H100) ;;
  *) log_error "Invalid --gpu '${GPU_TYPE}'. Allowed: auto, G4, H100."; exit 2 ;;
esac

require_cmd colab
require_cmd ssh
require_cmd tar
require_cmd curl
require_cmd python3
verify_colab_auth

PROFILES_JSON="${PROJECT_ROOT}/configs/launch_profiles.json"
INSTALL_SCRIPT="${PROJECT_ROOT}/configs/install_sglang_env.sh"
if [[ ! -f "${PROFILES_JSON}" || ! -f "${INSTALL_SCRIPT}" ]]; then
  log_error "Missing configs under ${PROJECT_ROOT}/configs/ (launch_profiles.json / install_sglang_env.sh)."
  exit 1
fi

# Validate requested profile exists before allocating any billable GPU.
python3 - "${PROFILES_JSON}" "${PROFILE}" <<'PYEOF'
import json, sys
data = json.load(open(sys.argv[1]))
prof = sys.argv[2]
if prof not in data.get("profiles", {}):
    avail = ", ".join(data.get("profiles", {}).keys())
    print(f"ERROR: profile '{prof}' not found. Available: {avail}", file=sys.stderr)
    sys.exit(2)
PYEOF

ALLOCATED_GPU_ARCH=""
OWNED_ALLOCATION=false

cleanup_on_failure() {
  local rc=$?
  if [[ "${rc}" -ne 0 && "${OWNED_ALLOCATION}" == "true" ]]; then
    if [[ -n "${ALLOCATED_GPU_ARCH}" ]]; then
      log_warn "Deployment failed (rc=${rc}), but verified ${ALLOCATED_GPU_ARCH} session '${SESSION_NAME}' is KEPT ALIVE so you can resume with --reuse-session (or stop billing via ${SCRIPT_DIR}/stop.sh -s ${SESSION_NAME})."
    else
      log_warn "Deployment failed before GPU verification (rc=${rc}); stopping unverified session '${SESSION_NAME}'..."
      stop_kernel_keepalive "${SESSION_NAME}" >/dev/null 2>&1 || true
      stop_local_tunnel "${SESSION_NAME}" >/dev/null 2>&1 || true
      colab stop -s "${SESSION_NAME}" >/dev/null 2>&1 || true
    fi
  fi
}
trap cleanup_on_failure EXIT

# Classify nvidia-smi CSV strictly by BOTH model family AND minimum VRAM.
# Prints "G4" or "H100" when matching want (auto|G4|H100); returns 1 otherwise.
classify_gpu_csv() {
  local gpu_csv="$1"
  local want="${2:-${GPU_TYPE}}"
  local gpu_name vram_mib arch=""
  [[ -n "${gpu_csv}" ]] || return 1

  gpu_name="$(printf '%s' "${gpu_csv}" | awk -F',' '{print $1}')"
  vram_mib="$(printf '%s' "${gpu_csv}" | awk -F',' '{gsub(/[^0-9]/, "", $2); print $2}')"
  [[ -n "${vram_mib}" ]] || return 1

  if [[ "${vram_mib}" -ge 90000 ]] && printf '%s' "${gpu_name}" | grep -qiE "RTX PRO 6000|Blackwell"; then
    arch="G4"
  elif [[ "${vram_mib}" -ge 78000 ]] && printf '%s' "${gpu_name}" | grep -qi "H100"; then
    arch="H100"
  else
    return 1
  fi

  if [[ "${want}" == "auto" || "${want}" == "${arch}" ]]; then
    printf '%s\n' "${arch}"
    return 0
  fi
  return 1
}

query_session_gpu_csv() {
  local sess="$1"
  local ctl_sock="/tmp/qwen4-colab-${sess}.ctl"
  if [[ -S "${ctl_sock}" ]] && ssh -S "${ctl_sock}" -O check root@colab >/dev/null 2>&1; then
    ssh -S "${ctl_sock}" -o LogLevel=ERROR root@colab \
      "nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv,noheader" 2>/dev/null | tail -n 1 || true
  else
    colab exec -s "${sess}" <<< 'import subprocess; print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv,noheader"]).decode().strip())' 2>/dev/null | tail -n 1 || true
  fi
}

provision_gpu_with_guard() {
  local existing_sessions
  existing_sessions="$(colab sessions 2>&1 || true)"

  if [[ "${REUSE_SESSION}" == "true" ]]; then
    log_info "=== Step 1/6: Checking existing session '${SESSION_NAME}' (--reuse-session) ==="
    if ! session_exists_in_output "${SESSION_NAME}" "${existing_sessions}"; then
      log_error "Session '${SESSION_NAME}' is not active on Colab."
      return 1
    fi
    local gpu_csv arch
    gpu_csv="$(query_session_gpu_csv "${SESSION_NAME}")"
    if arch="$(classify_gpu_csv "${gpu_csv}" "${GPU_TYPE}")"; then
      ALLOCATED_GPU_ARCH="${arch}"
      log_info "Reusing verified ${ALLOCATED_GPU_ARCH} session '${SESSION_NAME}': ${gpu_csv}"
      colab usage || true
      return 0
    else
      log_error "Existing session '${SESSION_NAME}' does not match target ${GPU_TYPE} (${gpu_csv:-none})."
      return 1
    fi
  fi

  # Refuse to collide with an already-running session of the same name.
  if session_exists_in_output "${SESSION_NAME}" "${existing_sessions}"; then
    log_error "Session '${SESSION_NAME}' already exists. Pass --reuse-session to reuse it, or pick another -s NAME."
    return 1
  fi

  local candidates=()
  if [[ "${GPU_TYPE}" == "auto" ]]; then
    candidates=("G4" "H100")
  else
    candidates=("${GPU_TYPE}")
  fi

  local start_ts max_sec round elapsed gpu_csv arch cand sess_after
  start_ts="$(date +%s)"
  max_sec=$((MAX_WAIT_MIN * 60))
  round=0

  log_info "=== Step 1/6: Provisioning Colab GPU (${candidates[*]}, session=${SESSION_NAME}, profile=${PROFILE}, max wait=${MAX_WAIT_MIN}m) ==="
  while true; do
    round=$((round + 1))
    elapsed=$(( $(date +%s) - start_ts ))
    if [[ "${elapsed}" -ge "${max_sec}" && "${round}" -gt 1 ]]; then
      log_error "Timed out waiting for ${candidates[*]} capacity after ${elapsed}s (${round} rounds)."
      return 1
    fi

    for cand in "${candidates[@]}"; do
      log_info "Cycle #${round} (elapsed $(( $(date +%s) - start_ts ))s): colab new -s ${SESSION_NAME} --gpu ${cand}"
      if colab new -s "${SESSION_NAME}" --gpu "${cand}"; then
        OWNED_ALLOCATION=true
        log_info "Runtime allocated; running hardware & VRAM anti-downgrade nvidia-smi guard..."
        gpu_csv="$(query_session_gpu_csv "${SESSION_NAME}")"
        if arch="$(classify_gpu_csv "${gpu_csv}" "${GPU_TYPE}")"; then
          ALLOCATED_GPU_ARCH="${arch}"
          log_info "VERIFIED ${ALLOCATED_GPU_ARCH} HARDWARE: ${gpu_csv}"
          colab usage || true
          return 0
        else
          log_warn "DOWNGRADE DETECTED (${gpu_csv:-unknown})! Rejecting and stopping session '${SESSION_NAME}'..."
          colab stop -s "${SESSION_NAME}" || true
          sleep 2
          sess_after="$(colab sessions 2>&1 || true)"
          if session_exists_in_output "${SESSION_NAME}" "${sess_after}"; then
            colab stop -s "${SESSION_NAME}" || true
          fi
          OWNED_ALLOCATION=false
        fi
      else
        log_warn "Allocation for ${cand} failed (likely Colab 503 capacity wait). Checking for partial session '${SESSION_NAME}'..."
        sess_after="$(colab sessions 2>&1 || true)"
        if session_exists_in_output "${SESSION_NAME}" "${sess_after}"; then
          colab stop -s "${SESSION_NAME}" >/dev/null 2>&1 || true
        fi
      fi
    done

    if [[ $(( $(date +%s) - start_ts )) -ge "${max_sec}" ]]; then
      log_error "Exhausted ${MAX_WAIT_MIN}m retry budget without securing ${candidates[*]}."
      return 1
    fi
    log_info "Sleeping ${RETRY_SLEEP_SEC}s before next polling cycle..."
    sleep "${RETRY_SLEEP_SEC}"
  done
}

upload_artifacts() {
  log_info "=== Step 2/6: Starting ControlMaster SSH tunnel & syncing artifacts to ${REMOTE_ROOT} ==="
  start_local_tunnel "${SESSION_NAME}" "${LOCAL_PORT}" "${REMOTE_PORT}"
  remote_exec_ssh "${SESSION_NAME}" "mkdir -p ${REMOTE_ROOT}"

  local items=()
  for d in kernels configs patches benchmarks; do
    if [[ -d "${PROJECT_ROOT}/${d}" ]]; then
      items+=("${d}")
    fi
  done
  if [[ -f "${PROJECT_ROOT}/experiments_b/bench_high_batch.py" ]]; then
    items+=("experiments_b/bench_high_batch.py")
  fi

  local ctl_sock="/tmp/qwen4-colab-${SESSION_NAME}.ctl"
  COPYFILE_DISABLE=1 tar -C "${PROJECT_ROOT}" --no-xattrs \
    --exclude='__pycache__' --exclude='*.pyc' \
    --exclude='benchmarks/results' --exclude='benchmarks/experiment_log.json' \
    -czf - "${items[@]}" 2>/dev/null | \
    ssh -S "${ctl_sock}" -o LogLevel=ERROR root@colab "tar -xzf - -C ${REMOTE_ROOT}"
  log_info "Synced to ${REMOTE_ROOT}: ${items[*]}"
}

install_remote_stack() {
  if [[ "${USE_DRIVE_CACHE}" == "true" ]]; then
    log_info "=== Step 3/6: Fast warm-cache restore from Google Drive (${DRIVE_CACHE_DIR}) ==="
    local pull_args=(-s "${SESSION_NAME}" --cache-dir "${DRIVE_CACHE_DIR}" --private-dir "${DRIVE_PRIVATE_DIR}")
    if [[ "${DRIVE_SKIP_WEIGHTS}" == "true" ]]; then
      pull_args+=(--skip-weights)
    fi
    if "${SCRIPT_DIR}/sync_drive_cache.sh" pull "${pull_args[@]}"; then
      # Re-apply latest local custom patches/Triton JSONs on top of restored /opt/sglang.
      remote_exec_ssh "${SESSION_NAME}" "
        TRITON_CFG_DIR='/opt/sglang/python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_9_0'
        mkdir -p \"\${TRITON_CFG_DIR}\"
        cp -f ${REMOTE_ROOT}/configs/E=256,N=512,*.json \"\${TRITON_CFG_DIR}/\" 2>/dev/null || true
        /opt/sglang-venv/bin/python ${REMOTE_ROOT}/configs/patch_sglang_custom.py \
          --sglang-root /opt/sglang --kernels-dir ${REMOTE_ROOT}/kernels --apply
      "
      log_info "Google Drive warm cache restored (skipped full pip/git cold install)."
      return 0
    else
      log_warn "Google Drive warm cache restore failed or missing; falling back to clean install_sglang_env.sh..."
    fi
  fi

  if [[ "${SKIP_INSTALL}" == "true" ]]; then
    log_info "=== Step 3/6: Skipping install (--skip-install) ==="
    return 0
  fi
  log_info "=== Step 3/6: Installing SGLang + PR #58344 + PR #56441 + SM120 kernels via configs/install_sglang_env.sh ==="
  remote_exec_ssh "${SESSION_NAME}" \
    "chmod +x ${REMOTE_ROOT}/configs/install_sglang_env.sh && MAX_JOBS='${MAX_JOBS:-8}' REPO_DIR='${REMOTE_ROOT}' HF_XET_HIGH_PERFORMANCE=1 bash ${REMOTE_ROOT}/configs/install_sglang_env.sh"
}

launch_remote_server() {
  log_info "=== Step 4/6: Launching SGLang server (profile=${PROFILE}, arch=${ALLOCATED_GPU_ARCH}, port=${REMOTE_PORT}) ==="
  log_info "Weights download directly on Colab via HF_XET_HIGH_PERFORMANCE=1 (never to local machine)."

  remote_exec_ssh "${SESSION_NAME}" \
    "REMOTE_ROOT='${REMOTE_ROOT}' PROFILE='${PROFILE}' GPU_ARCH='${ALLOCATED_GPU_ARCH}' REMOTE_PORT='${REMOTE_PORT}' SERVER_LOG='${SERVER_LOG}' SERVER_PID_FILE='${SERVER_PID_FILE}' SGLANG_TORCH_PROFILER_DIR='${SGLANG_TORCH_PROFILER_DIR:-}' SGLANG_ADMIN_API_KEY='${SGLANG_ADMIN_API_KEY:-}' MAX_JOBS='${MAX_JOBS:-8}' /opt/sglang-venv/bin/python - <<'PYEOF'
import json, os, shlex, signal, subprocess, time

remote_root = os.environ['REMOTE_ROOT']
profile_name = os.environ['PROFILE']
gpu_arch = os.environ['GPU_ARCH']
remote_port = os.environ['REMOTE_PORT']
server_log = os.environ['SERVER_LOG']
pid_file = os.environ['SERVER_PID_FILE']

# Stop any prior sglang server cleanly (exclude our own pid/ppid so ssh never dies).
my_pids = {os.getpid(), os.getppid()}
if os.path.exists(pid_file):
    try:
        old_pid = int(open(pid_file).read().strip())
        if old_pid not in my_pids:
            os.kill(old_pid, signal.SIGTERM)
            time.sleep(2)
    except Exception:
        pass
for entry in os.listdir('/proc'):
    if not entry.isdigit():
        continue
    pid = int(entry)
    if pid in my_pids:
        continue
    try:
        cmdline = open(f'/proc/{pid}/cmdline', 'rb').read().decode('utf-8', 'ignore')
        if 'sglang.launch_server' in cmdline and 'REMOTE_ROOT=' not in cmdline:
            os.kill(pid, signal.SIGTERM)
    except Exception:
        pass
time.sleep(1)

cfg = json.load(open(os.path.join(remote_root, 'configs', 'launch_profiles.json')))
profiles = cfg['profiles']
prof = profiles[profile_name]

if 'inherits' in prof:
    base = profiles[prof['inherits']]
    env_map = dict(base.get('env', {}))
    env_map.update(prof.get('override_env', {}))
    flags = list(base.get('flags', []))
    for k, v in prof.get('override_flags', {}).items():
        if k in flags:
            idx = flags.index(k)
            if idx + 1 < len(flags):
                flags[idx + 1] = str(v)
        else:
            flags.extend([k, str(v)])
else:
    env_map = dict(prof.get('env', {}))
    flags = list(prof.get('flags', []))

env_map['HF_XET_HIGH_PERFORMANCE'] = '1'
env_map['MAX_JOBS'] = os.environ.get('MAX_JOBS', '8')
env_map['QWEN4_TURBO_KERNELS_DIR'] = os.path.join(remote_root, 'kernels')
if os.environ.get('SGLANG_TORCH_PROFILER_DIR'):
    os.makedirs(os.environ['SGLANG_TORCH_PROFILER_DIR'], exist_ok=True)
    env_map['SGLANG_TORCH_PROFILER_DIR'] = os.environ['SGLANG_TORCH_PROFILER_DIR']
if os.environ.get('SGLANG_ADMIN_API_KEY') and '--admin-api-key' not in flags:
    flags.extend(['--admin-api-key', os.environ['SGLANG_ADMIN_API_KEY']])
if '--port' in flags:
    flags[flags.index('--port') + 1] = str(remote_port)
else:
    flags.extend(['--port', str(remote_port)])

# Runtime cross-GPU capability dispatch (SM80/SM89/SM90/SM100/SM120):
# Keeps Universal Layer enabled everywhere; isolates SM120-only extras to capability == (12, 0),
# gates NVFP4 on SM >= 10.0, and gates FP8 TC on SM >= 8.9.
import torch
sm = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (12, 0)
vram_gib = (
    torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if torch.cuda.is_available() else 96.0
)

def _set_flag(flag_list, flag_name, value):
    if flag_name in flag_list:
        idx = flag_list.index(flag_name)
        if idx + 1 < len(flag_list):
            flag_list[idx + 1] = str(value)

def _get_flag(flag_list, flag_name):
    if flag_name in flag_list:
        idx = flag_list.index(flag_name)
        if idx + 1 < len(flag_list):
            return flag_list[idx + 1]
    return None

if sm != (12, 0):
    for k in ('SGLANG_SM120_FP8_MOE_ENABLE', 'SGLANG_SM120_FP8_DENSE_ENABLE', 'SGLANG_SM120_HC_FP8_ENABLE'):
        env_map[k] = '0'

if sm < (10, 0):
    if _get_flag(flags, '--kv-cache-dtype') in ('fp4_e2m1', 'fp4_e4m3_block16'):
        _set_flag(flags, '--kv-cache-dtype', 'fp8_e4m3' if sm >= (8, 9) else 'bf16')
    if _get_flag(flags, '--speculative-dflash-lm-head-dtype') == 'nvfp4':
        _set_flag(flags, '--speculative-dflash-lm-head-dtype', 'fp8' if sm >= (8, 9) else 'bf16')
    env_map['SGLANG_DFLASH_NVFP4_HYBRID'] = '0'
    if env_map.get('SGLANG_SM120_DRAFT_LM_HEAD_MODE') in ('nvfp4_tc', 'marlin', 'hybrid'):
        if sm >= (8, 9):
            env_map['SGLANG_SM120_DRAFT_LM_HEAD_MODE'] = 'fp8'
        else:
            env_map.pop('SGLANG_SM120_DRAFT_LM_HEAD_MODE', None)
            env_map['SGLANG_DISABLE_SM120_DRAFT_LM_HEAD_NVFP4'] = '1'

if sm < (8, 9):
    if _get_flag(flags, '--kv-cache-dtype') == 'fp8_e4m3':
        _set_flag(flags, '--kv-cache-dtype', 'bf16')
    if _get_flag(flags, '--qsa-indexer-dtype') == 'fp8_e4m3':
        _set_flag(flags, '--qsa-indexer-dtype', 'bf16')
    if _get_flag(flags, '--speculative-dflash-lm-head-dtype') == 'fp8':
        _set_flag(flags, '--speculative-dflash-lm-head-dtype', 'bf16')
    env_map['SGLANG_R5_FUSED_SWIGLU_FP8_QUANT'] = '0'
    env_map.pop('SGLANG_SM120_DRAFT_LM_HEAD_MODE', None)
    env_map['SGLANG_DISABLE_SM120_DRAFT_LM_HEAD_NVFP4'] = '1'

if vram_gib < 90.0:
    cur_mem = _get_flag(flags, '--mem-fraction-static')
    if cur_mem is not None and float(cur_mem) > 0.80:
        _set_flag(flags, '--mem-fraction-static', '0.80')

kv_dtype = _get_flag(flags, '--kv-cache-dtype')
print(f'Hardware dispatch: SM{sm[0]}{sm[1]} ({vram_gib:.1f} GiB) | sm120_extras={sm == (12, 0)} | kv={kv_dtype}', flush=True)

proc_env = os.environ.copy()
proc_env.update({k: str(v) for k, v in env_map.items()})
proc_env['PATH'] = '/opt/sglang-venv/bin:' + proc_env.get('PATH', '')

cmd = ['/opt/sglang-venv/bin/python', '-m', 'sglang.launch_server'] + flags
print('Launching:', ' '.join(shlex.quote(c) for c in cmd), flush=True)

with open(server_log, 'wb') as log_f:
    p = subprocess.Popen(
        cmd,
        env=proc_env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
with open(pid_file, 'w') as pf:
    pf.write(f'{p.pid}\n')
print(f'SGLang server started in background (PID={p.pid}, log={server_log})', flush=True)
PYEOF"
}

wait_for_api_ready() {
  log_info "=== Step 5/6: Waiting for http://127.0.0.1:${LOCAL_PORT}/v1/models over ControlMaster SSH tunnel ==="
  local ctl_sock="/tmp/qwen4-colab-${SESSION_NAME}.ctl"
  if [[ ! -S "${ctl_sock}" ]] || ! ssh -S "${ctl_sock}" -O check root@colab >/dev/null 2>&1; then
    start_local_tunnel "${SESSION_NAME}" "${LOCAL_PORT}" "${REMOTE_PORT}"
  fi

  local max_wait=1200
  local waited=0
  while [[ "${waited}" -lt "${max_wait}" ]]; do
    local resp
    resp="$(curl -sS --noproxy '*' --max-time 5 "http://127.0.0.1:${LOCAL_PORT}/v1/models" 2>/dev/null || true)"
    if printf '%s' "${resp}" | grep -q '"data"'; then
      log_info "OpenAI API is LIVE at http://127.0.0.1:${LOCAL_PORT}/v1 (ready after ${waited}s)!"
      printf '%s\n' "${resp}" | python3 -m json.tool 2>/dev/null | head -n 25 || true
      return 0
    fi
    if (( waited % 30 == 0 )); then
      if [[ ! -S "${ctl_sock}" ]] || ! ssh -S "${ctl_sock}" -O check root@colab >/dev/null 2>&1; then
        log_warn "ControlMaster SSH socket dropped at ${waited}s; reconnecting tunnel..."
        start_local_tunnel "${SESSION_NAME}" "${LOCAL_PORT}" "${REMOTE_PORT}" || true
      fi
      local alive_state
      alive_state="$(remote_exec_ssh "${SESSION_NAME}" \
        "if test -f '${SERVER_PID_FILE}' && kill -0 \$(cat '${SERVER_PID_FILE}') 2>/dev/null; then echo ALIVE; else echo DEAD; fi" \
        2>/dev/null | tail -n 1 || echo "SSH_ERR")"
      if [[ "${alive_state}" == "DEAD" ]]; then
        log_error "Remote SGLang server process exited prematurely! Last 50 lines of ${SERVER_LOG}:"
        remote_exec_ssh "${SESSION_NAME}" "tail -n 50 ${SERVER_LOG} 2>/dev/null || true" || true
        return 1
      elif [[ "${alive_state}" == "ALIVE" ]]; then
        log_info "Waiting for server startup (${waited}s/${max_wait}s)... tailing ${SERVER_LOG}:"
        remote_exec_ssh "${SESSION_NAME}" "tail -n 4 ${SERVER_LOG} 2>/dev/null || true" || true
      else
        log_warn "Transient SSH check error (${alive_state}) at ${waited}s; keeping wait loop alive..."
      fi
    fi
    sleep 5
    waited=$((waited + 5))
  done

  log_error "Timed out waiting for API at http://127.0.0.1:${LOCAL_PORT}/v1/models after ${max_wait}s."
  remote_exec_ssh "${SESSION_NAME}" "tail -n 50 ${SERVER_LOG} 2>/dev/null || true" || true
  return 1
}

run_smoke_test() {
  if [[ "${SKIP_SMOKE}" == "true" ]]; then
    log_info "=== Step 6/6: Skipping smoke test (--skip-smoke) ==="
    return 0
  fi
  log_info "=== Step 6/6: Running live streaming health & speed smoke test over SSH tunnel ==="
  python3 - "${LOCAL_PORT}" <<'PYEOF'
import json, sys, time, urllib.request

port = sys.argv[1]
base = f"http://127.0.0.1:{port}/v1"
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

with opener.open(f"{base}/models", timeout=15) as r:
    models = json.loads(r.read().decode())
model_id = models["data"][0]["id"]
print(f"Serving model: {model_id}")

def run_once(tag, prompt, max_tokens=256):
    payload = json.dumps({
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }).encode()
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = 0
    completion_tokens = None
    text_parts = []
    with opener.open(req, timeout=180) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if obj.get("usage") and obj["usage"].get("completion_tokens"):
                completion_tokens = obj["usage"]["completion_tokens"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks += 1
                    text_parts.append(piece)
    t_end = time.perf_counter()
    ttft_ms = (t_first - t0) * 1000.0 if t_first else 0.0
    decode_s = max(t_end - (t_first or t0), 1e-6)
    toks = completion_tokens or chunks
    tok_s = toks / decode_s
    print(f"[{tag}] tokens={toks} | TTFT={ttft_ms:.1f} ms | decode={tok_s:.1f} tok/s")
    return toks, tok_s, "".join(text_parts)

# Retry up to 3 times on transient SSH tunnel WebSocket recycles (Colab recycles SSH every ~20m).
last_err = None
for attempt in range(1, 4):
    try:
        run_once("warmup", "Reply with the word READY.", max_tokens=16)
        toks, tok_s, text = run_once(
            "measured",
            f"Prove step by step that the sum of the first n positive odd integers equals n^2, then show the closed form for n=12345. (nonce={int(time.time())})",
            max_tokens=320,
        )
        assert toks >= 32, f"Too few tokens returned: {toks}"
        print("Preview:", text[:160].replace("\n", " "))
        print("SMOKE_TEST_PASSED")
        last_err = None
        break
    except Exception as exc:
        last_err = exc
        if attempt < 3:
            print(f"[retry {attempt}/3] Transient tunnel/smoke error ({exc}); waiting 10s for tunnel reconnect...", flush=True)
            time.sleep(10)
if last_err is not None:
    raise last_err
PYEOF
}

provision_gpu_with_guard
upload_artifacts
install_remote_stack
launch_remote_server
start_kernel_keepalive "${SESSION_NAME}" || true
wait_for_api_ready
# API is confirmed live on the remote GPU; never auto-destroy a healthy server on a flaky local smoke check.
OWNED_ALLOCATION=false
run_smoke_test

log_info "==================================================================="
log_info "1-CLICK DEPLOYMENT COMPLETE!"
log_info "  GPU Allocated   : ${ALLOCATED_GPU_ARCH} (session=${SESSION_NAME})"
log_info "  Active Profile  : ${PROFILE}"
log_info "  OpenAI Base URL : http://127.0.0.1:${LOCAL_PORT}/v1"
log_info "  Check status    : ${SCRIPT_DIR}/status.sh -s ${SESSION_NAME} -p ${LOCAL_PORT}"
log_info "  Stop session    : ${SCRIPT_DIR}/stop.sh -s ${SESSION_NAME}"
log_info "==================================================================="
