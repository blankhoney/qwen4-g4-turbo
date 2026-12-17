#!/usr/bin/env bash
# Shared utilities for qwen4-g4-turbo Colab G4 lifecycle scripts.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SESSION_NAME="${COLAB_SESSION:-qwen4-g4}"
LOCAL_PORT="${LOCAL_PORT:-8000}"
REMOTE_PORT="${REMOTE_PORT:-8000}"
RUNTIME_DIR="${PROJECT_ROOT}/.runtime"
mkdir -p "${RUNTIME_DIR}"

export PATH="${HOME}/.local/bin:/opt/homebrew/bin:/usr/local/bin:${PATH}"
export COLAB_CLI_REQUEST_TIMEOUT="${COLAB_CLI_REQUEST_TIMEOUT:-300}"

log_info()  { printf '[%s] [INFO]  %s\n' "$(date '+%H:%M:%S')" "$*"; }
log_warn()  { printf '[%s] [WARN]  %s\n' "$(date '+%H:%M:%S')" "$*" >&2; }
log_error() { printf '[%s] [ERROR] %s\n' "$(date '+%H:%M:%S')" "$*" >&2; }

# Auto-detect macOS manual system HTTP/HTTPS proxy if unset.
configure_proxy_env() {
  if [[ -n "${HTTPS_PROXY:-}" || -n "${https_proxy:-}" ]]; then
    return 0
  fi
  if command -v scutil >/dev/null 2>&1; then
    local proxy_info http_en host port
    proxy_info="$(scutil --proxy 2>/dev/null || true)"
    http_en="$(printf '%s\n' "${proxy_info}" | awk '/HTTPSEnable/ {print $3; exit}')"
    host="$(printf '%s\n' "${proxy_info}" | awk '/HTTPSProxy/ {print $3; exit}')"
    port="$(printf '%s\n' "${proxy_info}" | awk '/HTTPSPort/ {print $3; exit}')"
    if [[ "${http_en}" == "1" && -n "${host}" && -n "${port}" ]]; then
      export HTTPS_PROXY="http://${host}:${port}"
      export HTTP_PROXY="http://${host}:${port}"
    fi
  fi
}

require_cmd() {
  local cmd="$1"
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    log_error "Required command not found: ${cmd}"
    return 1
  fi
}

verify_colab_auth() {
  require_cmd colab
  if ! colab whoami >/dev/null 2>&1; then
    log_error "colab CLI is not authenticated. Run once in a terminal:"
    log_error "  colab whoami   # (or HTTPS_PROXY=<your-proxy> colab whoami)"
    return 1
  fi
}

# Match actual `colab sessions` assignment lines: `[<session>] <endpoint> | ...`
# (never matches `[colab]` informational messages).
session_exists_in_output() {
  local sess="$1"
  local sessions_out="$2"
  printf '%s\n' "${sessions_out}" | awk -v target="[${sess}]" '$1 == target && index($0, " | ") > 0 {found=1} END {exit !found}'
}

# Parse active assignments & usage rate from `colab usage` and `colab sessions`.
# Returns 0 strictly when BOTH show 0 active sessions AND 0.00/hr burn rate.
verify_zero_billing() {
  local sessions_out usage_out rate active
  sessions_out="$(colab sessions 2>&1 || true)"
  usage_out="$(colab usage 2>&1 || true)"

  active="$(printf '%s\n' "${usage_out}" | awk -F': ' '/Active assignments:/ {gsub(/[^0-9]/, "", $2); print $2; exit}')"
  rate="$(printf '%s\n' "${usage_out}" | awk -F': ' '/Usage rate:/ {print $2; exit}')"

  printf '%s\n' "${sessions_out}"
  printf '%s\n' "${usage_out}"

  if [[ "${active}" == "0" ]] && \
     printf '%s\n' "${rate}" | grep -qE '^0(\.0+)?/hr$' && \
     printf '%s\n' "${sessions_out}" | grep -qi "No active sessions"; then
    return 0
  fi
  return 1
}

# Terminate a tracked local helper PID only if its command matches an expected substring.
_kill_tracked_pid() {
  local pid_file="$1"
  local match_substr="$2"
  local label="$3"
  [[ -f "${pid_file}" ]] || return 0
  local pid cmdline
  pid="$(cat "${pid_file}" 2>/dev/null || true)"
  if [[ -n "${pid}" && "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null; then
    cmdline="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
    if [[ -z "${match_substr}" || "${cmdline}" == *"${match_substr}"* ]]; then
      log_info "Stopping ${label} (PID ${pid})..."
      pkill -TERM -P "${pid}" 2>/dev/null || true
      kill -TERM "${pid}" 2>/dev/null || true
      sleep 1
      pkill -KILL -P "${pid}" 2>/dev/null || true
      kill -KILL "${pid}" 2>/dev/null || true
    fi
  fi
  rm -f "${pid_file}"
}

# Stop only the SSH tunnel supervisor & ControlMaster socket for this session.
# Does NOT stop the remote Pro+ keepalive (call stop_kernel_keepalive explicitly on shutdown).
stop_local_tunnel() {
  local sess="${1:-${SESSION_NAME}}"
  local pid_file="${RUNTIME_DIR}/tunnel-${sess}.pid"
  local ctl_sock="/tmp/qwen4-colab-${sess}.ctl"

  _kill_tracked_pid "${pid_file}" "qwen4-colab-${sess}.ctl" "local SSH tunnel supervisor for '${sess}'"

  if [[ -S "${ctl_sock}" ]]; then
    ssh -S "${ctl_sock}" -O exit root@colab >/dev/null 2>&1 || true
    rm -f "${ctl_sock}"
  fi
}

# Cloud-side Colab Pro+ Background Execution keepalive:
# Keeps the Colab Jupyter kernel marked BUSY via a zero-CPU sleep loop (5-min iopub heartbeat)
# so Colab's idle-reaper does not prune the GPU VM when the local machine sleeps.
# Auto-reattaches across transient Jupyter WebSocket drops; pause cleanly via
# `stop_kernel_keepalive` before running `colab drivemount`.
start_kernel_keepalive() {
  local sess="${1:-${SESSION_NAME}}"
  local ka_pid_file="${RUNTIME_DIR}/keepalive-${sess}.pid"
  local ka_log_file="${RUNTIME_DIR}/keepalive-${sess}.log"
  local ka_stop_file="${RUNTIME_DIR}/keepalive-${sess}.stop"
  local colab_bin
  colab_bin="$(command -v colab)"

  if [[ -f "${ka_pid_file}" ]]; then
    local existing_pid existing_cmd
    existing_pid="$(cat "${ka_pid_file}" 2>/dev/null || true)"
    if [[ -n "${existing_pid}" && "${existing_pid}" =~ ^[0-9]+$ ]] && kill -0 "${existing_pid}" 2>/dev/null; then
      existing_cmd="$(ps -p "${existing_pid}" -o args= 2>/dev/null || true)"
      if [[ "${existing_cmd}" == *"${sess}"* ]]; then
        return 0
      fi
    fi
  fi

  rm -f "${ka_stop_file}"
  remote_exec_ssh "${sess}" "rm -f /tmp/.colab_keepalive_stop" >/dev/null 2>&1 || true
  : > "${ka_log_file}"
  # Proxy env vars (HTTP_PROXY/HTTPS_PROXY) are inherited via environment, never passed on argv.
  nohup bash -c '
    set -u
    sess="$1"; colab_bin="$2"; stop_flag="$3"
    export PATH="${HOME}/.local/bin:/opt/homebrew/bin:/usr/local/bin:${PATH}"
    trap "exit 0" TERM INT
    while [[ ! -f "${stop_flag}" ]]; do
      sess_out="$("${colab_bin}" sessions 2>&1)"
      sess_rc=$?
      if [[ "${sess_rc}" -ne 0 ]]; then
        sleep 10
        continue
      fi
      if ! printf "%s\n" "${sess_out}" | awk -v target="[${sess}]" '\''$1 == target && index($0, " | ") > 0 {found=1} END {exit !found}'\''; then
        printf "[%s] Session '\''%s'\'' no longer active on Colab; stopping keepalive.\n" "$(date "+%H:%M:%S")" "${sess}"
        exit 0
      fi
      "${colab_bin}" exec --timeout 0 -s "${sess}" <<'\''PYKA'\'' || true
import os, time
stop_file = "/tmp/.colab_keepalive_stop"
if os.path.exists(stop_file):
    os.remove(stop_file)
print("COLAB_KERNEL_KEEPALIVE_ACTIVE", flush=True)
n = 0
while not os.path.exists(stop_file):
    time.sleep(5)
    n += 5
    if n % 300 == 0:
        print(f"ka {int(time.time())}", flush=True)
print("COLAB_KERNEL_KEEPALIVE_STOPPED", flush=True)
PYKA
      [[ -f "${stop_flag}" ]] && exit 0
      printf "[%s] Keepalive stream disconnected; reattaching in 10s...\n" "$(date "+%H:%M:%S")"
      sleep 10
    done
  ' _ "${sess}" "${colab_bin}" "${ka_stop_file}" >> "${ka_log_file}" 2>&1 < /dev/null &
  printf '%s\n' "$!" > "${ka_pid_file}"
  log_info "Started Colab Pro+ kernel keepalive for '${sess}' (PID $(cat "${ka_pid_file}"))."
}

# Stop keepalive BEFORE closing the ControlMaster SSH socket so the remote stop file can be touched.
stop_kernel_keepalive() {
  local sess="${1:-${SESSION_NAME}}"
  local ka_pid_file="${RUNTIME_DIR}/keepalive-${sess}.pid"
  local ka_stop_file="${RUNTIME_DIR}/keepalive-${sess}.stop"
  local ctl_sock="/tmp/qwen4-colab-${sess}.ctl"
  : > "${ka_stop_file}"
  if [[ -S "${ctl_sock}" ]] && ssh -S "${ctl_sock}" -O check root@colab >/dev/null 2>&1; then
    ssh -S "${ctl_sock}" -o LogLevel=ERROR root@colab "touch /tmp/.colab_keepalive_stop" >/dev/null 2>&1 || true
    sleep 6
  fi
  _kill_tracked_pid "${ka_pid_file}" "${sess}" "Colab Pro+ keepalive helper for '${sess}'"
  rm -f "${ka_stop_file}"
}

# Stop all tunnels & keepalives tracked by this toolkit (never touches unrelated user colab sessions).
stop_all_local_tunnels() {
  local pf sess sock
  for pf in "${RUNTIME_DIR}"/keepalive-*.pid; do
    [[ -f "${pf}" ]] || continue
    sess="$(basename "${pf}")"
    sess="${sess#keepalive-}"
    sess="${sess%.pid}"
    stop_kernel_keepalive "${sess}" >/dev/null 2>&1 || true
  done
  for pf in "${RUNTIME_DIR}"/tunnel-*.pid; do
    [[ -f "${pf}" ]] || continue
    sess="$(basename "${pf}")"
    sess="${sess#tunnel-}"
    sess="${sess%.pid}"
    stop_local_tunnel "${sess}" >/dev/null 2>&1 || true
  done
  for sock in /tmp/qwen4-colab-*.ctl; do
    [[ -S "${sock}" ]] || continue
    ssh -S "${sock}" -O exit root@colab >/dev/null 2>&1 || true
    rm -f "${sock}"
  done
}

# Run a remote shell command via the active ControlMaster socket (avoids Colab's 1-SSH HTTP 429 limit)
# or fall back to direct `colab ssh` if the master tunnel is not open yet.
remote_exec_ssh() {
  local sess="$1"
  shift
  local ctl_sock="/tmp/qwen4-colab-${sess}.ctl"
  if [[ -S "${ctl_sock}" ]] && ssh -S "${ctl_sock}" -O check root@colab >/dev/null 2>&1; then
    ssh -S "${ctl_sock}" -o LogLevel=ERROR root@colab "$@"
  else
    colab ssh -s "${sess}" -- "$@"
  fi
}

start_local_tunnel() {
  local sess="${1:-${SESSION_NAME}}"
  local local_port="${2:-${LOCAL_PORT}}"
  local remote_port="${3:-${REMOTE_PORT}}"
  local pid_file="${RUNTIME_DIR}/tunnel-${sess}.pid"
  local log_file="${RUNTIME_DIR}/tunnel-${sess}.log"
  local ctl_sock="/tmp/qwen4-colab-${sess}.ctl"

  stop_local_tunnel "${sess}"

  local colab_bin
  colab_bin="$(command -v colab)"

  log_info "Starting auto-reconnecting ControlMaster SSH tunnel: 127.0.0.1:${local_port} -> Colab(${sess}):127.0.0.1:${remote_port}"
  : > "${log_file}"

  # Supervised reconnect loop using a single ControlMaster WebSocket.
  # Proxy env vars are inherited via environment rather than passed on argv.
  nohup bash -c '
    set -u
    sess="$1"; lport="$2"; rport="$3"; colab_bin="$4"; ctl_sock="$5"
    export PATH="${HOME}/.local/bin:/opt/homebrew/bin:/usr/local/bin:${PATH}"
    trap "rm -f \"${ctl_sock}\"; exit 0" TERM INT
    attempt=0
    while true; do
      attempt=$((attempt + 1))
      # Guard: never allow `colab ssh --proxy-mode -s SESS` to auto-create a CPU VM
      # if the session was explicitly stopped or pruned; retry on transient API errors.
      sess_out="$("${colab_bin}" sessions 2>&1)"
      sess_rc=$?
      if [[ "${sess_rc}" -ne 0 ]]; then
        printf "[%s] Transient colab sessions error (rc=%d); retrying in 5s...\n" "$(date "+%H:%M:%S")" "${sess_rc}"
        sleep 5
        continue
      fi
      if ! printf "%s\n" "${sess_out}" | awk -v target="[${sess}]" '\''$1 == target && index($0, " | ") > 0 {found=1} END {exit !found}'\''; then
        printf "[%s] Session '\''%s'\'' no longer active on Colab; stopping tunnel supervisor.\n" "$(date "+%H:%M:%S")" "${sess}"
        rm -f "${ctl_sock}"
        exit 0
      fi
      rm -f "${ctl_sock}"
      printf "[%s] Tunnel connect attempt #%d (session=%s, %s->%s, ctl=%s)\n" "$(date "+%H:%M:%S")" "${attempt}" "${sess}" "${lport}" "${rport}" "${ctl_sock}"
      ssh -N -M -S "${ctl_sock}" \
        -L "127.0.0.1:${lport}:127.0.0.1:${rport}" \
        -o ServerAliveInterval=15 \
        -o ServerAliveCountMax=3 \
        -o ExitOnForwardFailure=yes \
        -o StrictHostKeyChecking=no \
        -o UserKnownHostsFile=/dev/null \
        -o LogLevel=ERROR \
        -o "ProxyCommand=${colab_bin} ssh --proxy-mode --force -s ${sess}" \
        root@colab || true
      rm -f "${ctl_sock}"
      printf "[%s] Tunnel exited; reconnecting in 3s...\n" "$(date "+%H:%M:%S")"
      sleep 3
    done
  ' _ "${sess}" "${local_port}" "${remote_port}" "${colab_bin}" "${ctl_sock}" >> "${log_file}" 2>&1 < /dev/null &

  local sup_pid=$!
  printf '%s\n' "${sup_pid}" > "${pid_file}"

  # Wait up to 90s for the ControlMaster socket to become live (fresh G4 VMs need 15-45s
  # to bootstrap sshd + tunnel WebSocket on first connect).
  for _ in $(seq 1 90); do
    if [[ -S "${ctl_sock}" ]] && ssh -S "${ctl_sock}" -O check root@colab >/dev/null 2>&1; then
      log_info "Tunnel ControlMaster READY (PID ${sup_pid}, ctl: ${ctl_sock}, log: ${log_file})."
      return 0
    fi
    if ! kill -0 "${sup_pid}" 2>/dev/null; then
      break
    fi
    sleep 1
  done
  log_error "Failed to establish ControlMaster SSH tunnel for '${sess}' (check ${log_file})."
  stop_local_tunnel "${sess}"
  return 1
}

configure_proxy_env
