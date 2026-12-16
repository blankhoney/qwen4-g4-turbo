#!/usr/bin/env bash
# Tear down local SSH tunnel + Colab GPU runtime with verification.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

STOP_ALL=false

usage() {
  cat <<'EOF'
Usage: stop.sh [OPTIONS]

Stops the local SSH tunnel, Pro+ keepalive, and Colab GPU runtime.
With --all, terminates every active session and any untracked [?] backend
orphans, then confirms 0 active sessions and 0.00/hr billing.
With -s NAME, terminates only that named session (preserving other sessions).

Options:
  -s, --session NAME   Colab session name (default: qwen4-g4 or $COLAB_SESSION)
  -a, --all            Stop ALL active Colab sessions and [?] orphans
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -s|--session) SESSION_NAME="$2"; shift 2 ;;
    -a|--all)     STOP_ALL=true; shift ;;
    -h|--help)    usage; exit 0 ;;
    *)            log_error "Unknown argument: $1"; usage; exit 2 ;;
  esac
done

verify_colab_auth

log_info "=== Step 1/3: Stopping Pro+ keepalive & local SSH tunnel(s) ==="
if [[ "${STOP_ALL}" == "true" ]]; then
  stop_all_local_tunnels
else
  # Pause remote keepalive first while the ControlMaster SSH socket is still open.
  stop_kernel_keepalive "${SESSION_NAME}" >/dev/null 2>&1 || true
  stop_local_tunnel "${SESSION_NAME}"
fi

log_info "=== Step 2/3: Terminating Colab runtime ==="
if [[ "${STOP_ALL}" == "true" ]]; then
  colab stop --all 2>&1 || true
else
  colab stop -s "${SESSION_NAME}" 2>&1 || true
fi

stop_untracked_orphans() {
  local sess_out ep
  sess_out="$(colab sessions 2>&1 || true)"
  while IFS= read -r ep; do
    [[ -n "${ep}" ]] || continue
    log_warn "Terminating untracked backend orphan endpoint: ${ep}"
    colab stop -s "${ep}" 2>&1 || true
  done < <(printf '%s\n' "${sess_out}" | awk '$1 == "[?]" && index($0, " | ") > 0 {print $2}')
}

log_info "=== Step 3/3: Termination & billing verification loop ==="
MAX_CHECKS=6
for i in $(seq 1 "${MAX_CHECKS}"); do
  log_info "Verification pass ${i}/${MAX_CHECKS}..."
  if [[ "${STOP_ALL}" == "true" ]]; then
    if verify_zero_billing; then
      log_info "CONFIRMED ZERO-LEAK: 0 active sessions and 0.00 CU/hr burn rate."
      exit 0
    fi
    log_warn "Active assignment or non-zero burn still detected on pass ${i}; forcing stop --all..."
    stop_all_local_tunnels
    colab stop --all 2>&1 || true
    stop_untracked_orphans
  else
    sess_out="$(colab sessions 2>&1)"
    sess_rc=$?
    usage_out="$(colab usage 2>&1 || true)"
    printf '%s\n' "${sess_out}"
    printf '%s\n' "${usage_out}"

    if [[ "${sess_rc}" -eq 0 ]] && ! session_exists_in_output "${SESSION_NAME}" "${sess_out}"; then
      has_other="$(printf '%s\n' "${sess_out}" | awk -v target="[${SESSION_NAME}]" '$1 ~ /^\[.+\]$/ && $1 != target && index($0, " | ") > 0 {found=1} END {print found+0}')"
      if [[ "${has_other}" == "1" ]]; then
        log_info "CONFIRMED: session '${SESSION_NAME}' terminated cleanly (other active session(s) preserved)."
        exit 0
      elif verify_zero_billing >/dev/null 2>&1; then
        log_info "CONFIRMED ZERO-LEAK: 0 active sessions and 0.00 CU/hr burn rate."
        exit 0
      fi
    fi

    log_warn "Session '${SESSION_NAME}' still active or status check failed on pass ${i}; retrying scoped stop..."
    stop_local_tunnel "${SESSION_NAME}"
    colab stop -s "${SESSION_NAME}" 2>&1 || true
  fi
  sleep 4
done

log_error "==================================================================="
log_error "CRITICAL ALERT: COULD NOT CONFIRM CLEAN TERMINATION!"
log_error "Run 'colab sessions && colab usage' manually!"
log_error "==================================================================="
exit 1
