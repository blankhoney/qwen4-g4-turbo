#!/usr/bin/env bash
# Disconnect-proof cloud job runner on Google Colab G4 via remote tmux sessions.
# Runs long jobs inside detached tmux sessions on the Colab VM so local network drops
# or sleep do not kill remote work. Logs & exit codes persist under /root/qwen4-g4-turbo/runs/.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

REMOTE_RUNS_DIR="/root/qwen4-g4-turbo/runs"

usage() {
  cat <<'EOF'
Usage: remote_job.sh <command> [OPTIONS]

Commands:
  start   -s SESSION -n JOB_NAME [--cmd "shell cmd" | --script local.sh]
          Starts a detached tmux job on the Colab VM; logs to
          /root/qwen4-g4-turbo/runs/<JOB_NAME>.log and writes the job exit code to
          /root/qwen4-g4-turbo/runs/<JOB_NAME>.rc upon completion.
  status  -s SESSION [-n JOB_NAME]
          Shows running tmux sessions and job status / exit codes.
  tail    -s SESSION -n JOB_NAME [--lines N]
          Prints the last N lines (default 40) of the remote job log.
  wait    -s SESSION -n JOB_NAME [--poll SEC] [--timeout SEC]
          Waits across local network drops until the tmux job exits,
          auto-reconnecting the ControlMaster SSH tunnel whenever needed.
  kill    -s SESSION -n JOB_NAME
          Terminates the named remote tmux session.
  ensure-tunnel -s SESSION [-p PORT]
          Ensures the auto-reconnecting ControlMaster SSH tunnel is alive.
EOF
}

if [[ $# -lt 1 ]]; then
  usage; exit 2
fi

SUBCMD="$1"; shift
JOB_NAME=""
CMD_STR=""
LOCAL_SCRIPT=""
LINES=40
POLL_SEC=10
TIMEOUT_SEC=7200

while [[ $# -gt 0 ]]; do
  case "$1" in
    -s|--session) SESSION_NAME="$2"; shift 2 ;;
    -n|--name)    JOB_NAME="$2"; shift 2 ;;
    --cmd)        CMD_STR="$2"; shift 2 ;;
    --script)     LOCAL_SCRIPT="$2"; shift 2 ;;
    --lines)      LINES="$2"; shift 2 ;;
    --poll)       POLL_SEC="$2"; shift 2 ;;
    --timeout)    TIMEOUT_SEC="$2"; shift 2 ;;
    -p|--port)    LOCAL_PORT="$2"; shift 2 ;;
    -h|--help)    usage; exit 0 ;;
    *)            log_error "Unknown argument: $1"; usage; exit 2 ;;
  esac
done

ensure_ssh_ready() {
  local ctl_sock="/tmp/qwen4-colab-${SESSION_NAME}.ctl"
  if [[ -S "${ctl_sock}" ]] && ssh -S "${ctl_sock}" -O check root@colab >/dev/null 2>&1; then
    return 0
  fi
  log_warn "ControlMaster socket not healthy for '${SESSION_NAME}'; reconnecting tunnel..."
  start_local_tunnel "${SESSION_NAME}" "${LOCAL_PORT}" "${REMOTE_PORT}"
}

TMUX_SESSION="job_${JOB_NAME}"
TMUX_TARGET="=${TMUX_SESSION}"

case "${SUBCMD}" in
  ensure-tunnel)
    ensure_ssh_ready
    remote_exec_ssh "${SESSION_NAME}" "echo REMOTE_TUNNEL_OK"
    ;;

  start)
    [[ -n "${JOB_NAME}" ]] || { log_error "Missing -n JOB_NAME"; exit 2; }
    [[ -n "${CMD_STR}" || -n "${LOCAL_SCRIPT}" ]] || { log_error "Provide --cmd or --script"; exit 2; }
    ensure_ssh_ready
    remote_exec_ssh "${SESSION_NAME}" "mkdir -p '${REMOTE_RUNS_DIR}'"

    REMOTE_SCRIPT="${REMOTE_RUNS_DIR}/${JOB_NAME}.sh"
    REMOTE_RUNNER="${REMOTE_RUNS_DIR}/${JOB_NAME}.run.sh"
    REMOTE_LOG="${REMOTE_RUNS_DIR}/${JOB_NAME}.log"
    REMOTE_RC="${REMOTE_RUNS_DIR}/${JOB_NAME}.rc"

    if [[ -n "${LOCAL_SCRIPT}" ]]; then
      [[ -f "${LOCAL_SCRIPT}" ]] || { log_error "Script not found: ${LOCAL_SCRIPT}"; exit 2; }
      remote_exec_ssh "${SESSION_NAME}" "cat > '${REMOTE_SCRIPT}' && chmod +x '${REMOTE_SCRIPT}'" < "${LOCAL_SCRIPT}"
    else
      printf '#!/usr/bin/env bash\nset -euo pipefail\n%s\n' "${CMD_STR}" | \
        remote_exec_ssh "${SESSION_NAME}" "cat > '${REMOTE_SCRIPT}' && chmod +x '${REMOTE_SCRIPT}'"
    fi

    # Write a dedicated runner wrapper so the job's real exit code is captured inside tmux
    # (never prematurely expanded by the launching shell).
    cat <<EOF | remote_exec_ssh "${SESSION_NAME}" "cat > '${REMOTE_RUNNER}' && chmod +x '${REMOTE_RUNNER}'"
#!/usr/bin/env bash
set +e
bash '${REMOTE_SCRIPT}' >> '${REMOTE_LOG}' 2>&1
rc=\$?
printf '%s\n' "\${rc}" > '${REMOTE_RC}'
exit "\${rc}"
EOF

    remote_exec_ssh "${SESSION_NAME}" "
      set -euo pipefail
      tmux kill-session -t '${TMUX_TARGET}' 2>/dev/null || true
      rm -f '${REMOTE_RC}'
      : > '${REMOTE_LOG}'
      tmux new-session -d -s '${TMUX_SESSION}' \"bash '${REMOTE_RUNNER}'\"
      echo \"STARTED tmux=${TMUX_SESSION} log=${REMOTE_LOG} rc=${REMOTE_RC}\"
    "
    ;;

  status)
    ensure_ssh_ready
    remote_exec_ssh "${SESSION_NAME}" "
      echo '=== Active tmux sessions ==='
      tmux ls 2>/dev/null || echo '(none)'
      echo '=== Recent job logs & exit codes (${REMOTE_RUNS_DIR}) ==='
      ls -lt '${REMOTE_RUNS_DIR}' 2>/dev/null | head -n 20 || true
      if [[ -n '${JOB_NAME}' ]]; then
        echo '=== Job ${JOB_NAME} ==='
        if tmux has-session -t '${TMUX_TARGET}' 2>/dev/null; then
          echo 'STATE: RUNNING'
        elif [[ -f '${REMOTE_RUNS_DIR}/${JOB_NAME}.rc' ]]; then
          echo \"STATE: FINISHED (rc=\$(cat '${REMOTE_RUNS_DIR}/${JOB_NAME}.rc'))\"
        else
          echo 'STATE: NOT_FOUND'
        fi
      fi
    "
    ;;

  tail)
    [[ -n "${JOB_NAME}" ]] || { log_error "Missing -n JOB_NAME"; exit 2; }
    ensure_ssh_ready
    remote_exec_ssh "${SESSION_NAME}" "tail -n '${LINES}' '${REMOTE_RUNS_DIR}/${JOB_NAME}.log' 2>/dev/null || echo '(no log yet)'"
    ;;

  wait)
    [[ -n "${JOB_NAME}" ]] || { log_error "Missing -n JOB_NAME"; exit 2; }
    T0="$(date +%s)"
    while true; do
      ELAPSED=$(( $(date +%s) - T0 ))
      if [[ "${ELAPSED}" -ge "${TIMEOUT_SEC}" ]]; then
        log_error "Timed out waiting for job '${JOB_NAME}' after ${ELAPSED}s (still running on G4)."
        exit 124
      fi
      if ! ensure_ssh_ready >/dev/null 2>&1; then
        log_warn "Network/SSH hiccup at ${ELAPSED}s; retrying in ${POLL_SEC}s..."
        sleep "${POLL_SEC}"
        continue
      fi
      STATE="$(remote_exec_ssh "${SESSION_NAME}" "
        if [[ -f '${REMOTE_RUNS_DIR}/${JOB_NAME}.rc' ]]; then
          echo \"DONE:\$(cat '${REMOTE_RUNS_DIR}/${JOB_NAME}.rc')\"
        elif tmux has-session -t '${TMUX_TARGET}' 2>/dev/null; then
          echo 'RUNNING'
        else
          echo 'MISSING'
        fi
      " 2>/dev/null | tail -n 1 || echo "SSH_ERR")"

      case "${STATE}" in
        DONE:*)
          RC="${STATE#DONE:}"
          log_info "Job '${JOB_NAME}' finished on G4 with rc=${RC} (elapsed ${ELAPSED}s)."
          remote_exec_ssh "${SESSION_NAME}" "tail -n 25 '${REMOTE_RUNS_DIR}/${JOB_NAME}.log'" || true
          exit "${RC}"
          ;;
        RUNNING)
          if (( ELAPSED % 60 < POLL_SEC )); then
            log_info "Job '${JOB_NAME}' RUNNING on G4 (${ELAPSED}s)..."
          fi
          ;;
        MISSING)
          log_error "Job '${JOB_NAME}' tmux session disappeared without writing .rc file."
          exit 1
          ;;
        *)
          log_warn "Transient SSH check error (${STATE}); will reconnect and retry..."
          ;;
      esac
      sleep "${POLL_SEC}"
    done
    ;;

  kill)
    [[ -n "${JOB_NAME}" ]] || { log_error "Missing -n JOB_NAME"; exit 2; }
    ensure_ssh_ready
    remote_exec_ssh "${SESSION_NAME}" "tmux kill-session -t '${TMUX_TARGET}' 2>/dev/null || true; echo 'KILLED ${TMUX_SESSION}'"
    ;;

  *)
    log_error "Unknown subcommand: ${SUBCMD}"
    usage; exit 2
    ;;
esac
