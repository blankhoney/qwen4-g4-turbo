#!/usr/bin/env bash
# Inspect Colab sessions, CU balance/rate, GPU telemetry, local SSH tunnel, and API health.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

usage() {
  cat <<'EOF'
Usage: status.sh [OPTIONS]

Displays Colab account compute-unit status, active sessions, remote GPU
telemetry, local SSH tunnel status, and OpenAI API /v1/models health.

Options:
  -s, --session NAME   Colab session name (default: qwen4-g4 or $COLAB_SESSION)
  -p, --port PORT      Local forwarded API port (default: 8000 or $LOCAL_PORT)
  -h, --help           Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -s|--session) SESSION_NAME="$2"; shift 2 ;;
    -p|--port)    LOCAL_PORT="$2"; shift 2 ;;
    -h|--help)    usage; exit 0 ;;
    *)            log_error "Unknown argument: $1"; usage; exit 2 ;;
  esac
done

verify_colab_auth

echo "==================== COLAB ACCOUNT & QUOTA ===================="
colab usage 2>&1 || true

echo ""
echo "==================== ACTIVE COLAB SESSIONS ===================="
SESSIONS_OUT="$(colab sessions 2>&1 || true)"
echo "${SESSIONS_OUT}"

echo ""
echo "==================== LOCAL SSH TUNNEL ========================="
PID_FILE="${RUNTIME_DIR}/tunnel-${SESSION_NAME}.pid"
if [[ -f "${PID_FILE}" ]]; then
  TPID="$(cat "${PID_FILE}" 2>/dev/null || true)"
  if [[ -n "${TPID}" && "${TPID}" =~ ^[0-9]+$ ]] && kill -0 "${TPID}" 2>/dev/null; then
    echo "Tunnel supervisor (${SESSION_NAME}): RUNNING (PID ${TPID})"
  else
    echo "Tunnel supervisor (${SESSION_NAME}): STALE PID FILE (${TPID})"
  fi
else
  echo "Tunnel supervisor (${SESSION_NAME}): NOT RUNNING"
fi

if command -v lsof >/dev/null 2>&1; then
  LISTEN="$(lsof -nP -iTCP:"${LOCAL_PORT}" -sTCP:LISTEN 2>/dev/null || true)"
  if [[ -n "${LISTEN}" ]]; then
    echo "Port 127.0.0.1:${LOCAL_PORT}: LISTENING"
    printf '%s\n' "${LISTEN}" | tail -n +2 | head -n 3
  else
    echo "Port 127.0.0.1:${LOCAL_PORT}: NOT LISTENING"
  fi
fi

echo ""
echo "==================== REMOTE GPU TELEMETRY ====================="
if ! session_exists_in_output "${SESSION_NAME}" "${SESSIONS_OUT}"; then
  echo "Session '${SESSION_NAME}' is not currently active on Colab."
else
  CTL_SOCK="/tmp/qwen4-colab-${SESSION_NAME}.ctl"
  if [[ -S "${CTL_SOCK}" ]] && ssh -S "${CTL_SOCK}" -O check root@colab >/dev/null 2>&1; then
    ssh -S "${CTL_SOCK}" -o LogLevel=ERROR root@colab \
      "nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit --format=csv" 2>&1 || \
      echo "Unable to query nvidia-smi via SSH on session '${SESSION_NAME}'."
  else
    colab exec -s "${SESSION_NAME}" <<< 'import subprocess
print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit", "--format=csv"]).decode().strip())' 2>&1 || echo "Unable to query nvidia-smi on session '${SESSION_NAME}'."
  fi
fi

echo ""
echo "==================== OPENAI API HEALTH ========================"
MODELS_JSON="$(curl -sS --noproxy '*' --max-time 5 "http://127.0.0.1:${LOCAL_PORT}/v1/models" 2>&1 || true)"
if printf '%s' "${MODELS_JSON}" | grep -q '"data"'; then
  echo "API endpoint http://127.0.0.1:${LOCAL_PORT}/v1/models: HEALTHY"
  printf '%s\n' "${MODELS_JSON}" | python3 -m json.tool 2>/dev/null | head -n 30 || echo "${MODELS_JSON}"
else
  echo "API endpoint http://127.0.0.1:${LOCAL_PORT}/v1/models: UNREACHABLE (${MODELS_JSON:-no response})"
fi
