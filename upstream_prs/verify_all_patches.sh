#!/usr/bin/env bash
# Dry-run verification for all upstream_prs/ unit tests and patch integrity.
# Never pushes or creates GitHub PRs automatically.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== Verifying Upstream PR Package (${DIR}) ==="
for p in "${DIR}"/pr*/*.patch; do
  echo "  [PATCH] $(basename "$(dirname "$p")")/$(basename "$p") ($(wc -l < "$p") lines)"
done

echo ""
echo "=== Running CPU-Runnable Unit Tests ==="
python3 "${DIR}/pr02_sglang_sm120_rtx_pro_6000_triton_moe_configs/test_sm120_triton_moe_configs.py" -v

echo ""
echo "=== Checking for Forbidden Paths, Raw Env Reads, or Personal Leaks ==="
if grep -rnE "test/srt/|/Users/|@gmail\.com|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|QWEN4_R3_BF16_LOGITS|os\.getenv\(\"SGLANG_" \
  "${DIR}"/pr*; then
  echo "ERROR: Forbidden pattern detected in upstream_prs!" >&2
  exit 1
fi
echo "  [OK] Zero forbidden paths, raw os.getenv, debug markers, or personal leaks."

echo ""
echo "ALL_LOCAL_CHECKS_PASSED (Run 'git apply --check <patch>' inside an sgl-project/sglang checkout to verify against target ref.)"
