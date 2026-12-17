#!/usr/bin/env bash
# Dry-run verification for all upstream_prs/ unit tests, PR titles, author attribution, and hygiene.
# Never pushes or creates GitHub PRs automatically.
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== Verifying Upstream PR Package (${DIR}) ==="
PATCH_COUNT=0
for p in "${DIR}"/pr*/*.patch; do
  PATCH_COUNT=$((PATCH_COUNT + 1))
  echo "  [PATCH] $(basename "$(dirname "$p")")/$(basename "$p") ($(wc -l < "$p") lines)"
  if ! head -n 5 "$p" | grep -q "Blankhoney <52504143+blankhoney@users.noreply.github.com>"; then
    echo "ERROR: Unexpected git author in $p!" >&2
    head -n 5 "$p" >&2
    exit 1
  fi
done
echo "  Total patches checked: ${PATCH_COUNT}"

echo ""
echo "=== Checking PR_DRAFT.md Titles Against SGLang pr-title.yml Format ==="
python3 - "${DIR}" <<'PY'
import re
import sys
from pathlib import Path

# Matches SGLang's [Type] [Optional Hardware] scope: title (single space between tags).
pat = re.compile(
    r"^# `\[(Perf|Fix|Feature|Kernel|Doc|Test|CI|Refactor)\]( \[(NVIDIA|AMD|CPU|TPU|NPU|Intel)\])? [a-zA-Z0-9_/-]+: .+`$"
)
root = Path(sys.argv[1])
count = 0
for draft in sorted(root.glob("pr*/PR_DRAFT.md")):
    first = draft.read_text(encoding="utf-8").splitlines()[0].strip()
    if not pat.match(first):
        raise SystemExit(f"ERROR: Invalid PR title in {draft}: {first!r}")
    print(f"  [TITLE OK] {draft.parent.name}: {first[2:]}")
    count += 1
assert count == 14, f"Expected 14 PR_DRAFT.md files, found {count}"
PY

echo ""
echo "=== Running CPU-Runnable Unit Tests ==="
python3 "${DIR}/pr02_sglang_sm120_rtx_pro_6000_triton_moe_configs/test_sm120_triton_moe_configs.py" -v

echo ""
echo "=== Checking for Forbidden Paths, Raw Env Reads, or Personal Leaks ==="
if grep -rnE "test/srt/|/Users/|@gmail\.com|163\.com|127\.0\.0\.1:7897|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|QWEN4_R3_BF16_LOGITS|os\.getenv\(\"SGLANG_" \
  "${DIR}"/pr* "${DIR}/README.md" "${DIR}/SUBMITTED_PRS.md"; then
  echo "ERROR: Forbidden pattern detected in upstream_prs!" >&2
  exit 1
fi
if grep -rniE "\bclaude\b" "${DIR}"/pr* "${DIR}/README.md" "${DIR}/SUBMITTED_PRS.md"; then
  echo "ERROR: Forbidden reference detected in upstream_prs!" >&2
  exit 1
fi
echo "  [OK] Zero forbidden paths, raw os.getenv, debug markers, or personal leaks."

echo ""
echo "ALL_LOCAL_CHECKS_PASSED (Run 'git apply --check <patch>' inside an sgl-project/sglang checkout to verify against target ref.)"
