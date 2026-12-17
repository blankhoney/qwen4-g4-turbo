#!/usr/bin/env bash
# Reproducible remote setup script for Qwen4-G4-Turbo (SM80-SM120 universal + SM120 extras).
# Installs:
#   1. SGLang main + PR #58344 (Blackwell kernels + QAT FP4 KV) + patches/pr56441_on_pr58344.patch (NVFP4 draft lm_head)
#   2. patches/r3_universal_overlay.patch (Universal SM80-SM120 Round 3 bit-exact wins: BF16 logits buffer,
#      GDN lazy-fold ring + lazy conv commit + CUDA verify conv, QSA FP4 pack3/B4 + bounded graph meta,
#      HC early-gate exact, FP8 W8A8 draft lm_head on sm>=8.9)
#   3. patches/r4_universal_overlay.patch (Universal SM80-SM120 Round 4 bit-exact wins: #58151 QSA top-k v2,
#      #10741 SM-aware skewed GDN CP, W4 grouped QSA FP8 indexer, W5 v2 no-spill inline GDN pre-fold,
#      W6b L2-tiled cuBLAS HC mix + L2-aware auto apply_norm, W3 v3 0-bit-diff CUDA chunked QSA prefill)
#   4. patches/r5_universal_overlay.patch (Universal SM80-SM120 Round 5 KL=0.000000 wins: R5-C1 odd+wide kS GDN
#      verify conv fix + greedy BF16 guard, R5-C2 QSA FP4 Split-K pack4 + W4 tiled MQA, R5-C3 Hybrid NVFP4/FP8/TC
#      draft lm_head, R5-C7a 12x faster SM89+ CUDA fused SwiGLU+FP8 quant hook, R5-C4 opt-in Zero-Sync Graft SAM,
#      and upstream backports #56524, #57301, #57020, #57562)
#   5. Python venv with uv overrides (outlines-core>=0.2.11, pyyaml>=6.0.2), transformers>=5.27.1, ninja
#   6. Pareto-optimal Round 4 + Round 5 Zipfian SM120 Triton MoE configs (triton_3_9_0, M=16..16384)
#   7. Unified custom SM120 CUDA kernel (dynamically gated on cap==(12,0)) & FA4 glue via configs/patch_sglang_custom.py
set -euo pipefail

SGLANG_DIR="${SGLANG_DIR:-/opt/sglang}"
SGLANG_BASE_COMMIT="${SGLANG_BASE_COMMIT:-b882a9c8445cfa6c371bfe5f76b0d54447237e64}"
PR58344_COMMIT="${PR58344_COMMIT:-a0320f15b7c41f9658136af33821f4186b0b255a}"
VENV_DIR="${VENV_DIR:-/opt/sglang-venv}"
REPO_DIR="${REPO_DIR:-/root/qwen4-g4-turbo}"
APPLY_PR56441="${APPLY_PR56441:-1}"
APPLY_R3_OVERLAY="${APPLY_R3_OVERLAY:-1}"
APPLY_R4_OVERLAY="${APPLY_R4_OVERLAY:-1}"
APPLY_R5_OVERLAY="${APPLY_R5_OVERLAY:-1}"
APPLY_CUSTOM_PATCHES="${APPLY_CUSTOM_PATCHES:-1}"

echo "=== [1/6] Hardware & System Snapshot ==="
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader
nvcc --version | tail -n 2
python3 --version
free -h | head -n 2
df -h / | tail -n 1

echo "=== [2/6] Clone SGLang (pinned $SGLANG_BASE_COMMIT) + PR #58344 ($PR58344_COMMIT) + PR #56441 ==="
if [ ! -d "$SGLANG_DIR/.git" ]; then
  git clone --depth 80 https://github.com/sgl-project/sglang.git "$SGLANG_DIR"
fi
cd "$SGLANG_DIR"
git merge --abort 2>/dev/null || true
git reset --hard HEAD 2>/dev/null || true
git fetch origin main --depth 80
git fetch origin pull/58344/head:pr-58344 --depth 80 --force
if git fetch origin "$SGLANG_BASE_COMMIT" --depth 80 2>/dev/null || git rev-parse --verify "${SGLANG_BASE_COMMIT}^{commit}" >/dev/null 2>&1; then
  git checkout -B qwen4-turbo "$SGLANG_BASE_COMMIT"
else
  echo "WARN: pinned commit $SGLANG_BASE_COMMIT unavailable; falling back to origin/main"
  git checkout -B qwen4-turbo origin/main
fi
git config user.email "qwen4-g4-turbo@local"
git config user.name "qwen4-g4-turbo"

PR58344_REF="pr-58344"
if git fetch origin "$PR58344_COMMIT" --depth 80 2>/dev/null || git rev-parse --verify "${PR58344_COMMIT}^{commit}" >/dev/null 2>&1; then
  PR58344_REF="$PR58344_COMMIT"
else
  echo "WARN: pinned PR #58344 commit $PR58344_COMMIT unavailable; falling back to pr-58344 HEAD"
fi

if ! git merge --no-edit "$PR58344_REF"; then
  echo "WARN: merge conflict with main; falling back directly to $PR58344_REF"
  git merge --abort || true
  git checkout -B qwen4-turbo "$PR58344_REF"
fi

if [ "$APPLY_PR56441" = "1" ] && [ -f "$REPO_DIR/patches/pr56441_on_pr58344.patch" ]; then
  if ! grep -q "speculative_dflash_lm_head_dtype" "$SGLANG_DIR/python/sglang/srt/arg_groups/fields/spec.py" 2>/dev/null \
     || [ ! -f "$SGLANG_DIR/python/sglang/srt/speculative/dflash_lm_head_quant.py" ]; then
    echo "Applying patches/pr56441_on_pr58344.patch (DFlash2 NVFP4 draft lm_head + dflash_lm_head_quant.py)..."
    git checkout -- . 2>/dev/null || true
    rm -f "$SGLANG_DIR/python/sglang/srt/speculative/dflash_lm_head_quant.py"
    git apply "$REPO_DIR/patches/pr56441_on_pr58344.patch"
  else
    echo "PR #56441 (incl. dflash_lm_head_quant.py) already present; skipping patch."
  fi
fi

if [ "$APPLY_R3_OVERLAY" = "1" ] && [ -f "$REPO_DIR/patches/r3_universal_overlay.patch" ]; then
  if [ ! -f "$SGLANG_DIR/python/sglang/kernels/ops/elementwise/hc_early_gate_exact.py" ] \
     || [ ! -f "$SGLANG_DIR/python/sglang/kernels/ops/mamba/gdn_verify_conv.py" ]; then
    echo "Applying patches/r3_universal_overlay.patch (Universal SM80-SM120 Round 3 bit-exact overlay)..."
    git apply "$REPO_DIR/patches/r3_universal_overlay.patch"
  else
    echo "Round 3 universal overlay already present; skipping patch."
  fi
fi

if [ "$APPLY_R4_OVERLAY" = "1" ] && [ -f "$REPO_DIR/patches/r4_universal_overlay.patch" ]; then
  if ! grep -q "can_use_sparse_gqa_prefill_chunked" "$SGLANG_DIR/python/sglang/kernels/ops/attention/sparse_gqa_prefill_sm120.py" 2>/dev/null \
     || ! grep -q "_HC_MIX_TILE_SPEC" "$SGLANG_DIR/python/sglang/srt/layers/hyperconnection.py" 2>/dev/null; then
    echo "Applying patches/r4_universal_overlay.patch (Universal SM80-SM120 Round 4 0-bit-diff overlay)..."
    git apply "$REPO_DIR/patches/r4_universal_overlay.patch"
  else
    echo "Round 4 universal overlay already present; skipping patch."
  fi
fi

if [ "$APPLY_R5_OVERLAY" = "1" ] && [ -f "$REPO_DIR/patches/r5_universal_overlay.patch" ]; then
  if [ ! -f "$SGLANG_DIR/python/sglang/srt/speculative/graft_sam_linear_engine.py" ] \
     || ! grep -q "HybridNvfp4DraftLmHeadMethod" "$SGLANG_DIR/python/sglang/srt/speculative/draft_lm_head_nvfp4.py" 2>/dev/null; then
    echo "Applying patches/r5_universal_overlay.patch (Universal SM80-SM120 Round 5 KL=0.000000 overlay)..."
    git apply "$REPO_DIR/patches/r5_universal_overlay.patch"
  else
    echo "Round 5 universal overlay already present; skipping patch."
  fi
fi

echo "SGLang base commit: $(git rev-parse HEAD)"

echo "=== [3/6] Python Environment Setup ==="
SYS_PY=$(which python3)
if command -v uv >/dev/null 2>&1; then
  if [ ! -d "$VENV_DIR" ]; then
    uv venv "$VENV_DIR" --python "$SYS_PY" --system-site-packages
  fi
  source "$VENV_DIR/bin/activate"
  cat > /tmp/uv_overrides.txt <<'EOF'
outlines-core>=0.2.11
pyyaml>=6.0.2
EOF
  SGLANG_BUILD_RUST_EXTS=none uv pip install --index-strategy unsafe-best-match \
    --override /tmp/uv_overrides.txt -e "$SGLANG_DIR/python[all]" \
    --extra-index-url https://download.pytorch.org/whl/cu130
  uv pip install -U "transformers>=5.27.1" tiktoken huggingface_hub ninja
  uv pip install flashinfer-cubin 2>/dev/null || true
else
  if [ ! -d "$VENV_DIR" ]; then
    python3 -m venv "$VENV_DIR" --system-site-packages
  fi
  source "$VENV_DIR/bin/activate"
  SGLANG_BUILD_RUST_EXTS=none pip install -e "$SGLANG_DIR/python[all]" --extra-index-url https://download.pytorch.org/whl/cu130
  pip install -U "transformers>=5.27.1" tiktoken huggingface_hub ninja
fi

echo "=== [4/6] Install Evolved SM120 Triton MoE Configs (M>16) ==="
TRITON_CFG_DIR="$SGLANG_DIR/python/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_9_0"
mkdir -p "$TRITON_CFG_DIR"
for f in \
  'E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8,block_shape=[128, 128].json' \
  'E=256,N=512,device_name=NVIDIA_RTX_PRO_6000_Blackwell_Server_Edition,dtype=fp8_w8a8,block_shape=[128, 128]_down.json'; do
  if [ -f "$REPO_DIR/configs/$f" ]; then
    cp -f "$REPO_DIR/configs/$f" "$TRITON_CFG_DIR/$f"
    echo "Installed $f"
  fi
done

echo "=== [5/6] Apply Custom SM120 CUDA Kernels & FA4 Host-Free Draft Glue ==="
if [ "$APPLY_CUSTOM_PATCHES" = "1" ]; then
  python "$REPO_DIR/configs/patch_sglang_custom.py" \
    --sglang-root "$SGLANG_DIR" \
    --kernels-dir "$REPO_DIR/kernels" \
    --apply
fi

echo "=== [6/6] Verify Critical Imports & Patched Modules ==="
python - <<'PY'
import py_compile, torch, transformers, sglang, tiktoken
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "cap:", torch.cuda.get_device_capability(0))
print("transformers:", transformers.__version__)
print("sglang:", sglang.__file__)
for pkg in ("sgl_kernel", "flashinfer", "deep_gemm", "triton"):
    try:
        m = __import__(pkg)
        print(f"{pkg}:", getattr(m, "__version__", "ok"))
    except Exception as e:
        print(f"{pkg}: MISSING ({e})")
assert tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (5, 26), f"transformers too old: {transformers.__version__}"
import sglang.srt.speculative.dflash_lm_head_quant as _dflash_quant
import sglang.srt.models.dflash as _dflash_model
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
import sglang.kernels.ops.elementwise.hc_early_gate_exact as _hc_early
import sglang.kernels.ops.mamba.gdn_verify_conv as _gdn_conv
from sglang.kernels.ops.attention.sparse_gqa_prefill_sm120 import can_use_sparse_gqa_prefill_chunked
import sglang.srt.layers.hyperconnection as _hc_mod
import sglang.srt.speculative.draft_lm_head_nvfp4 as _draft_nvfp4
import sglang.srt.speculative.graft_sam_linear_engine as _graft_sam
import sys as _sys
_sys.path.insert(0, "$REPO_DIR/kernels")
import fused_silu_mul_quant_fp8 as _r5_c7
assert hasattr(FlashAttentionBackend, "glue_draft_metadata"), "Missing FA4 glue_draft_metadata hook!"
assert callable(can_use_sparse_gqa_prefill_chunked), "Missing Round 4 W3 v3 chunked QSA prefill hook!"
assert hasattr(_hc_mod, "_mix_tile_rows"), "Missing Round 4 W6b L2-tiled HC hook!"
assert hasattr(_draft_nvfp4, "HybridNvfp4DraftLmHeadMethod"), "Missing Round 5 Hybrid draft lm_head hook!"
assert hasattr(_graft_sam, "GraftLinearProposalEngine"), "Missing Round 5 Graft SAM engine!"
assert callable(_r5_c7.fused_silu_mul_quant_fp8), "Missing Round 5 R5-C7a CUDA SwiGLU+FP8 kernel!"
print("dflash_lm_head_quant:", _dflash_quant.__file__)
print("dflash_model:", _dflash_model.__file__)
print("hc_early_gate_exact:", _hc_early.__file__)
print("gdn_verify_conv:", _gdn_conv.__file__)
print("r4_universal_hooks: OK")
print("r5_universal_hooks: OK")
print("fa4_glue_hook: OK")
print("ENV_VERIFY_OK")
PY
