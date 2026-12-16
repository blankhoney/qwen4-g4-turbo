#!/usr/bin/env python3
"""
Clean, idempotent patcher injecting Qwen4-G4-Turbo custom SM120 CUDA kernels into SGLang
with dynamic SM capability gating (#139: SM120-only kernels auto-skip cleanly on
SM80/SM89/SM90/SM100 GPUs so universal Round 3 wins run seamlessly everywhere):
  1. python/sglang/srt/layers/moe/moe_runner/triton.py
     -> Custom SM120 Block-128x128 FP8 Routed MoE V3 (SGLANG_SM120_FP8_MOE_ENABLE=1, cap==(12,0))
  2. python/sglang/srt/layers/quantization/unquant.py
     -> Custom SM120 FP8 W8A16 PDL GEMV for dense BF16 linear layers + ParallelLMHead prep
        (SGLANG_SM120_FP8_DENSE_ENABLE=1, cap==(12,0))
  3. python/sglang/srt/layers/logits_processor.py
     -> Custom SM120 FP8 W8A16 PDL GEMV for target lm_head (SGLANG_SM120_FP8_DENSE_LM_HEAD=1, cap==(12,0))
  4. python/sglang/srt/model_executor/model_runner.py & hc_boundary_sm120.py
     -> Custom SM120 FP8 HC Boundary kernel (SGLANG_SM120_HC_FP8_ENABLE=1, cap==(12,0))
  5. python/sglang/srt/layers/attention/flashattention_backend.py
     -> Universal FA4 host-free draft metadata glue graph (SGLANG_FA4_DRAFT_METADATA_GLUE=1)

Usage:
  python3 configs/patch_sglang_custom.py --sglang-root /opt/sglang --kernels-dir /root/qwen4-g4-turbo/kernels --apply
  python3 configs/patch_sglang_custom.py --sglang-root /opt/sglang --revert
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
import sys

# --- 1. triton.py (Custom SM120 Block-128x128 FP8 Routed MoE V3) ---
MOE_HELPER_START = "# >>> QWEN4_G4_TURBO_CUSTOM_FP8_MOE_START >>>"
MOE_HELPER_END = "# <<< QWEN4_G4_TURBO_CUSTOM_FP8_MOE_END <<<"
MOE_CALL_START = "# >>> QWEN4_G4_TURBO_CALL_FP8_MOE_START >>>"
MOE_CALL_END = "# <<< QWEN4_G4_TURBO_CALL_FP8_MOE_END <<<"

MOE_HELPER_BLOCK = f"""{MOE_HELPER_START}
def _try_routed_fp8_block128_custom(
    dispatch_output: StandardDispatchOutput,
    quant_info: TritonMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> Optional[torch.Tensor]:
    import os
    import sys

    if os.environ.get("SGLANG_SM120_FP8_MOE_ENABLE", "1") != "1":
        return None
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)):
        return None
    hidden_states = dispatch_output.hidden_states
    if not (
        is_cuda()
        and hidden_states.ndim == 2
        and 0 < hidden_states.shape[0] <= 16
        and quant_info.use_fp8_w8a8
        and not quant_info.use_mxfp8
        and not quant_info.use_int8_w8a8
        and not quant_info.use_int8_w8a16
        and not quant_info.use_int4_w4a16
        and not quant_info.per_channel_quant
        and quant_info.block_shape == [128, 128]
        and (quant_info.w2_block_shape is None or quant_info.w2_block_shape == [128, 128])
        and quant_info.b13 is None
        and quant_info.b2 is None
        and not quant_info.fuse_swiglu_interleaved
        and runner_config.activation == "silu"
        and runner_config.is_gated
        and not runner_config.no_combine
        and not runner_config.apply_router_weight_on_input
        and runner_config.routed_scaling_factor in (None, 1.0)
        and runner_config.gemm1_alpha is None
        and runner_config.gemm1_clamp_limit is None
        and runner_config.swiglu_limit is None
        and not _topk_ids_may_be_nonlocal(runner_config)
    ):
        return None

    kdir = os.environ.get("QWEN4_TURBO_KERNELS_DIR", "__KERNELS_DIR__")
    if kdir and kdir not in sys.path:
        sys.path.insert(0, kdir)

    from routed_fp8_block128_sm120 import (
        can_use_routed_fp8_block128_sm120,
        routed_fp8_block128_sm120,
    )
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    if is_batch_invariant_mode_enabled() or not TopKOutputChecker.format_is_standard(
        dispatch_output.topk_output
    ):
        return None

    topk_weights, topk_ids, _ = dispatch_output.topk_output
    pre_quant = dispatch_output.hidden_states_pre_quant
    if pre_quant is not None:
        a1_q, a1_scale = pre_quant
    else:
        a1_q, a1_scale = None, quant_info.a13_scale
        if a1_q is None:
            a1_scale = None

    if not can_use_routed_fp8_block128_sm120(
        hidden_states,
        quant_info.w13_weight,
        quant_info.w2_weight,
        quant_info.w13_scale,
        quant_info.w2_scale,
        topk_weights,
        topk_ids,
        quant_info.block_shape,
        a1_q=a1_q,
        a1_scale=a1_scale,
    ):
        return None

    return routed_fp8_block128_sm120(
        hidden_states,
        quant_info.w13_weight,
        quant_info.w2_weight,
        quant_info.w13_scale,
        quant_info.w2_scale,
        topk_weights,
        topk_ids,
        a1_q=a1_q,
        a1_scale=a1_scale,
        inplace=runner_config.inplace,
    )
{MOE_HELPER_END}
"""

MOE_CALL_ANCHOR = """    sm120_output = _try_routed_bf16_sm120(dispatch_output, quant_info, runner_config)
    if sm120_output is not None:
        return StandardCombineInput(hidden_states=sm120_output)"""

MOE_CALL_REPLACEMENT = f"""{MOE_CALL_ANCHOR}
    {MOE_CALL_START}
    sm120_fp8_output = _try_routed_fp8_block128_custom(dispatch_output, quant_info, runner_config)
    if sm120_fp8_output is not None:
        return StandardCombineInput(hidden_states=sm120_fp8_output)
    {MOE_CALL_END}"""

# --- 2. unquant.py (Custom SM120 FP8 W8A16 PDL GEMV for dense linear + lm_head prep) ---
DENSE_HELPER_START = "# >>> QWEN4_G4_TURBO_FP8_W8A16_HELPER_START >>>"
DENSE_HELPER_END = "# <<< QWEN4_G4_TURBO_FP8_W8A16_HELPER_END <<<"
DENSE_EMB_START = "# >>> QWEN4_G4_TURBO_FP8_W8A16_EMB_START >>>"
DENSE_EMB_END = "# <<< QWEN4_G4_TURBO_FP8_W8A16_EMB_END <<<"
DENSE_PREP_START = "# >>> QWEN4_G4_TURBO_FP8_W8A16_PREP_START >>>"
DENSE_PREP_END = "# <<< QWEN4_G4_TURBO_FP8_W8A16_PREP_END <<<"
DENSE_APPLY_START = "# >>> QWEN4_G4_TURBO_FP8_W8A16_APPLY_START >>>"
DENSE_APPLY_END = "# <<< QWEN4_G4_TURBO_FP8_W8A16_APPLY_END <<<"
DENSE_ADD_START = "# >>> QWEN4_G4_TURBO_FP8_W8A16_ADD_START >>>"
DENSE_ADD_END = "# <<< QWEN4_G4_TURBO_FP8_W8A16_ADD_END <<<"
DENSE_INTO_START = "# >>> QWEN4_G4_TURBO_FP8_W8A16_INTO_START >>>"
DENSE_INTO_END = "# <<< QWEN4_G4_TURBO_FP8_W8A16_INTO_END <<<"
DENSE_DISPATCH_START = "# >>> QWEN4_G4_TURBO_FP8_W8A16_DISPATCH_START >>>"
DENSE_DISPATCH_END = "# <<< QWEN4_G4_TURBO_FP8_W8A16_DISPATCH_END <<<"
GDN_FUSED_START = "# >>> QWEN4_G4_TURBO_FP8_W8A16_GDN_START >>>"
GDN_FUSED_END = "# <<< QWEN4_G4_TURBO_FP8_W8A16_GDN_END <<<"

DENSE_HELPER_BLOCK = f"""{DENSE_HELPER_START}
def _qwen4_turbo_fp8_w8a16_mod():
    import os
    import sys

    if os.environ.get("SGLANG_SM120_FP8_DENSE_ENABLE", "1") != "1":
        return None
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)):
        return None
    kdir = os.environ.get("QWEN4_TURBO_KERNELS_DIR", "__KERNELS_DIR__")
    if kdir and kdir not in sys.path:
        sys.path.insert(0, kdir)
    import sm120_fp8_w8a16_linear as _mod
    return _mod


def _prepare_sm120_fp8_w8a16(layer: torch.nn.Module, *, kind: str = "linear") -> None:
    mod = _qwen4_turbo_fp8_w8a16_mod()
    if mod is not None:
        mod.prepare_sm120_fp8_w8a16_weight(layer, kind=kind)


def _try_sm120_fp8_w8a16(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    addend: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    kind: str = "linear",
) -> Optional[torch.Tensor]:
    if bias is not None or is_batch_invariant_mode_enabled():
        return None
    if getattr(layer, "_sm120_fp8_w8a16", None) is None and kind != "lm_head":
        return None
    mod = _qwen4_turbo_fp8_w8a16_mod()
    if mod is None:
        return None
    return mod.try_sm120_fp8_w8a16_linear(
        layer, x, bias, addend=addend, out=out, kind=kind
    )


def _try_sm120_fp8_w8a16_tensor(
    weight: torch.Tensor,
    x: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    addend: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    if bias is not None or is_batch_invariant_mode_enabled():
        return None
    mod = _qwen4_turbo_fp8_w8a16_mod()
    if mod is None:
        return None
    return mod.try_sm120_fp8_w8a16_tensor(weight, x, bias, addend=addend, out=out)
{DENSE_HELPER_END}
"""

UNQUANT_EMB_ANCHOR = """    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_, layer.weight)"""

UNQUANT_EMB_REPLACEMENT = f"""{UNQUANT_EMB_ANCHOR}

    {DENSE_EMB_START}
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if "LMHead" in type(layer).__name__:
            _prepare_sm120_fp8_w8a16(layer, kind="lm_head")
    {DENSE_EMB_END}"""

UNQUANT_PREP_ANCHOR = """        layer.small_m_fp8_weight = (
            quantize_fp8w_weight(layer.weight.data)
            if _is_gfx95
            and envs.SGLANG_ROCM_MUSE_DENSE_FP8.get()
            and type(layer.weight.data) is torch.Tensor
            and tuple(layer.weight.shape) in _gfx950_fp8w_weight_shapes
            else None
        )"""

UNQUANT_PREP_REPLACEMENT = f"""{UNQUANT_PREP_ANCHOR}
        {DENSE_PREP_START}
        _prepare_sm120_fp8_w8a16(layer, kind="linear")
        {DENSE_PREP_END}"""

UNQUANT_APPLY_ANCHOR = """    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # _skip_aiter_unquant marks deterministic mode; the TLX plan also varies with M."""

UNQUANT_APPLY_REPLACEMENT = f"""    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        {DENSE_APPLY_START}
        _sm120_fp8_out = _try_sm120_fp8_w8a16(layer, x, bias, kind="linear")
        if _sm120_fp8_out is not None:
            return _sm120_fp8_out
        {DENSE_APPLY_END}
        # _skip_aiter_unquant marks deterministic mode; the TLX plan also varies with M."""

UNQUANT_ADD_ANCHOR = """        if _can_accumulate_into_addend(
            weight=layer.weight, x=x, addend=addend, bias=bias
        ):"""

UNQUANT_ADD_REPLACEMENT = f"""        {DENSE_ADD_START}
        _sm120_fp8_out = _try_sm120_fp8_w8a16(
            layer, x, bias, addend=addend, out=addend, kind="linear"
        )
        if _sm120_fp8_out is not None:
            return _sm120_fp8_out
        {DENSE_ADD_END}
        if _can_accumulate_into_addend(
            weight=layer.weight, x=x, addend=addend, bias=bias
        ):"""

UNQUANT_INTO_ANCHOR = """        \"\"\"Run an inference-only BF16 linear into caller-owned storage.\"\"\""""

UNQUANT_INTO_REPLACEMENT = f"""{UNQUANT_INTO_ANCHOR}
        {DENSE_INTO_START}
        _sm120_fp8_out = _try_sm120_fp8_w8a16(
            layer, x, bias, out=output, kind="linear"
        )
        if _sm120_fp8_out is not None:
            return _sm120_fp8_out
        {DENSE_INTO_END}"""

UNQUANT_DISPATCH_ANCHOR = """def _bf16_gemm_dispatch_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    addend: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    output = _bf16_low_m_autotune(x, weight, bias)"""

UNQUANT_DISPATCH_REPLACEMENT = f"""def _bf16_gemm_dispatch_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    addend: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    {DENSE_DISPATCH_START}
    _sm120_fp8_out = _try_sm120_fp8_w8a16_tensor(
        weight, x, bias, addend=addend, out=addend if addend is not None else None
    )
    if _sm120_fp8_out is not None:
        return _sm120_fp8_out
    {DENSE_DISPATCH_END}
    output = _bf16_low_m_autotune(x, weight, bias)"""

GDN_FUSED_ANCHOR = """        qkvz.weight.data = fused[: self._fused_in_proj_qkvz_width]
        ba.weight.data = fused[self._fused_in_proj_qkvz_width :]
        self._fused_in_proj_weight = fused"""

GDN_FUSED_REPLACEMENT = f"""{GDN_FUSED_ANCHOR}
        {GDN_FUSED_START}
        from sglang.srt.layers.quantization.unquant import _qwen4_turbo_fp8_w8a16_mod
        _fp8_mod = _qwen4_turbo_fp8_w8a16_mod()
        if _fp8_mod is not None:
            _fp8_mod.release_sm120_fp8_w8a16_weight(qkvz)
            _fp8_mod.release_sm120_fp8_w8a16_weight(ba)
            _fp8_mod.prepare_sm120_fp8_w8a16_tensor(self._fused_in_proj_weight, kind="linear")
        {GDN_FUSED_END}"""

# --- 3. logits_processor.py (Custom SM120 FP8 W8A16 PDL GEMV for target lm_head) ---
LMHEAD_START = "# >>> QWEN4_G4_TURBO_FP8_W8A16_LMHEAD_START >>>"
LMHEAD_END = "# <<< QWEN4_G4_TURBO_FP8_W8A16_LMHEAD_END <<<"
HC_PREP_START = "# >>> QWEN4_G4_TURBO_HC_FP8_PREP_START >>>"
HC_PREP_END = "# <<< QWEN4_G4_TURBO_HC_FP8_PREP_END <<<"
HC_CALL_START = "# >>> QWEN4_G4_TURBO_HC_FP8_CALL_START >>>"
HC_CALL_END = "# <<< QWEN4_G4_TURBO_HC_FP8_CALL_END <<<"

HC_PREP_ANCHOR = """    def maybe_warmup_bf16_gemms(self):
        \"\"\"Load cuBLASLt's kernel libraries, which CUDA_MODULE_LOADING=EAGER does not
        cover; a first load during a PP prefill can hang in cuLibraryLoadData.\"\"\""""

HC_PREP_REPLACEMENT = f"""{HC_PREP_ANCHOR}
        {HC_PREP_START}
        import os as _os, sys as _sys
        if (
            _os.environ.get("SGLANG_SM120_HC_FP8_ENABLE", "1") == "1"
            and self.device == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.get_device_capability() == (12, 0)
        ):
            _kdir = _os.environ.get("QWEN4_TURBO_KERNELS_DIR", "__KERNELS_DIR__")
            if _kdir and _kdir not in _sys.path:
                _sys.path.insert(0, _kdir)
            from sm120_hc_boundary_fp8 import prepare_model_hc_fp8
            prepare_model_hc_fp8(self.model)
        {HC_PREP_END}"""

HC_CALL_ANCHOR = """    rows = x.shape[0]
    normed = torch.empty_like(x)"""

HC_CALL_REPLACEMENT = f"""    {HC_CALL_START}
    import os as _os, sys as _sys
    if (
        _os.environ.get("SGLANG_SM120_HC_FP8_ENABLE", "1") == "1"
        and x.is_cuda
        and torch.cuda.get_device_capability(x.device) == (12, 0)
    ):
        _kdir = _os.environ.get("QWEN4_TURBO_KERNELS_DIR", "__KERNELS_DIR__")
        if _kdir and _kdir not in _sys.path:
            _sys.path.insert(0, _kdir)
        from sm120_hc_boundary_fp8 import try_hc_boundary_fp8_sm120
        _hc_out = try_hc_boundary_fp8_sm120(
            x, norm_weight, down, up, inject, eps, combine=combine, x_out=x_out
        )
        if _hc_out is not None:
            return _hc_out
    {HC_CALL_END}
    rows = x.shape[0]
    normed = torch.empty_like(x)"""

# --- 5. flashattention_backend.py (Host-free FA4 + DFlashDraftKVRing glue graph) ---
FA4_GLUE_START = "    # >>> QWEN4_G4_TURBO_FA4_DRAFT_GLUE_START >>>"
FA4_GLUE_END = "    # <<< QWEN4_G4_TURBO_FA4_DRAFT_GLUE_END <<<"

FA4_GLUE_ANCHOR = "    def set_draft_kv_ring(self, ring: DFlashDraftKVRing) -> None:"

FA4_GLUE_BLOCK = f"""{FA4_GLUE_START}
    def glue_draft_metadata(self) -> str:
        import os

        if os.environ.get("SGLANG_FA4_DRAFT_METADATA_GLUE", "1") != "1":
            return "disabled by SGLANG_FA4_DRAFT_METADATA_GLUE=0"
        if self._draft_kv_ring is None:
            return "no DFlash draft KV ring attached"
        for bad, why in (
            (self.topk > 1, "topk > 1 draft metadata"),
            (self.use_mla, "MLA attention"),
            (self.use_sliding_window_kv_pool, "sliding window KV pool"),
            (self.is_prefill_aware_swa, "prefill-aware SWA"),
            (self.is_encoder_decoder, "encoder-decoder attention"),
            (self.needs_cpu_seq_lens, "host sequence lengths required"),
            (self.runner_ids.reads_are_translated, "translated page table"),
            (self._kv_shard_pool is not None, "KV shard pool"),
            (self.local_attn_builder is not None, "local attention builder"),
        ):
            if bad:
                return why
        return ""
{FA4_GLUE_END}"""

LMHEAD_ANCHOR = """            else:
                lhs = hidden_states.to(lm_head.weight.dtype)
                if out is not None and out.dtype == lm_head.weight.dtype:
                    logits = torch.matmul(lhs, lm_head.weight.T, out=out)
                else:
                    logits = torch.matmul(lhs, lm_head.weight.T)"""

LMHEAD_REPLACEMENT = f"""            else:
                lhs = hidden_states.to(lm_head.weight.dtype)
                {LMHEAD_START}
                _sm120_out = out if (out is not None and out.dtype == lm_head.weight.dtype) else None
                from sglang.srt.layers.quantization.unquant import _try_sm120_fp8_w8a16
                logits = _try_sm120_fp8_w8a16(
                    lm_head, lhs, embedding_bias, out=_sm120_out, kind="lm_head"
                )
                if logits is None:
                    if _sm120_out is not None:
                        logits = torch.matmul(lhs, lm_head.weight.T, out=_sm120_out)
                    else:
                        logits = torch.matmul(lhs, lm_head.weight.T)
                {LMHEAD_END}"""


def _strip_block(txt: str, start: str, end: str) -> str:
    txt = re.sub(rf"\n*[ \t]*{re.escape(start)}.*?{re.escape(end)}[ \t]*", "", txt, flags=re.DOTALL)
    return txt


def revert_all(sglang_root: Path) -> None:
    triton_p = sglang_root / "python/sglang/srt/layers/moe/moe_runner/triton.py"
    if triton_p.exists():
        txt = triton_p.read_text(encoding="utf-8")
        txt = re.sub(
            rf"{re.escape(MOE_HELPER_START)}.*?{re.escape(MOE_HELPER_END)}\n*",
            "",
            txt,
            flags=re.DOTALL,
        )
        txt = re.sub(
            rf"\n\s*{re.escape(MOE_CALL_START)}.*?{re.escape(MOE_CALL_END)}",
            "",
            txt,
            flags=re.DOTALL,
        )
        triton_p.write_text(txt, encoding="utf-8")
        print(f"Reverted {triton_p}")

    unquant_p = sglang_root / "python/sglang/srt/layers/quantization/unquant.py"
    if unquant_p.exists():
        txt = unquant_p.read_text(encoding="utf-8")
        for s, e in [
            (DENSE_HELPER_START, DENSE_HELPER_END),
            (DENSE_EMB_START, DENSE_EMB_END),
            (DENSE_PREP_START, DENSE_PREP_END),
            (DENSE_APPLY_START, DENSE_APPLY_END),
            (DENSE_ADD_START, DENSE_ADD_END),
            (DENSE_INTO_START, DENSE_INTO_END),
            (DENSE_DISPATCH_START, DENSE_DISPATCH_END),
        ]:
            txt = re.sub(rf"\n*[ \t]*{re.escape(s)}.*?{re.escape(e)}", "", txt, flags=re.DOTALL)
        unquant_p.write_text(txt, encoding="utf-8")
        print(f"Reverted {unquant_p}")

    qwen35_p = sglang_root / "python/sglang/srt/models/qwen3_5.py"
    if qwen35_p.exists():
        txt = qwen35_p.read_text(encoding="utf-8")
        txt = re.sub(
            rf"\n*[ \t]*{re.escape(GDN_FUSED_START)}.*?{re.escape(GDN_FUSED_END)}",
            "",
            txt,
            flags=re.DOTALL,
        )
        qwen35_p.write_text(txt, encoding="utf-8")
        print(f"Reverted {qwen35_p}")

    logits_p = sglang_root / "python/sglang/srt/layers/logits_processor.py"
    if logits_p.exists():
        txt = logits_p.read_text(encoding="utf-8")
        if LMHEAD_START in txt:
            orig_block = """            else:
                lhs = hidden_states.to(lm_head.weight.dtype)
                if out is not None and out.dtype == lm_head.weight.dtype:
                    logits = torch.matmul(lhs, lm_head.weight.T, out=out)
                else:
                    logits = torch.matmul(lhs, lm_head.weight.T)"""
            txt = re.sub(
                rf"            else:\n                lhs = hidden_states\.to\(lm_head\.weight\.dtype\)\n                {re.escape(LMHEAD_START)}.*?{re.escape(LMHEAD_END)}",
                orig_block,
                txt,
                flags=re.DOTALL,
            )
            logits_p.write_text(txt, encoding="utf-8")
        print(f"Reverted {logits_p}")

    mr_p = sglang_root / "python/sglang/srt/model_executor/model_runner.py"
    if mr_p.exists():
        txt = mr_p.read_text(encoding="utf-8")
        txt = re.sub(rf"\n*[ \t]*{re.escape(HC_PREP_START)}.*?{re.escape(HC_PREP_END)}", "", txt, flags=re.DOTALL)
        mr_p.write_text(txt, encoding="utf-8")
        print(f"Reverted {mr_p}")

    hc_p = sglang_root / "python/sglang/kernels/ops/gemm/hc_boundary_sm120.py"
    if hc_p.exists():
        txt = hc_p.read_text(encoding="utf-8")
        txt = re.sub(rf"\n*[ \t]*{re.escape(HC_CALL_START)}.*?{re.escape(HC_CALL_END)}", "", txt, flags=re.DOTALL)
        hc_p.write_text(txt, encoding="utf-8")
        print(f"Reverted {hc_p}")

    fa4_p = sglang_root / "python/sglang/srt/layers/attention/flashattention_backend.py"
    if fa4_p.exists():
        txt = fa4_p.read_text(encoding="utf-8")
        if FA4_GLUE_START in txt:
            txt = re.sub(rf"\n*{re.escape(FA4_GLUE_START)}.*?{re.escape(FA4_GLUE_END)}\n*", "\n\n", txt, flags=re.DOTALL)
            fa4_p.write_text(txt, encoding="utf-8")
        print(f"Reverted {fa4_p}")


def apply_all(sglang_root: Path, kernels_dir: str) -> None:
    revert_all(sglang_root)

    # 1. triton.py
    triton_p = sglang_root / "python/sglang/srt/layers/moe/moe_runner/triton.py"
    txt = triton_p.read_text(encoding="utf-8")
    if MOE_CALL_ANCHOR not in txt:
        raise RuntimeError(f"Missing _try_routed_bf16_sm120 anchor in {triton_p}")
    anchor_fn = '@register_fused_func("none", "triton")'
    if anchor_fn not in txt:
        raise RuntimeError(f"Missing {anchor_fn} in {triton_p}")
    txt = txt.replace(anchor_fn, MOE_HELPER_BLOCK.replace("__KERNELS_DIR__", kernels_dir) + "\n\n" + anchor_fn, 1)
    txt = txt.replace(MOE_CALL_ANCHOR, MOE_CALL_REPLACEMENT, 1)
    triton_p.write_text(txt, encoding="utf-8")
    print(f"Applied custom FP8 MoE V3 hook to {triton_p}")

    # 2. unquant.py
    unquant_p = sglang_root / "python/sglang/srt/layers/quantization/unquant.py"
    txt = unquant_p.read_text(encoding="utf-8")
    emb_cls = "class UnquantizedEmbeddingMethod(QuantizeMethodBase):"
    for name, anc in [
        ("emb_cls", emb_cls),
        ("UNQUANT_EMB_ANCHOR", UNQUANT_EMB_ANCHOR),
        ("UNQUANT_PREP_ANCHOR", UNQUANT_PREP_ANCHOR),
        ("UNQUANT_APPLY_ANCHOR", UNQUANT_APPLY_ANCHOR),
        ("UNQUANT_ADD_ANCHOR", UNQUANT_ADD_ANCHOR),
        ("UNQUANT_INTO_ANCHOR", UNQUANT_INTO_ANCHOR),
        ("UNQUANT_DISPATCH_ANCHOR", UNQUANT_DISPATCH_ANCHOR),
    ]:
        if anc not in txt:
            raise RuntimeError(f"Missing {name} in {unquant_p}")
    txt = txt.replace(emb_cls, DENSE_HELPER_BLOCK.replace("__KERNELS_DIR__", kernels_dir) + "\n\n" + emb_cls, 1)
    txt = txt.replace(UNQUANT_EMB_ANCHOR, UNQUANT_EMB_REPLACEMENT, 1)
    txt = txt.replace(UNQUANT_PREP_ANCHOR, UNQUANT_PREP_REPLACEMENT, 1)
    txt = txt.replace(UNQUANT_APPLY_ANCHOR, UNQUANT_APPLY_REPLACEMENT, 1)
    txt = txt.replace(UNQUANT_ADD_ANCHOR, UNQUANT_ADD_REPLACEMENT, 1)
    txt = txt.replace(UNQUANT_INTO_ANCHOR, UNQUANT_INTO_REPLACEMENT, 1)
    txt = txt.replace(UNQUANT_DISPATCH_ANCHOR, UNQUANT_DISPATCH_REPLACEMENT, 1)
    unquant_p.write_text(txt, encoding="utf-8")
    print(f"Applied custom FP8 W8A16 dense linear hooks to {unquant_p}")

    # 2b. qwen3_5.py (GDN _fused_in_proj_weight 12352x2048)
    qwen35_p = sglang_root / "python/sglang/srt/models/qwen3_5.py"
    txt = qwen35_p.read_text(encoding="utf-8")
    if GDN_FUSED_ANCHOR not in txt:
        raise RuntimeError(f"Missing GDN_FUSED_ANCHOR in {qwen35_p}")
    txt = txt.replace(GDN_FUSED_ANCHOR, GDN_FUSED_REPLACEMENT, 1)
    qwen35_p.write_text(txt, encoding="utf-8")
    print(f"Applied custom FP8 W8A16 GDN fused in_proj hook to {qwen35_p}")

    # 3. logits_processor.py
    logits_p = sglang_root / "python/sglang/srt/layers/logits_processor.py"
    txt = logits_p.read_text(encoding="utf-8")
    if LMHEAD_ANCHOR not in txt:
        raise RuntimeError(f"Missing LMHEAD_ANCHOR in {logits_p}")
    txt = txt.replace(LMHEAD_ANCHOR, LMHEAD_REPLACEMENT, 1)
    logits_p.write_text(txt, encoding="utf-8")
    print(f"Applied custom FP8 W8A16 lm_head hook to {logits_p}")

    # 4. model_runner.py & hc_boundary_sm120.py (optional Cand 2 SM120 HC FP8)
    mr_p = sglang_root / "python/sglang/srt/model_executor/model_runner.py"
    txt = mr_p.read_text(encoding="utf-8")
    if HC_PREP_ANCHOR not in txt:
        raise RuntimeError(f"Missing HC_PREP_ANCHOR in {mr_p}")
    txt = txt.replace(HC_PREP_ANCHOR, HC_PREP_REPLACEMENT.replace("__KERNELS_DIR__", kernels_dir), 1)
    mr_p.write_text(txt, encoding="utf-8")
    print(f"Applied SM120 HC FP8 prepack hook to {mr_p}")

    hc_p = sglang_root / "python/sglang/kernels/ops/gemm/hc_boundary_sm120.py"
    txt = hc_p.read_text(encoding="utf-8")
    if HC_CALL_ANCHOR not in txt:
        raise RuntimeError(f"Missing HC_CALL_ANCHOR in {hc_p}")
    txt = txt.replace(HC_CALL_ANCHOR, HC_CALL_REPLACEMENT.replace("__KERNELS_DIR__", kernels_dir), 1)
    hc_p.write_text(txt, encoding="utf-8")
    print(f"Applied SM120 HC FP8 dispatch hook to {hc_p}")

    # 5. flashattention_backend.py (Host-free FA4 draft metadata glue graph)
    fa4_p = sglang_root / "python/sglang/srt/layers/attention/flashattention_backend.py"
    txt = fa4_p.read_text(encoding="utf-8")
    if FA4_GLUE_ANCHOR not in txt:
        raise RuntimeError(f"Missing FA4_GLUE_ANCHOR in {fa4_p}")
    txt = txt.replace(FA4_GLUE_ANCHOR, FA4_GLUE_BLOCK + "\n\n" + FA4_GLUE_ANCHOR, 1)
    fa4_p.write_text(txt, encoding="utf-8")
    print(f"Applied FA4 host-free draft glue hook to {fa4_p}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sglang-root", type=Path, default=Path("/opt/sglang"))
    ap.add_argument("--kernels-dir", default="/root/qwen4-g4-turbo/kernels")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()

    if args.revert:
        revert_all(args.sglang_root)
        return 0
    if args.apply:
        apply_all(args.sglang_root, args.kernels_dir)
        return 0
    print("Pass --apply or --revert", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
