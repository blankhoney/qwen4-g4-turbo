# SPDX-License-Identifier: Apache-2.0
"""
Production SGLang integration wrapper for custom SM120 FP8 W8A16 PDL GEMV
(group-128 FP8 E4M3 weights x BF16 activations, FP32 accumulate -> BF16 output).

Targets all BF16 dense linear projections left unquantized in Qwen4-35B-A3B-FP8
(GDN linear_attn 2.02 GB, QSA self_attn 0.63 GB, shared_expert 0.26 GB,
lm_head 1.02 GB, and 5-layer RadixArk DFlash2 draft model 1.25 GB = 5.18 GB/step)
at M = 1..16 decode/verify shapes, cutting GDDR7 weight reads 2.0x (~1,450-1,534 GB/s)
with zero activation quantization noise and strictly >= FP8 target weight precision.

Runtime switches (zero-code ablation):
  SGLANG_SM120_FP8_DENSE_ENABLE=1      (master switch; 0 disables completely)
  SGLANG_SM120_FP8_DENSE_LINEAR=1      (enable UnquantizedLinearMethod dense layers)
  SGLANG_SM120_FP8_DENSE_LM_HEAD=1     (enable ParallelLMHead)
  SGLANG_SM120_FP8_DENSE_MIN_N=256     (skip tiny latency-bound projections)
  SGLANG_SM120_FP8_DENSE_MAX_M=16      (1..16)
  SGLANG_SM120_FP8_DENSE_FLAGS=1       (bit 0: PDL enabled)
  SGLANG_SM120_FP8_DENSE_POLICY=1      (0=default, 1=ld.global.cs, 2=L1::no_allocate)
  SGLANG_SM120_FP8_DENSE_EXCLUDE=""    (optional comma-separated NxK pairs to skip, e.g. "8192x2048")
"""

from __future__ import annotations

import ctypes as C
import os
import subprocess
import threading
from pathlib import Path
from typing import Optional, Set, Tuple

import torch

_SUPPORTED_K = frozenset((256, 512, 1024, 2048, 4096, 6144, 8192))
_MAX_M_HARD = 16
_GROUP_SIZE = 128

_LIB_LOCK = threading.Lock()
_LIB: Optional[C.CDLL] = None
_LOGGED_READY = False
_PREPARED_COUNT = 0
_PREPARED_BYTES = 0
_TENSOR_CACHE: dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_lib() -> C.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        here = Path(__file__).resolve().parent
        src_dir = here / "sm120_sprint2"
        if not (src_dir / "sm120_pdl_fp8_w8a16_gemv.cuh").exists():
            src_dir = here
        cuh = src_dir / "sm120_pdl_fp8_w8a16_gemv.cuh"
        cu = src_dir / "compile_fp8_gemv.cu"
        cache_dir = Path(
            os.environ.get("SGLANG_SM120_FP8_DENSE_CACHE", "/tmp/sglang_sm120_fp8_w8a16")
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        cc = torch.cuda.get_device_capability()
        arch_flag = "-arch=sm_120" if cc == (12, 0) else f"-arch=sm_{cc[0]}{cc[1]}"
        so_path = cache_dir / f"libsm120_fp8_w8a16_gemv_sm{cc[0]}{cc[1]}.so"

        if not so_path.exists() or so_path.stat().st_mtime < max(
            cuh.stat().st_mtime, cu.stat().st_mtime
        ):
            cmd = [
                "nvcc",
                "-O3",
                "-std=c++17",
                arch_flag,
                "-shared",
                "-Xcompiler=-fPIC",
                f"-I{src_dir}",
                str(cu),
                "-o",
                str(so_path),
            ]
            subprocess.run(cmd, check=True)

        lib = C.CDLL(str(so_path))
        lib.run_sm120_fp8_w8a16_gemv.argtypes = [
            C.c_void_p,  # x
            C.c_void_p,  # w
            C.c_void_p,  # s
            C.c_void_p,  # addend
            C.c_void_p,  # out
            C.c_int64,   # x_stride
            C.c_int64,   # addend_stride
            C.c_int64,   # out_stride
            C.c_int,     # M
            C.c_int,     # N
            C.c_int,     # K
            C.c_int,     # flags
            C.c_int,     # policy
            C.c_void_p,  # stream
        ]
        lib.run_sm120_fp8_w8a16_gemv.restype = C.c_int
        _LIB = lib
        return lib


def _excluded_shapes() -> Set[Tuple[int, int]]:
    raw = os.environ.get("SGLANG_SM120_FP8_DENSE_EXCLUDE", "").strip()
    if not raw:
        return set()
    out: Set[Tuple[int, int]] = set()
    for tok in raw.split(","):
        tok = tok.strip().lower()
        if "x" in tok:
            n_s, k_s = tok.split("x", 1)
            out.add((int(n_s), int(k_s)))
    return out


def _is_enabled(kind: str) -> bool:
    if os.environ.get("SGLANG_SM120_FP8_DENSE_ENABLE", "1") != "1":
        return False
    if kind == "lm_head":
        return os.environ.get("SGLANG_SM120_FP8_DENSE_LM_HEAD", "1") == "1"
    return os.environ.get("SGLANG_SM120_FP8_DENSE_LINEAR", "1") == "1"


@torch.no_grad()
def quantize_bf16_to_fp8_g128(
    weight: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Deterministic group-128 E4M3FN quantization with FP32 scales [N, K//128]."""
    n, k = weight.shape
    ng = k // _GROUP_SIZE
    # Process in row chunks for huge lm_head so peak transient FP32 RAM stays < 128 MB.
    w_fp8 = torch.empty((n, k), dtype=torch.float8_e4m3fn, device=weight.device)
    s_fp32 = torch.empty((n, ng), dtype=torch.float32, device=weight.device)
    chunk = 16384 if n > 16384 else n
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        blk = weight[start:end].to(torch.float32).view(end - start, ng, _GROUP_SIZE)
        amax = blk.abs().amax(dim=-1).clamp_(min=1e-12)
        scale = amax / 448.0
        q = (blk / scale.unsqueeze(-1)).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_fp8[start:end].copy_(q.view(end - start, k))
        s_fp32[start:end].copy_(scale)
    return w_fp8.contiguous(), s_fp32.contiguous()


def prepare_sm120_fp8_w8a16_weight(
    layer: torch.nn.Module,
    *,
    kind: str = "linear",
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Attach (w_fp8, s_fp32) shadow tensors to eligible BF16 dense/lm_head layers."""
    global _PREPARED_COUNT, _PREPARED_BYTES
    if not _is_enabled(kind):
        return None
    w = getattr(layer, "weight", None)
    if w is None or not isinstance(w, torch.Tensor):
        return None
    w_data = w.data
    if not (
        w_data.is_cuda
        and torch.cuda.get_device_capability(w_data.device) == (12, 0)
        and w_data.ndim == 2
        and w_data.dtype == torch.bfloat16
    ):
        return None
    n, k = int(w_data.shape[0]), int(w_data.shape[1])
    min_n = int(os.environ.get("SGLANG_SM120_FP8_DENSE_MIN_N", "256"))
    if k not in _SUPPORTED_K or n < min_n:
        return None
    if (n, k) in _excluded_shapes():
        return None
    # Compile & load .so once outside CUDA graph capture
    _get_lib()
    pair = quantize_bf16_to_fp8_g128(w_data)
    layer._sm120_fp8_w8a16 = pair
    _PREPARED_COUNT += 1
    _PREPARED_BYTES += pair[0].numel() + pair[1].numel() * 4
    return pair


def release_sm120_fp8_w8a16_weight(layer: torch.nn.Module) -> None:
    """Free shadow FP8 tensors when a sub-layer weight is superseded by a fused tensor."""
    global _PREPARED_COUNT, _PREPARED_BYTES
    pair = getattr(layer, "_sm120_fp8_w8a16", None)
    if pair is not None:
        _PREPARED_COUNT = max(0, _PREPARED_COUNT - 1)
        _PREPARED_BYTES = max(0, _PREPARED_BYTES - (pair[0].numel() + pair[1].numel() * 4))
        delattr(layer, "_sm120_fp8_w8a16")


def prepare_sm120_fp8_w8a16_tensor(
    weight: torch.Tensor,
    *,
    kind: str = "linear",
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Register a standalone BF16 weight tensor (e.g. GDN _fused_in_proj_weight) for FP8 W8A16."""
    global _PREPARED_COUNT, _PREPARED_BYTES
    if not _is_enabled(kind):
        return None
    if not (
        isinstance(weight, torch.Tensor)
        and weight.is_cuda
        and torch.cuda.get_device_capability(weight.device) == (12, 0)
        and weight.ndim == 2
        and weight.dtype == torch.bfloat16
    ):
        return None
    n, k = int(weight.shape[0]), int(weight.shape[1])
    min_n = int(os.environ.get("SGLANG_SM120_FP8_DENSE_MIN_N", "256"))
    if k not in _SUPPORTED_K or n < min_n:
        return None
    if (n, k) in _excluded_shapes():
        return None
    _get_lib()
    pair = quantize_bf16_to_fp8_g128(weight)
    _TENSOR_CACHE[weight.data_ptr()] = (weight, pair[0], pair[1])
    _PREPARED_COUNT += 1
    _PREPARED_BYTES += pair[0].numel() + pair[1].numel() * 4
    return pair


def try_sm120_fp8_w8a16_tensor(
    weight: torch.Tensor,
    x: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    addend: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    kind: str = "linear",
) -> Optional[torch.Tensor]:
    """Dispatch M=1..16 standalone BF16 weight tensor via SM120 FP8 W8A16 PDL GEMV."""
    if bias is not None or not _is_enabled(kind) or torch.compiler.is_compiling():
        return None
    entry = _TENSOR_CACHE.get(weight.data_ptr())
    if entry is None or entry[0] is not weight:
        return None
    return _dispatch_pair(entry[1], entry[2], x, addend=addend, out=out)


def _dispatch_pair(
    w_fp8: torch.Tensor,
    s_fp32: torch.Tensor,
    x: torch.Tensor,
    *,
    addend: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    global _LOGGED_READY
    if not (x.is_cuda and x.dtype == torch.bfloat16 and x.device == w_fp8.device):
        return None

    n, k = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    if x.shape[-1] != k:
        return None

    orig_shape = x.shape
    x2d = x if x.ndim == 2 else x.reshape(-1, k)
    m = int(x2d.shape[0])
    max_m = min(_MAX_M_HARD, int(os.environ.get("SGLANG_SM120_FP8_DENSE_MAX_M", "16")))
    if not (1 <= m <= max_m):
        return None

    if x2d.stride(1) != 1 or x2d.stride(0) % 16 != 0 or x2d.data_ptr() % 16 != 0:
        x2d = x2d.contiguous()
        if x2d.stride(0) % 16 != 0 or x2d.data_ptr() % 16 != 0:
            return None

    add_ptr = 0
    add_stride = 0
    if addend is not None:
        add2d = addend if addend.ndim == 2 else addend.reshape(-1, n)
        if not (
            add2d.is_cuda
            and add2d.dtype == torch.bfloat16
            and add2d.shape == (m, n)
            and add2d.stride(1) == 1
        ):
            return None
        add_ptr = add2d.data_ptr()
        add_stride = int(add2d.stride(0))

    if out is not None:
        out2d = out if out.ndim == 2 else out.reshape(-1, n)
        if not (
            out2d.is_cuda
            and out2d.dtype == torch.bfloat16
            and out2d.shape == (m, n)
            and out2d.stride(1) == 1
            and (m == 1 or out2d.stride(0) >= n)
        ):
            return None
        if addend is not None and out2d.data_ptr() == add_ptr and add_stride != out2d.stride(0):
            return None
        result = out
    else:
        out2d = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
        result = out2d if x.ndim == 2 else out2d.view(*orig_shape[:-1], n)

    lib = _get_lib()
    flags = int(os.environ.get("SGLANG_SM120_FP8_DENSE_FLAGS", "1"))
    policy = int(os.environ.get("SGLANG_SM120_FP8_DENSE_POLICY", "1"))
    stream = torch.cuda.current_stream(x.device).cuda_stream

    rc = lib.run_sm120_fp8_w8a16_gemv(
        x2d.data_ptr(),
        w_fp8.data_ptr(),
        s_fp32.data_ptr(),
        add_ptr if add_ptr else None,
        out2d.data_ptr(),
        int(x2d.stride(0)),
        add_stride,
        int(out2d.stride(0)),
        m,
        n,
        k,
        flags,
        policy,
        stream,
    )
    if rc != 0:
        raise RuntimeError(
            f"run_sm120_fp8_w8a16_gemv failed rc={rc} (M={m}, N={n}, K={k}, flags={flags}, policy={policy})"
        )
    if not _LOGGED_READY:
        _LOGGED_READY = True
        print(
            f"[SM120-FP8-W8A16] Active! prepared_layers={_PREPARED_COUNT}, "
            f"shadow_vram={_PREPARED_BYTES / 1e9:.3f} GB, flags={flags}, policy={policy}, max_m={max_m}",
            flush=True,
        )
    return result


def try_sm120_fp8_w8a16_linear(
    layer: torch.nn.Module,
    x: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    *,
    addend: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    kind: str = "linear",
) -> Optional[torch.Tensor]:
    """Dispatch M=1..16 BF16 linear/lm_head via custom SM120 FP8 W8A16 PDL GEMV."""
    global _LOGGED_READY
    if bias is not None or not _is_enabled(kind):
        return None
    if torch.compiler.is_compiling():
        return None

    pair = getattr(layer, "_sm120_fp8_w8a16", None)
    if pair is None:
        if kind == "lm_head" and not torch.cuda.is_current_stream_capturing():
            pair = prepare_sm120_fp8_w8a16_weight(layer, kind="lm_head")
        if pair is None:
            return None

    w_fp8, s_fp32 = pair
    return _dispatch_pair(w_fp8, s_fp32, x, addend=addend, out=out)
