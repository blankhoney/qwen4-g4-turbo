# SPDX-License-Identifier: Apache-2.0
"""
Production SGLang integration wrapper for custom SM120 Block-128x128 FP8 Routed MoE V3
(Qwen4-35B-A3B-FP8: E=256, H=2048, I=512, topk=8, M=1..16).

Replaces the 7-launch Triton FP8 MoE sequence with PDL-chained pre-quantizers +
native SM120 QMMA.16832.F32.E4M3.E4M3 gate_up_act + 256-CTA 16-warp DU4 down_combine_v3
(44 regs/thread, 0 spills, 1,449 GB/s = 99.3% of live GDDR7 STREAM BW, bit-exact vs Triton).

Runtime tuning env vars:
  SGLANG_SM120_FP8_MOE_ENABLE=1        (default: 1; set 0 to disable)
  SGLANG_SM120_FP8_MOE_MAX_M=16        (1..16; M > 16 dispatches to evolved Triton configs)
  SGLANG_SM120_FP8_MOE_FLAGS=3         (-1=no PDL, 0/1/2/3=PDL trigger bits)
  SGLANG_SM120_FP8_MOE_POLICY=2        (0=default, 1=ld.global.cs, 2=ld.global.nc.L1::no_allocate)
  SGLANG_SM120_FP8_MOE_TACTIC=1,752,16 (gateWarps,gateWarpLimit,downWarps)
"""

from __future__ import annotations

import ctypes as C
import os
import subprocess
import threading
from pathlib import Path
from typing import Optional, Tuple

import torch

_HIDDEN_SIZE = 2048
_INTERMEDIATE_SIZE = 512
_NUM_EXPERTS = 256
_TOP_K = 8
_MAX_M_HARD = 16


class _Scale(C.Structure):
    _fields_ = [
        ("data", C.c_void_p),
        ("se", C.c_int64),
        ("sr", C.c_int64),
        ("sk", C.c_int64),
    ]

    @staticmethod
    def of(t: Optional[torch.Tensor]) -> "_Scale":
        if t is None:
            return _Scale(None, 0, 0, 0)
        strides = (0,) * (3 - t.ndim) + tuple(t.stride())
        return _Scale(t.data_ptr(), strides[0], strides[1], strides[2])


class _Args(C.Structure):
    _fields_ = [
        ("x", C.c_void_p),
        ("q", C.c_void_p),
        ("sx", _Scale),
        ("w13", C.c_void_p),
        ("w2", C.c_void_p),
        ("s13", _Scale),
        ("s2", _Scale),
        ("ids", C.c_void_p),
        ("prob", C.c_void_p),
        ("act", C.c_void_p),
        ("out", C.c_void_p),
        ("m", C.c_int),
        ("flags", C.c_int),
    ]


class _ArgsV3(C.Structure):
    _fields_ = [
        ("a", _Args),
        ("act_q", C.c_void_p),
        ("s_act", C.c_void_p),
        ("x_q_tmp", C.c_void_p),
        ("sx_tmp", C.c_void_p),
    ]


class _Tactic(C.Structure):
    _fields_ = [
        ("gate_warps", C.c_int),
        ("limit", C.c_int),
        ("down_warps", C.c_int),
    ]


_LIB_LOCK = threading.Lock()
_LIB: Optional[C.CDLL] = None


def _get_lib() -> C.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        here = Path(__file__).resolve().parent
        cuh_dir = here / "sm120_review"
        if not (cuh_dir / "routed_fp8_block128_v3.cuh").exists():
            cuh_dir = here
        cache_dir = Path(os.environ.get("SGLANG_SM120_FP8_MOE_CACHE", "/tmp/sglang_sm120_fp8_moe"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        cc = torch.cuda.get_device_capability()
        arch_flag = "-arch=sm_120" if cc == (12, 0) else ("-arch=sm_90a" if cc == (9, 0) else f"-arch=sm_{cc[0]}{cc[1]}")
        so_path = cache_dir / f"librouted_fp8_block128_sm{cc[0]}{cc[1]}_v3.so"
        cu_path = cuh_dir / "compile_v3.cu"
        sources = (
            cuh_dir / "routed_fp8_block128_sm120.cuh",
            cuh_dir / "routed_fp8_block128_v3.cuh",
            cu_path,
        )
        if not so_path.exists() or so_path.stat().st_mtime < max(p.stat().st_mtime for p in sources):
            subprocess.run(
                [
                    "nvcc", "-O3", "-std=c++17", arch_flag,
                    "-shared", "-Xcompiler=-fPIC", f"-I{cuh_dir}",
                    str(cu_path), "-o", str(so_path),
                ],
                check=True,
            )
        lib = C.CDLL(str(so_path))
        lib.run_sm120_v3.argtypes = [_ArgsV3, C.c_void_p, _Tactic, C.c_int]
        lib.run_sm120_v3.restype = C.c_int
        _LIB = lib
        return lib


def _parse_tactic(m: int) -> Tuple[int, int, int]:
    override = os.environ.get("SGLANG_SM120_FP8_MOE_TACTIC", "").strip()
    if override:
        parts = [int(x) for x in override.split(",")]
        if len(parts) == 3:
            return parts[0], parts[1], parts[2]
    if m == 1:
        return (1, 256, 8)
    if 5 <= m <= 16:
        return (1, 752, 16)
    return (1, 1504, 8)


def _positive_strides(t: torch.Tensor) -> bool:
    return all(s > 0 for s in t.stride())


def can_use_routed_fp8_block128_sm120(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: Optional[torch.Tensor],
    w2_scale: Optional[torch.Tensor],
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    block_shape: Optional[list[int]],
    a1_q: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
) -> bool:
    if os.environ.get("SGLANG_SM120_FP8_MOE_ENABLE", "1") != "1":
        return False
    if not (
        hidden_states.is_cuda
        and torch.cuda.get_device_capability(hidden_states.device) in ((12, 0), (9, 0))
        and not torch.compiler.is_compiling()
        and block_shape == [128, 128]
        and w1_scale is not None
        and w2_scale is not None
    ):
        return False

    max_m = min(_MAX_M_HARD, int(os.environ.get("SGLANG_SM120_FP8_MOE_MAX_M", "16")))
    if hidden_states.ndim != 2:
        return False
    m = hidden_states.shape[0]
    if not (0 < m <= max_m):
        return False

    fp8 = torch.float8_e4m3fn
    dev = hidden_states.device
    if not (
        w1.device == dev and w2.device == dev
        and w1_scale.device == dev and w2_scale.device == dev
        and topk_weights.device == dev and topk_ids.device == dev
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.shape == (m, _HIDDEN_SIZE)
        and hidden_states.is_contiguous() and hidden_states.data_ptr() % 16 == 0
        and w1.dtype == fp8 and w1.shape == (_NUM_EXPERTS, 2 * _INTERMEDIATE_SIZE, _HIDDEN_SIZE)
        and w1.is_contiguous() and w1.data_ptr() % 16 == 0
        and w2.dtype == fp8 and w2.shape == (_NUM_EXPERTS, _HIDDEN_SIZE, _INTERMEDIATE_SIZE)
        and w2.is_contiguous() and w2.data_ptr() % 16 == 0
        and w1_scale.dtype == torch.float32
        and w1_scale.shape == (_NUM_EXPERTS, 2 * _INTERMEDIATE_SIZE // 128, _HIDDEN_SIZE // 128)
        and _positive_strides(w1_scale) and w1_scale.data_ptr() % 4 == 0
        and w2_scale.dtype == torch.float32
        and w2_scale.shape == (_NUM_EXPERTS, _HIDDEN_SIZE // 128, _INTERMEDIATE_SIZE // 128)
        and _positive_strides(w2_scale) and w2_scale.data_ptr() % 4 == 0
        and topk_ids.dtype == torch.int32 and topk_ids.shape == (m, _TOP_K)
        and topk_ids.is_contiguous() and topk_ids.data_ptr() % 4 == 0
        and topk_weights.dtype == torch.float32 and topk_weights.shape == (m, _TOP_K)
        and topk_weights.is_contiguous() and topk_weights.data_ptr() % 4 == 0
    ):
        return False

    if a1_q is not None or a1_scale is not None:
        if not (
            a1_q is not None and a1_scale is not None
            and a1_q.device == dev and a1_scale.device == dev
            and a1_q.dtype == fp8 and a1_q.ndim == 2
            and a1_q.shape[0] >= m and a1_q.shape[1] == _HIDDEN_SIZE
            and a1_q.is_contiguous() and a1_q.data_ptr() % 16 == 0
            and a1_scale.dtype == torch.float32 and a1_scale.ndim == 2
            and a1_scale.shape[0] >= m and a1_scale.shape[1] == _HIDDEN_SIZE // 128
            and _positive_strides(a1_scale) and a1_scale.data_ptr() % 4 == 0
        ):
            return False

    return True


def routed_fp8_block128_sm120(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    a1_q: Optional[torch.Tensor] = None,
    a1_scale: Optional[torch.Tensor] = None,
    inplace: bool = False,
) -> torch.Tensor:
    lib = _get_lib()
    m = hidden_states.shape[0]
    out = hidden_states if inplace else torch.empty_like(hidden_states)
    na = m * _TOP_K * _INTERMEDIATE_SIZE
    nx = 0 if a1_q is not None else m * _HIDDEN_SIZE
    sizes = (2 * na, na, na // 32, nx, nx // 32)
    scratch = torch.empty(sum(sizes), device=hidden_states.device, dtype=torch.uint8)
    act, aq, sa, xq, sx = scratch.split(sizes)

    flags = int(os.environ.get("SGLANG_SM120_FP8_MOE_FLAGS", "3"))
    policy = int(os.environ.get("SGLANG_SM120_FP8_MOE_POLICY", "2"))
    tactic = _parse_tactic(m)

    args = _Args(
        hidden_states.data_ptr(),
        a1_q.data_ptr() if a1_q is not None else None,
        _Scale.of(a1_scale),
        w1.data_ptr(),
        w2.data_ptr(),
        _Scale.of(w1_scale),
        _Scale.of(w2_scale),
        topk_ids.data_ptr(),
        topk_weights.data_ptr(),
        act.data_ptr(),
        out.data_ptr(),
        m,
        flags,
    )
    args_v3 = _ArgsV3(
        args,
        aq.data_ptr(),
        sa.data_ptr(),
        xq.data_ptr() if nx else None,
        sx.data_ptr() if nx else None,
    )
    stream = torch.cuda.current_stream(hidden_states.device).cuda_stream
    rc = lib.run_sm120_v3(args_v3, stream, _Tactic(*tactic), policy)
    if rc != 0:
        raise RuntimeError(f"routed_fp8_block128_sm120 (v3) CUDA error {rc}")
    return out
