# SPDX-License-Identifier: Apache-2.0
"""
Production SGLang wrapper for SM120 W8A16 FP8 Hyper-Connection boundary kernel
(hc_boundary_fp8_sm120.cuh / compile_hc_boundary_fp8.cu, layout=16, M=1..8).

Prepacks HyperConnection (input_mix_weight_down [256,8192], input_mix_weight_up [8192,256])
into block-128 E4M3FN + FP32 scales before CUDA graph capture, keeping norm_w and
block_inject_weight in exact BF16.

Runtime toggle:
  SGLANG_SM120_HC_FP8_ENABLE=1  (0 disables cleanly without reverting)
  SGLANG_SM120_HC_FP8_MAX_M=8   (1..8 where FP8-R16 is 1.15x-1.86x faster than BF16)
"""

from __future__ import annotations

import ctypes as C
import os
import subprocess
import threading
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

_H, _W, _R, _G = 2048, 8192, 256, 128
_PTR = C.c_void_p

_LIB_LOCK = threading.Lock()
_LIB: Optional[C.CDLL] = None
_SCRATCH_BYTES = 0
_PACKED_BY_PTRS: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_SCRATCH_BY_DEV: Dict[int, torch.Tensor] = {}
_LOGGED = False


def _get_lib() -> Tuple[C.CDLL, int]:
    global _LIB, _SCRATCH_BYTES
    if _LIB is not None:
        return _LIB, _SCRATCH_BYTES
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB, _SCRATCH_BYTES
        here = Path(__file__).resolve().parent
        candidates = [
            here / "sm120_hc_fp8",
            here.parent / "optimization/candidates/cand02_sm120_hc_fp8_boundary",
            here,
        ]
        src_dir = None
        for d in candidates:
            if (d / "compile_hc_boundary_fp8.cu").exists():
                src_dir = d
                break
        if src_dir is None:
            raise FileNotFoundError("compile_hc_boundary_fp8.cu not found")
        cu = src_dir / "compile_hc_boundary_fp8.cu"
        cuh = src_dir / "hc_boundary_fp8_sm120.cuh"
        cache_dir = Path(os.environ.get("SGLANG_SM120_HC_FP8_CACHE", "/tmp/sglang_sm120_hc_fp8"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / "libhc_boundary_fp8_sm120.so"
        if not so_path.exists() or so_path.stat().st_mtime < max(cu.stat().st_mtime, cuh.stat().st_mtime):
            subprocess.run(
                [
                    "nvcc", "-O3", "-std=c++17", "-arch=sm_120",
                    "-shared", "-Xcompiler=-fPIC", f"-I{src_dir}",
                    str(cu), "-o", str(so_path),
                ],
                check=True,
            )
        lib = C.CDLL(str(so_path))
        lib.run_hc_boundary_fp8_sm120.argtypes = [_PTR] * 15 + [C.c_float] + [C.c_int] * 4 + [_PTR]
        lib.run_hc_boundary_fp8_sm120.restype = C.c_int
        lib.hc_boundary_fp8_scratch_bytes.argtypes = []
        lib.hc_boundary_fp8_scratch_bytes.restype = C.c_size_t
        _SCRATCH_BYTES = int(lib.hc_boundary_fp8_scratch_bytes())
        _LIB = lib
        return _LIB, _SCRATCH_BYTES


@torch.no_grad()
def _quant_g128(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    f = w.float().reshape(*w.shape[:-1], -1, _G)
    peak = f.abs().amax(-1)
    s = torch.where(peak == 0, 1.0, (peak / 448.0).clamp_min(torch.finfo(torch.float32).tiny))
    q = (f / s[..., None]).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
    return q.reshape(w.shape).contiguous(), s.contiguous()


@torch.no_grad()
def prepare_model_hc_fp8(model: torch.nn.Module) -> int:
    """Prepack all SM120 HyperConnection modules before CUDA graph capture."""
    if os.environ.get("SGLANG_SM120_HC_FP8_ENABLE", "1") != "1":
        return 0
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)):
        return 0
    _, scratch_bytes = _get_lib()
    count = 0
    for mod in model.modules():
        if not getattr(mod, "_sm120_boundary_ok", False):
            continue
        down = getattr(getattr(mod, "input_mix_weight_down", None), "weight", None)
        up = getattr(getattr(mod, "input_mix_weight_up", None), "weight", None)
        if (
            down is None or up is None
            or not down.is_cuda or not up.is_cuda
            or down.dtype != torch.bfloat16 or up.dtype != torch.bfloat16
            or down.shape != (_R, _W) or up.shape != (_W, _R)
        ):
            continue
        key = (down.data_ptr(), up.data_ptr())
        if key in _PACKED_BY_PTRS:
            continue
        dq, ds = _quant_g128(down.data)
        u_reordered = up.data.reshape(4, _H, _R).transpose(0, 1).contiguous()
        uq, us = _quant_g128(u_reordered)
        _PACKED_BY_PTRS[key] = (down.data, up.data, dq, ds, uq, us)
        dev_idx = down.device.index if down.device.index is not None else torch.cuda.current_device()
        if dev_idx not in _SCRATCH_BY_DEV:
            _SCRATCH_BY_DEV[dev_idx] = torch.empty(scratch_bytes, dtype=torch.uint8, device=down.device)
        count += 1
    if count > 0:
        print(f"[SM120-HC-FP8] Prepacked {count} HyperConnection boundary sites (layout=16)", flush=True)
    return count


def try_hc_boundary_fp8_sm120(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    inject: Optional[torch.Tensor],
    eps: float,
    combine: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    x_out: Optional[torch.Tensor] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
    global _LOGGED
    if os.environ.get("SGLANG_SM120_HC_FP8_ENABLE", "1") != "1":
        return None
    rows = int(x.shape[0])
    max_m = min(16, int(os.environ.get("SGLANG_SM120_HC_FP8_MAX_M", "8")))
    if not (1 <= rows <= max_m):
        return None
    entry = _PACKED_BY_PTRS.get((down.data_ptr(), up.data_ptr()))
    if entry is None:
        return None
    _, _, dq, ds, uq, us = entry

    dev = x.device
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    scratch = _SCRATCH_BY_DEV.get(dev_idx)
    if scratch is None:
        return None

    normed = torch.empty_like(x)
    mixed = x.new_empty((rows, _H))
    t = x.new_empty((rows, _R))
    gate = torch.empty((rows, 4), dtype=torch.float32, device=dev) if inject is not None else None
    copy_back = None
    if combine is not None:
        y, gate_in = combine
        if x_out is None:
            x_out = torch.empty_like(x)
        elif x_out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr():
            copy_back, x_out = x_out, torch.empty_like(x)
    else:
        y, gate_in = None, None
        x_out = torch.empty_like(x) if x_out is None else x_out

    lib, _ = _get_lib()
    stream = torch.cuda.current_stream(dev).cuda_stream
    rc = lib.run_hc_boundary_fp8_sm120(
        x.data_ptr(),
        y.data_ptr() if y is not None else None,
        gate_in.data_ptr() if gate_in is not None else None,
        x_out.data_ptr(),
        norm_weight.data_ptr(),
        dq.data_ptr(),
        ds.data_ptr(),
        uq.data_ptr(),
        us.data_ptr(),
        inject.data_ptr() if inject is not None else None,
        normed.data_ptr(),
        t.data_ptr(),
        gate.data_ptr() if gate is not None else None,
        mixed.data_ptr(),
        scratch.data_ptr(),
        float(eps),
        rows,
        1 if combine is not None else 0,
        1 if inject is not None else 0,
        16,
        stream,
    )
    if rc != 0:
        raise RuntimeError(f"run_hc_boundary_fp8_sm120 failed rc={rc} (M={rows})")
    if copy_back is not None:
        x_out = copy_back.copy_(x_out)
    if not _LOGGED:
        _LOGGED = True
        print(f"[SM120-HC-FP8] Active inside forward/graph! max_m={max_m}, layout=16", flush=True)
    return mixed, (x_out if combine is not None else x), normed, gate
