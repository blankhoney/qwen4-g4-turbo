# SPDX-License-Identifier: Apache-2.0
"""Opt-in R5-C7 CUDA SwiGLU + block FP8. Warm each device/mode before capture."""

from __future__ import annotations

import ctypes as C
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading

import torch

ENV = "SGLANG_R5_FUSED_SWIGLU_FP8_"
_SOURCE = Path(__file__).resolve().with_suffix(".cu")
_INT_MAX = (1 << 31) - 1
_LOCK = threading.Lock()
_LIBS = {}
_WARM = set()


def _arch(cc):
    if cc < (8, 9):
        raise ValueError("E4M3x2 requires CUDA SM89 or newer")
    return "sm_90a" if cc == (9, 0) else f"sm_{cc[0]}{cc[1]}"


def _build(arch):
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("R5-C7 requires nvcc from a CUDA 12+ toolkit supporting " + arch)
    options = ["-std=c++17", "-O3", "--prec-div=true", "-shared", "-Xcompiler=-fPIC",
               "-Xptxas=-v", f"-arch={arch}"]
    version = subprocess.check_output([nvcc, "--version"])
    digest = hashlib.sha256(_SOURCE.read_bytes() + version + repr(options).encode()).hexdigest()
    cache = Path(os.environ.get(ENV + "CACHE", _SOURCE.parent / "__pycache__"))
    cache.mkdir(parents=True, exist_ok=True)
    so = cache / f"swiglu_{arch}_{digest}.so"
    # Serialize sibling worker processes too. Only publish a finished library.
    with so.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not so.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                target = Path(tmp) / so.name
                subprocess.run([nvcc, *options, str(_SOURCE), "-o", str(target)],
                               env=dict(os.environ, TMPDIR=tmp), check=True)
                os.replace(target, so)
    lib = C.CDLL(str(so))
    for fn in (lib.run_fused_silu_mul_quant_fp8, lib.run_fused_silu_mul_quant_fp8_col_major):
        fn.argtypes = [C.c_void_p] * 4 + [C.c_int64] + [C.c_int] * 5 + [C.c_void_p]
        fn.restype = C.c_int
    return lib


def _options(cc):
    silu = int(os.environ.get(ENV + "SILU_MODE", "0"))
    quant = int(os.environ.get(ENV + "QUANT_MODE", "0"))
    pdl = int(os.environ.get(ENV + "PDL", "-1"))
    if silu not in (0, 1) or quant not in (0, 1, 2) or not -1 <= pdl <= _INT_MAX:
        raise ValueError("Expected SILU_MODE=0..1, QUANT_MODE=0..2, PDL=-1 or >=0")
    if pdl >= 0 and cc < (9, 0):
        raise ValueError("PDL requires SM90+; set " + ENV + "PDL=-1")
    return silu, quant, pdl


def _supported(x, group_size):
    return (os.environ.get(ENV + "QUANT", "0") == "1"
            and group_size == 128 and x.is_cuda and x.dtype == torch.bfloat16
            and x.dim() == 2 and x.is_contiguous()
            and 0 <= x.shape[0] <= _INT_MAX and 0 < x.shape[1] <= 2 * _INT_MAX
            and x.shape[1] % 256 == 0)


def can_use_fused_silu_mul_quant_fp8(x, group_size=128):
    """Cheap dispatcher guard. A cold capture must stay on the original path."""
    if not _supported(x, group_size):
        return False
    cc = torch.cuda.get_device_capability(x.device)
    if cc < (8, 9):
        return False
    try:
        options = _options(cc)
    except ValueError:
        return False
    with torch.cuda.device(x.device):
        return (not x.shape[0] or not torch.cuda.is_current_stream_capturing()
                or (x.device, options) in _WARM)


def fused_silu_mul_quant_fp8(x, group_size=128, *, expert_ids=None, expert_step=1,
                            scale_col_major=False):
    """Return E4M3FN [R,K] and FP32 [R,K/128]. Masked rows are unwritten.

    With scale_col_major=True, logical scales have strides (1, R).
    Set SGLANG_R5_FUSED_SWIGLU_FP8_QUANT=1 to opt in. No allocation or
    host synchronization inside the native launcher. PyTorch owns both outputs.
    """
    if not _supported(x, group_size):
        raise ValueError("Enable " + ENV + "QUANT=1 and pass contiguous CUDA BF16 "
                         "[R,2*K], K positive and divisible by group_size=128")
    cc = torch.cuda.get_device_capability(x.device)
    arch = _arch(cc)
    options = _options(cc)
    rows, width = x.shape
    k = width // 2
    if type(expert_step) is not int or not 1 <= expert_step <= _INT_MAX:
        raise ValueError("expert_step must be a positive int32")
    if expert_ids is not None and not (
        expert_ids.is_cuda and expert_ids.device == x.device
        and expert_ids.dtype == torch.int32 and expert_ids.is_contiguous()
        and expert_ids.numel() * expert_step >= rows
    ):
        raise ValueError("expert_ids must be contiguous CUDA int32 on x.device covering all rows")

    with torch.cuda.device(x.device):
        key = (x.device, options)
        if rows and key not in _WARM and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm R5-C7 eagerly with these modes before CUDA graph capture")
        out = torch.empty((rows, k), device=x.device, dtype=torch.float8_e4m3fn)
        shape = (k // 128, rows) if scale_col_major else (rows, k // 128)
        scales = torch.empty(shape, device=x.device, dtype=torch.float32)
        if scale_col_major:
            scales = scales.t()
        if not rows:
            return out, scales

        lib = _LIBS.get(arch)
        if lib is None:
            with _LOCK:
                if arch not in _LIBS:
                    _LIBS[arch] = _build(arch)
                lib = _LIBS[arch]
        launch = (lib.run_fused_silu_mul_quant_fp8_col_major if scale_col_major
                  else lib.run_fused_silu_mul_quant_fp8)
        status = launch(x.data_ptr(), out.data_ptr(), scales.data_ptr(),
                        None if expert_ids is None else expert_ids.data_ptr(),
                        rows, k, expert_step, *options, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"R5-C7 {arch} launch failed: cudaError_t={status}")
        _WARM.add(key)
        return out, scales
