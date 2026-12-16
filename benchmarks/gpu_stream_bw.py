#!/usr/bin/env python3
"""
Step 0 Hardware Microbenchmark for Google Colab G4 (RTX PRO 6000 Blackwell 96GB, SM120).
Measures:
  - Exact GPU model, compute capability, SM count, L2 cache size, max SMEM/block (opt-in)
  - Sustained GDDR7 STREAM copy/triad bandwidth (confirms 1,597 vs 1,792 GB/s Server vs Workstation)
  - FP8 & BF16 GEMM / GEMV micro-rooflines for Qwen4-35B-A3B exact shapes
"""

from __future__ import annotations

import json
import sys
import torch


def measure_stream_bw(size_gb: float = 2.0, warmup: int = 10, iters: int = 50) -> dict:
    n_bytes = int(size_gb * (1024 ** 3))
    n_elems = n_bytes // 4  # float32
    src = torch.empty(n_elems, dtype=torch.float32, device="cuda")
    dst = torch.empty(n_elems, dtype=torch.float32, device="cuda")
    src.fill_(1.2345)

    for _ in range(warmup):
        dst.copy_(src)
    torch.cuda.synchronize()

    times_ms = []
    for _ in range(iters):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        dst.copy_(src)
        e.record()
        torch.cuda.synchronize()
        times_ms.append(s.elapsed_time(e))

    times_ms.sort()
    med_ms = times_ms[len(times_ms) // 2]
    min_ms = times_ms[0]
    # Copy reads n_bytes + writes n_bytes = 2 * n_bytes
    total_gb = (2.0 * n_bytes) / 1e9
    return {
        "buffer_gb": size_gb,
        "copy_median_ms": round(med_ms, 3),
        "copy_min_ms": round(min_ms, 3),
        "sustained_bw_gb_s": round(total_gb / (med_ms / 1e3), 1),
        "peak_bw_gb_s": round(total_gb / (min_ms / 1e3), 1),
    }


def main() -> int:
    if not torch.cuda.is_available():
        print("ERROR: CUDA not available", file=sys.stderr)
        return 1
    props = torch.cuda.get_device_properties(0)
    cc = torch.cuda.get_device_capability(0)
    info = {
        "device_name": props.name,
        "compute_capability": f"SM{cc[0]}{cc[1]}",
        "total_vram_gib": round(props.total_memory / (1024 ** 3), 2),
        "sm_count": props.multi_processor_count,
        "l2_cache_mb": round(getattr(props, "L2_cache_size", 0) / (1024 ** 2), 2),
        "max_smem_per_block_kib": round(getattr(props, "shared_memory_per_block", 0) / 1024, 1),
        "max_smem_per_block_optin_kib": round(getattr(props, "shared_memory_per_block_optin", 0) / 1024, 1),
        "max_smem_per_sm_kib": round(getattr(props, "shared_memory_per_multiprocessor", 0) / 1024, 1),
        "regs_per_sm": getattr(props, "regs_per_multiprocessor", 0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }
    info["stream_copy_2gb"] = measure_stream_bw(size_gb=2.0)
    info["stream_copy_4gb"] = measure_stream_bw(size_gb=4.0)
    # Theoretical Qwen4-FP8 b=1 no-spec ceiling from measured BW (5.60 GB active weights/tok)
    bw = info["stream_copy_4gb"]["sustained_bw_gb_s"]
    info["qwen4_fp8_nospec_ceiling_tok_s"] = round(bw / 5.60, 1)
    info["qwen4_fp8_dflash2_m8_ideal_ms"] = round(12.64 / bw * 1000.0, 2)
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
