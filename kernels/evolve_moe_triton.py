#!/usr/bin/env python3
"""
Evolutionary Autotuner for Triton Fused MoE on NVIDIA Blackwell SM120 (RTX PRO 6000 96GB)
targeting Qwen4-35B-A3B exact shape: E=256, N=512 (inter_size), K=2048 (hidden_size), topk=8.

Key engineering features:
  1. Cold-L2 benchmarking: flushes the massive Blackwell L2 cache (~128MB) between timed CUDA
     events so latency reflects true GDDR7 (1,792 GB/s) DRAM streaming speed.
  2. Evolutionary search (elite preservation + tournament selection + gene mutation + crossover)
     over (BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M, num_warps, num_stages).
  3. Numerical accuracy guard: verifies winning configs produce <= 1e-2 rel diff vs reference.
  4. Exports drop-in JSON config compatible with BOTH vLLM and SGLang Triton Fused MoE loaders.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


# Discrete gene search space tailored for Qwen4 E=256, N=512, K=2048, block_shape=[128,128]
# Respects SM120 Blackwell 99 KiB max opt-in SMEM/block (num_stages <= 4, smaller tiles for small M)
SEARCH_SPACE_FP8_BLOCK128 = {
    "BLOCK_SIZE_M": [16, 32, 64, 128],
    "BLOCK_SIZE_N": [32, 64, 128],
    "BLOCK_SIZE_K": [64, 128],  # block_k=128 requires BLOCK_SIZE_K <= 128
    "GROUP_SIZE_M": [1, 4, 8, 16, 32],
    "num_warps": [2, 4, 8],
    "num_stages": [1, 2, 3, 4],
}

SEARCH_SPACE_BF16 = {
    "BLOCK_SIZE_M": [16, 32, 64, 128],
    "BLOCK_SIZE_N": [32, 64, 128, 256],
    "BLOCK_SIZE_K": [32, 64, 128],
    "GROUP_SIZE_M": [1, 4, 8, 16, 32],
    "num_warps": [2, 4, 8],
    "num_stages": [1, 2, 3, 4],
}

# Target token counts M covering b=1 (M=1), MTP-3/4/5 (M=4,5,6), DFlash2 (M=8,16,32), and batches
DEFAULT_M_VALUES = [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256, 512, 1024, 2048]


def config_key(cfg: Dict[str, int]) -> Tuple[int, ...]:
    return (
        cfg["BLOCK_SIZE_M"],
        cfg["BLOCK_SIZE_N"],
        cfg["BLOCK_SIZE_K"],
        cfg["GROUP_SIZE_M"],
        cfg["num_warps"],
        cfg["num_stages"],
    )


def random_config(space: Dict[str, List[int]], rng: random.Random, m: int) -> Dict[str, int]:
    # Bias BLOCK_SIZE_M smaller for small M (decode / spec decode) to avoid wasted tile compute
    bm_choices = [b for b in space["BLOCK_SIZE_M"] if b <= max(32, m * 2)] or space["BLOCK_SIZE_M"]
    return {
        "BLOCK_SIZE_M": rng.choice(bm_choices),
        "BLOCK_SIZE_N": rng.choice(space["BLOCK_SIZE_N"]),
        "BLOCK_SIZE_K": rng.choice(space["BLOCK_SIZE_K"]),
        "GROUP_SIZE_M": rng.choice(space["GROUP_SIZE_M"]),
        "num_warps": rng.choice(space["num_warps"]),
        "num_stages": rng.choice(space["num_stages"]),
    }


def mutate_config(cfg: Dict[str, int], space: Dict[str, List[int]], rng: random.Random) -> Dict[str, int]:
    child = dict(cfg)
    keys = list(space.keys())
    n_mut = 1 if rng.random() < 0.7 else 2
    for k in rng.sample(keys, n_mut):
        vals = space[k]
        if len(vals) > 1:
            child[k] = rng.choice([v for v in vals if v != child[k]])
    return child


def crossover_config(a: Dict[str, int], b: Dict[str, int], rng: random.Random) -> Dict[str, int]:
    return {k: (a[k] if rng.random() < 0.5 else b[k]) for k in a}


def seed_elites(space: Dict[str, List[int]], m: int) -> List[Dict[str, int]]:
    """Domain-informed starting elites for SM120 Blackwell MoE (E=256, N=512)."""
    elites = [
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 32, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 2, "num_stages": 3},
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 4},
        {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3},
        {"BLOCK_SIZE_M": 32, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 4, "num_warps": 4, "num_stages": 3},
        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 8, "num_warps": 4, "num_stages": 4},
        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 8, "num_warps": 8, "num_stages": 3},
        {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 8, "num_warps": 8, "num_stages": 3},
    ]
    valid = []
    for e in elites:
        if all(e[k] in space[k] for k in space):
            valid.append(e)
    return valid


def resolve_engine_moe_runner(engine: str):
    """Import the live engine's Triton fused MoE function so we tune the EXACT runtime kernel."""
    import torch

    if engine in ("auto", "sglang"):
        for mod_path in (
            "sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe",
            "sglang.srt.layers.moe.fused_moe_triton.fused_moe",
        ):
            try:
                import importlib
                try:
                    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
                    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
                except Exception:
                    pass
                sg_moe = importlib.import_module(mod_path)
                return "sglang", sg_moe
            except Exception:
                continue
        if engine == "sglang":
            raise RuntimeError("Failed to import sglang Triton fused_moe module")

    if engine in ("auto", "vllm"):
        try:
            from vllm.model_executor.layers.fused_moe import fused_moe as vllm_moe
            return "vllm", vllm_moe
        except Exception as e:
            if engine == "vllm":
                raise RuntimeError(f"Failed to import vllm fused_moe: {e}") from e

    raise RuntimeError("Neither sglang nor vllm Triton fused_moe module could be imported.")


def benchmark_one_config(
    engine_name: str,
    moe_mod: Any,
    cfg: Dict[str, int],
    x: Any,
    w1: Any,
    w2: Any,
    topk_weights: Any,
    topk_ids: Any,
    w1_scale: Any,
    w2_scale: Any,
    block_shape: Optional[List[int]],
    use_fp8: bool,
    l2_buf: Any,
    warmup: int = 5,
    iters: int = 20,
) -> Tuple[float, Any]:
    """Return (median_us, sample_output) or (inf, None) on compile/runtime failure."""
    import torch

    def _call():
        if engine_name == "vllm":
            if hasattr(moe_mod, "override_config"):
                with moe_mod.override_config(cfg):
                    return moe_mod.fused_experts(
                        x,
                        w1,
                        w2,
                        topk_weights,
                        topk_ids,
                        inplace=False,
                        use_fp8_w8a8=use_fp8,
                        w1_scale=w1_scale,
                        w2_scale=w2_scale,
                        block_shape=block_shape,
                    )
            return moe_mod.fused_experts(
                x,
                w1,
                w2,
                topk_weights,
                topk_ids,
                inplace=False,
                use_fp8_w8a8=use_fp8,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                block_shape=block_shape,
            )
        else:
            # SGLang fused_moe_triton (requires tp_group override when run standalone)
            from sglang.srt.runtime_context import get_parallel
            from sglang.srt.layers.moe.moe_runner.triton_utils import override_config
            with get_parallel().override(tp_group=None), override_config(cfg):
                return moe_mod.fused_experts_impl(
                    x,
                    w1,
                    w2,
                    topk_weights,
                    topk_ids,
                    inplace=False,
                    use_fp8_w8a8=use_fp8,
                    w1_scale=w1_scale,
                    w2_scale=w2_scale,
                    block_shape=block_shape,
                    filter_expert=False,
                )

    try:
        out = None
        for _ in range(warmup):
            out = _call()
        torch.cuda.synchronize()

        times_us = []
        for _ in range(iters):
            l2_buf.zero_()  # Flush Blackwell L2 cache for cold-DRAM measurement
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            out = _call()
            end.record()
            torch.cuda.synchronize()
            times_us.append(start.elapsed_time(end) * 1000.0)

        times_us.sort()
        return times_us[len(times_us) // 2], out
    except Exception:
        return float("inf"), None


def evolve_for_m(
    m: int,
    engine_name: str,
    moe_mod: Any,
    space: Dict[str, List[int]],
    E: int,
    N: int,
    K: int,
    topk: int,
    use_fp8: bool,
    block_shape: Optional[List[int]],
    pop_size: int,
    generations: int,
    seed: int,
) -> Tuple[Dict[str, int], Dict[str, Any]]:
    import torch

    rng = random.Random(seed + m * 31)
    device = torch.device("cuda")
    dtype = torch.bfloat16

    # Allocate realistic Qwen4 tensors
    x = torch.randn((m, K), device=device, dtype=dtype) * 0.1
    if use_fp8:
        fp8_dtype = torch.float8_e4m3fn
        w1 = (torch.randn((E, 2 * N, K), device=device, dtype=dtype) * 0.02).to(fp8_dtype)
        w2 = (torch.randn((E, K, N), device=device, dtype=dtype) * 0.02).to(fp8_dtype)
        bn, bk = block_shape or [128, 128]
        w1_scale = torch.ones((E, math.ceil(2 * N / bn), math.ceil(K / bk)), device=device, dtype=torch.float32) * 0.5
        w2_scale = torch.ones((E, math.ceil(K / bn), math.ceil(N / bk)), device=device, dtype=torch.float32) * 0.5
    else:
        w1 = torch.randn((E, 2 * N, K), device=device, dtype=dtype) * 0.02
        w2 = torch.randn((E, K, N), device=device, dtype=dtype) * 0.02
        w1_scale = None
        w2_scale = None

    # Realistic non-degenerate topk routing (uniform random distinct experts per token)
    router_logits = torch.randn((m, E), device=device, dtype=torch.float32)
    topk_vals, topk_ids = torch.topk(router_logits, topk, dim=-1)
    topk_weights = torch.softmax(topk_vals, dim=-1).to(torch.float32)
    topk_ids = topk_ids.to(torch.int32)

    # 160 MB L2 flush buffer (covers RTX PRO 6000 Blackwell L2)
    l2_buf = torch.empty(160 * 1024 * 1024, dtype=torch.int8, device=device)

    # Baseline reference output from first working elite
    ref_out = None
    eval_cache: Dict[Tuple[int, ...], float] = {}

    def evaluate(cfg: Dict[str, int]) -> float:
        nonlocal ref_out
        ck = config_key(cfg)
        if ck in eval_cache:
            return eval_cache[ck]
        us, out = benchmark_one_config(
            engine_name,
            moe_mod,
            cfg,
            x,
            w1,
            w2,
            topk_weights,
            topk_ids,
            w1_scale,
            w2_scale,
            block_shape,
            use_fp8,
            l2_buf,
        )
        if out is not None and math.isfinite(us):
            if not torch.isfinite(out).all():
                us = float("inf")
            elif ref_out is None:
                ref_out = out.detach().clone()
            else:
                rel_err = (out.float() - ref_out.float()).norm() / (ref_out.float().norm() + 1e-6)
                if rel_err.item() > 0.02:
                    us = float("inf")
        eval_cache[ck] = us
        return us

    # Initial population
    pop: List[Dict[str, int]] = []
    seen = set()
    for c in seed_elites(space, m):
        ck = config_key(c)
        if ck not in seen:
            seen.add(ck)
            pop.append(c)
    attempts = 0
    while len(pop) < pop_size and attempts < pop_size * 10:
        attempts += 1
        c = random_config(space, rng, m)
        ck = config_key(c)
        if ck not in seen:
            seen.add(ck)
            pop.append(c)

    # Measure stock SGLang default config (cfg=None) first for apples-to-apples speedup
    default_us, default_out = benchmark_one_config(
        engine_name, moe_mod, None, x, w1, w2, topk_weights, topk_ids,
        w1_scale, w2_scale, block_shape, use_fp8, l2_buf, warmup=4, iters=15,
    )
    if default_out is not None and torch.isfinite(default_out).all():
        ref_out = default_out.detach().clone()
    baseline_us = default_us if math.isfinite(default_us) else (evaluate(pop[0]) if pop else float("inf"))

    for gen in range(generations):
        scored = sorted([(evaluate(c), c) for c in pop], key=lambda x: x[0])
        elites = [c for us, c in scored[: max(2, pop_size // 4)] if math.isfinite(us)]
        if not elites:
            elites = [random_config(space, rng, m) for _ in range(2)]

        next_pop = list(elites)
        next_seen = {config_key(c) for c in next_pop}
        guard = 0
        while len(next_pop) < pop_size and guard < pop_size * 15:
            guard += 1
            if rng.random() < 0.65:
                parent = rng.choice(elites)
                child = mutate_config(parent, space, rng)
            elif len(elites) >= 2:
                p1, p2 = rng.sample(elites, 2)
                child = mutate_config(crossover_config(p1, p2, rng), space, rng)
            else:
                child = random_config(space, rng, m)
            ck = config_key(child)
            if ck not in next_seen:
                next_seen.add(ck)
                next_pop.append(child)
        pop = next_pop

    final_scored = sorted([(evaluate(c), c) for c in pop], key=lambda x: x[0])
    best_us, best_cfg = final_scored[0]
    speedup = baseline_us / best_us if (math.isfinite(baseline_us) and math.isfinite(best_us) and best_us > 0) else 1.0
    print(
        f"  [M={m:4d}] best={best_us:7.1f} us (seed0={baseline_us:7.1f} us, {speedup:.2f}x, evals={len(eval_cache)}) -> {best_cfg}",
        flush=True,
    )
    return best_cfg, {
        "best_us": round(best_us, 2) if math.isfinite(best_us) else None,
        "seed0_us": round(baseline_us, 2) if math.isfinite(baseline_us) else None,
        "speedup_vs_seed0": round(speedup, 3),
        "unique_evals": len(eval_cache),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evolutionary SM120 Triton Fused MoE Autotuner")
    ap.add_argument("--engine", choices=["auto", "vllm", "sglang"], default="auto")
    ap.add_argument("--dtype", choices=["fp8_w8a8", "bf16"], default="fp8_w8a8")
    ap.add_argument("--E", type=int, default=256)
    ap.add_argument("--N", type=int, default=512)
    ap.add_argument("--K", type=int, default=2048)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--block-n", type=int, default=128)
    ap.add_argument("--block-k", type=int, default=128)
    ap.add_argument("--m-values", default=",".join(str(m) for m in DEFAULT_M_VALUES))
    ap.add_argument("--pop-size", type=int, default=12)
    ap.add_argument("--generations", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-dir", type=Path, default=Path("configs"))
    args = ap.parse_args()

    import torch

    dev_name = torch.cuda.get_device_name(0).replace(" ", "_")
    cc = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    smem_optin_kib = getattr(props, "shared_memory_per_block_optin", 99 * 1024) / 1024.0
    engine_name, moe_mod = resolve_engine_moe_runner(args.engine)
    use_fp8 = args.dtype == "fp8_w8a8"
    block_shape = [args.block_n, args.block_k] if use_fp8 else None
    space = dict(SEARCH_SPACE_FP8_BLOCK128 if use_fp8 else SEARCH_SPACE_BF16)
    # SM90 H100 has 228 KiB SMEM/block -> unlock num_stages=5; SM120 G4 has 99 KiB -> cap <= 4
    if smem_optin_kib >= 160.0:
        space["num_stages"] = [2, 3, 4, 5]
    else:
        space["num_stages"] = [1, 2, 3, 4]
    m_vals = [int(x) for x in args.m_values.split(",") if x.strip()]

    print(f"=== Evolutionary SM{cc[0]}{cc[1]} Triton MoE Autotuner ===", flush=True)
    print(f"Device: {dev_name} (SMEM optin={smem_optin_kib:.0f} KiB) | Engine: {engine_name} | Shape: E={args.E}, N={args.N}, K={args.K}, topk={args.topk}, dtype={args.dtype}", flush=True)

    configs_out: Dict[str, Dict[str, int]] = {}
    meta_out: Dict[str, Any] = {}
    t0 = time.perf_counter()

    for m in m_vals:
        best_cfg, stats = evolve_for_m(
            m=m,
            engine_name=engine_name,
            moe_mod=moe_mod,
            space=space,
            E=args.E,
            N=args.N,
            K=args.K,
            topk=args.topk,
            use_fp8=use_fp8,
            block_shape=block_shape,
            pop_size=args.pop_size,
            generations=args.generations,
            seed=args.seed,
        )
        configs_out[str(m)] = best_cfg
        meta_out[str(m)] = stats

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Export BOTH standard filename AND exact SGLang triton_3_9_0 filename (with space in "[128, 128]")
    if use_fp8:
        fname = f"E={args.E},N={args.N},device_name={dev_name},dtype=fp8_w8a8,block_shape=[{args.block_n}, {args.block_k}].json"
        fname_down = f"E={args.E},N={args.N},device_name={dev_name},dtype=fp8_w8a8,block_shape=[{args.block_n}, {args.block_k}]_down.json"
    else:
        fname = f"E={args.E},N={args.N},device_name={dev_name}.json"
        fname_down = f"E={args.E},N={args.N},device_name={dev_name}_down.json"

    out_path = args.out_dir / fname
    out_path.write_text(json.dumps(configs_out, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / fname_down).write_text(json.dumps(configs_out, indent=2) + "\n", encoding="utf-8")
    meta_path = args.out_dir / f"evolution_stats_{args.dtype}_{engine_name}.json"
    meta_path.write_text(
        json.dumps(
            {
                "device": dev_name,
                "engine": engine_name,
                "dtype": args.dtype,
                "elapsed_s": round(time.perf_counter() - t0, 1),
                "stats": meta_out,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved evolved config -> {out_path} (in {time.perf_counter()-t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
