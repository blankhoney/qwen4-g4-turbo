#!/usr/bin/env python3
"""
Profile a running SGLang/vLLM OpenAI server via /start_profile & /stop_profile
and analyze Chrome/PyTorch traces (.json / .json.gz) into:
  1. Legacy raw kernel totals (`analyze`)
  2. Exact non-overlapping exposed critical-path per-step breakdown (`analyze-steps`)
     using sweep-line interval union over steady-state decode-verify steps.

Updated for Round 3 (SM120 Qwen4-35B-A3B + DFlash2 + custom SM120 CUDA kernels):
  - MoE_V3_FP8          (routed_fp8_block128_sm120: gate_up_act, down_combine_v3, quant_act_128, quant_x_128)
  - MoE_Route_Other     (route_warp, fused_moe_kernel, cutlass/deepgemm MoE)
  - FP8_W8A16_Dense     (sm120_fp8_w8a16::gemv across dense layers + target lm_head + draft)
  - Draft_LMHead_NVFP4  (marlin NVFP4/FP8 draft lm_head)
  - Residual_BF16_GEMM  (nvjet, cublasLt, splitKreduce, gemm_bf16 — flags any unquantized dense GEMM!)
  - HC_Boundary         (hc_boundary_fp8_sm120, hc_boundary_sm120, hc_mix_sm120)
  - Gated_DeltaNet_30L  (delta_rule, causal_conv1d, qkvzba_split, layer_norm_fwd_1pass, fla_)
  - QSA_Attention_10L   (qsa_fp4, qsa_index, sparse_attn, dsa, flash_attn)
  - FA4_Draft_Attn      (fa4, cutedsl, fmha_fwd draft, dflash)
  - Norm_Act_Elem       (act_and_mul, fused_gate_sigmoid, rmsnorm, rope, quant, vectorized, elementwise)
  - PLE_Engram_Mem      (ple, engram, gather, embedding, recon_kernel, memcpy, memset)
  - Spec_Verify_Sample  (reject, verify, argmax, topk, radix, softmax, sample, glue)
"""

from __future__ import annotations

import argparse
import gzip
import http.client
import json
import re
import statistics
import sys
import time
import urllib.parse
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple


CATEGORY_RULES: List[Tuple[str, re.Pattern]] = [
    ("MoE_V3_FP8", re.compile(r"routed_fp8_block128_sm120", re.I)),
    ("FP8_W8A16_Dense", re.compile(r"sm120_fp8_w8a16", re.I)),
    ("Draft_LMHead_NVFP4", re.compile(r"marlin|dflash_lm_head", re.I)),
    ("HC_Boundary", re.compile(r"hc_boundary|hc_mix_sm120|hyper_connection", re.I)),
    (
        "Gated_DeltaNet_30L",
        re.compile(
            r"delta_rule|gdn|causal_conv1d|qkvzba_split|_layer_norm_fwd_1pass|fla_|l2norm|recurrent|wy_repr",
            re.I,
        ),
    ),
    ("QSA_Attention_10L", re.compile(r"qsa_|sparse_attn|indexer|dsa_", re.I)),
    ("FA4_Draft_Attn", re.compile(r"cutedsl|fa4|dflash|fmha|flash_fwd|flash_attn|flashinfer|paged_attn", re.I)),
    ("MoE_Route_Other", re.compile(r"route_warp|fused_moe|moe_align|topk_softmax|grouped_gemm|deep_gemm|deepgemm", re.I)),
    ("Residual_BF16_GEMM", re.compile(r"nvjet|cublas|splitk|gemm|cutlass", re.I)),
    ("Spec_Verify_Sample", re.compile(r"reject|verify_tree|spec_decode|argmax|radix|sample|glue_draft|commit_metadata|draft_token", re.I)),
    ("PLE_Engram_Mem", re.compile(r"engram|ple|embedding|_recon_kernel|index_select|memcpy|memset|nccl", re.I)),
    (
        "Norm_Act_Elem",
        re.compile(
            r"act_and_mul|fused_gate_sigmoid|fused_qk_rmsnorm|rmsnorm|norm|rope|rotary|silu|swiglu|quant|dequant|scale|elementwise|vectorized|add|mul|cat|copy|transpose|permute|scatter|gather|softmax|topk",
            re.I,
        ),
    ),
]


def categorize_kernel(name: str) -> str:
    for cat, pat in CATEGORY_RULES:
        if pat.search(name):
            return cat
    return "Other"


def _load_gpu_events(trace_path: Path) -> List[Dict[str, Any]]:
    opener = gzip.open if trace_path.suffix == ".gz" else open
    with opener(trace_path, "rt", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    events = data.get("traceEvents", data) if isinstance(data, dict) else data
    gpu_evs: List[Dict[str, Any]] = []
    for ev in events:
        if not isinstance(ev, dict):
            continue
        if ev.get("ph") != "X":
            continue
        dur = ev.get("dur")
        ts = ev.get("ts")
        if dur is None or ts is None:
            continue
        dur_f = float(dur)
        if dur_f <= 0:
            continue
        cat = str(ev.get("cat", "")).lower()
        if cat not in ("kernel", "gpu_memcpy", "gpu_memset", "cuda_runtime_kernel"):
            if "kernel" not in cat and "memcpy" not in cat and "memset" not in cat:
                continue
        name = str(ev.get("name", "unknown"))
        args = ev.get("args") or {}
        grid = args.get("grid")
        block = args.get("block")
        stream = args.get("stream", ev.get("tid", 0))
        gpu_evs.append(
            {
                "ts": float(ts),
                "end": float(ts) + dur_f,
                "dur": dur_f,
                "name": name,
                "cat": categorize_kernel(name),
                "raw_cat": cat,
                "grid": tuple(grid) if isinstance(grid, list) else grid,
                "block": tuple(block) if isinstance(block, list) else block,
                "stream": stream,
            }
        )
    gpu_evs.sort(key=lambda e: (e["ts"], e["end"]))
    return gpu_evs


def _sweep_exposed(
    evs: List[Dict[str, Any]],
    window_start: float,
    window_end: float,
) -> Dict[str, Any]:
    """Exact sweep-line interval decomposition over [window_start, window_end]."""
    clipped = []
    for idx, e in enumerate(evs):
        s = max(window_start, e["ts"])
        t = min(window_end, e["end"])
        if t > s:
            clipped.append((s, t, e, idx))

    points: List[Tuple[float, int, int]] = []
    for i, (s, t, _, _) in enumerate(clipped):
        points.append((s, 1, i))
        points.append((t, -1, i))
    points.sort(key=lambda x: (x[0], x[1]))

    active: set[int] = set()
    prev_t = window_start
    gpu_busy_us = 0.0
    idle_total_us = 0.0
    gaps_gt5_us = 0.0
    gaps_gt5_cnt = 0
    gaps_gt20_us = 0.0
    gaps_gt20_cnt = 0

    cat_exposed_share: Dict[str, float] = defaultdict(float)
    cat_solo: Dict[str, float] = defaultdict(float)
    cat_union: Dict[str, float] = defaultdict(float)
    cat_raw: Dict[str, float] = defaultdict(float)
    cat_calls: Dict[str, int] = defaultdict(int)

    kern_exposed_share: Dict[str, float] = defaultdict(float)
    kern_solo: Dict[str, float] = defaultdict(float)
    kern_raw: Dict[str, float] = defaultdict(float)
    kern_calls: Dict[str, int] = defaultdict(int)
    kern_cat: Dict[str, str] = {}

    for _, _, e, _ in clipped:
        dur = min(window_end, e["end"]) - max(window_start, e["ts"])
        cat_raw[e["cat"]] += dur
        cat_calls[e["cat"]] += 1
        kkey = e["name"]
        if e["cat"] in ("FP8_W8A16_Dense", "Residual_BF16_GEMM") and e["grid"] is not None:
            kkey = f"{e['name'][:95]} [grid={list(e['grid'])}]"
        kern_raw[kkey] += dur
        kern_calls[kkey] += 1
        kern_cat[kkey] = e["cat"]

    def _kkey(e: Dict[str, Any]) -> str:
        if e["cat"] in ("FP8_W8A16_Dense", "Residual_BF16_GEMM") and e["grid"] is not None:
            return f"{e['name'][:95]} [grid={list(e['grid'])}]"
        return e["name"]

    p_idx = 0
    n_pts = len(points)
    while p_idx < n_pts:
        cur_t = points[p_idx][0]
        dt = cur_t - prev_t
        if dt > 0:
            if not active:
                idle_total_us += dt
                if dt > 5.0:
                    gaps_gt5_us += dt
                    gaps_gt5_cnt += 1
                if dt > 20.0:
                    gaps_gt20_us += dt
                    gaps_gt20_cnt += 1
            else:
                gpu_busy_us += dt
                k_active = len(active)
                active_cats = set()
                active_kkeys = set()
                for ci in active:
                    ev = clipped[ci][2]
                    c = ev["cat"]
                    kk = _kkey(ev)
                    active_cats.add(c)
                    active_kkeys.add(kk)
                    cat_exposed_share[c] += dt / k_active
                    kern_exposed_share[kk] += dt / k_active
                for c in active_cats:
                    cat_union[c] += dt
                if len(active_cats) == 1:
                    only_c = next(iter(active_cats))
                    cat_solo[only_c] += dt
                if len(active_kkeys) == 1:
                    only_k = next(iter(active_kkeys))
                    kern_solo[only_k] += dt
        while p_idx < n_pts and points[p_idx][0] == cur_t:
            _, delta, ci = points[p_idx]
            if delta == 1:
                active.add(ci)
            else:
                active.discard(ci)
            p_idx += 1
        prev_t = cur_t

    tail_dt = window_end - prev_t
    if tail_dt > 0:
        idle_total_us += tail_dt
        if tail_dt > 5.0:
            gaps_gt5_us += tail_dt
            gaps_gt5_cnt += 1
        if tail_dt > 20.0:
            gaps_gt20_us += tail_dt
            gaps_gt20_cnt += 1

    return {
        "wall_us": window_end - window_start,
        "gpu_busy_us": gpu_busy_us,
        "idle_total_us": idle_total_us,
        "gaps_gt5_us": gaps_gt5_us,
        "gaps_gt5_cnt": gaps_gt5_cnt,
        "gaps_gt20_us": gaps_gt20_us,
        "gaps_gt20_cnt": gaps_gt20_cnt,
        "cat_exposed_share": dict(cat_exposed_share),
        "cat_solo": dict(cat_solo),
        "cat_union": dict(cat_union),
        "cat_raw": dict(cat_raw),
        "cat_calls": dict(cat_calls),
        "kern_exposed_share": dict(kern_exposed_share),
        "kern_solo": dict(kern_solo),
        "kern_raw": dict(kern_raw),
        "kern_calls": dict(kern_calls),
        "kern_cat": kern_cat,
    }


def detect_decode_steps(gpu_evs: List[Dict[str, Any]], anchor_regex: str) -> List[Tuple[float, float]]:
    """Detect steady-state decode-verify steps bounded by repeating step anchor kernels."""
    pat = re.compile(anchor_regex, re.I)
    anchors = [e for e in gpu_evs if pat.search(e["name"])]
    if len(anchors) < 3:
        # Fallback: try Marlin NVFP4 draft lm_head (1 call/step) or largest gap-separated bursts
        for fallback in (r"marlin", r"dflash_lm_head", r"route_warp"):
            anchors = [e for e in gpu_evs if re.search(fallback, e["name"], re.I)]
            if len(anchors) >= 3:
                break
    if len(anchors) < 3:
        return []

    # If anchor fires multiple times per step (e.g. 40 layers), cluster by inter-anchor gap > 500 us
    raw_starts = [a["ts"] for a in anchors]
    step_starts = [raw_starts[0]]
    for t in raw_starts[1:]:
        if t - step_starts[-1] > 1500.0:  # steps are > 2ms
            step_starts.append(t)

    if len(step_starts) < 3:
        return []

    intervals = [(step_starts[i], step_starts[i + 1]) for i in range(len(step_starts) - 1)]
    durs = [b - a for a, b in intervals]
    med = statistics.median(durs)
    # Keep steady-state steps within [0.65 * med, 1.45 * med] (drops prefill / pause outliers)
    steady = [(a, b) for (a, b) in intervals if 0.65 * med <= (b - a) <= 1.45 * med]
    # Drop first steady step if enough remain to avoid warmup skew
    if len(steady) >= 5:
        steady = steady[1:]
    return steady


def analyze_steps(trace_path: Path, anchor_regex: str = r"marlin", top_k: int = 35) -> Dict[str, Any]:
    gpu_evs = _load_gpu_events(trace_path)
    if not gpu_evs:
        raise RuntimeError(f"No GPU kernel events found in {trace_path}")

    steps = detect_decode_steps(gpu_evs, anchor_regex)
    if not steps:
        # Fall back to whole trace as 1 window
        steps = [(gpu_evs[0]["ts"], gpu_evs[-1]["end"])]
        step_mode = "whole_trace_fallback"
    else:
        step_mode = "steady_state_steps"

    n = len(steps)
    per_step = [_sweep_exposed(gpu_evs, s, t) for s, t in steps]

    wall_vals = [x["wall_us"] for x in per_step]
    busy_vals = [x["gpu_busy_us"] for x in per_step]
    idle_vals = [x["idle_total_us"] for x in per_step]

    cat_names = sorted({c for x in per_step for c in x["cat_raw"].keys()})
    categories = []
    avg_wall = sum(wall_vals) / n
    for c in cat_names:
        exp_u = sum(x["cat_exposed_share"].get(c, 0.0) for x in per_step) / n
        solo_u = sum(x["cat_solo"].get(c, 0.0) for x in per_step) / n
        uni_u = sum(x["cat_union"].get(c, 0.0) for x in per_step) / n
        raw_u = sum(x["cat_raw"].get(c, 0.0) for x in per_step) / n
        calls = sum(x["cat_calls"].get(c, 0) for x in per_step) / n
        categories.append(
            {
                "category": c,
                "exposed_us": round(exp_u, 2),
                "exposed_pct_wall": round(100.0 * exp_u / max(1e-9, avg_wall), 2),
                "solo_us": round(solo_u, 2),
                "union_us": round(uni_u, 2),
                "raw_us": round(raw_u, 2),
                "calls_per_step": round(calls, 2),
            }
        )
    categories.sort(key=lambda d: d["exposed_us"], reverse=True)

    k_names = sorted({k for x in per_step for k in x["kern_raw"].keys()})
    kernels = []
    for k in k_names:
        exp_u = sum(x["kern_exposed_share"].get(k, 0.0) for x in per_step) / n
        solo_u = sum(x["kern_solo"].get(k, 0.0) for x in per_step) / n
        raw_u = sum(x["kern_raw"].get(k, 0.0) for x in per_step) / n
        calls = sum(x["kern_calls"].get(k, 0) for x in per_step) / n
        kcat = next((x["kern_cat"][k] for x in per_step if k in x["kern_cat"]), "Other")
        kernels.append(
            {
                "category": kcat,
                "exposed_us": round(exp_u, 2),
                "exposed_pct_wall": round(100.0 * exp_u / max(1e-9, avg_wall), 2),
                "solo_us": round(solo_u, 2),
                "raw_us": round(raw_u, 2),
                "calls_per_step": round(calls, 2),
                "avg_us": round(raw_u / max(1e-9, calls), 2),
                "name": k[:160],
            }
        )
    kernels.sort(key=lambda d: d["exposed_us"], reverse=True)

    return {
        "trace_file": str(trace_path),
        "mode": step_mode,
        "num_steady_steps": n,
        "step_wall_us_mean": round(avg_wall, 2),
        "step_wall_us_median": round(statistics.median(wall_vals), 2),
        "step_wall_us_p95": round(sorted(wall_vals)[min(n - 1, int(0.95 * n))], 2),
        "gpu_busy_us_mean": round(sum(busy_vals) / n, 2),
        "gpu_idle_gap_us_mean": round(sum(idle_vals) / n, 2),
        "gpu_idle_pct_wall": round(100.0 * (sum(idle_vals) / n) / max(1e-9, avg_wall), 2),
        "gaps_gt5_us_mean": round(sum(x["gaps_gt5_us"] for x in per_step) / n, 2),
        "gaps_gt5_cnt_mean": round(sum(x["gaps_gt5_cnt"] for x in per_step) / n, 2),
        "gaps_gt20_us_mean": round(sum(x["gaps_gt20_us"] for x in per_step) / n, 2),
        "gaps_gt20_cnt_mean": round(sum(x["gaps_gt20_cnt"] for x in per_step) / n, 2),
        "categories": categories,
        "top_kernels_by_exposed": kernels[:top_k],
    }


def print_steps_report(rep: Dict[str, Any]) -> None:
    print(f"=== Exposed Critical-Path Per-Step Trace Analysis: {rep['trace_file']} ===")
    print(
        f"Mode: {rep['mode']} | Steady steps: {rep['num_steady_steps']} | "
        f"Wall: {rep['step_wall_us_mean']/1000:.3f} ms (med {rep['step_wall_us_median']/1000:.3f} ms, p95 {rep['step_wall_us_p95']/1000:.3f} ms)"
    )
    print(
        f"GPU Busy (union): {rep['gpu_busy_us_mean']/1000:.3f} ms | "
        f"Host/Idle Gaps: {rep['gpu_idle_gap_us_mean']:.1f} us ({rep['gpu_idle_pct_wall']:.2f}%) | "
        f"Gaps>5us: {rep['gaps_gt5_us_mean']:.1f} us ({rep['gaps_gt5_cnt_mean']:.1f}/step) | "
        f"Gaps>20us: {rep['gaps_gt20_us_mean']:.1f} us ({rep['gaps_gt20_cnt_mean']:.1f}/step)\n"
    )
    print("Non-Overlapping Exposed Critical-Path Category Breakdown (per step):")
    print(
        f"  {'Category':<20s} {'Exposed us':>10s} {'%Wall':>7s} {'Solo us':>9s} "
        f"{'Union us':>9s} {'Raw us':>9s} {'Calls':>7s}"
    )
    for c in rep["categories"]:
        print(
            f"  {c['category']:<20s} {c['exposed_us']:10.1f} {c['exposed_pct_wall']:6.2f}% "
            f"{c['solo_us']:9.1f} {c['union_us']:9.1f} {c['raw_us']:9.1f} {c['calls_per_step']:7.1f}"
        )
    print(f"  {'GPU_IDLE_HOST_GAP':<20s} {rep['gpu_idle_gap_us_mean']:10.1f} {rep['gpu_idle_pct_wall']:6.2f}%")

    print("\nTop Kernels by Exposed Critical-Path us/step:")
    print(
        f"  {'#':>2s} {'Category':<18s} {'Exp us':>8s} {'%Wall':>6s} {'Solo us':>8s} "
        f"{'Raw us':>8s} {'Calls':>6s} {'Avg':>6s}  Kernel"
    )
    for i, k in enumerate(rep["top_kernels_by_exposed"], 1):
        print(
            f"  {i:2d} {k['category']:<18s} {k['exposed_us']:8.1f} {k['exposed_pct_wall']:5.2f}% "
            f"{k['solo_us']:8.1f} {k['raw_us']:8.1f} {k['calls_per_step']:6.1f} {k['avg_us']:6.1f}  {k['name'][:92]}"
        )


def analyze_trace(trace_path: Path, top_k: int = 30) -> Dict[str, Any]:
    gpu_evs = _load_gpu_events(trace_path)
    kernel_us: Dict[str, float] = defaultdict(float)
    kernel_cnt: Dict[str, int] = defaultdict(int)
    cat_us: Dict[str, float] = defaultdict(float)
    cat_cnt: Dict[str, int] = defaultdict(int)
    total_gpu_us = 0.0

    for ev in gpu_evs:
        dur_f = ev["dur"]
        name = ev["name"]
        kcat = ev["cat"]
        total_gpu_us += dur_f
        kernel_us[name] += dur_f
        kernel_cnt[name] += 1
        cat_us[kcat] += dur_f
        cat_cnt[kcat] += 1

    sorted_cats = sorted(cat_us.items(), key=lambda x: x[1], reverse=True)
    sorted_kernels = sorted(kernel_us.items(), key=lambda x: x[1], reverse=True)[:top_k]

    return {
        "trace_file": str(trace_path),
        "total_gpu_ms": round(total_gpu_us / 1000.0, 3),
        "categories": [
            {
                "category": c,
                "total_ms": round(us / 1000.0, 3),
                "pct": round(100.0 * us / max(1e-9, total_gpu_us), 2),
                "calls": cat_cnt[c],
            }
            for c, us in sorted_cats
        ],
        "top_kernels": [
            {
                "rank": i + 1,
                "category": categorize_kernel(k),
                "total_ms": round(us / 1000.0, 3),
                "pct": round(100.0 * us / max(1e-9, total_gpu_us), 2),
                "calls": kernel_cnt[k],
                "avg_us": round(us / max(1, kernel_cnt[k]), 2),
                "name": k[:160],
            }
            for i, (k, us) in enumerate(sorted_kernels)
        ],
    }


def print_report(rep: Dict[str, Any]) -> None:
    print(f"=== Trace Hotspot Analysis: {rep['trace_file']} ===")
    print(f"Total GPU kernel time: {rep['total_gpu_ms']:.3f} ms\n")
    print("Category Breakdown:")
    print(f"  {'Category':<20s} {'Time (ms)':>10s} {'Share':>8s} {'Calls':>8s}")
    for c in rep["categories"]:
        print(f"  {c['category']:<20s} {c['total_ms']:10.3f} {c['pct']:7.2f}% {c['calls']:8d}")
    print("\nTop CUDA Kernels:")
    print(f"  {'#':>2s} {'Cat':<18s} {'ms':>8s} {'%':>6s} {'Calls':>6s} {'Avg us':>8s}  Kernel")
    for k in rep["top_kernels"]:
        print(
            f"  {k['rank']:2d} {k['category']:<18s} {k['total_ms']:8.3f} {k['pct']:5.2f}% "
            f"{k['calls']:6d} {k['avg_us']:8.2f}  {k['name'][:95]}"
        )


def post_simple(
    base_url: str,
    path: str,
    payload: Dict[str, Any] | None = None,
    api_key: str | None = None,
) -> Tuple[int, str]:
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8000
    conn = http.client.HTTPConnection(host, port, timeout=180)
    try:
        body = json.dumps(payload).encode("utf-8") if payload is not None else b""
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()


def trigger_server_profile(
    base_url: str,
    model: str,
    max_tokens: int,
    output_dir: str | None = None,
    num_steps: int | None = None,
    admin_api_key: str | None = None,
) -> None:
    print(f"Starting remote profile on {base_url}...", flush=True)
    start_payload: Dict[str, Any] = {}
    if output_dir:
        start_payload["output_dir"] = output_dir
    if num_steps:
        start_payload["num_steps"] = num_steps
    st, txt = post_simple(base_url, "/start_profile", start_payload, api_key=admin_api_key)
    if st not in (200, 202):
        st, txt = post_simple(base_url, "/start_profile", None, api_key=admin_api_key)
    print(f"  /start_profile -> HTTP {st} {txt[:160]}", flush=True)

    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": (
                    "Derive step-by-step the exact Blackwell SM120 memory roofline and PDL kernel "
                    "overlap math for a hybrid Gated DeltaNet + sparse MoE Transformer with DFlash2."
                ),
            }
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    st2, txt2 = post_simple(base_url, "/v1/chat/completions", payload)
    dt_s = time.perf_counter() - t0
    print(f"  workload -> HTTP {st2} in {dt_s:.2f}s", flush=True)

    if not num_steps:
        st3, txt3 = post_simple(base_url, "/stop_profile", {}, api_key=admin_api_key)
        if st3 not in (200, 202):
            st3, txt3 = post_simple(base_url, "/stop_profile", None, api_key=admin_api_key)
        print(f"  /stop_profile -> HTTP {st3} {txt3[:160]}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Server profiler & exposed critical-path CUDA trace analyzer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze", help="Analyze raw kernel sums of a trace .json/.json.gz")
    p_an.add_argument("trace", type=Path)
    p_an.add_argument("--top-k", type=int, default=30)
    p_an.add_argument("--out", type=Path, default=None)

    p_st = sub.add_parser("analyze-steps", help="Exact non-overlapping exposed critical-path per-step breakdown")
    p_st.add_argument("trace", type=Path)
    p_st.add_argument("--anchor", default=r"marlin", help="Regex for once-per-step anchor kernel")
    p_st.add_argument("--top-k", type=int, default=35)
    p_st.add_argument("--out", type=Path, default=None)

    p_tr = sub.add_parser("trigger", help="Trigger /start_profile -> request -> /stop_profile")
    p_tr.add_argument("--base-url", default="http://127.0.0.1:8000")
    p_tr.add_argument("--model", required=True)
    p_tr.add_argument("--max-tokens", type=int, default=128)
    p_tr.add_argument("--output-dir", default=None)
    p_tr.add_argument("--num-steps", type=int, default=None)
    p_tr.add_argument("--admin-api-key", default=None)

    args = ap.parse_args()
    if args.cmd == "analyze":
        rep = analyze_trace(args.trace, args.top_k)
        print_report(rep)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return 0
    if args.cmd == "analyze-steps":
        rep = analyze_steps(args.trace, args.anchor, args.top_k)
        print_steps_report(rep)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return 0
    if args.cmd == "trigger":
        trigger_server_profile(
            args.base_url,
            args.model,
            args.max_tokens,
            args.output_dir,
            args.num_steps,
            args.admin_api_key,
        )
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
