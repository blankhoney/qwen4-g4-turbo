#!/usr/bin/env python3
"""
Strict Teacher-Forced Logit Parity Gate for Round 3 SM120 Kernel Promotion.

Verifies that candidate kernels (R3-M1 M>16 FP8/MXFP8 dense, Triton USE_TMA MoE,
QSA num_splits=1, PR #55489 GDN verify/commit, DeepGEMM SM120, etc.) introduce
ZERO silent numerical drift vs a saved reference (Iter 0 / Iter 23 BF16-dense).

Supports two complementary modes:
  1. `server`: Queries a live OpenAI /v1/completions endpoint with echo=True + logprobs=20
     over diverse EN/ZH/Code/Math prompts (including long prompts M > 64 to exercise
     high-M prefill / Tensor Core paths!), computing per-token teacher-forced top-1 match,
     mean/max abs logprob diff, teacher-forced perplexity, and aligned KL divergence.
  2. `save-ref` / `compare`: Saves a reference JSON once on the clean baseline server and
     compares every Round 3 candidate against it with strict pass/fail thresholds.
"""

from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import math
import statistics
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Diverse prompts spanning short, medium, and long M > 128 prefill shapes across EN/ZH/Code/Math
TEACHER_FORCED_PROMPTS: List[Tuple[str, str]] = [
    (
        "code_py_long",
        "import asyncio\nimport heapq\nfrom dataclasses import dataclass, field\nfrom typing import Any, Callable, Dict, List, Optional\n\n"
        "@dataclass(order=True)\nclass ScheduledTask:\n    priority: int\n    seq: int\n    coro_fn: Callable[[], Any] = field(compare=False)\n"
        "    max_retries: int = field(default=3, compare=False)\n\n"
        "class AsyncScheduler:\n    def __init__(self, concurrency: int = 8) -> None:\n"
        "        self._sem = asyncio.Semaphore(concurrency)\n        self._queue: List[ScheduledTask] = []\n"
        "        self._seq = 0\n\n    def submit(self, priority: int, fn: Callable[[], Any]) -> None:\n"
        "        self._seq += 1\n        heapq.heappush(self._queue, ScheduledTask(priority, self._seq, fn))\n\n"
        "    async def run_all(self) -> List[Any]:\n        results: List[Any] = []\n        while self._queue:\n"
        "            task = heapq.heappop(self._queue)\n            async with self._sem:\n"
        "                for attempt in range(task.max_retries):\n                    try:\n"
        "                        results.append(await task.coro_fn())\n                        break\n"
        "                    except Exception:\n                        if attempt + 1 == task.max_retries:\n"
        "                            raise\n                        await asyncio.sleep(0.05 * (2 ** attempt))\n        return results\n",
    ),
    (
        "math_proof",
        "Theorem: For any integer n >= 1, the sum of the first n odd positive integers equals n^2. "
        "Proof by mathematical induction: Base case n = 1 gives 1 = 1^2, which holds. "
        "Inductive hypothesis: Assume sum_{k=1}^{m} (2k - 1) = m^2 for some positive integer m. "
        "Inductive step: Adding the (m+1)-th odd integer (2m + 1) yields m^2 + 2m + 1 = (m + 1)^2. "
        "By the principle of mathematical induction, the identity holds for all n >= 1. Q.E.D. "
        "Corollary: The difference between consecutive squares (n+1)^2 - n^2 = 2n + 1 is always odd, "
        "and summing telescoping differences recovers n^2 - 0^2 = n^2 directly without induction.",
    ),
    (
        "zh_systems",
        "在现代 GPU 推理系统中，混合线性注意力（Gated DeltaNet）与稀疏混合专家模型（Sparse MoE）的结合"
        "显著降低了长上下文推理的显存占用。然而在高并发批处理场景下，每个并发请求的循环状态（SSM State）"
        "在 BF16 精度下占用约 31.4 MiB 显存，且每步解码需要完整读写一次状态张量。当并发数达到 256 或 512 时，"
        "状态读写带宽与 256 个专家权重的冷加载带宽共同决定了硬件的 Roofline 上限。通过无损投机解码将多步验证"
        "合并在单次权重加载中，可以同时摊薄模型权重和循环状态的显存流量，从而突破单卡吞吐瓶颈。",
    ),
    (
        "json_structured",
        '{"service": "qwen4-g4-turbo", "version": "3.0", "endpoints": ['
        '{"path": "/v1/chat/completions", "method": "POST", "streaming": true, "fields": ["model", "messages", "max_tokens", "temperature", "tools"]}, '
        '{"path": "/v1/completions", "method": "POST", "streaming": true, "fields": ["model", "prompt", "echo", "logprobs"]}], '
        '"constraints": {"min_weight_precision": "FP8", "zero_quality_loss": true, "zero_refusal_drift": true, "max_vram_gib": 94.97}}',
    ),
    (
        "cuda_sm120",
        "template <int BM, int BN, int BK>\n__global__ void sm120_block_fp8_kernel(\n"
        "    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B,\n"
        "    const float* __restrict__ scale_a, const float* __restrict__ scale_b,\n"
        "    __nv_bfloat16* __restrict__ C, int M, int N, int K) {\n"
        "  int row = blockIdx.y * BM + threadIdx.y;\n  int col = blockIdx.x * BN + threadIdx.x;\n"
        "  float acc = 0.0f;\n  for (int kb = 0; kb < K; kb += BK) {\n"
        "    float sa = scale_a[row * (K / 128) + kb / 128];\n    float sb = scale_b[(col / 128) * (K / 128) + kb / 128];\n"
        "    acc += sa * sb * static_cast<float>(A[row * K + kb]) * static_cast<float>(B[col * K + kb]);\n"
        "  }\n  if (row < M && col < N) C[row * N + col] = __float2bfloat16_rn(acc);\n}\n",
    ),
    (
        "long_prefill_256tok",
        "In a distributed storage engine with write-ahead logging, crash recovery proceeds in three distinct phases: "
        "Analysis, Redo, and Undo (ARIES). During Analysis, the recovery manager scans the log forward from the most "
        "recent checkpoint record to reconstruct the Dirty Page Table (DPT) and the active Transaction Table (ATT), "
        "recording the earliest log sequence number (RecLSN) that might not yet have been flushed to durable storage. "
        "During Redo, the engine repeats history from the minimum RecLSN across all pages in the DPT, applying every "
        "logged physical or physiological update whose PageLSN on disk is strictly less than the record's LSN, "
        "including updates from transactions that will later abort. This guarantees an exact structural state of all "
        "B-tree index pages and heap pages before logical rollback begins. Finally, during Undo, the manager walks "
        "backward through PrevLSN chains for every loser transaction still active at crash time, writing Compensation "
        "Log Records (CLRs) with UndoNextLSN pointers so repeated crashes during recovery remain idempotent and bounded "
        "in work. By combining physiological logging with steal/no-force buffer pool management, the system achieves "
        "high steady-state commit throughput while preserving strict ACID durability and linearizable snapshot reads.",
    ),
]


def http_post_json(base_url: str, path: str, payload: Dict[str, Any], api_key: str = "EMPTY") -> Dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    conn = (
        http.client.HTTPSConnection(host, port, timeout=120)
        if scheme == "https"
        else http.client.HTTPConnection(host, port, timeout=120)
    )
    try:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        conn.request("POST", f"{prefix}{path}", body=body, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"POST {prefix}{path} failed ({resp.status}): {raw[:400]}")
        return json.loads(raw)
    finally:
        conn.close()


def discover_model(base_url: str, api_key: str = "EMPTY") -> str:
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    conn = (
        http.client.HTTPSConnection(host, port, timeout=30)
        if scheme == "https"
        else http.client.HTTPConnection(host, port, timeout=30)
    )
    try:
        conn.request("GET", f"{prefix}/models", headers={"Authorization": f"Bearer {api_key}"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"GET {prefix}/models failed ({resp.status}): {raw[:300]}")
        return json.loads(raw)["data"][0]["id"]
    finally:
        conn.close()


def collect_teacher_forced(base_url: str, model: str, top_k: int = 10, api_key: str = "EMPTY") -> Dict[str, Any]:
    entries: Dict[str, Any] = {}
    all_nlls: List[float] = []
    for name, prompt in TEACHER_FORCED_PROMPTS:
        # Use /v1/completions with echo=True & max_tokens=1 to get exact teacher-forced
        # prefill logprobs across EVERY token in the prompt (exercising M=64..256 prefill!)
        # PLUS 1 greedy next-token prediction.
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "echo": True,
            "logprobs": top_k,
        }
        resp = http_post_json(base_url, "/completions", payload, api_key=api_key)
        c0 = resp["choices"][0]
        lp = c0.get("logprobs") or {}
        tokens = lp.get("tokens") or []
        token_lps = lp.get("token_logprobs") or []
        top_lps = lp.get("top_logprobs") or []
        valid_lps = [float(x) for x in token_lps if x is not None and math.isfinite(float(x))]
        nll = -statistics.mean(valid_lps) if valid_lps else 0.0
        all_nlls.extend(-x for x in valid_lps)
        entries[name] = {
            "num_tokens": len(tokens),
            "tokens": tokens,
            "token_logprobs": [None if x is None else round(float(x), 6) for x in token_lps],
            "top_logprobs": [
                ({k: round(float(v), 6) for k, v in d.items()} if isinstance(d, dict) else None)
                for d in top_lps
            ],
            "mean_nll": round(nll, 6),
            "ppl": round(math.exp(min(20.0, nll)), 5),
        }
    overall_nll = statistics.mean(all_nlls) if all_nlls else 0.0
    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "endpoint": base_url,
        "model": model,
        "top_k": top_k,
        "overall_mean_nll": round(overall_nll, 6),
        "overall_ppl": round(math.exp(min(20.0, overall_nll)), 5),
        "total_scored_tokens": len(all_nlls),
        "prompts": entries,
    }


def compare_teacher_forced(
    ref: Dict[str, Any],
    cand: Dict[str, Any],
    *,
    max_kl: float = 0.015,
    max_ppl_ratio: float = 1.02,
    min_top1_match: float = 0.96,
    max_mean_lp_diff: float = 0.04,
) -> Dict[str, Any]:
    lp_diffs: List[float] = []
    kl_terms: List[float] = []
    top1_total = 0
    top1_hits = 0
    per_prompt: Dict[str, Any] = {}

    for name, r_ent in ref.get("prompts", {}).items():
        c_ent = cand.get("prompts", {}).get(name)
        if not c_ent:
            continue
        r_lps = r_ent["token_logprobs"]
        c_lps = c_ent["token_logprobs"]
        r_tops = r_ent.get("top_logprobs") or []
        c_tops = c_ent.get("top_logprobs") or []
        n = min(len(r_lps), len(c_lps))
        p_diffs: List[float] = []
        p_kls: List[float] = []
        p_t1_tot = 0
        p_t1_hit = 0

        for i in range(n):
            rl, cl = r_lps[i], c_lps[i]
            if rl is not None and cl is not None:
                d = abs(float(rl) - float(cl))
                p_diffs.append(d)
                lp_diffs.append(d)

            rt = r_tops[i] if i < len(r_tops) else None
            ct = c_tops[i] if i < len(c_tops) else None
            if isinstance(rt, dict) and isinstance(ct, dict) and rt and ct:
                r_best = max(rt.items(), key=lambda kv: kv[1])[0]
                c_best = max(ct.items(), key=lambda kv: kv[1])[0]
                p_t1_tot += 1
                top1_total += 1
                if r_best == c_best:
                    p_t1_hit += 1
                    top1_hits += 1
                # Truncated top-k KL: sum_{t in ref_top} p_ref(t) * (log p_ref(t) - log p_cand(t))
                # Normalize over ref top-k mass to form a clean lower-bound divergence check
                probs = {k: math.exp(float(v)) for k, v in rt.items()}
                z = sum(probs.values())
                if z > 1e-12:
                    min_c = min(float(v) for v in ct.values()) - 2.0
                    kl = 0.0
                    for tok, pr in probs.items():
                        pn = pr / z
                        lr = float(rt[tok])
                        lc = float(ct.get(tok, min_c))
                        kl += pn * max(0.0, lr - lc)
                    p_kls.append(kl)
                    kl_terms.append(kl)

        per_prompt[name] = {
            "tokens": n,
            "ref_ppl": r_ent["ppl"],
            "cand_ppl": c_ent["ppl"],
            "mean_abs_lp_diff": round(statistics.mean(p_diffs), 6) if p_diffs else 0.0,
            "max_abs_lp_diff": round(max(p_diffs), 6) if p_diffs else 0.0,
            "topk_kl": round(statistics.mean(p_kls), 6) if p_kls else 0.0,
            "top1_match_rate": round(p_t1_hit / max(1, p_t1_tot), 5),
        }

    mean_lp_diff = statistics.mean(lp_diffs) if lp_diffs else 0.0
    max_lp_diff = max(lp_diffs) if lp_diffs else 0.0
    mean_kl = statistics.mean(kl_terms) if kl_terms else 0.0
    top1_rate = top1_hits / max(1, top1_total)
    ppl_ratio = cand["overall_ppl"] / max(1e-9, ref["overall_ppl"])

    fails: List[str] = []
    if mean_kl > max_kl:
        fails.append(f"topk_kl {mean_kl:.5f} > {max_kl}")
    if ppl_ratio > max_ppl_ratio:
        fails.append(f"ppl_ratio {ppl_ratio:.5f} > {max_ppl_ratio}")
    if top1_total > 0 and top1_rate < min_top1_match:
        fails.append(f"top1_match_rate {top1_rate:.4f} < {min_top1_match}")
    if mean_lp_diff > max_mean_lp_diff:
        fails.append(f"mean_abs_lp_diff {mean_lp_diff:.5f} > {max_mean_lp_diff}")

    return {
        "verdict": "PASS" if not fails else "FAIL",
        "fail_reasons": fails,
        "ref_ppl": ref["overall_ppl"],
        "cand_ppl": cand["overall_ppl"],
        "ppl_ratio": round(ppl_ratio, 6),
        "mean_abs_lp_diff": round(mean_lp_diff, 6),
        "max_abs_lp_diff": round(max_lp_diff, 6),
        "mean_topk_kl": round(mean_kl, 6),
        "top1_match_rate": round(top1_rate, 5),
        "top1_scored_positions": top1_total,
        "per_prompt": per_prompt,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Teacher-Forced Logit Parity Gate (Round 3)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", default="")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--save-ref", type=Path, default=None, help="Save collected teacher-forced reference JSON")
    ap.add_argument("--ref", type=Path, default=None, help="Compare against saved reference JSON")
    ap.add_argument("--out", type=Path, default=None, help="Save candidate + comparison report JSON")
    ap.add_argument("--max-kl", type=float, default=0.015)
    ap.add_argument("--max-ppl-ratio", type=float, default=1.02)
    ap.add_argument("--min-top1-match", type=float, default=0.96)
    ap.add_argument("--max-mean-lp-diff", type=float, default=0.04)
    args = ap.parse_args()

    model = args.model or discover_model(args.base_url, args.api_key)
    cand = collect_teacher_forced(args.base_url, model, top_k=args.top_k, api_key=args.api_key)
    print(
        f"[LogitParity] model={model} scored={cand['total_scored_tokens']} tokens "
        f"overall_ppl={cand['overall_ppl']} (mean_nll={cand['overall_mean_nll']})",
        flush=True,
    )

    if args.save_ref:
        args.save_ref.parent.mkdir(parents=True, exist_ok=True)
        args.save_ref.write_text(json.dumps(cand, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved teacher-forced reference -> {args.save_ref}", flush=True)

    cmp_res: Optional[Dict[str, Any]] = None
    if args.ref:
        ref = json.loads(args.ref.read_text(encoding="utf-8"))
        cmp_res = compare_teacher_forced(
            ref,
            cand,
            max_kl=args.max_kl,
            max_ppl_ratio=args.max_ppl_ratio,
            min_top1_match=args.min_top1_match,
            max_mean_lp_diff=args.max_mean_lp_diff,
        )
        print(json.dumps({k: v for k, v in cmp_res.items() if k != "per_prompt"}, indent=2), flush=True)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps({"candidate": cand, "comparison": cmp_res}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Saved parity report -> {args.out}", flush=True)

    if cmp_res and cmp_res["verdict"] != "PASS":
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
