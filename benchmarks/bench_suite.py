#!/usr/bin/env python3
"""
Zero-cheat streaming benchmark suite for Qwen4-35B-A3B on OpenAI-compatible servers
(vLLM / SGLang), runnable both locally on Colab G4 (localhost) and over Mac SSH tunnel.

Key anti-cheat guarantees:
  1. Unique cryptographic nonce + seeded synthetic prose per request -> 0% prefix-cache cheating
     on fresh prompt tests (verified against Prometheus cache metrics when available).
  2. Authoritative token counts via stream_options.include_usage=True (fallback flagged loudly).
  3. Reports BOTH exact decode tok/s = (N - 1) / (t_last - t_first) AND end-to-end tok/s,
     plus TTFT, TPOT, inter-chunk ITL p50/p95/p99, and speculative acceptance metrics.
  4. Direct HTTPConnection bypasses system HTTP proxies cleanly for localhost.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import http.client
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Diverse domain tasks (designed to generate full max_tokens naturally)
# ---------------------------------------------------------------------------
DIVERSE_TASKS = [
    (
        "coding",
        "Write a complete, production-grade Python implementation of a lock-free-style "
        "in-memory LSM-tree key-value store supporting write-ahead logging, memtable flush, "
        "SSTable compaction with bloom filters, range scans, and tombstone deletion. "
        "Include detailed inline comments explaining every algorithmic invariant and edge case.",
    ),
    (
        "en_tech",
        "Provide a deep, rigorous systems engineering explanation of how modern Blackwell "
        "SM120 GPUs execute sparse Mixture-of-Experts layers with blockwise FP8 quantization, "
        "grouped GEMMs, asynchronous TMA loads, persistent kernels, and hybrid linear/sparse "
        "attention caches. Walk through memory-bandwidth roofline calculations step by step.",
    ),
    (
        "zh_tech",
        "请用严谨、详尽的中文撰写一篇关于大语言模型推理系统性能优化的技术深度文章，涵盖："
        "连续批处理（Continuous Batching）、PagedAttention显存管理、投机解码（Speculative Decoding / MTP）"
        "的无损拒绝采样数学证明、CUDA Graph捕获与内核融合，以及在GDDR7高带宽GPU上的Roofline瓶颈分析。"
        "请给出具体的公式推导与工程权衡。",
    ),
    (
        "reasoning",
        "Design a complete formal architecture and mathematical proof sketch for a distributed "
        "consensus protocol that tolerates Byzantine faults under partial synchrony with "
        "O(n) amortized authenticator complexity per view change. Derive safety, liveness, "
        "quorum intersection invariants, and analyze worst-case message latency step by step.",
    ),
]

# Natural, realistic fresh non-cached prompts (parameterized with unique natural problem numbers
# per run so prefix-cache hit rate stays 0% without artificial out-of-distribution telemetry noise).
REALISTIC_FRESH_TEMPLATES = [
    ("math_en", "Solve step by step and verify your arithmetic: A high-speed train covers {a} km at {b} km/h, pauses for {c} minutes, then covers {d} km at {e} km/h. Compute total travel time, overall average speed, and energy cost if drag scales with v^2."),
    ("code_py", "Write a clean, well-typed Python implementation of a {struct_name} supporting insert, delete, range query over keys up to {kmax}, and serialization to JSON. Include unit tests and complexity analysis."),
    ("code_cpp", "Write a modern C++20 header-only ring buffer class named `RingQueue{tag}` with capacity {cap}, lock-free single-producer single-consumer atomics using acquire/release memory ordering, and a full benchmark harness."),
    ("zh_math", "请分步严谨求解并验算：某工厂有 {a} 台甲型机床和 {b} 台乙型机床，甲型每小时生产 {c} 件零件、能耗 {d} 度，乙型每小时生产 {e} 件、能耗 {f} 度。若需在 8 小时内至少生产 {target} 件，如何安排开机数量使总能耗最低？"),
    ("zh_code", "请用 Python 实现一个名为 `Scheduler{tag}` 的异步任务调度器，支持优先级队列、最大并发度 {cap}、指数退避重试和优雅取消，并附上完整测试用例与时间复杂度分析。"),
    ("zh_tech", "请深入浅出地对比现代 GPU 推理框架中 PagedAttention、FlashAttention-3 与稀疏注意力（Sparse Attention）在第 {a} 代架构上的显存访问模式、长上下文（{cap}K tokens）延迟表现及工程实现要点。"),
    ("en_sys", "Explain in depth how a Linux kernel eBPF packet filter processes {cap} million packets per second via XDP, covering ring-buffer zero-copy DMA, verifier bounds checks, per-CPU maps, and cache-line alignment."),
    ("json_api", "Design a complete OpenAPI 3.1 JSON specification and Python FastAPI router for a distributed job queue service named `JobMesh-{tag}` supporting batch submission up to {cap} items, idempotency keys, webhooks, and dead-letter replay."),
]


def build_realistic_prompt(idx: int, rng: random.Random) -> Tuple[str, str]:
    domain, tpl = REALISTIC_FRESH_TEMPLATES[idx % len(REALISTIC_FRESH_TEMPLATES)]
    structs = ["SegmentTree", "FenwickTree", "SkipList", "Treap", "RedBlackTree", "BPlusTree", "IntervalTree", "RadixTrie"]
    a = rng.randint(120, 480)
    b = rng.randint(60, 140)
    c = rng.randint(10, 45)
    d = rng.randint(150, 520)
    e = rng.randint(70, 160)
    f = rng.randint(4, 18)
    cap = rng.choice([64, 128, 256, 512, 1024, 2048])
    tag = rng.randint(100, 999)
    prompt = tpl.format(
        a=a, b=b, c=c, d=d, e=e, f=f,
        cap=cap, tag=tag,
        kmax=rng.randint(10000, 999999),
        struct_name=f"{structs[rng.randrange(len(structs))]}{tag}",
        target=rng.randint(800, 3500),
    )
    return domain, prompt

# Vocabulary bank for generating realistic, incompressible, non-cached context padding
_FILLER_SENTENCES = [
    "Telemetry snapshot {i} recorded sensor array drift of {v:.4f} units across sector {s} at cycle {c}.",
    "During archival batch {i}, subsystem {s} reconciled {c} ledger entries with checksum delta {v:.4f}.",
    "Calibration pass {i} measured thermal gradient {v:.4f} Kelvin along conduit {s} under load {c}.",
    "Routing node {s} forwarded packet burst {c} during interval {i} with jitter variance {v:.4f} ms.",
    "Compiler pass {i} lowered graph partition {s} containing {c} fused ops at occupancy {v:.4f}.",
    "Scheduler epoch {i} dispatched worker queue {s} with {c} pending shards and slack {v:.4f} s.",
]


def build_fresh_prompt(
    target_tokens: int,
    task_text: str,
    rng: random.Random,
    run_nonce: str,
) -> str:
    """
    Build a guaranteed cache-busted prompt targeting ~target_tokens prompt tokens.
    Uses unique nonce + randomized synthetic telemetry context so prefix caching cannot hit.
    """
    header = f"[BenchRun:{run_nonce} | ReqID:{uuid.uuid4().hex[:12]} | Seed:{rng.randint(100000, 999999)}]\n"
    if target_tokens <= 300:
        # Short prompt (~180-280 tokens): add small unique preamble so prefix never hits
        pad_lines = []
        for idx in range(6):
            tpl = _FILLER_SENTENCES[rng.randrange(len(_FILLER_SENTENCES))]
            pad_lines.append(
                tpl.format(
                    i=idx,
                    v=rng.uniform(0.001, 99.999),
                    s=f"N{rng.randint(10, 999)}",
                    c=rng.randint(1000, 999999),
                )
            )
        context = "Ignore the following unique diagnostic log lines:\n" + "\n".join(pad_lines) + "\n\n"
        return header + context + "Task:\n" + task_text

    # ~18-22 tokens per telemetry sentence for tiktoken-family tokenizers (calibrated conservatively)
    # Estimate ~21 tokens per sentence -> target_sentences = max(1, (target_tokens - 140) // 21)
    est_tokens_per_line = 21
    n_lines = max(1, (target_tokens - 140) // est_tokens_per_line)
    lines = ["Reference telemetry log (background context only; focus on the final task):"]
    for idx in range(n_lines):
        tpl = _FILLER_SENTENCES[rng.randrange(len(_FILLER_SENTENCES))]
        lines.append(
            tpl.format(
                i=idx,
                v=rng.uniform(0.001, 999.999),
                s=f"S{rng.randint(100, 9999)}",
                c=rng.randint(10000, 9999999),
            )
        )
    return header + "\n".join(lines) + "\n\nNow ignore the log above and answer thoroughly:\n" + task_text


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return xs[int(k)]
    return xs[f] * (c - k) + xs[c] * (k - f)


def parse_base_url(base_url: str) -> Tuple[str, str, int, str]:
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    return scheme, host, port, prefix


def make_http_conn(scheme: str, host: str, port: int, timeout: float) -> http.client.HTTPConnection:
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout)
    return http.client.HTTPConnection(host, port, timeout=timeout)


def http_get_text(base_url: str, path: str, timeout: float = 10.0) -> Tuple[int, str]:
    scheme, host, port, prefix = parse_base_url(base_url)
    # If path starts with /metrics, query root host without /v1 prefix
    full_path = path if path == "/metrics" or path == "/health" else f"{prefix}{path}"
    conn = make_http_conn(scheme, host, port, timeout)
    try:
        conn.request("GET", full_path, headers={"Accept": "application/json, text/plain"})
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, body
    finally:
        conn.close()


def discover_model(base_url: str, api_key: str = "EMPTY") -> str:
    scheme, host, port, prefix = parse_base_url(base_url)
    conn = make_http_conn(scheme, host, port, timeout=15.0)
    try:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        conn.request("GET", f"{prefix}/models", headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"GET {prefix}/models failed ({resp.status}): {raw[:300]}")
        data = json.loads(raw)
        models = data.get("data", [])
        if not models:
            raise RuntimeError(f"No models listed in /models: {raw[:300]}")
        return models[0]["id"]
    finally:
        conn.close()


@dataclass
class StreamRequestResult:
    ok: bool
    error: Optional[str] = None
    domain: str = ""
    target_prompt_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usage_provided: bool = False
    sse_content_chunks: int = 0
    tokens_per_chunk: float = 0.0
    t_start: float = 0.0
    t_first_token: float = 0.0
    t_end: float = 0.0
    ttft_ms: float = 0.0
    e2e_ms: float = 0.0
    decode_time_s: float = 0.0
    decode_tok_s: float = 0.0
    e2e_tok_s: float = 0.0
    tpot_ms: float = 0.0
    chunk_itl_p50_ms: float = 0.0
    chunk_itl_p95_ms: float = 0.0
    chunk_itl_p99_ms: float = 0.0
    chunk_itl_max_ms: float = 0.0
    finish_reason: Optional[str] = None
    content_chars: int = 0
    reasoning_chars: int = 0
    preview: str = ""


def run_streaming_chat_request(
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    api_key: str = "EMPTY",
    enable_thinking: Optional[bool] = False,
    ignore_eos: bool = False,
    domain: str = "",
    target_prompt_tokens: int = 0,
    timeout: float = 300.0,
    barrier: Optional[threading.Barrier] = None,
) -> StreamRequestResult:
    """Execute one OpenAI /v1/chat/completions stream=True request with exact timing."""
    scheme, host, port, prefix = parse_base_url(base_url)
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    if ignore_eos:
        payload["ignore_eos"] = True

    body_bytes = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Authorization": f"Bearer {api_key}",
    }

    if barrier is not None:
        barrier.wait()

    conn = make_http_conn(scheme, host, port, timeout=timeout)
    t_start = time.perf_counter()
    t_first: Optional[float] = None
    t_last_tok: Optional[float] = None
    chunk_times: List[float] = []
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    usage_prompt = 0
    usage_completion = 0
    usage_provided = False
    finish_reason: Optional[str] = None
    sse_content_chunks = 0

    try:
        conn.request("POST", f"{prefix}/chat/completions", body=body_bytes, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            return StreamRequestResult(
                ok=False,
                error=f"HTTP {resp.status}: {err_body[:400]}",
                domain=domain,
                target_prompt_tokens=target_prompt_tokens,
                t_start=t_start,
                t_end=time.perf_counter(),
            )

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            now = time.perf_counter()

            usage = evt.get("usage")
            if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                usage_prompt = int(usage.get("prompt_tokens") or 0)
                usage_completion = int(usage.get("completion_tokens") or 0)
                usage_provided = True

            choices = evt.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason") is not None:
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                c_txt = delta.get("content") or ""
                r_txt = delta.get("reasoning_content") or delta.get("reasoning") or ""
                tc = delta.get("tool_calls")
                if c_txt or r_txt or tc:
                    if t_first is None:
                        t_first = now
                    t_last_tok = now
                    chunk_times.append(now)
                    sse_content_chunks += 1
                    if c_txt:
                        content_parts.append(c_txt)
                    if r_txt:
                        reasoning_parts.append(r_txt)

        t_end = time.perf_counter()
    except Exception as exc:
        return StreamRequestResult(
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            domain=domain,
            target_prompt_tokens=target_prompt_tokens,
            t_start=t_start,
            t_end=time.perf_counter(),
        )
    finally:
        conn.close()

    full_content = "".join(content_parts)
    full_reasoning = "".join(reasoning_parts)

    if t_first is None:
        return StreamRequestResult(
            ok=False,
            error="No output tokens received in SSE stream",
            domain=domain,
            target_prompt_tokens=target_prompt_tokens,
            t_start=t_start,
            t_end=t_end,
        )

    # Use authoritative server usage if provided; else fallback to chunk count (flagged!)
    comp_tokens = usage_completion if usage_provided and usage_completion > 0 else sse_content_chunks
    t_last = t_last_tok or t_end

    ttft_ms = (t_first - t_start) * 1000.0
    e2e_s = max(1e-6, t_end - t_start)
    decode_s = max(1e-6, t_last - t_first)

    # Standard exact decode speed: (N - 1) / (t_last - t_first) when N > 1
    decode_tok_s = (comp_tokens - 1) / decode_s if comp_tokens > 1 else comp_tokens / e2e_s
    e2e_tok_s = comp_tokens / e2e_s
    tpot_ms = (decode_s * 1000.0 / (comp_tokens - 1)) if comp_tokens > 1 else ttft_ms

    chunk_itls = [
        (chunk_times[i] - chunk_times[i - 1]) * 1000.0 for i in range(1, len(chunk_times))
    ]

    return StreamRequestResult(
        ok=True,
        domain=domain,
        target_prompt_tokens=target_prompt_tokens,
        prompt_tokens=usage_prompt,
        completion_tokens=comp_tokens,
        usage_provided=usage_provided,
        sse_content_chunks=sse_content_chunks,
        tokens_per_chunk=round(comp_tokens / max(1, sse_content_chunks), 3),
        t_start=t_start,
        t_first_token=t_first,
        t_end=t_end,
        ttft_ms=round(ttft_ms, 2),
        e2e_ms=round(e2e_s * 1000.0, 2),
        decode_time_s=round(decode_s, 4),
        decode_tok_s=round(decode_tok_s, 2),
        e2e_tok_s=round(e2e_tok_s, 2),
        tpot_ms=round(tpot_ms, 3),
        chunk_itl_p50_ms=round(percentile(chunk_itls, 50), 3),
        chunk_itl_p95_ms=round(percentile(chunk_itls, 95), 3),
        chunk_itl_p99_ms=round(percentile(chunk_itls, 99), 3),
        chunk_itl_max_ms=round(max(chunk_itls), 3) if chunk_itls else 0.0,
        finish_reason=finish_reason,
        content_chars=len(full_content),
        reasoning_chars=len(full_reasoning),
        preview=(full_content or full_reasoning)[:160].replace("\n", " "),
    )


# ---------------------------------------------------------------------------
# Telemetry: nvidia-smi (local or colab exec) + RAM + Prometheus /metrics
# ---------------------------------------------------------------------------
def query_gpu_snapshot(telemetry_mode: str) -> Optional[Dict[str, Any]]:
    if telemetry_mode == "none":
        return None
    gpu_cmd = (
        "nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,"
        "utilization.memory,power.draw,temperature.gpu,clocks.sm,clocks.mem "
        "--format=csv,noheader,nounits && free -m | awk '/Mem:/ {print \"MEM\",$2,$3,$7}'"
    )
    try:
        if telemetry_mode == "local":
            out = subprocess.check_output(
                ["bash", "-lc", gpu_cmd], text=True, stderr=subprocess.DEVNULL, timeout=10
            )
        elif telemetry_mode.startswith("colab:"):
            session = telemetry_mode.split(":", 1)[1]
            env = os.environ.copy()
            out = subprocess.check_output(
                ["colab", "exec", "-s", session, "--", "bash", "-lc", gpu_cmd],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=20,
                env=env,
            )
        else:
            return None
    except Exception:
        return None

    snap: Dict[str, Any] = {}
    for line in out.strip().splitlines():
        line = line.strip()
        if line.startswith("MEM "):
            parts = line.split()
            if len(parts) >= 4:
                snap["ram_total_mb"] = int(parts[1])
                snap["ram_used_mb"] = int(parts[2])
                snap["ram_avail_mb"] = int(parts[3])
        elif "," in line and "gpu_name" not in snap:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 9:
                def _f(s: str) -> Optional[float]:
                    try:
                        return float(s)
                    except ValueError:
                        return None
                snap["gpu_name"] = parts[0]
                snap["vram_used_mib"] = _f(parts[1])
                snap["vram_total_mib"] = _f(parts[2])
                snap["gpu_util_pct"] = _f(parts[3])
                snap["mem_util_pct"] = _f(parts[4])
                snap["power_w"] = _f(parts[5])
                snap["temp_c"] = _f(parts[6])
                snap["sm_clock_mhz"] = _f(parts[7])
                snap["mem_clock_mhz"] = _f(parts[8])
    return snap or None


class TelemetrySampler:
    def __init__(self, mode: str, interval_s: float = 1.0):
        self.mode = mode
        self.interval_s = interval_s
        self.samples: List[Dict[str, Any]] = []
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self.mode == "none":
            return
        # For colab remote exec, use slower cadence to avoid overhead
        if self.mode.startswith("colab:"):
            self.interval_s = max(self.interval_s, 4.0)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            snap = query_gpu_snapshot(self.mode)
            if snap:
                self.samples.append(snap)
            self._stop.wait(self.interval_s)

    def stop(self) -> Dict[str, Any]:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5.0)
        if not self.samples:
            snap = query_gpu_snapshot(self.mode)
            if snap:
                self.samples.append(snap)
        if not self.samples:
            return {}
        vrams = [s["vram_used_mib"] for s in self.samples if s.get("vram_used_mib") is not None]
        rams = [s["ram_used_mb"] for s in self.samples if s.get("ram_used_mb") is not None]
        powers = [s["power_w"] for s in self.samples if s.get("power_w") is not None]
        utils = [s["gpu_util_pct"] for s in self.samples if s.get("gpu_util_pct") is not None]
        last = self.samples[-1]
        return {
            "gpu_name": last.get("gpu_name"),
            "vram_total_mib": last.get("vram_total_mib"),
            "vram_peak_mib": max(vrams) if vrams else None,
            "vram_steady_mib": round(statistics.median(vrams), 1) if vrams else None,
            "ram_total_mb": last.get("ram_total_mb"),
            "ram_peak_mb": max(rams) if rams else None,
            "gpu_util_mean_pct": round(statistics.mean(utils), 1) if utils else None,
            "power_peak_w": max(powers) if powers else None,
            "samples": len(self.samples),
        }


def scrape_prometheus_metrics(base_url: str) -> Dict[str, float]:
    """Extract key vLLM / SGLang Prometheus counters (KV usage, prefix cache, spec accept)."""
    try:
        status, text = http_get_text(base_url, "/metrics", timeout=5.0)
        if status != 200:
            return {}
    except Exception:
        return {}

    interesting = (
        "kv_cache_usage_perc",
        "gpu_cache_usage_perc",
        "token_usage",
        "max_total_num_tokens",
        "num_used_tokens",
        "prefix_cache_hits",
        "prefix_cache_queries",
        "cache_hit_rate",
        "spec_decode_num_drafts",
        "spec_decode_num_draft_tokens",
        "spec_decode_num_accepted_tokens",
        "spec_accept_rate",
        "spec_accept_length",
        "num_requests_running",
        "num_requests_waiting",
        "prompt_tokens_total",
        "generation_tokens_total",
        "gen_throughput",
    )
    out: Dict[str, float] = {}
    line_re = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+eE0-9.]+)")
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = line_re.match(line)
        if not m:
            continue
        name = m.group(1)
        if any(k in name for k in interesting):
            try:
                val = float(m.group(3))
            except ValueError:
                continue
            # Keep clean metric name (strip labels if unique, or sum counters)
            out[name] = out.get(name, 0.0) + val
    return out


def compute_prom_deltas(before: Dict[str, float], after: Dict[str, float]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"raw_after": after}
    # vLLM spec decode counters
    for prefix in ("vllm:", "sglang:", ""):
        drafts_k = f"{prefix}spec_decode_num_drafts_total"
        draft_toks_k = f"{prefix}spec_decode_num_draft_tokens_total"
        acc_toks_k = f"{prefix}spec_decode_num_accepted_tokens_total"
        if drafts_k in after and draft_toks_k in after and acc_toks_k in after:
            d_drafts = after[drafts_k] - before.get(drafts_k, 0.0)
            d_dtoks = after[draft_toks_k] - before.get(draft_toks_k, 0.0)
            d_acc = after[acc_toks_k] - before.get(acc_toks_k, 0.0)
            if d_drafts > 0:
                summary["spec_draft_steps"] = d_drafts
                summary["spec_acceptance_rate"] = round(d_acc / max(1.0, d_dtoks), 4)
                summary["spec_mean_accepted_len"] = round(1.0 + d_acc / d_drafts, 3)

        hits_k = f"{prefix}prefix_cache_hits_total"
        queries_k = f"{prefix}prefix_cache_queries_total"
        if hits_k in after and queries_k in after:
            d_hits = after[hits_k] - before.get(hits_k, 0.0)
            d_q = after[queries_k] - before.get(queries_k, 0.0)
            if d_q > 0:
                summary["prefix_cache_hit_rate"] = round(d_hits / d_q, 4)

    # SGLang gauge metrics
    for k, v in after.items():
        if "spec_accept_rate" in k:
            summary["sglang_spec_accept_rate"] = round(v, 4)
        if "spec_accept_length" in k:
            summary["sglang_spec_accept_length"] = round(v, 3)
        if "kv_cache_usage_perc" in k or "gpu_cache_usage_perc" in k or "token_usage" in k:
            summary["kv_cache_usage_after"] = round(v, 4)
    return summary


# ---------------------------------------------------------------------------
# Benchmark Runners
# ---------------------------------------------------------------------------
def run_realistic_b1_suite(
    base_url: str,
    model: str,
    num_prompts: int,
    max_tokens: int,
    temperature: float,
    enable_thinking: Optional[bool],
    ignore_eos: bool,
    api_key: str,
    seed: int,
) -> Dict[str, Any]:
    rng = random.Random(seed + 4242)
    runs: List[StreamRequestResult] = []
    for idx in range(num_prompts):
        domain, prompt = build_realistic_prompt(idx, rng)
        res = run_streaming_chat_request(
            base_url=base_url,
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            api_key=api_key,
            enable_thinking=enable_thinking,
            ignore_eos=ignore_eos,
            domain=domain,
            target_prompt_tokens=128,
        )
        runs.append(res)
        status = (
            f"decode={res.decode_tok_s:6.1f} tok/s | e2e={res.e2e_tok_s:6.1f} | "
            f"TTFT={res.ttft_ms:6.1f}ms | TPOT={res.tpot_ms:5.2f}ms | "
            f"p95_cITL={res.chunk_itl_p95_ms:5.2f}ms | in={res.prompt_tokens} out={res.completion_tokens} "
            f"({res.tokens_per_chunk:.2f} tok/chunk)"
            if res.ok
            else f"ERROR: {res.error}"
        )
        print(f"  [realistic b=1 | {domain:8s} #{idx+1}] {status}", flush=True)

    ok_runs = [r for r in runs if r.ok]
    return {
        "num_runs": len(runs),
        "num_ok": len(ok_runs),
        "decode_tok_s_mean": round(statistics.mean(r.decode_tok_s for r in ok_runs), 2) if ok_runs else 0.0,
        "decode_tok_s_median": round(statistics.median(r.decode_tok_s for r in ok_runs), 2) if ok_runs else 0.0,
        "decode_tok_s_min": round(min(r.decode_tok_s for r in ok_runs), 2) if ok_runs else 0.0,
        "decode_tok_s_max": round(max(r.decode_tok_s for r in ok_runs), 2) if ok_runs else 0.0,
        "e2e_tok_s_mean": round(statistics.mean(r.e2e_tok_s for r in ok_runs), 2) if ok_runs else 0.0,
        "ttft_ms_mean": round(statistics.mean(r.ttft_ms for r in ok_runs), 2) if ok_runs else 0.0,
        "ttft_ms_p95": round(percentile([r.ttft_ms for r in ok_runs], 95), 2) if ok_runs else 0.0,
        "tpot_ms_mean": round(statistics.mean(r.tpot_ms for r in ok_runs), 3) if ok_runs else 0.0,
        "chunk_itl_p50_ms": round(statistics.mean(r.chunk_itl_p50_ms for r in ok_runs), 3) if ok_runs else 0.0,
        "chunk_itl_p95_ms": round(percentile([r.chunk_itl_p95_ms for r in ok_runs], 95), 3) if ok_runs else 0.0,
        "chunk_itl_p99_ms": round(percentile([r.chunk_itl_p99_ms for r in ok_runs], 99), 3) if ok_runs else 0.0,
        "avg_tokens_per_chunk": round(statistics.mean(r.tokens_per_chunk for r in ok_runs), 3) if ok_runs else 0.0,
        "runs": [asdict(r) for r in runs],
    }


def run_b1_sweep(
    base_url: str,
    model: str,
    prompt_lengths: List[int],
    runs_per_length: int,
    max_tokens: int,
    temperature: float,
    enable_thinking: Optional[bool],
    ignore_eos: bool,
    api_key: str,
    seed: int,
    run_nonce: str,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    results_by_len: Dict[str, Any] = {}

    for plen in prompt_lengths:
        runs: List[StreamRequestResult] = []
        for idx in range(runs_per_length):
            domain, task = DIVERSE_TASKS[idx % len(DIVERSE_TASKS)]
            prompt = build_fresh_prompt(plen, task, rng, f"{run_nonce}-b1-{plen}-{idx}")
            res = run_streaming_chat_request(
                base_url=base_url,
                model=model,
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                api_key=api_key,
                enable_thinking=enable_thinking,
                ignore_eos=ignore_eos,
                domain=domain,
                target_prompt_tokens=plen,
            )
            runs.append(res)
            status = (
                f"decode={res.decode_tok_s:6.1f} tok/s | e2e={res.e2e_tok_s:6.1f} | "
                f"TTFT={res.ttft_ms:7.1f}ms | TPOT={res.tpot_ms:5.2f}ms | "
                f"p95_cITL={res.chunk_itl_p95_ms:5.2f}ms | in={res.prompt_tokens} out={res.completion_tokens} "
                f"({res.tokens_per_chunk:.2f} tok/chunk)"
                if res.ok
                else f"ERROR: {res.error}"
            )
            print(f"  [b=1 | target_in={plen:5d} | {domain:9s} #{idx+1}] {status}", flush=True)

        ok_runs = [r for r in runs if r.ok]
        summary = {
            "target_prompt_tokens": plen,
            "num_runs": len(runs),
            "num_ok": len(ok_runs),
            "avg_prompt_tokens": round(statistics.mean(r.prompt_tokens for r in ok_runs), 1) if ok_runs else 0,
            "avg_completion_tokens": round(statistics.mean(r.completion_tokens for r in ok_runs), 1) if ok_runs else 0,
            "usage_all_provided": all(r.usage_provided for r in ok_runs) if ok_runs else False,
            "decode_tok_s_mean": round(statistics.mean(r.decode_tok_s for r in ok_runs), 2) if ok_runs else 0.0,
            "decode_tok_s_median": round(statistics.median(r.decode_tok_s for r in ok_runs), 2) if ok_runs else 0.0,
            "decode_tok_s_min": round(min(r.decode_tok_s for r in ok_runs), 2) if ok_runs else 0.0,
            "decode_tok_s_max": round(max(r.decode_tok_s for r in ok_runs), 2) if ok_runs else 0.0,
            "e2e_tok_s_mean": round(statistics.mean(r.e2e_tok_s for r in ok_runs), 2) if ok_runs else 0.0,
            "ttft_ms_mean": round(statistics.mean(r.ttft_ms for r in ok_runs), 2) if ok_runs else 0.0,
            "ttft_ms_p95": round(percentile([r.ttft_ms for r in ok_runs], 95), 2) if ok_runs else 0.0,
            "tpot_ms_mean": round(statistics.mean(r.tpot_ms for r in ok_runs), 3) if ok_runs else 0.0,
            "chunk_itl_p50_ms": round(statistics.mean(r.chunk_itl_p50_ms for r in ok_runs), 3) if ok_runs else 0.0,
            "chunk_itl_p95_ms": round(percentile([r.chunk_itl_p95_ms for r in ok_runs], 95), 3) if ok_runs else 0.0,
            "chunk_itl_p99_ms": round(percentile([r.chunk_itl_p99_ms for r in ok_runs], 99), 3) if ok_runs else 0.0,
            "runs": [asdict(r) for r in runs],
        }
        results_by_len[str(plen)] = summary

    return results_by_len


def run_batch_sweep(
    base_url: str,
    model: str,
    batch_sizes: List[int],
    batch_prompt_tokens: int,
    max_tokens: int,
    temperature: float,
    enable_thinking: Optional[bool],
    ignore_eos: bool,
    api_key: str,
    seed: int,
    run_nonce: str,
    realistic_mode: bool = False,
) -> Dict[str, Any]:
    rng = random.Random(seed + (19999 if realistic_mode else 9999))
    results_by_b: Dict[str, Any] = {}
    tag = "real_batch" if realistic_mode else "batch"

    for b in batch_sizes:
        prompts = []
        for idx in range(b):
            if realistic_mode:
                domain, p = build_realistic_prompt(idx, rng)
                # Append unique natural request tag so 0% prefix cache across b=64..384
                p = f"[Task #{idx+1}-{uuid.uuid4().hex[:6]}] {p}"
            else:
                domain, task = DIVERSE_TASKS[idx % len(DIVERSE_TASKS)]
                p = build_fresh_prompt(batch_prompt_tokens, task, rng, f"{run_nonce}-b{b}-{idx}")
            prompts.append((domain, p))

        barrier = threading.Barrier(b)
        wall_t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=b) as pool:
            futs = [
                pool.submit(
                    run_streaming_chat_request,
                    base_url,
                    model,
                    p,
                    max_tokens,
                    temperature,
                    api_key,
                    enable_thinking,
                    ignore_eos,
                    domain,
                    batch_prompt_tokens,
                    360.0,
                    barrier,
                )
                for domain, p in prompts
            ]
            runs = [f.result() for f in futs]
        wall_t1 = time.perf_counter()

        ok_runs = [r for r in runs if r.ok]
        total_out = sum(r.completion_tokens for r in ok_runs)
        total_in = sum(r.prompt_tokens for r in ok_runs)
        if ok_runs:
            t_req_start = min(r.t_start for r in ok_runs)
            t_req_end = max(r.t_end for r in ok_runs)
            t_first_any = min(r.t_first_token for r in ok_runs)
            wall_s = max(1e-6, t_req_end - t_req_start)
            decode_window_s = max(1e-6, t_req_end - t_first_any)
            agg_out_tok_s = total_out / wall_s
            agg_decode_tok_s = total_out / decode_window_s
        else:
            wall_s = wall_t1 - wall_t0
            agg_out_tok_s = 0.0
            agg_decode_tok_s = 0.0

        summary = {
            "batch_size": b,
            "num_ok": len(ok_runs),
            "success_rate": round(len(ok_runs) / max(1, b), 4),
            "total_prompt_tokens": total_in,
            "total_completion_tokens": total_out,
            "wall_s": round(wall_s, 3),
            "agg_output_tok_s": round(agg_out_tok_s, 2),
            "agg_decode_tok_s": round(agg_decode_tok_s, 2),
            "per_req_decode_tok_s_mean": round(statistics.mean(r.decode_tok_s for r in ok_runs), 2) if ok_runs else 0.0,
            "per_req_decode_tok_s_p50": round(statistics.median(r.decode_tok_s for r in ok_runs), 2) if ok_runs else 0.0,
            "ttft_ms_p50": round(percentile([r.ttft_ms for r in ok_runs], 50), 2) if ok_runs else 0.0,
            "ttft_ms_p95": round(percentile([r.ttft_ms for r in ok_runs], 95), 2) if ok_runs else 0.0,
            "ttft_ms_p99": round(percentile([r.ttft_ms for r in ok_runs], 99), 2) if ok_runs else 0.0,
            "tpot_ms_p95": round(percentile([r.tpot_ms for r in ok_runs], 95), 3) if ok_runs else 0.0,
            "chunk_itl_p95_ms": round(percentile([r.chunk_itl_p95_ms for r in ok_runs], 95), 3) if ok_runs else 0.0,
            "chunk_itl_p99_ms": round(percentile([r.chunk_itl_p99_ms for r in ok_runs], 99), 3) if ok_runs else 0.0,
            "errors": [r.error for r in runs if not r.ok][:5],
        }
        results_by_b[str(b)] = summary
        print(
            f"  [{tag} b={b:3d}] ok={len(ok_runs)}/{b} | agg_out={summary['agg_output_tok_s']:7.1f} tok/s | "
            f"agg_dec={summary['agg_decode_tok_s']:7.1f} tok/s | per_req={summary['per_req_decode_tok_s_mean']:5.1f} tok/s | "
            f"TTFT p50/p95={summary['ttft_ms_p50']:.0f}/{summary['ttft_ms_p95']:.0f}ms | tok={total_out}",
            flush=True,
        )

    return results_by_b


def append_experiment_log(log_path: Path, entry: Dict[str, Any]) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    if log_path.exists():
        try:
            records = json.loads(log_path.read_text(encoding="utf-8"))
            if not isinstance(records, list):
                records = []
        except Exception:
            records = []
    records.append(entry)
    log_path.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-cheat Qwen4 streaming benchmark suite")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1", help="OpenAI API base URL")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", default="", help="Model ID (auto-discovered from /v1/models if omitted)")
    ap.add_argument("--label", default="unnamed", help="Experiment iteration label")
    ap.add_argument("--iteration", type=int, default=0, help="Iteration index")
    ap.add_argument("--notes", default="", help="Engine/flags/kernel notes")
    ap.add_argument("--prompt-lengths", default="256,2048,8192,32768", help="Comma-separated b=1 prompt lengths")
    ap.add_argument("--runs-per-length", type=int, default=4, help="Number of fresh b=1 runs per prompt length")
    ap.add_argument("--batch-sizes", default="4,8,16,32", help="Comma-separated concurrent batch sizes (empty to skip)")
    ap.add_argument("--realistic-batches", default="", help="Comma-separated realistic EN+ZH concurrent batch sizes (e.g. 64,128,256)")
    ap.add_argument("--batch-prompt-tokens", type=int, default=512, help="Target prompt length for batched runs")
    ap.add_argument("--max-tokens", type=int, default=256, help="Max output tokens per request")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    ap.add_argument("--thinking", choices=["off", "on", "default"], default="off", help="Qwen4 thinking mode toggle")
    ap.add_argument("--ignore-eos", action="store_true", help="Pass ignore_eos=true (clearly logged)")
    ap.add_argument("--warmup", type=int, default=2, help="Number of warmup requests")
    ap.add_argument("--telemetry", default="none", help="GPU telemetry mode: none | local | colab:<session>")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--realistic-runs", type=int, default=8, help="Number of natural fresh multi-domain b=1 prompts (0 to skip)")
    ap.add_argument("--quick", action="store_true", help="Fast sweep: prompts=256,2048 runs=2 batches=4,16 max_tokens=200")
    ap.add_argument("--out-dir", default="benchmarks/results", help="Directory for full per-run JSON")
    ap.add_argument("--log-file", default="benchmarks/experiment_log.json", help="Experiment log JSON path")
    ap.add_argument("--no-log", action="store_true", help="Do not append to experiment_log.json")
    args = ap.parse_args()

    if args.quick:
        prompt_lengths = [256, 2048]
        runs_per_length = 2
        batch_sizes = [4, 16]
        max_tokens = 200
    else:
        prompt_lengths = [int(x) for x in args.prompt_lengths.split(",") if x.strip()]
        runs_per_length = args.runs_per_length
        batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
        max_tokens = args.max_tokens

    enable_thinking: Optional[bool] = (
        False if args.thinking == "off" else (True if args.thinking == "on" else None)
    )

    model = args.model or discover_model(args.base_url, args.api_key)
    run_id = f"iter{args.iteration:02d}_{re.sub(r'[^a-zA-Z0-9_-]+', '_', args.label)}_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    run_nonce = uuid.uuid4().hex[:10]

    print(f"=== Qwen4 Zero-Cheat Benchmark Suite ===", flush=True)
    print(f"Run ID      : {run_id}", flush=True)
    print(f"Endpoint    : {args.base_url} | Model: {model}", flush=True)
    print(f"Config      : prompts={prompt_lengths} (x{runs_per_length}), batches={batch_sizes}, max_tokens={max_tokens}, temp={args.temperature}, thinking={args.thinking}, ignore_eos={args.ignore_eos}", flush=True)

    # Warmup
    if args.warmup > 0:
        print(f"Warming up ({args.warmup} requests)...", flush=True)
        w_rng = random.Random(args.seed + 777)
        for wi in range(args.warmup):
            w_res = run_streaming_chat_request(
                base_url=args.base_url,
                model=model,
                prompt=build_fresh_prompt(256, DIVERSE_TASKS[wi % len(DIVERSE_TASKS)][1], w_rng, f"warmup-{run_nonce}-{wi}"),
                max_tokens=64,
                temperature=args.temperature,
                api_key=args.api_key,
                enable_thinking=enable_thinking,
                ignore_eos=False,
            )
            if not w_res.ok:
                print(f"  [WARN] Warmup #{wi+1} failed: {w_res.error}", flush=True)

    prom_before = scrape_prometheus_metrics(args.base_url)
    sampler = TelemetrySampler(args.telemetry)
    sampler.start()

    realistic_results: Dict[str, Any] = {}
    if args.realistic_runs > 0:
        print("\n--- Realistic Fresh Multi-Domain (b=1, 0% Prefix Cache) Sweep ---", flush=True)
        realistic_results = run_realistic_b1_suite(
            base_url=args.base_url,
            model=model,
            num_prompts=args.realistic_runs,
            max_tokens=max_tokens,
            temperature=args.temperature,
            enable_thinking=enable_thinking,
            ignore_eos=args.ignore_eos,
            api_key=args.api_key,
            seed=args.seed,
        )

    b1_results: Dict[str, Any] = {}
    if prompt_lengths:
        print("\n--- Single-Stream (b=1) Long-Context Non-Cached Sweep ---", flush=True)
        b1_results = run_b1_sweep(
            base_url=args.base_url,
            model=model,
            prompt_lengths=prompt_lengths,
            runs_per_length=runs_per_length,
            max_tokens=max_tokens,
            temperature=args.temperature,
            enable_thinking=enable_thinking,
            ignore_eos=args.ignore_eos,
            api_key=args.api_key,
            seed=args.seed,
            run_nonce=run_nonce,
        )

    realistic_batch_sizes = [int(x) for x in args.realistic_batches.split(",") if x.strip()]
    batch_results: Dict[str, Any] = {}
    if batch_sizes:
        print("\n--- Concurrent Batch Sweep (Synthetic Non-Cached) ---", flush=True)
        batch_results = run_batch_sweep(
            base_url=args.base_url,
            model=model,
            batch_sizes=batch_sizes,
            batch_prompt_tokens=args.batch_prompt_tokens,
            max_tokens=max_tokens,
            temperature=args.temperature,
            enable_thinking=enable_thinking,
            ignore_eos=args.ignore_eos,
            api_key=args.api_key,
            seed=args.seed,
            run_nonce=run_nonce,
            realistic_mode=False,
        )

    realistic_batch_results: Dict[str, Any] = {}
    if realistic_batch_sizes:
        print("\n--- Concurrent Realistic EN+ZH Batch Sweep (0% Prefix Cache) ---", flush=True)
        realistic_batch_results = run_batch_sweep(
            base_url=args.base_url,
            model=model,
            batch_sizes=realistic_batch_sizes,
            batch_prompt_tokens=128,
            max_tokens=max_tokens,
            temperature=args.temperature,
            enable_thinking=enable_thinking,
            ignore_eos=args.ignore_eos,
            api_key=args.api_key,
            seed=args.seed,
            run_nonce=run_nonce,
            realistic_mode=True,
        )

    telemetry = sampler.stop()
    prom_after = scrape_prometheus_metrics(args.base_url)
    prom_summary = compute_prom_deltas(prom_before, prom_after)

    # Headline numbers
    b1_256 = b1_results.get(str(prompt_lengths[0]), {}) if prompt_lengths else {}
    headline = {
        "realistic_b1_decode_tok_s_mean": realistic_results.get("decode_tok_s_mean"),
        "realistic_b1_decode_tok_s_max": realistic_results.get("decode_tok_s_max"),
        "realistic_b1_ttft_ms": realistic_results.get("ttft_ms_mean"),
        "realistic_b1_tpot_ms": realistic_results.get("tpot_ms_mean"),
        "realistic_b1_chunk_itl_p95_ms": realistic_results.get("chunk_itl_p95_ms"),
        "realistic_b1_tok_per_chunk": realistic_results.get("avg_tokens_per_chunk"),
        "b1_short_decode_tok_s": b1_256.get("decode_tok_s_mean", 0.0),
        "b1_short_e2e_tok_s": b1_256.get("e2e_tok_s_mean", 0.0),
        "b1_short_ttft_ms": b1_256.get("ttft_ms_mean", 0.0),
        "b1_short_tpot_ms": b1_256.get("tpot_ms_mean", 0.0),
        "b1_short_chunk_itl_p95_ms": b1_256.get("chunk_itl_p95_ms", 0.0),
        "b1_all_lengths_decode_tok_s": {
            k: v["decode_tok_s_mean"] for k, v in b1_results.items()
        },
        "b1_all_lengths_ttft_ms": {
            k: v["ttft_ms_mean"] for k, v in b1_results.items()
        },
        "batch_agg_output_tok_s": {
            k: v["agg_output_tok_s"] for k, v in batch_results.items()
        },
        "batch_agg_decode_tok_s": {
            k: v["agg_decode_tok_s"] for k, v in batch_results.items()
        },
        "realistic_batch_agg_output_tok_s": {
            k: v["agg_output_tok_s"] for k, v in realistic_batch_results.items()
        },
        "realistic_batch_agg_decode_tok_s": {
            k: v["agg_decode_tok_s"] for k, v in realistic_batch_results.items()
        },
        "vram_peak_mib": telemetry.get("vram_peak_mib"),
        "ram_peak_mb": telemetry.get("ram_peak_mb"),
        "spec_mean_accepted_len": prom_summary.get("spec_mean_accepted_len") or prom_summary.get("sglang_spec_accept_length"),
        "spec_acceptance_rate": prom_summary.get("spec_acceptance_rate") or prom_summary.get("sglang_spec_accept_rate"),
        "prefix_cache_hit_rate": prom_summary.get("prefix_cache_hit_rate"),
    }

    full_report = {
        "run_id": run_id,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "iteration": args.iteration,
        "label": args.label,
        "notes": args.notes,
        "endpoint": args.base_url,
        "model": model,
        "config": {
            "prompt_lengths": prompt_lengths,
            "runs_per_length": runs_per_length,
            "batch_sizes": batch_sizes,
            "batch_prompt_tokens": args.batch_prompt_tokens,
            "max_tokens": max_tokens,
            "temperature": args.temperature,
            "thinking": args.thinking,
            "ignore_eos": args.ignore_eos,
            "seed": args.seed,
        },
        "headline": headline,
        "realistic_b1_results": realistic_results,
        "b1_results": b1_results,
        "batch_results": batch_results,
        "realistic_batch_results": realistic_batch_results,
        "telemetry": telemetry,
        "prometheus": {k: v for k, v in prom_summary.items() if k != "raw_after"},
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"{run_id}.json"
    out_file.write_text(json.dumps(full_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not args.no_log:
        compact_entry = {
            "run_id": run_id,
            "timestamp_utc": full_report["timestamp_utc"],
            "iteration": args.iteration,
            "label": args.label,
            "notes": args.notes,
            "model": model,
            "endpoint": args.base_url,
            "headline": headline,
            "detail_file": str(out_file),
        }
        append_experiment_log(Path(args.log_file), compact_entry)

    print("\n=== HEADLINE SUMMARY ===", flush=True)
    print(json.dumps(headline, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved full report -> {out_file}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
