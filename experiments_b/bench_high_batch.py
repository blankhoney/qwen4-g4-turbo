#!/usr/bin/env python3
"""
Zero-cheat High-Concurrency Stress Benchmark (B = 64..512+) for Qwen4-35B-A3B
on OpenAI-compatible servers (SGLang / vLLM), runnable locally on Colab G4
(inside detached tmux) or over SSH tunnel.

Design guarantees (100% apples-to-apples with benchmarks/bench_suite.py):
  1. Pure Python stdlib asyncio HTTP/1.1 streaming SSE client — handles B=512+
     concurrent sockets cleanly with minimal client CPU overhead and bypasses
     system HTTP/HTTPS proxies cleanly for localhost targets.
  2. Zero prefix-cache cheating: reuses the exact 8 realistic EN+ZH+Code+Math
     domain templates from benchmarks/bench_suite.py (plus optional synthetic
     workload) with unique per-request cryptographic nonces & randomized params,
     verified via Prometheus prefix_cache_hits/queries deltas per batch size.
  3. Authoritative token counts via stream_options.include_usage=True; flags
     loudly if any response omits usage.completion_tokens.
  4. Reports ALL FOUR exact throughput perspectives side-by-side:
       - agg_output_tok_s         : sum(completion_tokens) / (max(t_end) - min(t_start))
       - agg_decode_tok_s         : sum(completion_tokens) / (max(t_end) - min(t_first))
       - steady_state_decode_tok_s: client-side tokens emitted strictly inside the
                                    full-concurrency overlap window [p95(t_first), p05(t_end)]
       - prom_steady_tok_s        : server-side Prometheus delta(generation_tokens_total)/dt
                                    across steady-state decode samples (immune to SSE batching)
  5. Captures TTFT p50/p95/p99, TPOT p50/p95, chunk ITL p50/p95/p99, peak VRAM,
     GPU util/power/clocks, KV usage peak, max running/waiting queue depth, and
     basic output sanity / degeneration checks.
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import math
import os
import random
import re
import resource
import socket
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
# Exact prompt templates aligned with benchmarks/bench_suite.py
# ---------------------------------------------------------------------------
REALISTIC_FRESH_TEMPLATES = [
    (
        "math_en",
        "Solve step by step and verify your arithmetic: A high-speed train covers {a} km at {b} km/h, "
        "pauses for {c} minutes, then covers {d} km at {e} km/h. Compute total travel time, overall "
        "average speed, and energy cost if drag scales with v^2.",
    ),
    (
        "code_py",
        "Write a clean, well-typed Python implementation of a {struct_name} supporting insert, delete, "
        "range query over keys up to {kmax}, and serialization to JSON. Include unit tests and complexity analysis.",
    ),
    (
        "code_cpp",
        "Write a modern C++20 header-only ring buffer class named `RingQueue{tag}` with capacity {cap}, "
        "lock-free single-producer single-consumer atomics using acquire/release memory ordering, and a full benchmark harness.",
    ),
    (
        "zh_math",
        "请分步严谨求解并验算：某工厂有 {a} 台甲型机床和 {b} 台乙型机床，甲型每小时生产 {c} 件零件、能耗 {d} 度，"
        "乙型每小时生产 {e} 件、能耗 {f} 度。若需在 8 小时内至少生产 {target} 件，如何安排开机数量使总能耗最低？",
    ),
    (
        "zh_code",
        "请用 Python 实现一个名为 `Scheduler{tag}` 的异步任务调度器，支持优先级队列、最大并发度 {cap}、"
        "指数退避重试和优雅取消，并附上完整测试用例与时间复杂度分析。",
    ),
    (
        "zh_tech",
        "请深入浅出地对比现代 GPU 推理框架中 PagedAttention、FlashAttention-3 与稀疏注意力（Sparse Attention）"
        "在第 {a} 代架构上的显存访问模式、长上下文（{cap}K tokens）延迟表现及工程实现要点。",
    ),
    (
        "en_sys",
        "Explain in depth how a Linux kernel eBPF packet filter processes {cap} million packets per second via XDP, "
        "covering ring-buffer zero-copy DMA, verifier bounds checks, per-CPU maps, and cache-line alignment.",
    ),
    (
        "json_api",
        "Design a complete OpenAPI 3.1 JSON specification and Python FastAPI router for a distributed job queue "
        "service named `JobMesh-{tag}` supporting batch submission up to {cap} items, idempotency keys, webhooks, "
        "and dead-letter replay.",
    ),
]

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

_FILLER_SENTENCES = [
    "Telemetry snapshot {i} recorded sensor array drift of {v:.4f} units across sector {s} at cycle {c}.",
    "During archival batch {i}, subsystem {s} reconciled {c} ledger entries with checksum delta {v:.4f}.",
    "Calibration pass {i} measured thermal gradient {v:.4f} Kelvin along conduit {s} under load {c}.",
    "Routing node {s} forwarded packet burst {c} during interval {i} with jitter variance {v:.4f} ms.",
    "Compiler pass {i} lowered graph partition {s} containing {c} fused ops at occupancy {v:.4f}.",
    "Scheduler epoch {i} dispatched worker queue {s} with {c} pending shards and slack {v:.4f} s.",
]


def build_realistic_prompt(idx: int, rng: random.Random, run_nonce: str) -> Tuple[str, str]:
    domain, tpl = REALISTIC_FRESH_TEMPLATES[idx % len(REALISTIC_FRESH_TEMPLATES)]
    structs = [
        "SegmentTree",
        "FenwickTree",
        "SkipList",
        "Treap",
        "RedBlackTree",
        "BPlusTree",
        "IntervalTree",
        "RadixTrie",
    ]
    a = rng.randint(120, 480)
    b = rng.randint(60, 140)
    c = rng.randint(10, 45)
    d = rng.randint(150, 520)
    e = rng.randint(70, 160)
    f = rng.randint(4, 18)
    cap = rng.choice([64, 128, 256, 512, 1024, 2048])
    tag = rng.randint(100, 999)
    body = tpl.format(
        a=a,
        b=b,
        c=c,
        d=d,
        e=e,
        f=f,
        cap=cap,
        tag=tag,
        kmax=rng.randint(10000, 999999),
        struct_name=f"{structs[rng.randrange(len(structs))]}{tag}",
        target=rng.randint(800, 3500),
    )
    prompt = f"[Task #{idx + 1}-{run_nonce}-{uuid.uuid4().hex[:6]}] {body}"
    return domain, prompt


def build_synthetic_prompt(
    idx: int, target_tokens: int, rng: random.Random, run_nonce: str
) -> Tuple[str, str]:
    domain, task_text = DIVERSE_TASKS[idx % len(DIVERSE_TASKS)]
    header = (
        f"[BenchRun:{run_nonce} | ReqID:{uuid.uuid4().hex[:12]} | "
        f"Seed:{rng.randint(100000, 999999)}]\n"
    )
    est_tokens_per_line = 21
    n_lines = max(6, (target_tokens - 140) // est_tokens_per_line)
    lines = ["Reference telemetry log (background context only; focus on the final task):"]
    for i in range(n_lines):
        tpl = _FILLER_SENTENCES[rng.randrange(len(_FILLER_SENTENCES))]
        lines.append(
            tpl.format(
                i=i,
                v=rng.uniform(0.001, 99.999),
                s=f"S{rng.randint(100, 9999)}",
                c=rng.randint(10000, 9999999),
            )
        )
    prompt = header + "\n".join(lines) + "\n\nNow ignore the log above and answer thoroughly:\n" + task_text
    return domain, prompt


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


def has_severe_degeneration(text: str) -> bool:
    """Fast sanity detector for collapsed repetitive loops under high-concurrency bugs."""
    if len(text) < 200:
        return False
    tail = text[-240:]
    # Check if any 12-char substring repeats >= 10 times in the last 240 chars
    for span in (8, 12, 20):
        pat = tail[-span:]
        if pat.strip() and tail.count(pat) >= max(6, 160 // span):
            return True
    return False


# ---------------------------------------------------------------------------
# Pure-stdlib Async HTTP/1.1 SSE client (handles B=512+ without proxy interference)
# ---------------------------------------------------------------------------
async def async_http_get(base_url: str, path: str, timeout: float = 10.0) -> Tuple[int, str]:
    scheme, host, port, prefix = parse_base_url(base_url)
    full_path = path if path in ("/metrics", "/health", "/health_generate") else f"{prefix}{path}"
    ssl_ctx = True if scheme == "https" else None
    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(host, port, ssl=ssl_ctx, limit=1024 * 1024),
        timeout=timeout,
    )
    try:
        req = (
            f"GET {full_path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Accept: application/json, text/plain\r\n"
            f"Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(req)
        await writer.drain()

        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not status_line:
            return 0, ""
        parts = status_line.decode("latin-1", errors="replace").split(" ", 2)
        status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0

        headers: Dict[str, str] = {}
        while True:
            hline = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if not hline or hline in (b"\r\n", b"\n"):
                break
            if b":" in hline:
                k, v = hline.decode("latin-1", errors="replace").split(":", 1)
                headers[k.strip().lower()] = v.strip()

        raw = await asyncio.wait_for(reader.read(), timeout=timeout)
        if "chunked" in headers.get("transfer-encoding", "").lower():
            raw = _decode_chunked_bytes(raw)
        return status, raw.decode("utf-8", errors="replace")
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass


def _decode_chunked_bytes(buf: bytes) -> bytes:
    out = bytearray()
    pos = 0
    n = len(buf)
    while pos < n:
        crlf = buf.find(b"\r\n", pos)
        if crlf < 0:
            break
        size_hex = buf[pos:crlf].split(b";", 1)[0].strip()
        try:
            chunk_len = int(size_hex, 16)
        except ValueError:
            break
        pos = crlf + 2
        if chunk_len == 0:
            break
        out.extend(buf[pos : pos + chunk_len])
        pos += chunk_len + 2
    return bytes(out)


async def _iter_http_body_lines(
    reader: asyncio.StreamReader,
    chunked: bool,
    content_length: Optional[int],
    timeout: float,
):
    """Yield complete decoded lines from either chunked or non-chunked HTTP/1.1 body."""
    if not chunked:
        remaining = content_length
        while True:
            if remaining is not None and remaining <= 0:
                break
            line = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if not line:
                break
            if remaining is not None:
                remaining -= len(line)
            yield line
        return

    # Incremental HTTP/1.1 chunked decoder yielding lines as soon as '\n' arrives
    line_buf = bytearray()
    while True:
        size_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not size_line:
            break
        size_str = size_line.split(b";", 1)[0].strip()
        if not size_str:
            continue
        chunk_len = int(size_str, 16)
        if chunk_len == 0:
            # Consume trailing headers/CRLF
            while True:
                trailer = await asyncio.wait_for(reader.readline(), timeout=timeout)
                if not trailer or trailer in (b"\r\n", b"\n"):
                    break
            break
        remaining = chunk_len
        while remaining > 0:
            piece = await asyncio.wait_for(reader.read(min(remaining, 65536)), timeout=timeout)
            if not piece:
                remaining = 0
                break
            remaining -= len(piece)
            line_buf.extend(piece)
            while True:
                nl = line_buf.find(b"\n")
                if nl < 0:
                    break
                yield bytes(line_buf[: nl + 1])
                del line_buf[: nl + 1]
        # Consume CRLF after chunk payload
        await asyncio.wait_for(reader.readexactly(2), timeout=timeout)
    if line_buf:
        yield bytes(line_buf)


@dataclass
class HighBatchReqResult:
    req_idx: int
    ok: bool
    error: Optional[str] = None
    domain: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    usage_provided: bool = False
    sse_chunks: int = 0
    t_start: float = 0.0
    t_first_token: float = 0.0
    t_last_token: float = 0.0
    t_end: float = 0.0
    ttft_ms: float = 0.0
    decode_s: float = 0.0
    decode_tok_s: float = 0.0
    tpot_ms: float = 0.0
    chunk_itl_p50_ms: float = 0.0
    chunk_itl_p95_ms: float = 0.0
    chunk_itl_p99_ms: float = 0.0
    finish_reason: Optional[str] = None
    output_chars: int = 0
    degenerate: bool = False
    # Lightweight per-chunk (timestamp, char_weight) kept only in memory for steady-state calculation
    _chunk_events: List[Tuple[float, int]] = field(default_factory=list, repr=False)


async def run_one_nonstream_request(
    req_idx: int,
    base_url: str,
    model: str,
    domain: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    api_key: str,
    enable_thinking: Optional[bool],
    ignore_eos: bool,
    timeout: float,
    start_event: asyncio.Event,
    stagger_s: float = 0.0,
) -> HighBatchReqResult:
    """Non-streaming /v1/chat/completions control to isolate server/client SSE overhead."""
    scheme, host, port, prefix = parse_base_url(base_url)
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
    if ignore_eos:
        payload["ignore_eos"] = True

    body_bytes = json.dumps(payload).encode("utf-8")
    req_bytes = (
        f"POST {prefix}/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Accept: application/json\r\n"
        f"Authorization: Bearer {api_key}\r\n"
        f"Content-Length: {len(body_bytes)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body_bytes

    ssl_ctx = True if scheme == "https" else None
    await start_event.wait()
    if stagger_s > 0.0:
        await asyncio.sleep(stagger_s)

    t_start = time.perf_counter()
    writer: Optional[asyncio.StreamWriter] = None
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=ssl_ctx, limit=4 * 1024 * 1024),
            timeout=min(timeout, 60.0),
        )
        sock = writer.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        writer.write(req_bytes)
        await writer.drain()

        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not status_line:
            raise RuntimeError("Empty HTTP status line")
        parts = status_line.decode("latin-1", errors="replace").split(" ", 2)
        status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0
        headers: Dict[str, str] = {}
        while True:
            hline = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if not hline or hline in (b"\r\n", b"\n"):
                break
            if b":" in hline:
                k, v = hline.decode("latin-1", errors="replace").split(":", 1)
                headers[k.strip().lower()] = v.strip()

        raw = await asyncio.wait_for(reader.read(), timeout=timeout)
        if "chunked" in headers.get("transfer-encoding", "").lower():
            raw = _decode_chunked_bytes(raw)
        t_end = time.perf_counter()
        text = raw.decode("utf-8", errors="replace")
        if status != 200:
            return HighBatchReqResult(
                req_idx=req_idx, ok=False, error=f"HTTP {status}: {text[:350]}",
                domain=domain, t_start=t_start, t_end=t_end,
            )
        obj = json.loads(text)
        usage = obj.get("usage") or {}
        usage_prompt = int(usage.get("prompt_tokens") or 0)
        usage_comp = int(usage.get("completion_tokens") or 0)
        usage_provided = usage.get("completion_tokens") is not None
        choices = obj.get("choices") or []
        c0 = choices[0] if choices else {}
        msg = c0.get("message") or {}
        full_text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
        e2e_s = max(1e-6, t_end - t_start)
        return HighBatchReqResult(
            req_idx=req_idx,
            ok=True,
            domain=domain,
            prompt_tokens=usage_prompt,
            completion_tokens=usage_comp,
            usage_provided=usage_provided,
            sse_chunks=1,
            t_start=t_start,
            t_first_token=t_start,
            t_last_token=t_end,
            t_end=t_end,
            ttft_ms=round(e2e_s * 1000.0, 2),
            decode_s=round(e2e_s, 4),
            decode_tok_s=round(usage_comp / e2e_s, 2),
            tpot_ms=round(e2e_s * 1000.0 / max(1, usage_comp), 3),
            finish_reason=c0.get("finish_reason"),
            output_chars=len(full_text),
            degenerate=has_severe_degeneration(full_text),
        )
    except Exception as exc:
        return HighBatchReqResult(
            req_idx=req_idx, ok=False, error=f"{type(exc).__name__}: {exc}",
            domain=domain, t_start=t_start, t_end=time.perf_counter(),
        )
    finally:
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass


async def run_one_sse_request(
    req_idx: int,
    base_url: str,
    model: str,
    domain: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    api_key: str,
    enable_thinking: Optional[bool],
    ignore_eos: bool,
    timeout: float,
    start_event: asyncio.Event,
    stagger_s: float = 0.0,
) -> HighBatchReqResult:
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
    req_bytes = (
        f"POST {prefix}/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Content-Type: application/json\r\n"
        f"Accept: text/event-stream\r\n"
        f"Authorization: Bearer {api_key}\r\n"
        f"Content-Length: {len(body_bytes)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body_bytes

    ssl_ctx = True if scheme == "https" else None

    await start_event.wait()
    if stagger_s > 0.0:
        await asyncio.sleep(stagger_s)

    t_start = time.perf_counter()
    writer: Optional[asyncio.StreamWriter] = None
    t_first: Optional[float] = None
    t_last: Optional[float] = None
    chunk_events: List[Tuple[float, int]] = []
    text_parts: List[str] = []
    usage_prompt = 0
    usage_comp = 0
    usage_provided = False
    finish_reason: Optional[str] = None

    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, ssl=ssl_ctx, limit=1024 * 1024),
            timeout=min(timeout, 60.0),
        )
        sock = writer.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass

        writer.write(req_bytes)
        await writer.drain()

        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not status_line:
            raise RuntimeError("Empty HTTP status line")
        parts = status_line.decode("latin-1", errors="replace").split(" ", 2)
        status = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0

        headers: Dict[str, str] = {}
        while True:
            hline = await asyncio.wait_for(reader.readline(), timeout=timeout)
            if not hline or hline in (b"\r\n", b"\n"):
                break
            if b":" in hline:
                k, v = hline.decode("latin-1", errors="replace").split(":", 1)
                headers[k.strip().lower()] = v.strip()

        chunked = "chunked" in headers.get("transfer-encoding", "").lower()
        cl_raw = headers.get("content-length")
        content_length = int(cl_raw) if (cl_raw and cl_raw.isdigit()) else None

        if status != 200:
            err_chunks = []
            async for raw_line in _iter_http_body_lines(reader, chunked, content_length, timeout=30.0):
                err_chunks.append(raw_line)
                if sum(len(x) for x in err_chunks) > 512:
                    break
            err_msg = b"".join(err_chunks).decode("utf-8", errors="replace")[:350]
            return HighBatchReqResult(
                req_idx=req_idx,
                ok=False,
                error=f"HTTP {status}: {err_msg}",
                domain=domain,
                t_start=t_start,
                t_end=time.perf_counter(),
            )

        async for raw_line in _iter_http_body_lines(reader, chunked, content_length, timeout=timeout):
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":") or not line.startswith("data:"):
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
                usage_comp = int(usage.get("completion_tokens") or 0)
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
                    t_last = now
                    piece = c_txt + r_txt
                    weight = max(1, len(piece.encode("utf-8")))
                    chunk_events.append((now, weight))
                    if piece:
                        text_parts.append(piece)

        t_end = time.perf_counter()
    except Exception as exc:
        return HighBatchReqResult(
            req_idx=req_idx,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            domain=domain,
            t_start=t_start,
            t_end=time.perf_counter(),
        )
    finally:
        if writer is not None:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    if t_first is None:
        return HighBatchReqResult(
            req_idx=req_idx,
            ok=False,
            error="No output tokens received in SSE stream",
            domain=domain,
            t_start=t_start,
            t_end=t_end,
        )

    full_text = "".join(text_parts)
    comp_tokens = usage_comp if (usage_provided and usage_comp > 0) else len(chunk_events)
    t_last_eff = t_last or t_end
    ttft_ms = (t_first - t_start) * 1000.0
    decode_s = max(1e-6, t_last_eff - t_first)
    decode_tok_s = (comp_tokens - 1) / decode_s if comp_tokens > 1 else comp_tokens / max(1e-6, t_end - t_start)
    tpot_ms = (decode_s * 1000.0 / (comp_tokens - 1)) if comp_tokens > 1 else ttft_ms
    itls = [(chunk_events[i][0] - chunk_events[i - 1][0]) * 1000.0 for i in range(1, len(chunk_events))]

    return HighBatchReqResult(
        req_idx=req_idx,
        ok=True,
        domain=domain,
        prompt_tokens=usage_prompt,
        completion_tokens=comp_tokens,
        usage_provided=usage_provided,
        sse_chunks=len(chunk_events),
        t_start=t_start,
        t_first_token=t_first,
        t_last_token=t_last_eff,
        t_end=t_end,
        ttft_ms=round(ttft_ms, 2),
        decode_s=round(decode_s, 4),
        decode_tok_s=round(decode_tok_s, 2),
        tpot_ms=round(tpot_ms, 3),
        chunk_itl_p50_ms=round(percentile(itls, 50), 3),
        chunk_itl_p95_ms=round(percentile(itls, 95), 3),
        chunk_itl_p99_ms=round(percentile(itls, 99), 3),
        finish_reason=finish_reason,
        output_chars=len(full_text),
        degenerate=has_severe_degeneration(full_text),
        _chunk_events=chunk_events,
    )


# ---------------------------------------------------------------------------
# Prometheus & GPU Telemetry Sampler (runs concurrently during each batch)
# ---------------------------------------------------------------------------
_PROM_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+eE0-9.]+)")
_PROM_KEYS = (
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
    "num_running_reqs",
    "num_queue_reqs",
)


def parse_prom_text(text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name = m.group(1)
        if any(k in name for k in _PROM_KEYS):
            try:
                val = float(m.group(3))
            except ValueError:
                continue
            out[name] = out.get(name, 0.0) + val
    return out


def _get_prom_counter(d: Dict[str, float], substr: str) -> Optional[float]:
    for k, v in d.items():
        if substr in k:
            return v
    return None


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
            out = subprocess.check_output(["bash", "-lc", gpu_cmd], text=True, stderr=subprocess.DEVNULL, timeout=10)
        elif telemetry_mode.startswith("ssh:"):
            ctl_sock = telemetry_mode.split(":", 1)[1]
            out = subprocess.check_output(
                ["ssh", "-S", ctl_sock, "root@colab", gpu_cmd],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=15,
            )
        elif telemetry_mode.startswith("colab:"):
            session = telemetry_mode.split(":", 1)[1]
            out = subprocess.check_output(
                ["colab", "exec", "-s", session, "--", "bash", "-lc", gpu_cmd],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=20,
            )
        else:
            return None
    except Exception:
        return None

    snap: Dict[str, Any] = {"t": time.perf_counter()}
    for line in out.strip().splitlines():
        line = line.strip()
        if line.startswith("MEM "):
            parts = line.split()
            if len(parts) >= 4:
                snap["ram_total_mb"] = int(parts[1])
                snap["ram_used_mb"] = int(parts[2])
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
    return snap if len(snap) > 1 else None


class BatchTelemetryCollector:
    """Collects GPU snapshots (thread) + 1 Hz Prometheus counters (async task) during one batch."""

    def __init__(self, base_url: str, telemetry_mode: str, interval_s: float = 1.0):
        self.base_url = base_url
        self.telemetry_mode = telemetry_mode
        self.interval_s = interval_s
        self.gpu_samples: List[Dict[str, Any]] = []
        self.prom_samples: List[Tuple[float, Dict[str, float]]] = []
        self._stop_thr = threading.Event()
        self._thr: Optional[threading.Thread] = None
        self._prom_task: Optional[asyncio.Task] = None
        self._stop_prom = False

    def start(self) -> None:
        if self.telemetry_mode != "none":
            interval = max(self.interval_s, 3.0) if self.telemetry_mode.startswith("colab:") else self.interval_s

            def _gpu_loop() -> None:
                while not self._stop_thr.is_set():
                    snap = query_gpu_snapshot(self.telemetry_mode)
                    if snap:
                        self.gpu_samples.append(snap)
                    self._stop_thr.wait(interval)

            self._thr = threading.Thread(target=_gpu_loop, daemon=True)
            self._thr.start()

        self._prom_task = asyncio.create_task(self._prom_loop())

    async def _prom_loop(self) -> None:
        while not self._stop_prom:
            try:
                status, text = await async_http_get(self.base_url, "/metrics", timeout=4.0)
                if status == 200:
                    self.prom_samples.append((time.perf_counter(), parse_prom_text(text)))
            except Exception:
                pass
            await asyncio.sleep(self.interval_s)

    async def stop(self) -> Tuple[Dict[str, Any], List[Tuple[float, Dict[str, float]]]]:
        self._stop_prom = True
        if self._prom_task is not None:
            self._prom_task.cancel()
            try:
                await self._prom_task
            except asyncio.CancelledError:
                pass
        self._stop_thr.set()
        if self._thr is not None:
            self._thr.join(timeout=5.0)
        if not self.gpu_samples and self.telemetry_mode != "none":
            snap = query_gpu_snapshot(self.telemetry_mode)
            if snap:
                self.gpu_samples.append(snap)

        gpu_summary: Dict[str, Any] = {}
        if self.gpu_samples:
            vrams = [s["vram_used_mib"] for s in self.gpu_samples if s.get("vram_used_mib") is not None]
            utils = [s["gpu_util_pct"] for s in self.gpu_samples if s.get("gpu_util_pct") is not None]
            mutils = [s["mem_util_pct"] for s in self.gpu_samples if s.get("mem_util_pct") is not None]
            powers = [s["power_w"] for s in self.gpu_samples if s.get("power_w") is not None]
            rams = [s["ram_used_mb"] for s in self.gpu_samples if s.get("ram_used_mb") is not None]
            last = self.gpu_samples[-1]
            gpu_summary = {
                "gpu_name": last.get("gpu_name"),
                "vram_total_mib": last.get("vram_total_mib"),
                "vram_peak_mib": max(vrams) if vrams else None,
                "vram_steady_mib": round(statistics.median(vrams), 1) if vrams else None,
                "gpu_util_mean_pct": round(statistics.mean(utils), 1) if utils else None,
                "gpu_util_peak_pct": max(utils) if utils else None,
                "mem_util_mean_pct": round(statistics.mean(mutils), 1) if mutils else None,
                "power_mean_w": round(statistics.mean(powers), 1) if powers else None,
                "power_peak_w": max(powers) if powers else None,
                "ram_peak_mb": max(rams) if rams else None,
                "samples": len(self.gpu_samples),
            }
        return gpu_summary, self.prom_samples


def compute_steady_state_client_tok_s(
    ok_runs: List[HighBatchReqResult],
    lo_pct: float = 95.0,
    hi_pct: float = 5.0,
) -> Tuple[float, float, float]:
    """
    Compute exact, boundary-bias-free steady-state decode tok/s strictly inside
    the full-concurrency overlap window [percentile(t_first, lo_pct), percentile(t_last, hi_pct)].

    Prefill produces the first token at t_0; the remaining (completion_tokens - 1)
    decode tokens are distributed proportionally by UTF-8 byte weight across the
    inter-chunk decode intervals [t_{i-1}, t_i] (i = 1..k-1) and integrated by exact
    time overlap with [t0, t1].
    Returns (steady_tok_s, window_s, window_tokens).
    """
    if not ok_runs:
        return 0.0, 0.0, 0.0
    t0 = percentile([r.t_first_token for r in ok_runs], lo_pct)
    t1 = percentile([r.t_last_token for r in ok_runs], hi_pct)
    if t1 <= t0 + 0.05:
        t0 = percentile([r.t_first_token for r in ok_runs], 75.0)
        t1 = percentile([r.t_last_token for r in ok_runs], 25.0)
    if t1 <= t0 + 0.05:
        return 0.0, 0.0, 0.0

    tok_in_window = 0.0
    for r in ok_runs:
        ev = r._chunk_events
        if len(ev) < 2 or r.completion_tokens <= 1:
            continue
        decode_toks = float(r.completion_tokens - 1)
        total_w = float(sum(w for _, w in ev[1:]))
        if total_w <= 0.0:
            continue
        for i in range(1, len(ev)):
            a_t = ev[i - 1][0]
            b_t = ev[i][0]
            w_i = ev[i][1]
            if b_t <= t0 or a_t >= t1:
                continue
            dt_i = b_t - a_t
            if dt_i <= 1e-9:
                if t0 <= b_t <= t1:
                    tok_in_window += decode_toks * (w_i / total_w)
            else:
                ov = max(0.0, min(b_t, t1) - max(a_t, t0))
                tok_in_window += decode_toks * (w_i / total_w) * (ov / dt_i)

    win_s = t1 - t0
    return tok_in_window / win_s, win_s, tok_in_window


def summarize_prometheus_series(
    prom_before: Dict[str, float],
    prom_after: Dict[str, float],
    series: List[Tuple[float, Dict[str, float]]],
    batch_size: int,
    t_win_start: float,
    t_win_end: float,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    # Prefix cache hit rate delta
    for pfx in ("sglang:", "vllm:", ""):
        hk = f"{pfx}prefix_cache_hits_total"
        qk = f"{pfx}prefix_cache_queries_total"
        if hk in prom_after and qk in prom_after:
            dh = prom_after[hk] - prom_before.get(hk, 0.0)
            dq = prom_after[qk] - prom_before.get(qk, 0.0)
            if dq > 0:
                out["prefix_cache_hit_rate"] = round(dh / dq, 4)
        dk = f"{pfx}spec_decode_num_drafts_total"
        dtk = f"{pfx}spec_decode_num_draft_tokens_total"
        ak = f"{pfx}spec_decode_num_accepted_tokens_total"
        if dk in prom_after and dtk in prom_after and ak in prom_after:
            dd = prom_after[dk] - prom_before.get(dk, 0.0)
            ddt = prom_after[dtk] - prom_before.get(dtk, 0.0)
            da = prom_after[ak] - prom_before.get(ak, 0.0)
            if dd > 0:
                out["spec_mean_accepted_len"] = round(1.0 + da / dd, 3)
                out["spec_acceptance_rate"] = round(da / max(1.0, ddt), 4)

    # SGLang gauges + peak queue/KV metrics across the series
    all_snaps = [m for _, m in series] + ([prom_after] if prom_after else [])
    running_vals = [
        v for m in all_snaps
        for k, v in m.items()
        if "num_running_reqs" in k or "num_requests_running" in k
    ]
    waiting_vals = [
        v for m in all_snaps
        for k, v in m.items()
        if "num_queue_reqs" in k or "num_requests_waiting" in k
    ]
    kv_vals = [
        v for m in all_snaps
        for k, v in m.items()
        if "token_usage" in k or "kv_cache_usage_perc" in k or "gpu_cache_usage_perc" in k
    ]
    gen_gauge_vals = [
        v for m in all_snaps
        for k, v in m.items()
        if "gen_throughput" in k and v > 0
    ]
    al_vals = [
        v for m in all_snaps
        for k, v in m.items()
        if "spec_accept_length" in k and v > 0
    ]
    ar_vals = [
        v for m in all_snaps
        for k, v in m.items()
        if "spec_accept_rate" in k and v > 0
    ]

    if running_vals:
        out["max_running_reqs_observed"] = round(max(running_vals), 1)
    if waiting_vals:
        out["max_waiting_reqs_observed"] = round(max(waiting_vals), 1)
    if kv_vals:
        out["peak_kv_usage"] = round(max(kv_vals), 4)
    if gen_gauge_vals:
        out["sglang_gen_throughput_peak"] = round(max(gen_gauge_vals), 1)
        out["sglang_gen_throughput_median"] = round(statistics.median(gen_gauge_vals), 1)
    if al_vals and "spec_mean_accepted_len" not in out:
        out["sglang_spec_accept_length"] = round(al_vals[-1], 3)
    if ar_vals and "spec_acceptance_rate" not in out:
        out["sglang_spec_accept_rate"] = round(ar_vals[-1], 4)

    # Server-side counter derivative delta(generation_tokens_total)/dt
    gen_pts: List[Tuple[float, float]] = []
    for ts, m in series:
        gt = _get_prom_counter(m, "generation_tokens_total")
        if gt is not None:
            gen_pts.append((ts, gt))

    if len(gen_pts) >= 2:
        # Pairwise instantaneous rates (skipping <0.4s jitter)
        rates_all: List[float] = []
        rates_steady: List[float] = []
        for i in range(1, len(gen_pts)):
            dt_s = gen_pts[i][0] - gen_pts[i - 1][0]
            dg = gen_pts[i][1] - gen_pts[i - 1][1]
            if dt_s >= 0.4 and dg > 0:
                rate = dg / dt_s
                rates_all.append(rate)
                mid_t = 0.5 * (gen_pts[i][0] + gen_pts[i - 1][0])
                if t_win_start <= mid_t <= t_win_end:
                    rates_steady.append(rate)
        if rates_all:
            out["prom_peak_gen_tok_s"] = round(max(rates_all), 2)
        if rates_steady:
            out["prom_steady_tok_s"] = round(statistics.median(rates_steady), 2)
        elif len(gen_pts) >= 2:
            # Overall span inside window if points span [t_win_start, t_win_end]
            in_pts = [p for p in gen_pts if t_win_start <= p[0] <= t_win_end]
            if len(in_pts) >= 2 and (in_pts[-1][0] - in_pts[0][0]) > 0.5:
                out["prom_steady_tok_s"] = round(
                    (in_pts[-1][1] - in_pts[0][1]) / (in_pts[-1][0] - in_pts[0][0]), 2
                )

    return out


async def discover_model(base_url: str, api_key: str) -> str:
    status, text = await async_http_get(base_url, "/models", timeout=15.0)
    if status != 200:
        raise RuntimeError(f"GET /models failed ({status}): {text[:300]}")
    data = json.loads(text)
    models = data.get("data", [])
    if not models:
        raise RuntimeError(f"No models in /models: {text[:300]}")
    return models[0]["id"]


async def run_single_batch(
    base_url: str,
    model: str,
    batch_size: int,
    workload: str,
    batch_prompt_tokens: int,
    max_tokens: int,
    temperature: float,
    api_key: str,
    enable_thinking: Optional[bool],
    ignore_eos: bool,
    timeout: float,
    stagger_ms: float,
    telemetry_mode: str,
    seed: int,
    run_nonce: str,
    stream: bool = True,
) -> Dict[str, Any]:
    rng = random.Random(seed + batch_size * 37 + (100000 if workload == "realistic" else 0))
    prompts: List[Tuple[str, str]] = []
    for idx in range(batch_size):
        if workload == "realistic":
            prompts.append(build_realistic_prompt(idx, rng, f"{run_nonce}-b{batch_size}"))
        else:
            prompts.append(build_synthetic_prompt(idx, batch_prompt_tokens, rng, f"{run_nonce}-b{batch_size}"))

    # Baseline Prometheus snapshot
    status_b, text_b = await async_http_get(base_url, "/metrics", timeout=5.0)
    prom_before = parse_prom_text(text_b) if status_b == 200 else {}

    collector = BatchTelemetryCollector(base_url, telemetry_mode, interval_s=1.0)
    collector.start()

    start_event = asyncio.Event()
    runner_fn = run_one_sse_request if stream else run_one_nonstream_request
    tasks = [
        asyncio.create_task(
            runner_fn(
                req_idx=idx,
                base_url=base_url,
                model=model,
                domain=dom,
                prompt=p,
                max_tokens=max_tokens,
                temperature=temperature,
                api_key=api_key,
                enable_thinking=enable_thinking,
                ignore_eos=ignore_eos,
                timeout=timeout,
                start_event=start_event,
                stagger_s=(idx * stagger_ms / 1000.0) if stagger_ms > 0 else 0.0,
            )
        )
        for idx, (dom, p) in enumerate(prompts)
    ]

    # Yield once so all tasks reach start_event.wait(), then release simultaneously
    await asyncio.sleep(0.05)
    wall_t0 = time.perf_counter()
    start_event.set()
    runs: List[HighBatchReqResult] = await asyncio.gather(*tasks)
    wall_t1 = time.perf_counter()

    gpu_summary, prom_series = await collector.stop()
    status_a, text_a = await async_http_get(base_url, "/metrics", timeout=5.0)
    prom_after = parse_prom_text(text_a) if status_a == 200 else {}

    ok_runs = [r for r in runs if r.ok]
    total_in = sum(r.prompt_tokens for r in ok_runs)
    total_out = sum(r.completion_tokens for r in ok_runs)
    usage_ok = sum(1 for r in ok_runs if r.usage_provided)
    degen_cnt = sum(1 for r in ok_runs if r.degenerate)

    if ok_runs:
        t_req_start = min(r.t_start for r in ok_runs)
        t_req_end = max(r.t_end for r in ok_runs)
        t_first_any = min(r.t_first_token for r in ok_runs)
        wall_s = max(1e-6, t_req_end - t_req_start)
        decode_window_s = max(1e-6, t_req_end - t_first_any)
        agg_out_tok_s = total_out / wall_s
        agg_dec_tok_s = total_out / decode_window_s
        steady_tok_s, steady_win_s, steady_win_toks = compute_steady_state_client_tok_s(ok_runs, 95.0, 5.0)
        strict_steady_tok_s, strict_win_s, _ = compute_steady_state_client_tok_s(ok_runs, 100.0, 0.0)
        t_win_start = percentile([r.t_first_token for r in ok_runs], 95.0)
        t_win_end = percentile([r.t_last_token for r in ok_runs], 5.0)
    else:
        wall_s = wall_t1 - wall_t0
        decode_window_s = wall_s
        agg_out_tok_s = 0.0
        agg_dec_tok_s = 0.0
        steady_tok_s = 0.0
        steady_win_s = 0.0
        steady_win_toks = 0.0
        strict_steady_tok_s = 0.0
        strict_win_s = 0.0
        t_win_start = wall_t0
        t_win_end = wall_t1

    prom_summary = summarize_prometheus_series(
        prom_before, prom_after, prom_series, batch_size, t_win_start, t_win_end
    )

    finish_counts: Dict[str, int] = {}
    for r in ok_runs:
        fr = str(r.finish_reason or "unknown")
        finish_counts[fr] = finish_counts.get(fr, 0) + 1

    # Free per-chunk memory right after computing steady-state metrics
    for r in runs:
        r._chunk_events.clear()

    summary: Dict[str, Any] = {
        "workload": workload,
        "batch_size": batch_size,
        "num_ok": len(ok_runs),
        "success_rate": round(len(ok_runs) / max(1, batch_size), 4),
        "usage_provided_count": usage_ok,
        "usage_all_authoritative": (usage_ok == len(ok_runs) and len(ok_runs) > 0),
        "total_prompt_tokens": total_in,
        "total_completion_tokens": total_out,
        "avg_prompt_tokens": round(total_in / max(1, len(ok_runs)), 1),
        "avg_completion_tokens": round(total_out / max(1, len(ok_runs)), 1),
        "min_completion_tokens": min((r.completion_tokens for r in ok_runs), default=0),
        "wall_s": round(wall_s, 3),
        "decode_window_s": round(decode_window_s, 3),
        "agg_output_tok_s": round(agg_out_tok_s, 2),
        "agg_decode_tok_s": round(agg_dec_tok_s, 2),
        "steady_state_decode_tok_s": round(steady_tok_s, 2),
        "steady_state_window_s": round(steady_win_s, 3),
        "steady_state_window_tokens": round(steady_win_toks, 1),
        "strict_overlap_decode_tok_s": round(strict_steady_tok_s, 2),
        "strict_overlap_window_s": round(strict_win_s, 3),
        "per_req_decode_tok_s_mean": round(statistics.mean(r.decode_tok_s for r in ok_runs), 2) if ok_runs else 0.0,
        "per_req_decode_tok_s_p50": round(statistics.median(r.decode_tok_s for r in ok_runs), 2) if ok_runs else 0.0,
        "ttft_ms_p50": round(percentile([r.ttft_ms for r in ok_runs], 50), 2) if ok_runs else 0.0,
        "ttft_ms_p95": round(percentile([r.ttft_ms for r in ok_runs], 95), 2) if ok_runs else 0.0,
        "ttft_ms_p99": round(percentile([r.ttft_ms for r in ok_runs], 99), 2) if ok_runs else 0.0,
        "tpot_ms_p50": round(percentile([r.tpot_ms for r in ok_runs], 50), 3) if ok_runs else 0.0,
        "tpot_ms_p95": round(percentile([r.tpot_ms for r in ok_runs], 95), 3) if ok_runs else 0.0,
        "chunk_itl_p50_ms": round(percentile([r.chunk_itl_p50_ms for r in ok_runs], 50), 3) if ok_runs else 0.0,
        "chunk_itl_p95_ms": round(percentile([r.chunk_itl_p95_ms for r in ok_runs], 95), 3) if ok_runs else 0.0,
        "chunk_itl_p99_ms": round(percentile([r.chunk_itl_p99_ms for r in ok_runs], 99), 3) if ok_runs else 0.0,
        "finish_reasons": finish_counts,
        "degenerate_outputs": degen_cnt,
        "telemetry": gpu_summary,
        "prometheus": prom_summary,
        "errors": [r.error for r in runs if not r.ok][:10],
    }

    prom_st = prom_summary.get("prom_steady_tok_s") or prom_summary.get("sglang_gen_throughput_peak")
    vram_pk = gpu_summary.get("vram_peak_mib")
    pwr_pk = gpu_summary.get("power_peak_w")
    util_m = gpu_summary.get("gpu_util_mean_pct")
    al = prom_summary.get("spec_mean_accepted_len") or prom_summary.get("sglang_spec_accept_length")
    pc = prom_summary.get("prefix_cache_hit_rate")

    extra_bits = []
    if prom_st is not None:
        extra_bits.append(f"prom_steady={prom_st:.0f}")
    if al is not None:
        extra_bits.append(f"AL={al:.2f}")
    if pc is not None:
        extra_bits.append(f"cache={pc * 100:.1f}%")
    if vram_pk is not None:
        extra_bits.append(f"VRAM={vram_pk:.0f}MiB")
    if pwr_pk is not None:
        extra_bits.append(f"pwr={pwr_pk:.0f}W")
    if util_m is not None:
        extra_bits.append(f"gpu={util_m:.0f}%")
    if not summary["usage_all_authoritative"]:
        extra_bits.append(f"WARN_USAGE={usage_ok}/{len(ok_runs)}")
    if degen_cnt > 0:
        extra_bits.append(f"WARN_DEGEN={degen_cnt}")

    print(
        f"  [{workload:9s} B={batch_size:3d}] ok={len(ok_runs):3d}/{batch_size:<3d} | "
        f"agg_wall={summary['agg_output_tok_s']:7.1f} | "
        f"agg_dec={summary['agg_decode_tok_s']:7.1f} | "
        f"steady={summary['steady_state_decode_tok_s']:7.1f} tok/s | "
        f"per_req={summary['per_req_decode_tok_s_mean']:5.1f} | "
        f"TTFT p50/p95={summary['ttft_ms_p50']:6.0f}/{summary['ttft_ms_p95']:6.0f}ms | "
        f"ITL p95={summary['chunk_itl_p95_ms']:5.1f}ms | tok={total_out}"
        + (f" | {' '.join(extra_bits)}" if extra_bits else ""),
        flush=True,
    )
    return summary


async def async_main(args: argparse.Namespace) -> int:
    # Ensure open file descriptor limit comfortably supports B=512+ sockets
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target_fd = max(4096, max(args.batch_sizes) * 4 + 256)
        if soft < target_fd:
            resource.setrlimit(resource.RLIMIT_NOFILE, (min(target_fd, hard), hard))
    except Exception:
        pass

    enable_thinking: Optional[bool] = (
        False if args.thinking == "off" else (True if args.thinking == "on" else None)
    )
    model = args.model or await discover_model(args.base_url, args.api_key)
    run_id = (
        f"hb_{re.sub(r'[^a-zA-Z0-9_-]+', '_', args.label)}_"
        f"{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    run_nonce = uuid.uuid4().hex[:8]

    print("=== Zero-Cheat High-Concurrency Stress Benchmark (B=64..512+) ===", flush=True)
    print(f"Run ID    : {run_id}", flush=True)
    print(f"Endpoint  : {args.base_url} | Model: {model}", flush=True)
    print(
        f"Config    : batches={args.batch_sizes}, workload={args.workload}, "
        f"max_tokens={args.max_tokens}, temp={args.temperature}, "
        f"thinking={args.thinking}, ignore_eos={args.ignore_eos}, stagger_ms={args.stagger_ms}",
        flush=True,
    )

    if args.warmup > 0:
        print(f"Warming up ({args.warmup} concurrent fresh requests)...", flush=True)
        w_rng = random.Random(args.seed + 1337)
        w_ev = asyncio.Event()
        w_tasks = [
            asyncio.create_task(
                run_one_sse_request(
                    req_idx=i,
                    base_url=args.base_url,
                    model=model,
                    domain="warmup",
                    prompt=build_realistic_prompt(i, w_rng, f"warmup-{run_nonce}")[1],
                    max_tokens=64,
                    temperature=args.temperature,
                    api_key=args.api_key,
                    enable_thinking=enable_thinking,
                    ignore_eos=False,
                    timeout=180.0,
                    start_event=w_ev,
                )
            )
            for i in range(args.warmup)
        ]
        await asyncio.sleep(0.02)
        w_ev.set()
        w_res = await asyncio.gather(*w_tasks)
        w_ok = sum(1 for r in w_res if r.ok)
        print(f"  Warmup complete: {w_ok}/{args.warmup} OK", flush=True)

    workloads = ["realistic", "synthetic"] if args.workload == "both" else [args.workload]
    modes = ["stream", "nonstream"] if args.mode == "both" else [args.mode]
    all_results: Dict[str, Dict[str, Any]] = {}

    for wl in workloads:
        for md in modes:
            key = wl if len(modes) == 1 else f"{wl}_{md}"
            print(f"\n--- High-Concurrency Sweep ({key}, 0% Prefix Cache) ---", flush=True)
            wl_res: Dict[str, Any] = {}
            for b in args.batch_sizes:
                res = await run_single_batch(
                    base_url=args.base_url,
                    model=model,
                    batch_size=b,
                    workload=wl,
                    batch_prompt_tokens=args.batch_prompt_tokens,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    api_key=args.api_key,
                    enable_thinking=enable_thinking,
                    ignore_eos=args.ignore_eos,
                    timeout=args.timeout,
                    stagger_ms=args.stagger_ms,
                    telemetry_mode=args.telemetry,
                    seed=args.seed,
                    run_nonce=run_nonce,
                    stream=(md == "stream"),
                )
                wl_res[str(b)] = res
                if args.cooldown_s > 0 and b != args.batch_sizes[-1]:
                    await asyncio.sleep(args.cooldown_s)
            all_results[key] = wl_res

    # Build concise peak headline across workloads & batch sizes
    peak_agg_wall = (0.0, "", 0)
    peak_agg_dec = (0.0, "", 0)
    peak_steady = (0.0, "", 0)
    for wl, wl_map in all_results.items():
        for b_str, s in wl_map.items():
            if s["success_rate"] < 0.95:
                continue
            if s["agg_output_tok_s"] > peak_agg_wall[0]:
                peak_agg_wall = (s["agg_output_tok_s"], wl, int(b_str))
            if s["agg_decode_tok_s"] > peak_agg_dec[0]:
                peak_agg_dec = (s["agg_decode_tok_s"], wl, int(b_str))
            if s["steady_state_decode_tok_s"] > peak_steady[0]:
                peak_steady = (s["steady_state_decode_tok_s"], wl, int(b_str))

    report = {
        "run_id": run_id,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "label": args.label,
        "notes": args.notes,
        "endpoint": args.base_url,
        "model": model,
        "config": {
            "batch_sizes": args.batch_sizes,
            "workload": args.workload,
            "batch_prompt_tokens": args.batch_prompt_tokens,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "thinking": args.thinking,
            "ignore_eos": args.ignore_eos,
            "stagger_ms": args.stagger_ms,
            "seed": args.seed,
        },
        "peaks": {
            "agg_output_tok_s": {"value": peak_agg_wall[0], "workload": peak_agg_wall[1], "batch_size": peak_agg_wall[2]},
            "agg_decode_tok_s": {"value": peak_agg_dec[0], "workload": peak_agg_dec[1], "batch_size": peak_agg_dec[2]},
            "steady_state_decode_tok_s": {"value": peak_steady[0], "workload": peak_steady[1], "batch_size": peak_steady[2]},
        },
        "results": all_results,
    }

    if args.out_json:
        out_path = Path(args.out_json)
    else:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{run_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== HIGH-CONCURRENCY PEAK SUMMARY ===", flush=True)
    print(json.dumps(report["peaks"], indent=2, ensure_ascii=False), flush=True)
    print(f"Saved report -> {out_path}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-cheat high-concurrency stress benchmark (B=64..512+)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8001/v1", help="OpenAI API base URL")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", default="", help="Model ID (auto-discovered from /v1/models if omitted)")
    ap.add_argument("--label", default="trackb", help="Run label")
    ap.add_argument("--notes", default="", help="Engine/config notes")
    ap.add_argument("--batch-sizes", default="64,128,192,256,384,512", help="Comma-separated concurrent batch sizes")
    ap.add_argument("--workload", choices=["realistic", "synthetic", "both"], default="realistic")
    ap.add_argument("--mode", choices=["stream", "nonstream", "both"], default="stream", help="SSE stream vs non-streaming control to isolate host/SSE overhead")
    ap.add_argument("--batch-prompt-tokens", type=int, default=512, help="Target prompt tokens for synthetic workload")
    ap.add_argument("--max-tokens", type=int, default=512, help="Max completion tokens per request")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--thinking", choices=["off", "on", "default"], default="off")
    ap.add_argument("--ignore-eos", action="store_true", help="Pass ignore_eos=true (logged clearly)")
    ap.add_argument("--stagger-ms", type=float, default=0.0, help="Optional inter-request arrival stagger in ms (0=burst)")
    ap.add_argument("--warmup", type=int, default=8, help="Concurrent warmup requests")
    ap.add_argument("--cooldown-s", type=float, default=2.0, help="Pause between batch sizes to drain queues")
    ap.add_argument("--timeout", type=float, default=600.0, help="Per-request timeout seconds")
    ap.add_argument("--telemetry", default="local", help="GPU telemetry: none | local | ssh:<ctl_sock> | colab:<session>")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="experiments_b/results", help="Output directory for JSON reports")
    ap.add_argument("--out-json", default="", help="Explicit output JSON path (overrides --out-dir)")
    args = ap.parse_args()

    args.batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    if not args.batch_sizes:
        print("Error: --batch-sizes cannot be empty", file=sys.stderr)
        return 2
    return asyncio.run(async_main(args))


if __name__ == "__main__":
    sys.exit(main())
