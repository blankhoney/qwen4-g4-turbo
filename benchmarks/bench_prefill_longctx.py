#!/usr/bin/env python3
"""
Zero-cheat Prefill (P3), Concurrent Long-Context (P5), and Tail-Latency /
Continuous-Arrival (P2) Benchmark for OpenAI-compatible LLM servers
(SGLang / vLLM), runnable locally on GPU hosts or over SSH tunnels.

Design & Anti-Cheat Guarantees:
  1. Pure Python stdlib asyncio HTTP/1.1 streaming SSE client (TCP_NODELAY=1,
     no urllib/requests proxy leakage, auto RLIMIT_NOFILE bump for B=896+).
  2. Zero prefix-cache cheating: unique cryptographic run nonce + per-request
     UUID + randomized technical prose/code/math templates; verifies Prometheus
     prefix-cache hit deltas on every fresh scenario.
  3. Live 1-shot tokenizer calibration: probes exact tokens/line from server
     `usage.prompt_tokens` so 8K/24K/32K/64K/116K targets land within ~2% and
     never accidentally overflow `max_model_len`.
  4. Authoritative token accounting via `stream_options.include_usage=True`
     (loudly flags any response missing usage counts).
  5. Uncontaminated P3 TTFT: defaults to `max_tokens=1` for pure prefill sweeps
     so server `--stream-interval` never adds decode delay into TTFT.
  6. Three complementary Round 4 pillars:
       - P3: single & batched prefill (`8K, 32K, 64K, 116K`, `4x8K`, and skewed
             `[24576, 2730, 2730, 2729]` straggler batch for GDN CP dispatch).
       - P5: concurrent long-context (`B=16/32/64 x 8K/32K`, plus optional
             multi-turn prefix-extend mode).
       - P2: high-batch burst (`B=256/512/896`) wall-vs-steady forensic split
             (prefill ramp + steady window + drain tail) AND continuous closed-
             loop saturation (`wall/steady` + `p50/p95/p99 ITL` under live
             prefill-decode interference).
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import math
import random
import re
import resource
import socket
import statistics
import subprocess
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Prompt corpora (high-entropy EN + ZH + Code + Math, zero repetition collapse)
# ---------------------------------------------------------------------------
REALISTIC_TEMPLATES = [
    (
        "math_en",
        "Solve step by step and verify your arithmetic: A high-speed train covers {a} km at {b} km/h, "
        "pauses for {c} minutes, then covers {d} km at {e} km/h. Compute total travel time, overall "
        "average speed, and relative energy cost if aerodynamic drag scales with v^2.",
    ),
    (
        "code_py",
        "Write a clean, well-typed Python implementation of a {struct_name} supporting insert, delete, "
        "range query over keys up to {kmax}, and JSON serialization. Include unit tests and complexity analysis.",
    ),
    (
        "code_cpp",
        "Write a modern C++20 header-only ring buffer class named `RingQueue{tag}` with capacity {cap}, "
        "lock-free SPSC atomics using acquire/release ordering, and a microbenchmark harness.",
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
        "请深入对比现代 GPU 推理框架中 PagedAttention、FlashAttention 与稀疏注意力在第 {a} 代架构上的"
        "显存访问模式、长上下文（{cap}K tokens）延迟表现及工程实现要点。",
    ),
    (
        "en_sys",
        "Explain in depth how a Linux kernel eBPF packet filter processes {cap} million packets per second via XDP, "
        "covering zero-copy DMA rings, verifier bounds checks, per-CPU maps, and cache-line alignment.",
    ),
    (
        "json_api",
        "Design a complete OpenAPI 3.1 JSON specification and Python FastAPI router for a distributed job queue "
        "service named `JobMesh-{tag}` supporting batch submission up to {cap} items, idempotency keys, and replay.",
    ),
]

LONGCTX_QUESTIONS = [
    (
        "systems_analysis",
        "Ignoring the archival telemetry log above, provide a thorough systems engineering analysis of "
        "chunked prefill, sparse attention indexing, and memory-bandwidth roofline tradeoffs on modern GPUs.",
    ),
    (
        "coding",
        "Ignoring the archival telemetry log above, write a complete, well-typed Python implementation of an "
        "in-memory LSM-tree key-value store with WAL, memtable flush, bloom-filtered SSTable compaction, and range scans.",
    ),
    (
        "zh_systems",
        "忽略以上诊断日志，请用详尽、严谨的中文分析大语言模型长上下文推理中的连续批处理、KV Cache 量化、"
        "稀疏索引选择与投机解码的延迟与吞吐权衡，并给出关键计算公式。",
    ),
    (
        "distributed_proof",
        "Ignoring the archival telemetry log above, design a Byzantine fault-tolerant consensus protocol under "
        "partial synchrony with linear view-change complexity, deriving safety and liveness invariants step by step.",
    ),
]

_PROSE_TEMPLATES = [
    "Epoch {i}: cluster node {s} processed {c} tensor shards at {v:.4f} GB/s with queue slack {w:.3f} ms in region {r}.",
    "Audit {i}: storage engine {s} compacted {c} WAL segments; checksum residual {v:.5f}, p99 sync {w:.3f} ms on rack {r}.",
    "Trace {i}: compiler pass {s} fused {c} IR ops achieving {v:.2f}% occupancy and {w:.3f} KB shared memory in block {r}.",
    "Metric {i}: router {s} dispatched {c} RPC frames with jitter {v:.4f} ms and tail budget {w:.3f} ms across zone {r}.",
    "Snapshot {i}: thermal sensor {s} logged {v:.3f} C at {c} MHz clock and {w:.2f} W board draw on slot {r}.",
    "Checkpoint {i}: scheduler {s} drained {c} active streams with drift {v:.5f} and memory headroom {w:.2f} GiB in pool {r}.",
    "Digest {i}: kernel {s} retired {c} warps at {v:.2f}% L2 hit ratio and {w:.3f} ms launch latency on device {r}.",
    "Record {i}: indexer {s} scored {c} compressed blocks with mean margin {v:.4f} and cutoff {w:.4f} in shard {r}.",
]

_REGIONS = ("us-west", "eu-central", "ap-east", "us-east", "eu-north", "ap-south")


def build_short_realistic_prompt(
    idx: int, rng: random.Random, run_nonce: str
) -> Tuple[str, str]:
    domain, tpl = REALISTIC_TEMPLATES[idx % len(REALISTIC_TEMPLATES)]
    structs = (
        "SegmentTree",
        "FenwickTree",
        "SkipList",
        "Treap",
        "RedBlackTree",
        "BPlusTree",
        "IntervalTree",
        "RadixTrie",
    )
    tag = rng.randint(100, 999)
    body = tpl.format(
        a=rng.randint(120, 480),
        b=rng.randint(60, 140),
        c=rng.randint(10, 45),
        d=rng.randint(150, 520),
        e=rng.randint(70, 160),
        f=rng.randint(4, 18),
        cap=rng.choice((64, 128, 256, 512, 1024, 2048)),
        tag=tag,
        kmax=rng.randint(10000, 999999),
        struct_name=f"{structs[rng.randrange(len(structs))]}{tag}",
        target=rng.randint(800, 3500),
    )
    prompt = f"[Task #{idx + 1}-{run_nonce}-{uuid.uuid4().hex[:8]}] {body}"
    return domain, prompt


def _generate_prose_lines(n_lines: int, rng: random.Random, start_idx: int = 0) -> str:
    n_tpl = len(_PROSE_TEMPLATES)
    n_reg = len(_REGIONS)
    lines = [
        _PROSE_TEMPLATES[(start_idx + i) % n_tpl].format(
            i=start_idx + i,
            s=f"N{rng.randint(100, 9999)}",
            c=rng.randint(1000, 9999999),
            v=rng.uniform(0.01, 999.99),
            w=rng.uniform(0.01, 250.0),
            r=_REGIONS[rng.randrange(n_reg)],
        )
        for i in range(n_lines)
    ]
    return "\n".join(lines)


def build_calibrated_long_prompt(
    idx: int,
    target_tokens: int,
    tokens_per_line: float,
    overhead_tokens: float,
    rng: random.Random,
    run_nonce: str,
    max_safe_tokens: Optional[int] = None,
) -> Tuple[str, str]:
    """Generate a guaranteed cache-busted prompt matching target_tokens within ~2%."""
    eff_target = target_tokens
    if max_safe_tokens is not None and eff_target > max_safe_tokens:
        eff_target = max_safe_tokens
    domain, question = LONGCTX_QUESTIONS[idx % len(LONGCTX_QUESTIONS)]
    header = (
        f"[BenchRun:{run_nonce} | Req:{idx} | Nonce:{uuid.uuid4().hex[:12]} | "
        f"Seed:{rng.randint(100000, 999999)}]\n"
        "Archival cluster telemetry log (context only; focus on the final prompt):\n"
    )
    footer = f"\n\nFinal task:\n{question}"
    body_budget = max(0.0, float(eff_target) - overhead_tokens)
    n_lines = max(1, int(round(body_budget / max(tokens_per_line, 1.0))))
    prompt = header + _generate_prose_lines(n_lines, rng) + footer
    return domain, prompt


# ---------------------------------------------------------------------------
# Math & parsing utilities
# ---------------------------------------------------------------------------
def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    k = (len(xs) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(xs[int(k)])
    return float(xs[f] * (c - k) + xs[c] * (k - f))


def parse_base_url(base_url: str) -> Tuple[str, str, int, str]:
    parsed = urllib.parse.urlparse(base_url.rstrip("/"))
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    return scheme, host, port, prefix


def has_severe_degeneration(text: str) -> bool:
    if len(text) < 200:
        return False
    tail = text[-240:]
    for span in (8, 12, 20):
        pat = tail[-span:]
        if pat.strip() and tail.count(pat) >= max(6, 160 // span):
            return True
    return False


def bump_nofile_limit(min_fd: int = 4096) -> int:
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(
            max(soft, min_fd),
            hard if hard != resource.RLIM_INFINITY else max(soft, min_fd),
        )
        if target > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
            return target
        return soft
    except Exception:
        return -1


# ---------------------------------------------------------------------------
# Pure-stdlib Async HTTP/1.1 + SSE Client (proxy-free, B=896+ safe)
# ---------------------------------------------------------------------------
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


async def async_http_get(
    base_url: str, path: str, timeout: float = 15.0
) -> Tuple[int, str]:
    scheme, host, port, prefix = parse_base_url(base_url)
    full_path = (
        path
        if path in ("/metrics", "/health", "/health_generate")
        else f"{prefix}{path}"
    )
    ssl_ctx = True if scheme == "https" else None
    reader, writer = await asyncio.wait_for(
        asyncio.open_connection(host, port, ssl=ssl_ctx, limit=2 * 1024 * 1024),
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


async def _iter_http_body_lines(
    reader: asyncio.StreamReader,
    chunked: bool,
    content_length: Optional[int],
    timeout: float,
):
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
            while True:
                trailer = await asyncio.wait_for(reader.readline(), timeout=timeout)
                if not trailer or trailer in (b"\r\n", b"\n"):
                    break
            break
        remaining = chunk_len
        while remaining > 0:
            piece = await asyncio.wait_for(
                reader.read(min(remaining, 65536)), timeout=timeout
            )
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
        await asyncio.wait_for(reader.readexactly(2), timeout=timeout)
    if line_buf:
        yield bytes(line_buf)


@dataclass
class RequestResult:
    req_idx: int
    ok: bool
    error: Optional[str] = None
    domain: str = ""
    target_prompt_tokens: int = 0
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
    chunk_itl_max_ms: float = 0.0
    finish_reason: Optional[str] = None
    output_chars: int = 0
    degenerate: bool = False
    _chunk_events: List[Tuple[float, int]] = field(default_factory=list, repr=False)
    _itl_ms: List[float] = field(default_factory=list, repr=False)


async def run_sse_request(
    req_idx: int,
    base_url: str,
    model: str,
    domain: str,
    messages: List[Dict[str, str]],
    max_tokens: int,
    temperature: float,
    api_key: str,
    enable_thinking: Optional[bool],
    ignore_eos: bool,
    timeout: float,
    target_prompt_tokens: int = 0,
    start_event: Optional[asyncio.Event] = None,
) -> RequestResult:
    scheme, host, port, prefix = parse_base_url(base_url)
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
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
    if start_event is not None:
        await start_event.wait()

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

        chunked = "chunked" in headers.get("transfer-encoding", "").lower()
        content_len = (
            int(headers["content-length"])
            if "content-length" in headers and headers["content-length"].isdigit()
            else None
        )

        if status != 200:
            err_chunks: List[bytes] = []
            async for ln in _iter_http_body_lines(
                reader, chunked, content_len, timeout
            ):
                err_chunks.append(ln)
                if sum(len(x) for x in err_chunks) > 512:
                    break
            err_body = b"".join(err_chunks).decode("utf-8", errors="replace")[:350]
            return RequestResult(
                req_idx=req_idx,
                ok=False,
                error=f"HTTP {status}: {err_body}",
                domain=domain,
                target_prompt_tokens=target_prompt_tokens,
                t_start=t_start,
                t_end=time.perf_counter(),
            )

        async for raw_line in _iter_http_body_lines(
            reader, chunked, content_len, timeout
        ):
            line = raw_line.strip()
            if not line or not line.startswith(b"data:"):
                continue
            data_str = line[5:].strip().decode("utf-8", errors="replace")
            if data_str == "[DONE]":
                break
            try:
                evt = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            usage = evt.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    usage_prompt = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    usage_comp = int(usage["completion_tokens"])
                    usage_provided = True

            choices = evt.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = c0["finish_reason"]
            delta = c0.get("delta") or {}
            piece = (delta.get("content") or "") + (
                delta.get("reasoning_content") or ""
            )
            if piece:
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                t_last = now
                chunk_events.append((now, len(piece)))
                text_parts.append(piece)

        t_end = time.perf_counter()
        if t_first is None:
            t_first = t_end
        if t_last is None:
            t_last = t_end
        if not usage_provided:
            usage_comp = max(len(chunk_events), 1 if text_parts else 0)

        ttft_ms = (t_first - t_start) * 1000.0
        decode_s = max(0.0, t_last - t_first)
        decode_tok_s = (
            (max(usage_comp - 1, 0) / decode_s)
            if (decode_s > 1e-6 and usage_comp > 1)
            else 0.0
        )
        tpot_ms = (
            (decode_s * 1000.0 / max(usage_comp - 1, 1)) if usage_comp > 1 else 0.0
        )
        itls_ms = [
            (chunk_events[i][0] - chunk_events[i - 1][0]) * 1000.0
            for i in range(1, len(chunk_events))
        ]
        full_text = "".join(text_parts)

        return RequestResult(
            req_idx=req_idx,
            ok=True,
            domain=domain,
            target_prompt_tokens=target_prompt_tokens,
            prompt_tokens=usage_prompt,
            completion_tokens=usage_comp,
            usage_provided=usage_provided,
            sse_chunks=len(chunk_events),
            t_start=t_start,
            t_first_token=t_first,
            t_last_token=t_last,
            t_end=t_end,
            ttft_ms=round(ttft_ms, 2),
            decode_s=round(decode_s, 4),
            decode_tok_s=round(decode_tok_s, 2),
            tpot_ms=round(tpot_ms, 3),
            chunk_itl_p50_ms=round(percentile(itls_ms, 50), 2),
            chunk_itl_p95_ms=round(percentile(itls_ms, 95), 2),
            chunk_itl_p99_ms=round(percentile(itls_ms, 99), 2),
            chunk_itl_max_ms=round(max(itls_ms), 2) if itls_ms else 0.0,
            finish_reason=finish_reason,
            output_chars=len(full_text),
            degenerate=has_severe_degeneration(full_text),
            _chunk_events=chunk_events,
            _itl_ms=itls_ms,
        )
    except Exception as exc:
        return RequestResult(
            req_idx=req_idx,
            ok=False,
            error=f"{type(exc).__name__}: {exc}",
            domain=domain,
            target_prompt_tokens=target_prompt_tokens,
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


# ---------------------------------------------------------------------------
# Prometheus + GPU telemetry sampler
# ---------------------------------------------------------------------------
_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*(?:\{[^}]*\})?)\s+([-+eE0-9\.NaInf]+)"
)


def parse_prometheus_metrics(text: str) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name = m.group(1).split("{", 1)[0]
        try:
            val = float(m.group(2))
        except ValueError:
            continue
        if math.isfinite(val):
            out[name] = out.get(name, 0.0) + val
    return out


def _metric_first(m: Dict[str, float], keys: Sequence[str]) -> Optional[float]:
    for k in keys:
        if k in m:
            return m[k]
    return None


class TelemetrySampler:
    """Async Prometheus + optional local nvidia-smi sampler."""

    def __init__(self, base_url: str, interval_s: float = 0.5):
        self.base_url = base_url
        self.interval_s = interval_s
        self.prom_samples: List[Tuple[float, Dict[str, float]]] = []
        self.gpu_samples: List[Dict[str, float]] = []
        self._stop = asyncio.Event()
        self._task: Optional[asyncio.Task] = None
        self._gpu_thread: Optional[threading.Thread] = None
        self._gpu_stop = threading.Event()
        self._has_nvidia_smi = self._detect_nvidia_smi()

    @staticmethod
    def _detect_nvidia_smi() -> bool:
        try:
            res = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=3,
            )
            return res.returncode == 0 and bool(res.stdout.strip())
        except Exception:
            return False

    def _poll_gpu_loop(self) -> None:
        while not self._gpu_stop.is_set():
            try:
                res = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,utilization.gpu,power.draw,clocks.current.sm",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=3,
                )
                if res.returncode == 0 and res.stdout.strip():
                    parts = [
                        p.strip() for p in res.stdout.strip().splitlines()[0].split(",")
                    ]
                    if len(parts) >= 4:
                        self.gpu_samples.append(
                            {
                                "mem_mib": float(parts[0]),
                                "util_pct": float(parts[1]),
                                "power_w": float(parts[2]),
                                "sm_mhz": float(parts[3]),
                            }
                        )
            except Exception:
                pass
            self._gpu_stop.wait(self.interval_s)

    async def _poll_prom_loop(self) -> None:
        while not self._stop.is_set():
            try:
                status, body = await async_http_get(
                    self.base_url, "/metrics", timeout=4.0
                )
                if status == 200 and body:
                    self.prom_samples.append(
                        (time.perf_counter(), parse_prometheus_metrics(body))
                    )
            except Exception:
                pass
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_s)
            except asyncio.TimeoutError:
                pass

    async def start(self) -> None:
        self._stop.clear()
        self._gpu_stop.clear()
        # Take initial snapshot immediately
        try:
            status, body = await async_http_get(self.base_url, "/metrics", timeout=4.0)
            if status == 200 and body:
                self.prom_samples.append(
                    (time.perf_counter(), parse_prometheus_metrics(body))
                )
        except Exception:
            pass
        self._task = asyncio.create_task(self._poll_prom_loop())
        if self._has_nvidia_smi:
            self._gpu_thread = threading.Thread(target=self._poll_gpu_loop, daemon=True)
            self._gpu_thread.start()

    async def stop(self) -> Dict[str, Any]:
        self._stop.set()
        self._gpu_stop.set()
        if self._task is not None:
            try:
                await self._task
            except Exception:
                pass
        if self._gpu_thread is not None:
            self._gpu_thread.join(timeout=2.0)
        # Final snapshot
        try:
            status, body = await async_http_get(self.base_url, "/metrics", timeout=4.0)
            if status == 200 and body:
                self.prom_samples.append(
                    (time.perf_counter(), parse_prometheus_metrics(body))
                )
        except Exception:
            pass
        return self.summarize()

    def summarize(
        self, steady_win: Optional[Tuple[float, float]] = None
    ) -> Dict[str, Any]:
        summary: Dict[str, Any] = {}
        if len(self.prom_samples) >= 2:
            _, m0 = self.prom_samples[0]
            _, m1 = self.prom_samples[-1]

            def delta(keys: Sequence[str]) -> Optional[float]:
                v0 = _metric_first(m0, keys)
                v1 = _metric_first(m1, keys)
                return (
                    round(v1 - v0, 2) if (v0 is not None and v1 is not None) else None
                )

            summary["prom_prompt_tokens_delta"] = delta(
                ("sglang:prompt_tokens_total", "vllm:prompt_tokens_total")
            )
            summary["prom_gen_tokens_delta"] = delta(
                ("sglang:generation_tokens_total", "vllm:generation_tokens_total")
            )
            summary["prom_cached_tokens_delta"] = delta(
                ("sglang:cached_tokens_total", "vllm:prefix_cache_hits_total")
            )
            if (
                summary["prom_cached_tokens_delta"] is not None
                and summary["prom_prompt_tokens_delta"]
                and summary["prom_prompt_tokens_delta"] > 0
            ):
                summary["prefix_cache_hit_pct"] = round(
                    100.0
                    * summary["prom_cached_tokens_delta"]
                    / summary["prom_prompt_tokens_delta"],
                    3,
                )

            max_running = 0.0
            max_waiting = 0.0
            max_kv_usage = 0.0
            accept_vals: List[float] = []
            for _, ms in self.prom_samples:
                r = _metric_first(
                    ms, ("sglang:num_running_reqs", "vllm:num_requests_running")
                )
                w = _metric_first(
                    ms, ("sglang:num_queue_reqs", "vllm:num_requests_waiting")
                )
                kv = _metric_first(
                    ms, ("sglang:token_usage", "vllm:gpu_cache_usage_perc")
                )
                al = _metric_first(ms, ("sglang:spec_accept_length",))
                if r is not None:
                    max_running = max(max_running, r)
                if w is not None:
                    max_waiting = max(max_waiting, w)
                if kv is not None:
                    max_kv_usage = max(max_kv_usage, kv)
                if al is not None and al > 0:
                    accept_vals.append(al)

            summary["max_running_reqs"] = round(max_running, 1)
            summary["max_waiting_reqs"] = round(max_waiting, 1)
            summary["kv_usage_peak"] = round(max_kv_usage, 4)
            if accept_vals:
                summary["spec_accept_length_median"] = round(
                    statistics.median(accept_vals), 3
                )

            if steady_win is not None:
                t_a, t_b = steady_win
                in_win = [
                    (
                        t,
                        _metric_first(
                            ms,
                            (
                                "sglang:generation_tokens_total",
                                "vllm:generation_tokens_total",
                            ),
                        ),
                    )
                    for t, ms in self.prom_samples
                    if t_a <= t <= t_b
                ]
                in_win = [(t, v) for t, v in in_win if v is not None]
                if len(in_win) >= 2 and (in_win[-1][0] - in_win[0][0]) > 0.25:
                    summary["prom_steady_tok_s"] = round(
                        (in_win[-1][1] - in_win[0][1]) / (in_win[-1][0] - in_win[0][0]),
                        2,
                    )

        if self.gpu_samples:
            summary["peak_vram_mib"] = round(
                max(g["mem_mib"] for g in self.gpu_samples), 1
            )
            summary["gpu_util_mean_pct"] = round(
                statistics.mean(g["util_pct"] for g in self.gpu_samples), 1
            )
            summary["gpu_power_mean_w"] = round(
                statistics.mean(g["power_w"] for g in self.gpu_samples), 1
            )
            summary["gpu_sm_mhz_median"] = round(
                statistics.median(g["sm_mhz"] for g in self.gpu_samples), 1
            )
        return summary


# ---------------------------------------------------------------------------
# Discovery & live 1-shot tokenizer calibration
# ---------------------------------------------------------------------------
async def discover_model_info(base_url: str, api_key: str) -> Tuple[str, Optional[int]]:
    status, body = await async_http_get(base_url, "/models", timeout=15.0)
    if status != 200:
        raise RuntimeError(f"GET /models failed (HTTP {status}): {body[:300]}")
    data = json.loads(body)
    models = data.get("data") or []
    if not models:
        raise RuntimeError(f"No models returned by /models: {body[:300]}")
    m0 = models[0]
    model_id = m0["id"]
    max_len = m0.get("max_model_len")
    return model_id, int(max_len) if isinstance(max_len, int) else None


async def calibrate_tokenizer(
    base_url: str,
    model: str,
    api_key: str,
    enable_thinking: Optional[bool],
    timeout: float,
) -> Tuple[float, float]:
    """Send two tiny 1-token probes (20 lines vs 120 lines) to measure exact tokens/line."""
    rng = random.Random(20261216)
    nonce = uuid.uuid4().hex[:6]
    counts: List[Tuple[int, int]] = []
    for n_lines in (20, 120):
        domain, question = LONGCTX_QUESTIONS[0]
        header = (
            f"[BenchRun:{nonce} | Req:cal | Nonce:{uuid.uuid4().hex[:12]} | Seed:123456]\n"
            "Archival cluster telemetry log (context only; focus on the final prompt):\n"
        )
        prompt = (
            header
            + _generate_prose_lines(n_lines, rng)
            + f"\n\nFinal task:\n{question}"
        )
        res = await run_sse_request(
            req_idx=-1,
            base_url=base_url,
            model=model,
            domain=domain,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1,
            temperature=0.0,
            api_key=api_key,
            enable_thinking=enable_thinking,
            ignore_eos=True,
            timeout=timeout,
        )
        if not res.ok or res.prompt_tokens <= 0:
            return 28.0, 120.0
        counts.append((n_lines, res.prompt_tokens))
    (n1, t1), (n2, t2) = counts
    tpl = max(5.0, (t2 - t1) / float(n2 - n1))
    overhead = max(20.0, t1 - n1 * tpl)
    return tpl, overhead


# ---------------------------------------------------------------------------
# Steady-state window estimation from SSE chunk timestamps
# ---------------------------------------------------------------------------
def compute_steady_window_tok_s(
    ok_results: List[RequestResult],
    t_win_start: float,
    t_win_end: float,
    *,
    include_first_token: bool = False,
) -> float:
    """
    Fencepost-free steady-state output throughput over [t_win_start, t_win_end].
    Distributes (completion_tokens - 1) decode tokens over each inter-chunk
    interval (t_{i-1}, t_i] weighted by exact time-interval overlap. When
    `include_first_token=True` (continuous saturation), also credits the first
    emitted token (chunk 0) if it arrives inside the steady window.
    """
    dt_win = t_win_end - t_win_start
    if dt_win <= 0.05:
        return 0.0
    total_tok_in_win = 0.0
    for r in ok_results:
        if r.completion_tokens <= 0 or not r._chunk_events:
            continue
        if include_first_token and (t_win_start <= r._chunk_events[0][0] <= t_win_end):
            total_tok_in_win += 1.0
        if r.completion_tokens <= 1 or len(r._chunk_events) < 2:
            continue
        decode_tokens = float(r.completion_tokens - 1)
        decode_chars = sum(c for _, c in r._chunk_events[1:])
        if decode_chars <= 0:
            continue
        for i in range(1, len(r._chunk_events)):
            t_prev = r._chunk_events[i - 1][0]
            t_curr, chars_i = r._chunk_events[i]
            span = t_curr - t_prev
            if span <= 1e-9:
                frac = 1.0 if (t_win_start <= t_curr <= t_win_end) else 0.0
            else:
                ov = min(t_curr, t_win_end) - max(t_prev, t_win_start)
                if ov <= 0.0:
                    continue
                frac = ov / span
            total_tok_in_win += decode_tokens * (chars_i / decode_chars) * frac
    return total_tok_in_win / dt_win


# ---------------------------------------------------------------------------
# Pillar Runners: P3 (Prefill), P5 (Concurrent Long-Ctx), P2 (Burst & Continuous)
# ---------------------------------------------------------------------------
async def run_p3_case(
    name: str,
    prompt_lens: List[int],
    *,
    base_url: str,
    model: str,
    api_key: str,
    enable_thinking: Optional[bool],
    max_tokens: int,
    timeout: float,
    tpl: float,
    overhead: float,
    max_model_len: Optional[int],
    rng: random.Random,
    run_nonce: str,
) -> Dict[str, Any]:
    max_safe = (max_model_len - max_tokens - 256) if max_model_len else None
    prompts = [
        build_calibrated_long_prompt(
            idx=i,
            target_tokens=target,
            tokens_per_line=tpl,
            overhead_tokens=overhead,
            rng=rng,
            run_nonce=run_nonce,
            max_safe_tokens=max_safe,
        )
        for i, target in enumerate(prompt_lens)
    ]

    sampler = TelemetrySampler(base_url, interval_s=0.25)
    await sampler.start()
    start_evt = asyncio.Event()
    tasks = [
        asyncio.create_task(
            run_sse_request(
                req_idx=i,
                base_url=base_url,
                model=model,
                domain=domain,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
                api_key=api_key,
                enable_thinking=enable_thinking,
                ignore_eos=True,
                timeout=timeout,
                target_prompt_tokens=prompt_lens[i],
                start_event=start_evt,
            )
        )
        for i, (domain, prompt) in enumerate(prompts)
    ]
    await asyncio.sleep(0.02)
    start_evt.set()
    results = await asyncio.gather(*tasks)
    telemetry = await sampler.stop()

    ok = [r for r in results if r.ok]
    errs = [r.error for r in results if not r.ok]
    missing_usage = sum(1 for r in ok if not r.usage_provided)
    total_prompt = sum(r.prompt_tokens for r in ok)
    total_comp = sum(r.completion_tokens for r in ok)
    t0 = min((r.t_start for r in ok), default=0.0)
    t_first_max = max((r.t_first_token for r in ok), default=0.0)
    t_end_max = max((r.t_end for r in ok), default=0.0)
    batch_prefill_s = max(1e-6, t_first_max - t0)
    wall_s = max(1e-6, t_end_max - t0)
    ttfts = [r.ttft_ms for r in ok]

    out: Dict[str, Any] = {
        "scenario": name,
        "pillar": "P3",
        "target_prompt_lens": prompt_lens,
        "actual_prompt_lens": [r.prompt_tokens for r in results],
        "num_requests": len(prompt_lens),
        "ok": len(ok),
        "errors": len(errs),
        "missing_usage": missing_usage,
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_comp,
        "batch_prefill_wall_s": round(batch_prefill_s, 4),
        "prefill_tok_s": round(total_prompt / batch_prefill_s, 1) if ok else 0.0,
        "ttft_p50_ms": round(percentile(ttfts, 50), 1),
        "ttft_p95_ms": round(percentile(ttfts, 95), 1),
        "ttft_max_ms": round(max(ttfts), 1) if ttfts else 0.0,
        "wall_s": round(wall_s, 4),
        "telemetry": telemetry,
    }
    if len(prompt_lens) >= 2 and max(prompt_lens) >= 2 * min(prompt_lens) and ok:
        max_tgt = max(prompt_lens)
        stragglers = [r.ttft_ms for r in ok if r.target_prompt_tokens == max_tgt]
        shorts = [r.ttft_ms for r in ok if r.target_prompt_tokens < max_tgt]
        if stragglers:
            out["straggler_ttft_ms"] = round(max(stragglers), 1)
        if shorts:
            out["short_reqs_ttft_p50_ms"] = round(percentile(shorts, 50), 1)
    if errs:
        out["sample_errors"] = errs[:3]
    return out


async def run_p5_case(
    batch_size: int,
    prompt_tokens: int,
    *,
    base_url: str,
    model: str,
    api_key: str,
    enable_thinking: Optional[bool],
    max_tokens: int,
    timeout: float,
    tpl: float,
    overhead: float,
    max_model_len: Optional[int],
    rng: random.Random,
    run_nonce: str,
) -> Dict[str, Any]:
    max_safe = (max_model_len - max_tokens - 256) if max_model_len else None
    prompts = [
        build_calibrated_long_prompt(
            idx=i,
            target_tokens=prompt_tokens,
            tokens_per_line=tpl,
            overhead_tokens=overhead,
            rng=rng,
            run_nonce=run_nonce,
            max_safe_tokens=max_safe,
        )
        for i in range(batch_size)
    ]

    sampler = TelemetrySampler(base_url, interval_s=0.5)
    await sampler.start()
    start_evt = asyncio.Event()
    tasks = [
        asyncio.create_task(
            run_sse_request(
                req_idx=i,
                base_url=base_url,
                model=model,
                domain=domain,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
                api_key=api_key,
                enable_thinking=enable_thinking,
                ignore_eos=True,
                timeout=timeout,
                target_prompt_tokens=prompt_tokens,
                start_event=start_evt,
            )
        )
        for i, (domain, prompt) in enumerate(prompts)
    ]
    await asyncio.sleep(0.05)
    start_evt.set()
    results = await asyncio.gather(*tasks)

    ok = [r for r in results if r.ok]
    errs = [r.error for r in results if not r.ok]
    t0 = min((r.t_start for r in ok), default=0.0)
    t_end_max = max((r.t_end for r in ok), default=0.0)
    t_first_max = max((r.t_first_token for r in ok), default=0.0)
    t_win_a = percentile([r.t_first_token for r in ok], 95) if ok else 0.0
    t_win_b = percentile([r.t_end for r in ok], 5) if ok else 0.0
    # Fallback window if high TTFT skew shrinks [p95, p05] below 0.25s
    win_q = "p95_p05"
    if ok and t_win_b <= t_win_a + 0.25:
        t_win_a = percentile([r.t_first_token for r in ok], 80)
        t_win_b = percentile([r.t_end for r in ok], 20)
        win_q = "p80_p20"
    telemetry = await sampler.stop()
    if t_win_b > t_win_a + 0.25:
        telemetry = sampler.summarize(steady_win=(t_win_a, t_win_b))

    total_prompt = sum(r.prompt_tokens for r in ok)
    total_comp = sum(r.completion_tokens for r in ok)
    wall_s = max(1e-6, t_end_max - t0)
    prefill_phase_s = max(1e-6, t_first_max - t0)
    steady_tok_s = compute_steady_window_tok_s(ok, t_win_a, t_win_b)
    pooled_itls = [x for r in ok for x in r._itl_ms]
    ttfts = [r.ttft_ms for r in ok]
    per_req_dec = [r.decode_tok_s for r in ok if r.decode_tok_s > 0]

    out: Dict[str, Any] = {
        "scenario": f"p5_B{batch_size}x{prompt_tokens}",
        "pillar": "P5",
        "steady_window_quantiles": win_q,
        "batch_size": batch_size,
        "target_prompt_tokens": prompt_tokens,
        "actual_prompt_tokens_median": int(
            round(percentile([r.prompt_tokens for r in ok], 50))
        )
        if ok
        else 0,
        "max_tokens": max_tokens,
        "ok": len(ok),
        "errors": len(errs),
        "missing_usage": sum(1 for r in ok if not r.usage_provided),
        "degenerate_outputs": sum(1 for r in ok if r.degenerate),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_comp,
        "wall_s": round(wall_s, 3),
        "prefill_phase_tok_s": round(total_prompt / prefill_phase_s, 1) if ok else 0.0,
        "agg_wall_tok_s": round(total_comp / wall_s, 1) if ok else 0.0,
        "steady_decode_tok_s": round(steady_tok_s, 1),
        "prom_steady_tok_s": telemetry.get("prom_steady_tok_s", 0.0),
        "per_req_decode_p50_tok_s": round(percentile(per_req_dec, 50), 2),
        "ttft_p50_ms": round(percentile(ttfts, 50), 1),
        "ttft_p95_ms": round(percentile(ttfts, 95), 1),
        "ttft_max_ms": round(max(ttfts), 1) if ttfts else 0.0,
        "chunk_itl_p50_ms": round(percentile(pooled_itls, 50), 2),
        "chunk_itl_p95_ms": round(percentile(pooled_itls, 95), 2),
        "chunk_itl_p99_ms": round(percentile(pooled_itls, 99), 2),
        "telemetry": telemetry,
    }
    if errs:
        out["sample_errors"] = errs[:3]
    return out


async def run_p2_burst(
    batch_size: int,
    *,
    base_url: str,
    model: str,
    api_key: str,
    enable_thinking: Optional[bool],
    max_tokens: int,
    timeout: float,
    rng: random.Random,
    run_nonce: str,
) -> Dict[str, Any]:
    prompts = [
        build_short_realistic_prompt(i, rng, run_nonce) for i in range(batch_size)
    ]
    sampler = TelemetrySampler(base_url, interval_s=0.5)
    await sampler.start()

    start_evt = asyncio.Event()
    tasks = [
        asyncio.create_task(
            run_sse_request(
                req_idx=i,
                base_url=base_url,
                model=model,
                domain=domain,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
                api_key=api_key,
                enable_thinking=enable_thinking,
                ignore_eos=True,
                timeout=timeout,
                start_event=start_evt,
            )
        )
        for i, (domain, prompt) in enumerate(prompts)
    ]
    await asyncio.sleep(0.05)
    start_evt.set()
    results = await asyncio.gather(*tasks)

    ok = [r for r in results if r.ok]
    errs = [r.error for r in results if not r.ok]
    t0 = min((r.t_start for r in ok), default=0.0)
    t_end_max = max((r.t_end for r in ok), default=0.0)
    t_win_a = percentile([r.t_first_token for r in ok], 95) if ok else 0.0
    t_win_b = percentile([r.t_end for r in ok], 5) if ok else 0.0
    win_q = "p95_p05"
    if ok and t_win_b <= t_win_a + 0.25:
        t_win_a = percentile([r.t_first_token for r in ok], 80)
        t_win_b = percentile([r.t_end for r in ok], 20)
        win_q = "p80_p20"
    telemetry = await sampler.stop()
    if t_win_b > t_win_a + 0.25:
        telemetry = sampler.summarize(steady_win=(t_win_a, t_win_b))

    total_prompt = sum(r.prompt_tokens for r in ok)
    total_comp = sum(r.completion_tokens for r in ok)
    wall_s = max(1e-6, t_end_max - t0)
    agg_wall = total_comp / wall_s if ok else 0.0
    steady_tok_s = compute_steady_window_tok_s(ok, t_win_a, t_win_b)
    wall_over_steady = (100.0 * agg_wall / steady_tok_s) if steady_tok_s > 0 else 0.0
    pooled_itls = [x for r in ok for x in r._itl_ms]
    ttfts = [r.ttft_ms for r in ok]
    tpots = [r.tpot_ms for r in ok if r.tpot_ms > 0]

    out: Dict[str, Any] = {
        "scenario": f"p2_burst_B{batch_size}",
        "pillar": "P2_burst",
        "steady_window_quantiles": win_q,
        "batch_size": batch_size,
        "max_tokens": max_tokens,
        "ok": len(ok),
        "errors": len(errs),
        "missing_usage": sum(1 for r in ok if not r.usage_provided),
        "degenerate_outputs": sum(1 for r in ok if r.degenerate),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_comp,
        "wall_s": round(wall_s, 3),
        "prefill_ramp_s": round(max(0.0, t_win_a - t0), 3),
        "steady_window_s": round(max(0.0, t_win_b - t_win_a), 3),
        "drain_tail_s": round(max(0.0, t_end_max - t_win_b), 3),
        "agg_wall_tok_s": round(agg_wall, 1),
        "steady_decode_tok_s": round(steady_tok_s, 1),
        "prom_steady_tok_s": telemetry.get("prom_steady_tok_s", 0.0),
        "wall_over_steady_pct": round(wall_over_steady, 2),
        "ttft_p50_ms": round(percentile(ttfts, 50), 1),
        "ttft_p95_ms": round(percentile(ttfts, 95), 1),
        "ttft_p99_ms": round(percentile(ttfts, 99), 1),
        "tpot_p50_ms": round(percentile(tpots, 50), 2),
        "tpot_p95_ms": round(percentile(tpots, 95), 2),
        "chunk_itl_p50_ms": round(percentile(pooled_itls, 50), 2),
        "chunk_itl_p95_ms": round(percentile(pooled_itls, 95), 2),
        "chunk_itl_p99_ms": round(percentile(pooled_itls, 99), 2),
        "chunk_itl_max_ms": round(max(pooled_itls), 2) if pooled_itls else 0.0,
        "telemetry": telemetry,
    }
    if errs:
        out["sample_errors"] = errs[:3]
    return out


async def run_p2_continuous(
    concurrency: int,
    duration_s: float,
    *,
    base_url: str,
    model: str,
    api_key: str,
    enable_thinking: Optional[bool],
    max_tokens: int,
    timeout: float,
    rng: random.Random,
    run_nonce: str,
) -> Dict[str, Any]:
    """
    Closed-loop steady-state continuous arrival benchmark:
    Keeps `concurrency` in-flight workers saturated for `duration_s` seconds,
    staggering initial launches smoothly across 2.0s so new prefills continuously
    interleave with ongoing decode steps (real continuous-batching ITL & wall/steady).
    """
    sampler = TelemetrySampler(base_url, interval_s=0.5)
    await sampler.start()

    t_bench_start = time.perf_counter()
    t_launch_stop = t_bench_start + duration_s
    # Stagger first wave gently over 15% of duration (capped at 4s) so completions
    # naturally desynchronize and continuously inject new prefills during steady state.
    stagger_span = min(4.0, duration_s * 0.15)
    results: List[RequestResult] = []
    req_counter = 0

    async def worker(wid: int) -> None:
        nonlocal req_counter
        if concurrency > 1 and stagger_span > 0:
            await asyncio.sleep(stagger_span * (wid / float(concurrency)))
        w_rng = random.Random(rng.randint(0, 2**31 - 1) ^ (wid * 2654435761))
        while time.perf_counter() < t_launch_stop:
            my_id = req_counter
            req_counter += 1
            domain, prompt = build_short_realistic_prompt(my_id, w_rng, run_nonce)
            res = await run_sse_request(
                req_idx=my_id,
                base_url=base_url,
                model=model,
                domain=domain,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.0,
                api_key=api_key,
                enable_thinking=enable_thinking,
                ignore_eos=True,
                timeout=timeout,
            )
            results.append(res)

    await asyncio.gather(*(asyncio.create_task(worker(w)) for w in range(concurrency)))

    ok = [r for r in results if r.ok]
    errs = [r.error for r in results if not r.ok]
    t0 = min((r.t_start for r in ok), default=t_bench_start)
    t_end_max = max((r.t_end for r in ok), default=time.perf_counter())
    # Steady saturated window: after initial stagger + 2s warmup until launch stop
    t_steady_a = t_bench_start + stagger_span + min(3.0, duration_s * 0.1)
    t_steady_b = t_launch_stop
    telemetry = await sampler.stop()
    if t_steady_b > t_steady_a + 1.0:
        telemetry = sampler.summarize(steady_win=(t_steady_a, t_steady_b))

    total_prompt = sum(r.prompt_tokens for r in ok)
    total_comp = sum(r.completion_tokens for r in ok)
    wall_s = max(1e-6, t_end_max - t0)
    agg_wall = total_comp / wall_s if ok else 0.0
    sustained_tok_s = compute_steady_window_tok_s(
        ok, t_steady_a, t_steady_b, include_first_token=True
    )
    wall_over_sustained = (
        (100.0 * agg_wall / sustained_tok_s) if sustained_tok_s > 0 else 0.0
    )

    # Filter ITL intervals strictly by chunk arrival inside the saturated steady
    # window [t_steady_a, t_steady_b] so neither ramp-up nor empty drain tails bias ITL.
    steady_itls = [
        (r._chunk_events[i][0] - r._chunk_events[i - 1][0]) * 1000.0
        for r in ok
        for i in range(1, len(r._chunk_events))
        if t_steady_a <= r._chunk_events[i][0] <= t_steady_b
    ]
    if not steady_itls:
        steady_itls = [x for r in ok for x in r._itl_ms]
    steady_reqs = [r for r in ok if t_steady_a <= r.t_start <= t_steady_b]
    ttft_source = steady_reqs if len(steady_reqs) >= max(2, concurrency // 4) else ok
    ttfts = [r.ttft_ms for r in ttft_source]
    tpots = [r.tpot_ms for r in ttft_source if r.tpot_ms > 0]

    out: Dict[str, Any] = {
        "scenario": f"p2_cont_C{concurrency}_{int(duration_s)}s",
        "pillar": "P2_continuous",
        "concurrency": concurrency,
        "duration_s": duration_s,
        "max_tokens": max_tokens,
        "completed_requests": len(ok),
        "steady_phase_requests": len(steady_reqs),
        "steady_phase_itl_samples": len(steady_itls),
        "errors": len(errs),
        "missing_usage": sum(1 for r in ok if not r.usage_provided),
        "degenerate_outputs": sum(1 for r in ok if r.degenerate),
        "total_prompt_tokens": total_prompt,
        "total_completion_tokens": total_comp,
        "wall_s": round(wall_s, 3),
        "agg_wall_tok_s": round(agg_wall, 1),
        "sustained_tok_s": round(sustained_tok_s, 1),
        "prom_sustained_tok_s": telemetry.get("prom_steady_tok_s", 0.0),
        "wall_over_sustained_pct": round(wall_over_sustained, 2),
        "ttft_p50_ms": round(percentile(ttfts, 50), 1),
        "ttft_p95_ms": round(percentile(ttfts, 95), 1),
        "ttft_p99_ms": round(percentile(ttfts, 99), 1),
        "tpot_p50_ms": round(percentile(tpots, 50), 2),
        "tpot_p95_ms": round(percentile(tpots, 95), 2),
        "chunk_itl_p50_ms": round(percentile(steady_itls, 50), 2),
        "chunk_itl_p95_ms": round(percentile(steady_itls, 95), 2),
        "chunk_itl_p99_ms": round(percentile(steady_itls, 99), 2),
        "chunk_itl_max_ms": round(max(steady_itls), 2) if steady_itls else 0.0,
        "telemetry": telemetry,
    }
    if errs:
        out["sample_errors"] = errs[:3]
    return out


async def run_p5_multiturn_case(
    batch_size: int,
    prefix_tokens: int,
    followup_tokens: int,
    *,
    base_url: str,
    model: str,
    api_key: str,
    enable_thinking: Optional[bool],
    max_tokens: int,
    timeout: float,
    tpl: float,
    overhead: float,
    max_model_len: Optional[int],
    rng: random.Random,
    run_nonce: str,
) -> Dict[str, Any]:
    """
    Two-turn concurrent prefix-extend benchmark (for radix-enabled profiles):
    Turn 1 populates B unique `prefix_tokens` contexts (`max_tokens=1`), then
    Turn 2 extends all B contexts simultaneously with fresh `followup_tokens`
    queries to expose O(B*L) KV unpack vs in-place sparse prefix-extend TTFT.
    """
    max_safe = (
        (max_model_len - followup_tokens - max_tokens - 256) if max_model_len else None
    )
    turn1_prompts = [
        build_calibrated_long_prompt(
            idx=i,
            target_tokens=prefix_tokens,
            tokens_per_line=tpl,
            overhead_tokens=overhead,
            rng=rng,
            run_nonce=f"{run_nonce}-mt",
            max_safe_tokens=max_safe,
        )
        for i in range(batch_size)
    ]

    # Turn 1: seed contexts (not counted in Turn 2 prefix-extend TTFT)
    t1_evt = asyncio.Event()
    t1_tasks = [
        asyncio.create_task(
            run_sse_request(
                req_idx=i,
                base_url=base_url,
                model=model,
                domain=domain,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1,
                temperature=0.0,
                api_key=api_key,
                enable_thinking=enable_thinking,
                ignore_eos=True,
                timeout=timeout,
                target_prompt_tokens=prefix_tokens,
                start_event=t1_evt,
            )
        )
        for i, (domain, prompt) in enumerate(turn1_prompts)
    ]
    await asyncio.sleep(0.03)
    t1_evt.set()
    t1_res = await asyncio.gather(*t1_tasks)
    t1_errs = sum(1 for r in t1_res if not r.ok)

    # Turn 2: simultaneous follow-up turns extending the cached prefixes
    n_followup_lines = max(1, int(round(max(followup_tokens - 30, 10) / max(tpl, 1.0))))
    t2_messages = [
        [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": "Acknowledged."},
            {
                "role": "user",
                "content": (
                    f"[Followup:{uuid.uuid4().hex[:8]}]\n"
                    + _generate_prose_lines(
                        n_followup_lines, rng, start_idx=100000 + i * 32
                    )
                    + "\nSummarize the key systems engineering invariants concisely."
                ),
            },
        ]
        for i, (_, prompt) in enumerate(turn1_prompts)
    ]

    sampler = TelemetrySampler(base_url, interval_s=0.25)
    await sampler.start()
    t2_evt = asyncio.Event()
    t2_tasks = [
        asyncio.create_task(
            run_sse_request(
                req_idx=i,
                base_url=base_url,
                model=model,
                domain=turn1_prompts[i][0],
                messages=t2_messages[i],
                max_tokens=max_tokens,
                temperature=0.0,
                api_key=api_key,
                enable_thinking=enable_thinking,
                ignore_eos=True,
                timeout=timeout,
                target_prompt_tokens=prefix_tokens + followup_tokens,
                start_event=t2_evt,
            )
        )
        for i in range(batch_size)
    ]
    await asyncio.sleep(0.03)
    t2_evt.set()
    t2_res = await asyncio.gather(*t2_tasks)
    telemetry = await sampler.stop()

    ok = [r for r in t2_res if r.ok]
    errs = [r.error for r in t2_res if not r.ok]
    ttfts = [r.ttft_ms for r in ok]
    t0 = min((r.t_start for r in ok), default=0.0)
    t_first_max = max((r.t_first_token for r in ok), default=0.0)
    out: Dict[str, Any] = {
        "scenario": f"p5_mt_B{batch_size}x{prefix_tokens}+{followup_tokens}",
        "pillar": "P5_multiturn",
        "batch_size": batch_size,
        "prefix_tokens": prefix_tokens,
        "followup_tokens": followup_tokens,
        "turn1_errors": t1_errs,
        "ok": len(ok),
        "errors": len(errs),
        "total_prompt_tokens": sum(r.prompt_tokens for r in ok),
        "turn2_extend_wall_s": round(max(1e-6, t_first_max - t0), 4) if ok else 0.0,
        "ttft_p50_ms": round(percentile(ttfts, 50), 1),
        "ttft_p95_ms": round(percentile(ttfts, 95), 1),
        "ttft_max_ms": round(max(ttfts), 1) if ttfts else 0.0,
        "telemetry": telemetry,
    }
    if errs:
        out["sample_errors"] = errs[:3]
    return out


# ---------------------------------------------------------------------------
# Formatting & CLI orchestration
# ---------------------------------------------------------------------------
def parse_p5_cases(spec: str) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for item in spec.split(","):
        item = item.strip().lower()
        if not item:
            continue
        b_s, l_s = item.split("x", 1)
        out.append((int(b_s), int(l_s)))
    return out


def parse_int_list(spec: str) -> List[int]:
    return [int(x.strip()) for x in spec.split(",") if x.strip()]


def print_summary_tables(results: List[Dict[str, Any]]) -> None:
    p3 = [r for r in results if r["pillar"] == "P3"]
    p5 = [r for r in results if r["pillar"] == "P5"]
    p2b = [r for r in results if r["pillar"] == "P2_burst"]
    p2c = [r for r in results if r["pillar"] == "P2_continuous"]

    if p3:
        print("\n=== P3: Prefill Throughput & TTFT ===")
        print(
            f"{'Scenario':<26} {'PromptTok':>10} {'Prefill tok/s':>14} "
            f"{'TTFT p50':>10} {'TTFT max':>10} {'Cache%':>7} {'Err':>4}"
        )
        for r in p3:
            cache_pct = r.get("telemetry", {}).get("prefix_cache_hit_pct", 0.0)
            print(
                f"{r['scenario']:<26} {r['total_prompt_tokens']:>10} "
                f"{r['prefill_tok_s']:>14.1f} {r['ttft_p50_ms']:>9.1f}ms "
                f"{r['ttft_max_ms']:>9.1f}ms {cache_pct:>6.2f}% {r['errors']:>4}"
            )
            if "straggler_ttft_ms" in r:
                print(
                    f"   -> skewed split: straggler TTFT={r['straggler_ttft_ms']:.1f}ms, "
                    f"short-reqs p50={r.get('short_reqs_ttft_p50_ms', 0.0):.1f}ms"
                )

    if p5:
        print("\n=== P5: Concurrent Long-Context (Prefill + Decode) ===")
        print(
            f"{'Scenario':<18} {'Prefill':>10} {'Steady':>10} {'Prom':>10} {'Wall':>10} "
            f"{'TTFT p95':>10} {'ITL p99':>9} {'KV%':>6} {'Err':>4}"
        )
        for r in p5:
            kv = r.get("telemetry", {}).get("kv_usage_peak", 0.0) * 100.0
            print(
                f"{r['scenario']:<18} {r['prefill_phase_tok_s']:>10.1f} "
                f"{r['steady_decode_tok_s']:>10.1f} {r['prom_steady_tok_s']:>10.1f} "
                f"{r['agg_wall_tok_s']:>10.1f} {r['ttft_p95_ms']:>9.1f}ms "
                f"{r['chunk_itl_p99_ms']:>8.1f}ms {kv:>5.1f}% {r['errors']:>4}"
            )

    p5_mt = [r for r in results if r["pillar"] == "P5_multiturn"]
    if p5_mt:
        print("\n=== P5 (Multi-Turn Prefix-Extend): Turn-2 TTFT ===")
        print(
            f"{'Scenario':<26} {'TTFT p50':>10} {'TTFT p95':>10} {'TTFT max':>10} {'Cache%':>7} {'Err':>4}"
        )
        for r in p5_mt:
            cache_pct = r.get("telemetry", {}).get("prefix_cache_hit_pct", 0.0)
            print(
                f"{r['scenario']:<26} {r['ttft_p50_ms']:>9.1f}ms {r['ttft_p95_ms']:>9.1f}ms "
                f"{r['ttft_max_ms']:>9.1f}ms {cache_pct:>6.2f}% {r['errors']:>4}"
            )

    if p2b:
        print("\n=== P2 (Burst): Tail Latency & Wall/Steady Decomposition ===")
        print(
            f"{'Scenario':<16} {'Steady':>10} {'Wall':>10} {'W/S%':>7} "
            f"{'TTFT p95':>10} {'ITL p50':>9} {'ITL p99':>9} {'Ramp/Win/Drain(s)':>18} {'Err':>4}"
        )
        for r in p2b:
            rwd = f"{r['prefill_ramp_s']:.1f}/{r['steady_window_s']:.1f}/{r['drain_tail_s']:.1f}"
            print(
                f"{r['scenario']:<16} {r['steady_decode_tok_s']:>10.1f} "
                f"{r['agg_wall_tok_s']:>10.1f} {r['wall_over_steady_pct']:>6.1f}% "
                f"{r['ttft_p95_ms']:>9.1f}ms {r['chunk_itl_p50_ms']:>8.1f}ms "
                f"{r['chunk_itl_p99_ms']:>8.1f}ms {rwd:>18} {r['errors']:>4}"
            )

    if p2c:
        print(
            "\n=== P2 (Continuous Saturation): Sustained Throughput & Mixed-Interference ITL ==="
        )
        print(
            f"{'Scenario':<20} {'Reqs':>6} {'Sustained':>10} {'Prom':>10} {'Wall':>10} {'W/S%':>7} "
            f"{'TTFT p95':>10} {'ITL p50':>9} {'ITL p99':>9} {'Err':>4}"
        )
        for r in p2c:
            print(
                f"{r['scenario']:<20} {r['completed_requests']:>6} "
                f"{r['sustained_tok_s']:>10.1f} {r['prom_sustained_tok_s']:>10.1f} "
                f"{r['agg_wall_tok_s']:>10.1f} {r['wall_over_sustained_pct']:>6.1f}% "
                f"{r['ttft_p95_ms']:>9.1f}ms {r['chunk_itl_p50_ms']:>8.1f}ms "
                f"{r['chunk_itl_p99_ms']:>8.1f}ms {r['errors']:>4}"
            )


async def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    bump_nofile_limit(4096)
    model_id, max_model_len = await discover_model_info(args.base_url, args.api_key)
    model = args.model or model_id
    enable_thinking: Optional[bool] = (
        None if args.enable_thinking == "auto" else (args.enable_thinking == "true")
    )

    print(
        f"[bench_prefill_longctx] target={args.base_url} model={model} "
        f"max_model_len={max_model_len} suite={args.suite} thinking={enable_thinking}"
    )

    # Warmup (excluded from all timings)
    if args.warmup_requests > 0:
        w_rng = random.Random(args.seed + 999)
        w_nonce = f"warm-{uuid.uuid4().hex[:6]}"
        for i in range(args.warmup_requests):
            _, prompt = build_short_realistic_prompt(i, w_rng, w_nonce)
            await run_sse_request(
                req_idx=-10 - i,
                base_url=args.base_url,
                model=model,
                domain="warmup",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=16,
                temperature=0.0,
                api_key=args.api_key,
                enable_thinking=enable_thinking,
                ignore_eos=True,
                timeout=args.timeout,
            )

    tpl, overhead = await calibrate_tokenizer(
        args.base_url, model, args.api_key, enable_thinking, args.timeout
    )
    print(f"[calibration] tokens_per_line={tpl:.2f}, overhead_tokens={overhead:.1f}")

    # Resolve selected pillars
    suite_tokens = [s.strip().lower() for s in args.suite.split(",") if s.strip()]
    if "all" in suite_tokens:
        pillars = {"p3", "p5", "p2_burst", "p2_cont"}
    elif "quick" in suite_tokens:
        pillars = {"p3_quick", "p5_quick", "p2_quick"}
    else:
        pillars = set()
        for t in suite_tokens:
            if t == "p2":
                pillars.update({"p2_burst", "p2_cont"})
            else:
                pillars.add(t)

    all_results: List[Dict[str, Any]] = []
    rng = random.Random(args.seed)
    run_nonce = f"r4-{uuid.uuid4().hex[:6]}"

    # --- P3: Prefill & TTFT ---
    if "p3" in pillars or "p3_quick" in pillars:
        p3_single_lens = (
            [8192, 32768, 65536]
            if "p3_quick" in pillars
            else parse_int_list(args.p3_lens)
        )
        p3_cases: List[Tuple[str, List[int]]] = [
            (f"p3_single_{L}", [L]) for L in p3_single_lens
        ]
        p3_cases.append(("p3_batch_4x8192", [8192, 8192, 8192, 8192]))
        # Exact FlashInfer #10741 skewed batch shape [24K, 2.7K, 2.7K, 2.7K]
        p3_cases.append(("p3_skewed_24k_3x2730", [24576, 2730, 2730, 2729]))

        for name, lens in p3_cases:
            for r_i in range(args.p3_repeats):
                res = await run_p3_case(
                    name if args.p3_repeats == 1 else f"{name}#r{r_i + 1}",
                    lens,
                    base_url=args.base_url,
                    model=model,
                    api_key=args.api_key,
                    enable_thinking=enable_thinking,
                    max_tokens=args.p3_max_tokens,
                    timeout=args.timeout,
                    tpl=tpl,
                    overhead=overhead,
                    max_model_len=max_model_len,
                    rng=rng,
                    run_nonce=f"{run_nonce}-{r_i}",
                )
                all_results.append(res)
                print(
                    f"  [P3] {res['scenario']}: {res['prefill_tok_s']:.1f} tok/s "
                    f"(prompt={res['total_prompt_tokens']}, ttft_max={res['ttft_max_ms']:.1f}ms, err={res['errors']})"
                )

    # --- P5: Concurrent Long-Context ---
    if "p5" in pillars or "p5_quick" in pillars:
        p5_cases = (
            [(16, 8192), (16, 32768)]
            if "p5_quick" in pillars
            else parse_p5_cases(args.p5_cases)
        )
        for batch_size, prompt_len in p5_cases:
            res = await run_p5_case(
                batch_size,
                prompt_len,
                base_url=args.base_url,
                model=model,
                api_key=args.api_key,
                enable_thinking=enable_thinking,
                max_tokens=args.p5_max_tokens,
                timeout=args.timeout,
                tpl=tpl,
                overhead=overhead,
                max_model_len=max_model_len,
                rng=rng,
                run_nonce=run_nonce,
            )
            all_results.append(res)
            print(
                f"  [P5] {res['scenario']}: prefill={res['prefill_phase_tok_s']:.1f} tok/s, "
                f"steady={res['steady_decode_tok_s']:.1f}, wall={res['agg_wall_tok_s']:.1f}, "
                f"ttft_p95={res['ttft_p95_ms']:.1f}ms, itl_p99={res['chunk_itl_p99_ms']:.1f}ms, err={res['errors']}"
            )

    # --- P5 Multi-Turn Prefix-Extend (opt-in via --suite p5_mt) ---
    if "p5_mt" in pillars:
        for batch_size, prefix_len in parse_p5_cases(args.p5_mt_cases):
            res = await run_p5_multiturn_case(
                batch_size,
                prefix_len,
                args.p5_mt_followup_tokens,
                base_url=args.base_url,
                model=model,
                api_key=args.api_key,
                enable_thinking=enable_thinking,
                max_tokens=16,
                timeout=args.timeout,
                tpl=tpl,
                overhead=overhead,
                max_model_len=max_model_len,
                rng=rng,
                run_nonce=run_nonce,
            )
            all_results.append(res)
            print(
                f"  [P5-MT] {res['scenario']}: turn2 ttft_p50={res['ttft_p50_ms']:.1f}ms, "
                f"ttft_p95={res['ttft_p95_ms']:.1f}ms, err={res['errors']}"
            )

    # --- P2 Burst ---
    if "p2_burst" in pillars or "p2_quick" in pillars:
        burst_batches = (
            [512] if "p2_quick" in pillars else parse_int_list(args.p2_batches)
        )
        for b in burst_batches:
            res = await run_p2_burst(
                b,
                base_url=args.base_url,
                model=model,
                api_key=args.api_key,
                enable_thinking=enable_thinking,
                max_tokens=args.p2_max_tokens,
                timeout=args.timeout,
                rng=rng,
                run_nonce=run_nonce,
            )
            all_results.append(res)
            print(
                f"  [P2-burst] B={b}: steady={res['steady_decode_tok_s']:.1f}, "
                f"wall={res['agg_wall_tok_s']:.1f} ({res['wall_over_steady_pct']:.1f}%), "
                f"itl_p50={res['chunk_itl_p50_ms']:.1f}ms, itl_p99={res['chunk_itl_p99_ms']:.1f}ms, err={res['errors']}"
            )

    # --- P2 Continuous Saturation ---
    if "p2_cont" in pillars or "p2_quick" in pillars:
        cont_batches = (
            [256] if "p2_quick" in pillars else parse_int_list(args.p2_cont_batches)
        )
        cont_dur = (
            min(args.p2_duration_s, 30.0)
            if "p2_quick" in pillars
            else args.p2_duration_s
        )
        for c in cont_batches:
            res = await run_p2_continuous(
                c,
                cont_dur,
                base_url=args.base_url,
                model=model,
                api_key=args.api_key,
                enable_thinking=enable_thinking,
                max_tokens=args.p2_max_tokens,
                timeout=args.timeout,
                rng=rng,
                run_nonce=run_nonce,
            )
            all_results.append(res)
            print(
                f"  [P2-cont] C={c} ({cont_dur:.0f}s): reqs={res['completed_requests']}, "
                f"sustained={res['sustained_tok_s']:.1f}, wall={res['agg_wall_tok_s']:.1f} "
                f"({res['wall_over_sustained_pct']:.1f}%), itl_p50={res['chunk_itl_p50_ms']:.1f}ms, "
                f"itl_p99={res['chunk_itl_p99_ms']:.1f}ms, err={res['errors']}"
            )

    print_summary_tables(all_results)

    payload = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "label": args.label,
        "base_url": args.base_url,
        "model": model,
        "max_model_len": max_model_len,
        "calibration": {
            "tokens_per_line": round(tpl, 3),
            "overhead_tokens": round(overhead, 1),
        },
        "config": vars(args),
        "results": all_results,
    }
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2))
        print(f"\n[saved] {out_path}")
    return payload


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Zero-cheat Prefill (P3), Concurrent Long-Context (P5), and Tail-Latency / Continuous-Arrival (P2) Benchmark"
    )
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default=None, help="Override auto-discovered model id")
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--label", default="round4")
    p.add_argument(
        "--suite",
        default="all",
        help="Comma-separated: all | quick | p3 | p5 | p5_mt | p2 | p2_burst | p2_cont",
    )
    p.add_argument(
        "--enable-thinking", choices=("auto", "true", "false"), default="false"
    )
    p.add_argument("--warmup-requests", type=int, default=2)
    p.add_argument("--p3-lens", default="8192,32768,65536,116000")
    p.add_argument("--p3-max-tokens", type=int, default=1)
    p.add_argument("--p3-repeats", type=int, default=1)
    p.add_argument(
        "--p5-cases", default="16x8192,32x8192,64x8192,16x32768,32x32768,64x32768"
    )
    p.add_argument("--p5-max-tokens", type=int, default=128)
    p.add_argument("--p5-mt-cases", default="8x32768,16x16384")
    p.add_argument("--p5-mt-followup-tokens", type=int, default=256)
    p.add_argument("--p2-batches", default="256,512,896")
    p.add_argument("--p2-cont-batches", default="256,512")
    p.add_argument("--p2-max-tokens", type=int, default=512)
    p.add_argument("--p2-duration-s", type=float, default=45.0)
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--seed", type=int, default=20261216)
    p.add_argument("--output", default=None, help="Path to write JSON results")
    return p


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    asyncio.run(run_benchmark(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
