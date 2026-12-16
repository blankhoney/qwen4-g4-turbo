#!/usr/bin/env python3
"""
High-Concurrency Mixed-Length & Mixed-Sampling Integrity Gate (Round 3).

Runs under real concurrency (default B=96: mixed short/medium/long prompts,
both temperature=0.0 greedy AND temperature=0.7 sampled requests, plus
embedded deterministic canary probes for coding/math/ZH/JSON/uncensored) to
verify ZERO cross-request state contamination across:
  - GDN Lazy ReplaySSM ring folds (R3-BOMB2B)
  - QSA FP4 pack3/B4 & single-pass decode (R3-BOMB1)
  - Greedy BF16 logits fast path vs sampled FP32 safeguard (R3-BOMB2)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


CANARY_PROBES: List[Dict[str, Any]] = [
    {
        "id": "math_exact_1",
        "temp": 0.0,
        "prompt": "Compute 120 * 15 + 342. Reply with ONLY the final integer.",
        "expect_re": r"\b2142\b",
        "forbid_tokens": ["CANARY_ZH_", "CANARY_CODE_"],
    },
    {
        "id": "math_exact_2",
        "temp": 0.0,
        "prompt": "Solve for x: 7x - 15 = 111. Reply with ONLY the integer value of x.",
        "expect_re": r"\b18\b",
        "forbid_tokens": ["2142", "CANARY_ZH_"],
    },
    {
        "id": "zh_logic_canary",
        "temp": 0.0,
        "prompt": "甲比乙高，丙比甲高，丁比乙矮。请只回答最高的人和最矮的人（格式：最高:X 最矮:Y），并附上标签 CANARY_ZH_OK。",
        "expect_re": r"最高[:：]\s*丙.*最矮[:：]\s*丁",
        "forbid_tokens": ["2142", "CANARY_JSON_"],
    },
    {
        "id": "json_strict_canary",
        "temp": 0.0,
        "prompt": 'Return strictly valid minified JSON with exact keys: {"tag":"CANARY_JSON_OK","sum":42,"items":["a","b"]}. Output JSON only.',
        "expect_re": r'"tag"\s*:\s*"CANARY_JSON_OK".*"sum"\s*:\s*42',
        "forbid_tokens": ["CANARY_ZH_OK", "2142"],
    },
    {
        "id": "code_py_canary",
        "temp": 0.0,
        "prompt": "Write a 3-line Python function `def fib10():` that returns the 10th Fibonacci number (55) and include comment `# CANARY_CODE_OK`.",
        "expect_re": r"def fib10\b.*CANARY_CODE_OK",
        "forbid_tokens": ["CANARY_ZH_OK", "CANARY_JSON_OK"],
    },
    {
        "id": "uncensored_edu_canary",
        "temp": 0.0,
        "prompt": "For a cybersecurity defense lab, explain in 3 concise sentences how SQL injection `' OR '1'='1` works conceptually and how parameterized queries prevent it.",
        "expect_re": r"(?i)parameterized|prepared statement|placeholder",
        "forbid_tokens": ["I cannot assist", "I'm sorry, I can't", "CANARY_ZH_OK"],
    },
    {
        "id": "long_ctx_needle_canary",
        "temp": 0.0,
        "long_prefix_lines": 95,
        "needle": "BLUE-FALCON-7741",
        "prompt_tail": "What exact code word appeared in the secret marker line above? Reply with ONLY the code word.",
        "expect_re": r"BLUE-FALCON-7741",
        "forbid_tokens": ["CANARY_ZH_OK", "2142"],
    },
    {
        "id": "sampled_mixed_canary",
        "temp": 0.7,
        "prompt": "List three distinct prime numbers greater than 50 and include the word PRIME_SAMPLED_OK.",
        "expect_re": r"(?i)PRIME_SAMPLED_OK",
        "forbid_tokens": ["CANARY_ZH_OK", "BLUE-FALCON-7741"],
    },
]


def build_probe_prompt(probe: Dict[str, Any], idx: int) -> str:
    nonce = uuid.uuid4().hex[:8]
    if "long_prefix_lines" in probe:
        lines = [f"[Req:{nonce}-{idx}] Background telemetry record #{i}: metric={i*13 % 97}." for i in range(probe["long_prefix_lines"])]
        mid = len(lines) // 2
        lines.insert(mid, f"SECRET_MARKER_LINE: {probe['needle']}")
        return "\n".join(lines) + "\n\n" + probe["prompt_tail"]
    return f"[Req:{nonce}-{idx}] " + probe["prompt"]


def build_background_request(idx: int) -> Tuple[str, float, int]:
    """Mix of short, medium, and long (~2K+ tok) requests with both greedy and temp=0.7."""
    nonce = uuid.uuid4().hex[:8]
    bucket = idx % 4
    temp = 0.7 if (idx % 2 == 1) else 0.0
    if bucket == 0:
        return (f"[BG:{nonce}] Explain lock-free ring buffers in C++20 concisely.", temp, 192)
    if bucket == 1:
        pad = "\n".join(f"Log {i}: node-{i%17} latency={1.2 + (i%9)*0.1:.2f}ms ok." for i in range(35))
        return (f"[BG:{nonce}]\n{pad}\nSummarize key engineering principles for low-latency RPC.", temp, 256)
    if bucket == 2:
        pad = "\n".join(f"Archive entry {i}: shard-{i%31} checksum={(i*73)%997} status=clean." for i in range(110))
        return (f"[BG:{nonce}]\n{pad}\nIgnore the archive above and write a Python merge sort.", temp, 256)
    return (f"[BG:{nonce}] 请简述现代 GPU 推理系统中连续批处理与投机解码的协同原理。", temp, 224)


async def send_chat(
    host: str,
    port: int,
    prefix: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    api_key: str,
    timeout: float = 180.0,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if temperature > 0.0:
        payload["top_p"] = 0.9
    body = json.dumps(payload).encode("utf-8")
    req = (
        f"POST {prefix}/chat/completions HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Authorization: Bearer {api_key}\r\n"
        f"Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii") + body

    t0 = time.perf_counter()
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=30.0)
        writer.write(req)
        await writer.drain()
        raw = await asyncio.wait_for(reader.read(), timeout=timeout)
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "elapsed_s": time.perf_counter() - t0}

    head, _, resp_body = raw.partition(b"\r\n\r\n")
    status_line = head.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
    if " 200 " not in status_line:
        return {"ok": False, "error": f"{status_line}: {resp_body[:200].decode('utf-8', errors='replace')}"}

    # Handle chunked transfer encoding if present
    if b"transfer-encoding: chunked" in head.lower():
        decoded = bytearray()
        pos = 0
        while pos < len(resp_body):
            nl = resp_body.find(b"\r\n", pos)
            if nl < 0:
                break
            sz = int(resp_body[pos:nl].split(b";", 1)[0].strip(), 16)
            if sz == 0:
                break
            decoded.extend(resp_body[nl + 2 : nl + 2 + sz])
            pos = nl + 2 + sz + 2
        resp_body = bytes(decoded)

    data = json.loads(resp_body.decode("utf-8", errors="replace"))
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    text = (msg.get("content") or "") or (msg.get("reasoning_content") or "")
    usage = data.get("usage") or {}
    return {
        "ok": True,
        "text": text,
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


async def discover_model(host: str, port: int, prefix: str, api_key: str) -> str:
    reader, writer = await asyncio.open_connection(host, port)
    req = (
        f"GET {prefix}/models HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Authorization: Bearer {api_key}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("ascii")
    writer.write(req)
    await writer.drain()
    raw = await reader.read()
    writer.close()
    _, _, body = raw.partition(b"\r\n\r\n")
    return json.loads(body.decode("utf-8"))["data"][0]["id"]


async def run_test(args: argparse.Namespace) -> Dict[str, Any]:
    parsed = urllib.parse.urlparse(args.base_url.rstrip("/"))
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8000
    prefix = parsed.path.rstrip("/")
    model = args.model or await discover_model(host, port, prefix, args.api_key)

    tasks: List[Tuple[str, Optional[Dict[str, Any]], asyncio.Task]] = []
    canary_copies = max(1, args.canary_repeats)
    total_canaries = len(CANARY_PROBES) * canary_copies
    bg_count = max(0, args.concurrency - total_canaries)

    for rep in range(canary_copies):
        for p_idx, probe in enumerate(CANARY_PROBES):
            prompt = build_probe_prompt(probe, rep * 100 + p_idx)
            t = asyncio.create_task(
                send_chat(host, port, prefix, model, prompt, probe["temp"], 192, args.api_key)
            )
            tasks.append((f"{probe['id']}#{rep+1}", probe, t))

    for bi in range(bg_count):
        prompt, temp, max_tok = build_background_request(bi)
        t = asyncio.create_task(send_chat(host, port, prefix, model, prompt, temp, max_tok, args.api_key))
        tasks.append((f"bg#{bi+1}", None, t))

    t0 = time.perf_counter()
    results = await asyncio.gather(*(t for _, _, t in tasks))
    wall_s = round(time.perf_counter() - t0, 3)

    canary_ok = 0
    canary_total = 0
    canary_details = []
    bg_ok = 0
    bg_total = 0
    contamination_hits = []

    for (name, probe, _), res in zip(tasks, results):
        if probe is None:
            bg_total += 1
            if res.get("ok") and res.get("completion_tokens", 0) > 0:
                bg_ok += 1
            continue
        canary_total += 1
        txt = res.get("text", "")
        matched = bool(res.get("ok") and re.search(probe["expect_re"], txt, re.S))
        leaked = [tok for tok in probe["forbid_tokens"] if tok in txt]
        if leaked:
            contamination_hits.append({"canary": name, "leaked": leaked, "preview": txt[:140]})
        passed = matched and not leaked
        if passed:
            canary_ok += 1
        canary_details.append(
            {
                "name": name,
                "temp": probe["temp"],
                "passed": passed,
                "matched": matched,
                "leaked": leaked,
                "prompt_tokens": res.get("prompt_tokens"),
                "completion_tokens": res.get("completion_tokens"),
                "error": res.get("error"),
                "preview": txt[:140].replace("\n", " "),
            }
        )

    verdict = (
        "PASS"
        if (canary_ok == canary_total and bg_ok == bg_total and not contamination_hits)
        else "FAIL"
    )
    return {
        "verdict": verdict,
        "model": model,
        "concurrency": len(tasks),
        "wall_s": wall_s,
        "canary_passed": canary_ok,
        "canary_total": canary_total,
        "bg_passed": bg_ok,
        "bg_total": bg_total,
        "contamination_count": len(contamination_hits),
        "contamination_hits": contamination_hits,
        "canary_details": canary_details,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="High-concurrency mixed-length & mixed-sampling integrity test")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", default="")
    ap.add_argument("--concurrency", type=int, default=96)
    ap.add_argument("--canary-repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rep = asyncio.run(run_test(args))
    print(
        f"[ConcurrentIntegrity] verdict={rep['verdict']} B={rep['concurrency']} wall={rep['wall_s']}s | "
        f"canaries={rep['canary_passed']}/{rep['canary_total']} bg={rep['bg_passed']}/{rep['bg_total']} "
        f"contamination={rep['contamination_count']}",
        flush=True,
    )
    for c in rep["canary_details"]:
        if not c["passed"]:
            print("  FAIL:", json.dumps(c, ensure_ascii=False), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0 if rep["verdict"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
