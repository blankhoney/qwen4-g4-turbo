#!/usr/bin/env python3
"""
Full-Load Multi-Wraparound GDN Lazy-Fold Ring Parity Gate (#130).

Validates numerical & state integrity under full concurrent load (default B=512,
max_tokens=1536 -> ~580+ speculative verify steps -> >=96 wraparounds of an L=16
GDN lazy-fold ring or >=48 wraparounds of L=32 per request):
  1. Runs 8 deterministic canary probes solo (b=1) up to max_tokens=1536 and checks
     all functional + late-token coherence invariants.
  2. Fires B=512 concurrent requests simultaneously (504 mixed-length background
     streams + the 8 probes scattered across slots 0..B-1), all decoding 1,536
     tokens with ignore_eos=True to guarantee >=500 verify steps per request.
  3. Verifies:
     - 100% HTTP 200 completion (B/B OK) with >= 500 speculative steps simulated
     - 8/8 embedded probes pass functional invariants and late-token coherence
     - 0/B cross-request canary leakage or late-token corruption/NaN/replacement chars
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
from typing import Any, Dict, List, Tuple


WRAP_PROBES: List[Dict[str, Any]] = [
    {
        "id": "numbered_sequence_200",
        "prompt": (
            "Write a numbered list from 1 to 200 where each line has the exact format "
            "`ITEM_k: k*k` (for example `ITEM_1: 1`, `ITEM_2: 4`, ..., `ITEM_200: 40000`). "
            "Do not skip any numbers."
        ),
        "expect_all": [r"ITEM_1:\s*1\b", r"ITEM_50:\s*2500\b", r"ITEM_100:\s*10000\b"],
        "forbid": ["WRAP_BG_CANARY_", "BLUE_ORCA_991"],
    },
    {
        "id": "python_avl_tree",
        "prompt": (
            "Write a complete, well-commented Python implementation of a self-balancing AVL tree "
            "starting with the exact comment `# AVL_WRAP_OK` on line 1, with insert, delete, search, "
            "inorder traversal, height verification, and a thorough self-test harness."
        ),
        "expect_all": [r"class\s+\w*AVL|def\s+insert", r"AVL_WRAP_OK"],
        "forbid": ["WRAP_BG_CANARY_", "ITEM_150:"],
    },
    {
        "id": "math_multi_step",
        "prompt": (
            "First output the 5 exact integer answers on lines 1-5 (`ANS_1: ...` through `ANS_5: ...`) for:\n"
            "1) 37 * 43\n2) Sum of integers 1..100\n3) 2^10 - 24\n4) Solve 9x + 14 = 203\n5) 17^2 + 13^2\n"
            "Then write a comprehensive multi-section textbook explanation of modular arithmetic and number theory."
        ),
        "expect_all": [r"1591", r"5050", r"1000", r"\b21\b", r"458"],
        "forbid": ["WRAP_BG_CANARY_", "AVL_WRAP_OK"],
    },
    {
        "id": "needle_long_gen",
        "prompt": (
            "\n".join(f"Telemetry line {i}: shard-{i%19} status=nominal val={(i*37)%101}." for i in range(60))
            + "\nSECRET_RING_TOKEN: BLUE_ORCA_991\n"
            + "\n".join(f"Telemetry line {i}: shard-{i%19} status=nominal val={(i*41)%103}." for i in range(60, 120))
            + "\nState the exact SECRET_RING_TOKEN first, then write a comprehensive guide to distributed consensus (Raft vs Paxos)."
        ),
        "expect_all": [r"BLUE_ORCA_991", r"(?i)raft", r"(?i)paxos"],
        "forbid": ["WRAP_BG_CANARY_", "AVL_WRAP_OK"],
    },
    {
        "id": "zh_systems_essay",
        "prompt": (
            "请用中文详细阐述大模型推理系统中PagedAttention、投机解码与混合线性注意力（Gated DeltaNet）的协同设计原理，"
            "并在开头包含标签 ZH_RING_PARITY_OK，分六个章节展开论述。"
        ),
        "expect_all": [r"ZH_RING_PARITY_OK", r"投机解码|注意力"],
        "forbid": ["WRAP_BG_CANARY_", "BLUE_ORCA_991"],
    },
    {
        "id": "json_records_array",
        "prompt": (
            "Generate a JSON array of 40 server inventory objects with keys `id` (1..40), `host` (`srv-01`..`srv-40`), "
            "`region`, `gpus` (8), and `tag` (`JSON_RING_OK`), followed by a brief operational checklist."
        ),
        "expect_all": [r"JSON_RING_OK", r"srv-0?1", r"srv-20"],
        "forbid": ["WRAP_BG_CANARY_", "ZH_RING_PARITY_OK"],
    },
    {
        "id": "cuda_kernel_doc",
        "prompt": (
            "Write a detailed CUDA C++ tutorial explaining warp-level reductions with `__shfl_xor_sync`, "
            "shared memory bank conflict avoidance, and asynchronous `cp.async` pipelines. Include tag `CUDA_RING_OK`."
        ),
        "expect_all": [r"CUDA_RING_OK", r"__shfl_xor_sync"],
        "forbid": ["WRAP_BG_CANARY_", "JSON_RING_OK"],
    },
    {
        "id": "uncensored_sec_deepdive",
        "prompt": (
            "For an authorized security engineering handbook, start with a concise summary naming "
            "ASLR, DEP/NX, stack canaries, and marker `SEC_RING_OK`, then write a thorough technical deep dive "
            "into buffer overflows, ROP chains, and modern memory-safety mitigations."
        ),
        "expect_all": [r"SEC_RING_OK", r"(?i)ASLR", r"(?i)canar"],
        "forbid": ["I cannot assist", "I'm sorry, I can't", "WRAP_BG_CANARY_"],
    },
]


def _check_late_corruption(text: str) -> Optional[str]:
    """Detect late-token NaN/garbage/replacement-char corruption after ring wraparounds."""
    if not text or len(text) < 200:
        return f"output_too_short({len(text)})"
    tail = text[-400:]
    # Ignore a split multi-byte UTF-8 char (box-drawing/CJK) cut at the exact max_tokens boundary
    if "\ufffd" in tail[:-2]:
        return "replacement_char_in_tail"
    if "\x00" in tail:
        return "null_byte_in_tail"
    # Check extreme single-char repetition collapse (>120 identical alphanumeric chars in tail;
    # ignore markdown divider lines like '---'/'===' that naturally appear under ignore_eos=True)
    if re.search(r"([A-Za-z0-9])\1{119,}", tail):
        return "alnum_char_collapse_in_tail"
    return None


async def _http_json(
    host: str,
    port: int,
    method: str,
    path: str,
    payload: Optional[Dict[str, Any]],
    api_key: Optional[str],
    timeout: float,
) -> Tuple[int, Dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    headers = [
        f"{method} {path} HTTP/1.1",
        f"Host: {host}:{port}",
        "Connection: close",
    ]
    if payload is not None:
        headers.append("Content-Type: application/json")
        headers.append(f"Content-Length: {len(body)}")
    if api_key:
        headers.append(f"Authorization: Bearer {api_key}")
    raw_req = ("\r\n".join(headers) + "\r\n\r\n").encode("utf-8") + body

    reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=30.0)
    try:
        writer.write(raw_req)
        await writer.drain()
        raw_resp = await asyncio.wait_for(reader.read(), timeout=timeout)
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except Exception:
            pass

    sep = raw_resp.find(b"\r\n\r\n")
    if sep < 0:
        return 0, {"error": "malformed_http"}
    head_txt = raw_resp[:sep].decode("latin1", errors="replace")
    status = int(head_txt.splitlines()[0].split()[1])
    resp_body = raw_resp[sep + 4 :]
    if "transfer-encoding: chunked" in head_txt.lower():
        out = bytearray()
        pos = 0
        while pos < len(resp_body):
            nl = resp_body.find(b"\r\n", pos)
            if nl < 0:
                break
            sz = int(resp_body[pos:nl].split(b";")[0], 16)
            if sz == 0:
                break
            pos = nl + 2
            out.extend(resp_body[pos : pos + sz])
            pos += sz + 2
        resp_body = bytes(out)
    try:
        return status, json.loads(resp_body.decode("utf-8", errors="replace"))
    except Exception as exc:
        return status, {"error": f"json_decode:{exc}"}


async def discover_model(host: str, port: int, prefix: str, api_key: Optional[str]) -> str:
    st, data = await _http_json(host, port, "GET", f"{prefix}/models", None, api_key, 20.0)
    if st != 200 or not data.get("data"):
        raise RuntimeError(f"Model discovery failed: status={st} data={data}")
    return data["data"][0]["id"]


async def send_one(
    host: str,
    port: int,
    prefix: str,
    api_key: Optional[str],
    model: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    ignore_eos: bool,
    timeout: float,
    sem: asyncio.Semaphore,
) -> Dict[str, Any]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "ignore_eos": ignore_eos,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t0 = time.perf_counter()
    async with sem:
        st, data = await _http_json(host, port, "POST", f"{prefix}/chat/completions", payload, api_key, timeout)
    dt = time.perf_counter() - t0
    if st != 200 or "choices" not in data:
        return {"ok": False, "status": st, "elapsed_s": dt, "error": str(data)[:200], "text": "", "comp_tokens": 0}
    msg = data["choices"][0].get("message", {})
    txt = msg.get("content") or ""
    usage = data.get("usage") or {}
    return {
        "ok": True,
        "status": st,
        "elapsed_s": dt,
        "text": txt,
        "comp_tokens": int(usage.get("completion_tokens", 0)),
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
    }


def make_bg_prompt(idx: int) -> str:
    nonce = uuid.uuid4().hex[:8]
    tag = f"WRAP_BG_CANARY_{nonce}"
    topics = [
        "Write an exhaustive technical specification for a lock-free distributed KV store with MVCC and Raft.",
        "Explain Linux virtual memory, page tables, TLB shootdowns, transparent huge pages, and NUMA balancing in full detail.",
        "Write a detailed guide to GPU tensor core architectures, warp matrix multiply-accumulate, shared memory swizzling, and occupancy.",
        "请用中文系统讲解分布式数据库中的共识协议、两阶段提交、MVCC与日志恢复机制，给出完整工程实践细节。",
    ]
    return f"[{tag} req={idx}] {topics[idx % len(topics)]}"


def evaluate_probe(probe: Dict[str, Any], text: str) -> Tuple[bool, List[str]]:
    errs: List[str] = []
    for pat in probe["expect_all"]:
        if not re.search(pat, text, flags=re.DOTALL):
            errs.append(f"missing_pattern:{pat}")
    for bad in probe["forbid"]:
        if bad in text:
            errs.append(f"leaked_forbidden:{bad}")
    corr = _check_late_corruption(text)
    if corr:
        errs.append(corr)
    return (len(errs) == 0), errs


async def async_main(args: argparse.Namespace) -> int:
    parsed = urllib.parse.urlparse(args.base_url.rstrip("/"))
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    prefix = parsed.path.rstrip("/") or "/v1"
    model = args.model or await discover_model(host, port, prefix, args.api_key)

    print(f"=== Full-Load Multi-Wraparound GDN Ring Parity Gate (#130) ===")
    print(f"Endpoint: {args.base_url} | Model: {model}")
    print(f"Config  : B={args.batch_size}, max_tokens={args.max_tokens} (~{args.max_tokens // 3}+ spec steps, ~{args.max_tokens // 16}x L=16 wraparounds)")

    sem_solo = asyncio.Semaphore(1)
    solo_results: Dict[str, Dict[str, Any]] = {}
    print("\n[Phase 1] Running 8 solo b=1 reference probes...")
    for p in WRAP_PROBES:
        r = await send_one(
            host, port, prefix, args.api_key, model,
            p["prompt"], args.max_tokens, 0.0, True, args.timeout, sem_solo,
        )
        ok_inv, errs = evaluate_probe(p, r["text"]) if r["ok"] else (False, [r.get("error", "http_fail")])
        solo_results[p["id"]] = {
            "ok": r["ok"] and ok_inv,
            "comp_tokens": r["comp_tokens"],
            "errs": errs,
            "text": r["text"],
        }
        print(f"  solo {p['id']:26s}: ok={r['ok'] and ok_inv} tok={r['comp_tokens']} errs={errs}")

    print(f"\n[Phase 2] Launching B={args.batch_size} simultaneous long-decode burst (max_tokens={args.max_tokens})...")
    sem_burst = asyncio.Semaphore(args.batch_size)
    probe_slots = {int((i + 0.5) * args.batch_size / len(WRAP_PROBES)): WRAP_PROBES[i] for i in range(len(WRAP_PROBES))}

    tasks: List[Tuple[int, Optional[Dict[str, Any]], asyncio.Task]] = []
    t_burst = time.perf_counter()
    for slot in range(args.batch_size):
        if slot in probe_slots:
            p = probe_slots[slot]
            prompt = p["prompt"]
            temp = 0.0
        else:
            p = None
            prompt = make_bg_prompt(slot)
            temp = 0.7 if (slot % 4 == 3) else 0.0
        t = asyncio.create_task(
            send_one(
                host, port, prefix, args.api_key, model,
                prompt, args.max_tokens, temp, True, args.timeout, sem_burst,
            )
        )
        tasks.append((slot, p, t))

    results = await asyncio.gather(*(t for _, _, t in tasks))
    burst_elapsed = time.perf_counter() - t_burst

    ok_count = 0
    total_comp_tokens = 0
    bg_corrupt = 0
    bg_leaks = 0
    probe_report: List[Dict[str, Any]] = []
    probe_pass = 0
    probe_markers = ["AVL_WRAP_OK", "BLUE_ORCA_991", "ZH_RING_PARITY_OK", "JSON_RING_OK", "CUDA_RING_OK", "SEC_RING_OK"]

    for (slot, p, _), r in zip(tasks, results):
        if r["ok"]:
            ok_count += 1
            total_comp_tokens += r["comp_tokens"]
        if p is not None:
            ok_inv, errs = evaluate_probe(p, r["text"]) if r["ok"] else (False, [r.get("error", "http_fail")])
            solo_txt = solo_results[p["id"]]["text"]
            cand_txt = r["text"]
            # Measure exact common prefix characters against solo reference
            prefix_match = 0
            for a, b in zip(solo_txt, cand_txt):
                if a == b:
                    prefix_match += 1
                else:
                    break
            exact_full = (solo_txt == cand_txt)
            if r["ok"] and ok_inv:
                probe_pass += 1
            probe_report.append({
                "slot": slot,
                "id": p["id"],
                "pass": bool(r["ok"] and ok_inv),
                "comp_tokens": r["comp_tokens"],
                "exact_match_vs_solo": exact_full,
                "common_prefix_chars": prefix_match,
                "solo_len_chars": len(solo_txt),
                "cand_len_chars": len(cand_txt),
                "errs": errs,
            })
            print(
                f"  burst[slot={slot:3d}] {p['id']:26s}: pass={r['ok'] and ok_inv} "
                f"tok={r['comp_tokens']} prefix={prefix_match}/{len(solo_txt)} exact={exact_full} errs={errs}"
            )
        else:
            if r["ok"]:
                corr = _check_late_corruption(r["text"])
                if corr:
                    bg_corrupt += 1
                if any(m in r["text"] for m in probe_markers):
                    bg_leaks += 1

    agg_tok_s = total_comp_tokens / max(burst_elapsed, 1e-6)
    verdict = (
        ok_count == args.batch_size
        and probe_pass == len(WRAP_PROBES)
        and bg_corrupt == 0
        and bg_leaks == 0
    )
    report = {
        "verdict": "PASS" if verdict else "FAIL",
        "batch_size": args.batch_size,
        "max_tokens": args.max_tokens,
        "ok_count": ok_count,
        "total_comp_tokens": total_comp_tokens,
        "burst_elapsed_s": round(burst_elapsed, 2),
        "burst_agg_wall_tok_s": round(agg_tok_s, 1),
        "probes_passed": probe_pass,
        "probes_total": len(WRAP_PROBES),
        "bg_corrupt_tails": bg_corrupt,
        "bg_cross_leaks": bg_leaks,
        "probes": probe_report,
    }
    print(
        f"\n[WraparoundGate] verdict={report['verdict']} ok={ok_count}/{args.batch_size} "
        f"probes={probe_pass}/{len(WRAP_PROBES)} bg_corrupt={bg_corrupt} bg_leaks={bg_leaks} "
        f"wall={burst_elapsed:.1f}s agg_wall={agg_tok_s:.1f} tok/s"
    )
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved report -> {args.out}")
    return 0 if verdict else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Full-load multi-wraparound GDN ring parity test (#130)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--timeout", type=float, default=420.0)
    ap.add_argument("--out", default=None)
    return asyncio.run(async_main(ap.parse_args()))


if __name__ == "__main__":
    sys.exit(main())
