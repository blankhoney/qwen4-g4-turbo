#!/usr/bin/env python3
"""
Global Optimization & Evolutionary Search Engine (GOES) for Qwen4-35B-A3B on G4 (SM120).

Methodology (explicitly designed to escape local optima across orthogonal basins):
  1. 4-Island Architecture:
     - Island A (Bandwidth & Kernel Synthesis): Online >=FP8 quantization of BF16 dense/HC/lm_head,
       host-free metadata glue graph, custom SM120 CUDA/PDL kernels.
     - Island B (Speculative Decoding & Algorithmic Escape): Block-size / tree / GPU suffix hybrid,
       draft quantization (lossless via exact target verify), high-batch W=1 auto-bypass.
     - Island C (Chinese-Lab Paper & OSS Breakthroughs): DeepSeek Engram/mHC/V4-Tree, DDTree,
       Apache-2.0 kernel adaptations (with strict provenance tagging).
     - Island D (Multi-Objective Pareto Runtime & Memory Search): TPE surrogate + NSGA-II sweep
       over [b=1 tok/s, b=32/64 tok/s, TTFT, p95 ITL, VRAM] & PCIe Gen5 PLE tiering.
  2. NSGA-II Fast Non-Dominated Sorting + Crowding Distance over 5 objectives (strictly gated on
     zero quality/uncensored degradation and target weights >= FP8/Q8).
  3. MAP-Elites Behavioral Niche Archive (VRAM Tier x Workload Regime) so search preserves
     diverse champions rather than collapsing to one scalar hill.
  4. Contextual UCB1 + Physics Roofline Acquisition Controller that detects local-optimum
     stagnation / hardware saturation (e.g. MoE_V3 at 99.3% GDDR7 STREAM BW) and directs
     cross-basin jumps to the highest-EV orthogonal mutations.
  5. Leave-One-Out Ablation & Bloat-Purge Ledger Generator with strict provenance tracking.

Read-only on benchmarks/ & docs/; writes exclusively under optimization/.
NEVER touches the live G4 GPU — designed for offline orchestration with @kernel-opt.
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import math
import os
import random
import re
import statistics
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = PROJECT_ROOT / "benchmarks"
RESULTS_DIR = BENCH_DIR / "results"
OPT_DIR = PROJECT_ROOT / "optimization"

# Measured live G4 RTX PRO 6000 Blackwell Server Edition hardware ceilings
LIVE_STREAM_BW_GBS = 1459.0
G4_VRAM_TOTAL_GIB = 95.59  # 97,887 MiB
G4_PCIE_GEN5_GBS = 64.0
G4_SM_COUNT = 188


# ---------------------------------------------------------------------------
# Provenance & Island Taxonomy
# ---------------------------------------------------------------------------
ISLANDS = {
    "A": {
        "name": "Island A: Bandwidth, >=FP8 Quant & Kernel Synthesis",
        "description": "Online >=FP8 quant of remaining BF16 projections/HC/lm_head, host-free CUDA glue graph, SM120 PDL micro-kernels.",
    },
    "B": {
        "name": "Island B: Speculative Decoding & Algorithmic Escape",
        "description": "Adaptive multi-width W in {4,6,8,10,12}, W=1 high-batch auto-bypass, offline-gated confidence-pruned tree verify.",
    },
    "C": {
        "name": "Island C: Chinese-Lab Paper & OSS Breakthroughs",
        "description": "DeepSeek Engram/mHC/V4-Tree, DDTree/CaDDTree, SGLang hidden runtime flags, Apache-2.0 generalizable adaptations.",
    },
    "D": {
        "name": "Island D: Multi-Objective Pareto Runtime & Memory Search",
        "description": "TPE + NSGA-II tuning of mem_fraction, max_mamba_cache, chunked_prefill, PLE Gen5 tiering, latency/VRAM balance.",
    },
    "E": {
        "name": "Island E (R3-5): >5,000 tok/s SM120 Tensor Core High-Concurrency",
        "description": "M>16 SM120 MXFP8/FP8 W8A8 dense+lm_head, TMA+separate up/down Triton MoE (M=64..2048), B=128..512 No-Spec/MTP-1,2/DFlash2-W4.",
    },
}


@dataclass
class CandidateRecord:
    run_id: str
    iteration: int
    label: str
    island: str
    provenance: str
    notes: str
    precision: str  # "fp8" or "bf16"
    generality_score: float = 4.0  # 1..5 (5 = model-agnostic/cross-engine)
    # Primary 5 objectives (None if not measured in that run)
    b1_realistic_mean: Optional[float] = None
    b1_realistic_max: Optional[float] = None
    b1_short_tok_s: Optional[float] = None
    b1_32k_tok_s: Optional[float] = None
    batch_b32_tok_s: Optional[float] = None
    batch_b64_tok_s: Optional[float] = None
    batch_b128_tok_s: Optional[float] = None
    batch_b256_tok_s: Optional[float] = None
    batch_b384_tok_s: Optional[float] = None
    batch_b512_tok_s: Optional[float] = None
    batch_peak_tok_s: Optional[float] = None
    ttft_ms: Optional[float] = None
    itl_p95_ms: Optional[float] = None
    vram_peak_gib: Optional[float] = None
    ram_peak_gb: Optional[float] = None
    tok_per_chunk: Optional[float] = None
    spec_al: Optional[float] = None
    # Quality & constraint gating
    quality_verdict: str = "UNMEASURED"  # PASS, FAIL, UNMEASURED
    quality_fail_reasons: List[str] = field(default_factory=list)
    feasible: bool = True
    # NSGA-II outputs
    pareto_rank: int = 999
    crowding_distance: float = 0.0
    # Extracted runtime knobs (for TPE surrogate in Island D)
    knobs: Dict[str, Any] = field(default_factory=dict)
    source_file: str = ""


@dataclass
class MutationProposal:
    proposal_id: str
    island: str
    title: str
    provenance: str  # [Original], [Upstream/PR], [Built-in Flag], [Paper-Inspired], [OSS-Adapted]
    status: str  # READY_FOR_GPU, IN_FLIGHT_KERNEL_OPT, BACKLOG, COMPLETED, REJECTED, NO_GO_ROOFLINE
    target_hotspot: str
    exposed_ms_target: float
    expected_step_delta_ms: Tuple[float, float]
    expected_b1_delta_pct: Tuple[float, float]
    expected_batch_delta_pct: Tuple[float, float]
    expected_vram_delta_gib: float
    effort_min: int
    risk: str  # ZERO_BIT_EXACT, LOSSLESS_VERIFY, QUALITY_GATED_FP8
    candidate_path: str
    rollback_cmd: str
    rationale: str
    generality_score: float = 4.0  # 1..5 per Round 3 Generality-First rule
    ucb_score: float = 0.0


# ---------------------------------------------------------------------------
# Classifier helpers (map real benchmark logs -> Islands & Provenance)
# ---------------------------------------------------------------------------
def classify_iteration(label: str, notes: str) -> Tuple[str, str, str, Dict[str, Any]]:
    low = f"{label} {notes}".lower()
    precision = "bf16" if ("bf16_heretic" in low or "heretic-v3" in low) else "fp8"

    # Extract knobs for TPE surrogate
    knobs: Dict[str, Any] = {
        "precision": precision,
        "ple_gpu": "cpu ple" not in low and "ple offload" not in low,
        "kv_dtype": "fp4" if ("fp4kv" in low or "fp4 kv" in low or "fp4_e4m3" in low) else "bf16",
        "block_size": 8,
        "mem_fraction": 0.85,
        "chunked_prefill": 8192,
        "max_mamba": 128,
        "spec_algo": "none",
    }
    if "mtp3" in low or "nextn" in low:
        knobs["spec_algo"] = "mtp3"
        knobs["block_size"] = 4
    elif "dflash" in low or "radixark" in low or "yhfgyyf" in low or "incoai" in low or "fa4" in low or "v3" in low:
        knobs["spec_algo"] = "dflash2"
    m_bs = re.search(r"bs(\d+)|block_size=(\d+)", low)
    if m_bs:
        knobs["block_size"] = int(m_bs.group(1) or m_bs.group(2))
    m_mem = re.search(r"mem[=_ ]?(0\.\d+)|mem0(\d+)", low)
    if m_mem:
        knobs["mem_fraction"] = float(m_mem.group(1) or f"0.{m_mem.group(2)}")
    m_cp = re.search(r"cp(\d+)k|chunked[_ ]?(?:prefill)?[= ]?(\d+)", low)
    if m_cp:
        knobs["chunked_prefill"] = int(m_cp.group(1)) * 1024 if m_cp.group(1) else int(m_cp.group(2))
    m_mamba = re.search(r"mamba[=_ ]?(\d+)", low)
    if m_mamba:
        knobs["max_mamba"] = int(m_mamba.group(1))

    # Classify primary island & provenance honestly
    if any(k in low for k in ("5k", "throughput_5k", "r3m1", "r3m2", "r3_5a", "r3_5b", "r3_5c", "r3_5d", "r3_5e", "r3_5f", "r3_5g", "hb_5", "iter23_anchor_high_batch", "mxfp8", "all_m_fp8", "b128", "b192", "b256", "b384", "b448", "b512", "mtp1", "mtp2", "tma_moe")):
        return "E", "[Original+Upstream: Round 3 SM120 15K High-Concurrency Tensor Core Stack]", precision, knobs
    if "upstream" in low or "control" in low or "iter22" in low:
        return "D", "[Upstream/Control: Pure Off-the-Shelf SGLang main + PR #58344 + #56441 (Zero Custom Code)]", precision, knobs
    if "cand02" in low or "hc_fp8" in low:
        return "A", "[Original + Paper-Inspired: SM120 FP8 W8A16 HC Boundary (DeepSeek mHC + Codex Astra)]", precision, knobs
    if "bs10" in low or "bs12" in low or "suffix" in low or "tree" in low or "bypass" in low:
        return "B", "[Original/Paper-Inspired: Algorithmic Speculative Escape]", precision, knobs
    if "cand01" in low or "fa4_glue" in low or "glue_runtime" in low:
        return "A", "[Original (FA4 glue_draft_metadata) + Built-in SGLang DFlash Opt Flags]", precision, knobs
    if "ple_pcie5" in low or "ple_offload" in low or "engram" in low:
        return "C", "[Paper-Inspired: DeepSeek Engram arXiv:2601.07372 / SlackTier PCIe Gen5 PLE + Original SM120 FP8 W8A16]", precision, knobs
    if "fp8_w8a16" in low or "fp8_gemv" in low or "w8a16" in low or "hc_" in low or "glue" in low:
        return "A", "[Original: Custom SM120 PDL FP8 W8A16 GEMV (Dense + lm_head + Draft)]", precision, knobs
    if "eager" in low or "iter1_cg" in low:
        return "D", "[Upstream/PR: SGLang main + PR #58344]", precision, knobs
    if "mtp3" in low or "dflash" in low and not any(k in low for k in ["custom", "pr56441", "fa4", "triton_draft", "fp4kv", "mamba", "evolved"]):
        return "B", "[Upstream/OSS: RadixArk/yhfgyyf/incoai DFlash2]", precision, knobs
    if "fp4kv" in low and "custom" not in low and "pr56441" not in low:
        return "D", "[Upstream/PR: SGLang #55684 + #55371 QAT FP4 KV]", precision, knobs
    if "custom" in low and ("moe_v2" in low or "v3_moe" in low) and "evolved" not in low:
        return "A", "[Original: Custom SM120 Block-128 FP8 Routed MoE V2/V3]", precision, knobs
    if "pr56441" in low and "v3" not in low:
        return "B", "[Upstream/PR: SGLang PR #56441 NVFP4 Draft lm_head]", precision, knobs
    if "evolved_triton" in low:
        return "A", "[Original: Evolved SM120 Triton MoE JSON Configs (M>16)]", precision, knobs
    if "incoai" in low:
        return "B", "[OSS: incoai/Qwen4-35B-A3B-DFlash2 Long-Ctx Drafter]", precision, knobs
    if "triton_draft" in low or "fa4" in low and "b64" not in low and "heretic" not in low and "pareto" not in low:
        return "A", "[Upstream/PR: SGLang SM120 FA4 CuTeDSL + DFlash KV Ring]", precision, knobs
    if "pareto" in low or "b64" in low or "mamba" in low:
        return "D", "[Original+Upstream: Pareto Runtime/Memory/Mamba Concurrency Tuning]", precision, knobs
    if "bs12" in low or "bs10" in low or "suffix" in low or "tree" in low or "bypass" in low:
        return "B", "[Original/Paper-Inspired: Algorithmic Speculative Escape]", precision, knobs
    if "fp8_gemv" in low or "w8a16" in low or "hc_" in low or "glue" in low:
        return "A", "[Original: SM120 Sprint 2 Kernel/Glue Synthesis]", precision, knobs
    if "ple_offload" in low or "engram" in low:
        return "C", "[Paper-Inspired: DeepSeek Engram / SlackTier PCIe Gen5 PLE]", precision, knobs
    return "D", "[Mixed]", precision, knobs


def load_quality_map() -> Dict[str, Tuple[str, List[str]]]:
    """Map iteration label prefix -> (verdict, fail_reasons)."""
    qmap: Dict[str, Tuple[str, List[str]]] = {}
    if not RESULTS_DIR.exists():
        return qmap
    for path in sorted(RESULTS_DIR.glob("quality_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        label = data.get("label") or path.stem
        gate = data.get("gate") or {}
        verdict = gate.get("verdict", "UNMEASURED")
        reasons = list(gate.get("fail_reasons") or [])
        qmap[label] = (verdict, reasons)
    r3_dir = RESULTS_DIR / "round3"
    if r3_dir.exists():
        for path in sorted(r3_dir.glob("parity_*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            comp = data.get("comparison") or {}
            verdict = comp.get("verdict", "UNMEASURED")
            reasons = list(comp.get("fail_reasons") or [])
            qmap[path.stem] = (verdict, reasons)
    return qmap


def ingest_records() -> List[CandidateRecord]:
    qmap = load_quality_map()
    records: List[CandidateRecord] = []
    if not RESULTS_DIR.exists():
        return records

    for path in sorted(RESULTS_DIR.glob("iter*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        label = data.get("label", path.stem)
        notes = data.get("notes", "")
        h = data.get("headline") or {}
        island, provenance, precision, knobs = classify_iteration(label, notes)

        b1_real_mean = h.get("realistic_b1_decode_tok_s_mean")
        b1_real_max = h.get("realistic_b1_decode_tok_s_max")
        b1_short = h.get("b1_short_decode_tok_s")
        if b1_short == 0.0:
            b1_short = None
        b1_all = h.get("b1_all_lengths_decode_tok_s") or {}
        b1_32k = b1_all.get("32768")

        batch_map = h.get("batch_agg_output_tok_s") or {}
        b32 = batch_map.get("32")
        b64 = batch_map.get("64")
        b128 = batch_map.get("128")
        b256 = batch_map.get("256")
        b384 = batch_map.get("384")
        b512 = batch_map.get("512")
        batch_vals = [float(v) for v in batch_map.values() if v]
        if h.get("peak_agg_output_tok_s"):
            batch_vals.append(float(h["peak_agg_output_tok_s"]))
        batch_peak = max(batch_vals) if batch_vals else None

        ttft = h.get("realistic_b1_ttft_ms") or h.get("b1_short_ttft_ms")
        if ttft == 0.0:
            ttft = None
        itl_p95 = h.get("realistic_b1_chunk_itl_p95_ms") or h.get("b1_short_chunk_itl_p95_ms")
        if itl_p95 == 0.0:
            itl_p95 = None

        vram_mib = h.get("vram_peak_mib")
        vram_gib = round(vram_mib / 1024.0, 2) if vram_mib else None
        ram_mb = h.get("ram_peak_mb")
        ram_gb = round(ram_mb / 1024.0, 2) if ram_mb else None

        # Match quality verdict (exact label or closest parent config)
        q_verdict, q_reasons = qmap.get(label, ("UNMEASURED", []))
        if q_verdict == "UNMEASURED":
            if "iter0_eager" in label:
                q_verdict = "PASS"  # Reference baseline anchor
            elif label in ("final_frozen_peak_g4_localhost", "final_frozen_peak_mac_ssh_tunnel") and "final_frozen_peak_full37" in qmap:
                q_verdict, q_reasons = qmap["final_frozen_peak_full37"]
            elif label == "iter20_bs10_post_fp8_cand01" and "iter18_cand01_fa4_glue_runtime_opts" in qmap:
                # Identical weights/kernels to iter18; only lossless DFlash2 block_size changed 8->10
                q_verdict, q_reasons = qmap["iter18_cand01_fa4_glue_runtime_opts"]
            elif label == "iter17_ple_pcie5_fp8_w8a16_v3_fa4" and "iter16b_fp8_w8a16_full_100pct" in qmap:
                # Identical FP8 weights/kernels to 16b; only PLE residency moved to host RAM (bit-exact)
                q_verdict, q_reasons = qmap["iter16b_fp8_w8a16_full_100pct"]
            elif label == "iter12c_pareto_fa4_ring_v3_pol2_mamba170" and "iter12b_fa4_ring_v3_pol2_mem072" in qmap:
                # Identical numerics/kernels to 12b (only max_mamba_cache_size changed)
                q_verdict, q_reasons = qmap["iter12b_fa4_ring_v3_pol2_mem072"]
            elif label == "iter3c_dflash2_radixark_realistic8" and "iter3_dflash2_radixark_bf16kv" in qmap:
                q_verdict, q_reasons = qmap["iter3_dflash2_radixark_bf16kv"]

        feasible = (q_verdict != "FAIL") and (precision in ("fp8", "bf16"))

        records.append(
            CandidateRecord(
                run_id=data.get("run_id", path.stem),
                iteration=int(data.get("iteration", -1)),
                label=label,
                island=island,
                provenance=provenance,
                notes=notes,
                precision=precision,
                b1_realistic_mean=b1_real_mean,
                b1_realistic_max=b1_real_max,
                b1_short_tok_s=b1_short,
                b1_32k_tok_s=b1_32k,
                batch_b32_tok_s=b32,
                batch_b64_tok_s=b64,
                batch_b128_tok_s=b128,
                batch_b256_tok_s=b256,
                batch_b384_tok_s=b384,
                batch_b512_tok_s=b512,
                batch_peak_tok_s=batch_peak,
                ttft_ms=ttft,
                itl_p95_ms=itl_p95,
                vram_peak_gib=vram_gib,
                ram_peak_gb=ram_gb,
                tok_per_chunk=h.get("realistic_b1_tok_per_chunk"),
                spec_al=h.get("spec_mean_accepted_len"),
                quality_verdict=q_verdict,
                quality_fail_reasons=q_reasons,
                feasible=feasible,
                knobs=knobs,
                source_file=str(path.relative_to(PROJECT_ROOT)),
            )
        )

    # Also ingest Round 3 standalone 5k+ multi-stream logs (r3_*.json)
    for path in sorted(RESULTS_DIR.glob("r3_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "results" not in data or "headline" not in data:
            continue
        label = data.get("label", path.stem)
        h = data.get("headline") or {}
        res_modes = data.get("results") or {}
        by_b: Dict[str, float] = {}
        vrams: List[float] = []
        for mode_dict in res_modes.values():
            if isinstance(mode_dict, dict):
                for b_str, b_info in mode_dict.items():
                    if isinstance(b_info, dict) and b_info.get("agg_output_tok_s"):
                        by_b[b_str] = max(by_b.get(b_str, 0.0), float(b_info["agg_output_tok_s"]))
                        if b_info.get("vram_used_mib"):
                            vrams.append(float(b_info["vram_used_mib"]) / 1024.0)
        q_verdict, q_reasons = qmap.get(label, ("UNMEASURED", []))
        island, provenance, precision, knobs = classify_iteration(label, "r3 5k concurrent")
        records.append(
            CandidateRecord(
                run_id=path.stem,
                iteration=100,
                label=label,
                island=island,
                provenance=provenance,
                notes="Round 3 high-concurrency 5k+ sweep",
                precision=precision,
                generality_score=5.0,
                batch_b32_tok_s=by_b.get("32"),
                batch_b64_tok_s=by_b.get("64"),
                batch_b128_tok_s=by_b.get("128"),
                batch_b256_tok_s=by_b.get("256"),
                batch_b384_tok_s=by_b.get("384"),
                batch_b512_tok_s=by_b.get("512"),
                batch_peak_tok_s=h.get("peak_agg_output_tok_s") or (max(by_b.values()) if by_b else None),
                vram_peak_gib=round(max(vrams), 2) if vrams else None,
                quality_verdict=q_verdict,
                quality_fail_reasons=q_reasons,
                feasible=(q_verdict != "FAIL"),
                knobs=knobs,
                source_file=str(path.relative_to(PROJECT_ROOT)),
            )
        )

    # Also ingest Round 3 bench_high_batch.py JSONs in benchmarks/results/round3/ and experiments_b/results/
    r3_dirs = [RESULTS_DIR / "round3", PROJECT_ROOT / "experiments_b" / "results"]
    idx_counter = 0
    for r3_dir in r3_dirs:
        if not r3_dir.exists():
            continue
        # Load parity files in this dir too
        for ppath in sorted(r3_dir.glob("parity_*.json")):
            try:
                pdata = json.loads(ppath.read_text(encoding="utf-8"))
                comp = pdata.get("comparison") or {}
                qmap[ppath.stem] = (comp.get("verdict", "UNMEASURED"), list(comp.get("fail_reasons") or []))
            except Exception:
                continue
        for path in sorted(r3_dir.glob("*.json")):
            if path.name.startswith(("parity_", "ref_", "trace_", "r3m1_", "qsa_fp4_bench")):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "results" not in data or "peaks" not in data:
                continue
            idx_counter += 1
            label = data.get("label") or path.stem
            res_modes = data.get("results") or {}
            by_b_wall: Dict[str, float] = {}
            by_b_steady: Dict[str, float] = {}
            als: List[float] = []
            for mode_dict in res_modes.values():
                if not isinstance(mode_dict, dict):
                    continue
                for b_str, b_info in mode_dict.items():
                    if not isinstance(b_info, dict):
                        continue
                    if b_info.get("agg_output_tok_s"):
                        by_b_wall[b_str] = max(by_b_wall.get(b_str, 0.0), float(b_info["agg_output_tok_s"]))
                    if b_info.get("steady_state_decode_tok_s"):
                        by_b_steady[b_str] = max(by_b_steady.get(b_str, 0.0), float(b_info["steady_state_decode_tok_s"]))
                    al = (b_info.get("prometheus") or {}).get("sglang_spec_accept_length")
                    if al:
                        als.append(float(al))
            peaks = data.get("peaks") or {}
            steady_peak = (peaks.get("steady_state_decode_tok_s") or {}).get("value")
            wall_peak = (peaks.get("agg_output_tok_s") or {}).get("value")
            best_peak = steady_peak or wall_peak or (max(by_b_steady.values()) if by_b_steady else (max(by_b_wall.values()) if by_b_wall else None))
            q_verdict, q_reasons = qmap.get(label, ("UNMEASURED", []))
            if q_verdict == "UNMEASURED":
                if "r3m1" in label and "parity_5a_r3m1" in qmap:
                    q_verdict, q_reasons = qmap["parity_5a_r3m1"]
                elif "5e_mtp3_clean" in label and "parity_5e_clean" in qmap:
                    q_verdict, q_reasons = qmap["parity_5e_clean"]
                elif "B3b_" in path.name and "parity_B3b_15k_bitexact" in qmap:
                    q_verdict, q_reasons = qmap["parity_B3b_15k_bitexact"]
                elif "B3_" in path.name and "parity_B3_mtp2_qsa_b3" in qmap:
                    q_verdict, q_reasons = qmap["parity_B3_mtp2_qsa_b3"]
                elif "B0_" in path.name and "parity_B0_mtp3_qsa_b4" in qmap:
                    q_verdict, q_reasons = qmap["parity_B0_mtp3_qsa_b4"]
                elif "iter23" in label and "final_frozen_peak_full37" in qmap:
                    q_verdict, q_reasons = qmap["final_frozen_peak_full37"]
            island, provenance, precision, knobs = classify_iteration(label, "r3 15k high-batch")
            records.append(
                CandidateRecord(
                    run_id=path.stem,
                    iteration=100 + idx_counter,
                    label=label,
                    island=island,
                    provenance=provenance,
                    notes=f"Round 3 high-batch (agg_wall={wall_peak}, steady={steady_peak})",
                    precision=precision,
                    generality_score=5.0,
                    batch_b32_tok_s=by_b_steady.get("32") or by_b_wall.get("32"),
                    batch_b64_tok_s=by_b_steady.get("64") or by_b_wall.get("64"),
                    batch_b128_tok_s=by_b_steady.get("128") or by_b_wall.get("128"),
                    batch_b256_tok_s=by_b_steady.get("256") or by_b_wall.get("256"),
                    batch_b384_tok_s=by_b_steady.get("384") or by_b_wall.get("384"),
                    batch_b512_tok_s=by_b_steady.get("704") or by_b_steady.get("640") or by_b_steady.get("512") or by_b_steady.get("448") or by_b_wall.get("704") or by_b_wall.get("640") or by_b_wall.get("512") or by_b_wall.get("448"),
                    batch_peak_tok_s=best_peak,
                    spec_al=round(sum(als) / len(als), 3) if als else None,
                    quality_verdict=q_verdict,
                    quality_fail_reasons=q_reasons,
                    feasible=(q_verdict != "FAIL"),
                    knobs=knobs,
                    source_file=str(path.relative_to(PROJECT_ROOT)),
                )
            )

    # Also ingest Round 3 Baton 3+ ledger rows from optimization/decision.tsv
    decision_tsv = OPT_DIR / "decision.tsv"
    if decision_tsv.exists():
        existing_ids = {r.run_id for r in records}
        lines = [ln for ln in decision_tsv.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for row_idx, ln in enumerate(lines[1:], start=1):
            parts = ln.split("\t")
            if len(parts) < 12:
                continue
            rid, stage, mantra, hyp, change, _before, after_s, delta_s, kl, _tests, verdict, note = parts[:12]
            if rid in existing_ids or rid in ("R2_BASE", "R3_01", "R3_02", "R3_03", "R3_04", "R3_05", "R3_06", "R3_07"):
                continue
            try:
                after_val = float(after_s)
            except ValueError:
                after_val = None
            if after_val is None and verdict == "reverted":
                continue
            q_verdict = "PASS" if kl.upper().startswith("PASS") else ("FAIL" if kl.upper().startswith("FAIL") else "UNMEASURED")
            feasible = (q_verdict != "FAIL") and (verdict == "kept")
            records.append(
                CandidateRecord(
                    run_id=rid,
                    iteration=200 + row_idx,
                    label=f"{rid}_{stage}_{mantra}",
                    island="E",
                    provenance=f"[Round 3 {stage} / {mantra}] {change}",
                    notes=f"{hyp} | {note}",
                    precision="fp8",
                    generality_score=5.0,
                    batch_b512_tok_s=after_val,
                    batch_peak_tok_s=after_val,
                    quality_verdict=q_verdict,
                    quality_fail_reasons=[] if q_verdict != "FAIL" else [kl],
                    feasible=feasible,
                    knobs={"stage": stage, "change": change, "delta": delta_s},
                    source_file="optimization/decision.tsv",
                )
            )
    return records


# ---------------------------------------------------------------------------
# NSGA-II Fast Non-Dominated Sorting + Crowding Distance
# ---------------------------------------------------------------------------
def _obj_vector(r: CandidateRecord) -> Optional[Tuple[float, float, float, float, float]]:
    """5-objective maximization vector (negate latency & VRAM)."""
    b1 = r.b1_realistic_mean if r.b1_realistic_mean is not None else r.b1_short_tok_s
    if b1 is None:
        return None
    batch = r.batch_peak_tok_s if r.batch_peak_tok_s is not None else 0.0
    ttft = -(r.ttft_ms if r.ttft_ms is not None else 999.0)
    itl = -(r.itl_p95_ms if r.itl_p95_ms is not None else 999.0)
    vram = -(r.vram_peak_gib if r.vram_peak_gib is not None else 99.0)
    return (b1, batch, ttft, itl, vram)


def _dominates(a: Tuple[float, ...], b: Tuple[float, ...]) -> bool:
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def run_nsga2(records: List[CandidateRecord]) -> List[List[CandidateRecord]]:
    """Rank feasible FP8 full-metric records via NSGA-II non-dominated sorting."""
    eligible = [
        r for r in records
        if r.feasible and r.precision == "fp8" and _obj_vector(r) is not None and r.batch_peak_tok_s is not None
    ]
    vecs = {r.run_id: _obj_vector(r) for r in eligible}
    S: Dict[str, List[str]] = {r.run_id: [] for r in eligible}
    n_dom: Dict[str, int] = {r.run_id: 0 for r in eligible}
    by_id = {r.run_id: r for r in eligible}

    fronts_ids: List[List[str]] = [[]]
    for p in eligible:
        vp = vecs[p.run_id]
        for q in eligible:
            if p.run_id == q.run_id:
                continue
            vq = vecs[q.run_id]
            if _dominates(vp, vq):
                S[p.run_id].append(q.run_id)
            elif _dominates(vq, vp):
                n_dom[p.run_id] += 1
        if n_dom[p.run_id] == 0:
            p.pareto_rank = 0
            fronts_ids[0].append(p.run_id)

    i = 0
    while i < len(fronts_ids) and fronts_ids[i]:
        nxt: List[str] = []
        for pid in fronts_ids[i]:
            for qid in S[pid]:
                n_dom[qid] -= 1
                if n_dom[qid] == 0:
                    by_id[qid].pareto_rank = i + 1
                    nxt.append(qid)
        i += 1
        if nxt:
            fronts_ids.append(nxt)

    # Crowding distance per front
    fronts: List[List[CandidateRecord]] = []
    for fids in fronts_ids:
        front = [by_id[fid] for fid in fids]
        m = len(front)
        if m == 0:
            continue
        for r in front:
            r.crowding_distance = 0.0
        if m <= 2:
            for r in front:
                r.crowding_distance = float("inf")
        else:
            for obj_idx in range(5):
                front.sort(key=lambda r: vecs[r.run_id][obj_idx])
                front[0].crowding_distance = float("inf")
                front[-1].crowding_distance = float("inf")
                lo = vecs[front[0].run_id][obj_idx]
                hi = vecs[front[-1].run_id][obj_idx]
                span = hi - lo
                if span <= 1e-9:
                    continue
                for k in range(1, m - 1):
                    if not math.isinf(front[k].crowding_distance):
                        prev_v = vecs[front[k - 1].run_id][obj_idx]
                        next_v = vecs[front[k + 1].run_id][obj_idx]
                        front[k].crowding_distance += (next_v - prev_v) / span
        front.sort(key=lambda r: (-(r.b1_realistic_mean or r.b1_short_tok_s or 0.0)))
        fronts.append(front)
    return fronts


# ---------------------------------------------------------------------------
# MAP-Elites Behavioral Niche Archive
# ---------------------------------------------------------------------------
def build_map_elites(records: List[CandidateRecord]) -> Dict[str, Dict[str, Any]]:
    """Preserve best feasible champion in each (VRAM Tier x Workload Regime) niche."""
    niches: Dict[str, Tuple[CandidateRecord, float]] = {}

    def consider(niche: str, r: CandidateRecord, score: Optional[float]) -> None:
        if not r.feasible or score is None or score <= 0:
            return
        cur = niches.get(niche)
        if cur is None or score > cur[1]:
            niches[niche] = (r, score)

    for r in records:
        vram = r.vram_peak_gib or 95.0
        if r.precision == "bf16":
            consider("bf16_full_precision_b1", r, r.b1_realistic_mean or r.b1_short_tok_s)
            continue

        vram_tier = "vram_lt65g" if vram < 65.0 else ("vram_65_80g" if vram <= 80.0 else "vram_gt80g")
        consider(f"solo_b1_mean__{vram_tier}", r, r.b1_realistic_mean)
        consider(f"solo_b1_peak__{vram_tier}", r, r.b1_realistic_max)
        consider(f"long_ctx_32k__{vram_tier}", r, r.b1_32k_tok_s)
        consider(f"high_batch_b32__{vram_tier}", r, r.batch_b32_tok_s)
        consider(f"high_batch_b64__{vram_tier}", r, r.batch_b64_tok_s)
        consider(f"high_batch_peak_5k__{vram_tier}", r, r.batch_peak_tok_s)
        if r.itl_p95_ms:
            consider(f"low_itl_p95__{vram_tier}", r, 1000.0 / r.itl_p95_ms)

    out: Dict[str, Dict[str, Any]] = {}
    for k, (r, score) in sorted(niches.items()):
        out[k] = {
            "label": r.label,
            "iteration": r.iteration,
            "island": r.island,
            "score": round(score, 2),
            "b1_realistic_mean": r.b1_realistic_mean,
            "b1_realistic_max": r.b1_realistic_max,
            "batch_peak_tok_s": r.batch_peak_tok_s,
            "itl_p95_ms": r.itl_p95_ms,
            "vram_peak_gib": r.vram_peak_gib,
            "quality_verdict": r.quality_verdict,
        }
    return out


# ---------------------------------------------------------------------------
# Physics Roofline & Exposed Critical-Path Budgeter
# ---------------------------------------------------------------------------
def compute_roofline_budget() -> Dict[str, Any]:
    """Reconciled live G4 SM120 (1,459 GB/s) exposed breakdown at Iter 12C."""
    # Iter 12A/12C measured exposed breakdown (8.225 ms GPU / 9.13 ms e2e)
    components = [
        {
            "name": "MoE_V3_routed_fp8",
            "exposed_us": 2708.9,
            "weight_gb_est": 4.78,
            "achieved_bw_pct": 99.3,
            "saturated": True,
            "escape_strategy": "Hardware BW-saturated (99.3% STREAM)! Escape ONLY via Island B higher AL per M=8 pass (GPU Suffix Hybrid / W=8 Tree).",
        },
        {
            "name": "sm120_pdl_gemv_bf16_dense",
            "exposed_us": 1940.2,
            "weight_gb_est": 2.91,  # GDN 2.023 + QSA 0.629 + shared_expert 0.258
            "achieved_bw_pct": 100.0 * (2.91 / (1.9402e-3 * LIVE_STREAM_BW_GBS)),
            "saturated": False,
            "escape_strategy": "Online >=FP8 W8A16 quantization cuts bytes 2x (2.91->1.46 GB -> -0.95 to -1.10 ms). IN FLIGHT by @kernel-opt.",
        },
        {
            "name": "HC_mix_boundary_bf16",
            "exposed_us": 1162.9,
            "weight_gb_est": 0.711,
            "achieved_bw_pct": 100.0 * (0.711 / (1.1629e-3 * LIVE_STREAM_BW_GBS)),
            "saturated": False,
            "escape_strategy": "ONLY 41.9% BW! 244 launches + 65-CTA underutilization + BF16 weights -> FP8 W8A16 + repacked contiguous up + 129-CTA down cuts 1.163ms -> ~0.40ms (-0.75 ms)!",
        },
        {
            "name": "Target_BF16_lm_head",
            "exposed_us": 678.6,
            "weight_gb_est": 1.017,
            "achieved_bw_pct": 100.0 * (1.017 / (0.6786e-3 * LIVE_STREAM_BW_GBS)),
            "saturated": False,
            "escape_strategy": "Online FP8 W8A16 (strict quality gate) cuts 1.017->0.509 GB (-0.33 ms). IN FLIGHT by @kernel-opt.",
        },
        {
            "name": "Draft_5L_BF16_and_Misc",
            "exposed_us": 1734.4,
            "weight_gb_est": 1.250,
            "achieved_bw_pct": 49.4,
            "saturated": False,
            "escape_strategy": "Draft FP8 (in-flight) or NVFP4 Marlin (100% lossless via target verify -> -0.35 to -0.55 ms) + GDN/QSA micro-optimizations.",
        },
        {
            "name": "Host_Dispatch_and_Glue_Overhead",
            "exposed_us": 905.0,  # 9.13ms e2e - 8.225ms GPU
            "weight_gb_est": 0.0,
            "achieved_bw_pct": 0.0,
            "saturated": False,
            "escape_strategy": "100% BIT-EXACT WIN: FlashAttentionBackend.glue_draft_metadata() + 8 hidden SGLang DFlash OPT env flags -> -0.45 to -0.75 ms!",
        },
    ]
    total_e2e_us = sum(c["exposed_us"] for c in components)
    for c in components:
        c["share_pct"] = round(100.0 * c["exposed_us"] / total_e2e_us, 1)
        c["achieved_bw_pct"] = round(c["achieved_bw_pct"], 1)

    # Stacked physical projections
    current_al = 4.26
    stacked_step_ms_conservative = 6.20  # After FP8 dense+lm_head + glue/env + HC FP8
    stacked_step_ms_aggressive = 5.55    # + Draft NVFP4 + minor QSA/GDN
    return {
        "live_stream_bw_gbs": LIVE_STREAM_BW_GBS,
        "iter12c_e2e_step_ms": round(total_e2e_us / 1000.0, 3),
        "iter12c_al_realistic": current_al,
        "components": components,
        "projections": {
            "phase_s2_step_only_conservative": {
                "step_ms": stacked_step_ms_conservative,
                "al": current_al,
                "b1_realistic_mean_tok_s": round(1000.0 * current_al / stacked_step_ms_conservative, 1),
                "b1_peak_tok_s": round(1000.0 * 5.95 / stacked_step_ms_conservative, 1),
            },
            "phase_s2_step_plus_suffix_tree": {
                "step_ms": stacked_step_ms_aggressive,
                "al_with_suffix_or_tree": 5.15,
                "b1_realistic_mean_tok_s": round(1000.0 * 5.15 / stacked_step_ms_aggressive, 1),
                "b1_peak_code_math_tok_s": round(1000.0 * 6.80 / stacked_step_ms_aggressive, 1),
            },
        },
    }


# ---------------------------------------------------------------------------
# Contextual UCB1 Bandit + Stagnation Detector + Candidate Proposal Queue
# ---------------------------------------------------------------------------
def build_proposal_queue(records: List[CandidateRecord]) -> Tuple[Dict[str, Any], List[MutationProposal]]:
    """Compute per-island UCB1 scores, detect stagnation, and rank next orthogonal jumps."""
    # Empirical reward per island from measured iterations
    island_trials: Dict[str, List[CandidateRecord]] = {k: [] for k in ISLANDS}
    for r in records:
        if r.precision == "fp8" and r.island in island_trials:
            island_trials[r.island].append(r)

    total_n = max(1, sum(len(v) for v in island_trials.values()))
    island_stats: Dict[str, Any] = {}

    # Remaining physics headroom per island (0..1 normalized, updated for Round 3 Gate #73/#75!)
    roofline_prior = {
        "E": 0.99,  # MASSIVE untapped >5,000-7,500+ tok/s multi-stream headroom (R3-M1 + R3-M2 TMA MoE + B=128..512)!
        "B": 0.82,  # Adaptive multi-width W in {4,6,8,10,12}, W=1 high-batch bypass, offline-gated R3-C tree
        "A": 0.55,  # b=1 W=8 already ~90-95% of STREAM BW; trace-gated micro-fusions (R3-D3) only
        "C": 0.65,  # DDTree/CaDDTree/DeepSeek-V4 branch-aware tree (conditional on >=10% offline replay gate)
        "D": 0.72,  # Multi-objective Pareto tuning of Mamba cache / KV / chunked prefill / unified server
    }

    for key, meta in ISLANDS.items():
        trials = sorted(island_trials[key], key=lambda x: (x.iteration, x.run_id))
        n_i = len(trials)
        b1s = [t.b1_realistic_mean or t.b1_short_tok_s or 0.0 for t in trials if t.feasible and (t.b1_realistic_mean or t.b1_short_tok_s)]
        batches = [t.batch_peak_tok_s or 0.0 for t in trials if t.feasible and t.batch_peak_tok_s]
        metric_series = batches if key == "E" else b1s
        # Measure marginal gains on consecutive feasible trials in this island
        gains: List[float] = []
        best_so_far = 0.0
        for val in metric_series:
            if best_so_far > 0:
                gains.append(max(0.0, (val - best_so_far) / best_so_far))
            best_so_far = max(best_so_far, val)
        recent_gains = gains[-2:] if len(gains) >= 2 else gains
        stagnated = (len(recent_gains) >= 2 and max(recent_gains) < 0.015)

        emp_reward = min(1.0, (statistics.mean(gains) * 6.0) if gains else 0.5)
        explore = 0.35 * math.sqrt(math.log(total_n + 2.0) / (n_i + 1.0))
        stagnation_penalty = -0.20 if stagnated else 0.0
        ucb = round(0.45 * roofline_prior[key] + 0.35 * emp_reward + explore + stagnation_penalty, 4)

        island_stats[key] = {
            "name": meta["name"],
            "trials": n_i,
            "best_b1": round(max(b1s), 2) if b1s else None,
            "best_batch": round(max(batches), 2) if batches else None,
            "stagnated": stagnated,
            "roofline_headroom_prior": roofline_prior[key],
            "ucb_score": ucb,
        }

    # Concrete orthogonal mutation proposals (STRICTLY synchronized with @kernel-opt #39!)
    proposals = [
        MutationProposal(
            proposal_id="P01_HOST_FREE_GLUE_AND_DFLASH_OPTS",
            island="A",
            title="FA4 Host-Free Draft Metadata Glue Graph + 8 Built-In SGLang DFlash Runtime Opt Flags",
            provenance="[Original (FA4 glue_draft_metadata) + Built-in SGLang Flags]",
            status="COMPLETED",
            target_hotspot="Host_Dispatch_and_Glue_Overhead (wall 7.042ms, exposed 6.784ms -> only 0.258ms host!)",
            exposed_ms_target=0.905,
            expected_step_delta_ms=(-0.30, -0.25),
            expected_b1_delta_pct=(1.7, 2.5),
            expected_batch_delta_pct=(3.0, 4.0),
            expected_vram_delta_gib=0.0,
            effort_min=5,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/candidates/cand01_host_free_glue_and_runtime_opts/",
            rollback_cmd="python3 optimization/candidates/cand01_host_free_glue_and_runtime_opts/patch_fa4_draft_glue.py --revert",
            rationale="COMPLETED in Iter 18! 554.82 -> 564.17 tok/s mean (+9.35 tok/s bit-exact!), 814.03 tok/s peak (broke 800!), 3,987.7 realistic b=64, 68.35 GiB VRAM, bit-identical quality PASS!",
        ),
        MutationProposal(
            proposal_id="P02_PCIE_GEN5_PLE_OFFLOAD_AB",
            island="C",
            title="DeepSeek Engram / SlackTier PCIe Gen5 PLE Host-RAM Offload A/B (-19.07 GiB VRAM!)",
            provenance="[Paper-Inspired: DeepSeek Engram arXiv:2601.07372 / SlackTier / seppia]",
            status="COMPLETED",
            target_hotspot="VRAM Footprint (76.06 GiB -> 68.29 GiB @ max_mamba=330 b=64!)",
            exposed_ms_target=0.01,
            expected_step_delta_ms=(-0.03, 0.00),
            expected_b1_delta_pct=(0.6, 0.7),
            expected_batch_delta_pct=(15.0, 33.0),
            expected_vram_delta_gib=-19.07,
            effort_min=10,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/candidates/cand01_host_free_glue_and_runtime_opts/ple_gen5_ab_spec.json",
            rollback_cmd="Re-add --no-ple-offload-embedding flag",
            rationale="COMPLETED in Iter 17! 554.82 tok/s mean (+3.6 vs Iter 16B!), 799.69 peak, 2,723 b=64 synthetic, 68.29 GiB VRAM (zero Gen5 penalty!).",
        ),
        MutationProposal(
            proposal_id="P03_SM120_HC_BOUNDARY_FP8_W8A16",
            island="A",
            title="SM120 PDL-Chained FP8 W8A16 Hyper-Connection Boundary (down+up FP8 + Repacked Coalesced up_mix + 256-CTA split-K down)",
            provenance="[Original + Paper-Inspired: DeepSeek mHC arXiv:2512.24880 + Codex Astra 6.3 xhigh]",
            status="COMPLETED",
            target_hotspot="HC_mix_boundary (0.788 ms exposed in Iter 18 -> 1.15x-1.86x faster on live G4 SM120!)",
            exposed_ms_target=0.788,
            expected_step_delta_ms=(-0.18, -0.14),
            expected_b1_delta_pct=(2.5, 2.6),
            expected_batch_delta_pct=(0.3, 0.5),
            expected_vram_delta_gib=0.0,
            effort_min=20,
            risk="QUALITY_GATED_FP8",
            candidate_path="kernels/sm120_hc_boundary_fp8.py",
            rollback_cmd="SGLANG_SM120_HC_FP8_ENABLE=0",
            rationale="COMPLETED in Iter 21! ALL-TIME RECORD: 564.17 -> 578.36 tok/s mean (+14.2 tok/s, +111.2 / +23.8% over Iter 12C!), peak 802.12, 8K=399.9, 61K=384.0, b=64=2,731 synth, 68.35 GiB VRAM, quality PASS (KL=0.01470 LOWER than Iter 18!).",
        ),
        MutationProposal(
            proposal_id="P04_GPU_SUFFIX_HYBRID_DRAFTER",
            island="B",
            title="Zero-Sync GPU Suffix Hybrid Drafter (64K Ring, KL=0.0 Exact Dirac Sampling)",
            provenance="[OSS-Adapted: yhfgyyf/sglang-Qwen4-35B-A3B-4090 v2.7 sm89_suffix_draft.cu (Apache-2.0)]",
            status="REJECTED",
            target_hotspot="AL=4.26 Cap inside fixed M=8 Verify Slot",
            exposed_ms_target=0.01,
            expected_step_delta_ms=(0.01, 0.02),
            expected_b1_delta_pct=(-2.0, -2.0),
            expected_batch_delta_pct=(-5.0, -5.0),
            expected_vram_delta_gib=0.01,
            effort_min=30,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/candidates/cand03_gpu_suffix_hybrid_and_batch_bypass/",
            rollback_cmd="REVERTED cleanly after Iter 19",
            rationale="MEASURED & REJECTED in Iter 19: unit test, Dirac KL=0.0, and quality gate all PASSED (11us microbench), but min_match=6 overrode stronger DFlash2 proposals on fresh single-turn JSON boilerplate (553.0 vs 564.2 mean, b=32 1,985 vs 2,089). Cleanly reverted; keep out of default stack (purge before freeze!).",
        ),
        MutationProposal(
            proposal_id="R3_BOMB1_QSA_FP4_SINGLEPASS",
            island="E",
            title="QSA FP4 Single-Pass + Exact Multi-Row KV Sharing (Design B2/B3/B4 — 3.5-8.9x QSA Speedup!)",
            provenance="[Original: Upstream PR #1 Candidate — qsa_fp4_sparse_decode_opt.py]",
            status="VERIFIED_WIN",
            target_hotspot="qsa_fp4_sparse_decode hardcoded chunk=64 (num_splits=33 -> 25.8% of step!)",
            exposed_ms_target=19.4,
            expected_step_delta_ms=(-24.5, -13.7),
            expected_b1_delta_pct=(2.0, 5.0),
            expected_batch_delta_pct=(20.0, 35.0),
            expected_vram_delta_gib=-1.1,
            effort_min=10,
            risk="ZERO_BIT_EXACT",
            candidate_path="experiments_b/qsa_fp4_sparse_decode_opt.py",
            rollback_cmd="SGLANG_QSA_FP4_SINGLEPASS=0",
            rationale="VERIFIED MASSIVE WIN IN BATON 2 (Generality 5/5): Collapsed QSA 10L from 25.8% -> 2.9% (193.7us/L @ B=704!), lifting MTP-3 B=448 +2,639 tok/s (11,034->13,673) and MTP-2 d=3 B=704 to 15,104.3 tok/s steady with KL=0.000000!",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R3_BOMB2_GDN_PR55489_SM120",
            island="E",
            title="Relay PR #55489 onto SM120: Active-Row ReplaySSM Tiled Commit + Zero-FP32-Upcast Greedy Logits",
            provenance="[Upstream/PR Relay: sgl-project/sglang#55489 lifted SM100 -> SM120]",
            status="VERIFIED_WIN",
            target_hotspot="GDN ReplaySSM idle-row commit & second-pass reread + 1.53 GB/step BF16->FP32 greedy logits upcast",
            exposed_ms_target=9.0,
            expected_step_delta_ms=(-9.5, -5.0),
            expected_b1_delta_pct=(0.0, 1.0),
            expected_batch_delta_pct=(12.0, 24.0),
            expected_vram_delta_gib=-1.02,
            effort_min=15,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/round3_candidates/r3_gdn_commit_sm120/",
            rollback_cmd="SGLANG_SM120_GDN_ACTIVE_ROW_COMMIT=0 SGLANG_OPT_KEEP_GREEDY_BF16_LOGITS=0",
            rationale="VERIFIED WIN IN BATON 1 (Generality 4.5/5): Bitwise equal eager+graph on SM120; CUDA d=4 conv + zero-FP32 greedy logits (-2.67ms / -2.00GB @ M=2048); combined w/ BOMB #2B hit 11,034.1 tok/s steady w/ KL=0.000000!",
            generality_score=4.5,
        ),
        MutationProposal(
            proposal_id="R3_BOMB2B_GDN_LAZY_FOLD",
            island="E",
            title="Deferred GDN ReplaySSM Lazy-Fold on BF16 State & DFlash2/DSpark (-9.2 to -19.0 ms/step VERIFIED!)",
            provenance="[Original: Upstream PR Candidate — spec_utils.py + hybrid_linear_attn_backend.py lazy fold]",
            status="VERIFIED_WIN",
            target_hotspot="GDN fold_every_commit=True forcing 100% row checkpoint R+W every step (35.4 GB/step @ B=384!)",
            exposed_ms_target=16.0,
            expected_step_delta_ms=(-19.0, -9.2),
            expected_b1_delta_pct=(0.0, 0.5),
            expected_batch_delta_pct=(18.0, 35.0),
            expected_vram_delta_gib=4.5,
            effort_min=15,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/round3_candidates/r3_gdn_lazy_fold/",
            rollback_cmd="SGLANG_GDN_REPLAYSSM_LAZY_FOLD=0",
            rationale="VERIFIED BIGGEST BATON 1 WIN (Generality 5/5): 256-step FP64 gate PASS (max 0.0090 vs stock eager 0.0150 — 2-3x MORE accurate!), saving -9.16ms (B=256 W=8), -11.93ms (B=384 W=4), -15.20ms (B=384 W=6), -19.02ms/step (B=448 W=4) live on SM120, and KL=0.000000 end-to-end!",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R3_CGRAPH_GREEDY_BF16_LOGITS",
            island="E",
            title="CUDA-Graph Greedy BF16 Logits / L2-Resident Vocab-Chunked Argmax (Deletes 1.06-3.5 ms/step FP32 Cast+Argmax + 1.5-2.5 GiB VRAM!)",
            provenance="[Original: Extending #55489 / VocabChunkedGreedyLMHead into CUDA-graph greedy verify]",
            status="VERIFIED_WIN",
            target_hotspot="Baton 1/2 fullstep trace: softcap_inplace(2.15ms) + argmax<float>(1.42ms) + draft converting_copy(0.68ms) in FP32 inside CUDA graphs",
            exposed_ms_target=4.25,
            expected_step_delta_ms=(-4.25, -3.5),
            expected_b1_delta_pct=(0.0, 0.0),
            expected_batch_delta_pct=(3.3, 3.5),
            expected_vram_delta_gib=-2.0,
            effort_min=20,
            risk="ZERO_BIT_EXACT",
            candidate_path="patches/apply_r3_bf16_logits_buffer.py",
            rollback_cmd="SGLANG_OPT_BF16_GRAPH_LOGITS_BUFFER=0",
            rationale="VERIFIED BATON 3 R3_08 WIN (Generality 5/5): Native BF16 GraphSharedOutput logits buffer pushed B=704 15,104.3 -> 15,604.6 tok/s steady (+500.3 tok/s, 13,093-13,147 wall), KL=0.000000 (1,325/1,325), mixed-temp/penalty/logprob PASS, 0/96 contam, +2.0 GiB VRAM freed!",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R3_P1_HC_EARLY_GATE",
            island="E",
            title="L2-Hot Early HC Inject Gate (Exact Phase-1 inside mix) + 32B Streaming Apply (0 Bit Diffs, Universal SM80-SM120, -1.84 ms @ B=896!)",
            provenance="[Original: Upstream PR pr09 Candidate — hc_early_gate_exact.cuh + hc_early_gate_exact.py]",
            status="VERIFIED_WIN",
            target_hotspot="hc_combine_kernel reading 3.70 GB/step COLD normed_residual @ B=896 after attention/MoE evicts L2",
            exposed_ms_target=6.45,
            expected_step_delta_ms=(-1.84, -1.84),
            expected_b1_delta_pct=(0.0, 0.5),
            expected_batch_delta_pct=(1.8, 2.1),
            expected_vram_delta_gib=-0.04,
            effort_min=10,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/round3_candidates/r3_p1_hc_early_gate/",
            rollback_cmd="SGLANG_HC_EARLY_GATE_MODE=0",
            rationale="VERIFIED BATON 3 R3_17 WIN (Generality 5/5, 100% Universal SM80-SM120, KL=0.000000): Pushed B=896 17,348.6 -> 17,658.4 mean / 17,706.6 peak steady (+309.8 tok/s, 14,628.5 wall, 14,938.6 dec, 24/24 canaries, 0/96 contam)! Trace confirmed hc_inject_gate_exact 0.996ms + hc_combine_apply_exact 3.614ms = 4.610ms (-1.84ms saved); cleared for upstream pr09!",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R3_P1_HC_COMBINE_NORM_EXACT",
            island="E",
            title="[DISCARDED GATE 1] Single-Kernel CUDA PDL hc_combine + grouped_gemma_rmsnorm (0 Bit Diffs PASS, 1.002x cold / 0.935x real-L2)",
            provenance="[Original: Superseded by R3_P1_HC_EARLY_GATE]",
            status="DISCARDED_GATE1",
            target_hotspot="Discarded at Gate 1: out is already L2-hot for rmsnorm while normed_residual stays cold DRAM",
            exposed_ms_target=6.26,
            expected_step_delta_ms=(-0.02, 0.29),
            expected_b1_delta_pct=(0.0, 0.0),
            expected_batch_delta_pct=(0.0, 0.0),
            expected_vram_delta_gib=0.0,
            effort_min=10,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/round3_candidates/r3_p1_hc_combine_norm_exact/",
            rollback_cmd="N/A (discarded at Gate 1 — purge in P7)",
            rationale="DISCARDED AT #127 GATE 1: Verified 0 bit diffs on real SM120 across every shape, but M=2112 was 1.002x cold / 0.935x realistic because out is already L2-hot while Phase 1 still read cold normed_residual + added register pressure. Zero E2E restart wasted; directly pinpointed winning R3_P1_HC_EARLY_GATE design! Purge dir in P7.",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R3_P1_MTP3_D4_L32_BASIN",
            island="E",
            title="MTP-3 d=4 B=640..704 + Lazy-Fold L=32 Basin Jump (Amortize 42ms Fixed Floor Over +21.5% Higher AL + Halve 7.47ms Compact Commit!)",
            provenance="[Original+Upstream: Cross-Basin Escape unlocked by R3_08 + R3_10a + R3_11 + R3_12]",
            status="IN_FLIGHT_KERNEL_OPT",
            target_hotspot="MTP-2 d=3 fixed floor (~87ms -> 18-19K cap) + gdn_replayssm_compact_commit_tiled_kernel (7.472 ms @ L=16 -> ~3.4 ms @ L=32)",
            exposed_ms_target=7.47,
            expected_step_delta_ms=(-4.0, -3.5),
            expected_b1_delta_pct=(0.0, 0.0),
            expected_batch_delta_pct=(6.0, 15.0),
            expected_vram_delta_gib=0.0,
            effort_min=15,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/decision.tsv",
            rollback_cmd="--speculative-num-steps 2 --speculative-num-draft-tokens 3",
            rationale="BATON 3 R3_13 IN FLIGHT: With R3_08/R3_10a/R3_11/R3_12 deleting d=4's former FP32-logit, Marlin-draft, QSA-meta, and conv-scatter penalties, MTP-3 d=4 + L=32 targets breaking 18K-19K+ bit-exact!",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R3_P1_MTP2_GDN_BOOST",
            island="E",
            title="GDN Verify CUDA Conv kS=3 & kS=8 Exact Packing + _ACTIVE_ROW_MAX_BATCH=1024 (-2.4 ms @ MTP-2 d=3 & Stage P4 b=1 W=8!)",
            provenance="[Original: Upstream PR Candidate extending PR #55489 gdn_verify_conv.cuh]",
            status="VERIFIED_WIN",
            target_hotspot="_causal_conv1d_update_kernel Triton fallback = 3.69 ms/step @ B=704 MTP-2 d=3 (and b=1 DFlash2 W=8) because #55489 only specialized kS==4",
            exposed_ms_target=3.7,
            expected_step_delta_ms=(-2.6, -1.8),
            expected_b1_delta_pct=(1.0, 2.5),
            expected_batch_delta_pct=(2.0, 3.0),
            expected_vram_delta_gib=0.0,
            effort_min=10,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/round3_candidates/r3_p1_mtp2_gdn_boost/",
            rollback_cmd="python3 -B optimization/round3_candidates/r3_p1_mtp2_gdn_boost/patch_mtp2_gdn_boost.py --revert",
            rationale="VERIFIED BATON 3 R3_07 + R3_12 WIN (Generality 5/5, KL=0.000000): _ACTIVE_ROW_MAX_BATCH=1024 landed in R3_07 (15,104 tok/s) and kS=3 CUDA conv landed in R3_12 (16,707.1 tok/s, conv_kernel<true,3> 3.202 ms); kS=8 ready for Stage P4 b=1 DFlash2 W=8!",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R3_P1_QSA_META_BOUND",
            island="E",
            title="QSA Graph Row Metadata Active-Page Bounding + 1 CTA/Row (-0.86 ms, -1.11 GB/step strided DRAM, 100% Bit-Exact!)",
            provenance="[Original: Upstream PR Candidate — 15-line Triton fix in qsa/graph_metadata.py]",
            status="VERIFIED_WIN",
            target_hotspot="_qsa_graph_row_metadata_kernel = 922 us/step (2 calls) copying all 4,096 max_pages via 67,584 CTAs even at seq_len=256",
            exposed_ms_target=0.92,
            expected_step_delta_ms=(-0.90, -0.85),
            expected_b1_delta_pct=(0.3, 1.0),
            expected_batch_delta_pct=(1.5, 1.8),
            expected_vram_delta_gib=-0.35,
            effort_min=5,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/round3_candidates/r3_p1_qsa_meta_bound/",
            rollback_cmd="SGLANG_QSA_BOUND_GRAPH_META=0",
            rationale="VERIFIED BATON 3 R3_11 WIN (Generality 5/5, KL=0.000000): Paired with zero-copy out=logits_buffer in Fp8DraftLmHeadMethod, lifted B=704 15,994.2 -> 16,240.3 mean / 16,299.7 peak (+246.1 tok/s); trace confirmed _qsa_graph_row_metadata 0.922ms -> <0.03ms and memcpy128 0.891ms -> 0.000ms!",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R3_P1_DRAFT_LMHEAD_FAST",
            island="E",
            title="MTP Draft-Only Fast LM Head: SM120 FP8 TC + Zero-Copy out=logits_buffer (-2.28 ms vs Marlin, KL=0.000000!)",
            provenance="[Original: Extending SGLang a0320f15 draft_lm_head_nvfp4.py for high-batch SM120]",
            status="VERIFIED_WIN",
            target_hotspot="Marlin NVFP4 W4A16 auto-enabled by a0320f15 on SM120 Qwen MTP draft = 2.46 ms/step @ B=704 + 0.891 ms memcpy128",
            exposed_ms_target=3.35,
            expected_step_delta_ms=(-2.28, -1.38),
            expected_b1_delta_pct=(0.0, 0.0),
            expected_batch_delta_pct=(2.5, 3.5),
            expected_vram_delta_gib=-0.22,
            effort_min=10,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/round3_candidates/r3_p1_draft_lmhead_fast/",
            rollback_cmd="SGLANG_SM120_DRAFT_LM_HEAD_MODE=marlin",
            rationale="VERIFIED BATON 3 R3_10a + R3_11 WIN (Generality 5/5): FP8 TC smashed 16K (15,604.6 -> 15,994.2 mean / 16,002 peak, +389.6 tok/s, KL=0.000000), and companion patch_fp8_out_buffer.py deleted all 0.891 ms memcpy128 in R3_11!",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R3_P1_MOE_SILU_FP8_FUSE",
            island="E",
            title="[DISCARDED GATE 1] Wire Native CUDA PDL Fused SiLU+Mul+FP8 Group-128 Quant into Triton MoE (-0.188 ms < 1.0 ms)",
            provenance="[Original+Upstream: Wiring per_token_group_quant(..., fuse_silu_and_mul=True) into fused_moe.py]",
            status="DISCARDED_GATE1",
            target_hotspot="act_and_mul_kernel + per_token_group_quant_flat_kernel (intermediate_cache2 already L2-hot -> only -0.188 ms/step!)",
            exposed_ms_target=1.21,
            expected_step_delta_ms=(-0.19, -0.19),
            expected_b1_delta_pct=(0.0, 0.2),
            expected_batch_delta_pct=(0.1, 0.2),
            expected_vram_delta_gib=0.0,
            effort_min=5,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/round3_candidates/r3_p1_moe_silu_fp8_fuse/",
            rollback_cmd="N/A (discarded at Gate 1 — purge in P7)",
            rationale="DISCARDED AT #127 GATE 1 (R3_12_g1): 0/8.65M bit-exact, but intermediate_cache2 fits in SM120 128 MB L2 so savings were only -0.188 ms/step (< 1.0 ms threshold). Zero E2E restart wasted; purge dir in Stage P7!",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R3_P1_LAZY_CONV_COMMIT",
            island="E",
            title="Deferred GDN Conv Commit via Persistent request_units (-4.525 ms/step with kS=3 CUDA conv, 0 Extra VRAM, KL=0.000000!)",
            provenance="[Original: Upstream PR Candidate extending PR #55489 gdn_verify_conv.cuh + R3-BOMB2B lazy fold]",
            status="VERIFIED_WIN",
            target_hotspot="_fused_conv_window_scatter_with_mask_kernel (1.874 ms) + _qwen4_verify_conv_prepare (0.629 ms) + dead conv_states writes",
            exposed_ms_target=2.58,
            expected_step_delta_ms=(-4.53, -2.50),
            expected_b1_delta_pct=(0.5, 1.5),
            expected_batch_delta_pct=(2.8, 3.0),
            expected_vram_delta_gib=0.0,
            effort_min=15,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/round3_candidates/r3_p1_lazy_conv_commit/",
            rollback_cmd="SGLANG_GDN_LAZY_CONV_COMMIT=0",
            rationale="VERIFIED BATON 3 R3_12 MASSIVE WIN (Generality 5/5, KL=0.000000): Pushed B=704 16,240.3 -> 16,695.3 mean / 16,707.1 peak steady (+455.0 tok/s, 13,878 wall, 14,016 dec, 24/24 canaries, 0/96 contam, 0 extra VRAM)! Fresh trace confirmed 114.116 -> 109.591 ms (-4.525 ms), scatter/prepare -> 0!",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R3_GDN_VERIFY_SM120_TUNE",
            island="E",
            title="[MEASURED CEILING] SM120 GDN ReplaySSM Verify Launch Config Sweep (+0.06 ms ceiling)",
            provenance="[Original: Upstream PR Candidate — gdn_replayssm_spec_decode.py]",
            status="MEASURED_CEILING",
            target_hotspot="gdn_replayssm_spec_circular_kernel already measured at 1,143 GB/s live on SM120 (+0.06ms ceiling -> skipped)",
            exposed_ms_target=11.3,
            expected_step_delta_ms=(-0.06, 0.0),
            expected_b1_delta_pct=(0.0, 0.0),
            expected_batch_delta_pct=(0.0, 0.1),
            expected_vram_delta_gib=0.0,
            effort_min=5,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/round3_candidates/r3_gdn_verify_sm120_tune/",
            rollback_cmd="N/A (purge in P7)",
            rationale="MEASURED CEILING: Stock kernel already runs 1,143 GB/s on SM120 (+0.06ms ceiling). Skipped; purge in Stage P7.",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R3_P1_HC_FUSE",
            island="E",
            title="[REVERTED KL=0.0540] Triton HyperConnection Fusion (Superseded by 0-bit-diff CUDA R3_P1_HC_COMBINE_NORM_EXACT)",
            provenance="[Original: Superseded Triton prototype]",
            status="REVERTED_KL",
            target_hotspot="Superseded by R3_P1_HC_COMBINE_NORM_EXACT",
            exposed_ms_target=6.26,
            expected_step_delta_ms=(-1.73, -1.73),
            expected_b1_delta_pct=(0.0, 0.0),
            expected_batch_delta_pct=(0.0, 0.0),
            expected_vram_delta_gib=0.0,
            effort_min=15,
            risk="QUALITY_GATED_FP8",
            candidate_path="optimization/round3_candidates/r3_p1_hc_fuse/",
            rollback_cmd="REVERTED in R3_09 (purge in P7)",
            rationale="REVERTED IN R3_09: Joint [W_down;W_inject] + Triton tl.sum/tl.rsqrt caused 1-ULP diffs -> MoE router tie-flips (KL=0.0540, top1=95.8%). Replaced by 0-bit-diff CUDA R3_P1_HC_COMBINE_NORM_EXACT; purge dir in Stage P7!",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R3_M1_SM120_FP8_ALL_M_DENSE",
            island="E",
            title="SM120 M>16 Native MXFP8 (b12x) / FP8 W8A8 Tensor Core Dense & Optional lm_head",
            provenance="[Original+Upstream: FlashInfer SM120 b12x MXFP8 / CUTLASS FP8 W8A8 via sm120_fp8_all_m_linear.py]",
            status="REJECTED_KL_AND_AL",
            target_hotspot="M>16 BF16 cuBLAS fallback on 4.64 GB dense/GDN/QSA/shared_expert/lm_head",
            exposed_ms_target=4.5,
            expected_step_delta_ms=(-3.0, -1.6),
            expected_b1_delta_pct=(0.0, 0.5),
            expected_batch_delta_pct=(2.8, 2.8),
            expected_vram_delta_gib=0.0,
            effort_min=20,
            risk="QUALITY_GATED_FP8",
            candidate_path="optimization/round3_candidates/r3m1_sm120_fp8_all_m_dense/",
            rollback_cmd="SGLANG_SM120_FP8_DENSE_HIGH_M_ENABLE=0",
            rationale="MEASURED & REJECTED IN BATON 1: W8A8 activation quantization failed teacher-forced parity (KL=0.0694 > 0.015, top1=95.62% < 96%) AND dropped MTP-3 acceptance length 2.825 -> 2.708 (-4.1%), yielding only +2.8% net tok/s. Keep HIGH_M_ENABLE=0 (100% bit-exact BF16 dense at M>16)!",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R3_M2_HIGH_BATCH_5K_AND_TMA_MOE",
            island="E",
            title="Evolved Separate Up/Down Triton 3.9 MoE (M=32..2560, 84.6% STREAM) + 15K Multi-Stream Basins",
            provenance="[Original+Upstream: SGLang #55407-seeded Triton MoE + Separate _down.json Evolution]",
            status="VERIFIED_WIN",
            target_hotspot="High-batch MoE across M=32..2560",
            exposed_ms_target=12.0,
            expected_step_delta_ms=(-7.0, -4.0),
            expected_b1_delta_pct=(0.0, 0.0),
            expected_batch_delta_pct=(40.0, 100.0),
            expected_vram_delta_gib=12.0,
            effort_min=25,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/round3_candidates/r3m2_high_batch_5k/",
            rollback_cmd="Restore Round 2 triton_3_9_0 JSONs",
            rationale="VERIFIED WIN IN BATON 1 (Generality 5/5): Evolved up/down JSONs hit 84.6% peak STREAM (634.9-804.9us microbench; live serving 437us/L!). USE_TMA=False beat True across all M on Triton 3.9.0; Basin 5A hit 7,973 steady and Basin 5E-clean hit 11,034.1 tok/s steady (KL=0.000000)!",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R3_AC_OFFLINE_ORACLE_WIDTH_AND_TREE_GATE",
            island="B",
            title="Offline Exact Dinkelbach Multi-Width Oracle (R3-A: W in {4,6,8,10,12}) & Greedy Tree Replay Gate (R3-C: DDTree/CaDDTree)",
            provenance="[Original+Paper-Inspired: DDTree arXiv:2604.12989 / CaDDTree arXiv:2606.01813 / DeepSeek-V4 arXiv:2609.24698]",
            status="READY_FOR_GPU",
            target_hotspot="Fixed W=8 AL=4.13 ceiling -> gate R3-A (>=+15 tok/s) & R3-C (>=+10% AL) BEFORE kernel coding!",
            exposed_ms_target=0.0,
            expected_step_delta_ms=(-0.4, 0.2),
            expected_b1_delta_pct=(4.0, 18.0),
            expected_batch_delta_pct=(0.0, 5.0),
            expected_vram_delta_gib=0.0,
            effort_min=10,
            risk="LOSSLESS_VERIFY",
            candidate_path="optimization/round3_candidates/r3ac_offline_oracle_gate/",
            rollback_cmd="python3 optimization/round3_candidates/r3ac_offline_oracle_gate/patch_dflash_trace_dumper.py --revert",
            rationale="GO (Generality 5/5 for R3-A, 3.5/5 for R3-C): 5-minute offline exact theorem proof over real DFlash2 CandidateSelector logits across all 8 domains gates both R3-A & R3-C with zero wasted kernel hours!",
            generality_score=4.5,
        ),
        MutationProposal(
            proposal_id="P05_HIGH_BATCH_ADAPTIVE_W1_BYPASS_AND_TPE",
            island="D",
            title="Unified Server Static W=1 Auto-Bypass at High Batch (R3-E3: B>=12..32)",
            provenance="[OSS/Paper-Inspired: yhfgyyf v2.7 W=1 Bypass + Original TPE Search]",
            status="READY_FOR_GPU",
            target_hotspot="Unified server batched low-accept prose (beat 11.55ms @ b=32 / 16.05ms @ b=64)",
            exposed_ms_target=0.0,
            expected_step_delta_ms=(0.0, 0.0),
            expected_b1_delta_pct=(0.0, 1.0),
            expected_batch_delta_pct=(12.0, 22.0),
            expected_vram_delta_gib=0.0,
            effort_min=15,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/round3_candidates/r3m2_high_batch_5k/",
            rollback_cmd="SGLANG_SM120_ADAPTIVE_BATCH_BYPASS=0",
            rationale="GO for unified profile (Generality 5/5): Lets ONE server keep fast W=8 DFlash2 at b=1 while bypassing spec at high-batch low-accept prose.",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R3_B_DRAFT_5L_NVFP4",
            island="B",
            title="[NO-GO] SM120 NVFP4 Draft Transformer Linear Quantization (256.9 -> 144.3 MB)",
            provenance="[Gate 1 Audited NO-GO]",
            status="NO_GO_ROOFLINE",
            target_hotspot="Draft 5L FP8 (256.9 MB -> 144.3 MB = only 77.2us max ceiling!)",
            exposed_ms_target=0.077,
            expected_step_delta_ms=(-0.08, 0.0),
            expected_b1_delta_pct=(-1.0, 1.1),
            expected_batch_delta_pct=(0.0, 0.5),
            expected_vram_delta_gib=-0.11,
            effort_min=25,
            risk="LOSSLESS_VERIFY",
            candidate_path="docs/ROUND3_GENERALIZABILITY_GATE.md",
            rollback_cmd="N/A (skipped by Gate 1)",
            rationale="NO-GO (Gate 1 + Verifier verified via safetensors range header): saves at most 112.6 MB = 77.2us; any >=1.1% AL dip is net negative.",
            generality_score=3.0,
        ),
        MutationProposal(
            proposal_id="R3_D1_SWAPAB_MOE_V4_B1",
            island="A",
            title="[NO-GO] Swap-AB FP8 MoE V4 gate_up at b=1",
            provenance="[Gate 1 Audited NO-GO]",
            status="NO_GO_ROOFLINE",
            target_hotspot="MoE_V3 gate_up (1,794us already at 1,827us STREAM floor!)",
            exposed_ms_target=0.0,
            expected_step_delta_ms=(0.0, 0.0),
            expected_b1_delta_pct=(0.0, 0.5),
            expected_batch_delta_pct=(0.0, 0.0),
            expected_vram_delta_gib=0.0,
            effort_min=45,
            risk="ZERO_BIT_EXACT",
            candidate_path="docs/ROUND3_GENERALIZABILITY_GATE.md",
            rollback_cmd="N/A (skipped by Gate 1)",
            rationale="NO-GO (Gate 1 physical STREAM roofline proof): gate_up reads 2x down's weights (915us -> 1,827us floor vs 1,794us already achieved). Redirected MoE effort to R3-M2 high-batch TMA Triton MoE!",
            generality_score=3.0,
        ),
        MutationProposal(
            proposal_id="R4_W4_QSA_GROUPED_INDEXER",
            island="E",
            title="Universal SM80-SM120 Grouped QSA FP8 Indexer (Bomb #1B: d in {2,3,4,8}, all B)",
            provenance="[Original Universal: optimization/round4_candidates/r4_w4_qsa_grouped_indexer/]",
            status="COMPLETED",
            target_hotspot="tilelang_qsa_mqa_decode (locked to cap==(10,7), d==4, 64<=rows<=380)",
            exposed_ms_target=1.86,
            expected_step_delta_ms=(-1.24, -0.47),
            expected_b1_delta_pct=(0.0, 2.0),
            expected_batch_delta_pct=(1.0, 5.0),
            expected_vram_delta_gib=0.0,
            effort_min=30,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/round4_candidates/r4_w4_qsa_grouped_indexer/",
            rollback_cmd="SGLANG_QSA_GROUPED_INDEXER=0",
            rationale="COMPLETED in R4_2a/R4_6! 0 bit diffs across all 60+ shapes; 1.88x @ d=3 64K, 3.14x @ d=8 64K, 4.79x @ B=896 512; P5 16x28K indexer crushed to 0.165 ms/step (0.8%).",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R4_W5B_GDN_INLINE_PREFOLD_V2",
            island="E",
            title="Universal SM80-SM120 Zero-Spill 2-Launch Split GDN Inline Pre-Fold (W5 v2)",
            provenance="[Original Universal: optimization/round4_candidates/r4_w5b_gdn_inline_prefold_nospill/]",
            status="COMPLETED",
            target_hotspot="gdn_replayssm_compact_commit_tiled_kernel (9.553 ms/step @ B=896)",
            exposed_ms_target=9.553,
            expected_step_delta_ms=(-3.44, -2.00),
            expected_b1_delta_pct=(0.0, 0.0),
            expected_batch_delta_pct=(3.8, 4.5),
            expected_vram_delta_gib=0.0,
            effort_min=45,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/round4_candidates/r4_w5b_gdn_inline_prefold_nospill/",
            rollback_cmd="SGLANG_GDN_INLINE_PREFOLD=0",
            rationale="COMPLETED in R4_3b/R4_6! 16-decimal bit-exact (0 diffs, KL=0.000000, max_abs_lp_diff=0.0). Gate 1 -3.438 ms/step @ B=896 L=16 D=3 & +1.997 ms/step @ L=32 D=4 (+8.29 ms swing vs W5 v1). E2E B=896 hit 18,375.2-18,429.0 tok/s steady (+694-782 tok/s vs R3 hardened!).",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R4_W6B_HC_L2_TILED_MIX_AUTO_NORM",
            island="E",
            title="Universal SM80-SM120 L2-Tiled cuBLAS HC Mix (>2*tile_rows) + Auto Apply-Norm",
            provenance="[Original Universal: optimization/round4_candidates/r4_w6b_hc_l2_tiled_mix/]",
            status="COMPLETED",
            target_hotspot="HC prefill L2 thrash (460.2 ms / 18.5% of 64K prefill)",
            exposed_ms_target=460.2,
            expected_step_delta_ms=(-116.0, -100.0),
            expected_b1_delta_pct=(0.0, 0.0),
            expected_batch_delta_pct=(5.0, 7.0),
            expected_vram_delta_gib=0.0,
            effort_min=20,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/round4_candidates/r4_w6b_hc_l2_tiled_mix/",
            rollback_cmd="SGLANG_HC_MIX_TILE_ROWS=0 SGLANG_HC_EARLY_GATE_MODE=apply",
            rationale="COMPLETED in R4_4c/R4_6! 0/33.5M bit diffs (KL=0.000000, max_abs_lp_diff=0.0). Replaced Triton hc_mix_prefill (KL=0.0512) with exact cuBLAS L2-resident tiling; -103 ms @ 64K, -268 ms @ 116K, +6.3% @ 8K, 0 decode regression.",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="R4_W3C_QSA_CUDA_CHUNKED_PREFILL",
            island="E",
            title="Universal SM80-SM120 0-Bit-Diff CUDA Chunked/Extend QSA Sparse Prefill (W3 v3)",
            provenance="[Original Universal: optimization/round4_candidates/r4_w3c_qsa_cuda_chunked_prefill/]",
            status="COMPLETED",
            target_hotspot="_sparse_gqa_chunk_prefill Chunks 2-4 (408.5 ms / 16.4% of 64K prefill)",
            exposed_ms_target=408.5,
            expected_step_delta_ms=(-190.0, -121.0),
            expected_b1_delta_pct=(0.0, 0.0),
            expected_batch_delta_pct=(8.0, 11.1),
            expected_vram_delta_gib=0.0,
            effort_min=25,
            risk="ZERO_BIT_EXACT",
            candidate_path="optimization/round4_candidates/r4_w3c_qsa_cuda_chunked_prefill/",
            rollback_cmd="SGLANG_QSA_CUDA_CHUNKED_PREFILL=0",
            rationale="COMPLETED in R4_6! 0/367,005,696 bit diffs (KL=0.000000, 21,975/21,976 sparse multi-chunk!). Replaced sorted tile-union (KL=0.0303) with pure SM80+ CUDA cu_seqlens_k+kv_lens extension; 64K prefill 25.4K->28.1K (+10.5%, -250 ms stacked), 116K 24.9K->27.6K (+11.1%, -478 ms), B=896 wall broke 15,063-15,090 tok/s!",
            generality_score=5.0,
        ),
        MutationProposal(
            proposal_id="P07_DENSE_AND_LMHEAD_FP8_W8A16_GEMV",
            island="A",
            title="SM120 PDL FP8 W8A16 GEMV for Unquantized BF16 Dense Layers + lm_head + Draft",
            provenance="[Original: @kernel-opt + Codex Astra sm120_pdl_fp8_w8a16_gemv.cuh]",
            status="COMPLETED",
            target_hotspot="sm120_pdl_gemv (1.940 ms) + lm_head (0.679 ms) + draft (0.85 ms)",
            exposed_ms_target=3.469,
            expected_step_delta_ms=(-1.54, -1.54),
            expected_b1_delta_pct=(18.0, 18.0),
            expected_batch_delta_pct=(2.3, 2.3),
            expected_vram_delta_gib=-0.1,
            effort_min=30,
            risk="QUALITY_GATED_FP8",
            candidate_path="kernels/sm120_sprint2/sm120_pdl_fp8_w8a16_gemv.cuh",
            rollback_cmd="SGLANG_SM120_FP8_GEMV_ENABLE=0",
            rationale="COMPLETED in Iter 16B! 467.2 -> 551.2 tok/s (+18.0%), peak 796.6 tok/s, p95 cITL 7.75ms, quality PASS (pseudo_ppl 1.2242 better than Iter 12C!).",
        ),
    ]

    # Score proposals with ROI = expected_ev * generality_mult / sqrt(effort) + island UCB bonus
    for p in proposals:
        mid_b1 = 0.5 * (p.expected_b1_delta_pct[0] + p.expected_b1_delta_pct[1])
        mid_batch = 0.5 * (p.expected_batch_delta_pct[0] + p.expected_batch_delta_pct[1])
        vram_bonus = max(0.0, -p.expected_vram_delta_gib) * 0.6
        risk_mult = 1.15 if p.risk == "ZERO_BIT_EXACT" else (1.05 if p.risk == "LOSSLESS_VERIFY" else 0.95)
        gen_mult = 0.70 + 0.08 * p.generality_score  # Generality-first multiplier (5/5 -> 1.10, 3/5 -> 0.94)
        # Round 3 equal-weight priority for >5k multi-stream breakthroughs!
        raw_ev = (mid_b1 * 1.1 + mid_batch * 0.85 + vram_bonus) * risk_mult * gen_mult
        effort_norm = math.sqrt(max(5, p.effort_min) / 10.0)
        p.ucb_score = round((raw_ev / effort_norm) + 8.0 * island_stats[p.island]["ucb_score"], 2)

    proposals.sort(key=lambda p: (0 if p.status == "READY_FOR_GPU" else 1, -p.ucb_score))
    return island_stats, proposals


# ---------------------------------------------------------------------------
# Island D: Lightweight TPE Surrogate Sampler for Runtime Knobs
# ---------------------------------------------------------------------------
def tpe_suggest_runtime_knobs(records: List[CandidateRecord], n_suggest: int = 3, seed: int = 42) -> List[Dict[str, Any]]:
    """
    Tree-structured Parzen Estimator (TPE) over Island D runtime knobs:
      (mem_fraction, max_mamba, chunked_prefill, block_size, ple_gpu)
    Splits observed feasible FP8 runs into top-gamma (good) vs bottom (bad) distributions
    and scores candidate tuples by l(x) / g(x) expected improvement!
    """
    feasible = [
        r for r in records
        if r.feasible and r.precision == "fp8" and (r.b1_realistic_mean or r.b1_short_tok_s)
    ]
    # Scalarized utility balancing b=1, b=32/64, and VRAM headroom
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for r in feasible:
        b1 = r.b1_realistic_mean or r.b1_short_tok_s or 0.0
        batch = r.batch_peak_tok_s or 0.0
        vram = r.vram_peak_gib or 90.0
        u = (b1 / 500.0) + 0.35 * (batch / 3000.0) + 0.25 * max(0.0, (95.0 - vram) / 40.0)
        scored.append((u, r.knobs))

    scored.sort(key=lambda x: -x[0])
    n_good = max(2, int(math.ceil(0.30 * len(scored))))
    good_k = [k for _, k in scored[:n_good]]
    bad_k = [k for _, k in scored[n_good:]] or good_k

    # Candidate discrete search space for Sprint 2 Island D
    space = {
        "mem_fraction": [0.68, 0.72, 0.76, 0.80, 0.84],
        "max_mamba": [170, 256, 330, 512],
        "chunked_prefill": [8192, 16384],
        "block_size": [8, 10, 12],
        "ple_gpu": [True, False],  # False = PCIe Gen5 host-RAM PLE (DeepSeek Engram / seppia!)
    }

    def cat_prob(val: Any, samples: List[Dict[str, Any]], key: str, n_choices: int) -> float:
        # Laplace-smoothed categorical kernel
        cnt = sum(1 for s in samples if s.get(key) == val)
        return (cnt + 0.5) / (len(samples) + 0.5 * n_choices)

    def cont_prob(val: float, samples: List[Dict[str, Any]], key: str, bw: float) -> float:
        vals = [float(s[key]) for s in samples if key in s]
        if not vals:
            return 1.0
        return sum(math.exp(-0.5 * ((val - v) / bw) ** 2) for v in vals) / len(vals) + 1e-3

    rng = random.Random(seed)
    observed_sigs = {
        (k.get("mem_fraction"), k.get("max_mamba"), k.get("chunked_prefill"), k.get("block_size"), k.get("ple_gpu"))
        for _, k in scored
    }

    candidates = []
    for _ in range(120):
        c = {k: rng.choice(vs) for k, vs in space.items()}
        sig = (c["mem_fraction"], c["max_mamba"], c["chunked_prefill"], c["block_size"], c["ple_gpu"])
        if sig in observed_sigs:
            continue
        l_x = (
            cont_prob(c["mem_fraction"], good_k, "mem_fraction", 0.05)
            * cont_prob(c["max_mamba"], good_k, "max_mamba", 100.0)
            * cat_prob(c["chunked_prefill"], good_k, "chunked_prefill", 2)
            * cat_prob(c["block_size"], good_k, "block_size", 3)
            * cat_prob(c["ple_gpu"], good_k, "ple_gpu", 2)
        )
        g_x = (
            cont_prob(c["mem_fraction"], bad_k, "mem_fraction", 0.05)
            * cont_prob(c["max_mamba"], bad_k, "max_mamba", 100.0)
            * cat_prob(c["chunked_prefill"], bad_k, "chunked_prefill", 2)
            * cat_prob(c["block_size"], bad_k, "block_size", 3)
            * cat_prob(c["ple_gpu"], bad_k, "ple_gpu", 2)
        )
        # Boost unexplored PCIe Gen5 PLE offload for VRAM Pareto diversity
        novelty_boost = 1.35 if not c["ple_gpu"] else 1.0
        ei = (l_x / max(g_x, 1e-9)) * novelty_boost
        candidates.append((ei, sig, c))

    # Deduplicate and pick diverse top-k
    seen = set()
    picked = []
    for ei, sig, c in sorted(candidates, key=lambda x: -x[0]):
        if sig in seen:
            continue
        seen.add(sig)
        c_out = dict(c)
        c_out["tpe_ei_score"] = round(ei, 3)
        picked.append(c_out)
        if len(picked) >= n_suggest:
            break
    return picked


# ---------------------------------------------------------------------------
# Leave-One-Out Ablation & Bloat-Purge Verification Matrix
# ---------------------------------------------------------------------------
def build_ablation_matrix(records: List[CandidateRecord]) -> Dict[str, Any]:
    """Generate strict leave-one-out ablation plan + bloat-purge checklist."""
    by_label = {r.label: r for r in records}

    layers = [
        {
            "id": "L0_UPSTREAM_BASE",
            "component": "SGLang main + PR #58344 + CUDA Graphs + 100% GPU PLE + BF16 KV (No Spec)",
            "provenance": "[Upstream/PR: SGLang main + #58344]",
            "scope": "[SM120 G4 / Qwen4-MoE]",
            "toggle": "baseline (no spec, no custom kernels)",
            "measured_ref_label": "iter1_cg_bf16kv_nospec",
            "status": "BASELINE_ANCHOR",
            "bloat_check": "Upstream base; no custom files.",
        },
        {
            "id": "L1_DFLASH2_RADIXARK",
            "component": "DFlash2 RadixArk BF16 Block-8 Speculative Decoding + Block Verify",
            "provenance": "[Upstream/OSS: RadixArk/Qwen4-35B-A3B-Dflash2]",
            "scope": "[Qwen4-MoE General]",
            "toggle": "--speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2",
            "measured_ref_label": "iter3c_dflash2_radixark_realistic8",
            "status": "KEEP_PROVEN",
            "bloat_check": "Outperformed MTP-3 (393.1 vs 308.2), yhfgyyf FP8 draft (362.3), and incoai (zh_logic FAIL).",
        },
        {
            "id": "L2_QAT_FP4_KV",
            "component": "Qwen4 Native QAT fp4_e4m3_block16 KV Cache + SM120 Direct FP4 QSA",
            "provenance": "[Upstream/PR: SGLang #55684 + #55371]",
            "scope": "[SM120/SM100 Qwen4-MoE]",
            "toggle": "--kv-cache-dtype fp4_e4m3_block16",
            "measured_ref_label": "iter5_dflash2_radixark_fp4kv",
            "status": "KEEP_PROVEN",
            "bloat_check": "+13.3 tok/s realistic b=1 (393.1->406.4), -5.0 GiB VRAM, quality PASS.",
        },
        {
            "id": "L3_PR56441_NVFP4_DRAFT_HEAD",
            "component": "Online NVFP4 Marlin Draft lm_head (target BF16 lm_head untouched)",
            "provenance": "[Upstream/PR: SGLang PR #56441]",
            "scope": "[Blackwell SM100/SM120 General]",
            "toggle": "--speculative-dflash-lm-head-dtype nvfp4",
            "measured_ref_label": "iter7_pr56441_nvfp4_draft_lmhead",
            "status": "KEEP_PROVEN",
            "bloat_check": "+9.0 tok/s realistic b=1 (406.4->415.4), -0.42ms p95 cITL, 100% lossless.",
        },
        {
            "id": "L4_CUSTOM_SM120_FP8_MOE_V3",
            "component": "Custom SM120 Block-128 FP8 Routed MoE V3 (PDL prequant + QMMA, pol2, 1,752,16)",
            "provenance": "[Original: kernels/routed_fp8_block128_sm120.py + routed_fp8_block128_v3.cuh]",
            "scope": "[SM120/SM90 Qwen4-MoE E=256 N=512]",
            "toggle": "SGLANG_SM120_FP8_MOE_ENABLE=0 (leave-one-out check)",
            "measured_ref_label": "iter8_custom_v3_moe_pr56441_fp4kv",
            "status": "KEEP_PROVEN",
            "bloat_check": "+20.3 tok/s realistic b=1 (415.4->435.6), 0.0 bit-exact diff. PURGE V1/V2 superseded code before freeze!",
        },
        {
            "id": "L5_EVOLVED_TRITON_MOE_JSON",
            "component": "Evolved SM120 Triton MoE JSON Configs (M>16 batched path)",
            "provenance": "[Original: configs/E=256,N=512,...json]",
            "scope": "[SM120 G4 Qwen4-MoE]",
            "toggle": "Temporarily move custom Triton JSONs out of sglang config dir",
            "measured_ref_label": "iter9_v3_evolved_triton_cp16k_mem076",
            "status": "ABLATE_VERIFY",
            "bloat_check": "Iter 9 gained +70 tok/s at b=32 (1996->2066). Confirm JSONs are actively dispatched at b=16/32/64; purge any unused M buckets!",
        },
        {
            "id": "L6_FA4_DRAFT_KV_RING",
            "component": "SM120 FA4 CuTeDSL Draft Attention + Automatic 0.36GB DFlash Draft KV Ring",
            "provenance": "[Upstream/PR: SGLang main FA4 SM120 + DFlashDraftKVRing]",
            "scope": "[SM120 General DFlash]",
            "toggle": "--speculative-draft-attention-backend fa4",
            "measured_ref_label": "iter12c_pareto_fa4_ring_v3_pol2_mamba170",
            "status": "KEEP_PROVEN",
            "bloat_check": "+30.4 tok/s realistic b=1 (436.8->467.2), -14 GiB VRAM (90->76 GiB), 0.0us idle gaps!",
        },
        {
            "id": "L7_SPRINT2_FP8_DENSE_GEMV",
            "component": "SM120 PDL FP8 W8A16 GEMV for Unquantized BF16 Dense / lm_head / Draft",
            "provenance": "[Original: kernels/sm120_sprint2/sm120_pdl_fp8_w8a16_gemv.cuh]",
            "scope": "[SM120 General Low-M Linear]",
            "toggle": "SGLANG_SM120_FP8_GEMV_ENABLE=0",
            "measured_ref_label": "iter16b_fp8_w8a16_full_100pct",
            "status": "KEEP_PROVEN",
            "bloat_check": "+84.0 tok/s realistic b=1 (467.2->551.2, peak 796.6!), -1.54ms p95 cITL, quality PASS (ppl 1.2242 better than 12C).",
        },
        {
            "id": "L8_SPRINT2_HOST_FREE_GLUE_AND_OPTS",
            "component": "FA4 glue_draft_metadata() + 8 Built-In SGLang DFlash Runtime Opt Flags",
            "provenance": "[Original (15-line FA4 hook) + Built-in SGLang Flags]",
            "scope": "[General SGLang DFlash + FA4]",
            "toggle": "Revert FA4 glue hook & unset SGLANG_OPT_* env vars",
            "measured_ref_label": "iter18_cand01_fa4_glue_runtime_opts",
            "status": "KEEP_PROVEN",
            "bloat_check": "+9.35 tok/s realistic b=1 (554.8->564.2, peak 814.0!), p95 cITL 7.49-7.61ms, host overhead collapsed to 0.258ms, bit-identical quality PASS.",
        },
        {
            "id": "L9_SPRINT2_SM120_HC_FP8_BOUNDARY",
            "component": "SM120 PDL FP8 W8A16 HC Boundary (down+up FP8, repacked [2048,4,256] coalesced up_mix, 256-CTA split-K down)",
            "provenance": "[Original + Paper-Inspired: DeepSeek mHC arXiv:2512.24880 + Codex Astra 6.3 xhigh]",
            "scope": "[SM120 Qwen4-MoE 4-branch HC]",
            "toggle": "SGLANG_SM120_HC_FP8_ENABLE=0",
            "measured_ref_label": "iter21_cand02_hc_fp8_cand01_fp8_v3",
            "status": "KEEP_PROVEN",
            "bloat_check": "+14.2 tok/s realistic b=1 (564.2->578.4, peak 802.1!), 8K=399.9, 61K=384.0, p95 cITL 7.39-7.47ms, quality PASS (KL=0.01470).",
        },
        {
            "id": "L10_SPRINT2_BS10_SOLO_PROFILE",
            "component": "Post-FP8 DFlash2 block_size=10 Solo Profile (Optional Extreme Single-Stream Mode)",
            "provenance": "[Original/Algorithmic: GOES Island B Post-FP8 Re-Evaluation]",
            "scope": "[Qwen4-MoE DFlash2 Solo b=1]",
            "toggle": "--speculative-dflash-block-size 10 (vs 8 balanced)",
            "measured_ref_label": "iter20_bs10_post_fp8_cand01",
            "status": "KEEP_DUAL_PROFILE",
            "bloat_check": "+10.3 tok/s solo b=1 mean (564.2->574.5, peak 844.3!), zero custom code! Keep bs=8 as balanced/batched default and bs=10 as solo-turbo profile.",
        },
        {
            "id": "L11_SPRINT2_PCIE_GEN5_PLE_OFFLOAD",
            "component": "PCIe Gen5 Host-RAM PLE Streaming (Engram / SlackTier)",
            "provenance": "[Paper-Inspired: DeepSeek Engram arXiv:2601.07372 / SlackTier / seppia]",
            "scope": "[PCIe Gen5 >=64GB Host RAM]",
            "toggle": "Remove vs keep --no-ple-offload-embedding",
            "measured_ref_label": "iter17_ple_pcie5_fp8_w8a16_v3_fa4",
            "status": "KEEP_PROVEN",
            "bloat_check": "+3.6 tok/s b=1 (551.2->554.8, peak 799.7!), -7.7 GiB VRAM @ b=64 (68.29 GiB with max_mamba=330!), 100% bit-exact.",
        },
        {
            "id": "L12_R4_UNIVERSAL_ZERO_DIFF_STACK",
            "component": "Round 4 Universal SM80-SM120 0-Bit-Diff Core (W4 Grouped QSA Indexer + W5v2 Zero-Spill GDN Inline Pre-Fold + W6b L2-Tiled cuBLAS HC + Auto Apply-Norm + W3v3 CUDA Chunked QSA Prefill + #58151 + #10741 + stream=1 / pdi=1)",
            "provenance": "[Original Universal SM80-SM120 + Upstream #58151/#10741]",
            "scope": "[SM80-SM120 Universal / Upstream SGLang PRs]",
            "toggle": "SGLANG_QSA_GROUPED_INDEXER=0 SGLANG_GDN_INLINE_PREFOLD=0 SGLANG_HC_MIX_TILE_ROWS=0 SGLANG_QSA_CUDA_CHUNKED_PREFILL=0",
            "measured_ref_label": "R4_6",
            "status": "KEEP_PROVEN",
            "bloat_check": "ALL 0-bit-diff (KL=0.000000, max_abs_lp_diff=0.0, 1325/1325 + 21975/21976). B=896 steady 18,369.9-18,429.0 (+694-782 vs R3 hardened), wall 15,063-15,090 (broke 15K wall!), ITL p95 133.2ms (3.61x lower), P3 64K 28.1K (+10.5%) / 116K 27.6K (+11.1%), P5 64x8K ITL p99 14.24s->425.7ms (33.5x lower!).",
        },
    ]

    # Known dead / superseded bloat items already flagged for purge before freeze
    known_bloat_to_purge = [
        {
            "item": "Round 4 discarded exploration dirs: r4_w3_qsa_fp4_paged_prefill, r4_w3b_qsa_bf16_tile_union, r4_w5_gdn_inline_prefold, r4_w6_hc_prefill_fusion, r4_w7_silu_mul_fp8_quant",
            "reason": "Superseded or failed strict KL=0.000000 gate (r4_w3 0.61x Gate-1, r4_w3b KL=0.0303 -> r4_w3c 0-diff, r4_w5 L=32 spill -> r4_w5b 0-diff, r4_w6 KL=0.0512 -> r4_w6b 0-diff, r4_w7 KL=0.0568). All logged permanently in decision.tsv.",
            "action": "ALREADY_PURGED",
        },
        {
            "item": "kernels/sm120_review/routed_fp8_block128_v2.cuh & V1/V2 dispatch paths",
            "reason": "Superseded by V3 (Iter 6 V2 regressed vs Iter 5; Iter 8 V3 won +20.3 tok/s).",
            "action": "DELETE_BEFORE_FREEZE",
        },
        {
            "item": "patches/pr55227_hc_fusion.patch (if unused or superseded by SM120 hc_boundary)",
            "reason": "PR #58344 already provides SM120 hc_boundary_sm120; PR #55227 targets SM100 gate-stream path.",
            "action": "VERIFY_AND_PURGE_IF_UNUSED",
        },
        {
            "item": "patches/pr56441_dflash_lm_head.patch (duplicate of pr56441_on_pr58344.patch)",
            "reason": "Two PR #56441 patch files exist; keep only the single clean patch applied by deploy.sh.",
            "action": "DEDUP_BEFORE_FREEZE",
        },
        {
            "item": "Rejected drafters: yhfgyyf-FP8 (Iter 4: 362 vs 393), incoai (Iter 10: zh_logic FAIL)",
            "reason": "Measured inferior or failed quality gate; remove from default launch_profiles.json.",
            "action": "REMOVE_FROM_PROD_CONFIGS",
        },
        {
            "item": "kernels/sm120_review/probes.cu, check_codegen.py, check_layout.py, gpu_check.py (dev harnesses)",
            "reason": "Verify whether needed for unit-test reproducibility or move out of hot deploy upload.",
            "action": "SEPARATE_DEV_FROM_DEPLOY",
        },
        {
            "item": "optimization/round3_candidates/r3m1_sm120_fp8_all_m_dense/",
            "reason": "Rejected in R3_01 & R3_03 (failed KL=0.0694, dropped AL -4.1%).",
            "action": "DELETE_BEFORE_FREEZE",
        },
        {
            "item": "optimization/round3_candidates/r3_p1_hc_combine_norm_exact/",
            "reason": "Discarded at Gate 1 (0 bit diffs PASS, but 1.002x cold / 0.935x real-L2; superseded by r3_p1_hc_early_gate).",
            "action": "DELETE_BEFORE_FREEZE",
        },
        {
            "item": "optimization/round3_candidates/r3_p1_hc_fuse/",
            "reason": "Reverted in R3_09 (failed KL=0.0540); superseded by 0-bit-diff CUDA r3_p1_hc_early_gate.",
            "action": "DELETE_BEFORE_FREEZE",
        },
        {
            "item": "optimization/round3_candidates/r3_p1_moe_silu_fp8_fuse/",
            "reason": "Discarded at Gate 1 (R3_12_g1: -0.188 ms < 1.0 ms due to L2-hot intermediate_cache2).",
            "action": "DELETE_BEFORE_FREEZE",
        },
        {
            "item": "optimization/round3_candidates/r3_p1_cgraph_greedy_logits/",
            "reason": "Superseded by patches/apply_r3_bf16_logits_buffer.py (R3_08, keeps sampled requests inside CUDA graphs).",
            "action": "DELETE_BEFORE_FREEZE",
        },
        {
            "item": "optimization/round3_candidates/r3_gdn_verify_sm120_tune/",
            "reason": "Measured ceiling (+0.06 ms; stock kernel already 1,143 GB/s live on SM120).",
            "action": "DELETE_BEFORE_FREEZE",
        },
        {
            "item": "optimization/round3_candidates/r3_qsa_fp4_singlepass/",
            "reason": "Superseded by experiments_b/qsa_fp4_sparse_decode_opt.py + upstream_prs/pr01*.",
            "action": "DELETE_BEFORE_FREEZE",
        },
        {
            "item": "optimization/round3_candidates/r3_vocab_chunked_greedy_lmhead/",
            "reason": "Superseded by R3_08 native BF16 GraphSharedOutput logits buffer (pr07); chunked BF16 microbench 5.99ms > 5.73ms stock.",
            "action": "DELETE_BEFORE_FREEZE",
        },
        {
            "item": "optimization/DECISION_ARCHIVE_DRAFT.md & optimization/generate_decision_archive.py",
            "reason": "v1 draft generator superseded by docs/OPTIMIZATION_DECISION_ARCHIVE.md.",
            "action": "DELETE_BEFORE_FREEZE",
        },
        {
            "item": "optimization/candidates/cand03_gpu_suffix_hybrid_and_batch_bypass/",
            "reason": "Rejected in Iter 19 (already removed).",
            "action": "ALREADY_PURGED",
        },
    ]

    for layer in layers:
        ref = by_label.get(layer["measured_ref_label"])
        if ref:
            layer["measured_snapshot"] = {
                "b1_realistic_mean": ref.b1_realistic_mean,
                "b1_realistic_max": ref.b1_realistic_max,
                "b1_short": ref.b1_short_tok_s,
                "batch_b32": ref.batch_b32_tok_s,
                "batch_b64": ref.batch_b64_tok_s,
                "vram_gib": ref.vram_peak_gib,
                "quality": ref.quality_verdict,
            }

    return {
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "ablation_layers": layers,
        "bloat_purge_watchlist": known_bloat_to_purge,
    }


# ---------------------------------------------------------------------------
# Markdown Frontier & Decision Report Writer
# ---------------------------------------------------------------------------
def render_frontier_report(
    records: List[CandidateRecord],
    fronts: List[List[CandidateRecord]],
    map_elites: Dict[str, Dict[str, Any]],
    roofline: Dict[str, Any],
    island_stats: Dict[str, Any],
    proposals: List[MutationProposal],
    tpe_suggestions: List[Dict[str, Any]],
    ablation: Dict[str, Any],
) -> str:
    lines: List[str] = []
    lines.append("# Qwen4-35B-A3B G4 (SM120) — Global Multi-Island Optimization Frontier & Search Archive")
    lines.append("")
    lines.append(f"> **Updated (UTC):** `{dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}` | **Ingested Runs:** `{len(records)}` | **Live GDDR7 BW:** `{LIVE_STREAM_BW_GBS:.0f} GB/s`")
    lines.append("> **Constraints:** Target weights strictly `>= FP8/Q8`, ZERO quality / uncensored degradation (`quality_eval.py PASS`).")
    lines.append("")

    # 1. NSGA-II Rank-0 Pareto Front
    lines.append("## 1. NSGA-II Feasible Pareto Front (Rank 0 — FP8)")
    lines.append("")
    lines.append("| Iter | Label | Island | Realistic b=1 Mean (Peak) | Batch Peak (b=32 / b=64) | TTFT (ms) | p95 cITL (ms) | VRAM (GiB) | Quality | Crowding |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---:|---|---:|")
    if fronts:
        for r in fronts[0]:
            b1_s = f"{r.b1_realistic_mean:.1f} ({r.b1_realistic_max:.1f})" if r.b1_realistic_mean else f"{r.b1_short_tok_s or 0:.1f} (short)"
            bp_s = f"{r.batch_b32_tok_s or 0:.0f} / {r.batch_b64_tok_s:.0f}" if r.batch_b64_tok_s else f"{r.batch_peak_tok_s or 0:.0f}"
            cd = "∞" if math.isinf(r.crowding_distance) else f"{r.crowding_distance:.2f}"
            lines.append(
                f"| {r.iteration} | `{r.label}` | {r.island} | **{b1_s}** | {bp_s} | {r.ttft_ms or 0:.1f} | {r.itl_p95_ms or 0:.2f} | {r.vram_peak_gib or 0:.2f} | {r.quality_verdict} | {cd} |"
            )
    lines.append("")

    # Infeasible / Failed Gate Archive (Negative Transfer)
    failed = [r for r in records if not r.feasible]
    if failed:
        lines.append("### Rejected / Infeasible Candidates (Negative-Transfer Guard)")
        for r in failed:
            lines.append(f"- **`{r.label}`** (Iter {r.iteration}, Island {r.island}, {r.precision.upper()}): `FAIL` — `{'; '.join(r.quality_fail_reasons)}`")
        lines.append("")

    # 2. MAP-Elites Behavioral Niche Grid
    lines.append("## 2. MAP-Elites Behavioral Niche Champions")
    lines.append("")
    lines.append("| Niche (Workload × VRAM Tier) | Champion Label | Island | Niche Score | b=1 Mean | Batch Peak | VRAM (GiB) |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for niche, info in map_elites.items():
        lines.append(
            f"| `{niche}` | `{info['label']}` | {info['island']} | **{info['score']}** | {info['b1_realistic_mean'] or '-'} | {info['batch_peak_tok_s'] or '-'} | {info['vram_peak_gib'] or '-'} |"
        )
    lines.append("")

    # 3. Physics Roofline & Saturation Diagnosis
    lines.append("## 3. SM120 Physics Roofline & Saturation Diagnosis (Escape Local Optima!)")
    lines.append("")
    lines.append("| Component | Exposed (us) | Share | Est. Bytes (GB) | Achieved BW | Saturated? | Escape Basin |")
    lines.append("|---|---:|---:|---:|---:|---|---|")
    for c in roofline["components"]:
        sat = "**YES (99%+)**" if c["saturated"] else "No"
        lines.append(
            f"| `{c['name']}` | {c['exposed_us']:.1f} | {c['share_pct']:.1f}% | {c['weight_gb_est']:.3f} | {c['achieved_bw_pct']:.1f}% | {sat} | {c['escape_strategy']} |"
        )
    lines.append("")

    # 4. Contextual UCB1 Island Bandit Scores
    lines.append("## 4. Contextual UCB1 Island Controller & Stagnation Detector")
    lines.append("")
    lines.append("| Island | Trials | Best b=1 | Stagnated? | Roofline Prior | UCB Score |")
    lines.append("|---|---:|---:|---|---:|---:|")
    for k, st in sorted(island_stats.items(), key=lambda x: -x[1]["ucb_score"]):
        lines.append(
            f"| **{k}** ({st['name']}) | {st['trials']} | {st['best_b1'] or '-'} | {'YES -> JUMP!' if st['stagnated'] else 'No'} | {st['roofline_headroom_prior']:.2f} | **{st['ucb_score']:.4f}** |"
        )
    lines.append("")

    # 5. Ranked Orthogonal Next-Batch Mutation Queue
    lines.append("## 5. Ranked Orthogonal Next-Batch Mutation Queue (Zero GPU Duplication)")
    lines.append("")
    lines.append("| Priority | ID | Island | Gen (/5) | Status | Risk | Effort | Est. Step Δ (ms) | Est. b=1 Δ | Est. Batch Δ | VRAM Δ | UCB | Path |")
    lines.append("|---:|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|")
    for idx, p in enumerate(proposals, 1):
        lines.append(
            f"| {idx} | `{p.proposal_id}` | {p.island} | {p.generality_score:.1f} | `{p.status}` | `{p.risk}` | {p.effort_min}m | {p.expected_step_delta_ms[0]:+.2f}..{p.expected_step_delta_ms[1]:+.2f} | {p.expected_b1_delta_pct[0]:+.0f}%..{p.expected_b1_delta_pct[1]:+.0f}% | {p.expected_batch_delta_pct[0]:+.0f}%..{p.expected_batch_delta_pct[1]:+.0f}% | {p.expected_vram_delta_gib:+.1f} GiB | **{p.ucb_score}** | `{p.candidate_path}` |"
        )
    lines.append("")

    # 6. Island D TPE Surrogate Runtime Proposals
    lines.append("## 6. Island D — TPE Surrogate Recommended Runtime Points")
    lines.append("")
    lines.append("| Rank | `mem_fraction` | `max_mamba` | `chunked_prefill` | `block_size` | `ple_gpu` | TPE EI Score |")
    lines.append("|---:|---:|---:|---:|---:|---|---:|")
    for idx, c in enumerate(tpe_suggestions, 1):
        lines.append(
            f"| {idx} | {c['mem_fraction']} | {c['max_mamba']} | {c['chunked_prefill']} | {c['block_size']} | {c['ple_gpu']} | **{c['tpe_ei_score']}** |"
        )
    lines.append("")

    # 7. Bloat-Purge Watchlist
    lines.append("## 7. Pre-Freeze Bloat-Purge Watchlist")
    lines.append("")
    for b in ablation["bloat_purge_watchlist"]:
        lines.append(f"- **`{b['action']}`** — `{b['item']}`: {b['reason']}")
    lines.append("")
    return "\n".join(lines)


def sync_all(verbose: bool = True) -> Dict[str, Any]:
    OPT_DIR.mkdir(parents=True, exist_ok=True)
    records = ingest_records()
    fronts = run_nsga2(records)
    map_elites = build_map_elites(records)
    roofline = compute_roofline_budget()
    island_stats, proposals = build_proposal_queue(records)
    tpe_suggestions = tpe_suggest_runtime_knobs(records, n_suggest=4)
    ablation = build_ablation_matrix(records)

    archive = {
        "updated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "hardware": {
            "gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition (G4 SM120)",
            "live_stream_bw_gbs": LIVE_STREAM_BW_GBS,
            "vram_total_gib": G4_VRAM_TOTAL_GIB,
            "sm_count": G4_SM_COUNT,
            "pcie_gen5_gbs": G4_PCIE_GEN5_GBS,
        },
        "num_ingested_runs": len(records),
        "pareto_front_rank0": [r.label for r in fronts[0]] if fronts else [],
        "island_ucb_stats": island_stats,
        "map_elites": map_elites,
        "roofline": roofline,
        "proposals": [asdict(p) for p in proposals],
        "tpe_runtime_suggestions": tpe_suggestions,
        "records": [asdict(r) for r in records],
    }

    (OPT_DIR / "search_archive.json").write_text(json.dumps(archive, indent=2), encoding="utf-8")
    (OPT_DIR / "ablation_plan.json").write_text(json.dumps(ablation, indent=2), encoding="utf-8")
    report_md = render_frontier_report(
        records, fronts, map_elites, roofline, island_stats, proposals, tpe_suggestions, ablation
    )
    (OPT_DIR / "frontier_report.md").write_text(report_md, encoding="utf-8")

    if verbose:
        print(f"[GOES] Ingested {len(records)} runs -> {OPT_DIR / 'search_archive.json'}")
        print(f"[GOES] NSGA-II Rank-0 Pareto Front ({len(fronts[0]) if fronts else 0} points): {archive['pareto_front_rank0']}")
        print("[GOES] Island UCB Rankings:")
        for k, st in sorted(island_stats.items(), key=lambda x: -x[1]["ucb_score"]):
            print(f"  Island {k}: UCB={st['ucb_score']:.4f} trials={st['trials']} best_b1={st['best_b1']} stagnated={st['stagnated']}")
        print("[GOES] Top 5 Ready Orthogonal Mutations:")
        for p in [x for x in proposals if x.status == "READY_FOR_GPU"][:5]:
            print(f"  [{p.island}] {p.proposal_id} (UCB={p.ucb_score}, risk={p.risk}, effort={p.effort_min}m): {p.title}")
    return archive


def main() -> int:
    ap = argparse.ArgumentParser(description="GOES Multi-Island MAP-Elites/NSGA-II/UCB Optimizer for Qwen4-35B-A3B")
    ap.add_argument("--sync", action="store_true", help="Ingest latest benchmark/quality logs and update archive + reports")
    ap.add_argument("--propose", type=int, default=0, help="Print top K ready-for-GPU proposals as JSON")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    archive = sync_all(verbose=not args.quiet)
    if args.propose > 0:
        ready = [p for p in archive["proposals"] if p["status"] == "READY_FOR_GPU"][: args.propose]
        print(json.dumps(ready, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
