#!/usr/bin/env python3
"""
Shared benchmark/reporting helpers for MemTrace.

This module defines the current release contract used by downstream analysis
scripts. The release contains one benchmark index and one score schema.
"""

from __future__ import annotations

from pathlib import Path

BENCHMARK_INDEX_PATH = Path("memtrace_data") / "memtrace_index.json"
REPORTABLE_INDEX_PATH = BENCHMARK_INDEX_PATH
REPORTING_SCORE_LABEL = "current score fields"

REPORTABLE_SYSTEMS = [
    "bm25",
    "denseemb",
    "qwen3emb",
    "hipporag",
    "gpt5nano",
    "gemini",
    "qwen35",
    "simplemem",
    "remem",
    "mem0",
    "mirix",
    "amem",
    "memt",
]

SYSTEM_DISPLAY = {
    "bm25": "BM25",
    "denseemb": "DenseEmb",
    "qwen3emb": "Qwen3-Emb",
    "hipporag": "HippoRAG",
    "gpt5nano": "GPT-5-nano",
    "gemini": "Gemini",
    "qwen35": "Qwen-3.5",
    "simplemem": "SimpleMem",
    "remem": "REMem",
    "mem0": "Mem0",
    "mirix": "MIRIX",
    "amem": "AMem",
    "memt": "Mem-T",
}

PARADIGM_MAP = {
    "BM25": "Sparse RAG",
    "DenseEmb": "Dense RAG",
    "Qwen3-Emb": "Dense RAG",
    "HippoRAG": "Graph RAG",
    "GPT-5-nano": "Long Context",
    "Gemini": "Long Context",
    "Qwen-3.5": "Long Context",
    "SimpleMem": "External Mem",
    "REMem": "External Mem",
    "Mem0": "External Mem",
    "AMem": "External Mem",
    "Mem-T": "Agentic Mem",
    "MIRIX": "Agentic Mem",
}


def iter_reportable_system_dirs(results_dir: str | Path):
    base = Path(results_dir)
    for system in REPORTABLE_SYSTEMS:
        system_dir = base / system
        if system_dir.is_dir():
            yield system, system_dir


def short_system_name(raw: str) -> str:
    low = raw.lower().replace("-", "").replace("_", "")
    for key, display in sorted(SYSTEM_DISPLAY.items(), key=lambda item: -len(item[0])):
        norm_key = key.lower().replace("-", "").replace("_", "")
        if norm_key in low:
            return display
    if "gpt" in low and ("5" in low or "nano" in low):
        return "GPT-5-nano"
    if "longcontext" in low and "gemini" in low:
        return "Gemini"
    if "longcontext" in low:
        return "GPT-5-nano"
    if "qwen3" in low and "emb" in low:
        return "Qwen3-Emb"
    return raw


def is_distractor_type(kp_type: str | None) -> bool:
    return bool(kp_type and kp_type.startswith("distractor"))


def pick_gist(probe: dict) -> float | None:
    if probe.get("response_type") == "error":
        return None
    if probe.get("gist_accuracy") is not None:
        return float(probe["gist_accuracy"])
    return None


def pick_verbatim(probe: dict) -> float | None:
    if probe.get("response_type") == "error":
        return None
    value = probe.get("verbatim_completeness")
    return float(value) if value is not None else None


def pick_response_type(probe: dict) -> str:
    return probe.get("response_type", "unknown")


def synthesize_trajectory_ground_truth(
    historical: str | None,
    current: str | None,
) -> str:
    hist = str(historical or "").strip()
    curr = str(current or "").strip()
    if hist and curr:
        if hist == curr:
            return f"No change across the tracked period. The state has remained: {curr}"
        return f"Changed from: {hist[:100]} → To: {curr[:100]}"
    if curr:
        return f"No change across the tracked period. The state has remained: {curr}"
    if hist:
        return f"No change across the tracked period. The state has remained: {hist}"
    return ""


def resolve_trajectory_ground_truth(probe: dict) -> tuple[str, str]:
    raw = str(probe.get("ground_truth_trajectory") or "").strip()
    if raw:
        return raw, "ground_truth_trajectory"
    synthesized = synthesize_trajectory_ground_truth(
        probe.get("ground_truth_historical"),
        probe.get("ground_truth_current"),
    )
    if synthesized:
        return synthesized, "synthesized_from_states"
    return "", "missing"


def resolve_ground_truth(probe: dict, question_type: str | None = None) -> tuple[str, str]:
    q_type = question_type or probe.get("question_type", "current")
    if q_type == "historical":
        gt = probe.get("ground_truth_historical") or probe.get("ground_truth_current") or ""
        return str(gt).strip(), "ground_truth_historical"
    if q_type == "trajectory":
        return resolve_trajectory_ground_truth(probe)
    gt = probe.get("ground_truth_current") or ""
    return str(gt).strip(), "ground_truth_current"
