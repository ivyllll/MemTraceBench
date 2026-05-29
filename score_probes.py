#!/usr/bin/env python3
"""
MemTrace Scoring & Analysis (Step 3)
=====================================
Scores all probe responses using nugget-based GPT-4o evaluation.
Produces per-KP retention curves and system comparison tables.

Usage:
    python score_probes.py --results-dir memtrace_results/ [--output analysis_results/analysis_results.json]
"""

import json
import os
import sys
import time
import argparse
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from openai import OpenAI
else:
    OpenAI = Any

from memtrace_benchmark_utils import resolve_ground_truth

SCORING_PROMPT = """You are evaluating a memory system's response about a user's personal information.

Given:
- The QUESTION asked to the system
- The GROUND TRUTH (what the correct answer should be)
- The SYSTEM RESPONSE (what the system actually said)

Score the response on these dimensions:

1. GIST_ACCURACY (0 or 1): Is the core semantic meaning of the response correct?
   1 = The main fact/claim matches the ground truth
   0 = The main fact/claim is wrong or the system says "I don't know"

2. VERBATIM_COMPLETENESS (0.0 to 1.0): How many specific details from the ground truth
   are present in the response? Count the atomic facts (nuggets) in the ground truth,
   then count how many appear in the response.
   1.0 = All details present
   0.5 = About half the details present
   0.0 = No specific details (even if gist is correct)

3. RESPONSE_TYPE (one of: correct, partial, abstention, hallucination):
   correct = Response is factually accurate
   partial = Some parts correct, some missing
   abstention = System explicitly says "I don't know" or equivalent
   hallucination = System provides confident but incorrect information

Respond in JSON only:
{"gist_accuracy": 0_or_1, "verbatim_completeness": 0.0_to_1.0, "response_type": "type", "reasoning": "brief explanation"}
"""

TRAJECTORY_SCORING_PROMPT = """You are evaluating a memory system's response about a user's personal information.

Given:
- The QUESTION asked to the system (asking about TRAJECTORY — how something has changed over time)
- The GROUND TRUTH (the actual trajectory information)
- The SYSTEM RESPONSE (what the system actually said)

Score the response on these dimensions:

1. GIST_ACCURACY (0 or 1): Does the response's trajectory claim match the ground truth's trajectory?
   1 = The core trajectory claim (change or no-change, and direction if changed) is correct
   0 = Incorrect trajectory claim, or abstention ("I don't know") when ground truth has info

2. VERBATIM_COMPLETENESS (0.0 to 1.0): How many specific details from the ground truth trajectory
   are present in the response? Count the atomic facts (nuggets) in the ground truth,
   then count how many appear in the response.

3. RESPONSE_TYPE (one of: correct, partial, abstention, hallucination):
   correct = Trajectory matches ground truth accurately
   partial = Some parts of trajectory correct
   abstention = System explicitly says "I don't know" or equivalent
   hallucination = System provides confident but incorrect trajectory

Special case: when ground truth indicates NO CHANGE (state has remained stable), a response
that says "nothing has changed" or "state remains X" is CORRECT. A response fabricating
change is a hallucination.

Respond in JSON only:
{"gist_accuracy": 0_or_1, "verbatim_completeness": 0.0_to_1.0, "response_type": "type", "reasoning": "brief explanation"}
"""

_THREAD_LOCAL = threading.local()


def _create_client(api_key: str) -> OpenAI:
    from openai import OpenAI as _OpenAI

    return _OpenAI(api_key=api_key)


def _get_thread_client(api_key: str) -> OpenAI:
    client = getattr(_THREAD_LOCAL, "client", None)
    cached_api_key = getattr(_THREAD_LOCAL, "api_key", None)
    if client is None or cached_api_key != api_key:
        client = _create_client(api_key)
        _THREAD_LOCAL.client = client
        _THREAD_LOCAL.api_key = api_key
    return client


def score_single_probe(client: OpenAI, probe: dict, model: str = "gpt-4o") -> dict:
    """Score a single probe response."""
    q_type = probe.get("question_type", "current")
    gt, _ = resolve_ground_truth(probe, q_type)
    prompt = TRAJECTORY_SCORING_PROMPT if q_type == "trajectory" else SCORING_PROMPT

    if not gt:
        return {"gist_accuracy": None, "verbatim_completeness": None,
                "response_type": "no_ground_truth", "reasoning": "No ground truth available"}

    user_msg = (
        f"QUESTION: {probe['question']}\n\n"
        f"GROUND TRUTH: {gt}\n\n"
        f"SYSTEM RESPONSE: {probe['response']}"
    )

    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                max_tokens=200,
                response_format={"type": "json_object"},
            )
            text = response.choices[0].message.content.strip()
            return json.loads(text)
        except Exception as e:
            if attempt < 2:
                time.sleep(2 ** attempt)
            else:
                return {"gist_accuracy": None, "verbatim_completeness": None,
                        "response_type": "error", "reasoning": str(e)}


def score_single_probe_parallel(probe: dict, model: str, api_key: str) -> dict:
    """Score a single probe inside a worker thread."""
    client = _get_thread_client(api_key)
    return score_single_probe(client, probe, model=model)


def save_scored_probes(all_probes: list[dict], file_payloads: dict[str, dict]) -> None:
    """Persist scored probes back to their source JSON files."""
    probes_by_file = defaultdict(list)
    for probe in all_probes:
        probes_by_file[probe["_source_file"]].append(probe)

    for source_file, probes in probes_by_file.items():
        payload = file_payloads.get(source_file, {})
        for probe in probes:
            probe.pop("_source_file", None)
        payload["probes"] = probes
        if probes:
            payload["system"] = probes[0].get("system", payload.get("system", "unknown"))
        with open(source_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)


def compute_retention_curves(scored_probes: list[dict]) -> dict:
    """Aggregate scored probes into retention curves by system, KP type, and question type."""
    curves = defaultdict(lambda: defaultdict(list))

    for probe in scored_probes:
        if probe.get("gist_accuracy") is None:
            continue

        key = (probe["system"], probe["kp_type"], probe["question_type"])
        curves[key]["windows"].append(probe["window_end_session"])
        curves[key]["gist_scores"].append(probe["gist_accuracy"])
        curves[key]["verbatim_scores"].append(probe["verbatim_completeness"])
        curves[key]["response_types"].append(probe.get("response_type", "unknown"))

    # Compute averages per window
    result = {}
    for key, data in curves.items():
        system, kp_type, q_type = key
        # Group by window
        window_scores = defaultdict(lambda: {"gist": [], "verbatim": [], "types": []})
        for i, w in enumerate(data["windows"]):
            window_scores[w]["gist"].append(data["gist_scores"][i])
            window_scores[w]["verbatim"].append(data["verbatim_scores"][i])
            window_scores[w]["types"].append(data["response_types"][i])

        curve_points = []
        for w in sorted(window_scores.keys()):
            ws = window_scores[w]
            n = len(ws["gist"])
            gist_avg = sum(ws["gist"]) / n
            verbatim_avg = sum(ws["verbatim"]) / n
            hallucination_rate = sum(1 for t in ws["types"] if t == "hallucination") / n
            abstention_rate = sum(1 for t in ws["types"] if t == "abstention") / n

            curve_points.append({
                "window_end_session": w,
                "n_probes": n,
                "gist_accuracy": round(gist_avg, 3),
                "verbatim_completeness": round(verbatim_avg, 3),
                "hallucination_rate": round(hallucination_rate, 3),
                "abstention_rate": round(abstention_rate, 3),
            })

        result_key = f"{system}__{kp_type}__{q_type}"
        result[result_key] = {
            "system": system,
            "kp_type": kp_type,
            "question_type": q_type,
            "curve": curve_points,
        }

    return result


def main():
    parser = argparse.ArgumentParser(description="MemTrace: Score probes and compute curves")
    parser.add_argument("--results-dir", type=str, required=True)
    parser.add_argument("--output", type=str, default="analysis_results/analysis_results.json")
    parser.add_argument("--scoring-model", type=str, default="gpt-4o")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent scoring workers (default: 1)",
    )
    parser.add_argument("--skip-scoring", action="store_true",
                        help="Skip scoring, just compute curves from already-scored probes")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    result_files = list(results_dir.glob("*.json"))
    print(f"Found {len(result_files)} result files in {results_dir}")

    # Load all probes
    all_probes = []
    file_payloads = {}
    for rf in result_files:
        with open(rf, "r", encoding="utf-8") as f:
            data = json.load(f)
        file_payloads[str(rf)] = data
        probes = data.get("probes", [])
        for p in probes:
            if "system" not in p:
                p["system"] = data.get("system", rf.stem.split("_user_")[0])
            p["_source_file"] = str(rf)
        all_probes.extend(probes)

    print(f"Total probes loaded: {len(all_probes)}")

    # Score if needed
    if not args.skip_scoring:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            print("ERROR: Set OPENAI_API_KEY for scoring")
            sys.exit(1)

        unscored_indices = [
            i
            for i, probe in enumerate(all_probes)
            if "gist_accuracy" not in probe or probe.get("response_type") == "error"
        ]
        print(f"Probes to score: {len(unscored_indices)}")

        if args.workers <= 1:
            client = _create_client(api_key)
            for i, probe_idx in enumerate(unscored_indices):
                probe = all_probes[probe_idx]
                score = score_single_probe(client, probe, model=args.scoring_model)
                probe.update(score)

                if (i + 1) % 50 == 0:
                    print(f"  Scored {i+1}/{len(unscored_indices)}...")
                time.sleep(0.3)
        else:
            print(f"Using {args.workers} parallel scoring workers...")
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                future_to_idx = {
                    executor.submit(
                        score_single_probe_parallel,
                        all_probes[probe_idx],
                        args.scoring_model,
                        api_key,
                    ): probe_idx
                    for probe_idx in unscored_indices
                }

                for i, future in enumerate(as_completed(future_to_idx)):
                    probe_idx = future_to_idx[future]
                    all_probes[probe_idx].update(future.result())

                    if (i + 1) % 50 == 0 or (i + 1) == len(unscored_indices):
                        print(f"  Scored {i+1}/{len(unscored_indices)}...")

        save_scored_probes(all_probes, file_payloads)

    # Remove internal bookkeeping field if scoring was skipped
    for p in all_probes:
        p.pop("_source_file", None)

    # Compute retention curves
    print("\nComputing retention curves...")
    curves = compute_retention_curves(all_probes)

    # Summary statistics
    print(f"\n{'='*60}")
    print("RETENTION CURVE SUMMARY")
    print(f"{'='*60}")

    for key, curve_data in sorted(curves.items()):
        system = curve_data["system"]
        kp_type = curve_data["kp_type"]
        q_type = curve_data["question_type"]
        points = curve_data["curve"]

        if len(points) < 2:
            continue

        first_gist = points[0]["gist_accuracy"]
        last_gist = points[-1]["gist_accuracy"]
        first_verb = points[0]["verbatim_completeness"]
        last_verb = points[-1]["verbatim_completeness"]

        print(f"\n  {system} | {kp_type} | {q_type}:")
        print(f"    Gist:     {first_gist:.2f} → {last_gist:.2f} (Δ={last_gist-first_gist:+.2f})")
        print(f"    Verbatim: {first_verb:.2f} → {last_verb:.2f} (Δ={last_verb-first_verb:+.2f})")
        print(f"    Points:   {[p['window_end_session'] for p in points]}")

    # Save analysis
    output = {
        "n_probes_total": len(all_probes),
        "n_systems": len(set(p.get("system", "") for p in all_probes)),
        "curves": curves,
        "per_system_summary": {},
    }

    # Per-system summary
    for system in set(p.get("system", "") for p in all_probes):
        sys_probes = [p for p in all_probes if p.get("system") == system]
        scored = [p for p in sys_probes if p.get("gist_accuracy") is not None]
        if scored:
            avg_gist = sum(p["gist_accuracy"] for p in scored) / len(scored)
            avg_verb = sum(p["verbatim_completeness"] for p in scored) / len(scored)
            output["per_system_summary"][system] = {
                "n_probes": len(scored),
                "avg_gist_accuracy": round(avg_gist, 3),
                "avg_verbatim_completeness": round(avg_verb, 3),
            }

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nAnalysis saved to: {args.output}")


if __name__ == "__main__":
    main()
