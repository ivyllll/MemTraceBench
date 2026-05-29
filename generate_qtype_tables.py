#!/usr/bin/env python3
"""
Generate report-ready per-question-type result tables for MemTrace.

Current, historical, and trajectory questions are reported separately. Current
and historical main tables default to core KPs only; appendix tables re-add
distractors so their contribution remains explicit.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

from memtrace_benchmark_utils import (
    PARADIGM_MAP,
    REPORTABLE_SYSTEMS,
    REPORTING_SCORE_LABEL,
    SYSTEM_DISPLAY,
    is_distractor_type,
    pick_gist,
    pick_response_type,
    pick_verbatim,
)

SYSTEMS_ORDER = REPORTABLE_SYSTEMS
NAMES = {system: SYSTEM_DISPLAY[system] for system in SYSTEMS_ORDER}
PARADIGM = {system: PARADIGM_MAP.get(SYSTEM_DISPLAY[system], "") for system in SYSTEMS_ORDER}


def bootstrap_ci(values, n_boot=2000, rng_seed=42):
    clean = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not clean:
        return (float("nan"), float("nan"))
    if len(clean) == 1:
        return (clean[0], clean[0])
    rng = random.Random(rng_seed)
    boots = []
    for _ in range(n_boot):
        sample = [rng.choice(clean) for _ in range(len(clean))]
        boots.append(sum(sample) / len(sample))
    boots.sort()
    lo_idx = int(0.025 * (len(boots) - 1))
    hi_idx = int(0.975 * (len(boots) - 1))
    return boots[lo_idx], boots[hi_idx]


def load_system(results_dir: str, system: str):
    rows = []
    system_dir = Path(results_dir) / system
    for result_file in sorted(system_dir.glob(f"{system}_user_*.json")):
        with open(result_file, encoding="utf-8") as f:
            payload = json.load(f)
        uid = result_file.stem.split("_user_")[1]
        for probe in payload.get("probes", []):
            gist = pick_gist(probe)
            if gist is None:
                continue
            verbatim = pick_verbatim(probe)
            rows.append({
                "user_id": uid,
                "system": NAMES[system],
                "paradigm": PARADIGM[system],
                "kp_type": probe["kp_type"],
                "kp_id": probe["kp_id"],
                "question_type": probe["question_type"],
                "expected_state": probe.get("expected_state"),
                "gist": gist,
                "verbatim": verbatim if verbatim is not None else 0.0,
                "response_type": pick_response_type(probe),
                "is_distractor": is_distractor_type(probe["kp_type"]),
            })
    return rows


def build_table(rows: list[dict], qtype: str, include_distractors: bool) -> list[dict]:
    """Per-system summary for one question type, macro-averaged over users."""
    sub = [row for row in rows if row["question_type"] == qtype]
    if not include_distractors:
        sub = [row for row in sub if not row["is_distractor"]]
    if not sub:
        return []

    user_level = {}
    for row in sub:
        key = (row["user_id"], row["system"], row["paradigm"])
        agg = user_level.setdefault(
            key,
            {
                "gist_sum": 0.0,
                "verbatim_sum": 0.0,
                "hallu_sum": 0.0,
                "abst_sum": 0.0,
                "n": 0,
                "n_distractor": 0,
            },
        )
        agg["gist_sum"] += row["gist"]
        agg["verbatim_sum"] += row["verbatim"]
        agg["hallu_sum"] += 1.0 if row["response_type"] == "hallucination" else 0.0
        agg["abst_sum"] += 1.0 if row["response_type"] == "abstention" else 0.0
        agg["n"] += 1
        agg["n_distractor"] += 1 if row["is_distractor"] else 0

    grouped = {}
    for (user_id, system, paradigm), agg in user_level.items():
        n = agg["n"]
        grouped.setdefault((system, paradigm), []).append({
            "user_id": user_id,
            "gist": agg["gist_sum"] / n,
            "verbatim": agg["verbatim_sum"] / n,
            "hallu": agg["hallu_sum"] / n,
            "abst": agg["abst_sum"] / n,
            "n": n,
            "n_distractor": agg["n_distractor"],
        })

    table_rows = []
    for (system, paradigm), group in grouped.items():
        row = {
            "System": system,
            "Paradigm": paradigm,
            "N_probes": int(sum(item["n"] for item in group)),
            "N_users": int(len({item["user_id"] for item in group})),
            "Distractor_rows": int(sum(item["n_distractor"] for item in group)),
        }
        for label, col in [
            ("Gist", "gist"),
            ("Verbatim", "verbatim"),
            ("Hallu.", "hallu"),
            ("Abst.", "abst"),
        ]:
            vals = [item[col] for item in group]
            lo, hi = bootstrap_ci(vals)
            row[label] = round(sum(vals) / len(vals), 3)
            row[f"{label}_CI"] = f"[{lo:.3f}, {hi:.3f}]"
        table_rows.append(row)

    order_index = {NAMES[s]: i for i, s in enumerate(SYSTEMS_ORDER)}
    return sorted(table_rows, key=lambda row: order_index.get(row["System"], 99))


def build_metadata(rows: list[dict]) -> list[dict]:
    metadata_rows = []
    for qtype in ["current", "historical", "trajectory"]:
        sub = [row for row in rows if row["question_type"] == qtype]
        if not sub:
            continue
        total = len(sub)
        distractor_rows = sum(1 for row in sub if row["is_distractor"])
        metadata_rows.append({
            "Question_Type": qtype,
            "Rows": total,
            "Distractor_Rows": distractor_rows,
            "Distractor_Share": round(distractor_rows / total, 3),
            "Core_Rows": total - distractor_rows,
        })
    return metadata_rows


def table_to_markdown(rows: list[dict], title: str, qtype: str, include_distractors: bool) -> str:
    distractor_note = "included" if include_distractors else "excluded (core KP rows only)"
    lines = [f"## {title}", ""]
    lines.append(
        f"Question type: **{qtype}**   |   Distractors: **{distractor_note}**   |   "
        f"Score precedence: **{REPORTING_SCORE_LABEL}**"
    )
    lines.append("")
    lines.append("| System | Paradigm | N probes | Gist | Verbatim | Hallu % | Abst % |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for row in rows:
        lines.append(
            f"| {row['System']} | {row['Paradigm']} | {row['N_probes']:,} | "
            f"{row['Gist']:.3f} {row['Gist_CI']} | "
            f"{row['Verbatim']:.3f} {row['Verbatim_CI']} | "
            f"{row['Hallu.']:.3f} | {row['Abst.']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def metadata_to_markdown(rows: list[dict]) -> str:
    lines = [
        "| Question Type | Rows | Distractor Rows | Distractor Share | Core Rows |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['Question_Type']} | {int(row['Rows']):,} | {int(row['Distractor_Rows']):,} | "
            f"{row['Distractor_Share']:.3f} | {int(row['Core_Rows']):,} |"
        )
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Generate report-ready question-type result tables")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output-dir", default="figures")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    print("Loading systems:")
    for system in SYSTEMS_ORDER:
        rows = load_system(args.results_dir, system)
        if not rows:
            print(f"  {system}: no data, skipping")
            continue
        all_rows.extend(rows)
        print(f"  {system}: {len(rows)} rows")

    rows = all_rows
    print(f"\nTotal rows: {len(rows):,}\n")

    metadata = build_metadata(rows)
    write_csv(output_dir / "table1_question_type_metadata.csv", metadata)
    print("  [saved] table1_question_type_metadata.csv")

    qtype_configs = [
        ("current", False, "table1a_current_core.csv", "Table 1a — Current (Core Only)"),
        ("historical", False, "table1b_historical_core.csv", "Table 1b — Historical (Core Only)"),
        ("trajectory", False, "table1c_trajectory_core.csv", "Table 1c — Trajectory"),
        ("current", True, "table1a_current_with_distractors.csv", "Appendix A1 — Current (With Distractors)"),
        ("historical", True, "table1b_historical_with_distractors.csv", "Appendix A2 — Historical (With Distractors)"),
    ]

    md_sections = [
        "# Main Results by Question Type",
        "",
        f"_Score source: {REPORTING_SCORE_LABEL}. "
        "Main tables use core KP rows only for current/historical so distractor-driven inflation stays explicit; "
        "appendix tables re-add distractors for disclosure._",
        "",
        "## Question-Type Metadata",
        "",
        metadata_to_markdown(metadata),
        "",
    ]

    for qtype, include_distractors, csv_name, title in qtype_configs:
        table = build_table(rows, qtype, include_distractors=include_distractors)
        if not table:
            print(f"  {qtype} ({'with' if include_distractors else 'core-only'}): no rows")
            continue
        write_csv(output_dir / csv_name, table)
        best = max(table, key=lambda row: row["Gist"])
        print(
            f"  [saved] {csv_name} "
            f"(n={sum(row['N_probes'] for row in table):,}, best={best['System']} gist={best['Gist']:.3f})"
        )
        md_sections.append(
            table_to_markdown(
                table,
                title=title,
                qtype=qtype,
                include_distractors=include_distractors,
            )
        )

    md_path = output_dir / "table1_qtype_breakdown.md"
    md_path.write_text("\n".join(md_sections), encoding="utf-8")
    print(f"\n  [saved] {md_path}")


if __name__ == "__main__":
    main()
