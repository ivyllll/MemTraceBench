#!/usr/bin/env python3
"""
Validate the shipped MemTrace benchmark design against the reportable contract.

Checks:
1. Actual KPI / probe / question-type composition
2. Trajectory GT coverage (dedicated vs synthesized vs unresolved)
3. Dynamic first-mention consistency against source sessions
4. Dynamic pre/post update window coverage
5. Required question completeness by base probe
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from memtrace_benchmark_utils import (
    REPORTABLE_INDEX_PATH,
    is_distractor_type,
    resolve_trajectory_ground_truth,
)
from prepare_all_users import infer_dynamic_first_mention


def summarize_index(master: dict) -> dict:
    kp_counts = Counter()
    base_probe_counts = Counter()
    question_row_counts = Counter()
    expected_state_counts = Counter()
    window_counts = []
    trajectory = Counter()
    completeness = {
        "missing_current": [],
        "missing_historical": [],
        "missing_trajectory_required": [],
    }

    for user in master["users"]:
        window_counts.append(len(user.get("windows", [])))
        for kp in user.get("knowledge_points", []):
            kp_counts[kp["type"]] += 1
        for probe in user.get("probes", []):
            base_probe_counts[probe["kp_type"]] += 1
            expected_state_counts[probe.get("expected_state", "unknown")] += 1

            if not probe.get("question_current"):
                completeness["missing_current"].append({
                    "user_index": user["user_index"],
                    "kp_id": probe["kp_id"],
                    "window_id": probe["window_id"],
                    "kp_type": probe["kp_type"],
                })
            else:
                question_row_counts["current"] += 1

            if not probe.get("question_historical"):
                completeness["missing_historical"].append({
                    "user_index": user["user_index"],
                    "kp_id": probe["kp_id"],
                    "window_id": probe["window_id"],
                    "kp_type": probe["kp_type"],
                })
            else:
                question_row_counts["historical"] += 1

            if probe.get("question_trajectory"):
                question_row_counts["trajectory"] += 1
                trajectory["rows_total"] += 1
                raw_gt = probe.get("ground_truth_trajectory")
                if raw_gt:
                    trajectory["dedicated_gt_rows"] += 1
                resolved_gt, source = resolve_trajectory_ground_truth(probe)
                if resolved_gt:
                    trajectory[f"{source}_rows"] += 1
                else:
                    trajectory["unresolved_rows"] += 1
            elif not is_distractor_type(probe["kp_type"]):
                completeness["missing_trajectory_required"].append({
                    "user_index": user["user_index"],
                    "kp_id": probe["kp_id"],
                    "window_id": probe["window_id"],
                    "kp_type": probe["kp_type"],
                })

    return {
        "n_users": master["n_users"],
        "total_knowledge_points": master["total_knowledge_points"],
        "total_base_probes": master["total_probes"],
        "total_question_rows": int(sum(question_row_counts.values())),
        "kp_type_counts": dict(kp_counts),
        "base_probe_counts": dict(base_probe_counts),
        "question_row_counts": dict(question_row_counts),
        "expected_state_counts": dict(expected_state_counts),
        "windows_per_user": {
            "min": min(window_counts),
            "max": max(window_counts),
            "avg": round(sum(window_counts) / len(window_counts), 2),
        },
        "trajectory_gt": dict(trajectory),
        "question_completeness": {
            "missing_current": len(completeness["missing_current"]),
            "missing_historical": len(completeness["missing_historical"]),
            "missing_trajectory_required": len(completeness["missing_trajectory_required"]),
            "examples": {
                "missing_current": completeness["missing_current"][:10],
                "missing_historical": completeness["missing_historical"][:10],
                "missing_trajectory_required": completeness["missing_trajectory_required"][:10],
            },
        },
    }


def audit_dynamic_first_mentions(master: dict, sessions_dir: Path) -> dict:
    mismatches = []
    risky_early_probe_count = 0
    dynamic_total = 0

    for user in master["users"]:
        sessions_path = sessions_dir / user.get("sessions_file", "")
        with open(sessions_path, "r", encoding="utf-8") as f:
            sessions = json.load(f)
        session_user = {"sessions": sessions}

        for kp in user.get("knowledge_points", []):
            if kp.get("type") != "dynamic":
                continue
            dynamic_total += 1
            inferred_session, source, score = infer_dynamic_first_mention(
                user=session_user,
                old_value=kp.get("old_value", ""),
                update_session=kp.get("update_session", 0),
            )
            stored_session = kp.get("first_mention_session", inferred_session)
            if inferred_session == stored_session:
                continue

            affected = []
            if stored_session < inferred_session:
                for probe in user.get("probes", []):
                    if probe.get("kp_id") != kp.get("id"):
                        continue
                    if probe.get("window_end_session", 0) <= inferred_session:
                        affected.append({
                            "window_id": probe.get("window_id"),
                            "window_end_session": probe.get("window_end_session"),
                        })
                risky_early_probe_count += len(affected)

            mismatches.append({
                "user_index": user["user_index"],
                "user_id": user["user_id"],
                "kp_id": kp["id"],
                "stored_first_mention_session": stored_session,
                "inferred_first_mention_session": inferred_session,
                "update_session": kp.get("update_session"),
                "direction": "stored_too_early" if stored_session < inferred_session else "stored_too_late",
                "inference_source": source,
                "inference_score": score,
                "affected_windows": affected,
            })

    mismatches.sort(
        key=lambda item: (
            item["direction"] != "stored_too_early",
            item["user_index"],
            item["kp_id"],
        )
    )
    return {
        "dynamic_total": dynamic_total,
        "mismatch_count": len(mismatches),
        "risky_early_probe_count": risky_early_probe_count,
        "examples": mismatches[:20],
        "all_mismatches": mismatches,
    }


def audit_dynamic_window_coverage(master: dict) -> dict:
    issues = []
    dynamic_total = 0
    missing_pre = 0
    missing_post = 0
    missing_adjacent = 0

    for user in master["users"]:
        probes_by_kp = {}
        for probe in user.get("probes", []):
            probes_by_kp.setdefault(probe["kp_id"], []).append(probe)

        for kp in user.get("knowledge_points", []):
            if kp.get("type") != "dynamic":
                continue
            dynamic_total += 1
            kp_probes = probes_by_kp.get(kp["id"], [])
            pre_windows = [p for p in kp_probes if p.get("expected_state") == "pre_update"]
            post_windows = [p for p in kp_probes if p.get("expected_state") == "post_update"]
            has_adjacent_pre = any(
                p.get("window_end_session", -999) >= kp.get("update_session", 0) - 3
                for p in pre_windows
            )
            has_adjacent_post = any(
                p.get("window_end_session", 999999) <= kp.get("update_session", 0) + 4
                for p in post_windows
            )

            issue_flags = []
            if not pre_windows:
                missing_pre += 1
                issue_flags.append("missing_pre_update_window")
            if not post_windows:
                missing_post += 1
                issue_flags.append("missing_post_update_window")
            if not (has_adjacent_pre and has_adjacent_post):
                missing_adjacent += 1
                issue_flags.append("missing_update_adjacent_pair")

            if issue_flags:
                issues.append({
                    "user_index": user["user_index"],
                    "user_id": user["user_id"],
                    "kp_id": kp["id"],
                    "update_session": kp.get("update_session"),
                    "first_mention_session": kp.get("first_mention_session"),
                    "pre_update_windows": [
                        {"window_id": p["window_id"], "end_session": p["window_end_session"]}
                        for p in pre_windows
                    ],
                    "post_update_windows": [
                        {"window_id": p["window_id"], "end_session": p["window_end_session"]}
                        for p in post_windows
                    ],
                    "flags": issue_flags,
                })

    issues.sort(key=lambda item: (item["user_index"], item["kp_id"]))
    return {
        "dynamic_total": dynamic_total,
        "missing_pre_update_window": missing_pre,
        "missing_post_update_window": missing_post,
        "missing_update_adjacent_pair": missing_adjacent,
        "examples": issues[:20],
        "all_issues": issues,
    }


def derive_readiness(summary: dict, first_mentions: dict, coverage: dict) -> dict:
    blockers = []
    warnings = []
    notes = []

    if summary["question_completeness"]["missing_current"] > 0:
        blockers.append("Some base probes are missing question_current.")
    if summary["question_completeness"]["missing_historical"] > 0:
        blockers.append("Some base probes are missing question_historical.")
    if summary["question_completeness"]["missing_trajectory_required"] > 0:
        blockers.append("Some non-distractor base probes are missing question_trajectory.")
    if summary["trajectory_gt"].get("unresolved_rows", 0) > 0:
        blockers.append("Some trajectory rows still cannot be resolved from dedicated or synthesized GT.")
    if first_mentions["risky_early_probe_count"] > 0:
        warnings.append("Dynamic KP first-mention metadata still creates potentially invalid early-window probes.")
    if coverage["missing_pre_update_window"] > 0:
        notes.append(
            "Some dynamic KPs update in or before their earliest reportable window, "
            "so no pre-update probe window is available for those KPs."
        )
    if coverage["missing_post_update_window"] > 0:
        warnings.append("Some dynamic KPs have no post-update windows.")
    if coverage["missing_update_adjacent_pair"] > 0:
        notes.append(
            "Some dynamic KPs lack a close pre/post window pair around the update; "
            "use them for state retention, not immediate-transition analysis."
        )

    status = "ready" if not blockers and not warnings else "use_with_caution"
    if blockers:
        status = "requires_rework"
    return {"status": status, "blockers": blockers, "warnings": warnings, "notes": notes}


def build_markdown(index_path: Path, summary: dict, first_mentions: dict, coverage: dict, readiness: dict) -> str:
    lines = [
        "# Benchmark Design Validation",
        "",
        f"- Index: `{index_path}`",
        f"- Users audited: {summary['n_users']}",
        f"- Readiness: **{readiness['status']}**",
        "",
        "## Summary",
        f"- Users: {summary['n_users']}",
        f"- Knowledge points: {summary['total_knowledge_points']}",
        f"- Base probes: {summary['total_base_probes']}",
        f"- Question rows: {summary['total_question_rows']}",
        f"- Windows per user: min={summary['windows_per_user']['min']}, max={summary['windows_per_user']['max']}, avg={summary['windows_per_user']['avg']}",
        "",
        "## KP Type Counts",
    ]
    for key, value in summary["kp_type_counts"].items():
        lines.append(f"- `{key}`: {value}")

    lines.extend([
        "",
        "## Question Row Counts",
    ])
    for key, value in summary["question_row_counts"].items():
        lines.append(f"- `{key}`: {value}")

    trajectory = summary["trajectory_gt"]
    lines.extend([
        "",
        "## Trajectory GT Coverage",
        f"- Trajectory rows: {trajectory.get('rows_total', 0)}",
        f"- Dedicated GT rows: {trajectory.get('dedicated_gt_rows', 0)}",
        f"- Synthetic rows: {trajectory.get('synthesized_from_states_rows', 0)}",
        f"- Unresolved rows: {trajectory.get('unresolved_rows', 0)}",
        "",
        "## Dynamic First-Mention Audit",
        f"- Dynamic KPs: {first_mentions['dynamic_total']}",
        f"- Mismatches: {first_mentions['mismatch_count']}",
        f"- Risky early-window probe rows: {first_mentions['risky_early_probe_count']}",
    ])
    if first_mentions["examples"]:
        lines.append("")
        lines.append("Top examples:")
        for item in first_mentions["examples"][:10]:
            lines.append(
                "- "
                f"user_{item['user_index']:02d} {item['kp_id']} | "
                f"stored={item['stored_first_mention_session']} -> "
                f"inferred={item['inferred_first_mention_session']} | "
                f"{item['direction']} | affected_windows="
                f"{[w['window_id'] for w in item['affected_windows']]}"
            )

    lines.extend([
        "",
        "## Dynamic Window Coverage",
        f"- Dynamic KPs: {coverage['dynamic_total']}",
        f"- Missing pre-update windows: {coverage['missing_pre_update_window']}",
        f"- Missing post-update windows: {coverage['missing_post_update_window']}",
        f"- Missing close pre/post pair: {coverage['missing_update_adjacent_pair']}",
    ])
    if coverage["examples"]:
        lines.append("")
        lines.append("Top examples:")
        for item in coverage["examples"][:10]:
            lines.append(
                "- "
                f"user_{item['user_index']:02d} {item['kp_id']} | "
                f"flags={item['flags']} | "
                f"pre={[w['window_id'] for w in item['pre_update_windows']]} | "
                f"post={[w['window_id'] for w in item['post_update_windows']]}"
            )

    if readiness["blockers"]:
        lines.extend(["", "## Blockers"])
        for blocker in readiness["blockers"]:
            lines.append(f"- {blocker}")
    if readiness["warnings"]:
        lines.extend(["", "## Warnings"])
        for warning in readiness["warnings"]:
            lines.append(f"- {warning}")
    if readiness.get("notes"):
        lines.extend(["", "## Notes"])
        for note in readiness["notes"]:
            lines.append(f"- {note}")

    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate MemTrace benchmark design coverage")
    parser.add_argument("--index", type=str, default=str(REPORTABLE_INDEX_PATH))
    parser.add_argument("--sessions-dir", type=str, default="memtrace_data")
    parser.add_argument(
        "--output-json",
        type=str,
        default="analysis_results/benchmark_design_validation.json",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default="analysis_results/benchmark_design_validation.md",
    )
    args = parser.parse_args()

    index_path = Path(args.index)
    sessions_dir = Path(args.sessions_dir)
    output_json = Path(args.output_json)
    output_md = Path(args.output_md)

    with open(index_path, "r", encoding="utf-8") as f:
        master = json.load(f)

    summary = summarize_index(master)
    first_mentions = audit_dynamic_first_mentions(master, sessions_dir)
    coverage = audit_dynamic_window_coverage(master)
    readiness = derive_readiness(summary, first_mentions, coverage)

    report = {
        "index_path": str(index_path),
        "index_version": master.get("version"),
        "summary": summary,
        "dynamic_first_mentions": first_mentions,
        "dynamic_window_coverage": coverage,
        "readiness": readiness,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(output_md, "w", encoding="utf-8") as f:
        f.write(build_markdown(index_path, summary, first_mentions, coverage, readiness))

    print(f"Validation JSON saved to: {output_json}")
    print(f"Validation markdown saved to: {output_md}")
    print(f"Readiness: {readiness['status']}")
    print(
        "Trajectory rows: "
        f"{summary['trajectory_gt'].get('rows_total', 0)} total | "
        f"{summary['trajectory_gt'].get('dedicated_gt_rows', 0)} dedicated | "
        f"{summary['trajectory_gt'].get('synthesized_from_states_rows', 0)} synthetic | "
        f"{summary['trajectory_gt'].get('unresolved_rows', 0)} unresolved"
    )
    print(
        "Dynamic first-mention mismatches: "
        f"{first_mentions['mismatch_count']} "
        f"(risky early rows={first_mentions['risky_early_probe_count']})"
    )
    print(
        "Dynamic coverage notes: "
        f"pre={coverage['missing_pre_update_window']}, "
        f"post={coverage['missing_post_update_window']}, "
        f"adjacent={coverage['missing_update_adjacent_pair']}"
    )


if __name__ == "__main__":
    main()
