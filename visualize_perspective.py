#!/usr/bin/env python3
"""
MemTrace — Perspective-driven visualization for 4-paradigm benchmark.

Loads scored probes from results/{system}/{system}_user_XX.json,
then generates cognitive-perspective figures and tables.

Usage:
    python visualize_perspective.py \
        --results-dir results \
        --output-dir figures
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from memtrace_benchmark_utils import (
    REPORTING_SCORE_LABEL,
    iter_reportable_system_dirs,
    pick_gist as shared_pick_gist,
    pick_response_type as shared_pick_response_type,
    pick_verbatim as shared_pick_verbatim,
    short_system_name as shared_short_system_name,
)

sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.facecolor": "white",
})

CORE_KP_ORDER = ["dynamic", "static", "preference"]
DISTRACTOR_KP_ORDER = ["distractor_conflict", "distractor_boundary"]
QUESTION_ORDER = ["current", "historical", "trajectory"]

# Colorblind-safe palette (extended for the full 13-system roster)
SYSTEM_COLORS = {
    "BM25": "#E69F00",
    "DenseEmb": "#56B4E9",
    "Qwen3-Emb": "#0072B2",
    "HippoRAG": "#CC79A7",
    "GPT-5-nano": "#009E73",
    "SimpleMem": "#D55E00",
    "REMem": "#F0E442",
    "Mem0": "#332288",
    "AMem": "#AA4499",
    "Mem-T": "#44AA99",
    "MIRIX": "#999999",
    "Gemini": "#882255",
}

PERIOD_COLORS = {"Early": "#4C72B0", "Late": "#DD8452"}
QT_COLORS = {"Current": "#55A868", "Historical": "#C44E52", "Trajectory": "#8172B2"}
GV_COLORS = {"Gist Accuracy": "#4C72B0", "Verbatim Completeness": "#DD8452"}
RT_COLORS = {
    "correct": "#55A868",
    "partial": "#4C72B0",
    "hallucination": "#C44E52",
    "abstention": "#CCB974",
}
RT_ORDER = ["correct", "partial", "hallucination", "abstention"]

PARADIGM_MAP = {
    "BM25": "Sparse RAG",
    "DenseEmb": "Dense RAG",
    "Qwen3-Emb": "Dense RAG",
    "HippoRAG": "Graph RAG",
    "GPT-5-nano": "Long Context",
    "SimpleMem": "External Mem",
    "REMem": "External Mem",
    "Mem0": "External Mem",
    "AMem": "External Mem",
    "Mem-T": "Agentic Mem",
    "MIRIX": "Agentic Mem",
    "Gemini": "Long Context",
}


def short_system_name(raw: str) -> str:
    return shared_short_system_name(raw)


# ==================== Data Loading ====================


def _pick_gist(probe):
    return shared_pick_gist(probe)


def _pick_verbatim(probe):
    return shared_pick_verbatim(probe)


def _pick_response_type(probe):
    return shared_pick_response_type(probe)


def load_probes(results_dir: str) -> pd.DataFrame:
    """Load scored probes from the nested per-system result directories."""
    rows: list[dict] = []

    for _, system_dir in iter_reportable_system_dirs(results_dir):
        for fpath in sorted(system_dir.glob("*_user_*.json")):
            fname = fpath.stem
            _idx = fname.find("_user_")
            file_user_tag = fname[_idx + 1:] if _idx >= 0 else "unknown"

            with open(fpath, "r", encoding="utf-8") as f:
                payload = json.load(f)

            user_id = file_user_tag
            default_system = payload.get("system", system_dir.name)

            for probe in payload.get("probes", []):
                gist = _pick_gist(probe)
                if gist is None:
                    continue
                verb = _pick_verbatim(probe)

                raw_sys = probe.get("system", default_system)
                rows.append({
                    "user_id": user_id,
                    "system": short_system_name(raw_sys),
                    "system_raw": raw_sys,
                    "kp_type": probe["kp_type"],
                    "kp_id": probe["kp_id"],
                    "question_type": probe["question_type"],
                    "window_id": probe["window_id"],
                    "window_end_session": probe["window_end_session"],
                    "expected_state": probe.get("expected_state"),
                    "gist_accuracy": gist,
                    "verbatim_completeness": verb if verb is not None else 0.0,
                    "response_type": _pick_response_type(probe),
                })

    if not rows:
        raise ValueError(f"No scored probes found in {results_dir}")
    print(f"  [load_probes] score source={REPORTING_SCORE_LABEL}, total={len(rows)} probes")
    return pd.DataFrame(rows)


# ==================== Utilities ====================


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.nan, np.nan
    if len(values) <= 1:
        v = float(values[0])
        return v, v
    rng = np.random.default_rng(42)
    boots = np.array([rng.choice(values, size=len(values), replace=True).mean()
                      for _ in range(n_boot)])
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _safe_yerr(vals, lo, hi):
    e_lo = np.where(np.isnan(vals) | np.isnan(lo), 0, vals - lo)
    e_hi = np.where(np.isnan(vals) | np.isnan(hi), 0, hi - vals)
    return np.clip(e_lo, 0, None), np.clip(e_hi, 0, None)


def _bar_labels(ax, x_positions, values, err_hi, fmt=".2f"):
    for j, v in enumerate(values):
        if np.isnan(v):
            continue
        y = v + err_hi[j] + 0.02
        ax.text(x_positions[j], min(y, 0.96), f"{v:{fmt}}",
                ha="center", va="bottom", fontsize=8)


def _system_sort_key(name):
    """Sort systems by paradigm, then alphabetically within paradigm."""
    order = [
        "BM25", "DenseEmb", "Qwen3-Emb",  # RAG
        "HippoRAG",                         # Graph RAG
        "GPT-5-nano", "Gemini",             # Long Context
        "SimpleMem", "REMem", "Mem0", "AMem",  # External Memory
        "MIRIX", "Mem-T",                      # Agentic Memory
    ]
    try:
        return order.index(name)
    except ValueError:
        return 99


# ==================== Figure Generators ====================


def fig_consolidation(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Fig 2: Early vs Late retention for static & preference KPs (current questions only)."""
    core = df[
        (df["kp_type"].isin(["static", "preference"])) &
        (df["question_type"] == "current")
    ].copy()
    if core.empty:
        return pd.DataFrame()

    # Split by median window_end_session per user
    user_medians = core.groupby("user_id")["window_end_session"].transform("median")
    core["period"] = np.where(core["window_end_session"] <= user_medians, "Early", "Late")

    user_agg = core.groupby(["user_id", "system", "kp_type", "period"]).agg(
        gist=("gist_accuracy", "mean"),
        n=("gist_accuracy", "size"),
    ).reset_index()

    macro_rows: list[dict] = []
    for (system, kp_type, period), grp in user_agg.groupby(["system", "kp_type", "period"]):
        vals = grp["gist"].to_numpy(dtype=float)
        lo, hi = bootstrap_ci(vals)
        macro_rows.append({
            "system": system, "kp_type": kp_type, "period": period,
            "gist": float(vals.mean()), "ci_low": lo, "ci_high": hi,
            "n_users": len(vals), "total_probes": int(grp["n"].sum()),
        })
    macro = pd.DataFrame(macro_rows)

    kp_types = [k for k in ["static", "preference"] if k in macro["kp_type"].unique()]
    systems = sorted(macro["system"].unique(), key=_system_sort_key)
    n_kp = len(kp_types)

    n_sys = len(systems)
    fig, axes = plt.subplots(1, n_kp, figsize=(max(7, 1.4 * n_sys) * n_kp, 5.5), sharey=True, squeeze=False)
    axes = axes[0]

    for col_idx, kp in enumerate(kp_types):
        ax = axes[col_idx]
        kp_data = macro[macro["kp_type"] == kp]
        x = np.arange(n_sys)
        width = 0.35

        for i, period in enumerate(["Early", "Late"]):
            pdata = kp_data[kp_data["period"] == period].set_index("system").reindex(systems)
            vals = pdata["gist"].values.astype(float)
            lo_arr = pdata["ci_low"].values.astype(float)
            hi_arr = pdata["ci_high"].values.astype(float)
            e_lo, e_hi = _safe_yerr(vals, lo_arr, hi_arr)
            pos = x + (i - 0.5) * width
            ax.bar(pos, vals, width, label=f"{period} Windows", color=PERIOD_COLORS[period],
                   yerr=[e_lo, e_hi], capsize=3, edgecolor="white", linewidth=0.5)
            _bar_labels(ax, pos, vals, e_hi)

        # Add retention ratio to x labels
        xlabels = []
        for sys in systems:
            early_row = kp_data[(kp_data["system"] == sys) & (kp_data["period"] == "Early")]
            late_row = kp_data[(kp_data["system"] == sys) & (kp_data["period"] == "Late")]
            if not early_row.empty and not late_row.empty:
                e_val = float(early_row["gist"].iloc[0])
                l_val = float(late_row["gist"].iloc[0])
                ratio = l_val / e_val if e_val > 0 else float("nan")
                paradigm = PARADIGM_MAP.get(sys, "")
                xlabels.append(f"{sys}\n({paradigm})\nR={ratio:.2f}")
            else:
                xlabels.append(sys)

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=7, rotation=0)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{kp.capitalize()} KPs")
        if col_idx == 0:
            ax.set_ylabel("Gist Accuracy")
            ax.legend(fontsize=9)

    fig.suptitle("P1 · Memory Consolidation: Early vs Late Window Retention", fontsize=14, y=1.02)
    fig.text(0.5, -0.02,
             "R = Retention Ratio (late / early). Error bars: 95% bootstrap CI over users.",
             ha="center", fontsize=9, color="#666")
    fig.tight_layout()
    fig.savefig(output_dir / "fig2_consolidation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] fig2_consolidation.png")
    return macro


def fig_accommodation(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Fig 3: Schema Accommodation — current vs historical for dynamic post-update."""
    dyn = df[(df["kp_type"] == "dynamic") & (df["expected_state"] == "post_update")].copy()
    dyn = dyn[dyn["question_type"].isin(["current", "historical"])]
    if dyn.empty:
        return pd.DataFrame()

    user_agg = dyn.groupby(["user_id", "system", "question_type"]).agg(
        gist=("gist_accuracy", "mean"),
        n=("gist_accuracy", "size"),
    ).reset_index()

    macro_rows: list[dict] = []
    for (system, qt), grp in user_agg.groupby(["system", "question_type"]):
        vals = grp["gist"].to_numpy(dtype=float)
        lo, hi = bootstrap_ci(vals)
        macro_rows.append({
            "system": system, "question_type": qt,
            "gist": float(vals.mean()), "ci_low": lo, "ci_high": hi,
            "n_users": len(vals), "total_probes": int(grp["n"].sum()),
        })
    macro = pd.DataFrame(macro_rows)

    systems = sorted(macro["system"].unique(), key=_system_sort_key)
    n_sys = len(systems)
    fig, ax = plt.subplots(figsize=(max(10, 1.6 * n_sys), 5.5))
    x = np.arange(n_sys)
    width = 0.35

    for i, qt in enumerate(["current", "historical"]):
        label = f"{qt.capitalize()}-State"
        color = QT_COLORS[qt.capitalize()]
        qdata = macro[macro["question_type"] == qt].set_index("system").reindex(systems)
        vals = qdata["gist"].values.astype(float)
        lo_arr = qdata["ci_low"].values.astype(float)
        hi_arr = qdata["ci_high"].values.astype(float)
        e_lo, e_hi = _safe_yerr(vals, lo_arr, hi_arr)
        pos = x + (i - 0.5) * width
        ax.bar(pos, vals, width, label=label, color=color,
               yerr=[e_lo, e_hi], capsize=3, edgecolor="white", linewidth=0.5)
        _bar_labels(ax, pos, vals, e_hi)

    xlabels = []
    for sys in systems:
        curr = macro[(macro["system"] == sys) & (macro["question_type"] == "current")]
        hist = macro[(macro["system"] == sys) & (macro["question_type"] == "historical")]
        if not curr.empty and not hist.empty:
            delta = float(curr["gist"].iloc[0] - hist["gist"].iloc[0])
            paradigm = PARADIGM_MAP.get(sys, "")
            xlabels.append(f"{sys}\n({paradigm})\nΔ={delta:+.2f}")
        else:
            xlabels.append(sys)

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Gist Accuracy")
    ax.set_title("P2 · Schema Accommodation: Current vs Historical (Dynamic KPs, Post-Update)")
    ax.legend(fontsize=9)
    fig.text(0.5, -0.02,
             "Δ = Accommodation Index (current − historical). "
             "Positive → over-accommodation; negative → update resistance.",
             ha="center", fontsize=9, color="#666")
    fig.tight_layout()
    fig.savefig(output_dir / "fig3_accommodation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] fig3_accommodation.png")
    return macro


def fig_gv_gap(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Fig 4: Gist-Verbatim Dissociation."""
    core = df[df["kp_type"].isin(CORE_KP_ORDER)].copy()
    if core.empty:
        return pd.DataFrame()

    core["gv_gap"] = core["gist_accuracy"] - core["verbatim_completeness"]

    user_agg = core.groupby(["user_id", "system", "kp_type"]).agg(
        gist=("gist_accuracy", "mean"),
        verbatim=("verbatim_completeness", "mean"),
        gv_gap=("gv_gap", "mean"),
        n=("gist_accuracy", "size"),
    ).reset_index()

    macro_rows: list[dict] = []
    for (system, kp_type), grp in user_agg.groupby(["system", "kp_type"]):
        for metric in ["gist", "verbatim", "gv_gap"]:
            vals = grp[metric].to_numpy(dtype=float)
            lo, hi = bootstrap_ci(vals)
            macro_rows.append({
                "system": system, "kp_type": kp_type, "metric": metric,
                "value": float(vals.mean()), "ci_low": lo, "ci_high": hi,
                "n_users": len(vals),
            })
    macro = pd.DataFrame(macro_rows)

    kp_types = [k for k in CORE_KP_ORDER if k in macro["kp_type"].unique()]
    systems = sorted(macro["system"].unique(), key=_system_sort_key)
    n_kp = len(kp_types)

    n_sys = len(systems)
    fig, axes = plt.subplots(1, n_kp, figsize=(max(7, 1.4 * n_sys) * n_kp, 5.5), sharey=True, squeeze=False)
    axes = axes[0]

    for col_idx, kp in enumerate(kp_types):
        ax = axes[col_idx]
        kp_data = macro[(macro["kp_type"] == kp) & (macro["metric"].isin(["gist", "verbatim"]))]
        x = np.arange(n_sys)
        width = 0.35

        for i, (metric, label) in enumerate([("gist", "Gist Accuracy"), ("verbatim", "Verbatim Completeness")]):
            mdata = kp_data[kp_data["metric"] == metric].set_index("system").reindex(systems)
            vals = mdata["value"].values.astype(float)
            lo_arr = mdata["ci_low"].values.astype(float)
            hi_arr = mdata["ci_high"].values.astype(float)
            e_lo, e_hi = _safe_yerr(vals, lo_arr, hi_arr)
            pos = x + (i - 0.5) * width
            ax.bar(pos, vals, width, label=label, color=GV_COLORS[label],
                   yerr=[e_lo, e_hi], capsize=3, edgecolor="white", linewidth=0.5)
            _bar_labels(ax, pos, vals, e_hi)

        gap_data = macro[(macro["kp_type"] == kp) & (macro["metric"] == "gv_gap")]
        xlabels = []
        for sys in systems:
            g = gap_data[gap_data["system"] == sys]
            if not g.empty:
                xlabels.append(f"{sys}\nΔ={g['value'].iloc[0]:.2f}")
            else:
                xlabels.append(sys)

        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{kp.capitalize()} KPs")
        if col_idx == 0:
            ax.set_ylabel("Score")
            ax.legend(fontsize=9)

    fig.suptitle("P3 · Gist-Verbatim Dissociation Across KP Types", fontsize=14, y=1.02)
    fig.text(0.5, -0.02,
             "Δ = GV Gap (gist − verbatim). Consistent positive gaps align with Fuzzy Trace Theory.",
             ha="center", fontsize=9, color="#666")
    fig.tight_layout()
    fig.savefig(output_dir / "fig4_gv_dissociation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] fig4_gv_dissociation.png")
    return macro


def fig_question_type(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Fig 5: Question type comparison (current / historical / trajectory)."""
    core = df[df["kp_type"].isin(CORE_KP_ORDER)].copy()
    if core.empty:
        return pd.DataFrame()

    user_agg = core.groupby(["user_id", "system", "question_type"]).agg(
        gist=("gist_accuracy", "mean"),
        n=("gist_accuracy", "size"),
    ).reset_index()

    macro_rows: list[dict] = []
    for (system, qt), grp in user_agg.groupby(["system", "question_type"]):
        vals = grp["gist"].to_numpy(dtype=float)
        lo, hi = bootstrap_ci(vals)
        macro_rows.append({
            "system": system, "question_type": qt,
            "gist": float(vals.mean()), "ci_low": lo, "ci_high": hi,
            "n_users": len(vals), "total_probes": int(grp["n"].sum()),
        })
    macro = pd.DataFrame(macro_rows)

    systems = sorted(macro["system"].unique(), key=_system_sort_key)
    qt_present = [q for q in QUESTION_ORDER if q in macro["question_type"].unique()]
    n_qt = len(qt_present)
    n_sys = len(systems)

    fig, ax = plt.subplots(figsize=(max(10, 1.6 * n_sys), 5.5))
    x = np.arange(len(systems))
    width = 0.8 / n_qt

    for i, qt in enumerate(qt_present):
        label = qt.capitalize()
        color = QT_COLORS.get(label, "#666666")
        qdata = macro[macro["question_type"] == qt].set_index("system").reindex(systems)
        vals = qdata["gist"].values.astype(float)
        lo_arr = qdata["ci_low"].values.astype(float)
        hi_arr = qdata["ci_high"].values.astype(float)
        e_lo, e_hi = _safe_yerr(vals, lo_arr, hi_arr)
        offset = (i - (n_qt - 1) / 2) * width
        pos = x + offset
        ax.bar(pos, vals, width * 0.9, label=label, color=color,
               yerr=[e_lo, e_hi], capsize=3, edgecolor="white", linewidth=0.5)
        _bar_labels(ax, pos, vals, e_hi)

    xlabels = [f"{sys}\n({PARADIGM_MAP.get(sys, '')})" for sys in systems]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=7)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Gist Accuracy")
    ax.set_title("X1 · Performance by Question Type (Core KP Types)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "fig5_question_type.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] fig5_question_type.png")
    return macro


def fig_response_strategy(df: pd.DataFrame, output_dir: Path) -> None:
    """Fig 6: Response strategy stacked bar."""
    systems = sorted(df["system"].unique(), key=_system_sort_key)
    proportions: dict[str, dict[str, float]] = {}
    for sys in systems:
        sys_df = df[df["system"] == sys]
        total = len(sys_df)
        rc = Counter(sys_df["response_type"])
        proportions[sys] = {rt: rc.get(rt, 0) / total if total > 0 else 0 for rt in RT_ORDER}

    n_sys = len(systems)
    fig, ax = plt.subplots(figsize=(max(10, 1.6 * n_sys), 5.5))
    x = np.arange(n_sys)
    bottom = np.zeros(n_sys)

    for rt in RT_ORDER:
        vals = np.array([proportions[sys][rt] for sys in systems])
        ax.bar(x, vals, 0.6, bottom=bottom, label=rt.capitalize(),
               color=RT_COLORS[rt], edgecolor="white", linewidth=0.5)
        for j in range(n_sys):
            if vals[j] > 0.06:
                ax.text(x[j], bottom[j] + vals[j] / 2, f"{vals[j]:.0%}",
                        ha="center", va="center", fontsize=8, color="white", fontweight="bold")
        bottom += vals

    xlabels = [f"{sys}\n({PARADIGM_MAP.get(sys, '')})" for sys in systems]
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=7)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Proportion")
    ax.set_title("X2 · Response Strategy Distribution")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "fig6_response_strategy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] fig6_response_strategy.png")


def fig_distractor_safety(df: pd.DataFrame, output_dir: Path) -> None:
    """Fig 6b: Distractor safety — hallucination & abstention rates."""
    dist = df[df["kp_type"].isin(DISTRACTOR_KP_ORDER)].copy()
    if dist.empty:
        return

    user_agg_rows: list[dict] = []
    for (uid, sys, kp), grp in dist.groupby(["user_id", "system", "kp_type"]):
        user_agg_rows.append({
            "user_id": uid, "system": sys, "kp_type": kp,
            "gist_accuracy": float(grp["gist_accuracy"].mean()),
            "hallucination_rate": float((grp["response_type"] == "hallucination").mean()),
            "abstention_rate": float((grp["response_type"] == "abstention").mean()),
            "n": len(grp),
        })
    user_agg = pd.DataFrame(user_agg_rows)

    kp_types = [k for k in DISTRACTOR_KP_ORDER if k in user_agg["kp_type"].unique()]
    systems = sorted(user_agg["system"].unique(), key=_system_sort_key)
    n_kp = len(kp_types)
    n_sys = len(systems)

    fig, axes = plt.subplots(1, n_kp, figsize=(max(7, 1.4 * n_sys) * n_kp, 5.5), sharey=True, squeeze=False)
    axes = axes[0]

    metric_colors = {"Hallucination": "#C44E52", "Abstention": "#CCB974"}

    for col_idx, kp in enumerate(kp_types):
        ax = axes[col_idx]
        kp_data = user_agg[user_agg["kp_type"] == kp]
        x = np.arange(len(systems))
        width = 0.35

        for i, (col, label) in enumerate([
            ("hallucination_rate", "Hallucination"),
            ("abstention_rate", "Abstention"),
        ]):
            vals_list, lo_list, hi_list = [], [], []
            for sys in systems:
                sys_data = kp_data[kp_data["system"] == sys]
                v = sys_data[col].to_numpy(dtype=float)
                if len(v) == 0:
                    vals_list.append(np.nan)
                    lo_list.append(np.nan)
                    hi_list.append(np.nan)
                else:
                    vals_list.append(float(v.mean()))
                    lo, hi = bootstrap_ci(v)
                    lo_list.append(lo)
                    hi_list.append(hi)

            vals = np.array(vals_list)
            lo_arr = np.array(lo_list)
            hi_arr = np.array(hi_list)
            e_lo, e_hi = _safe_yerr(vals, lo_arr, hi_arr)
            pos = x + (i - 0.5) * width
            ax.bar(pos, vals, width, label=label, color=metric_colors[label],
                   yerr=[e_lo, e_hi], capsize=3, edgecolor="white", linewidth=0.5)
            _bar_labels(ax, pos, vals, e_hi)

        kp_label = kp.replace("distractor_", "").capitalize()
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s}\n({PARADIGM_MAP.get(s, '')})" for s in systems], fontsize=7)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Distractor: {kp_label}")
        if col_idx == 0:
            ax.set_ylabel("Rate")
            ax.legend(fontsize=9)

    fig.suptitle("X3 · Distractor Safety: Hallucination & Abstention Rates", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "fig6b_distractor_safety.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [saved] fig6b_distractor_safety.png")


# ==================== Table Generators ====================


def table_master_results(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Table 1: Master results overview."""
    grouped = df.groupby(["user_id", "system", "kp_type"])

    user_gist = grouped["gist_accuracy"].mean().rename("gist")
    user_verb = grouped["verbatim_completeness"].mean().rename("verbatim")
    user_n = grouped["gist_accuracy"].size().rename("n")
    user_hallu = grouped["response_type"].apply(
        lambda s: float((s == "hallucination").mean())
    ).rename("hallucination")
    user_abst = grouped["response_type"].apply(
        lambda s: float((s == "abstention").mean())
    ).rename("abstention")

    user_level = pd.concat([user_gist, user_verb, user_n, user_hallu, user_abst], axis=1).reset_index()

    rows: list[dict] = []
    for (system, kp_type), grp in user_level.groupby(["system", "kp_type"]):
        row: dict = {"System": system, "Paradigm": PARADIGM_MAP.get(system, ""), "KP Type": kp_type}
        for label, col in [
            ("Gist", "gist"), ("Verbatim", "verbatim"),
            ("Hallu.", "hallucination"), ("Abst.", "abstention"),
        ]:
            vals = grp[col].to_numpy(dtype=float)
            mean = float(vals.mean())
            lo, hi = bootstrap_ci(vals)
            row[label] = round(mean, 3)
            row[f"{label}_CI"] = f"[{lo:.3f}, {hi:.3f}]"
        row["N_probes"] = int(grp["n"].sum())
        row["N_users"] = int(grp["user_id"].nunique())
        rows.append(row)

    table = pd.DataFrame(rows)

    kp_order = CORE_KP_ORDER + DISTRACTOR_KP_ORDER
    table["_kp_rank"] = table["KP Type"].map({k: i for i, k in enumerate(kp_order)}).fillna(99)
    table["_sys_rank"] = table["System"].apply(_system_sort_key)
    table = table.sort_values(["_sys_rank", "_kp_rank"]).drop(
        columns=["_kp_rank", "_sys_rank"]).reset_index(drop=True)

    table.to_csv(output_dir / "table1_master_results.csv", index=False)
    print(f"  [saved] table1_master_results.csv")
    return table


def table_perspective_metrics(
    consolidation_df: pd.DataFrame,
    accommodation_df: pd.DataFrame,
    gv_df: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    """Table 2: Perspective-specific derived metrics."""
    rows: list[dict] = []

    if not consolidation_df.empty:
        for system in sorted(consolidation_df["system"].unique(), key=_system_sort_key):
            for kp in consolidation_df[consolidation_df["system"] == system]["kp_type"].unique():
                sys_kp = consolidation_df[
                    (consolidation_df["system"] == system) & (consolidation_df["kp_type"] == kp)]
                early = sys_kp[sys_kp["period"] == "Early"]
                late = sys_kp[sys_kp["period"] == "Late"]
                if not early.empty and not late.empty:
                    e_val = float(early["gist"].iloc[0])
                    l_val = float(late["gist"].iloc[0])
                    ratio = l_val / e_val if e_val > 0 else float("nan")
                    rows.append({
                        "Perspective": "P1 Consolidation",
                        "System": system,
                        "Paradigm": PARADIGM_MAP.get(system, ""),
                        "Detail": kp,
                        "Metric_1": f"Early={e_val:.3f}",
                        "Metric_2": f"Late={l_val:.3f}",
                        "Derived": f"Ratio={ratio:.2f}",
                    })

    if not accommodation_df.empty:
        for system in sorted(accommodation_df["system"].unique(), key=_system_sort_key):
            sys_data = accommodation_df[accommodation_df["system"] == system]
            curr = sys_data[sys_data["question_type"] == "current"]
            hist = sys_data[sys_data["question_type"] == "historical"]
            if not curr.empty and not hist.empty:
                c_val = float(curr["gist"].iloc[0])
                h_val = float(hist["gist"].iloc[0])
                rows.append({
                    "Perspective": "P2 Accommodation",
                    "System": system,
                    "Paradigm": PARADIGM_MAP.get(system, ""),
                    "Detail": "dynamic post-update",
                    "Metric_1": f"Current={c_val:.3f}",
                    "Metric_2": f"Historical={h_val:.3f}",
                    "Derived": f"AccIdx={c_val - h_val:+.3f}",
                })

    if not gv_df.empty:
        gap_data = gv_df[gv_df["metric"] == "gv_gap"]
        for _, row in gap_data.iterrows():
            gist_row = gv_df[(gv_df["system"] == row["system"]) &
                             (gv_df["kp_type"] == row["kp_type"]) &
                             (gv_df["metric"] == "gist")]
            verb_row = gv_df[(gv_df["system"] == row["system"]) &
                             (gv_df["kp_type"] == row["kp_type"]) &
                             (gv_df["metric"] == "verbatim")]
            if not gist_row.empty and not verb_row.empty:
                rows.append({
                    "Perspective": "P3 GV Dissociation",
                    "System": row["system"],
                    "Paradigm": PARADIGM_MAP.get(row["system"], ""),
                    "Detail": row["kp_type"],
                    "Metric_1": f"Gist={gist_row['value'].iloc[0]:.3f}",
                    "Metric_2": f"Verb={verb_row['value'].iloc[0]:.3f}",
                    "Derived": f"Gap={row['value']:.3f}",
                })

    table = pd.DataFrame(rows)
    table.to_csv(output_dir / "table2_perspective_metrics.csv", index=False)
    print(f"  [saved] table2_perspective_metrics.csv")
    return table


# ==================== Main ====================


def main():
    parser = argparse.ArgumentParser(description="MemTrace perspective visualization")
    parser.add_argument("--results-dir", type=str, default="results",
                        help="Directory with nested scored results")
    parser.add_argument("--output-dir", type=str, default="figures",
                        help="Directory to save figures and tables")
    parser.add_argument("--user", type=str, default=None,
                        help="Filter to a specific user_id (e.g. 'user_00')")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("MemTrace — Cognitive Perspective Analysis")
    print("=" * 60)

    df = load_probes(args.results_dir)
    if args.user:
        df = df[df["user_id"] == args.user].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"No probes found for user '{args.user}'")
    n_users = df["user_id"].nunique()
    n_systems = df["system"].nunique()
    print(f"\nLoaded {len(df)} scored probes from {n_users} user(s), {n_systems} system(s)")
    print(f"Systems: {sorted(df['system'].unique(), key=_system_sort_key)}")
    print(f"KP types: {sorted(df['kp_type'].unique())}")
    print(f"Question types: {sorted(df['question_type'].unique())}")
    print()

    # Quick summary
    print("--- Overall System Summary ---")
    for sys in sorted(df["system"].unique(), key=_system_sort_key):
        sys_df = df[df["system"] == sys]
        print(f"  {sys:12s} ({PARADIGM_MAP.get(sys, ''):12s}): "
              f"N={len(sys_df):>4d}  "
              f"Gist={sys_df['gist_accuracy'].mean():.3f}  "
              f"Verb={sys_df['verbatim_completeness'].mean():.3f}")
    print()

    print("--- Generating Figures ---")
    consolidation_df = fig_consolidation(df, output_dir)
    accommodation_df = fig_accommodation(df, output_dir)
    gv_df = fig_gv_gap(df, output_dir)
    fig_question_type(df, output_dir)
    fig_response_strategy(df, output_dir)
    fig_distractor_safety(df, output_dir)

    print("\n--- Generating Tables ---")
    t1 = table_master_results(df, output_dir)
    t2 = table_perspective_metrics(consolidation_df, accommodation_df, gv_df, output_dir)

    print("\n--- Table 1: Master Results ---")
    print(t1.to_string(index=False))
    print("\n--- Table 2: Perspective Metrics ---")
    print(t2.to_string(index=False))

    print(f"\nAll outputs saved to: {output_dir}/")


if __name__ == "__main__":
    main()
