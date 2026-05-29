#!/usr/bin/env python3
"""
Retention curves — relative-time (sessions since first mention).

Generates two styles:
  - Exponential fit: gist = a * exp(-b * age) + c  (fig11-13)
  - Wider-bin means with CI                         (fig15-17)

Both include W1 data naturally. No W1 exclusion needed.

Usage:
    python plot_retention_curves.py \
        --results-dir results \
        --index memtrace_data/memtrace_index.json \
        --output-dir figures/curves
"""

from __future__ import annotations

import argparse
import json
import glob
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.optimize import curve_fit

from memtrace_benchmark_utils import (
    PARADIGM_MAP,
    REPORTABLE_INDEX_PATH,
    REPORTABLE_SYSTEMS,
    REPORTING_SCORE_LABEL,
    SYSTEM_DISPLAY,
    iter_reportable_system_dirs,
    pick_gist as shared_pick_gist,
    pick_verbatim as shared_pick_verbatim,
)

sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "font.size": 11,
    "axes.titlesize": 13, "axes.labelsize": 11, "figure.facecolor": "white",
})

SYSTEMS = REPORTABLE_SYSTEMS
NAMES = {system: SYSTEM_DISPLAY[system] for system in SYSTEMS}
PARADIGM = {system: PARADIGM_MAP.get(SYSTEM_DISPLAY[system], "") for system in SYSTEMS}
SYSTEM_COLORS = {
    "BM25": "#E69F00", "DenseEmb": "#56B4E9", "Qwen3-Emb": "#0072B2",
    "HippoRAG": "#CC79A7", "GPT-5-nano": "#009E73", "Gemini": "#882255",
    "Qwen-3.5": "#117733",
    "SimpleMem": "#D55E00", "REMem": "#F0E442", "Mem0": "#332288",
    "AMem": "#AA4499", "Mem-T": "#44AA99", "MIRIX": "#999999",
}
PARADIGM_COLORS = {
    "Sparse RAG": "#E69F00", "Dense RAG": "#56B4E9", "Graph RAG": "#CC79A7",
    "Long Context": "#009E73", "External Mem": "#D55E00", "Agentic Mem": "#999999",
}
PARADIGM_MARKERS = {
    "Sparse RAG": "o", "Dense RAG": "s", "Graph RAG": "D",
    "Long Context": "^", "External Mem": "X", "Agentic Mem": "h",
}
MARKERS = {
    "BM25": "o", "DenseEmb": "s", "Qwen3-Emb": "p", "HippoRAG": "D",
    "GPT-5-nano": "^", "Gemini": "v", "Qwen-3.5": "<",
    "SimpleMem": "X", "REMem": "*", "Mem0": "P", "MIRIX": "h",
}
PARA_ORDER = [
    "Sparse RAG", "Dense RAG", "Graph RAG",
    "Long Context", "External Mem", "Agentic Mem",
]

# Wider age bins (0-5 merged to avoid early composition shift)
AGE_BINS = [(0, 5), (6, 12), (13, 20), (21, 30), (31, 40), (41, 50), (51, 65)]
AGE_LABELS = ["0\u20135", "6\u201312", "13\u201320", "21\u201330", "31\u201340", "41\u201350", "51\u201365"]
AGE_CENTERS = [2.5, 9, 16.5, 25.5, 35.5, 45.5, 58]


def exp_decay(x, a, b, c):
    return a * np.exp(-b * x) + c


# ── Data loading ─────────────────────────────────────────────────────────────


def _read_gist(probe):
    return shared_pick_gist(probe)


def _read_verbatim(probe):
    return shared_pick_verbatim(probe)


def load_all(results_dir: str, index_path: str):
    index = json.load(open(index_path))
    user_kps_map = {}
    for uid_idx, user in enumerate(index["users"]):
        uid_str = f"{uid_idx:02d}"
        user_kps_map[uid_str] = {kp["id"]: kp for kp in user["knowledge_points"]}

    data: dict[str, list[dict]] = {}
    for sys, system_dir in iter_reportable_system_dirs(results_dir):
        probes: list[dict] = []
        for f in sorted(glob.glob(f"{system_dir}/{sys}_user_*.json")):
            d = json.load(open(f))
            uid = f.split("_user_")[1].replace(".json", "")
            for p in d.get("probes", []):
                gist = _read_gist(p)
                if gist is None:
                    continue
                # Ensure downstream code reads canonical field names.
                p["gist_accuracy"] = gist
                verb = _read_verbatim(p)
                if verb is not None:
                    p["verbatim_completeness"] = verb
                p["_uid"] = uid
                probes.append(p)
        data[sys] = probes
    print(f"  [load_all] score source={REPORTING_SCORE_LABEL}")
    return data, user_kps_map


def get_age_data(data, user_kps_map, sys_name, kp_types, qt, state=None):
    ages, gists = [], []
    for p in data[sys_name]:
        if p["kp_type"] not in kp_types:
            continue
        if p["question_type"] != qt:
            continue
        if state and p.get("expected_state") != state:
            continue
        uid = p["_uid"]
        kp = user_kps_map.get(uid, {}).get(p["kp_id"])
        if not kp:
            continue
        age = p["window_end_session"] - kp["first_mention_session"]
        if age >= 0:
            ages.append(age)
            gists.append(p["gist_accuracy"])
    return np.array(ages), np.array(gists)


# ── Plotting ─────────────────────────────────────────────────────────────────


def _plot_expfit(ax, groups, data, user_kps_map, kp_types, qt, state,
                 color_map, marker_map, show_legend=True):
    x_smooth = np.linspace(0, 63, 200)
    for label, sys_list in groups.items():
        all_ages, all_gists = [], []
        for sys in sys_list:
            a, g = get_age_data(data, user_kps_map, sys, kp_types, qt, state)
            all_ages.extend(a)
            all_gists.extend(g)
        all_ages = np.array(all_ages, dtype=float)
        all_gists = np.array(all_gists, dtype=float)
        if len(all_ages) < 50:
            continue
        c = color_map.get(label, "#666")
        mk = marker_map.get(label, "o")
        try:
            popt, _ = curve_fit(exp_decay, all_ages, all_gists,
                                p0=[0.3, 0.05, 0.3], maxfev=10000,
                                bounds=([0, 0, 0], [1, 1, 1]))
            half_life = np.log(2) / popt[1] if popt[1] > 0 else float("inf")
            ax.plot(x_smooth, exp_decay(x_smooth, *popt), color=c, linewidth=2.5,
                    label=f"{label} (t\u00bd={half_life:.0f}s)" if show_legend else None,
                    zorder=5)
        except Exception:
            pass
        for a0 in range(0, 65, 10):
            mask = (all_ages >= a0) & (all_ages < a0 + 10)
            if mask.sum() > 10:
                ax.scatter(a0 + 5, all_gists[mask].mean(), color=c, marker=mk,
                           s=40, zorder=6, edgecolors="white", linewidth=0.5)
    ax.set_xlim(-1, 65)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlabel("Sessions Since First Mention")
    if show_legend:
        ax.legend(fontsize=8, loc="upper right")


def _plot_binned(ax, groups, data, user_kps_map, kp_types, qt, state,
                 color_map, marker_map, show_legend=True):
    for label, sys_list in groups.items():
        all_ages, all_gists = [], []
        for sys in sys_list:
            a, g = get_age_data(data, user_kps_map, sys, kp_types, qt, state)
            all_ages.extend(a)
            all_gists.extend(g)
        all_ages = np.array(all_ages)
        all_gists = np.array(all_gists)
        if len(all_ages) < 20:
            continue
        xs, ys, yerrs = [], [], []
        for i, (lo, hi) in enumerate(AGE_BINS):
            mask = (all_ages >= lo) & (all_ages <= hi)
            if mask.sum() >= 10:
                vals = all_gists[mask]
                xs.append(AGE_CENTERS[i])
                ys.append(vals.mean())
                yerrs.append(1.96 * vals.std() / np.sqrt(len(vals)))
        if not xs:
            continue
        xs, ys, yerrs = np.array(xs), np.array(ys), np.array(yerrs)
        c = color_map.get(label, "#666")
        mk = marker_map.get(label, "o")
        ax.plot(xs, ys, color=c, marker=mk, markersize=6, linewidth=2.5,
                label=label if show_legend else None, zorder=5)
        ax.fill_between(xs, ys - yerrs, ys + yerrs, color=c, alpha=0.12)
    ax.set_xticks(AGE_CENTERS)
    ax.set_xticklabels(AGE_LABELS, fontsize=9)
    ax.set_xlabel("Sessions Since First Mention")
    ax.set_ylim(-0.02, 1.05)
    if show_legend:
        ax.legend(fontsize=8, loc="upper right")


# ── Figure generators ────────────────────────────────────────────────────────


KP_CONFIGS = [
    ("Static \u00d7 Current", ["static"], "current", None),
    ("Preference \u00d7 Current", ["preference"], "current", None),
    ("Dynamic (Post-Update) \u00d7 Current", ["dynamic"], "current", "post_update"),
]


def gen_expfit_system(data, ukm, out):
    groups = {NAMES[s]: [s] for s in SYSTEMS}
    fig, ax = plt.subplots(figsize=(12, 7))
    _plot_expfit(ax, groups, data, ukm, ["static", "preference"], "current", None,
                 SYSTEM_COLORS, MARKERS)
    ax.set_ylabel("Gist Accuracy")
    ax.set_title("Retention Curve (Exp Fit) \u2014 All Systems\n"
                 "(Static + Preference \u00d7 Current)", fontsize=13, fontweight="bold")
    ax.set_ylim(-0.02, 0.85)
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig11_expfit_system.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  [saved] fig11_expfit_system.png")


def gen_expfit_paradigm(data, ukm, out):
    groups = {p: [s for s in SYSTEMS if PARADIGM[s] == p] for p in PARA_ORDER}
    fig, ax = plt.subplots(figsize=(10, 6))
    _plot_expfit(ax, groups, data, ukm, ["static", "preference"], "current", None,
                 PARADIGM_COLORS, PARADIGM_MARKERS)
    ax.set_ylabel("Gist Accuracy")
    ax.set_title("Retention Curve (Exponential Fit) \u2014 Paradigm Average\n"
                 r"$gist = a \cdot e^{-b \cdot age} + c$"
                 "   (Static + Preference \u00d7 Current)",
                 fontsize=13, fontweight="bold")
    ax.set_ylim(-0.02, 0.85)
    ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "fig12_expfit_paradigm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  [saved] fig12_expfit_paradigm.png")


def gen_expfit_by_kp(data, ukm, out):
    groups = {p: [s for s in SYSTEMS if PARADIGM[s] == p] for p in PARA_ORDER}
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), sharey=True, squeeze=False)
    axes = axes[0]
    for i, (title, kp_types, qt, state) in enumerate(KP_CONFIGS):
        ax = axes[i]
        _plot_expfit(ax, groups, data, ukm, kp_types, qt, state,
                     PARADIGM_COLORS, PARADIGM_MARKERS, show_legend=(i == 0))
        ax.set_title(title, fontsize=11, fontweight="bold")
        if i == 0:
            ax.set_ylabel("Gist Accuracy")
    fig.suptitle("Retention Curves (Exp Fit) by KP Type \u2014 Paradigm Average",
                 fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(out / "fig13_expfit_by_kp_paradigm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  [saved] fig13_expfit_by_kp_paradigm.png")


def gen_binned_paradigm(data, ukm, out):
    groups = {p: [s for s in SYSTEMS if PARADIGM[s] == p] for p in PARA_ORDER}
    fig, ax = plt.subplots(figsize=(10, 6))
    _plot_binned(ax, groups, data, ukm, ["static", "preference"], "current", None,
                 PARADIGM_COLORS, PARADIGM_MARKERS)
    ax.set_ylabel("Gist Accuracy")
    ax.set_title("Retention Curve \u2014 Paradigm Average\n"
                 "(Static + Preference \u00d7 Current, Wider Bins)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "fig15_binned_paradigm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  [saved] fig15_binned_paradigm.png")


def gen_binned_system(data, ukm, out):
    groups = {NAMES[s]: [s] for s in SYSTEMS}
    fig, ax = plt.subplots(figsize=(12, 7))
    _plot_binned(ax, groups, data, ukm, ["static", "preference"], "current", None,
                 SYSTEM_COLORS, MARKERS)
    ax.set_ylabel("Gist Accuracy")
    ax.set_title("Retention Curve \u2014 All Systems\n"
                 "(Static + Preference \u00d7 Current, Wider Bins)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=7, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(out / "fig16_binned_system.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  [saved] fig16_binned_system.png")


def gen_binned_by_kp(data, ukm, out):
    groups = {p: [s for s in SYSTEMS if PARADIGM[s] == p] for p in PARA_ORDER}
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), sharey=True, squeeze=False)
    axes = axes[0]
    for i, (title, kp_types, qt, state) in enumerate(KP_CONFIGS):
        ax = axes[i]
        _plot_binned(ax, groups, data, ukm, kp_types, qt, state,
                     PARADIGM_COLORS, PARADIGM_MARKERS, show_legend=(i == 0))
        ax.set_title(title, fontsize=11, fontweight="bold")
        if i == 0:
            ax.set_ylabel("Gist Accuracy")
    fig.suptitle("Retention Curves by KP Type \u2014 Paradigm Average (Wider Bins)",
                 fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(out / "fig17_binned_by_kp_paradigm.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  [saved] fig17_binned_by_kp_paradigm.png")


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(description="MemTrace retention curves")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--index", default=str(REPORTABLE_INDEX_PATH))
    parser.add_argument("--output-dir", default="figures/curves")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    data, ukm = load_all(args.results_dir, args.index)
    total = sum(len(v) for v in data.values())
    scored_systems = [s for s in SYSTEMS if data[s]]
    print(f"Loaded {total} scored probes from {len(scored_systems)} systems")
    print(f"Systems: {[NAMES[s] for s in scored_systems]}\n")

    print("--- Exponential Fit Curves ---")
    gen_expfit_system(data, ukm, out)
    gen_expfit_paradigm(data, ukm, out)
    gen_expfit_by_kp(data, ukm, out)

    print("\n--- Wider-Bin Curves ---")
    gen_binned_paradigm(data, ukm, out)
    gen_binned_system(data, ukm, out)
    gen_binned_by_kp(data, ukm, out)

    print(f"\nAll saved to {out}/")


if __name__ == "__main__":
    main()
