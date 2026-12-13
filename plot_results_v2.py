"""Figures for the v2 benchmark (new; plot_results.py is untouched).

Run after evaluate_v2.py:  python plot_results_v2.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

OUT = Path("results") / "v2"
COLORS = {"correct": "#1b9e77", "hallucination": "#d95f02", "missed": "#7570b3"}


def _load(name: str) -> list[dict]:
    with open(OUT / name, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    rows = _load("halumem_detailed_v2.csv")
    sweep = _load("sweep_v2.csv")
    config = json.load(open(OUT / "run_config_v2.json", encoding="utf-8"))
    plt.rcParams.update({"font.size": 11, "figure.dpi": 200})

    test = [r for r in rows if r["split"] == "test"] or rows
    scope = "held-out test split" if any(r["split"] == "test" for r in rows) else "all questions"

    # Fig 4: outcome breakdown, raw vs gated
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for pos, (label, key) in enumerate((("Raw Mem0", "raw_outcome"), ("TrustMem gate", "gated_outcome"))):
        bottom = 0.0
        for outcome in ("correct", "missed", "hallucination"):
            share = 100.0 * sum(r[key] == outcome for r in test) / len(test)
            ax.bar(pos, share, bottom=bottom, color=COLORS[outcome], width=0.5,
                   label=outcome if pos == 0 else None)
            if share >= 4:
                ax.text(pos, bottom + share / 2, f"{share:.0f}%", ha="center", va="center", color="white", fontweight="bold")
            bottom += share
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Raw Mem0", "TrustMem gate"])
    ax.set_ylabel("Share of questions (%)")
    ax.set_title(f"Outcome breakdown ({scope}, n={len(test)})")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(OUT / "fig4_outcome_breakdown.png")
    plt.close()

    # Fig 5: risk-coverage curves for every signal
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    by_signal = defaultdict(list)
    for r in sweep:
        by_signal[r["signal"]].append((float(r["coverage"]), float(r["hallucination_rate"])))
    for signal, pts in by_signal.items():
        pts.sort()
        ax.plot([p[0] for p in pts], [100 * p[1] for p in pts], marker="o", ms=3, label=signal)
    ax.set_xlabel("Coverage (fraction answered)")
    ax.set_ylabel("Hallucination rate (%)")
    ax.set_title("Risk-coverage: lower-left is better")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig5_risk_coverage.png")
    plt.close()

    # Fig 6: ROC of each signal for detecting hallucination
    answered = [r for r in rows if r["raw_abstained"] in ("False", "0")]
    labels = [int(r["raw_outcome"] == "hallucination") for r in answered]
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    if len(set(labels)) == 2:
        for signal in ("top_weight", "top_influence", "support", "legacy_top_p"):
            fpr, tpr, _ = roc_curve(labels, [-float(r[signal]) for r in answered])
            ax.plot(fpr, tpr, label=signal)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"Detecting hallucinations (n={len(answered)})")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig6_roc_signals.png")
    plt.close()

    # Fig 7: hallucination rate by question type
    types = sorted({r["question_type"] for r in test})
    raw_rate = [100 * np.mean([r["raw_outcome"] == "hallucination" for r in test if r["question_type"] == t]) for t in types]
    gated_rate = [100 * np.mean([r["gated_outcome"] == "hallucination" for r in test if r["question_type"] == t]) for t in types]
    x = np.arange(len(types))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - 0.2, raw_rate, 0.4, label="Raw Mem0", color="#d95f02")
    ax.bar(x + 0.2, gated_rate, 0.4, label=f"TrustMem ({config['signal']})", color="#1b9e77")
    ax.set_xticks(x)
    ax.set_xticklabels([t.replace(" & ", "\n& ").replace(" ", "\n", 1) for t in types], fontsize=9)
    ax.set_ylabel("Hallucination rate (%)")
    ax.set_title("By question type")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUT / "fig7_by_question_type.png")
    plt.close()
    print(f"Saved 4 figures to {OUT}/")


if __name__ == "__main__":
    main()