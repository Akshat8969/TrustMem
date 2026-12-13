"""Pure-Python/numpy evaluation logic for TrustMem (no LLM or dataset needed).

Why this exists: the original evaluate.py scores TrustMem with
    tm_hall = 0 if top_score < threshold else raw_hall
i.e. every gated answer is automatically counted as correct, even if the
question was answerable. That makes the TrustMem hallucination rate trivially
low. Here a gated answer is an ABSTENTION and is judged honestly:

    unanswerable question + abstain -> correct
    answerable question   + abstain -> missed   (the price of gating)
    answered wrongly                -> hallucination
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Any, Sequence

import numpy as np

SIGNALS = ("top_weight", "top_influence", "support", "legacy_top_p")
NEG_INF = float("-inf")

ABSTAIN_PHRASES = (
    "do not have", "don't have", "not mentioned", "no information",
    "cannot answer", "not enough", "unknown", "not specified", "not provided",
)
UNANSWERABLE_TRUTH_PHRASES = (
    "not mentioned", "unknown", "no information", "not provided", "not specified",
)


def is_abstention(text: str) -> bool:
    """True if the text declines to answer. Empty text is a failure, not an abstention."""
    low = (text or "").strip().lower()
    return bool(low) and any(p in low for p in ABSTAIN_PHRASES)


def is_unanswerable(truth: str, question_type: str) -> bool:
    """HaluMem 'Memory Boundary' questions have no answer in memory.

    'Memory Conflict' questions contain a false premise but DO have a definite
    answer ("No, Martin is a director"), so abstaining is not the right reply.
    """
    if "boundary" in question_type.lower():
        return True
    return any(p in truth.lower() for p in UNANSWERABLE_TRUTH_PHRASES)


def judge_outcome(abstained: bool, answerable: bool, matches_truth: bool) -> str:
    if not answerable:
        return "correct" if abstained else "hallucination"
    if abstained:
        return "missed"
    return "correct" if matches_truth else "hallucination"


# ----------------------------------------------------------------- gating
def gate_row(row: dict[str, Any], signal: str, tau: float) -> tuple[str, bool]:
    """Apply the provenance gate to one row. Returns (outcome, abstained)."""
    if row["raw_abstained"] or row[signal] < tau:
        return ("missed" if row["answerable"] else "correct"), True
    return row["raw_outcome"], False


def apply_gate(rows: Sequence[dict[str, Any]], signal: str, tau: float) -> tuple[list[str], list[bool]]:
    pairs = [gate_row(r, signal, tau) for r in rows]
    return [p[0] for p in pairs], [p[1] for p in pairs]


def summarize(outcomes: Sequence[str], abstained: Sequence[bool]) -> dict[str, float]:
    n = len(outcomes)
    if n == 0:
        return {"n": 0, "accuracy": float("nan"), "hallucination_rate": float("nan"),
                "missed_rate": float("nan"), "coverage": float("nan"), "selective_accuracy": float("nan")}
    answered = [o for o, a in zip(outcomes, abstained) if not a]
    return {
        "n": n,
        "accuracy": outcomes.count("correct") / n,
        "hallucination_rate": outcomes.count("hallucination") / n,
        "missed_rate": outcomes.count("missed") / n,
        "coverage": len(answered) / n,
        "selective_accuracy": (answered.count("correct") / len(answered)) if answered else float("nan"),
    }


def candidate_taus(values: Sequence[float], points: int = 41) -> list[float]:
    vals = np.asarray([v for v in values if math.isfinite(v)], dtype=float)
    if vals.size == 0:
        return [NEG_INF]
    quantiles = np.quantile(vals, np.linspace(0.0, 1.0, points))
    return [NEG_INF] + sorted(set(float(q) for q in quantiles))


def sweep(rows: Sequence[dict[str, Any]], signal: str) -> list[dict[str, float]]:
    """Risk-coverage sweep: one summary per threshold."""
    out = []
    for tau in candidate_taus([r[signal] for r in rows]):
        outcomes, abstained = apply_gate(rows, signal, tau)
        out.append({"signal": signal, "tau": tau, **summarize(outcomes, abstained)})
    return out


def calibrate(dev_rows: Sequence[dict[str, Any]], signals: Sequence[str] = SIGNALS) -> tuple[str, float, dict[str, float]]:
    """Pick (signal, tau) on DEV data only. Gating off (tau=-inf) is a valid choice."""
    outcomes, abstained = apply_gate(dev_rows, signals[0], NEG_INF)
    best = ("none", NEG_INF, summarize(outcomes, abstained))
    best_key = (best[2]["accuracy"], -best[2]["hallucination_rate"], best[2]["coverage"])
    for signal in signals:
        for tau in candidate_taus([r[signal] for r in dev_rows]):
            if tau == NEG_INF:
                continue
            outcomes, abstained = apply_gate(dev_rows, signal, tau)
            s = summarize(outcomes, abstained)
            key = (s["accuracy"], -s["hallucination_rate"], s["coverage"])
            if key > best_key:  # strict: prefer "no gate" on ties
                best, best_key = (signal, tau, s), key
    return best


# ---------------------------------------------------------------- statistics
def auroc(rows: Sequence[dict[str, Any]], signal: str) -> float | None:
    """How well does a 'support' signal separate hallucinated from correct answers?

    Only rows the raw model actually answered can hallucinate. 0.5 = chance,
    1.0 = perfect, <0.5 = signal points the wrong way.
    """
    from sklearn.metrics import roc_auc_score

    answered = [r for r in rows if not r["raw_abstained"]]
    labels = [1 if r["raw_outcome"] == "hallucination" else 0 for r in answered]
    if len(set(labels)) < 2:
        return None
    return float(roc_auc_score(labels, [-r[signal] for r in answered]))


def bootstrap_ci(flags: Sequence[float], n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    arr = np.asarray(flags, dtype=float)
    if arr.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(n_boot, arr.size), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def split_dev_test(rows: Sequence[dict[str, Any]], dev_frac: float = 0.5, seed: int = 0):
    """Split by user (no leakage across a user's memories). Falls back to alternating rows."""
    users = sorted({r["user_id"] for r in rows})
    if len(users) >= 2:
        rng = random.Random(seed)
        rng.shuffle(users)
        n_dev = min(max(1, round(len(users) * dev_frac)), len(users) - 1)
        dev_users = set(users[:n_dev])
        dev = [r for r in rows if r["user_id"] in dev_users]
        test = [r for r in rows if r["user_id"] not in dev_users]
    else:
        dev = [r for i, r in enumerate(rows) if i % 2 == 0]
        test = [r for i, r in enumerate(rows) if i % 2 == 1]
    return dev, test


def select_balanced(qa: Sequence[dict[str, str]], per_user: int) -> list[dict[str, str]]:
    """Round-robin across question types so one type cannot dominate a user's sample."""
    buckets: dict[str, list[dict[str, str]]] = defaultdict(list)
    for item in qa:
        buckets[item.get("question_type", "general")].append(item)
    picked: list[dict[str, str]] = []
    while len(picked) < per_user and any(buckets.values()):
        for key in sorted(buckets):
            if buckets[key] and len(picked) < per_user:
                picked.append(buckets[key].pop(0))
    return picked


def recall_at_k(ranked_ids: Sequence[set[str]], evidence: set[str], k: int) -> tuple[int, float]:
    """(any-evidence hit, fraction of evidence turns found) within the top-k results."""
    found: set[str] = set()
    for ids in ranked_ids[:k]:
        found |= ids & evidence
    return int(bool(found)), (len(found) / len(evidence) if evidence else 0.0)


def reciprocal_rank(ranked_ids: Sequence[set[str]], evidence: set[str]) -> float:
    for position, ids in enumerate(ranked_ids, start=1):
        if ids & evidence:
            return 1.0 / position
    return 0.0