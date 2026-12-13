"""Fair gate comparison at EQUAL coverage (needs no LLM, no tokens, no API key).

Question: if TrustMem is only allowed to answer as many questions as Raw does,
does it hallucinate less / get more right?  For each trust signal we keep the
answers the signal ranks most trustworthy (same number of answers as Raw) and
abstain on the rest. Nothing is tuned on the data: the only input is Raw's own
coverage, so every question can be used (no dev/test split needed).

Run after evaluate_v3.py:   python matched_coverage.py            (all questions)
                            python matched_coverage.py --split test
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

SIGNALS = ("rerank_top", "top_weight", "grounding", "grounded_rerank")
CSV_PATH = Path("results") / "v3" / "detailed_v3.csv"


def _abstained(answerable: bool, outcome: str) -> bool:
    return (answerable and outcome == "missed") or ((not answerable) and outcome == "correct")


def _stats(outcomes: list[str]) -> tuple[float, float, float]:
    n = len(outcomes)
    return outcomes.count("hallucination") / n, outcomes.count("correct") / n, outcomes.count("missed") / n


def paired(a: list[float], b: list[float], n_boot: int = 4000, seed: int = 0):
    diff = np.asarray(b, float) - np.asarray(a, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, size=(n_boot, diff.size), replace=True).mean(axis=1)
    return diff.mean(), np.quantile(means, 0.025), np.quantile(means, 0.975)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("all", "test"), default="all")
    parser.add_argument("--csv", default=str(CSV_PATH))
    args = parser.parse_args()

    rows = list(csv.DictReader(open(args.csv, encoding="utf-8")))
    if args.split == "test":
        rows = [r for r in rows if r["split"] == "test"]
    n = len(rows)
    if n == 0:
        raise SystemExit(f"No rows to analyse in {args.csv} (split={args.split}).")
    answerable = [r["answerable"] == "True" for r in rows]
    raw = [r["raw_outcome"] for r in rows]
    imp = [r["imp_outcome"] for r in rows]
    raw_ans = [not _abstained(a, o) for a, o in zip(answerable, raw)]
    imp_ans = [not _abstained(a, o) for a, o in zip(answerable, imp)]
    m = sum(raw_ans)  # Raw's number of answered questions
    n_imp = sum(imp_ans)
    print(f"{n} questions | Raw answers {m} ({m / n:.1%}) | Retrieval-only answers {n_imp} ({n_imp / n:.1%})\n")

    rh, ra, rm = _stats(raw)
    print(f"{'system':<26}{'halluc':>8}{'accuracy':>10}{'missed':>8}   vs Raw (paired 95% CI)")
    print(f"{'Raw':<26}{rh:>8.3f}{ra:>10.3f}{rm:>8.3f}")
    ih, ia, im = _stats(imp)
    print(f"{'Retrieval only (no gate)':<26}{ih:>8.3f}{ia:>10.3f}{im:>8.3f}")

    keep_n = min(m, n_imp)
    answered_idx = [i for i in range(n) if imp_ans[i]]
    random_h = (imp.count("hallucination") / n) * (keep_n / max(1, n_imp))
    print(f"{'random gate (reference)':<26}{random_h:>8.3f}   <- expected if answers are dropped at random")
    for signal in SIGNALS:
        values = [float(r[signal]) for r in rows]
        keep = set(sorted(answered_idx, key=lambda i: -values[i])[:keep_n])
        out = [imp[i] if i in keep or not imp_ans[i] else ("missed" if answerable[i] else "correct")
               for i in range(n)]
        h, a, miss = _stats(out)
        dh = paired([float(o == "hallucination") for o in raw], [float(o == "hallucination") for o in out])
        da = paired([float(o == "correct") for o in raw], [float(o == "correct") for o in out])
        print(f"{'gate: ' + signal:<26}{h:>8.3f}{a:>10.3f}{miss:>8.3f}   "
              f"halluc {dh[0]:+.3f} [{dh[1]:+.3f},{dh[2]:+.3f}]  acc {da[0]:+.3f} [{da[1]:+.3f},{da[2]:+.3f}]")
    print("\nA gate is useful only if it beats the random-gate line AND Raw at the same coverage.")


if __name__ == "__main__":
    main()