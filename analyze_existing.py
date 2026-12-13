"""Offline audit of the ORIGINAL results (no API key, no dataset needed).

Run:  python analyze_existing.py
Writes results/v1_diagnostics.txt
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DETAILED = ROOT / "results" / "halumem_detailed.csv"
SUMMARY = ROOT / "results" / "benchmark_summary.csv"


def main() -> None:
    rows = list(csv.DictReader(open(DETAILED, encoding="utf-8")))
    summary = {r["metric"]: r for r in csv.DictReader(open(SUMMARY, encoding="utf-8"))}
    n = len(rows)
    scores = [float(r["top_provenance_score"]) for r in rows]
    top = max(scores)
    empty = sum(1 for r in rows if not r["response"].strip())
    truncated = sum(1 for r in rows if r["response"].strip() in ("I", "I do not"))
    saturated = sum(1 for s in scores if abs(s - top) < 1e-3)
    types = Counter(r["question_type"] for r in rows)
    users = Counter(r["user_id"] for r in rows)
    conflict = types.get("Memory Conflict", 0)
    threshold = float(re.search(r"<([\d.]+)", summary["HaluMem TrustMem Hallucination Rate"]["notes"]).group(1))
    below = sum(1 for s in scores if s < threshold)
    raw_h = sum(int(r["raw_hallucinated"]) for r in rows)
    tm_h = sum(int(r["trustmem_hallucinated"]) for r in rows)

    lines = [
        "TrustMem v1 results audit",
        "=" * 40,
        f"Questions evaluated:                 {n} from {len(users)} user(s): {dict(users)}",
        f"Empty responses:                     {empty}/{n} ({empty / n:.0%})  <- reasoning model ran out of max_tokens",
        f"Truncated responses ('I', 'I do not'): {truncated}/{n}",
        f"Scores equal to the max ({top}):     {saturated}/{n} ({saturated / n:.0%})  <- similarity floor saturation",
        f"Question types:                      {dict(types)}",
        "",
        f"Raw hallucinations flagged:          {raw_h}/{n}",
        f"Rows with score < threshold ({threshold}): {below}/{n}",
        f"TrustMem hallucinations reported:    {tm_h}/{n}",
        "",
        "Reading the numbers",
        "-" * 40,
        f"* {empty / n:.0%} of answers are empty, and v1 scores an empty answer as a hallucination, so the",
        f"  {raw_h / n:.0%} raw rate measures a broken LLM call, not hallucination.",
        f"* {saturated / n:.0%} of provenance scores are identical, so P(m_i) cannot rank anything.",
        "* The reported Pearson/Spearman (~0.5) comes from empty answers coinciding with the saturated",
        "  score, not from provenance tracking real influence.",
        "* v1 sets tm_hall = 0 whenever score < threshold: gated answers are counted correct without",
        "  being judged, so TrustMem's hallucination rate is not comparable with the raw rate.",
        f"* All {n} questions come from one user, so no generalisation claim is possible.",
        f"* {conflict} 'Memory Conflict' questions are labelled unanswerable in v1, but their ground truth",
        "  is a definite answer ('No, Martin is a director'); abstaining on them is not correct.",
        "",
        "Fix: run  python evaluate_v2.py  (see README.md).",
    ]
    text = "\n".join(lines)
    print(text)
    (ROOT / "results" / "v1_diagnostics.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()