"""TrustMem v3 benchmark: Raw vs Retrieval-only vs full TrustMem, on the same questions.

Run:  python evaluate_v3.py --users 20 --qa-per-user 10
(use the same --users/--qa-per-user as your v2 run so the raw answers come from the cache)

Three systems, same questions, same judge:
  Raw             top-3 retrieval, original prompt, no gate           (your baseline)
  Retrieval only  cross-encoder re-rank + wider context + rescue retry
  TrustMem        Retrieval only + a gate that abstains on weak/ungrounded answers

The gate signal and threshold are chosen on a DEV split of users by maximising
    utility = accuracy - LAMBDA * hallucination_rate        (default LAMBDA = 2)
i.e. a hallucination is treated as twice as bad as a correct answer is good. That choice is
yours to defend; the script also reports plain accuracy and hallucination, and a paired
bootstrap CI for TrustMem - Raw on the held-out TEST users. It prints a verdict computed from
the data; it does not assume TrustMem wins.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from evaluate_v2 import EMBED_MODEL, load_halumem_users, load_locomo_full, matches_truth
from improved_pipeline import RERANK_MODEL, V3_SIGNALS, ImprovedPipeline
from llm_utils import STATS, ResponseCache, make_client
from trust_metrics import (
    NEG_INF, apply_gate, auroc, bootstrap_ci, candidate_taus, is_abstention, is_unanswerable,
    judge_outcome, recall_at_k, reciprocal_rank, split_dev_test, summarize,
)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "v3"


# ------------------------------------------------------------- utility / calibration
def utility(summary: dict[str, float], lam: float) -> float:
    return summary["accuracy"] - lam * summary["hallucination_rate"]


def row_utility(outcome: str, lam: float) -> float:
    return 1.0 if outcome == "correct" else (-lam if outcome == "hallucination" else 0.0)


def calibrate_utility(dev_rows: list[dict[str, Any]], lam: float):
    """Pick (signal, tau) on DEV only. 'No gate' wins unless a gate strictly improves utility."""
    outcomes, abstained = apply_gate(dev_rows, V3_SIGNALS[0], NEG_INF)
    best = ("none", NEG_INF, summarize(outcomes, abstained))
    best_u = utility(best[2], lam)
    for signal in V3_SIGNALS:
        for tau in candidate_taus([r[signal] for r in dev_rows]):
            if tau == NEG_INF:
                continue
            outcomes, abstained = apply_gate(dev_rows, signal, tau)
            s = summarize(outcomes, abstained)
            u = utility(s, lam)
            if u > best_u + 1e-12:
                best, best_u = (signal, tau, s), u
    return best


def paired_ci(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% CI of (b - a), resampling questions jointly."""
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if diff.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, size=(n_boot, diff.size), replace=True).mean(axis=1)
    return float(diff.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


# ----------------------------------------------------------------------- analysis
def analyze(base_rows: list[dict[str, Any]], imp_rows: list[dict[str, Any]], *, lam: float = 2.0,
            seed: int = 0, out_dir: Path = OUT_DIR, extra: dict[str, float] | None = None):
    """Calibrate on dev, report on test, write files. Pure function: needs no LLM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev, test = split_dev_test(imp_rows, seed=seed)
    signal, tau, _ = calibrate_utility(dev, lam) if dev else ("none", NEG_INF, {})
    outcomes, abstained = apply_gate(imp_rows, signal if signal != "none" else V3_SIGNALS[0], tau)
    test_idx = {r["idx"] for r in test} if test else {r["idx"] for r in imp_rows}
    for row, o, a in zip(imp_rows, outcomes, abstained):
        row["gated_outcome"], row["gated_abstained"] = o, int(a)
        row["split"] = "test" if row["idx"] in test_idx else "dev"
    sel = sorted(test_idx)

    systems = {
        "Raw": ([base_rows[i]["raw_outcome"] for i in sel], [base_rows[i]["raw_abstained"] for i in sel]),
        "Retrieval only": ([imp_rows[i]["raw_outcome"] for i in sel], [imp_rows[i]["raw_abstained"] for i in sel]),
        "TrustMem": ([imp_rows[i]["gated_outcome"] for i in sel], [bool(imp_rows[i]["gated_abstained"]) for i in sel]),
    }
    summary: list[dict[str, Any]] = []

    def add(metric: str, value: Any, notes: str = "") -> None:
        summary.append({"metric": metric, "value": round(value, 4) if isinstance(value, float) else value, "notes": notes})

    for k, v in (extra or {}).items():
        add(k, float(v))
    add("Gate signal (chosen on dev)", signal, f"tau={tau:.4f}; lambda={lam}; dev n={len(dev)}")
    add("Evaluation split", "test" if test else "all", f"n={len(sel)} questions")
    stats: dict[str, dict[str, float]] = {}
    for name, (outs, abst) in systems.items():
        s = summarize(outs, abst)
        stats[name] = s
        lo, hi = bootstrap_ci([float(o == "hallucination") for o in outs])
        add(f"{name} hallucination rate", s["hallucination_rate"], f"95% CI [{lo:.3f}, {hi:.3f}]")
        add(f"{name} accuracy", s["accuracy"], "correct answers + correct abstentions")
        add(f"{name} missed rate", s["missed_rate"], "abstained on an answerable question")
        add(f"{name} coverage", s["coverage"], "fraction answered")
        add(f"{name} selective accuracy", s["selective_accuracy"], "accuracy among answered")
        add(f"{name} utility", utility(s, lam), f"accuracy - {lam} x hallucination")

    raw_o, tm_o = systems["Raw"][0], systems["TrustMem"][0]
    d_util = paired_ci([row_utility(o, lam) for o in raw_o], [row_utility(o, lam) for o in tm_o])
    d_hall = paired_ci([float(o == "hallucination") for o in raw_o], [float(o == "hallucination") for o in tm_o])
    d_acc = paired_ci([float(o == "correct") for o in raw_o], [float(o == "correct") for o in tm_o])
    add("TrustMem - Raw utility", d_util[0], f"paired 95% CI [{d_util[1]:.3f}, {d_util[2]:.3f}]")
    add("TrustMem - Raw hallucination", d_hall[0], f"paired 95% CI [{d_hall[1]:.3f}, {d_hall[2]:.3f}]")
    add("TrustMem - Raw accuracy", d_acc[0], f"paired 95% CI [{d_acc[1]:.3f}, {d_acc[2]:.3f}]")
    for sig in V3_SIGNALS:
        value = auroc(imp_rows, sig)
        add(f"AUROC {sig}", value if value is not None else "n/a", "0.5 = chance")
    add("Rescue retries that produced an answer", float(sum(r["rescued"] for r in imp_rows)), f"of {len(imp_rows)}")
    ms = [r["improved_ms"] for r in imp_rows]
    if ms:
        add("Mean improved-pipeline latency (ms)", float(np.mean(ms)), f"P95={np.percentile(ms, 95):.0f}; use --no-cache for real latency")

    verdict = []
    for label, d, good_when_negative in (("hallucination", d_hall, True), ("accuracy", d_acc, False), ("utility", d_util, False)):
        mean, lo, hi = d
        better = (hi < 0) if good_when_negative else (lo > 0)
        worse = (lo > 0) if good_when_negative else (hi < 0)
        word = "BETTER (CI excludes 0)" if better else ("WORSE (CI excludes 0)" if worse else "not significantly different")
        verdict.append(f"TrustMem vs Raw on {label}: {mean:+.3f} -> {word}")

    detail_fields = ["idx", "user_id", "split", "question", "ground_truth", "question_type", "answerable",
                     "raw_response", "raw_outcome", "imp_response", "imp_outcome", "gated_outcome",
                     "gated_abstained", "rescued", *V3_SIGNALS, "improved_ms"]
    with open(out_dir / "detailed_v3.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=detail_fields)
        writer.writeheader()
        for b, r in zip(base_rows, imp_rows):
            writer.writerow({"idx": r["idx"], "user_id": r["user_id"], "split": r["split"], "question": r["question"],
                             "ground_truth": r["ground_truth"], "question_type": r["question_type"],
                             "answerable": r["answerable"], "raw_response": b["response"], "raw_outcome": b["raw_outcome"],
                             "imp_response": r["response"], "imp_outcome": r["raw_outcome"],
                             "gated_outcome": r["gated_outcome"], "gated_abstained": r["gated_abstained"],
                             "rescued": r["rescued"], **{s: round(r[s], 4) for s in V3_SIGNALS},
                             "improved_ms": round(r["improved_ms"], 1)})
    with open(out_dir / "summary_v3.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value", "notes"])
        writer.writeheader()
        writer.writerows(summary)
    with open(out_dir / "config_v3.json", "w", encoding="utf-8") as f:
        json.dump({"signal": signal, "tau": None if tau == NEG_INF else tau, "lambda": lam,
                   "verdict": verdict, "llm_stats": dict(STATS)}, f, indent=2)
    _plot(out_dir, systems)
    return summary, verdict


def _plot(out_dir: Path, systems: dict[str, tuple[list[str], list[bool]]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"correct": "#1b9e77", "missed": "#7570b3", "hallucination": "#d95f02"}
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for pos, (name, (outs, _)) in enumerate(systems.items()):
        bottom = 0.0
        for outcome in ("correct", "missed", "hallucination"):
            share = 100.0 * outs.count(outcome) / max(1, len(outs))
            ax.bar(pos, share, bottom=bottom, color=colors[outcome], width=0.55, label=outcome if pos == 0 else None)
            if share >= 4:
                ax.text(pos, bottom + share / 2, f"{share:.0f}%", ha="center", va="center", color="white", fontweight="bold")
            bottom += share
    ax.set_xticks(range(len(systems)))
    ax.set_xticklabels(list(systems))
    ax.set_ylabel("Share of questions (%)")
    ax.set_title("Raw vs Retrieval-only vs TrustMem (held-out users)")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_dir / "fig8_systems_comparison.png", dpi=200)
    plt.close()


# ------------------------------------------------------------------- experiments
def _build_row(uid: str, qa: dict[str, str], answer: str, encoder, extra: dict[str, Any]) -> dict[str, Any]:
    answerable = not is_unanswerable(qa["answer"], qa["question_type"])
    abstained = is_abstention(answer)
    matched = (not abstained) and answerable and matches_truth(answer, qa["answer"], encoder)
    return {"user_id": uid, "question": qa["question"], "ground_truth": qa["answer"],
            "question_type": qa["question_type"], "response": answer, "answerable": answerable,
            "raw_abstained": abstained, "raw_outcome": judge_outcome(abstained, answerable, matched), **extra}


def run_halumem(shared_memory, pipeline, encoder, args):
    from retriever import MemoryRetriever

    users = load_halumem_users(args.users, args.qa_per_user)
    print(f"[HaluMem] {len(users)} users, {sum(len(u['qa']) for u in users)} questions")
    base_rows: list[dict[str, Any]] = []
    imp_rows: list[dict[str, Any]] = []
    for user in users:
        uid = user["user_id"]
        retr = MemoryRetriever(user_id=uid, memory=shared_memory)
        retr.clear()
        for memory in user["memories"]:
            retr.add_memory(memory)
        for qa in user["qa"]:
            try:
                out = pipeline.run(retr, qa["question"])
            except Exception as exc:  # keep going; failures are reported
                print(f"[warn] skipped one question ({type(exc).__name__}: {exc})")
                continue
            i = len(imp_rows)
            base_rows.append(_build_row(uid, qa, out.baseline_answer, encoder, {"idx": i}))
            imp_rows.append(_build_row(uid, qa, out.answer, encoder,
                                       {"idx": i, "rescued": int(out.rescued), "improved_ms": out.improved_ms, **out.signals}))
            if len(imp_rows) % 10 == 0:
                print(f"[HaluMem] {len(imp_rows)} questions processed")
    return base_rows, imp_rows


def run_locomo(shared_memory, pipeline, args) -> dict[str, float]:
    from retriever import MemoryRetriever

    path = os.path.join("data", "locomo", "data", "locomo10.json")
    if args.skip_locomo or not os.path.exists(path):
        print("[LoCoMo] skipped")
        return {}
    ks = (1, 3, 5, 10)
    result = {"Retriever": {k: [] for k in ks}, "Reranked": {k: [] for k in ks}}
    rr = {"Retriever": [], "Reranked": []}
    for ep in load_locomo_full(path, args.locomo_convs, args.max_locomo_qa):
        retr = MemoryRetriever(user_id=ep["user_id"], memory=shared_memory)
        retr.clear()
        text_to_ids: dict[str, set[str]] = {}
        for text, dia_id in ep["memories"]:
            retr.add_memory(text, metadata={"dia_id": dia_id})
            text_to_ids.setdefault(text, set()).add(dia_id)
        for qa in ep["qa"]:
            texts, _ = retr.retrieve(qa["question"], k=args.pool)
            reranked, _ = pipeline.rerank(qa["question"], texts)
            for name, order in (("Retriever", texts), ("Reranked", reranked)):
                ranked = [text_to_ids.get(t, set()) for t in order]
                rr[name].append(reciprocal_rank(ranked, qa["evidence"]))
                for k in ks:
                    result[name][k].append(recall_at_k(ranked, qa["evidence"], k)[0])
        print(f"[LoCoMo] {ep['user_id']}: {len(ep['memories'])} turns, {len(ep['qa'])} QA")
    out: dict[str, float] = {}
    for name in result:
        for k in ks:
            if result[name][k]:
                out[f"LoCoMo {name} Hit@{k}"] = float(np.mean(result[name][k]))
        if rr[name]:
            out[f"LoCoMo {name} MRR"] = float(np.mean(rr[name]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="TrustMem v3 benchmark")
    parser.add_argument("--users", type=int, default=20)
    parser.add_argument("--qa-per-user", type=int, default=10)
    parser.add_argument("--pool", type=int, default=30, help="candidates retrieved before re-ranking")
    parser.add_argument("--ctx", type=int, default=5, help="memories given to the LLM")
    parser.add_argument("--rescue-ctx", type=int, default=10)
    parser.add_argument("--rescue-tau", type=float, default=0.0, help="min rerank score to attempt a rescue retry")
    parser.add_argument("--lam", type=float, default=2.0, help="hallucination penalty in the utility")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-locomo", action="store_true")
    parser.add_argument("--locomo-convs", type=int, default=2)
    parser.add_argument("--max-locomo-qa", type=int, default=100)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args()

    from mem0 import Memory
    from sentence_transformers import CrossEncoder
    from retriever import build_config

    encoder = SentenceTransformer(EMBED_MODEL)
    shared_memory = Memory.from_config(build_config())
    pipeline = ImprovedPipeline(make_client(), CrossEncoder(RERANK_MODEL),
                                cache=None if args.no_cache else ResponseCache(),
                                pool=args.pool, ctx=args.ctx, rescue_ctx=args.rescue_ctx, rescue_tau=args.rescue_tau)

    extra = run_locomo(shared_memory, pipeline, args)
    base_rows, imp_rows = run_halumem(shared_memory, pipeline, encoder, args)
    if not imp_rows:
        raise SystemExit("No HaluMem rows were produced.")
    extra.update({"LLM calls": STATS["calls"], "LLM cache hits": STATS["cache_hits"], "LLM empty responses": STATS["empty"]})
    summary, verdict = analyze(base_rows, imp_rows, lam=args.lam, seed=args.seed, extra=extra)

    print("\n================ TRUSTMEM v3 SUMMARY ================")
    for item in summary:
        print(f"{item['metric']:<44}: {item['value']}  ({item['notes']})")
    print("\n---------------- VERDICT (computed from the data) ----------------")
    for line in verdict:
        print(line)
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()