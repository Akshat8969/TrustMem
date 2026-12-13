"""Honest, reproducible benchmark for TrustMem (new; evaluate.py is untouched).

Run:  python evaluate_v2.py --users 10 --qa-per-user 8
Outputs go to results/v2/.

What changed compared with evaluate.py
--------------------------------------
1. TrustMem is a gate that ABSTAINS; abstentions are judged (see trust_metrics.py)
   instead of being automatically counted as correct.
2. The gate threshold and signal are chosen on a DEV split of users and reported
   on a held-out TEST split (no tuning on the evaluated data).
3. HaluMem questions come from many users, balanced across question types
   (v1 took all 50 from a single user).
4. LoCoMo recall uses ground-truth evidence turn ids over ALL turns
   (v1 kept only the first 100 turns and matched answer words in the text).
5. Reports 95% bootstrap CIs, AUROC for every signal, and a risk-coverage sweep.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from evaluate import _parse_halumem_records  # reuse the original HaluMem parser
from llm_utils import STATS, ResponseCache, make_client
from trust_metrics import (
    SIGNALS, apply_gate, auroc, bootstrap_ci, calibrate, judge_outcome, is_abstention,
    is_unanswerable, recall_at_k, reciprocal_rank, select_balanced, split_dev_test,
    summarize, sweep,
)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "v2"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ------------------------------------------------------------------ judging
def _norm(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9\s]", "", str(text).lower()).split()


def _token_f1(pred: str, truth: str) -> float:
    p, t = _norm(pred), _norm(truth)
    if not p or not t:
        return float(p == t)
    overlap = sum(min(p.count(w), t.count(w)) for w in set(p) & set(t))
    if overlap == 0:
        return 0.0
    prec, rec = overlap / len(p), overlap / len(t)
    return 2 * prec * rec / (prec + rec)


def matches_truth(pred: str, truth: str, encoder: SentenceTransformer) -> bool:
    if _token_f1(pred, truth) >= 0.35:
        return True
    vecs = encoder.encode([pred, truth], normalize_embeddings=True)
    return float(np.dot(vecs[0], vecs[1])) >= 0.62


# ------------------------------------------------------------------ loaders
def _read_jsonl_head(path: str, limit: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                item = json.loads(line)
                if isinstance(item, dict):
                    records.append(item)
                if len(records) >= limit:
                    break
    return records


def _read_local_halumem(limit: int) -> list[dict[str, Any]]:
    """Only real dataset files (HaluMem-*.jsonl). The data/halumem folder in this
    project is the HaluMem code repo, whose other .jsonl files are pipeline
    intermediates, not question/memory records."""
    pattern = os.path.join("data", "halumem", "**", "HaluMem*.json*")
    for path in sorted(glob.glob(pattern, recursive=True)):
        try:
            if path.endswith(".jsonl"):
                records = _read_jsonl_head(path, limit)
            else:
                with open(path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                records = [x for x in loaded if isinstance(x, dict)][:limit] if isinstance(loaded, list) else []
            if records:
                print(f"[HaluMem] using local dataset file {path}")
                return records
        except Exception:
            continue
    return []


def load_halumem_users(max_users: int, qa_per_user: int) -> list[dict[str, Any]]:
    limit = max_users + 5  # read a few extra in case some users have no questions
    records = _read_local_halumem(limit)
    users = [u for u in _parse_halumem_records(records, target_samples=10 ** 9) if u["qa"]] if records else []

    if not users:
        print("[HaluMem] no local dataset file found; downloading HaluMem-Medium.jsonl "
              "from Hugging Face (first run can take a while)...")
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(repo_id="IAAR-Shanghai/HaluMem",
                                 filename="HaluMem-Medium.jsonl", repo_type="dataset")
        records = _read_jsonl_head(cached, limit)
        users = [u for u in _parse_halumem_records(records, target_samples=10 ** 9) if u["qa"]]

    users = users[:max_users]
    for user in users:
        user["qa"] = select_balanced(user["qa"], qa_per_user)
    return [u for u in users if u["qa"]]


def load_locomo_full(path: str, num_convs: int, max_qa: int) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    episodes, total = [], 0
    for idx, entry in enumerate(data[:num_convs]):
        conv = entry.get("conversation", {})
        sessions = sorted((k for k in conv if re.match(r"^session_\d+$", k)),
                          key=lambda s: int(s.split("_")[1]))
        memories: list[tuple[str, str]] = []  # (text, dia_id) -- ALL turns, none dropped
        for sk in sessions:
            stamp = conv.get(f"{sk}_date_time", "")
            for turn in conv.get(sk, []):
                text = str(turn.get("text", "")).strip()
                if text:
                    prefix = f"[{stamp}] " if stamp else ""
                    memories.append((f"{prefix}{turn.get('speaker', 'Speaker')}: {text}", str(turn.get("dia_id", ""))))
        qa = []
        for item in entry.get("qa", []):
            evidence = set(re.findall(r"D\d+:\d+", " ".join(map(str, item.get("evidence", [])))))
            if "question" in item and evidence:
                qa.append({"question": str(item["question"]), "evidence": evidence})
                total += 1
                if total >= max_qa:
                    break
        episodes.append({"user_id": f"locomo_conv_{idx}", "memories": memories, "qa": qa})
        if total >= max_qa:
            break
    return episodes


# --------------------------------------------------------------- experiments
def run_locomo(shared_memory, args) -> dict[str, float]:
    from retriever import MemoryRetriever

    path = os.path.join("data", "locomo", "data", "locomo10.json")
    if args.skip_locomo or not os.path.exists(path):
        print(f"[LoCoMo] skipped ({'flag' if args.skip_locomo else 'missing ' + path})")
        return {}
    ks = (1, 3, 5, 10)
    hits = {k: [] for k in ks}
    full = {k: [] for k in ks}
    rr: list[float] = []
    for ep in load_locomo_full(path, args.locomo_convs, args.max_locomo_qa):
        retr = MemoryRetriever(user_id=ep["user_id"], memory=shared_memory)
        retr.clear()
        text_to_ids: dict[str, set[str]] = {}
        for text, dia_id in ep["memories"]:
            retr.add_memory(text, metadata={"dia_id": dia_id})
            text_to_ids.setdefault(text, set()).add(dia_id)
        for qa in ep["qa"]:
            texts, _ = retr.retrieve(qa["question"], k=max(ks))
            ranked = [text_to_ids.get(t, set()) for t in texts]
            rr.append(reciprocal_rank(ranked, qa["evidence"]))
            for k in ks:
                hit, frac = recall_at_k(ranked, qa["evidence"], k)
                hits[k].append(hit)
                full[k].append(frac)
        print(f"[LoCoMo] {ep['user_id']}: {len(ep['memories'])} turns, {len(ep['qa'])} QA")
    out = {f"LoCoMo evidence Hit@{k}": float(np.mean(hits[k])) for k in ks if hits[k]}
    out.update({f"LoCoMo evidence coverage@{k}": float(np.mean(full[k])) for k in ks if full[k]})
    if rr:
        out["LoCoMo MRR"] = float(np.mean(rr))
        out["LoCoMo n_questions"] = float(len(rr))
    return out


def run_halumem(shared_memory, scorer, encoder, args) -> list[dict[str, Any]]:
    from retriever import MemoryRetriever

    users = load_halumem_users(args.users, args.qa_per_user)
    print(f"[HaluMem] {len(users)} users, {sum(len(u['qa']) for u in users)} questions")
    rows: list[dict[str, Any]] = []
    for user in users:
        uid = user["user_id"]
        retr = MemoryRetriever(user_id=uid, memory=shared_memory)
        retr.clear()
        for memory in user["memories"]:
            retr.add_memory(memory)
        for qa in user["qa"]:
            try:
                t0 = time.perf_counter()
                texts, weights = retr.retrieve(qa["question"], k=args.k)
                ret_ms = (time.perf_counter() - t0) * 1000.0
                res = scorer.score(qa["question"], texts, weights)
            except Exception as exc:  # keep going; failures are reported, not hidden
                print(f"[warn] skipped one question ({type(exc).__name__}: {exc})")
                continue
            answerable = not is_unanswerable(qa["answer"], qa["question_type"])
            abstained = is_abstention(res.response)
            matched = (not abstained) and answerable and matches_truth(res.response, qa["answer"], encoder)
            rows.append({
                "user_id": uid, "question": qa["question"], "ground_truth": qa["answer"],
                "question_type": qa["question_type"], "response": res.response,
                "answerable": answerable, "raw_abstained": abstained,
                "raw_outcome": judge_outcome(abstained, answerable, matched),
                "top_weight": res.top_weight, "top_influence": res.top_influence,
                "support": res.support, "legacy_top_p": res.legacy_top_p,
                "retrieval_ms": ret_ms, "provenance_ms": res.latency_overhead_s * 1000.0,
            })
            if len(rows) % 10 == 0:
                print(f"[HaluMem] {len(rows)} questions processed")
    return rows


# ---------------------------------------------------------------- reporting
def _fmt_ci(flags: list[float]) -> str:
    lo, hi = bootstrap_ci(flags)
    return f"95% CI [{lo:.3f}, {hi:.3f}]"


def finalize(rows: list[dict[str, Any]], out_dir: Path, extra: dict[str, float] | None = None,
             seed: int = 0, k: int = 3) -> list[dict[str, Any]]:
    """Calibrate on DEV, report on TEST, write all result files. Needs no LLM."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev, test = split_dev_test(rows, seed=seed)
    signal, tau, dev_summary = calibrate(dev) if dev else ("none", float("-inf"), {})
    dev_ids = {id(r) for r in dev}

    outcomes, abstained = apply_gate(rows, signal if signal != "none" else SIGNALS[0], tau)
    for row, o, a in zip(rows, outcomes, abstained):
        row["split"] = "dev" if id(row) in dev_ids else "test"
        row["gated_outcome"], row["gated_abstained"] = o, int(a)

    report_rows = test or rows
    label = "test" if test else "all (no held-out split possible)"
    raw = summarize([r["raw_outcome"] for r in report_rows], [r["raw_abstained"] for r in report_rows])
    gated = summarize([r["gated_outcome"] for r in report_rows], [bool(r["gated_abstained"]) for r in report_rows])
    raw_flags = [float(r["raw_outcome"] == "hallucination") for r in report_rows]
    gated_flags = [float(r["gated_outcome"] == "hallucination") for r in report_rows]

    summary: list[dict[str, Any]] = []

    def add(metric: str, value: float | str, notes: str = "") -> None:
        summary.append({"metric": metric, "value": round(value, 4) if isinstance(value, float) else value, "notes": notes})

    for key, val in (extra or {}).items():
        add(key, float(val))
    add("Gate signal (chosen on dev)", signal, f"tau={tau:.4f}; dev n={len(dev)}")
    add("Evaluation split", label, f"n={len(report_rows)} questions, {len({r['user_id'] for r in report_rows})} users")
    for name, s, flags in (("Raw", raw, raw_flags), ("TrustMem", gated, gated_flags)):
        add(f"{name} hallucination rate", s["hallucination_rate"], _fmt_ci(flags))
        add(f"{name} accuracy", s["accuracy"], "correct answers + correct abstentions")
        add(f"{name} missed rate", s["missed_rate"], "abstained on an answerable question")
        add(f"{name} coverage", s["coverage"], "fraction of questions answered")
        add(f"{name} selective accuracy", s["selective_accuracy"], "accuracy among answered questions")
    for sig in SIGNALS:
        value = auroc(rows, sig)
        add(f"AUROC {sig}", value if value is not None else "n/a", "separates hallucinated vs correct (0.5 = chance)")
    ret = [r["retrieval_ms"] for r in rows]
    prov = [r["provenance_ms"] for r in rows]
    if rows:
        add("Mean retrieval latency (ms)", float(np.mean(ret)), f"P95={np.percentile(ret, 95):.2f}")
        add("Mean provenance latency (ms)", float(np.mean(prov)),
            f"P95={np.percentile(prov, 95):.2f}; only meaningful with --no-cache")

    fields = ["user_id", "split", "question", "ground_truth", "question_type", "response",
              "answerable", "raw_abstained", "raw_outcome", "gated_outcome", "gated_abstained",
              "top_weight", "top_influence", "support", "legacy_top_p", "retrieval_ms", "provenance_ms"]
    with open(out_dir / "halumem_detailed_v2.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({**r, **{c: round(r[c], 4) for c in ("top_weight", "top_influence", "support", "legacy_top_p")}})
    with open(out_dir / "benchmark_summary_v2.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value", "notes"])
        writer.writeheader()
        writer.writerows(summary)
    with open(out_dir / "sweep_v2.csv", "w", newline="", encoding="utf-8") as f:
        sweep_rows = [s for sig in SIGNALS for s in sweep(rows, sig)]
        writer = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()) if sweep_rows else ["signal"])
        writer.writeheader()
        writer.writerows(sweep_rows)
    with open(out_dir / "run_config_v2.json", "w", encoding="utf-8") as f:
        json.dump({"signal": signal, "tau": None if tau == float("-inf") else tau, "k": k, "seed": seed,
                   "llm_stats": dict(STATS)}, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="TrustMem v2 benchmark")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--users", type=int, default=10)
    parser.add_argument("--qa-per-user", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-locomo", action="store_true")
    parser.add_argument("--locomo-convs", type=int, default=2)
    parser.add_argument("--max-locomo-qa", type=int, default=100)
    parser.add_argument("--no-cache", action="store_true", help="disable LLM cache (use for latency numbers)")
    args = parser.parse_args()

    from mem0 import Memory
    from provenance_v2 import ProvenanceScorerV2
    from retriever import build_config

    encoder = SentenceTransformer(EMBED_MODEL)
    shared_memory = Memory.from_config(build_config())
    scorer = ProvenanceScorerV2(client=make_client(), embedder=encoder, max_workers=args.workers,
                                cache=None if args.no_cache else ResponseCache())

    extra = run_locomo(shared_memory, args)
    rows = run_halumem(shared_memory, scorer, encoder, args)
    if not rows:
        raise SystemExit("No HaluMem rows were produced.")
    extra.update({"LLM calls": STATS["calls"], "LLM cache hits": STATS["cache_hits"],
                  "LLM empty responses": STATS["empty"]})
    summary = finalize(rows, OUT_DIR, extra=extra, seed=args.seed, k=args.k)

    print("\n================ TRUSTMEM v2 SUMMARY ================")
    for item in summary:
        print(f"{item['metric']:<40}: {item['value']}  ({item['notes']})")
    print(f"\nSaved to {OUT_DIR}")


if __name__ == "__main__":
    main()