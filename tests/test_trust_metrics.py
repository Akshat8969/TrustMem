"""Offline tests: python -m pytest tests  (or: python tests/test_trust_metrics.py)"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trust_metrics import (  # noqa: E402
    NEG_INF, apply_gate, auroc, bootstrap_ci, calibrate, is_abstention, is_unanswerable,
    judge_outcome, recall_at_k, reciprocal_rank, select_balanced, split_dev_test, summarize,
)


def row(user, answerable, abstained, outcome, **sig):
    base = dict(top_weight=0.5, top_influence=0.5, support=0.25, legacy_top_p=1.0)
    base.update(sig)
    return {"user_id": user, "answerable": answerable, "raw_abstained": abstained, "raw_outcome": outcome, **base}


def test_abstention_and_labels():
    assert is_abstention("I do not have enough information.")
    assert is_abstention("unknown")
    assert not is_abstention("")  # empty is a failure, not an abstention
    assert is_unanswerable("Unknown", "Memory Boundary")
    assert not is_unanswerable("No, Martin is a director.", "Memory Conflict")


def test_judge_matrix():
    assert judge_outcome(True, False, False) == "correct"
    assert judge_outcome(False, False, False) == "hallucination"
    assert judge_outcome(True, True, False) == "missed"
    assert judge_outcome(False, True, True) == "correct"
    assert judge_outcome(False, True, False) == "hallucination"


def test_gate_is_not_free():
    # gating an answerable, previously-correct answer must cost accuracy
    rows = [row("a", True, False, "correct", support=0.01)]
    outcomes, abstained = apply_gate(rows, "support", 0.5)
    assert outcomes == ["missed"] and abstained == [True]
    # gating an unanswerable hallucination turns it into a correct abstention
    rows = [row("a", False, False, "hallucination", support=0.01)]
    assert apply_gate(rows, "support", 0.5)[0] == ["correct"]


def test_calibrate_finds_useful_gate_and_prefers_off_when_useless():
    useful = [row("a", False, False, "hallucination", support=0.01 + i * 0.001) for i in range(10)]
    useful += [row("a", True, False, "correct", support=0.9 + i * 0.001) for i in range(10)]
    signal, tau, s = calibrate(useful)
    assert signal != "none" and s["accuracy"] == 1.0 and s["hallucination_rate"] == 0.0
    useless = [row("a", True, False, "correct", support=0.5) for _ in range(10)]
    assert calibrate(useless)[1] == NEG_INF


def test_auroc_direction():
    rows = [row("a", False, False, "hallucination", support=0.1), row("a", True, False, "correct", support=0.9)] * 5
    assert auroc(rows, "support") == 1.0
    assert auroc([row("a", True, False, "correct")] * 3, "support") is None


def test_summarize_and_bootstrap():
    s = summarize(["correct", "hallucination", "missed", "correct"], [False, False, True, True])
    assert s["accuracy"] == 0.5 and s["coverage"] == 0.5 and s["selective_accuracy"] == 0.5
    lo, hi = bootstrap_ci([0, 1] * 20)
    assert 0.2 < lo < 0.5 < hi < 0.8
    assert all(math.isnan(v) for v in bootstrap_ci([]))


def test_split_has_no_user_leakage():
    rows = [row(f"u{i % 4}", True, False, "correct") for i in range(20)]
    dev, test = split_dev_test(rows)
    assert dev and test and not ({r["user_id"] for r in dev} & {r["user_id"] for r in test})
    dev, test = split_dev_test([row("only", True, False, "correct") for _ in range(6)])
    assert len(dev) == 3 and len(test) == 3


def test_balanced_selection_and_retrieval_metrics():
    qa = [{"question_type": "A"}] * 5 + [{"question_type": "B"}] * 2
    picked = select_balanced(qa, 4)
    assert sorted(p["question_type"] for p in picked) == ["A", "A", "B", "B"]
    ranked = [{"D1:1"}, {"D1:2"}, {"D1:3"}]
    assert recall_at_k(ranked, {"D1:2", "D9:9"}, 3) == (1, 0.5)
    assert recall_at_k(ranked, {"D1:3"}, 2) == (0, 0.0)
    assert reciprocal_rank(ranked, {"D1:2"}) == 0.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)