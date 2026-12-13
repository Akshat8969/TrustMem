"""Offline test of the v3 pipeline + analysis (fake LLM, fake retriever, fake reranker)."""
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("GROQ_API_KEY", "x")
os.environ.setdefault("GROQ_MODEL", "fake-model")
for name, attrs in {"openai": {"OpenAI": object}, "sentence_transformers": {"SentenceTransformer": object},
                    "mem0": {"Memory": object}}.items():
    try:
        __import__(name)
    except ImportError:
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        sys.modules[name] = mod

import numpy as np  # noqa: E402

from improved_pipeline import ImprovedPipeline, grounding  # noqa: E402


class FakeClient:
    class _C:
        def create(self, **kw):
            prompt = kw["messages"][1]["content"]
            text = "7 May 2023" if "went to a support group" in prompt else "unknown"
            msg = types.SimpleNamespace(content=text)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")])
    def __init__(self):
        self.chat = types.SimpleNamespace(completions=self._C())


class BadOrderRetriever:
    """Returns the relevant memory at rank 6 - plain top-3 retrieval misses it."""
    def retrieve(self, q, k=3):
        texts = [f"Filler memory number {i}." for i in range(5)] + ["Caroline went to a support group on 7 May 2023."]
        texts += [f"More filler {i}." for i in range(5)]
        return texts[:k], [0.9 - 0.05 * i for i in range(len(texts))][:k]


class FakeReranker:
    def predict(self, pairs):
        return np.array([5.0 if "support group" in t else -3.0 for _, t in pairs])


def test_grounding():
    assert grounding("7 May 2023", ["Caroline went on 7 May 2023."]) == 1.0
    assert grounding("She is a nurse", ["Caroline is a director."]) < 0.5
    assert grounding("", ["x"]) == 0.0


def test_pipeline_beats_baseline_on_bad_ordering():
    pipe = ImprovedPipeline(FakeClient(), FakeReranker(), pool=30, ctx=5, rescue_ctx=10)
    out = pipe.run(BadOrderRetriever(), "When did Caroline go to the support group?")
    assert out.baseline_answer == "unknown"            # raw top-3 never sees the memory
    assert out.answer == "7 May 2023"                  # re-ranking brings it into context
    assert out.signals["grounding"] == 1.0 and out.signals["rerank_top"] == 5.0


def test_rescue_retry():
    class Weak(FakeReranker):  # relevant memory ranked 7th -> outside ctx=5 but inside rescue_ctx=10
        def predict(self, pairs):
            return np.array([5.0 - i * 0.1 if i < 6 else 4.0 if "support group" in t else -3.0
                             for i, (_, t) in enumerate(pairs)])
    class R(BadOrderRetriever):
        def retrieve(self, q, k=3):
            t = [f"Filler {i}." for i in range(7)] + ["Caroline went to a support group on 7 May 2023."]
            return t[:k], [0.5] * len(t[:k])
    pipe = ImprovedPipeline(FakeClient(), Weak(), pool=30, ctx=5, rescue_ctx=10, rescue_tau=0.0)
    out = pipe.run(R(), "When?")
    assert out.rescued and out.answer == "7 May 2023"


def test_analyze_and_verdict(tmp=Path("results/_smoke_v3")):
    import evaluate_v3

    rng = np.random.default_rng(1)
    base, imp = [], []
    for i in range(80):
        u = f"u{i % 8}"
        answerable = i % 3 != 0
        def mk(good_p, idx, sig):
            good = rng.random() < good_p
            ab = False
            outcome = "correct" if good else "hallucination"
            return {"idx": idx, "user_id": u, "question": "q", "ground_truth": "a", "question_type": "t",
                    "response": "x", "answerable": answerable, "raw_abstained": ab, "raw_outcome": outcome,
                    "rerank_top": sig, "top_weight": rng.random(), "grounding": rng.random(),
                    "grounded_rerank": rng.random(), "rescued": 0, "improved_ms": 100.0}, good
        imp_row, good = mk(0.6, i, 0.0)
        for s in ("rerank_top", "grounded_rerank", "grounding"):
            imp_row[s] = float(rng.normal(1.0 if good else -1.0, 0.5))
        base_row, _ = mk(0.4, i, 0.0)
        base.append(base_row)
        imp.append(imp_row)
    summary, verdict = evaluate_v3.analyze(base, imp, lam=2.0, out_dir=tmp)
    metrics = {s["metric"]: s["value"] for s in summary}
    assert len(verdict) == 3 and (tmp / "summary_v3.csv").exists() and (tmp / "fig8_systems_comparison.png").exists()
    assert metrics["TrustMem utility"] >= metrics["Retrieval only utility"] - 1e-9  # dev-calibrated gate never chosen to hurt dev
    print("\n".join(verdict))


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("ok", n)