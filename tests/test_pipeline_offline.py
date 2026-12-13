"""Smoke test of ProvenanceScorerV2 + finalize() + plots with fake LLM/embedder (no API, no models)."""
import os
import sys
import types
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("GROQ_API_KEY", "x")
os.environ.setdefault("GROQ_MODEL", "fake-model")

# ---- stub heavy third-party modules only if they are not installed
for name, attrs in {"openai": {"OpenAI": object}, "sentence_transformers": {"SentenceTransformer": object},
                    "mem0": {"Memory": object}}.items():
    try:
        __import__(name)
    except ImportError:
        mod = types.ModuleType(name)
        mod.__dict__.update(attrs)
        sys.modules[name] = mod

import numpy as np  # noqa: E402

from provenance_v2 import ProvenanceScorerV2  # noqa: E402


class FakeClient:
    """Answers 'May 7' only when the support-group memory is in the prompt."""
    class _C:
        def create(self, **kw):
            prompt = kw["messages"][1]["content"]
            text = "7 May 2023" if "support group" in prompt else "unknown"
            msg = types.SimpleNamespace(content=text)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")])
    def __init__(self):
        self.chat = types.SimpleNamespace(completions=self._C())


class FakeEmbedder:
    """Different texts -> (near) orthogonal vectors; identical texts -> identical vectors."""
    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=False):
        import zlib
        return np.array([np.random.default_rng(zlib.crc32(t.encode())).normal(size=64) for t in texts])


def test_scorer_alignment_and_influence():
    scorer = ProvenanceScorerV2(client=FakeClient(), embedder=FakeEmbedder(), max_workers=3)
    memories = ["Melanie likes pottery.", "Caroline went to a support group on 7 May 2023.", "Bob has a dog."]
    res = scorer.score("When?", memories, [0.9, 0.8, 0.7])
    assert res.response == "7 May 2023" and not res.abstained
    assert len(res.influence) == len(res.scores) == 3          # aligned, not sorted
    assert res.influence[1] > 0.5 and res.influence[0] == 0.0  # only the support-group memory matters
    assert abs(sum(res.normalized) - 1.0) < 1e-9 and res.normalized[1] == 1.0
    assert res.support == res.influence[1] * 0.8
    assert max(res.scores) <= 20 * 0.9 + 1e-9                   # legacy formula is bounded


def test_finalize_and_plots(tmp=Path("results/_smoke")):
    import evaluate_v2

    rng = np.random.default_rng(0)
    rows = []
    for u in range(6):
        for i in range(10):
            answerable = i % 3 != 0
            good = rng.random() < (0.8 if answerable else 0.1)
            support = float(rng.normal(0.6 if good else 0.15, 0.1))
            abstained = (not answerable) and rng.random() < 0.3
            outcome = ("missed" if answerable else "correct") if abstained else ("correct" if good else "hallucination")
            rows.append({"user_id": f"u{u}", "question": "q", "ground_truth": "a",
                         "question_type": ["Memory Boundary", "Basic Fact Recall", "Memory Conflict"][i % 3],
                         "response": "x", "answerable": answerable, "raw_abstained": abstained, "raw_outcome": outcome,
                         "top_weight": float(rng.random()), "top_influence": float(rng.random()), "support": support,
                         "legacy_top_p": float(rng.random() * 20), "retrieval_ms": 20.0, "provenance_ms": 900.0})
    summary = evaluate_v2.finalize(rows, tmp)
    metrics = {s["metric"]: s["value"] for s in summary}
    assert metrics["TrustMem hallucination rate"] <= metrics["Raw hallucination rate"]
    assert 0.0 <= metrics["TrustMem coverage"] <= 1.0
    os.chdir(tmp.parent.parent)
    import plot_results_v2
    plot_results_v2.OUT = tmp
    plot_results_v2.main()
    assert (tmp / "fig4_outcome_breakdown.png").exists() and (tmp / "fig7_by_question_type.png").exists()


if __name__ == "__main__":
    test_scorer_alignment_and_influence(); print("ok scorer")
    test_finalize_and_plots(); print("ok finalize+plots")