"""Offline tests for trustmem_v3 and chat (fake LLM, retriever and re-ranker)."""
import json
import os
import sys
import types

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

from chat import format_answer  # noqa: E402
from trustmem_v3 import ABSTAIN_TEXT, TrustMemV3, load_gate  # noqa: E402

FACT = "Caroline went to a support group on 7 May 2023."


class Client:
    def __init__(self):
        self.calls = 0
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        text = "7 May 2023" if "went to a support group" in kw["messages"][1]["content"] else "unknown"
        msg = types.SimpleNamespace(content=text)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")])


class Retriever:
    def __init__(self, items):
        self.items = list(items)

    def retrieve(self, query, k=3):
        items = self.items[:k]
        return items, [0.5] * len(items)


class Reranker:
    def predict(self, pairs):
        return [5.0 if "support group" in text else -3.0 for _, text in pairs]


def make(tmp_path, items, config=None):
    path = tmp_path / "config_v3.json"
    if config:
        path.write_text(json.dumps(config), encoding="utf-8")
    client = Client()
    tm = TrustMemV3(retriever=Retriever(items), client=client, reranker=Reranker(),
                    config_path=path, audit=False, use_cache=False)
    return tm, client


ITEMS = [f"Filler {i}." for i in range(8)] + [FACT, FACT]


def test_matches_benchmark_pipeline_with_one_call(tmp_path):
    tm, client = make(tmp_path, ITEMS)
    result = tm.ask("When did Caroline go?")
    assert client.calls == 1
    bench = tm.pipeline.run(tm.retriever, "When did Caroline go?")
    assert (result.model_answer, result.signals, result.rescued) == (bench.answer, bench.signals, bench.rescued)
    assert [s.text for s in result.sources] == bench.context
    assert result.sources[0].text == FACT and result.sources[0].overlap == 1.0
    assert FACT in format_answer(result)


def test_gate_from_config(tmp_path):
    tm, _ = make(tmp_path, ITEMS, {"signal": "rerank_top", "tau": 100.0})
    result = tm.ask("When did Caroline go?")
    assert result.abstained and result.answer == ABSTAIN_TEXT and result.model_answer == "7 May 2023"


def test_empty_memory_makes_no_llm_call(tmp_path):
    tm, client = make(tmp_path, [])
    assert tm.ask("Anything?").abstained and client.calls == 0


def test_load_gate_without_gate(tmp_path):
    path = tmp_path / "c.json"
    assert load_gate(path) == (None, None)
    path.write_text('{"signal": "none", "tau": null}', encoding="utf-8")
    assert load_gate(path) == (None, None)
    