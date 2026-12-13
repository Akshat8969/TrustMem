"""Offline tests for llm_utils (retry/cache/empty handling) and the TrustMem facade.

No API key, network, or model download needed: python -m pytest tests
"""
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

import numpy as np  # noqa: E402

import llm_utils  # noqa: E402
import trustmem  # noqa: E402


def _completion(text, finish="stop"):
    msg = types.SimpleNamespace(content=text)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason=finish)])


class ScriptedClient:
    """Plays back a list of results; an Exception instance is raised, anything else returned."""

    def __init__(self, script):
        self.script, self.calls = list(script), 0
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def _reset_stats():
    for k in llm_utils.STATS:
        llm_utils.STATS[k] = 0


def test_retry_detection_is_specific():
    assert llm_utils._is_rate_limit("error code: 429 - rate limit reached for model")
    assert llm_utils._is_rate_limit("service overloaded")
    assert llm_utils._is_rate_limit("request timed out")
    # the old substring check treated these permanent errors as transient
    assert not llm_utils._is_rate_limit("could not generate a response: invalid api key")
    assert not llm_utils._is_rate_limit("unlimited plan required")


def test_chat_retries_transient_then_succeeds_and_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_utils.time, "sleep", lambda s: None)
    _reset_stats()
    client = ScriptedClient([RuntimeError("Error code: 429 - Rate limit reached"), _completion("7 May 2023")])
    cache = llm_utils.ResponseCache(tmp_path / "c.db")
    assert llm_utils.chat(client, "m", "sys", "user", cache=cache) == "7 May 2023"
    assert client.calls == 2 and llm_utils.STATS["retries"] == 1
    # second identical call is served from cache without touching the client
    assert llm_utils.chat(client, "m", "sys", "user", cache=cache) == "7 May 2023"
    assert client.calls == 2 and llm_utils.STATS["cache_hits"] == 1


def test_chat_does_not_retry_permanent_errors(monkeypatch):
    monkeypatch.setattr(llm_utils.time, "sleep", lambda s: None)
    client = ScriptedClient([RuntimeError("Invalid API key")])
    try:
        llm_utils.chat(client, "m", "s", "u")
        raise AssertionError("expected RuntimeError")
    except RuntimeError:
        pass
    assert client.calls == 1


def test_chat_empty_answer_becomes_unknown_and_is_not_cached(tmp_path):
    _reset_stats()
    client = ScriptedClient([_completion("")])
    cache = llm_utils.ResponseCache(tmp_path / "c.db")
    assert llm_utils.chat(client, "m", "s", "u", cache=cache) == "unknown"
    assert llm_utils.STATS["empty"] == 1
    assert cache.get(llm_utils.ResponseCache.key("m", "s", "u")) is None


def test_chat_doubles_budget_when_reasoning_eats_tokens():
    _reset_stats()
    client = ScriptedClient([_completion("", finish="length"), _completion("answer")])
    assert llm_utils.chat(client, "m", "s", "u") == "answer"
    assert llm_utils.STATS["retries"] == 1


# ------------------------------------------------------------------ facade
class FakeRetriever:
    def __init__(self, user_id="x"):
        self.items = []

    def add_memory(self, text, metadata=None):
        self.items.append(text)

    def retrieve(self, query, k=3):
        return self.items[:k], [0.9, 0.5, 0.4][: len(self.items[:k])]


class FakeEmbedder:
    def encode(self, texts, convert_to_numpy=True, normalize_embeddings=False):
        import zlib
        return np.array([np.random.default_rng(zlib.crc32(t.encode())).normal(size=32) for t in texts])


class SupportClient:
    def __init__(self):
        def create(**kw):
            prompt = kw["messages"][1]["content"]
            return _completion("7 May 2023" if "went to a support group" in prompt else "unknown")
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=create))


def _facade(monkeypatch, **kw):
    real = trustmem.ProvenanceScorerV2
    monkeypatch.setattr(trustmem, "MemoryRetriever", FakeRetriever)
    monkeypatch.setattr(trustmem, "make_client", lambda: SupportClient())
    monkeypatch.setattr(trustmem, "ProvenanceScorerV2",
                        lambda client, cache=None: real(client=client, embedder=FakeEmbedder(), cache=cache))
    return trustmem.TrustMem(audit=False, use_cache=False, **kw)


def test_facade_answers_with_ranked_sources(monkeypatch):
    tm = _facade(monkeypatch)
    tm.add("Caroline went to a support group on 7 May 2023.")
    tm.add("Bob has a dog.")
    out = tm.ask("When did Caroline go to the support group?")
    assert not out.abstained and out.answer == "7 May 2023"
    assert out.sources[0]["text"].startswith("Caroline")


def test_facade_abstains_with_standard_text(monkeypatch):
    tm = _facade(monkeypatch)
    tm.add("Bob has a dog.")
    out = tm.ask("When did Caroline go to the support group?")
    assert out.abstained and out.answer == trustmem.ABSTAIN_TEXT


def test_facade_threshold_gate(monkeypatch):
    tm = _facade(monkeypatch, tau=10.0)  # unreachable threshold -> always abstain
    tm.add("Caroline went to a support group on 7 May 2023.")
    out = tm.ask("When did Caroline go to the support group?")
    assert out.abstained and out.answer == trustmem.ABSTAIN_TEXT and "below trust threshold" in out.reason