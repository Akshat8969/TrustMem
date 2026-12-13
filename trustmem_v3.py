"""TrustMem v3 facade: the v3 benchmark pipeline, usable for single questions.

trustmem.py is unchanged and still works. This module adds the same steps that
evaluate_v3.py measures: wide retrieval, cross-encoder re-ranking, one rescue retry
and the trust gate saved in results/v3/config_v3.json.

    tm = TrustMemV3()
    tm.add("Caroline went to an LGBTQ support group on 7 May 2023.")
    print(tm.ask("When did Caroline go to the support group?").answer)

In the audit files (results/audit_v3.*) the "provenance_scores" column holds the
cross-encoder re-rank scores, not leave-one-out scores.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from improved_pipeline import RERANK_MODEL, V3_SIGNALS, ImprovedPipeline, _sigmoid, grounding
from llm_utils import ResponseCache, make_client
from logger import AuditLogger
from retriever import MemoryRetriever
from trust_metrics import is_abstention

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "results" / "v3" / "config_v3.json"
AUDIT_DB = ROOT / "results" / "audit_v3.db"
AUDIT_JSONL = ROOT / "results" / "audit_v3.jsonl"
ABSTAIN_TEXT = "I do not have enough information."


@dataclass
class Source:
    text: str
    rerank_score: float
    overlap: float  # share of the answer's content words found in this memory


@dataclass
class TrustAnswerV3:
    answer: str
    abstained: bool
    reason: str
    model_answer: str  # what the model said before the gate
    rescued: bool
    signals: dict[str, float] = field(default_factory=dict)
    sources: list[Source] = field(default_factory=list)  # memories the model saw, best first
    latency_ms: float = 0.0


def load_gate(path: Path | str = CONFIG_PATH) -> tuple[str | None, float | None]:
    """Return (signal, tau) chosen by evaluate_v3.py, or (None, None) for no gate."""
    path = Path(path)
    if not path.exists():
        return None, None
    config = json.loads(path.read_text(encoding="utf-8-sig"))
    signal, tau = config.get("signal"), config.get("tau")
    if signal not in V3_SIGNALS or tau is None:
        return None, None
    return signal, float(tau)


class TrustMemV3:
    def __init__(self, user_id: str = "trustmem_v3", *, config_path: Path | str = CONFIG_PATH,
                 audit: bool = True, use_cache: bool = True,
                 retriever: Any = None, client: Any = None, reranker: Any = None):
        self.signal, self.tau = load_gate(config_path)
        self.retriever = retriever if retriever is not None else MemoryRetriever(user_id=user_id)
        if reranker is None:
            from sentence_transformers import CrossEncoder

            reranker = CrossEncoder(RERANK_MODEL)
        self.pipeline = ImprovedPipeline(client if client is not None else make_client(), reranker,
                                         cache=ResponseCache() if use_cache else None)
        self.audit = AuditLogger(AUDIT_DB, AUDIT_JSONL) if audit else None

    def add(self, text: str, metadata: dict[str, Any] | None = None) -> None:
        self.retriever.add_memory(text, metadata=metadata)

    def clear(self) -> None:
        """Delete every memory stored under this user id."""
        self.retriever.clear()

    def ask(self, question: str) -> TrustAnswerV3:
        if not question or not question.strip():
            raise ValueError("ask requires a non-empty question.")
        question = question.strip()
        started = time.perf_counter()
        pipe = self.pipeline

        # Same steps as ImprovedPipeline.run, without its extra "raw baseline" LLM call.
        raw_texts, raw_weights = self.retriever.retrieve(question, k=pipe.pool)
        weight_of: dict[str, float] = {}
        for text, weight in zip(raw_texts, raw_weights):
            weight_of.setdefault(text, weight)

        if not weight_of:  # nothing stored: no reason to call the model
            return TrustAnswerV3(ABSTAIN_TEXT, True, "no memories stored for this user", "", False,
                                 latency_ms=(time.perf_counter() - started) * 1000.0)

        ranked, scores = pipe.rerank(question, list(weight_of))
        context = ranked[: pipe.ctx]
        model_answer = pipe._answer(question, context)
        rescued = False
        if is_abstention(model_answer) and scores[0] > pipe.rescue_tau and len(ranked) > pipe.ctx:
            wider = ranked[: pipe.rescue_ctx]
            retry = pipe._answer(question, wider)
            if not is_abstention(retry):
                model_answer, context, rescued = retry, wider, True

        ground = grounding(model_answer, context)
        signals = {
            "rerank_top": scores[0],
            "top_weight": max(weight_of.values()),
            "grounding": ground,
            "grounded_rerank": ground * _sigmoid(scores[0]),
        }

        if is_abstention(model_answer):
            answer, abstained, reason = ABSTAIN_TEXT, True, "model found no answer in memory"
        elif self.signal and signals[self.signal] < self.tau:
            answer, abstained = ABSTAIN_TEXT, True
            reason = f"{self.signal}={signals[self.signal]:.3f} below trust threshold {self.tau:.3f}"
        else:
            answer, abstained = model_answer, False
            reason = "passed trust gate" if self.signal else "answered; no trust gate configured"

        sources = [Source(text, score, grounding(model_answer, [text]) if not is_abstention(model_answer) else 0.0)
                   for text, score in zip(context, scores)]
        latency_ms = (time.perf_counter() - started) * 1000.0
        if self.audit:
            self.audit.log(query=question, retrieved_chunks=context,
                           weights=[weight_of[t] for t in context],
                           provenance_scores=scores[: len(context)], response=answer,
                           latency_overhead_s=latency_ms / 1000.0)
        return TrustAnswerV3(answer, abstained, reason, model_answer, rescued, signals, sources, latency_ms)