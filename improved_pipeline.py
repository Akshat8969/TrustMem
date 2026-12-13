"""TrustMem v3 pipeline: better retrieval + adaptive rescue + grounding signals.

Why (from the v2 benchmark):
* LoCoMo Hit@3 was only 0.38: the right memory is usually NOT in the 3 memories
  the LLM sees, so it (correctly) says "unknown" -> 42% "missed" answers.
* Leave-one-out influence had AUROC ~0.49 (chance) at detecting bad answers and
  cost ~4 extra LLM calls per question.

What this does instead (about 1-2 LLM calls per question):
1. Retrieve a wide candidate pool (default 30) with the existing mem0 retriever.
2. Re-rank the pool with a cross-encoder (reads question + memory together).
3. Answer from the top-N re-ranked memories (default 5).
4. If the model abstains but the best memory is clearly relevant, retry once with
   a wider context (default 10)  -> fewer missed answers.
5. Compute trust signals (rerank score, retrieval weight, answer grounding) that the
   evaluation uses to gate risky answers.

The "raw" baseline answer (top-3 by retrieval order, original prompt) is computed
in the same pass, so both systems are compared on identical questions.
"""

from __future__ import annotations

import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

from llm_utils import ResponseCache, chat
from provenance import SYSTEM_PROMPT, build_prompt
from trust_metrics import is_abstention

RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
V3_SIGNALS = ("rerank_top", "top_weight", "grounding", "grounded_rerank")

_STOP = {
    "the", "and", "for", "are", "was", "were", "has", "have", "had", "his", "her", "their", "its",
    "with", "that", "this", "from", "into", "about", "after", "before", "been", "being", "which",
    "who", "whom", "what", "when", "where", "why", "how", "does", "did", "not", "but", "can",
    "could", "would", "should", "may", "might", "will", "than", "then", "there", "they", "them",
    "she", "him", "you", "your", "our", "out", "all", "any", "some", "also", "such", "only",
}


def _tokens(text: str) -> set[str]:
    words = re.sub(r"[^a-z0-9\s]", " ", str(text).lower()).split()
    return {w for w in words if (len(w) > 2 or w.isdigit()) and w not in _STOP}


def grounding(answer: str, context: list[str]) -> float:
    """Share of the answer's content words that appear in the memories it was given."""
    answer_tokens = _tokens(answer)
    if not answer_tokens:
        return 0.0
    context_tokens = _tokens(" ".join(context))
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


@dataclass
class PipelineOutput:
    baseline_answer: str
    answer: str
    rescued: bool
    signals: dict[str, float]
    context: list[str]
    baseline_order: list[str] = field(default_factory=list)  # candidates, retriever order
    reranked: list[str] = field(default_factory=list)        # candidates, reranker order
    improved_ms: float = 0.0


class ImprovedPipeline:
    def __init__(self, client: Any, reranker: Any, *, model: str | None = None,
                 cache: ResponseCache | None = None, pool: int = 30, ctx: int = 5,
                 rescue_ctx: int = 10, rescue_tau: float = 0.0):
        self.client = client
        self.reranker = reranker
        self.model = model or os.getenv("LLM_MODEL") or os.getenv("GROQ_MODEL")
        if not self.model:
            raise RuntimeError("Missing LLM_MODEL (or GROQ_MODEL). Set it in .env.")
        self.cache = cache
        self.pool = max(pool, ctx)
        self.ctx = ctx
        self.rescue_ctx = max(rescue_ctx, ctx)
        self.rescue_tau = rescue_tau

    def _answer(self, question: str, memories: list[str]) -> str:
        return chat(self.client, self.model, SYSTEM_PROMPT, build_prompt(question, memories), cache=self.cache)

    def rerank(self, question: str, texts: list[str]) -> tuple[list[str], list[float]]:
        if not texts:
            return [], []
        scores = [float(s) for s in self.reranker.predict([(question, t) for t in texts])]
        order = sorted(range(len(texts)), key=lambda i: -scores[i])
        return [texts[i] for i in order], [scores[i] for i in order]

    def run(self, retriever: Any, question: str) -> PipelineOutput:
        raw_texts, raw_weights = retriever.retrieve(question, k=self.pool)
        seen: set[str] = set()
        texts, weights = [], []
        for text, weight in zip(raw_texts, raw_weights):  # drop exact duplicates, keep order
            if text not in seen:
                seen.add(text)
                texts.append(text)
                weights.append(weight)

        baseline_answer = self._answer(question, texts[:3])  # identical to the v2 "raw" call

        started = time.perf_counter()
        ranked, rank_scores = self.rerank(question, texts)
        context = ranked[: self.ctx]
        answer = self._answer(question, context)
        rescued = False
        if (is_abstention(answer) and rank_scores and rank_scores[0] > self.rescue_tau
                and len(ranked) > self.ctx):
            wider = ranked[: self.rescue_ctx]
            retry = self._answer(question, wider)
            if not is_abstention(retry):
                answer, context, rescued = retry, wider, True

        top_rerank = rank_scores[0] if rank_scores else -10.0
        ground = grounding(answer, context)
        signals = {
            "rerank_top": top_rerank,
            "top_weight": max(weights) if weights else 0.0,
            "grounding": ground,
            "grounded_rerank": ground * _sigmoid(top_rerank),
        }
        return PipelineOutput(
            baseline_answer=baseline_answer, answer=answer, rescued=rescued, signals=signals,
            context=context, baseline_order=texts, reranked=ranked,
            improved_ms=(time.perf_counter() - started) * 1000.0,
        )