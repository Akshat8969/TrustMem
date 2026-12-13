"""TrustMem facade: ask a question, get an answer, its sources, and a trust decision.

    tm = TrustMem(tau=0.12, signal="support")   # tau/signal from results/v2/run_config_v2.json
    tm.add("Caroline went to an LGBTQ support group on 7 May 2023.")
    print(tm.ask("When did Caroline go to the support group?"))
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from llm_utils import ResponseCache, make_client
from logger import AuditLogger
from provenance_v2 import ProvenanceScorerV2
from retriever import MemoryRetriever

ABSTAIN_TEXT = "I do not have enough information."


@dataclass
class TrustAnswer:
    answer: str
    abstained: bool
    reason: str
    sources: list[dict[str, Any]] = field(default_factory=list)  # ranked by influence * weight
    latency_ms: float = 0.0


class TrustMem:
    def __init__(self, user_id: str = "trustmem", k: int = 3, tau: float | None = None,
                 signal: str = "support", audit: bool = True, use_cache: bool = True):
        self.k, self.tau, self.signal = k, tau, signal
        self.retriever = MemoryRetriever(user_id=user_id)
        self.scorer = ProvenanceScorerV2(client=make_client(), cache=ResponseCache() if use_cache else None)
        self.audit = AuditLogger() if audit else None

    def add(self, text: str, metadata: dict[str, Any] | None = None) -> None:
        self.retriever.add_memory(text, metadata=metadata)

    def ask(self, query: str) -> TrustAnswer:
        texts, weights = self.retriever.retrieve(query, k=self.k)
        res = self.scorer.score(query, texts, weights)
        sources = sorted(
            ({"text": t, "weight": w, "influence": i, "share": s}
             for t, w, i, s in zip(texts, weights, res.influence, res.normalized)),
            key=lambda x: x["influence"] * x["weight"], reverse=True,
        )
        value = getattr(res, self.signal)
        if res.abstained:
            answer, abstained, reason = ABSTAIN_TEXT, True, "model found no answer in memory"
        elif self.tau is not None and value < self.tau:
            answer, abstained = ABSTAIN_TEXT, True
            reason = f"{self.signal}={value:.3f} below trust threshold {self.tau:.3f}"
        else:
            answer, abstained, reason = res.response, False, "supported by retrieved memories"
        if self.audit:
            self.audit.log(query=query, retrieved_chunks=texts, weights=weights,
                           provenance_scores=res.scores, response=answer,
                           latency_overhead_s=res.latency_overhead_s)
        return TrustAnswer(answer, abstained, reason, sources, res.latency_overhead_s * 1000.0)