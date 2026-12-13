"""Improved provenance scoring (extends provenance.py without changing it).

Problems in the original scorer that this fixes:
* P = sim^-1 * w with a 1e-6 floor can reach ~1e6, and evaluate.py's fallback
  clips sim at 0.05 -> 41/50 questions saturated at the same value (16.4512),
  so the score carried almost no information.
  -> bounded 'influence' = 1 - sim in [0, 1], plus a per-query normalised share.
* Ablation calls ran sequentially (k+1 LLM calls, ~6.7 s mean).
  -> parallel ablation + on-disk response cache.
* Scores were returned in a different order than the memories in the
  evaluation fallback (sorted), breaking memory <-> score alignment.
  -> scores always aligned with the input memories.
* When content was empty, provenance.py returned the model's hidden reasoning
  as the answer. -> llm_utils.chat never does this.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
from openai import OpenAI
from sentence_transformers import SentenceTransformer

from llm_utils import ResponseCache, chat
from provenance import (
    ProvenanceResult,
    ProvenanceScorer,
    SYSTEM_PROMPT,
    build_prompt,
    cosine_similarity,
)
from trust_metrics import is_abstention

LEGACY_SIM_FLOOR = 0.05  # bounds the original sim^-1 formula at 20 * w


@dataclass
class ProvenanceResultV2(ProvenanceResult):
    influence: list[float] = field(default_factory=list)    # 1 - sim(R, R_-i), in [0, 1]
    normalized: list[float] = field(default_factory=list)   # share of total influence*w
    top_weight: float = 0.0                                  # best retrieval similarity
    top_influence: float = 0.0
    support: float = 0.0                                     # max_i influence_i * w_i
    legacy_top_p: float = 0.0                                # bounded original P(m_i)
    abstained: bool = False
    full_prompt_memories: list[str] = field(default_factory=list)


class ProvenanceScorerV2(ProvenanceScorer):
    """Leave-one-out provenance with parallel ablation and caching."""

    def __init__(
        self,
        client: OpenAI | None = None,
        embedder: SentenceTransformer | None = None,
        *,
        max_workers: int = 4,
        cache: ResponseCache | None = None,
    ):
        super().__init__(client=client, embedder=embedder)
        self.max_workers = max(1, max_workers)
        self.cache = cache

    def _complete(self, prompt: str) -> str:  # override: robust, cached, no reasoning leakage
        return chat(self.client, self.model, SYSTEM_PROMPT, prompt, cache=self.cache)

    def score(self, query: str, memories: list[str], weights: list[float]) -> ProvenanceResultV2:
        started = time.perf_counter()
        aligned = list(weights[: len(memories)])
        aligned.extend([0.0] * (len(memories) - len(aligned)))

        prompts = [build_prompt(query, memories)]
        prompts += [build_prompt(query, memories[:i] + memories[i + 1:]) for i in range(len(memories))]
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            outputs = list(pool.map(self._complete, prompts))
        response, ablated = outputs[0], outputs[1:]

        vectors = self.embedder.encode(outputs, convert_to_numpy=True)
        full_vec = np.asarray(vectors[0], dtype=np.float64)

        sims, influence, legacy = [], [], []
        for i, weight in enumerate(aligned):
            if ablated[i] == response:
                sim = 1.0  # identical text: removing m_i changed nothing
            else:
                sim = cosine_similarity(full_vec, np.asarray(vectors[i + 1], dtype=np.float64))
            sims.append(sim)
            influence.append(float(min(1.0, max(0.0, 1.0 - sim))))
            legacy.append((1.0 / max(sim, LEGACY_SIM_FLOOR)) * float(weight))

        contrib = [inf * float(w) for inf, w in zip(influence, aligned)]
        total = sum(contrib)
        normalized = [c / total for c in contrib] if total > 0 else [0.0] * len(contrib)

        return ProvenanceResultV2(
            response=response,
            scores=legacy,
            similarities=sims,
            ablated_responses=ablated,
            latency_overhead_s=time.perf_counter() - started,
            influence=influence,
            normalized=normalized,
            top_weight=max(aligned) if aligned else 0.0,
            top_influence=max(influence) if influence else 0.0,
            support=max(contrib) if contrib else 0.0,
            legacy_top_p=max(legacy) if legacy else 0.0,
            abstained=is_abstention(response),
            full_prompt_memories=list(memories),
        )