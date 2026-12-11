"""Leave-one-out provenance scores for retrieved memories.

P(m_i) = sim(R, R without m_i)^-1 * w(m_i)

A memory that changes the full-context answer when removed gets a small
similarity and therefore a large provenance score. Near-zero and negative
cosine values are floored so the inverse stays finite.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
SIM_FLOOR = 1e-6

SYSTEM_PROMPT = (
    "Answer the question in one short sentence using only the memories provided. "
    "If the memories do not state the answer, reply with exactly: unknown. "
    "Do not add facts from outside the memories."
)


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing {name}. Set it in {ROOT / '.env'}.")
    return value


@dataclass
class ProvenanceResult:
    response: str
    scores: list[float]
    similarities: list[float] = field(default_factory=list)
    ablated_responses: list[str] = field(default_factory=list)
    latency_overhead_s: float = 0.0


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = float(np.linalg.norm(left))
    right_norm = float(np.linalg.norm(right))
    if left_norm <= SIM_FLOOR or right_norm <= SIM_FLOOR:
        return 0.0
    return float(np.dot(left, right) / (left_norm * right_norm))


def inverse_similarity(similarity: float) -> float:
    """1 / sim, with non-finite, negative, and near-zero values floored."""
    if not math.isfinite(similarity) or similarity <= SIM_FLOOR:
        similarity = SIM_FLOOR
    return 1.0 / similarity


def _memory_block(memories: list[str]) -> str:
    if not memories:
        return "(no memories)"
    return "\n".join(f"{index}. {text}" for index, text in enumerate(memories, start=1))


def build_prompt(query: str, memories: list[str]) -> str:
    return f"Memories:\n{_memory_block(memories)}\n\nQuestion: {query}"


class ProvenanceScorer:
    """Full-context answer R, then one ablation response per retrieved memory."""

    def __init__(self, client: OpenAI | None = None, embedder: SentenceTransformer | None = None):
        self.model = _require_env("GROQ_MODEL")
        self.client = client or OpenAI(
            api_key=_require_env("GROQ_API_KEY"),
            base_url=GROQ_BASE_URL,
        )
        self.embedder = embedder or SentenceTransformer("all-MiniLM-L6-v2")

    def _complete(self, prompt: str) -> str:
        completion = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            max_tokens=512,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        message = completion.choices[0].message
        text = (message.content or "").strip()
        if text:
            return text
        reasoning = getattr(message, "reasoning", None)
        if isinstance(reasoning, str) and reasoning.strip():
            return reasoning.strip()
        return "unknown"

    def score(self, query: str, memories: list[str], weights: list[float]) -> ProvenanceResult:
        """Compute P(m_i) for each retrieved memory. Returns R and the scores."""
        started = time.perf_counter()
        aligned_weights = list(weights[: len(memories)])
        if len(aligned_weights) < len(memories):
            aligned_weights.extend([0.0] * (len(memories) - len(aligned_weights)))

        response = self._complete(build_prompt(query, memories))
        ablated: list[str] = []
        for index in range(len(memories)):
            held_out = memories[:index] + memories[index + 1 :]
            ablated.append(self._complete(build_prompt(query, held_out)))

        texts = [response, *ablated] if ablated else [response]
        vectors = self.embedder.encode(texts, convert_to_numpy=True)
        full_vector = np.asarray(vectors[0], dtype=np.float64)

        similarities: list[float] = []
        scores: list[float] = []
        for offset, weight in enumerate(aligned_weights):
            ablated_vector = np.asarray(vectors[offset + 1], dtype=np.float64)
            similarity = cosine_similarity(full_vector, ablated_vector)
            similarities.append(similarity)
            scores.append(inverse_similarity(similarity) * float(weight))

        return ProvenanceResult(
            response=response,
            scores=scores,
            similarities=similarities,
            ablated_responses=ablated,
            latency_overhead_s=time.perf_counter() - started,
        )
