"""Three-query sanity check for TrustMem.

Sample facts follow the two source schemas:
- LoCoMo (locomo10.json): conversation turns, session observations, and qa pairs
  such as Caroline's LGBTQ support-group date.
- HaluMem: memory_points.memory_content plus questions/evidence, including
  Martin Mark's career-change and extreme-sports memories.
"""

from __future__ import annotations

from llm_utils import ResponseCache, make_client
from logger import AuditLogger
from provenance_v2 import ProvenanceScorerV2
from retriever import MemoryRetriever

# Dedicated id: retriever.clear() below deletes every memory stored under this id, so it must
# not be the default "trustmem" id used by the TrustMem facade.
SANITY_USER_ID = "sanity_check"

# Short facts shaped like LoCoMo observations and HaluMem memory_content.
SAMPLE_FACTS = [
    {
        "text": "Caroline went to an LGBTQ support group on 7 May 2023.",
        "metadata": {"source": "locomo", "sample_id": "conv-26", "kind": "qa"},
    },
    {
        "text": "Melanie celebrated her daughter's birthday on the night of 13 August 2023.",
        "metadata": {"source": "locomo", "sample_id": "conv-26", "kind": "session_summary"},
    },
    {
        "text": "Caroline joined a mentorship program for LGBTQ youth and finds it rewarding.",
        "metadata": {"source": "locomo", "sample_id": "conv-26", "kind": "session_summary"},
    },
    {
        "text": (
            "Martin Mark is considering a career change due to the impact of his "
            "current role as a director at Huaxin Consulting on his mental health."
        ),
        "metadata": {"source": "halumem", "memory_type": "Event Memory"},
    },
    {
        "text": (
            "Martin has developed a newfound appreciation for extreme sports and "
            "might try other extreme sports after April 10, 2026."
        ),
        "metadata": {"source": "halumem", "memory_type": "Persona Memory"},
    },
    {
        "text": "Caroline applied to adoption agencies and received a response from one of them.",
        "metadata": {"source": "locomo", "sample_id": "conv-26", "kind": "session_summary"},
    },
]

QUERIES = [
    "When did Caroline go to the LGBTQ support group?",
    "Why is Martin Mark considering a career change?",
    "What new physical activity might Martin try after April 10, 2026?",
]


def _print_ranked(query: str, response: str, chunks: list[str], weights: list[float], scores: list[float], latency_ms: float) -> None:
    print("=" * 72)
    print(f"Query: {query}")
    print(f"Response R: {response}")
    print(f"Provenance latency: {latency_ms:.1f} ms")
    ranked = sorted(
        zip(scores, weights, chunks),
        key=lambda item: item[0],
        reverse=True,
    )
    print("Ranked provenance scores P(m_i):")
    if not ranked:
        print("  (no memories retrieved)")
        return
    for rank, (score, weight, text) in enumerate(ranked, start=1):
        print(f"  {rank}. P={score:.4f}  w={weight:.4f}  {text}")


def main() -> None:
    retriever = MemoryRetriever(user_id=SANITY_USER_ID)
    scorer = ProvenanceScorerV2(client=make_client(), cache=ResponseCache())
    audit = AuditLogger()

    retriever.clear()
    for fact in SAMPLE_FACTS:
        retriever.add_memory(fact["text"], metadata=fact["metadata"])

    for query in QUERIES:
        chunks, weights = retriever.retrieve(query, k=3)
        result = scorer.score(query, chunks, weights)
        audit.log(
            query=query,
            retrieved_chunks=chunks,
            weights=weights,
            provenance_scores=result.scores,
            response=result.response,
            latency_overhead_s=result.latency_overhead_s,
        )
        _print_ranked(
            query,
            result.response,
            chunks,
            weights,
            result.scores,
            result.latency_overhead_s * 1000.0,
        )

    print("=" * 72)
    print(f"Audit SQLite: {audit.db_path}")
    print(f"Audit JSONL:  {audit.jsonl_path}")


if __name__ == "__main__":
    main()