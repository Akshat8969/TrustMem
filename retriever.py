"""Local memory retrieval for TrustMem.

mem0 stores facts in Chroma and embeds them with a local MiniLM model.
Groq is configured as the extraction LLM; sanity-check facts are stored
verbatim (infer=False) so provenance scores attach to the original text.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from mem0 import Memory

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

CHROMA_PATH = ROOT / "chroma_db"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_USER_ID = "trustmem"


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing {name}. Set it in {ROOT / '.env'}.")
    return value


def _llm_config() -> dict[str, Any]:
    """mem0's own LLM. Unused for infer=False adds, but mem0 still builds it on start-up."""
    if os.getenv("LLM_PROVIDER", "groq").strip().lower() == "ollama":
        return {
            "provider": "ollama",
            "config": {
                "model": _require_env("LLM_MODEL"),
                "temperature": 0,
                "ollama_base_url": os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            },
        }
    return {
        "provider": "groq",
        "config": {
            "model": _require_env("GROQ_MODEL"),
            "api_key": _require_env("GROQ_API_KEY"),
            "temperature": 0,
        },
    }


def build_config() -> dict[str, Any]:
    """mem0 config: Groq or Ollama LLM (LLM_PROVIDER), Hugging Face MiniLM, local Chroma."""
    return {
        "llm": _llm_config(),
        "embedder": {
            "provider": "huggingface",
            "config": {
                "model": EMBED_MODEL,
            },
        },
        "vector_store": {
            "provider": "chroma",
            "config": {
                "collection_name": "trustmem",
                "path": str(CHROMA_PATH),
            },
        },
    }


class MemoryRetriever:
    """Add facts and return the top-k texts with similarity weights w(m_i)."""

    def __init__(self, user_id: str = DEFAULT_USER_ID, memory: Memory | None = None):
        self.user_id = user_id
        self.memory = memory if memory is not None else Memory.from_config(build_config())

    def add_memory(
        self,
        text: str,
        *,
        user_id: str | None = None,
        metadata: dict[str, Any] | None = None,
        infer: bool = False,
    ) -> dict[str, Any]:
        """Store one memory. infer=False keeps the supplied text unchanged."""
        if not text or not text.strip():
            raise ValueError("add_memory requires non-empty text.")
        return self.memory.add(
            text.strip(),
            user_id=user_id or self.user_id,
            metadata=metadata,
            infer=infer,
        )

    def clear(self, user_id: str | None = None) -> dict[str, Any]:
        return self.memory.delete_all(user_id=user_id or self.user_id)

    def retrieve(self, query: str, k: int = 3) -> tuple[list[str], list[float]]:
        """Return top-k memory texts and their similarity weights w(m_i)."""
        if k < 1:
            raise ValueError("k must be at least 1.")
        result = self.memory.search(
            query,
            top_k=k,
            filters={"user_id": self.user_id},
            threshold=0.0,
        )
        hits = result.get("results", [])[:k]
        texts = [str(hit.get("memory", "")) for hit in hits]
        weights = [float(hit.get("score") or 0.0) for hit in hits]
        return texts, weights
