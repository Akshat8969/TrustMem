"""Robust LLM access for TrustMem (new module; does not modify provenance.py).

Fixes three problems seen in the original run:
1. Reasoning models (e.g. gpt-oss-20b on Groq) spend max_tokens on hidden
   reasoning and return an EMPTY answer. 44/50 responses in
   results/halumem_detailed.csv were empty for this reason.
   -> low reasoning effort, larger token budget, automatic retry with more tokens.
2. Rate limits -> exponential backoff.
3. Re-running the benchmark re-pays for every call -> on-disk response cache.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_CACHE = ROOT / "results" / "llm_cache.db"

# Shared counters so the evaluation can report how many calls were empty/cached.
STATS = {"calls": 0, "cache_hits": 0, "empty": 0, "retries": 0}
_STATS_LOCK = threading.Lock()


def _bump(name: str, amount: int = 1) -> None:
    with _STATS_LOCK:
        STATS[name] += amount


DEFAULT_OLLAMA_URL = "http://localhost:11434"


def llm_provider() -> str:
    """'groq' (default) or 'ollama', chosen with LLM_PROVIDER in .env."""
    return os.getenv("LLM_PROVIDER", "groq").strip().lower()


def ollama_url() -> str:
    return os.getenv("OLLAMA_BASE_URL", DEFAULT_OLLAMA_URL).rstrip("/")


def llm_model() -> str | None:
    """Model name: LLM_MODEL if set, otherwise the older GROQ_MODEL."""
    return os.getenv("LLM_MODEL") or os.getenv("GROQ_MODEL")


def make_client() -> OpenAI:
    if llm_provider() == "ollama":
        # Ollama exposes an OpenAI-compatible API under /v1; the key is ignored but must be non-empty.
        return OpenAI(api_key="ollama", base_url=f"{ollama_url()}/v1")
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError(f"Missing GROQ_API_KEY. Set it in {ROOT / '.env'}.")
    return OpenAI(api_key=key, base_url=GROQ_BASE_URL)


class ResponseCache:
    """Tiny thread-safe SQLite cache keyed by (model, system, user)."""

    def __init__(self, path: Path | str = DEFAULT_CACHE):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
        self._conn.commit()

    @staticmethod
    def key(model: str, system: str, user: str) -> str:
        return hashlib.sha256(json.dumps([model, system, user]).encode("utf-8")).hexdigest()

    def get(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT v FROM cache WHERE k = ?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO cache (k, v) VALUES (?, ?)", (key, value))
            self._conn.commit()


_RETRYABLE_STATUS = {408, 409, 429, 500, 502, 503, 504}
_RETRYABLE_PATTERN = re.compile(
    r"\b429\b|rate[ _-]?limit|too many requests|overloaded|time[ -]?out|timed out|"
    r"temporarily unavailable|connection error|\b50[0234]\b"
)


def _is_rate_limit(message: str) -> bool:
    """True for transient provider errors worth retrying.

    The old check looked for the bare substrings "rate" and "limit", which also match
    unrelated errors ("generate", "unlimited") and made permanent errors retry for minutes.
    """
    return bool(_RETRYABLE_PATTERN.search(message.lower()))


def _is_retryable(exc: Exception) -> bool:
    return getattr(exc, "status_code", None) in _RETRYABLE_STATUS or _is_rate_limit(str(exc))


def chat(
    client: OpenAI,
    model: str,
    system: str,
    user: str,
    *,
    max_tokens: int = 1024,
    cache: ResponseCache | None = None,
    max_retries: int = 8,
) -> str:
    """Deterministic chat completion that never silently returns reasoning text.

    Returns the model's final answer. If the model still produces nothing,
    returns "unknown" (an abstention) and increments STATS["empty"] so the
    problem is visible instead of being scored as a hallucination.
    """
    cache_key = ResponseCache.key(model, system, user) if cache else None
    if cache and cache_key:
        hit = cache.get(cache_key)
        if hit is not None:
            _bump("cache_hits")
            return hit

    extra_body = {"reasoning_effort": "low"} if "gpt-oss" in model.lower() else None
    tokens = max_tokens
    delay = 3.0

    for attempt in range(max_retries):
        try:
            kwargs = dict(
                model=model,
                temperature=0,
                max_tokens=tokens,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            if extra_body:
                kwargs["extra_body"] = extra_body
            _bump("calls")
            completion = client.chat.completions.create(**kwargs)
            choice = completion.choices[0]
            text = (choice.message.content or "").strip()

            if not text and getattr(choice, "finish_reason", None) == "length" and tokens < 4096:
                tokens *= 2  # reasoning ate the budget; give it more room
                _bump("retries")
                continue
            if not text:
                _bump("empty")
                return "unknown"
            if cache and cache_key:
                cache.put(cache_key, text)
            return text
        except Exception as exc:  # noqa: BLE001 - provider errors vary
            message = str(exc).lower()
            if extra_body and "reasoning" in message:
                extra_body = None  # provider rejected the parameter
                continue
            if _is_retryable(exc) and attempt < max_retries - 1:
                _bump("retries")
                time.sleep(delay)
                delay = min(delay * 1.6, 30.0)
                continue
            raise
    _bump("empty")
    return "unknown"