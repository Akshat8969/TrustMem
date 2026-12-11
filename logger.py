"""Audit trail for TrustMem queries.

Each record stores the query, retrieved chunks, similarity weights w(m_i),
provenance scores P(m_i), the full-context response R, and provenance latency.
Rows go to SQLite (results/audit.db) and JSONL (results/audit.jsonl).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "results" / "audit.db"
DEFAULT_JSONL = ROOT / "results" / "audit.jsonl"

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    query TEXT NOT NULL,
    retrieved_chunks TEXT NOT NULL,
    weights TEXT NOT NULL,
    provenance_scores TEXT NOT NULL,
    response TEXT NOT NULL,
    latency_overhead_ms REAL NOT NULL
)
"""


class AuditLogger:
    def __init__(self, db_path: Path | str = DEFAULT_DB, jsonl_path: Path | str = DEFAULT_JSONL):
        self.db_path = Path(db_path)
        self.jsonl_path = Path(jsonl_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(_CREATE_SQL)
            connection.commit()

    def log(
        self,
        *,
        query: str,
        retrieved_chunks: list[str],
        weights: list[float],
        provenance_scores: list[float],
        response: str,
        latency_overhead_s: float,
    ) -> dict[str, Any]:
        record = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "query": query,
            "retrieved_chunks": retrieved_chunks,
            "weights": [float(value) for value in weights],
            "provenance_scores": [float(value) for value in provenance_scores],
            "response": response,
            "latency_overhead_ms": round(float(latency_overhead_s) * 1000.0, 3),
        }
        with sqlite3.connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO audit_log (
                    created_at, query, retrieved_chunks, weights,
                    provenance_scores, response, latency_overhead_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["created_at"],
                    record["query"],
                    json.dumps(record["retrieved_chunks"], ensure_ascii=False),
                    json.dumps(record["weights"]),
                    json.dumps(record["provenance_scores"]),
                    record["response"],
                    record["latency_overhead_ms"],
                ),
            )
            connection.commit()
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record
