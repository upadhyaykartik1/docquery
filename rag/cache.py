"""Answer cache stored in Postgres.

Why Postgres and not a Python dict? On Vercel, requests may run on different
short-lived instances, so in-memory caches are lost or split. A table is shared
by every instance. A repeat question skips both the embedding call and the LLM
call, which cuts latency from seconds to milliseconds and saves API quota.
"""
import hashlib
import json
import re

from rag.db import connect


def normalize(question: str) -> str:
    """'  What is RAG? ' and 'what is rag' should hit the same cache entry."""
    q = question.lower().strip()
    q = re.sub(r"[^\w\s]", "", q)
    return re.sub(r"\s+", " ", q)


def cache_key(question: str, namespace: str, k: int, mode: str) -> str:
    raw = f"{namespace}|{k}|{mode}|{normalize(question)}"
    return hashlib.sha256(raw.encode()).hexdigest()


def get(key: str) -> dict | None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute("UPDATE qa_cache SET hits = hits + 1 WHERE key = %s RETURNING response", (key,))
        row = cur.fetchone()
        if row is None:
            _bump(cur, "cache_misses")
            return None
        return row[0]


def put(key: str, question: str, namespace: str, response: dict) -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO qa_cache (key, namespace, question, response) VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (key) DO NOTHING",
            (key, namespace, question, json.dumps(response)),
        )


def clear(namespace: str = "default") -> int:
    """Delete all cached answers for a namespace; returns how many were removed."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM qa_cache WHERE namespace = %s", (namespace,))
        return cur.rowcount


def stats() -> dict:
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT COALESCE(SUM(hits), 0), COUNT(*) FROM qa_cache")
        hits, entries = cur.fetchone()
        cur.execute("SELECT value FROM counters WHERE name = 'cache_misses'")
        row = cur.fetchone()
        misses = row[0] if row else 0
    total = hits + misses
    return {"cache_entries": entries, "cache_hits": int(hits), "cache_misses": int(misses),
            "hit_rate": round(hits / total, 3) if total else 0.0}


def _bump(cur, name: str) -> None:
    cur.execute(
        "INSERT INTO counters (name, value) VALUES (%s, 1) "
        "ON CONFLICT (name) DO UPDATE SET value = counters.value + 1",
        (name,),
    )
