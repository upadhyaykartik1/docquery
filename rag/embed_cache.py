"""Embedding cache: never pay for the same embedding twice.

Every chunk's embedding is saved the moment it comes back from the API, keyed by
a hash of (embedding model + chunk text). Re-indexing the same text, whether it's
a retry after a rate limit, a re-upload or an evaluation run, reuses saved
embeddings and only calls the API for what's missing. That makes large PDFs
resumable: if the free tier cuts off at chunk 250 of 300, the next upload only
embeds the last 50.
"""
import hashlib
import json
import time

from rag import config, llm
from rag.db import connect, to_vector


def text_hash(text: str, model: str) -> str:
    return hashlib.sha256(f"{model}\n{text}".encode("utf-8")).hexdigest()


def embed_with_cache(texts, lookup, store, embed_fn, batch_size, pause_s, sleep=time.sleep):
    """Return one vector per text, calling embed_fn only for texts not already cached.

    Pure logic (no database or network) so it can be unit-tested:
      lookup(hashes) -> {hash: vector} for hashes already saved
      store(pairs)   -> save [(hash, vector), ...]; called after EVERY batch, so progress survives a failure
      embed_fn(texts) -> vectors from the API
    Raises llm.RateLimited with a progress message if the API keeps refusing.
    """
    hashes = [text_hash(t, config.EMBED_MODEL) for t in texts]
    found = lookup(sorted(set(hashes)))
    missing = []                                      # (hash, text), deduplicated, in order
    seen = set(found)
    for h, t in zip(hashes, texts):
        if h not in seen:
            missing.append((h, t))
            seen.add(h)

    done = 0
    for i in range(0, len(missing), batch_size):
        if i > 0:
            sleep(pause_s)                            # stay under per-minute limits
        batch = missing[i:i + batch_size]
        try:
            vectors = embed_fn([t for _, t in batch])
        except llm.RateLimited as e:
            total_needed = len(missing)
            saved_now = len(set(hashes)) - total_needed + done
            raise llm.RateLimited(
                f"{e} Progress: {saved_now} of {len(set(hashes))} unique chunks embedded so far; "
                "re-upload the same PDF after the quota resets to continue from there."
            ) from e
        pairs = list(zip([h for h, _ in batch], vectors))
        store(pairs)
        found.update(pairs)
        done += len(batch)

    return [found[h] for h in hashes], {"reused": len(set(hashes)) - len(missing), "embedded": len(missing)}


# ---------------------------------------------------------------- database-backed helpers
_TABLE_READY = False
_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS embedding_cache (
    hash        TEXT PRIMARY KEY,
    model       TEXT NOT NULL,
    embedding   vector NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
)"""


def _ensure_table() -> None:
    """Create the cache table if setup_db wasn't re-run after upgrading. Runs once per process."""
    global _TABLE_READY
    if not _TABLE_READY:
        with connect() as conn:
            conn.execute(_CREATE_TABLE)
        _TABLE_READY = True


def _lookup(hashes: list[str]) -> dict:
    if not hashes:
        return {}
    _ensure_table()
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT hash, embedding::text FROM embedding_cache WHERE hash = ANY(%s)", (hashes,))
        return {h: json.loads(v) for h, v in cur.fetchall()}


def _store(pairs: list[tuple[str, list[float]]]) -> None:
    # Its own short transaction, committed immediately, so a later failure can't undo it.
    with connect() as conn, conn.cursor() as cur:
        cur.executemany(
            "INSERT INTO embedding_cache (hash, model, embedding) VALUES (%s, %s, %s::vector) "
            "ON CONFLICT (hash) DO NOTHING",
            [(h, config.EMBED_MODEL, to_vector(v)) for h, v in pairs],
        )


def embed_texts(texts: list[str]) -> tuple[list[list[float]], dict]:
    """Embed texts through the cache. Returns (vectors, {"reused": n, "embedded": m})."""
    return embed_with_cache(texts, _lookup, _store, llm.embed, llm.EMBED_BATCH, llm.EMBED_PAUSE_S)
