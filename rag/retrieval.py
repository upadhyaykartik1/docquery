"""Find the chunks most relevant to a question.

Two ways to search, and a way to combine them:

- Vector search: compare the question's embedding with every chunk's
  embedding (cosine distance, pgvector's <=> operator). Good at meaning:
  "car" matches "automobile".
- Keyword search: Postgres full-text search (ts_rank). Good at exact terms:
  names, codes, rare words that embeddings blur.
- Hybrid: run both, then merge the two ranked lists with Reciprocal Rank
  Fusion (RRF). A chunk ranked high by either method rises to the top.
"""
from rag import config
from rag.db import connect, to_vector
from rag.llm import embed

RRF_K = 60   # standard constant from the original RRF paper; dampens the top ranks


def rrf_fuse(*ranked_lists: list[dict], k: int = RRF_K) -> list[dict]:
    """Merge ranked lists of chunks (each with an "id") into one ranking.

    Each chunk scores sum(1 / (k + rank)) over the lists it appears in.
    Pure function: no database needed, so it's unit-tested.
    """
    scores: dict[int, float] = {}
    items: dict[int, dict] = {}
    for results in ranked_lists:
        for rank, item in enumerate(results, start=1):
            scores[item["id"]] = scores.get(item["id"], 0.0) + 1.0 / (k + rank)
            items.setdefault(item["id"], item)
    ordered = sorted(scores, key=scores.get, reverse=True)
    return [{**items[i], "score": round(scores[i], 5)} for i in ordered]


def vector_search(cur, query_vec: str, namespace: str, limit: int) -> list[dict]:
    cur.execute(
        "SELECT c.id, d.name, c.page, c.text, 1 - (c.embedding <=> %s::vector) AS score "
        "FROM chunks c JOIN documents d ON d.id = c.document_id "
        "WHERE c.namespace = %s ORDER BY c.embedding <=> %s::vector LIMIT %s",
        (query_vec, namespace, query_vec, limit),
    )
    return [_row(r) for r in cur.fetchall()]


def keyword_search(cur, question: str, namespace: str, limit: int) -> list[dict]:
    cur.execute(
        "SELECT c.id, d.name, c.page, c.text, ts_rank(c.tsv, q) AS score "
        "FROM chunks c JOIN documents d ON d.id = c.document_id, "
        "     websearch_to_tsquery('english', %s) q "
        "WHERE c.namespace = %s AND c.tsv @@ q ORDER BY score DESC LIMIT %s",
        (question, namespace, limit),
    )
    return [_row(r) for r in cur.fetchall()]


def _row(r) -> dict:
    return {"id": r[0], "source": r[1], "page": r[2], "text": r[3], "score": float(r[4])}


def search(question: str, k: int | None = None, mode: str | None = None,
           namespace: str = "default", query_embedding: list[float] | None = None) -> list[dict]:
    """Return the k best chunks. Pass query_embedding if you already have the question's
    vector (the evaluation does), so the API isn't called again for the same question."""
    k = k or config.TOP_K
    mode = mode or config.SEARCH_MODE
    query_vec = to_vector(query_embedding if query_embedding is not None else embed([question])[0])
    with connect() as conn, conn.cursor() as cur:
        vec_hits = vector_search(cur, query_vec, namespace, config.CANDIDATES)
        if mode == "vector":
            return vec_hits[:k]
        kw_hits = keyword_search(cur, question, namespace, config.CANDIDATES)
    return rrf_fuse(vec_hits, kw_hits)[:k]