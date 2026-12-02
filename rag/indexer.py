"""Index a PDF: chunk it, embed the chunks, store them in Postgres (pgvector)."""
from rag import config
from rag.chunking import load_pdf, make_chunks
from rag.db import connect, to_vector
from rag.embed_cache import embed_texts


def index_pdf(name: str, data: bytes, namespace: str = "default",
              strategy: str | None = None) -> dict:
    strategy = strategy or config.CHUNK_STRATEGY
    pages = load_pdf(data)
    if not pages:
        raise ValueError("No text found. Scanned PDFs (images only) aren't supported.")

    chunks = make_chunks(pages, strategy, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
    if len(chunks) > config.MAX_CHUNKS_PER_PDF:
        raise ValueError(f"PDF too long: {len(chunks)} chunks (limit {config.MAX_CHUNKS_PER_PDF}).")

    # Embeddings are saved as they arrive, so a rate-limited upload can be resumed by uploading again.
    vectors, usage = embed_texts([c["text"] for c in chunks])

    # One transaction: either the whole document is stored, or nothing is.
    with connect() as conn, conn.cursor() as cur:
        # Re-uploading a file with the same name replaces it (chunks cascade-delete).
        cur.execute("DELETE FROM documents WHERE namespace = %s AND name = %s", (namespace, name))
        cur.execute(
            "INSERT INTO documents (namespace, name, pages, chunk_strategy) "
            "VALUES (%s, %s, %s, %s) RETURNING id",
            (namespace, name, len(pages), strategy),
        )
        doc_id = cur.fetchone()[0]
        cur.executemany(
            "INSERT INTO chunks (document_id, namespace, page, text, embedding) "
            "VALUES (%s, %s, %s, %s, %s::vector)",
            [(doc_id, namespace, c["page"], c["text"], to_vector(v)) for c, v in zip(chunks, vectors)],
        )
        # Answers may change now, so old cached answers are no longer safe.
        cur.execute("DELETE FROM qa_cache WHERE namespace = %s", (namespace,))

    return {"id": doc_id, "name": name, "pages": len(pages), "chunks": len(chunks), "strategy": strategy,
            "embeddings_reused": usage["reused"], "embeddings_new": usage["embedded"]}


def list_documents(namespace: str = "default") -> list[dict]:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "SELECT d.id, d.name, d.pages, d.chunk_strategy, d.created_at, COUNT(c.id) "
            "FROM documents d LEFT JOIN chunks c ON c.document_id = d.id "
            "WHERE d.namespace = %s GROUP BY d.id ORDER BY d.created_at DESC",
            (namespace,),
        )
        return [{"id": r[0], "name": r[1], "pages": r[2], "strategy": r[3],
                 "created_at": r[4].isoformat(), "chunks": r[5]} for r in cur.fetchall()]


def delete_document(doc_id: int, namespace: str = "default") -> bool:
    with connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM documents WHERE id = %s AND namespace = %s", (doc_id, namespace))
        deleted = cur.rowcount > 0
        if deleted:
            cur.execute("DELETE FROM qa_cache WHERE namespace = %s", (namespace,))
        return deleted


def clear_namespace(namespace: str) -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM documents WHERE namespace = %s", (namespace,))
        cur.execute("DELETE FROM qa_cache WHERE namespace = %s", (namespace,))
