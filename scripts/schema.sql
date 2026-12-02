-- DocQuery database schema. Run with: python -m scripts.setup_db

CREATE EXTENSION IF NOT EXISTS vector;   -- pgvector: vector column type + distance operators

CREATE TABLE IF NOT EXISTS documents (
    id              SERIAL PRIMARY KEY,
    namespace       TEXT NOT NULL DEFAULT 'default',   -- 'default' for the app, 'eval_*' for experiments
    name            TEXT NOT NULL,
    pages           INTEGER NOT NULL,
    chunk_strategy  TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (namespace, name)
);

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGSERIAL PRIMARY KEY,
    document_id  INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    namespace    TEXT NOT NULL,
    page         INTEGER NOT NULL,
    text         TEXT NOT NULL,
    -- No fixed size, so you can switch embedding models (re-index everything if you do).
    -- Exact search scans every row: fine up to ~100k chunks. Beyond that, fix the size
    -- (e.g. vector(768)) and add an HNSW index for approximate search.
    embedding    vector NOT NULL,
    -- Postgres keeps this up to date automatically; used by keyword search.
    tsv          tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);

CREATE INDEX IF NOT EXISTS idx_chunks_namespace ON chunks (namespace);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON chunks USING GIN (tsv);

CREATE TABLE IF NOT EXISTS qa_cache (
    key         TEXT PRIMARY KEY,          -- sha256 of namespace + settings + normalized question
    namespace   TEXT NOT NULL,
    question    TEXT NOT NULL,
    response    JSONB NOT NULL,
    hits        INTEGER NOT NULL DEFAULT 0,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS counters (
    name   TEXT PRIMARY KEY,
    value  BIGINT NOT NULL DEFAULT 0
);

-- Saved embeddings, keyed by sha256(model + chunk text). Lets large uploads resume after
-- rate limits and avoids paying twice for the same text.
CREATE TABLE IF NOT EXISTS embedding_cache (
    hash        TEXT PRIMARY KEY,
    model       TEXT NOT NULL,
    embedding   vector NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
