# DocQuery — RAG Question-Answering over PDFs

Upload a PDF, ask questions, get answers that cite the exact pages.
Retrieval-augmented generation (RAG) with **hybrid search** (vector + keyword, fused with
Reciprocal Rank Fusion), an **evaluation harness** that measures every change, and a
Postgres-backed **answer cache**.

**Live demo:** https://docquery-eight.vercel.app · **API docs:** https://docquery-eight.vercel.app/docs
```
Upload:  PDF ─> pypdf text ─> sentence chunks ─> Gemini embeddings ─> Postgres (pgvector + full-text index)

Ask:     question ─┬─> embedding ─> vector search (cosine, pgvector) ─┐
                   └─> keyword search (Postgres ts_rank) ─────────────┴─> RRF fusion ─> top 5 ─> LLM ─> answer + citations
                   (repeat question? ─> served from qa_cache table)
```

## Tech stack

Python 3.12 · FastAPI · PostgreSQL + pgvector (Neon) · Gemini embeddings + LLM (OpenAI-compatible API) ·
pypdf · pytest · GitHub Actions · Vercel

## Results

Measured with `python -m eval.evaluate --answers` on my own test set (fill in after you run it):

| Chunking | Search | Recall@5 | Retrieval p95 (ms) | Answer accuracy |
| --- | --- | --- | --- | --- |
| fixed, no overlap | vector | | | |
| fixed, 150 overlap | vector | | | |
| sentence | vector | | | |
| sentence | hybrid | | | |

## Project structure

```
rag/            core logic
  chunking.py   PDF text -> chunks (fixed, fixed+overlap, sentence)
  llm.py        embeddings + chat calls, with retry on rate limits
  db.py         Postgres connection
  indexer.py    upload pipeline: chunk -> embed -> store (one transaction)
  retrieval.py  vector search, keyword search, RRF fusion
  qa.py         prompt + answer with citations
  cache.py      answer cache in Postgres
  config.py     settings from environment variables
server/main.py  FastAPI app: web UI + /api/* endpoints
server/static/  the web UI (one HTML file)
index.py        Vercel entry point
scripts/        schema.sql, setup_db.py, cli.py
eval/           evaluate.py: recall@k, latency, answer accuracy
tests/          unit tests (run on every push by GitHub Actions)
```

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                   # fill in DATABASE_URL (Neon pooled URL) and LLM_API_KEY
python -m scripts.setup_db             # creates tables (once per database)
uvicorn server.main:app --reload       # http://127.0.0.1:8000
pytest -q                              # unit tests
```

**Database:** the easiest setup is a free Neon project for both local development and production, so no Docker is
needed. `docker compose up -d` starts an optional local pgvector database instead.

Command line: `python -m scripts.cli ingest file.pdf`, then `python -m scripts.cli ask "question"`.

**Quota errors:** Gemini's free tier allows 1000 embedding requests/day (one per chunk). If you see
`embed_content_free_tier_requests` in an upload error, the quota is exhausted until midnight Pacific;
`set EMBED_MODEL=gemini-embedding-2` in `.env` uses a separate quota, then re-upload your PDFs
(embedding spaces differ between models). Progress on interrupted uploads is saved in `embedding_cache`.

## Deploy (all free): Vercel + Neon + Gemini

1. **Gemini key:** aistudio.google.com → Get API key.
2. **Neon database:** neon.tech → New project → copy the **pooled** connection string.
   Put it in your local `.env` and run `python -m scripts.setup_db` once.
3. **Vercel:** push this repo to GitHub → vercel.com → Add New → Project → import it.
   Vercel detects FastAPI by itself. Add environment variables `DATABASE_URL`, `LLM_API_KEY`
   (and optionally `UPLOAD_TOKEN`) → Deploy.
4. Open your Vercel URL, upload a PDF, ask a question.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| GET | / | Web UI |
| GET | /health | Liveness check |
| GET | /api/documents | List indexed PDFs |
| POST | /api/upload | Upload + index a PDF (multipart `file`; header `X-Upload-Token` if set) |
| DELETE | /api/documents/{id} | Remove a PDF and its chunks |
| POST | /api/ask | `{"question": "...", "k": 5, "mode": "hybrid"}` → answer, sources, latency |
| GET | /api/stats | Cache hits, misses, hit rate |

## License

MIT
