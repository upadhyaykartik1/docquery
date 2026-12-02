"""DocQuery HTTP API + web UI (FastAPI).

Local:  uvicorn server.main:app --reload    -> http://127.0.0.1:8000  (API docs at /docs)
Vercel: deployed automatically via index.py
"""
import time
from pathlib import Path

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from rag import cache, config
from rag.llm import RateLimited
from rag.indexer import delete_document, index_pdf, list_documents
from rag.qa import answer
from rag.retrieval import search

app = FastAPI(title="DocQuery", description="Ask questions about your PDFs, with page citations.")

_STATIC_HTML_PATH = Path(__file__).parent / "static" / "index.html"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=config.TOP_K, ge=1, le=10)
    mode: str = Field(default=config.SEARCH_MODE, pattern="^(vector|hybrid)$")


def _check_token(token: str | None) -> None:
    if config.UPLOAD_TOKEN and token != config.UPLOAD_TOKEN:
        raise HTTPException(401, "Upload key is missing or wrong")


def _server_error(e: Exception) -> HTTPException:
    # Configuration problems get a clear message; anything else a generic one.
    if isinstance(e, RateLimited):
        return HTTPException(429, str(e))
    if isinstance(e, RuntimeError):
        return HTTPException(500, str(e))
    status = getattr(e, "status_code", None)
    suffix = f" ({status})" if status else ""
    # Show the provider's own explanation (e.g. "model X is no longer available"), shortened.
    detail = (getattr(e, "message", None) or str(e) or "").strip().replace("\n", " ")
    detail = f": {detail[:300]}" if detail else ""
    return HTTPException(502, f"Upstream error: {e.__class__.__name__}{suffix}{detail}")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return _STATIC_HTML_PATH.read_text(encoding="utf-8")


@app.get("/health")
def health():
    return {"status": "ok", "storage": "postgres"}


@app.get("/api/info")
def info():
    return {
        "storage": "postgres",
        "llm_model": config.LLM_MODEL,
        "embed_model": config.EMBED_MODEL,
        "chunk_strategy": config.CHUNK_STRATEGY,
        "chunk_size": config.CHUNK_SIZE,
        "search_mode": config.SEARCH_MODE,
        "top_k": config.TOP_K,
        "max_pdf_mb": config.MAX_PDF_MB,
        "requires_upload_token": bool(config.UPLOAD_TOKEN),
    }


@app.get("/api/documents")
def documents():
    try:
        return {"documents": list_documents()}
    except Exception as e:
        raise _server_error(e)


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), x_upload_token: str | None = Header(default=None)):
    _check_token(x_upload_token)
    name = Path(file.filename or "").name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a .pdf file")
    data = await file.read()
    if len(data) > config.MAX_PDF_MB * 1024 * 1024:
        raise HTTPException(413, f"PDF is larger than {config.MAX_PDF_MB} MB")
    t0 = time.perf_counter()
    try:
        info_res = index_pdf(name, data)
    except ValueError as e:                 # no text, too long, bad strategy
        raise HTTPException(422, str(e))
    except Exception as e:
        raise _server_error(e)
    return {**info_res, "seconds": round(time.perf_counter() - t0, 1)}


@app.delete("/api/documents/{doc_id}")
def remove(doc_id: int, x_upload_token: str | None = Header(default=None)):
    _check_token(x_upload_token)
    try:
        if not delete_document(doc_id):
            raise HTTPException(404, "Document not found")
    except HTTPException:
        raise
    except Exception as e:
        raise _server_error(e)
    return {"deleted": doc_id}


@app.post("/api/ask")
def ask(req: AskRequest):
    t0 = time.perf_counter()
    try:
        key = cache.cache_key(req.question, "default", req.k, req.mode)
        cached = cache.get(key)
        if cached is not None:
            return {**cached, "cached": True,
                    "latency_ms": {"total": round(1000 * (time.perf_counter() - t0))}}

        hits = search(req.question, k=req.k, mode=req.mode)
        t1 = time.perf_counter()
        reply = answer(req.question, hits)
        t2 = time.perf_counter()
    except Exception as e:
        raise _server_error(e)

    response = {
        "answer": reply,
        "sources": [
            {
                "source": h["source"],
                "page": h["page"],
                "score": round(h["score"], 4),
                "preview": h["text"][:200],
                "text": h["text"],
            }
            for h in hits
        ],
        "mode": req.mode,
    }
    try:
        cache.put(key, req.question, "default", response)
    except Exception:
        pass   # a failed cache write must never break an answer
    return {**response, "cached": False, "latency_ms": {
        "retrieval": round(1000 * (t1 - t0)), "llm": round(1000 * (t2 - t1)),
        "total": round(1000 * (t2 - t0))}}


@app.get("/api/stats")
def stats():
    try:
        return cache.stats()
    except Exception as e:
        raise _server_error(e)


@app.post("/api/cache/clear")
def clear_cache(x_upload_token: str | None = Header(default=None)):
    _check_token(x_upload_token)
    try:
        return {"cleared": cache.clear()}
    except Exception as e:
        raise _server_error(e)
