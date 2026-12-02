"""All settings come from environment variables (.env locally, Vercel settings in production)."""
import os

from dotenv import load_dotenv

load_dotenv()


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


DATABASE_URL = os.environ.get("DATABASE_URL", "")

# Any OpenAI-compatible API. Defaults point to Google Gemini (free tier).
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
LLM_MODEL = os.environ.get("LLM_MODEL", "gemini-3.5-flash-lite")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "gemini-embedding-2")

# Chunking: "fixed" (cut every CHUNK_SIZE chars) or "sentence" (group whole sentences).
CHUNK_STRATEGY = os.environ.get("CHUNK_STRATEGY", "sentence")
CHUNK_SIZE = _int("CHUNK_SIZE", 800)
CHUNK_OVERLAP = _int("CHUNK_OVERLAP", 150)

# Retrieval: "vector" (embeddings only) or "hybrid" (embeddings + keyword search, fused).
SEARCH_MODE = os.environ.get("SEARCH_MODE", "hybrid")
TOP_K = _int("TOP_K", 5)
CANDIDATES = _int("CANDIDATES", 20)   # how many each search returns before fusion

# Limits that keep the free tiers safe on a public demo.
MAX_PDF_MB = _int("MAX_PDF_MB", 4)      # Vercel request bodies max out at ~4.5 MB
MAX_CHUNKS_PER_PDF = _int("MAX_CHUNKS_PER_PDF", 400)

# If set, uploading/deleting documents needs this token (header X-Upload-Token).
UPLOAD_TOKEN = os.environ.get("UPLOAD_TOKEN", "")
