"""Calls to the LLM API: embeddings and chat. Works with any OpenAI-compatible provider."""
import os
import re
import time

from rag import config

_client = None

# Free tiers limit requests and tokens per minute. Uploading a PDF sends many chunks at
# once, so send them in small batches with a short pause between batches.
EMBED_BATCH = int(os.environ.get("EMBED_BATCH", 20))          # texts per embeddings request
EMBED_PAUSE_S = float(os.environ.get("EMBED_PAUSE_S", 2.0))   # pause between batches
MAX_TRIES = int(os.environ.get("LLM_MAX_TRIES", 6))
MAX_WAIT_S = 60.0
LONG_WAIT_S = 300.0


class RateLimited(RuntimeError):
    """The provider kept refusing with 429 after all retries."""


def client():
    global _client
    if _client is None:
        if not config.LLM_API_KEY:
            raise RuntimeError("LLM_API_KEY is not set")
        from openai import OpenAI   # imported here so tests don't need the package
        # max_retries=0: we do our own, longer retries below.
        _client = OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL, max_retries=0)
    return _client


def _retry_after_seconds(e: Exception) -> float | None:
    """Read the provider's wait hint, including compound forms like '15h12m40s'."""
    response = getattr(e, "response", None)
    headers = getattr(response, "headers", None) or {}
    value = headers.get("retry-after") if hasattr(headers, "get") else None
    if value:
        try:
            return float(value)
        except ValueError:
            pass
    match = re.search(r"retry in\s+([0-9hms.\s]+)", str(e), re.IGNORECASE)
    if not match:
        return None
    parts = re.findall(r"(\d+(?:\.\d+)?)\s*([hms])", match.group(1), re.IGNORECASE)
    if not parts:
        plain = re.search(r"(\d+(?:\.\d+)?)\s*s", match.group(1), re.IGNORECASE)
        return float(plain.group(1)) if plain else None
    factors = {"h": 3600.0, "m": 60.0, "s": 1.0}
    return sum(float(n) * factors[unit.lower()] for n, unit in parts)


def _detail(e: Exception) -> str:
    return ((getattr(e, "message", None) or str(e) or "").strip().replace("\n", " "))[:300]


def _quota_message(e: Exception, wait_s: float | None) -> str:
    if wait_s and wait_s >= 3600:
        when = f"in ~{wait_s / 3600:.1f} hours"
    elif wait_s and wait_s >= 60:
        when = f"in ~{wait_s / 60:.0f} minutes"
    elif wait_s:
        when = f"in ~{wait_s:.0f} seconds"
    else:
        when = "at the next quota reset"
    return (
        f"Gemini quota exceeded: {_detail(e)} Resets {when}. Retries won't help. "
        "Wait for the reset, or switch EMBED_MODEL / LLM_MODEL in .env to a model that still has quota "
        "(after changing EMBED_MODEL, re-upload your PDFs: different models' vectors can't be compared)."
    )


def _is_retryable(e: Exception) -> bool:
    status = getattr(e, "status_code", None)
    return status in (429, 500, 502, 503, 504) or e.__class__.__name__ in (
        "RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError")


def _with_retry(fn, tries: int = MAX_TRIES, sleep=time.sleep):
    """Retry temporary failures with exponential backoff: 2, 4, 8, 16, 32 s (capped at 60 s)."""
    for attempt in range(tries):
        try:
            return fn()
        except Exception as e:
            if not _is_retryable(e):
                raise
            hint = _retry_after_seconds(e)
            daily = re.search(r"per\s*day|daily", str(e), re.IGNORECASE) is not None
            if (hint is not None and hint > LONG_WAIT_S) or daily:
                raise RateLimited(_quota_message(e, hint)) from e
            if attempt == tries - 1:
                if getattr(e, "status_code", None) == 429 or e.__class__.__name__ == "RateLimitError":
                    raise RateLimited(
                        f"Gemini rate limit: {_detail(e)} Retry shortly or upload a smaller PDF."
                    ) from e
                raise
            sleep(min(MAX_WAIT_S, hint if hint else 2 ** (attempt + 1)))


def embed(texts: list[str], sleep=time.sleep) -> list[list[float]]:
    """Turn texts into vectors. Similar meaning -> vectors pointing the same way."""
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH):
        if i > 0:
            sleep(EMBED_PAUSE_S)
        batch = texts[i:i + EMBED_BATCH]
        resp = _with_retry(lambda: client().embeddings.create(model=config.EMBED_MODEL, input=batch), sleep=sleep)
        # The API spec ties each vector to its input by "index". Gemini sometimes leaves
        # index empty (None); then the list is already in input order, so keep it as is.
        data = list(resp.data)
        if all(isinstance(getattr(d, "index", None), int) for d in data):
            data.sort(key=lambda d: d.index)
        vectors.extend(item.embedding for item in data)
    return vectors


def chat(system: str, user: str) -> str:
    resp = _with_retry(lambda: client().chat.completions.create(
        model=config.LLM_MODEL,
        temperature=0,   # same question -> same answer, which keeps evaluation fair
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
    ))
    return resp.choices[0].message.content or ""