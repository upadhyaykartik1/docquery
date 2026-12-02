"""Turn a PDF into small, searchable chunks.

Why chunk at all? An LLM can't read a whole PDF for every question, and one
embedding for a whole page is too blurry to match a specific question. Small
chunks give sharp embeddings and a short, focused prompt.
"""
import io
import re

from pypdf import PdfReader

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def load_pdf(data: bytes) -> list[dict]:
    """Return one dict per page with text: {"page": 1-based number, "text": ...}."""
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""   # scanned (image-only) pages return nothing
        text = " ".join(text.split())       # collapse newlines and repeated spaces
        if text:
            pages.append({"page": i + 1, "text": text})
    return pages


def chunk_fixed(pages: list[dict], size: int = 800, overlap: int = 0) -> list[dict]:
    """Cut each page every `size` characters.

    `overlap` repeats the last N characters of a chunk at the start of the next,
    so a sentence cut in half still appears whole in one of them.
    Chunks never cross a page boundary, so each has exactly one page to cite.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    chunks = []
    step = size - overlap
    for p in pages:
        text = p["text"]
        for start in range(0, len(text), step):
            piece = text[start:start + size]
            if len(piece) >= 50:            # skip tiny leftovers
                chunks.append({"page": p["page"], "text": piece})
            if start + size >= len(text):
                break
    return chunks


def chunk_sentences(pages: list[dict], size: int = 800) -> list[dict]:
    """Group whole sentences until a chunk reaches about `size` characters.

    This never cuts a sentence in the middle, which usually helps retrieval:
    each chunk is a complete thought. Very long "sentences" (tables, lists
    without full stops) fall back to fixed cutting.
    """
    chunks = []
    for p in pages:
        current = ""
        for sentence in _SENTENCE_END.split(p["text"]):
            if len(sentence) > size:                      # too long: cut it
                if current:
                    chunks.append({"page": p["page"], "text": current})
                    current = ""
                chunks.extend(chunk_fixed([{"page": p["page"], "text": sentence}], size))
                continue
            if current and len(current) + 1 + len(sentence) > size:
                chunks.append({"page": p["page"], "text": current})
                current = sentence
            else:
                current = f"{current} {sentence}".strip()
        if len(current) >= 50:
            chunks.append({"page": p["page"], "text": current})
    return chunks


def make_chunks(pages: list[dict], strategy: str, size: int, overlap: int) -> list[dict]:
    if strategy == "fixed":
        return chunk_fixed(pages, size, overlap)
    if strategy == "fixed_no_overlap":
        return chunk_fixed(pages, size, 0)
    if strategy == "sentence":
        return chunk_sentences(pages, size)
    raise ValueError(f"Unknown chunk strategy: {strategy}")
