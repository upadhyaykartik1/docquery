"""Check the saved embeddings without calling the API (uses no Gemini quota).

Run from the project root, after eval.evaluate has indexed a strategy at least once:
    python -m eval.diagnose

It rebuilds the chunks of every PDF in eval/pdfs/ on your own computer, reads each
chunk's saved vector from the embedding_cache table, and then:
  1. Recomputes vector-search recall@5 for each chunking strategy right here in Python.
     It should match the numbers eval.evaluate printed.
  2. Sanity-checks the saved vectors: a chunk of the "fixed" strategy shares most of
     its text with a chunk of "fixed_no_overlap" on the same page, so their vectors
     should be very similar. A low similarity means a vector was stored for the wrong text.
"""
import json
import math
from pathlib import Path

from rag import config
from rag.chunking import load_pdf, make_chunks
from rag.embed_cache import _lookup, text_hash

HERE = Path(__file__).parent
STRATEGIES = ["fixed_no_overlap", "fixed", "sentence"]


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def saved_vectors(texts: list[str]) -> list:
    """Saved vector for each text, or None if it was never embedded."""
    hashes = [text_hash(t, config.EMBED_MODEL) for t in texts]
    found = _lookup(sorted(set(hashes)))
    return [found.get(h) for h in hashes]


def main() -> None:
    questions = [json.loads(l) for l in (HERE / "questions.jsonl").open(encoding="utf-8") if l.strip()]
    q_vecs = saved_vectors([q["question"] for q in questions])
    if any(v is None for v in q_vecs):
        raise SystemExit("Question embeddings aren't saved yet: run python -m eval.evaluate first.")

    pdfs = {p.name: load_pdf(p.read_bytes()) for p in sorted((HERE / "pdfs").glob("*.pdf"))}
    chunks_by_strategy = {}

    print("1. Vector recall@5 recomputed from the saved vectors\n")
    for strategy in STRATEGIES:
        chunks = [dict(c, source=name) for name, pages in pdfs.items()
                  for c in make_chunks(pages, strategy, config.CHUNK_SIZE, config.CHUNK_OVERLAP)]
        vecs = saved_vectors([c["text"] for c in chunks])
        missing = sum(v is None for v in vecs)
        if missing:
            print(f"   {strategy:17} skipped: {missing} of {len(chunks)} chunks not embedded yet")
            continue
        for c, v in zip(chunks, vecs):
            c["vec"] = v
        chunks_by_strategy[strategy] = chunks

        hits = 0
        for q, qv in zip(questions, q_vecs):
            top = sorted(chunks, key=lambda c: cosine(qv, c["vec"]), reverse=True)[:5]
            hits += any(c["source"] == q["source"] and c["page"] == q["page"] for c in top)
        print(f"   {strategy:17} recall@5 = {hits / len(questions):.0%}  ({len(chunks)} chunks)")

    a, b = chunks_by_strategy.get("fixed_no_overlap"), chunks_by_strategy.get("fixed")
    if not (a and b):
        print("\n2. Skipped: needs both fixed_no_overlap and fixed to be fully embedded.")
        return

    print("\n2. Do overlapping chunks have similar vectors?\n")
    best = []
    for c in b:
        same_page = [o for o in a if o["source"] == c["source"] and o["page"] == c["page"]]
        best.append((max(cosine(c["vec"], o["vec"]) for o in same_page), c))
    best.sort(key=lambda x: x[0])
    low = [x for x in best if x[0] < 0.80]
    print(f"   {len(b)} 'fixed' chunks checked; median best similarity "
          f"{best[len(best) // 2][0]:.3f}; below 0.80: {len(low)}")
    for score, c in best[:5]:
        print(f"   lowest: {score:.3f}  {c['source']} p{c['page']}: {c['text'][:60]!r}")
    print("\n   Healthy: median above ~0.9 and few or no chunks below 0.80.")


if __name__ == "__main__":
    main()