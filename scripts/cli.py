"""Command line, handy for testing without the web UI.

    python -m scripts.cli ingest paper.pdf notes.pdf
    python -m scripts.cli ask "What is the main result?"
    python -m scripts.cli list
"""
import argparse
import time
from pathlib import Path

from rag.indexer import index_pdf, list_documents
from rag.qa import answer
from rag.retrieval import search


def main() -> None:
    parser = argparse.ArgumentParser(description="DocQuery CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="index one or more PDFs")
    p_ing.add_argument("pdfs", nargs="+")
    p_ask = sub.add_parser("ask", help="ask a question")
    p_ask.add_argument("question")
    p_ask.add_argument("--mode", choices=["vector", "hybrid"], default=None)
    sub.add_parser("list", help="list indexed documents")
    args = parser.parse_args()

    if args.cmd == "ingest":
        for path in args.pdfs:
            info = index_pdf(Path(path).name, Path(path).read_bytes())
            print(f"{info['name']}: {info['pages']} pages -> {info['chunks']} chunks ({info['strategy']})")
    elif args.cmd == "list":
        for d in list_documents():
            print(f"#{d['id']}  {d['name']}  {d['pages']} pages, {d['chunks']} chunks")
    else:
        t0 = time.perf_counter()
        hits = search(args.question, mode=args.mode)
        t1 = time.perf_counter()
        reply = answer(args.question, hits)
        t2 = time.perf_counter()
        print("\nTop chunks:")
        for h in hits:
            print(f"  {h['score']:.4f}  {h['source']} p.{h['page']}: {h['text'][:80]}...")
        print(f"\nAnswer:\n{reply}")
        print(f"\nRetrieval {1000 * (t1 - t0):.0f} ms, LLM {1000 * (t2 - t1):.0f} ms")


if __name__ == "__main__":
    main()
