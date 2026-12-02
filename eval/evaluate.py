"""Measure retrieval and answer quality, and compare settings. Produces your resume numbers.

Setup:
  1. Put 2-3 text PDFs in eval/pdfs/ (papers, notes, manuals).
  2. Copy questions.example.jsonl to questions.jsonl and write 30-50 real questions.
     For each: the PDF file name, the page holding the answer (open the PDF and
     check), and a short correct answer.
  3. Run from the project root:
       python -m eval.evaluate              # retrieval only (fast, cheap)
       python -m eval.evaluate --answers    # also grade answers with the LLM

What it does: indexes the PDFs once per chunking strategy (in separate "eval_*"
namespaces, so the live app is untouched), runs every question in vector and
hybrid mode, and prints a results table you can paste into the README.

Question embeddings are computed once and cached, so retrieval time below is the
database search only (no embedding API call).

Metric: recall@k = share of questions where the correct page is in the top k.
Each question has one correct page, so this is recall (hit rate), not precision.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from rag.embed_cache import embed_texts
from rag.indexer import clear_namespace, index_pdf
from rag.llm import chat
from rag.qa import answer
from rag.retrieval import search

HERE = Path(__file__).parent
STRATEGIES = ["fixed_no_overlap", "fixed", "sentence"]   # fixed = with CHUNK_OVERLAP
MODES = ["vector", "hybrid"]

JUDGE_PROMPT = (
    "You grade answers. Reply with exactly one word: CORRECT if the candidate answer "
    "contains the same key fact as the reference answer, otherwise INCORRECT."
)


def load_questions() -> list[dict]:
    path = HERE / "questions.jsonl"
    if not path.exists():
        raise SystemExit("Create eval/questions.jsonl first (see the instructions at the top).")
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def p95(values: list[float]) -> float:
    return statistics.quantiles(values, n=20)[18] if len(values) >= 20 else max(values)


def judge(question: str, reference: str, candidate: str) -> bool:
    verdict = chat(JUDGE_PROMPT, f"Question: {question}\nReference: {reference}\nCandidate: {candidate}")
    return verdict.strip().upper().startswith("CORRECT")


def run(k: int, with_answers: bool) -> None:
    questions = load_questions()
    # Embed every question once, through the cache: 45 questions cost ~3 API requests the
    # first time and 0 on reruns, instead of one request per question per strategy and mode.
    q_vectors, _ = embed_texts([q["question"] for q in questions])
    pdfs = sorted((HERE / "pdfs").glob("*.pdf"))
    if not pdfs:
        raise SystemExit("Put your test PDFs in eval/pdfs/ first.")

    rows = []
    for strategy in STRATEGIES:
        ns = f"eval_{strategy}"
        clear_namespace(ns)
        total_chunks = 0
        for pdf in pdfs:
            info = index_pdf(pdf.name, pdf.read_bytes(), namespace=ns, strategy=strategy)
            total_chunks += info["chunks"]

        for mode in MODES:
            hits_found, latencies, correct, misses = 0, [], 0, []
            for q, q_vec in zip(questions, q_vectors):
                t0 = time.perf_counter()
                hits = search(q["question"], k=k, mode=mode, namespace=ns, query_embedding=q_vec)
                latencies.append(1000 * (time.perf_counter() - t0))
                found = any(h["source"] == q["source"] and h["page"] == q["page"] for h in hits)
                hits_found += found
                if not found:
                    misses.append(q["question"])
                if with_answers and q.get("answer"):
                    correct += judge(q["question"], q["answer"], answer(q["question"], hits))

            row = {"strategy": strategy, "mode": mode, "chunks": total_chunks,
                   "recall": hits_found / len(questions), "p95_ms": p95(latencies)}
            if with_answers:
                row["accuracy"] = correct / len(questions)
            rows.append(row)
            print(f"{strategy:17} {mode:7} recall@{k}={row['recall']:.0%}  p95={row['p95_ms']:.0f} ms"
                  + (f"  accuracy={row['accuracy']:.0%}" if with_answers else ""))
            if misses:
                print("   missed:", "; ".join(m[:60] for m in misses[:5]),
                      "..." if len(misses) > 5 else "")
        clear_namespace(ns)   # keep the free database small

    print("\nMarkdown table for README.md:\n")
    head = f"| Chunking | Search | Chunks | Recall@{k} | Retrieval p95 (ms) |"
    head += " Answer accuracy |" if with_answers else ""
    print(head)
    print("|" + " --- |" * (6 if with_answers else 5))
    for r in rows:
        line = f"| {r['strategy']} | {r['mode']} | {r['chunks']} | {r['recall']:.0%} | {r['p95_ms']:.0f} |"
        line += f" {r['accuracy']:.0%} |" if with_answers else ""
        print(line)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--answers", action="store_true", help="also grade answers (uses more API calls)")
    args = parser.parse_args()
    run(args.k, args.answers)


if __name__ == "__main__":
    main()