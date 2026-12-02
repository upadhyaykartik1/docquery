"""Send the retrieved chunks to the LLM and get an answer with page citations."""
from rag.llm import chat

NOT_FOUND = "I couldn't find this in the uploaded documents."

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages provided. "
    "After each claim, cite its source and page like (paper.pdf, p. 12). "
    f'If the passages do not contain the answer, reply exactly: "{NOT_FOUND}" '
    "Never use outside knowledge. Keep answers under 150 words."
)


def build_prompt(question: str, hits: list[dict]) -> str:
    context = "\n\n".join(
        f"[{i + 1}] ({h['source']}, p. {h['page']})\n{h['text']}" for i, h in enumerate(hits)
    )
    return f"Context passages:\n{context}\n\nQuestion: {question}"


def answer(question: str, hits: list[dict]) -> str:
    if not hits:
        return NOT_FOUND
    return chat(SYSTEM_PROMPT, build_prompt(question, hits))
