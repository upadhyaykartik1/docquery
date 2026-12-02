import pytest

from rag.chunking import chunk_fixed, chunk_sentences, make_chunks

PAGES = [{"page": 1, "text": "a" * 2000}, {"page": 2, "text": "b" * 900}]
SENTENCES = [{"page": 3, "text": " ".join(f"This is sentence number {i} in the text." for i in range(60))}]


def test_fixed_chunks_never_cross_pages():
    chunks = chunk_fixed(PAGES, 800)
    assert {c["page"] for c in chunks} == {1, 2}
    assert all(set(c["text"]) == {"a"} for c in chunks if c["page"] == 1)


def test_fixed_respects_size():
    assert max(len(c["text"]) for c in chunk_fixed(PAGES, 800)) <= 800


def test_overlap_repeats_text_between_neighbours():
    text = "".join(chr(97 + i % 26) for i in range(5000))
    plain = chunk_fixed([{"page": 1, "text": text}], 800, 0)
    overlapped = chunk_fixed([{"page": 1, "text": text}], 800, 150)
    assert len(overlapped) > len(plain)
    assert overlapped[0]["text"][-150:] == overlapped[1]["text"][:150]


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_fixed(PAGES, 100, 100)


def test_tiny_leftovers_skipped():
    assert len(chunk_fixed([{"page": 1, "text": "x" * 820}], 800)) == 1


def test_sentence_chunks_end_on_sentence_boundaries():
    chunks = chunk_sentences(SENTENCES, 300)
    assert len(chunks) > 1
    assert all(c["text"].endswith(".") for c in chunks)
    assert all(len(c["text"]) <= 300 for c in chunks)


def test_sentence_chunks_keep_all_text():
    chunks = chunk_sentences(SENTENCES, 300)
    assert " ".join(c["text"] for c in chunks) == SENTENCES[0]["text"]


def test_very_long_sentence_falls_back_to_fixed():
    chunks = chunk_sentences([{"page": 1, "text": "x" * 2000}], 800)
    assert len(chunks) == 3 and all(len(c["text"]) <= 800 for c in chunks)


def test_unknown_strategy_rejected():
    with pytest.raises(ValueError):
        make_chunks(PAGES, "magic", 800, 0)
