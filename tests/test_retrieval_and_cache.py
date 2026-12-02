from rag.cache import cache_key, normalize
from rag.db import to_vector
from rag.retrieval import rrf_fuse


def _items(*ids):
    return [{"id": i, "source": "a.pdf", "page": 1, "text": str(i), "score": 0.0} for i in ids]


def test_rrf_rewards_items_found_by_both_searches():
    vector = _items(1, 2, 3)
    keyword = _items(3, 4, 5)
    fused = rrf_fuse(vector, keyword)
    assert fused[0]["id"] == 3            # in both lists, so it wins
    assert {f["id"] for f in fused} == {1, 2, 3, 4, 5}


def test_rrf_keeps_order_for_single_list():
    assert [f["id"] for f in rrf_fuse(_items(7, 8, 9))] == [7, 8, 9]


def test_rrf_handles_empty_lists():
    assert rrf_fuse([], []) == []


def test_normalize_ignores_case_spaces_and_punctuation():
    assert normalize("  What is RAG?? ") == normalize("what   is rag")


def test_cache_key_depends_on_settings():
    assert cache_key("q", "default", 5, "hybrid") != cache_key("q", "default", 5, "vector")
    assert cache_key("What is RAG?", "default", 5, "hybrid") == cache_key("what is rag", "default", 5, "hybrid")


def test_vector_literal_format():
    assert to_vector([0.5, -1.0]) == "[0.5000000,-1.0000000]"
