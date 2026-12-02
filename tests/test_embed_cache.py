import pytest

from rag import llm
from rag.embed_cache import embed_with_cache, text_hash


class Store:
    """In-memory stand-in for the embedding_cache table."""
    def __init__(self):
        self.data = {}
    def lookup(self, hashes):
        return {h: self.data[h] for h in hashes if h in self.data}
    def store(self, pairs):
        self.data.update(dict(pairs))


def fake_embed(texts):
    return [[float(len(t))] for t in texts]


def test_only_missing_texts_are_embedded():
    st, calls = Store(), []
    def embed(texts):
        calls.append(list(texts)); return fake_embed(texts)
    texts = [f"chunk {i}" for i in range(5)]
    v1, u1 = embed_with_cache(texts, st.lookup, st.store, embed, 2, 0, sleep=lambda s: None)
    assert u1 == {"reused": 0, "embedded": 5} and len(calls) == 3        # batches of 2, 2, 1
    calls.clear()
    v2, u2 = embed_with_cache(texts + ["new one"], st.lookup, st.store, embed, 2, 0, sleep=lambda s: None)
    assert u2 == {"reused": 5, "embedded": 1} and calls == [["new one"]]
    assert v2[:5] == v1


def test_duplicate_texts_embedded_once():
    st, calls = Store(), []
    def embed(texts):
        calls.append(list(texts)); return fake_embed(texts)
    vecs, usage = embed_with_cache(["same", "same", "other"], st.lookup, st.store, embed, 10, 0, sleep=lambda s: None)
    assert usage["embedded"] == 2 and len(vecs) == 3 and vecs[0] == vecs[1]


def test_progress_survives_rate_limit_and_resumes():
    st = Store()
    texts = [f"t{i}" for i in range(6)]
    state = {"calls": 0}
    def flaky(batch):
        state["calls"] += 1
        if state["calls"] == 2:                    # second batch hits the limit
            raise llm.RateLimited("limit")
        return fake_embed(batch)
    with pytest.raises(llm.RateLimited, match="2 of 6 unique chunks"):
        embed_with_cache(texts, st.lookup, st.store, flaky, 2, 0, sleep=lambda s: None)
    assert len(st.data) == 2                       # first batch was saved
    vecs, usage = embed_with_cache(texts, st.lookup, st.store, fake_embed, 2, 0, sleep=lambda s: None)
    assert usage == {"reused": 2, "embedded": 4} and len(vecs) == 6


def test_hash_depends_on_model():
    assert text_hash("x", "model-a") != text_hash("x", "model-b")
