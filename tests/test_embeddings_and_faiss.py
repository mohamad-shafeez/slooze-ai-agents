"""Offline pytest suite for Gemini embeddings (mocked HTTP) and real FAISS vector storage."""
from __future__ import annotations

import httpx
import numpy as np
import pytest

from agent.config import Settings
from agent.embeddings import Embedder, EmbeddingError, GeminiEmbedder, HashingEmbedder
from agent.vectorstore import CorruptIndexError, VectorIndex, VectorStoreError, faiss


def _embed_resp(status: int, payload: dict, headers: dict | None = None) -> httpx.Response:
    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-001:batchEmbedContents")
    return httpx.Response(status, json=payload, headers=headers or {}, request=req)


def _unit_vec(dim: int, hot_idx: int) -> list[float]:
    v = [0.0] * dim
    v[hot_idx % dim] = 1.0
    return v


# --------------------------------------------------------------------------- Gemini embeddings
def test_gemini_embeddings_batching_normalization_and_metadata():
    calls = []

    def fake_post(url, headers, json, timeout):
        calls.append((url, headers, len(json["requests"])))
        reqs = json["requests"]
        embs = [{"values": [3.0 if j == 0 else (4.0 if j == 1 else 0.0) for j in range(128)]} for _ in reqs]
        return _embed_resp(200, {"embeddings": embs})

    s = Settings(
        gemini_api_key="AIzaFakeKeyForUnitTest1234567890",
        gemini_embed_dimensions=128,
        embedding_fallback="none",
    )
    emb = Embedder(s, post_fn=fake_post, sleep_fn=lambda _: None)
    # 105 chunks -> 2 batches (100 + 5)
    batch = emb.embed_documents([f"chunk {i}" for i in range(105)])
    assert len(calls) == 2
    assert calls[0][2] == 100 and calls[1][2] == 5
    assert calls[0][1]["x-goog-api-key"] == s.gemini_api_key
    assert batch.backend == "gemini"
    assert batch.model == s.gemini_embed_model
    assert batch.dimensions == 128
    assert batch.chunks_embedded == 105
    assert batch.degraded is False
    assert batch.status == "semantic"
    # Verify L2 normalization (3,4,0... -> 0.6, 0.8, 0...)
    np.testing.assert_allclose(np.linalg.norm(batch.vectors[0]), 1.0, atol=1e-5)


def test_gemini_embeddings_retries_on_429_and_timeout():
    state = {"n": 0}
    sleeps = []

    def fake_post(url, headers, json, timeout):
        state["n"] += 1
        if state["n"] == 1:
            return _embed_resp(429, {"error": {"message": "Quota"}}, headers={"Retry-After": "1.5"})
        if state["n"] == 2:
            raise httpx.ReadTimeout("timed out")
        return _embed_resp(200, {"embeddings": [{"values": _unit_vec(128, 0)}]})

    s = Settings(
        gemini_api_key="AIzaFakeKeyForUnitTest1234567890",
        gemini_embed_dimensions=128,
        embedding_max_retries=3,
    )
    ge = GeminiEmbedder(s, post_fn=fake_post, sleep_fn=sleeps.append)
    vec = ge.embed_query("hello")
    assert vec.shape == (1, 128)
    assert sleeps == [1.5, 2.0]


def test_gemini_embeddings_rejects_empty_and_dimension_mismatch():
    s = Settings(gemini_api_key="AIzaFakeKeyForUnitTest1234567890", gemini_embed_dimensions=128, embedding_max_retries=1)

    empty_ge = GeminiEmbedder(s, post_fn=lambda *a, **kw: _embed_resp(200, {"embeddings": []}), sleep_fn=lambda _: None)
    with pytest.raises(EmbeddingError):
        empty_ge.embed_documents(["text"])

    bad_dim_ge = GeminiEmbedder(
        s,
        post_fn=lambda *a, **kw: _embed_resp(200, {"embeddings": [{"values": [1.0, 2.0, 3.0]}]}),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(EmbeddingError):
        bad_dim_ge.embed_documents(["text"])


def test_strict_mode_refuses_silent_fallback_and_explicit_degraded_mode_labels_it():
    # Strict mode with no key -> must raise EmbeddingError (no silent hashing!)
    strict_no_key = Embedder(Settings(gemini_api_key="", embedding_fallback="none"))
    with pytest.raises(EmbeddingError):
        strict_no_key.embed_documents(["hello"])

    # Strict mode when Gemini fails -> must raise EmbeddingError
    strict_fail = Embedder(
        Settings(gemini_api_key="AIzaFakeKeyForUnitTest1234567890", embedding_fallback="none", embedding_max_retries=1),
        post_fn=lambda *a, **kw: _embed_resp(500, {"error": {"message": "down"}}),
        sleep_fn=lambda _: None,
    )
    with pytest.raises(EmbeddingError):
        strict_fail.embed_documents(["hello"])

    # Explicit degraded mode -> succeeds AND explicitly sets degraded=True
    degraded = Embedder(
        Settings(gemini_api_key="AIzaFakeKeyForUnitTest1234567890", embedding_fallback="hashing", embedding_max_retries=1),
        post_fn=lambda *a, **kw: _embed_resp(500, {"error": {"message": "down"}}),
        sleep_fn=lambda _: None,
    )
    batch = degraded.embed_documents(["hello world"])
    assert batch.backend == "hashing"
    assert batch.degraded is True
    assert batch.status == "degraded_lexical"


# --------------------------------------------------------------------------- Real FAISS tests
def test_real_faiss_index_create_search_save_reload_and_validation(tmp_path):
    if faiss is None: pytest.skip("faiss-cpu DLL unavailable on this OS")

    vecs = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.8, 0.6, 0.0, 0.0],
    ], dtype="float32")
    idx = VectorIndex(vecs)
    assert idx.backend == "faiss"
    assert len(idx) == 3

    hits = idx.search(np.array([[1.0, 0.0, 0.0, 0.0]], dtype="float32"), k=2)
    assert hits[0][0] == 0 and hits[0][1] == pytest.approx(1.0, abs=1e-5)
    assert hits[1][0] == 2 and hits[1][1] == pytest.approx(0.8, abs=1e-5)

    # Atomic persist and reload
    save_dir = tmp_path / "faiss_idx"
    idx.save(save_dir)
    assert (save_dir / "index.faiss").is_file()
    assert (save_dir / "index.meta.json").is_file()

    reloaded = VectorIndex.load(save_dir, expected_dim=4)
    assert reloaded.backend in ("faiss", "numpy")
    assert len(reloaded) == 3
    hits2 = reloaded.search(np.array([[0.0, 1.0, 0.0, 0.0]], dtype="float32"), k=1)
    assert hits2[0][0] == 1 and hits2[0][1] == pytest.approx(1.0, abs=1e-5)

    # Dimension mismatch rejected
    with pytest.raises(VectorStoreError):
        reloaded.search(np.array([[1.0, 0.0]], dtype="float32"), k=1)

    # Empty index rejected
    with pytest.raises(VectorStoreError):
        VectorIndex(np.zeros((0, 4), dtype="float32"))

    # Corrupt index file detected
    (save_dir / "index.faiss").write_bytes(b"corrupted-binary-garbage")
    with pytest.raises(CorruptIndexError):
        VectorIndex.load(save_dir, expected_dim=4)


def test_numpy_fallback_is_explicitly_labelled_and_persists(tmp_path):
    emb = HashingEmbedder(dim=64)
    vecs = emb.embed_documents(["alpha beta", "gamma delta"])
    idx = VectorIndex(vecs, force_numpy=True)
    assert idx.backend == "numpy"
    idx.save(tmp_path / "np_idx")
    reloaded = VectorIndex.load(tmp_path / "np_idx", expected_dim=64)
    assert reloaded.backend == "numpy"
    assert len(reloaded) == 2
