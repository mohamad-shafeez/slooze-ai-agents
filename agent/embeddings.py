"""Embedding backends for Challenge B (PDF RAG).

* GeminiEmbedder  - genuine semantic embeddings via Google Gemini API
  (`gemini-embedding-001`, 2,048-token input limit, configurable 128..3072 dims, default 768).
* HashingEmbedder - explicit degraded lexical fallback (hashed unigrams + bigrams).
  Matches shared words, NOT semantic meaning. Never silently substituted for semantic
  embeddings unless `EMBEDDING_FALLBACK_MODE=hashing` is explicitly enabled, and always
  flagged as `degraded=True` in metadata and API responses.

Groq Cloud is strictly a chat-generation LLM provider and is NEVER used or claimed for embeddings.
"""
from __future__ import annotations

import hashlib
import logging
import re
import time
from dataclasses import dataclass
from typing import Callable

import httpx
import numpy as np

from .config import Settings, get_settings
from .logging_utils import redact_secrets

log = logging.getLogger(__name__)

EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
RETRYABLE_EMBED_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
MAX_RETRY_DELAY = 8.0
BATCH_SIZE = 100

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by for from has have how in is it its of on or that the this to was "
    "were what when where which who why with does did do about into than then there their".split()
)


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails or returns invalid vectors."""


def _normalize(m: np.ndarray) -> np.ndarray:
    arr = np.asarray(m, dtype="float32")
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise EmbeddingError("Embedding matrix must be a non-empty 2D array.")
    if not np.all(np.isfinite(arr)):
        raise EmbeddingError("Embedding response contained non-finite (NaN/Inf) values.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (arr / norms).astype("float32")


def _retry_after(headers: httpx.Headers, default_delay: float) -> float:
    raw = headers.get("retry-after")
    if raw:
        try:
            val = float(raw.strip())
            if val > 0:
                return min(val, MAX_RETRY_DELAY)
        except ValueError:
            pass
    return min(default_delay, MAX_RETRY_DELAY)


class HashingEmbedder:
    """Explicitly degraded offline lexical embedder (word unigrams + bigrams)."""

    name = "hashing"
    model = "blake2b-lexical-v1"

    def __init__(self, dim: int = 768):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        words = [w for w in _WORD.findall(text.lower()) if w not in _STOP]
        grams = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
        v = np.zeros(self.dim, dtype="float32")
        for g in grams:
            h = int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "big")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return np.sign(v) * np.sqrt(np.abs(v))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise EmbeddingError("Cannot embed an empty list of chunks.")
        return _normalize(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalize(self._vec(text)[None, :])


class GeminiEmbedder:
    """Semantic embeddings via Google Gemini `batchEmbedContents` API."""

    name = "gemini"

    def __init__(
        self,
        settings: Settings,
        post_fn: Callable[..., httpx.Response] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.s = settings
        self.model = settings.gemini_embed_model
        self.dim = settings.gemini_embed_dimensions
        self.timeout = settings.embedding_timeout_seconds
        self.max_retries = max(1, settings.embedding_max_retries)
        self._post_fn = post_fn or httpx.post
        self._sleep_fn = sleep_fn

    def _call(self, texts: list[str], task: str) -> np.ndarray:
        if not self.s.gemini_api_key:
            raise EmbeddingError("GEMINI_API_KEY is not configured for semantic embeddings.")
        body = {
            "requests": [
                {
                    "model": f"models/{self.model}",
                    "content": {"parts": [{"text": t}]},
                    "taskType": task,
                    "outputDimensionality": self.dim,
                }
                for t in texts
            ]
        }
        url = EMBED_URL.format(model=self.model)
        headers = {"x-goog-api-key": self.s.gemini_api_key, "Content-Type": "application/json"}
        delay = 1.0
        last_err = ""

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._post_fn(url, headers=headers, json=body, timeout=self.timeout)
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_err = redact_secrets(f"{type(exc).__name__}: {exc}", (self.s.gemini_api_key,))
                if attempt < self.max_retries:
                    log.warning(
                        "Gemini embeddings transient error (attempt %d/%d): %s",
                        attempt, self.max_retries, last_err,
                    )
                    self._sleep_fn(min(delay, MAX_RETRY_DELAY))
                    delay *= 2
                    continue
                raise EmbeddingError(f"Gemini embedding request failed: {last_err}") from exc
            except httpx.HTTPError as exc:
                safe = redact_secrets(f"{type(exc).__name__}: {exc}", (self.s.gemini_api_key,))
                raise EmbeddingError(f"Gemini embedding request failed: {safe}") from exc

            if resp.status_code in RETRYABLE_EMBED_STATUSES:
                last_err = redact_secrets(
                    f"HTTP {resp.status_code}: {(resp.text or resp.reason_phrase)[:200]}",
                    (self.s.gemini_api_key,),
                )
                if attempt < self.max_retries:
                    wait = _retry_after(resp.headers, delay)
                    log.warning(
                        "Gemini embeddings returned HTTP %d (attempt %d/%d); retrying in %.1fs",
                        resp.status_code, attempt, self.max_retries, wait,
                    )
                    self._sleep_fn(wait)
                    delay *= 2
                    continue
                raise EmbeddingError(f"Gemini embedding API failed: {last_err}")

            if resp.status_code >= 400:
                safe = redact_secrets((resp.text or resp.reason_phrase)[:240], (self.s.gemini_api_key,))
                raise EmbeddingError(f"Gemini embedding API error (HTTP {resp.status_code}): {safe}")

            try:
                payload = resp.json()
            except ValueError as exc:
                raise EmbeddingError("Gemini embedding API returned invalid JSON.") from exc

            raw_embeddings = payload.get("embeddings") if isinstance(payload, dict) else None
            if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(texts):
                raise EmbeddingError(
                    f"Gemini embedding response count mismatch: expected {len(texts)}, "
                    f"got {len(raw_embeddings) if isinstance(raw_embeddings, list) else 0}."
                )

            rows: list[list[float]] = []
            for idx, item in enumerate(raw_embeddings):
                vals = item.get("values") if isinstance(item, dict) else None
                if not isinstance(vals, list) or len(vals) != self.dim:
                    actual = len(vals) if isinstance(vals, list) else 0
                    raise EmbeddingError(
                        f"Gemini embedding vector {idx} dimension mismatch: expected {self.dim}, got {actual}."
                    )
                rows.append(vals)

            return np.asarray(rows, dtype="float32")

        raise EmbeddingError(f"Gemini embedding API failed: {last_err or 'exhausted retries'}")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise EmbeddingError("Cannot embed an empty list of chunks.")
        batches = [
            self._call(texts[i : i + BATCH_SIZE], "RETRIEVAL_DOCUMENT")
            for i in range(0, len(texts), BATCH_SIZE)
        ]
        return _normalize(np.vstack(batches))

    def embed_query(self, text: str) -> np.ndarray:
        if not text or not text.strip():
            raise EmbeddingError("Cannot embed an empty query.")
        return _normalize(self._call([text], "RETRIEVAL_QUERY"))


@dataclass
class EmbeddingBatch:
    vectors: np.ndarray
    backend: str
    model: str
    dimensions: int
    chunks_embedded: int
    degraded: bool = False
    status: str = "ok"


class Embedder:
    """Uses Gemini semantic embeddings by default; degraded hashing ONLY if explicitly enabled."""

    def __init__(
        self,
        settings: Settings | None = None,
        post_fn: Callable[..., httpx.Response] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.settings = settings or get_settings()
        self._hash = HashingEmbedder(dim=self.settings.gemini_embed_dimensions)
        self._gemini = (
            GeminiEmbedder(self.settings, post_fn=post_fn, sleep_fn=sleep_fn)
            if self.settings.gemini_api_key
            else None
        )

    def _allow_degraded(self) -> bool:
        return self.settings.embedding_fallback == "hashing"

    def embed_documents(self, texts: list[str]) -> EmbeddingBatch:
        if self._gemini:
            try:
                vecs = self._gemini.embed_documents(texts)
                return EmbeddingBatch(
                    vectors=vecs,
                    backend="gemini",
                    model=self._gemini.model,
                    dimensions=int(vecs.shape[1]),
                    chunks_embedded=int(vecs.shape[0]),
                    degraded=False,
                    status="semantic",
                )
            except EmbeddingError as exc:
                if not self._allow_degraded():
                    raise
                log.warning(
                    "Gemini embeddings failed (%s); using explicitly configured degraded hashing fallback.",
                    exc,
                )
        elif not self._allow_degraded():
            raise EmbeddingError(
                "GEMINI_API_KEY is required for semantic PDF embeddings. "
                "Set GEMINI_API_KEY in .env or explicitly set EMBEDDING_FALLBACK_MODE=hashing "
                "for degraded offline lexical retrieval."
            )

        vecs = self._hash.embed_documents(texts)
        return EmbeddingBatch(
            vectors=vecs,
            backend="hashing",
            model=self._hash.model,
            dimensions=int(vecs.shape[1]),
            chunks_embedded=int(vecs.shape[0]),
            degraded=True,
            status="degraded_lexical",
        )

    def embed_query(self, text: str, backend: str) -> np.ndarray:
        if backend == "gemini":
            if not self._gemini:
                raise EmbeddingError(
                    "Document was indexed with Gemini semantic embeddings, but GEMINI_API_KEY is not configured."
                )
            return self._gemini.embed_query(text)
        if backend == "hashing":
            return self._hash.embed_query(text)
        raise EmbeddingError(f"Unsupported embedding backend: {backend!r}")
