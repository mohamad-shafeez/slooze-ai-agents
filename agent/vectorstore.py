"""Persistent cosine-similarity vector index: FAISS primary with explicit NumPy fallback.

Vectors are expected to be L2-normalized float32 rows so inner product (`IndexFlatIP`)
equals exact cosine similarity. Atomic save/reload preserves indexes across server restarts.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np

try:  # pragma: no cover - depends on platform wheels
    import faiss  # type: ignore
except Exception:  # noqa: BLE001
    faiss = None


class VectorStoreError(RuntimeError):
    """Raised on invalid vector dimensions, empty indexes, or persistence errors."""


class CorruptIndexError(VectorStoreError):
    """Raised when a persisted vector index file is missing or corrupted."""


class VectorIndex:
    def __init__(self, vectors: np.ndarray, *, force_numpy: bool = False):
        arr = np.ascontiguousarray(vectors, dtype="float32")
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise VectorStoreError("VectorIndex requires a non-empty 2D float32 matrix.")
        if not np.all(np.isfinite(arr)):
            raise VectorStoreError("Vectors contain non-finite (NaN/Inf) values.")

        self.dim = int(arr.shape[1])
        self._count = int(arr.shape[0])
        self._vectors: np.ndarray | None = arr
        use_faiss = (faiss is not None) and (not force_numpy)
        self.backend = "faiss" if use_faiss else "numpy"
        self._index = None

        if use_faiss:
            self._index = faiss.IndexFlatIP(self.dim)
            self._index.add(arr)

    @classmethod
    def _from_faiss_index(cls, index, dim: int, count: int) -> "VectorIndex":
        obj = cls.__new__(cls)
        obj.dim = dim
        obj._count = count
        obj._vectors = None
        obj.backend = "faiss"
        obj._index = index
        return obj

    def __len__(self) -> int:
        return self._count

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        if self._count == 0:
            return []
        q = np.ascontiguousarray(query, dtype="float32")
        if q.ndim == 1:
            q = q[None, :]
        if q.ndim != 2 or q.shape[0] != 1:
            raise VectorStoreError(f"Query vector must have shape (1, {self.dim}), got {q.shape}.")
        if q.shape[1] != self.dim:
            raise VectorStoreError(
                f"Query vector dimension mismatch: index expects {self.dim}, got {q.shape[1]}."
            )
        if not np.all(np.isfinite(q)):
            raise VectorStoreError("Query vector contains non-finite values.")

        top_k = max(1, min(int(k), self._count))
        if self.backend == "faiss" and self._index is not None:
            scores, ids = self._index.search(q, top_k)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]

        assert self._vectors is not None
        sims = (self._vectors @ q[0]).astype("float32")
        top = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i])) for i in top]

    def save(self, directory: str | Path) -> None:
        """Atomically persist the vector index and manifest metadata to `directory`."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)

        if self.backend == "faiss" and self._index is not None:
            index_file = target / "index.faiss"
            fd, tmp_name = tempfile.mkstemp(dir=target, prefix=".tmp_faiss_")
            os.close(fd)
            try:
                faiss.write_index(self._index, tmp_name)
                os.replace(tmp_name, index_file)
            except Exception as exc:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise VectorStoreError(f"Failed to persist FAISS index: {exc}") from exc
            data_filename = "index.faiss"
        else:
            assert self._vectors is not None
            index_file = target / "index.npy"
            fd, tmp_name = tempfile.mkstemp(dir=target, prefix=".tmp_npy_", suffix=".npy")
            os.close(fd)
            try:
                np.save(tmp_name, self._vectors)
                os.replace(tmp_name, index_file)
            except Exception as exc:
                if os.path.exists(tmp_name):
                    os.unlink(tmp_name)
                raise VectorStoreError(f"Failed to persist NumPy index: {exc}") from exc
            data_filename = "index.npy"

        meta = {
            "backend": self.backend,
            "dim": self.dim,
            "count": self._count,
            "file": data_filename,
        }
        meta_file = target / "index.meta.json"
        fd, tmp_meta = tempfile.mkstemp(dir=target, prefix=".tmp_meta_")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(meta, fh)
            os.replace(tmp_meta, meta_file)
        except Exception as exc:
            if os.path.exists(tmp_meta):
                os.unlink(tmp_meta)
            raise VectorStoreError(f"Failed to persist index metadata: {exc}") from exc

    @classmethod
    def load(cls, directory: str | Path, expected_dim: int | None = None) -> "VectorIndex":
        """Reload a persisted VectorIndex from `directory`, validating integrity and dimensions."""
        target = Path(directory)
        meta_file = target / "index.meta.json"
        if not meta_file.is_file():
            raise CorruptIndexError("Persisted index metadata is missing.")
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            backend = str(meta["backend"])
            dim = int(meta["dim"])
            count = int(meta["count"])
            data_file = target / str(meta["file"])
        except Exception as exc:
            raise CorruptIndexError(f"Invalid persisted index metadata: {exc}") from exc

        if expected_dim is not None and dim != expected_dim:
            raise CorruptIndexError(f"Persisted index dim {dim} != expected {expected_dim}.")
        if not data_file.is_file():
            raise CorruptIndexError(f"Persisted index file is missing: {data_file.name}")

        if backend == "faiss":
            if faiss is None:
                raise CorruptIndexError("Index was saved with FAISS, but faiss is not installed.")
            try:
                idx = faiss.read_index(str(data_file))
            except Exception as exc:
                raise CorruptIndexError(f"Corrupt FAISS index file: {exc}") from exc
            if idx.d != dim or idx.ntotal != count:
                raise CorruptIndexError(
                    f"FAISS index integrity mismatch: expected ({count}, {dim}), got ({idx.ntotal}, {idx.d})."
                )
            return cls._from_faiss_index(idx, dim=dim, count=count)

        if backend == "numpy":
            try:
                arr = np.load(str(data_file), allow_pickle=False)
            except Exception as exc:
                raise CorruptIndexError(f"Corrupt NumPy index file: {exc}") from exc
            if arr.ndim != 2 or arr.shape != (count, dim):
                raise CorruptIndexError(
                    f"NumPy index shape mismatch: expected ({count}, {dim}), got {arr.shape}."
                )
            return cls(arr, force_numpy=True)

        raise CorruptIndexError(f"Unknown persisted index backend: {backend!r}")
