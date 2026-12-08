"""Persistent document metadata, chunks, summary cache, and isolated FAISS index store.

Uses SQLite for durable metadata/chunks/summaries and per-document directories
(`<storage_dir>/indexes/<doc_id>/`) for isolated FAISS/NumPy vector indexes.
Survives server restarts while maintaining strict document isolation and safe IDs.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

from .vectorstore import CorruptIndexError, VectorIndex

log = logging.getLogger(__name__)

_DOC_ID_RE = re.compile(r"^[a-f0-9]{12}$")


class DocumentNotFound(KeyError):
    """Raised when a requested document ID does not exist in storage."""


@dataclass
class Chunk:
    id: int
    page: int
    text: str
    doc_id: str = ""
    sequence: int = 0

    @property
    def ref_id(self) -> str:
        return f"P{self.page}-C{self.id}"


@dataclass
class DocumentMetadata:
    doc_id: str
    filename: str
    safe_filename: str
    file_size: int
    pages: int
    chunk_count: int
    uploaded_at: float
    status: str
    embedding_backend: str
    embedding_model: str
    embedding_dimensions: int
    embedding_degraded: bool
    vector_backend: str
    error: str = ""


@dataclass
class IndexedDocument:
    doc_id: str
    filename: str
    pages: int
    chunks: list[Chunk]
    index: VectorIndex
    backend: str
    safe_filename: str = ""
    file_size: int = 0
    embedding_model: str = ""
    embedding_dimensions: int = 768
    embedding_degraded: bool = False
    status: str = "ready"
    error: str = ""
    summary: str | None = None
    summary_cache_key: str = ""
    summary_provider: str = ""
    summary_model: str = ""
    summary_fallback_used: bool = False
    summary_page_refs: list[int] = field(default_factory=list)
    summary_evidence_refs: list[str] = field(default_factory=list)
    summary_batches: int = 0
    suggested_questions: list[str] = field(default_factory=list)
    created: float = field(default_factory=time.time)

    @property
    def chars(self) -> int:
        return sum(len(c.text) for c in self.chunks)

    def metadata(self) -> DocumentMetadata:
        return DocumentMetadata(
            doc_id=self.doc_id,
            filename=self.filename,
            safe_filename=self.safe_filename or self.filename,
            file_size=self.file_size,
            pages=self.pages,
            chunk_count=len(self.chunks),
            uploaded_at=self.created,
            status=self.status,
            embedding_backend=self.backend,
            embedding_model=self.embedding_model,
            embedding_dimensions=self.embedding_dimensions,
            embedding_degraded=self.embedding_degraded,
            vector_backend=self.index.backend,
            error=self.error,
        )


def _validate_doc_id(doc_id: str) -> str:
    if not isinstance(doc_id, str) or not _DOC_ID_RE.match(doc_id):
        raise DocumentNotFound(doc_id)
    return doc_id


class DocumentStore:
    """Thread-safe persistent document store backed by SQLite + isolated FAISS index files.

    When `storage_dir` is None, runs in memory-only mode (useful for lightweight unit tests).
    """

    def __init__(self, max_docs: int = 25, storage_dir: str | Path | None = None):
        self.max_docs = max_docs
        self._storage_dir = Path(storage_dir).resolve() if storage_dir is not None else None
        self._db_path = (self._storage_dir / "documents.db") if self._storage_dir else None
        self._index_root = (self._storage_dir / "indexes") if self._storage_dir else None
        self._files_root = (self._storage_dir / "files") if self._storage_dir else None
        self._mem_pdfs: dict[str, bytes] = {}
        self._cache: OrderedDict[str, IndexedDocument] = OrderedDict()
        self._lock = threading.RLock()

        if self._storage_dir and self._index_root:
            self._storage_dir.mkdir(parents=True, exist_ok=True)
            self._index_root.mkdir(parents=True, exist_ok=True)
            if self._files_root:
                self._files_root.mkdir(parents=True, exist_ok=True)
            self._init_db()

    def _connect(self) -> sqlite3.Connection:
        assert self._db_path is not None
        conn = sqlite3.connect(str(self._db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    safe_filename TEXT NOT NULL,
                    file_size INTEGER NOT NULL,
                    pages INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    uploaded_at REAL NOT NULL,
                    status TEXT NOT NULL,
                    embedding_backend TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    embedding_dimensions INTEGER NOT NULL,
                    embedding_degraded INTEGER NOT NULL,
                    vector_backend TEXT NOT NULL,
                    error TEXT NOT NULL DEFAULT '',
                    summary TEXT,
                    summary_cache_key TEXT NOT NULL DEFAULT '',
                    summary_provider TEXT NOT NULL DEFAULT '',
                    summary_model TEXT NOT NULL DEFAULT '',
                    summary_fallback_used INTEGER NOT NULL DEFAULT 0,
                    summary_page_refs TEXT NOT NULL DEFAULT '[]',
                    summary_evidence_refs TEXT NOT NULL DEFAULT '[]',
                    summary_batches INTEGER NOT NULL DEFAULT 0,
                    suggested_questions TEXT NOT NULL DEFAULT '[]'
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    doc_id TEXT NOT NULL,
                    chunk_id INTEGER NOT NULL,
                    page INTEGER NOT NULL,
                    sequence INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    PRIMARY KEY (doc_id, chunk_id),
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    doc_id UNINDEXED,
                    chunk_id UNINDEXED,
                    text,
                    tokenize = 'unicode61 tokenchars ''-_'''
                );
                """
            )
            cols = {r['name'] for r in conn.execute('PRAGMA table_info(documents)').fetchall()}
            if 'suggested_questions' not in cols:
                conn.execute("ALTER TABLE documents ADD COLUMN suggested_questions TEXT NOT NULL DEFAULT '[]'")

    def _index_dir(self, doc_id: str) -> Path:
        assert self._index_root is not None
        safe_id = _validate_doc_id(doc_id)
        path = (self._index_root / safe_id).resolve()
        if path.parent != self._index_root:
            raise DocumentNotFound(doc_id)
        return path


    def _pdf_path(self, doc_id: str) -> Path:
        assert self._files_root is not None
        safe_id = _validate_doc_id(doc_id)
        path = (self._files_root / f"{safe_id}.pdf").resolve()
        if path.parent != self._files_root:
            raise DocumentNotFound(doc_id)
        return path

    def save_pdf_bytes(self, doc_id: str, data: bytes) -> None:
        with self._lock:
            if self._files_root is None:
                self._mem_pdfs[doc_id] = data
                return
            path = self._pdf_path(doc_id)
            tmp = path.with_suffix(".pdf.tmp")
            tmp.write_bytes(data)
            tmp.replace(path)

    def get_pdf_bytes(self, doc_id: str) -> tuple[bytes, str]:
        """Return (pdf_bytes, safe_filename) for a validated existing document."""
        with self._lock:
            meta = self.get_metadata(doc_id)
            if self._files_root is None:
                raw = self._mem_pdfs.get(doc_id)
                if raw is None:
                    raise DocumentNotFound(doc_id)
                return raw, meta.safe_filename
            path = self._pdf_path(doc_id)
            if not path.is_file():
                raise DocumentNotFound(doc_id)
            return path.read_bytes(), meta.safe_filename

    def save_suggestions(self, doc_id: str, questions: list[str]) -> None:
        with self._lock:
            if doc_id in self._cache:
                self._cache[doc_id].suggested_questions = list(questions)
            if self._storage_dir is None:
                return
            with self._connect() as conn:
                conn.execute(
                    "UPDATE documents SET suggested_questions = ? WHERE doc_id = ?",
                    (json.dumps(questions), doc_id),
                )

    def add(self, doc: IndexedDocument) -> None:
        with self._lock:
            if self._storage_dir is not None:
                _validate_doc_id(doc.doc_id)
                idx_dir = self._index_dir(doc.doc_id)
                doc.index.save(idx_dir)
                with self._connect() as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO documents (
                            doc_id, filename, safe_filename, file_size, pages, chunk_count,
                            uploaded_at, status, embedding_backend, embedding_model,
                            embedding_dimensions, embedding_degraded, vector_backend, error,
                            summary, summary_cache_key, summary_provider, summary_model,
                            summary_fallback_used, summary_page_refs, summary_evidence_refs,
                            summary_batches
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            doc.doc_id, doc.filename, doc.safe_filename or doc.filename,
                            doc.file_size, doc.pages, len(doc.chunks), doc.created,
                            doc.status, doc.backend, doc.embedding_model,
                            doc.embedding_dimensions, int(doc.embedding_degraded),
                            doc.index.backend, doc.error, doc.summary, doc.summary_cache_key,
                            doc.summary_provider, doc.summary_model, int(doc.summary_fallback_used),
                            json.dumps(doc.summary_page_refs), json.dumps(doc.summary_evidence_refs),
                            doc.summary_batches,
                        ),
                    )
                    conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.doc_id,))
                    conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc.doc_id,))
                    conn.executemany(
                        "INSERT INTO chunks (doc_id, chunk_id, page, sequence, text) VALUES (?, ?, ?, ?, ?)",
                        [(doc.doc_id, c.id, c.page, c.sequence, c.text) for c in doc.chunks],
                    )
                    conn.executemany(
                        "INSERT INTO chunks_fts (doc_id, chunk_id, text) VALUES (?, ?, ?)",
                        [(doc.doc_id, c.id, c.text) for c in doc.chunks],
                    )

            self._cache[doc.doc_id] = doc
            self._cache.move_to_end(doc.doc_id)
            self._enforce_limit()

    def _enforce_limit(self) -> None:
        while len(self._cache) > self.max_docs:
            self._cache.popitem(last=False)
        if self._storage_dir is not None:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT doc_id FROM documents ORDER BY uploaded_at DESC"
                ).fetchall()
                stale = [r["doc_id"] for r in rows[self.max_docs :]]
            for doc_id in stale:
                self.delete(doc_id)

    def get(self, doc_id: str) -> IndexedDocument:
        with self._lock:
            if doc_id in self._cache:
                self._cache.move_to_end(doc_id)
                return self._cache[doc_id]
            if self._storage_dir is None:
                raise DocumentNotFound(doc_id)

            _validate_doc_id(doc_id)
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
                ).fetchone()
                if row is None:
                    raise DocumentNotFound(doc_id)
                chunk_rows = conn.execute(
                    "SELECT chunk_id, page, sequence, text FROM chunks WHERE doc_id = ? ORDER BY chunk_id ASC",
                    (doc_id,),
                ).fetchall()

            idx_dir = self._index_dir(doc_id)
            index = VectorIndex.load(idx_dir, expected_dim=int(row["embedding_dimensions"]))
            chunks = [
                Chunk(
                    id=int(cr["chunk_id"]),
                    page=int(cr["page"]),
                    text=str(cr["text"]),
                    doc_id=doc_id,
                    sequence=int(cr["sequence"]),
                )
                for cr in chunk_rows
            ]
            doc = IndexedDocument(
                doc_id=doc_id,
                filename=str(row["filename"]),
                safe_filename=str(row["safe_filename"]),
                file_size=int(row["file_size"]),
                pages=int(row["pages"]),
                chunks=chunks,
                index=index,
                backend=str(row["embedding_backend"]),
                embedding_model=str(row["embedding_model"]),
                embedding_dimensions=int(row["embedding_dimensions"]),
                embedding_degraded=bool(row["embedding_degraded"]),
                status=str(row["status"]),
                error=str(row["error"]),
                summary=row["summary"],
                summary_cache_key=str(row["summary_cache_key"]),
                summary_provider=str(row["summary_provider"]),
                summary_model=str(row["summary_model"]),
                summary_fallback_used=bool(row["summary_fallback_used"]),
                summary_page_refs=json.loads(row["summary_page_refs"] or "[]"),
                summary_evidence_refs=json.loads(row["summary_evidence_refs"] or "[]"),
                summary_batches=int(row["summary_batches"]),
                suggested_questions=json.loads(row["suggested_questions"] or "[]"),
                created=float(row["uploaded_at"]),
            )
            self._cache[doc_id] = doc
            self._cache.move_to_end(doc_id)
            return doc

    def save_summary(self, doc: IndexedDocument) -> None:
        with self._lock:
            self._cache[doc.doc_id] = doc
            if self._storage_dir is None:
                return
            with self._connect() as conn:
                conn.execute(
                    """
                    UPDATE documents SET
                        summary = ?,
                        summary_cache_key = ?,
                        summary_provider = ?,
                        summary_model = ?,
                        summary_fallback_used = ?,
                        summary_page_refs = ?,
                        summary_evidence_refs = ?,
                        summary_batches = ?
                    WHERE doc_id = ?
                    """,
                    (
                        doc.summary,
                        doc.summary_cache_key,
                        doc.summary_provider,
                        doc.summary_model,
                        int(doc.summary_fallback_used),
                        json.dumps(doc.summary_page_refs),
                        json.dumps(doc.summary_evidence_refs),
                        doc.summary_batches,
                        doc.doc_id,
                    ),
                )

    def list_metadata(self) -> list[DocumentMetadata]:
        with self._lock:
            if self._storage_dir is None:
                return [d.metadata() for d in reversed(self._cache.values())]
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY uploaded_at DESC"
                ).fetchall()
            return [
                DocumentMetadata(
                    doc_id=str(r["doc_id"]),
                    filename=str(r["filename"]),
                    safe_filename=str(r["safe_filename"]),
                    file_size=int(r["file_size"]),
                    pages=int(r["pages"]),
                    chunk_count=int(r["chunk_count"]),
                    uploaded_at=float(r["uploaded_at"]),
                    status=str(r["status"]),
                    embedding_backend=str(r["embedding_backend"]),
                    embedding_model=str(r["embedding_model"]),
                    embedding_dimensions=int(r["embedding_dimensions"]),
                    embedding_degraded=bool(r["embedding_degraded"]),
                    vector_backend=str(r["vector_backend"]),
                    error=str(r["error"]),
                )
                for r in rows
            ]

    def get_metadata(self, doc_id: str) -> DocumentMetadata:
        with self._lock:
            if doc_id in self._cache:
                return self._cache[doc_id].metadata()
            if self._storage_dir is None:
                raise DocumentNotFound(doc_id)
            _validate_doc_id(doc_id)
            with self._connect() as conn:
                r = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            if r is None:
                raise DocumentNotFound(doc_id)
            return DocumentMetadata(
                doc_id=str(r["doc_id"]),
                filename=str(r["filename"]),
                safe_filename=str(r["safe_filename"]),
                file_size=int(r["file_size"]),
                pages=int(r["pages"]),
                chunk_count=int(r["chunk_count"]),
                uploaded_at=float(r["uploaded_at"]),
                status=str(r["status"]),
                embedding_backend=str(r["embedding_backend"]),
                embedding_model=str(r["embedding_model"]),
                embedding_dimensions=int(r["embedding_dimensions"]),
                embedding_degraded=bool(r["embedding_degraded"]),
                vector_backend=str(r["vector_backend"]),
                error=str(r["error"]),
            )


    @staticmethod
    def _fts_tokens(query: str) -> list[str]:
        tokens = re.findall(r"[\w\-]+", (query or "").lower(), flags=re.UNICODE)
        stop = {"the", "and", "for", "with", "that", "this", "from", "what", "when", "where", "which", "was", "were", "are", "how", "about", "does", "did"}
        cleaned = [t.strip("-_") for t in tokens if len(t.strip("-_")) >= 2 and t.strip("-_") not in stop]
        if not cleaned:
            cleaned = [t.strip("-_") for t in tokens if len(t.strip("-_")) >= 1]
        # Preserve order, deduplicate, cap at 12 terms
        seen: set[str] = set()
        out: list[str] = []
        for t in cleaned:
            if t not in seen:
                seen.add(t)
                out.append(t)
        return out[:12]

    def rebuild_keyword_index(self, doc_id: str) -> None:
        """Rebuild SQLite FTS5 rows for a document from its persisted chunks."""
        if self._storage_dir is None:
            return
        with self._lock:
            _validate_doc_id(doc_id)
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT chunk_id, text FROM chunks WHERE doc_id = ? ORDER BY chunk_id ASC",
                    (doc_id,),
                ).fetchall()
                conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
                conn.executemany(
                    "INSERT INTO chunks_fts (doc_id, chunk_id, text) VALUES (?, ?, ?)",
                    [(doc_id, int(r["chunk_id"]), str(r["text"])) for r in rows],
                )

    def keyword_search(self, doc_id: str, query: str, k: int = 10) -> list[tuple[int, float]]:
        """Return [(chunk_id, positive_bm25_score)] strictly scoped to doc_id."""
        terms = self._fts_tokens(query)
        if not terms:
            return []
        with self._lock:
            if self._storage_dir is not None:
                _validate_doc_id(doc_id)
                # Quote each term safely for FTS5 OR matching (handles hyphens, numbers, Unicode)
                fts_expr = " OR ".join('"' + t.replace('"', '""') + '"' for t in terms)
                with self._connect() as conn:
                    rows = conn.execute(
                        """
                        SELECT chunk_id, bm25(chunks_fts) AS rank_score
                        FROM chunks_fts
                        WHERE doc_id = ? AND chunks_fts MATCH ?
                        ORDER BY rank_score ASC
                        LIMIT ?
                        """,
                        (doc_id, fts_expr, max(1, int(k))),
                    ).fetchall()
                # SQLite bm25() is lower (more negative) for better matches -> invert to positive score
                return [(int(r["chunk_id"]), round(float(-r["rank_score"]), 4)) for r in rows]

            # Memory-only fallback BM25 scoring
            doc = self._cache.get(doc_id)
            if doc is None:
                raise DocumentNotFound(doc_id)
            scored: list[tuple[int, float]] = []
            for c in doc.chunks:
                low = c.text.lower()
                hits = sum(low.count(t) for t in terms)
                if hits > 0:
                    scored.append((c.id, float(hits) / (1.0 + len(c.text) / 500.0)))
            scored.sort(key=lambda x: (-x[1], x[0]))
            return scored[: max(1, int(k))]

    def delete(self, doc_id: str) -> bool:
        with self._lock:
            existed = self._cache.pop(doc_id, None) is not None
            self._mem_pdfs.pop(doc_id, None)
            if self._storage_dir is not None:
                try:
                    _validate_doc_id(doc_id)
                except DocumentNotFound:
                    return existed
                with self._connect() as conn:
                    conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
                    cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
                    if cur.rowcount > 0:
                        existed = True
                idx_dir = self._index_dir(doc_id)
                if idx_dir.exists():
                    shutil.rmtree(idx_dir, ignore_errors=True)
                pdf_file = self._pdf_path(doc_id)
                if pdf_file.exists():
                    pdf_file.unlink(missing_ok=True)
            return existed


__all__ = [
    "Chunk",
    "CorruptIndexError",
    "DocumentMetadata",
    "DocumentNotFound",
    "DocumentStore",
    "IndexedDocument",
]
