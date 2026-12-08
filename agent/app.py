"""FastAPI entry point: JSON API, genuine SSE streaming endpoints, and the web UI at /."""
from __future__ import annotations

import json
import logging
import uuid
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import schemas as s
from .config import ConfigError, get_settings
from .embeddings import Embedder, EmbeddingError
from .evidence_check import (
    AnswerVerifier,
    VerificationRecordNotFound,
    VerificationStore,
)
from .llm import LLMClient, LLMUnavailable, StreamInterruptedError
from .logging_utils import configure_logging, redact_secrets
from .pdf_rag import (
    DocumentNotFound,
    DocumentStore,
    PDFAgent,
    PDFError,
    QuestionValidationError,
)
from .rate_limit import RateLimiter
from .vectorstore import VectorStoreError
from .web_search import (
    QueryValidationError,
    SearchConfigError,
    SearchError,
    WebSearchAgent,
    build_provider,
)

try:
    _boot_settings = get_settings()
    configure_logging(_boot_settings.log_level)
except ConfigError:
    configure_logging("INFO")

log = logging.getLogger(__name__)
STATIC = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(
    title="Slooze AI Agents",
    description="Challenge A: AI web search agent. Challenge B: PDF summarisation, comparison, verification & Q&A (RAG).",
    version="1.4.0",
)



_RATE_LIMITED_PREFIXES = (
    "/api/search",
    "/api/pdf/upload",
    "/api/pdf/summarize",
    "/api/pdf/ask",
    "/api/pdf/compare",
    "/api/verify",
)


@lru_cache
def get_rate_limiter() -> RateLimiter:
    st = get_settings()
    return RateLimiter(
        max_requests=st.rate_limit_requests,
        window_seconds=st.rate_limit_window_seconds,
        trust_proxy_headers=st.trust_proxy_headers,
    )


def _is_rate_limited_path(path: str, method: str) -> bool:
    if method.upper() != "POST":
        return False
    if any(path == p or path.startswith(p + "/") for p in _RATE_LIMITED_PREFIXES):
        return True
    if path.startswith("/api/pdf/documents/") and path.endswith("/suggestions"):
        return True
    return False


@app.middleware("http")
async def request_id_middleware(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    request.state.request_id = req_id
    st = get_settings()
    if st.rate_limit_enabled and _is_rate_limited_path(request.url.path, request.method):
        limiter = get_rate_limiter()
        allowed, retry_after = limiter.check(limiter.client_key(request))
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": f"Rate limit exceeded. Try again in {retry_after}s."},
                headers={"Retry-After": str(retry_after), "X-Request-ID": req_id},
            )
    response = await call_next(request)
    response.headers["X-Request-ID"] = req_id
    return response


@app.exception_handler(ConfigError)
async def config_error_handler(request: Request, exc: ConfigError):
    log.error("Configuration error on %s: %s", request.url.path, exc)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Invalid server configuration: {exc}"},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    req_id = getattr(request.state, "request_id", "unknown")
    log.exception("Unhandled error [request_id=%s] on %s", req_id, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error (reference: {req_id})."},
    )


# -- dependencies (overridden in tests) ----------------------------------------------
@lru_cache
def get_llm() -> LLMClient:
    return LLMClient(get_settings())


@lru_cache
def get_verification_store() -> VerificationStore:
    return VerificationStore(max_records=100, ttl_seconds=1800.0)


@lru_cache
def get_verifier() -> AnswerVerifier:
    return AnswerVerifier(get_llm(), get_verification_store())


@lru_cache
def get_search_agent() -> WebSearchAgent:
    st = get_settings()
    return WebSearchAgent(
        get_llm(),
        build_provider(st),
        st,
        verification_store=get_verification_store(),
    )


@lru_cache
def get_pdf_agent() -> PDFAgent:
    st = get_settings()
    return PDFAgent(
        get_llm(),
        Embedder(st),
        DocumentStore(max_docs=st.max_documents, storage_dir=st.pdf_storage_dir),
        st,
        verification_store=get_verification_store(),
    )


def clear_dependency_caches() -> None:
    """Clear cached singletons (useful in tests after monkeypatching env vars)."""
    get_llm.cache_clear()
    get_verification_store.cache_clear()
    get_verifier.cache_clear()
    get_search_agent.cache_clear()
    get_pdf_agent.cache_clear()
    get_rate_limiter.cache_clear()


def _sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _stream_with_keepalive(gen_factory, interval: float = 4.0):
    import queue
    import threading

    q: queue.Queue = queue.Queue()
    sentinel = object()

    def _worker():
        try:
            for chunk in gen_factory():
                q.put(chunk)
        finally:
            q.put(sentinel)

    threading.Thread(target=_worker, daemon=True).start()
    yield ": connected\n\n"
    while True:
        try:
            item = q.get(timeout=interval)
        except queue.Empty:
            yield ": keepalive\n\n"
            continue
        if item is sentinel:
            break
        yield item


# -- system routes ---------------------------------------------------------------------
@app.get("/health", response_model=s.Health, tags=["system"])
def health(llm: LLMClient = Depends(get_llm)):
    st = get_settings()
    providers = llm.available()
    details = (
        [s.ProviderHealth(**item) for item in llm.provider_status()]
        if hasattr(llm, "provider_status")
        else [
            s.ProviderHealth(
                provider=p,
                role="primary" if i == 0 else "fallback",
                model="",
                configured=True,
                live_verified=False,
            )
            for i, p in enumerate(providers)
        ]
    )
    has_gemini = bool(st.gemini_api_key)
    if has_gemini:
        embed_label = f"gemini ({st.gemini_embed_model})"
        embeddings_degraded = False
    elif st.embedding_fallback == "hashing":
        embed_label = "hashing (explicit degraded lexical fallback)"
        embeddings_degraded = True
    else:
        embed_label = "unconfigured (GEMINI_API_KEY required)"
        embeddings_degraded = True

    status = "configured" if providers else "no_llm_configured"
    status_note = (
        "LLM API keys are configured in the environment; /health does not probe live provider APIs."
        if providers
        else "No LLM API keys configured. Set GEMINI_API_KEY and/or GROQ_API_KEY in .env."
    )
    return s.Health(
        status=status,
        status_note=status_note,
        llm_providers=providers,
        llm_provider_details=details,
        search_provider=st.search_provider,
        embeddings=embed_label,
        embeddings_degraded=embeddings_degraded,
        vector_store="faiss" if _has_faiss() else "numpy",
    )


def _has_faiss() -> bool:
    from . import vectorstore
    return vectorstore.faiss is not None


# -- Challenge A routes ----------------------------------------------------------------
@app.post("/api/search", response_model=s.SearchResponse, tags=["Challenge A"])
def search(req: s.SearchRequest, agent: WebSearchAgent = Depends(get_search_agent)):
    try:
        return s.SearchResponse(**asdict(agent.run(req.query)))
    except QueryValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    except SearchConfigError as exc:
        raise HTTPException(503, redact_secrets(str(exc))) from exc
    except SearchError as exc:
        raise HTTPException(502, redact_secrets(str(exc))) from exc
    except LLMUnavailable as exc:
        raise HTTPException(503, redact_secrets(str(exc))) from exc


@app.post("/api/search/stream", tags=["Challenge A"])
def search_stream(req: s.SearchRequest, agent: WebSearchAgent = Depends(get_search_agent)):
    def gen():
        try:
            for kind, payload in agent.run_stream(req.query):
                if kind == "stage":
                    yield _sse("stage", asdict(payload))
                elif kind == "delta":
                    yield _sse("delta", {"text": payload})
                elif kind == "done":
                    yield _sse("done", s.SearchResponse(**asdict(payload)).model_dump())
        except StreamInterruptedError as exc:
            yield _sse("error", {
                "detail": redact_secrets(str(exc)),
                "partial": True,
                "provider": exc.provider,
                "model": exc.model,
            })
        except (QueryValidationError, SearchConfigError, SearchError, LLMUnavailable) as exc:
            yield _sse("error", {"detail": redact_secrets(str(exc)), "partial": False})
        except Exception as exc:  # noqa: BLE001
            log.exception("Unexpected error in /api/search/stream")
            yield _sse("error", {"detail": redact_secrets(str(exc)), "partial": False})

    return StreamingResponse(
        _stream_with_keepalive(gen),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# -- Challenge B routes ----------------------------------------------------------------
@app.post("/api/pdf/upload", response_model=s.UploadResponse, tags=["Challenge B"])
def upload(file: UploadFile = File(...), agent: PDFAgent = Depends(get_pdf_agent)):
    st = get_settings()
    limit = st.max_pdf_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"PDF is larger than {st.max_pdf_mb} MB.")
    try:
        doc = agent.ingest(file.filename or "document.pdf", data)
    except PDFError as exc:
        raise HTTPException(422, str(exc)) from exc
    except EmbeddingError as exc:
        raise HTTPException(503, redact_secrets(str(exc))) from exc
    except VectorStoreError as exc:
        raise HTTPException(500, redact_secrets(str(exc))) from exc
    return s.UploadResponse(
        doc_id=doc.doc_id,
        filename=doc.filename,
        safe_filename=doc.safe_filename,
        file_size=doc.file_size,
        pages=doc.pages,
        chunks=len(doc.chunks),
        status=doc.status,
        embedding_backend=doc.backend,
        embedding_model=doc.embedding_model,
        embedding_dimensions=doc.embedding_dimensions,
        embedding_degraded=doc.embedding_degraded,
        vector_backend=doc.index.backend,
        uploaded_at=doc.created,
    )


@app.get("/api/pdf/documents", response_model=s.DocumentListResponse, tags=["Challenge B"])
def list_documents(agent: PDFAgent = Depends(get_pdf_agent)):
    docs = [s.DocumentInfoOut(**asdict(m)) for m in agent.list_documents()]
    return s.DocumentListResponse(documents=docs)


@app.get("/api/pdf/documents/{doc_id}", response_model=s.DocumentInfoOut, tags=["Challenge B"])
def get_document(doc_id: str, agent: PDFAgent = Depends(get_pdf_agent)):
    try:
        return s.DocumentInfoOut(**asdict(agent.get_document_metadata(doc_id)))
    except DocumentNotFound as exc:
        raise HTTPException(404, "Document not found.") from exc


@app.get("/api/pdf/documents/{doc_id}/file", tags=["Challenge B"])
def get_document_file(doc_id: str, agent: PDFAgent = Depends(get_pdf_agent)):
    try:
        pdf_bytes, safe_name = agent.get_pdf_bytes(doc_id)
    except DocumentNotFound as exc:
        raise HTTPException(404, "Document not found.") from exc
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{safe_name}"',
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "private, max-age=300",
        },
    )


@app.post(
    "/api/pdf/documents/{doc_id}/suggestions",
    response_model=s.SuggestedQuestionsResponse,
    tags=["Challenge B"],
)
def suggest_document_questions(doc_id: str, agent: PDFAgent = Depends(get_pdf_agent)):
    try:
        questions = agent.suggest_questions(doc_id)
    except DocumentNotFound as exc:
        raise HTTPException(404, "Document not found.") from exc
    return s.SuggestedQuestionsResponse(doc_id=doc_id, questions=questions)


@app.delete("/api/pdf/documents/{doc_id}", response_model=s.DeleteDocumentResponse, tags=["Challenge B"])
def delete_document(doc_id: str, agent: PDFAgent = Depends(get_pdf_agent)):
    deleted = agent.delete_document(doc_id)
    if not deleted:
        raise HTTPException(404, "Document not found.")
    return s.DeleteDocumentResponse(doc_id=doc_id, deleted=True)


@app.post("/api/pdf/summarize", response_model=s.SummarizeResponse, tags=["Challenge B"])
def summarize(req: s.SummarizeRequest, agent: PDFAgent = Depends(get_pdf_agent)):
    try:
        return s.SummarizeResponse(**asdict(agent.summarize(req.doc_id)))
    except DocumentNotFound as exc:
        raise HTTPException(404, "Document not found. Upload it again.") from exc
    except LLMUnavailable as exc:
        raise HTTPException(503, redact_secrets(str(exc))) from exc


@app.post("/api/pdf/ask", response_model=s.AskResponse, tags=["Challenge B"])
def ask(req: s.AskRequest, agent: PDFAgent = Depends(get_pdf_agent)):
    try:
        return s.AskResponse(**asdict(agent.ask(req.doc_id, req.question)))
    except QuestionValidationError as exc:
        raise HTTPException(422, str(exc)) from exc
    except DocumentNotFound as exc:
        raise HTTPException(404, "Document not found. Upload it again.") from exc
    except EmbeddingError as exc:
        raise HTTPException(503, redact_secrets(str(exc))) from exc
    except LLMUnavailable as exc:
        raise HTTPException(503, redact_secrets(str(exc))) from exc
    except VectorStoreError as exc:
        raise HTTPException(500, redact_secrets(str(exc))) from exc


@app.post("/api/pdf/ask/stream", tags=["Challenge B"])
def ask_stream(req: s.AskRequest, agent: PDFAgent = Depends(get_pdf_agent)):
    def gen():
        try:
            for kind, payload in agent.ask_stream(req.doc_id, req.question):
                if kind == "stage":
                    yield _sse("stage", payload)
                elif kind == "delta":
                    yield _sse("delta", {"text": payload})
                elif kind == "done":
                    yield _sse("done", s.AskResponse(**asdict(payload)).model_dump())
        except StreamInterruptedError as exc:
            yield _sse("error", {
                "detail": redact_secrets(str(exc)),
                "partial": True,
                "provider": exc.provider,
                "model": exc.model,
            })
        except (QuestionValidationError, DocumentNotFound, EmbeddingError, LLMUnavailable, VectorStoreError) as exc:
            yield _sse("error", {"detail": redact_secrets(str(exc)), "partial": False})
        except Exception as exc:  # noqa: BLE001
            log.exception("Unexpected error in /api/pdf/ask/stream")
            yield _sse("error", {"detail": redact_secrets(str(exc)), "partial": False})

    return StreamingResponse(
        _stream_with_keepalive(gen),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/pdf/compare", response_model=s.CompareResponse, tags=["Challenge B"])
def compare_pdfs(req: s.CompareRequest, agent: PDFAgent = Depends(get_pdf_agent)):
    try:
        return s.CompareResponse(**asdict(agent.compare(req.doc_id_a, req.doc_id_b, req.question)))
    except PDFError as exc:
        raise HTTPException(422, str(exc)) from exc
    except DocumentNotFound as exc:
        raise HTTPException(404, "One or both selected documents were not found.") from exc
    except EmbeddingError as exc:
        raise HTTPException(503, redact_secrets(str(exc))) from exc
    except LLMUnavailable as exc:
        raise HTTPException(503, redact_secrets(str(exc))) from exc


# -- Answer Verification route (Challenge A & B) ---------------------------------------
@app.post("/api/verify", response_model=s.VerificationResponse, tags=["Verification"])
def verify_answer(req: s.VerifyRequest, verifier: AnswerVerifier = Depends(get_verifier)):
    try:
        return s.VerificationResponse(**asdict(verifier.verify(req.answer_id)))
    except VerificationRecordNotFound as exc:
        raise HTTPException(404, str(exc)) from exc
    except LLMUnavailable as exc:
        raise HTTPException(503, redact_secrets(str(exc))) from exc


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
