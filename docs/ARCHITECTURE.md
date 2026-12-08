# Architecture Overview (Through Phase 5)

## High-Level System Layout

```
static/ (index.html, style.css, app.js, vendor/pdfjs/3.11.174)
        │  (REST JSON + Genuine Server-Sent Events + PDF.js Viewer)
        ▼
agent/app.py (FastAPI REST & SSE API, X-Request-ID, RateLimiter middleware, error handlers)
   ├── agent/schemas.py         (Typed Pydantic request/response contracts)
   ├── agent/config.py          (Validated environment settings & provider order)
   ├── agent/logging_utils.py   (Consistent logging + secret redaction filter)
   ├── agent/rate_limit.py      (Bounded process-local sliding-window rate limiter)
   ├── agent/evidence_check.py  (Server-side VerificationStore + AnswerVerifier)
   │
   ├── Challenge A: agent/web_search.py + agent/web_fetcher.py
   │       ├── SearchRouter (DuckDuckGoProvider / TavilyProvider + explicit fallback)
   │       ├── Query validator/normalizer, canonical URL deduplicator & transparent ranker
   │       ├── SSRF-hardened redirect-safe webpage fetcher + HTML/date extractor
   │       ├── Bounded self-correction loop (SEARCH_MAX_ITERATIONS=2, non-repeating query)
   │       └── <evidence> prompt-injection boundary + [S#] citation validator + live SSE trace
   │
   └── Challenge B: agent/pdf_rag.py + agent/pdf_store.py
           ├── PDF validator, filename sanitizer & page-by-page pypdf extractor
           ├── Sentence-aware overlapping chunker (1-based pages, stable P#-C# IDs)
           ├── agent/embeddings.py (Gemini gemini-embedding-001; explicit-only degraded hashing)
           ├── agent/vectorstore.py (Persistent atomic FAISS IndexFlatIP; explicit NumPy fallback)
           ├── agent/pdf_store.py (SQLite metadata/chunks/FTS5 BM25 + isolated FAISS + stored PDFs)
           ├── Hybrid retrieval (FAISS + SQLite FTS5 BM25 fused via Reciprocal Rank Fusion, k=60)
           ├── Hierarchical map-reduce summarizer + confidence-gated streaming RAG + [P#-C#] validator
           └── Two-document PDF comparison ([A:P#-C#] / [B:P#-C#] isolated retrieval)
   │
   ▼
agent/llm.py (LLMClient -> GeminiProvider / GroqProvider: generate + genuine SSE generate_stream)

evals/         Reproducible offline & live benchmark harness (Recall@K, MRR, chunk-size, verification F1)
.github/       GitHub Actions CI workflow (Python 3.11/3.12, pytest + FAISS, JS check, offline evals)
```

## Phase 5 Engineering Additions

1. **Bounded Self-Correction Web Search Loop (`agent/web_search.py`):**
   - Evaluates round-1 query-term coverage and evidence richness (`assess_evidence_sufficiency`).
   - Triggers at most `SEARCH_MAX_ITERATIONS - 1` (default 1) focused follow-up search when key terms are missing, merges and deduplicates URLs, and records only stages that actually occurred in `trace`.
2. **Hybrid PDF Retrieval (`agent/pdf_store.py`, `agent/pdf_rag.py`):**
   - Combines FAISS vector similarity with persistent SQLite FTS5 BM25 keyword search (strictly scoped by `WHERE doc_id = ?`) using Reciprocal Rank Fusion (`rrf_fuse`, `k=60`).
   - Supports `PDF_RETRIEVAL_MODE=hybrid|semantic|keyword` while honestly reporting `degraded_lexical` whenever offline hashing embeddings are active.
3. **API Rate Limiting (`agent/rate_limit.py`, `agent/app.py`):**
   - Bounded in-memory sliding-window limiter (`max_clients=2048`) returning HTTP 429 + `Retry-After` on expensive POST endpoints.
   - Ignores untrusted `X-Forwarded-For` unless `TRUST_PROXY_HEADERS=true`; documented as process-local (not distributed across multi-worker deployments).
4. **Evaluation Harness & CI (`evals/`, `.github/workflows/ci.yml`, `scripts/verify_live_providers.py`):**
   - Offline benchmarks measure Recall@1, Recall@3, MRR, fact coverage, chunk-size sensitivity (500/1000/1500 **characters**), web citation catching, and answer-verification Macro-F1.
   - CI runs offline pytest + FAISS, `compileall`, `node --check static/app.js`, offline evals, and `git diff --check` with minimal `contents: read` permissions and zero secrets.
