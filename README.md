&lt;div align=&quot;center&quot;&gt;

# Slooze AI Agents

**Evidence-Grounded Web Search Agent (Challenge A) & Persistent Hybrid PDF RAG Agent (Challenge B)**

*One modular Python + FastAPI application with Google Gemini primary + Groq Cloud fallback, genuine SSE streaming, server-side claim verification, interactive local PDF.js citations, and a reproducible evaluation harness.*

[CI](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2Fmohamad-shafeez%2Fslooze-ai-agents%2Factions%2Fworkflows%2Fci.yml)



**[Live Demo (Render)](https://www.google.com/search?q=https%3A%2F%2Fslooze-ai-agents.onrender.com)** · **[Interactive API Docs (/docs)](https://www.google.com/search?q=https%3A%2F%2Fslooze-ai-agents.onrender.com%2Fdocs)** · **[Health Check (/health)](https://www.google.com/search?q=https%3A%2F%2Fslooze-ai-agents.onrender.com%2Fhealth)**

> *Note: Hosted on Render's free tier—the first request after inactivity may take ~50s to wake, and uploaded PDFs reset on container restart.*

&lt;/div&gt;

---

## 1. Overview

This repository implements **both** challenges from the [Slooze — Software Engineer AI Take-Home Challenge](https://github.com/slooze-careers/software-engineering-AI) in a single, self-contained **Python + FastAPI** application with a light-editorial web interface, OpenAPI Swagger documentation (`/docs`), and a command-line interface (`python -m agent.cli`).

| Challenge | Core Capability | Entry Points |
|---|---|---|
| **Challenge A — AI Web Search Agent** | Live Tavily / DuckDuckGo search, canonical deduplication, SSRF-hardened webpage extraction, bounded self-correction, grounded `[S#]` citations, and 9-stage execution timeline | Web UI (`#search`), `POST /api/search`, `POST /api/search/stream`, `python -m agent.cli search "..."` |
| **Challenge B — PDF Summarization & Q&A (RAG)** | Validated PDF ingestion, sentence-aware overlapping chunking, Gemini semantic embeddings, persistent FAISS + SQLite FTS5 hybrid RRF retrieval, full hierarchical summarization, 2-PDF comparison, and interactive local PDF.js viewer | Web UI (`#pdf`), `POST /api/pdf/*`, `GET/DELETE /api/pdf/documents*`, `python -m agent.cli pdf file.pdf` |
| **Shared Verification & Evals** | Server-side claim-by-claim answer verification (`SUPPORTED` / `WEAKLY_SUPPORTED` / `NOT_FOUND`), process-local rate limiting, and reproducible `evals/` benchmarks | `POST /api/verify`, `python -m evals.scripts.run_evals --mode offline` |

---

## 2. Live UI Preview

Captured directly from the live Render deployment (`gemini-3.5-flash-lite` + `gemini-embedding-001` + `faiss` + `tavily`):

| Challenge A — Grounded Web Search | Challenge A — Cited Sources & Telemetry |
|---|---|
| ![Web Search Answer](docs/images/websearch1.png) | ![Web Search Sources](docs/images/websearch2.png) |

| Challenge B — PDF Summary & Document Library | Challenge B — Hybrid RAG & Highlighted PDF.js Citation |
|---|---|
| ![PDF Summary and Library](docs/images/pdfextract1.png) | ![PDF Q&A with Highlighted Citation](docs/images/pdfextract2.png) |

---

## 3. Key Features

### Challenge A — AI Web Search Agent
- **Search Provider Routing:** Supports DuckDuckGo (`ddgs` + pure-Python HTML fallback) and Tavily (`TAVILY_API_KEY`) with explicit `SEARCH_FALLBACK_PROVIDER` routing—never silently pretending another provider ran when falling back.
- **Deduplication & Transparent Ranking:** Canonical URL normalization (strips `www.`, tracking parameters, and fragments); preserves provider relevance scores when supplied and falls back to transparent rank + token-overlap ordering without inventing scores.
- **SSRF-Hardened Webpage Retrieval:** Enforces `http`/`https`, blocks embedded credentials and non-public IPs (including IPv4-mapped IPv6 and mixed DNS answers), disables automatic redirects to re-validate every hop, and caps timeouts, bytes, and content types.
- **Bounded Self-Correction Loop:** Checks round-1 evidence sufficiency and performs at most one targeted, non-repeating follow-up search (`SEARCH_MAX_ITERATIONS=2`) when key query terms are missing.
- **Citation Validation & Execution Timeline:** Validates every `[S#]` inline marker against actually retrieved sources (stripping fabricated IDs) and exposes real elapsed milliseconds for every stage that ran.

### Challenge B — PDF Summarization & RAG Agent
- **Safe PDF Ingestion:** Validates `.pdf` extension, `%PDF-` magic header, encryption, page/chunk/size limits, and filename sanitization (blocking path traversal); rejects scanned/image-only PDFs clearly without pretending OCR ran.
- **Persistent Isolated Storage:** Stores document metadata, chunks, cached summaries, suggested questions, and **SQLite FTS5** keyword indexes in `documents.db`, per-document **FAISS `IndexFlatIP`** indexes in `indexes/<doc_id>/`, and stored PDFs in `files/<doc_id>.pdf`—surviving server restarts with strict cross-document isolation.
- **Hybrid Retrieval (FAISS + SQLite FTS5 BM25 + RRF):** Fuses dense vector ranks and keyword BM25 ranks via Reciprocal Rank Fusion (`k=60`) so exact IDs, figures, names, and conceptual queries all retrieve accurately.
- **Complete Hierarchical Summarization:** Summarizes 100% of extracted chunks in bounded batches with recursive hierarchical reduction (eliminating silent window-dropping on long PDFs) and config-fingerprinted cache invalidation.
- **Two-Document Comparison & Interactive PDF.js Viewer:** Compares two PDFs independently with `[A:P#-C#]` / `[B:P#-C#]` citations; clicking any citation opens the actual stored PDF via pinned local **PDF.js 3.11.174** and highlights matching text segments.

### Shared Engineering Capabilities
- **Unified LLM Abstraction:** **Google Gemini API** primary (`gemini-3.5-flash-lite`) with automatic **Groq Cloud API** fallback (`openai/gpt-oss-120b`)—*not* xAI Grok. Supports both standard and genuine Server-Sent Events (SSE) streaming with keepalive heartbeats, pre-token fallback, and honest mid-stream interruption reporting.
- **Server-Side Answer Verification ("Check this answer"):** Stores evidence snapshots strictly on the server keyed by an opaque, TTL-expiring `answer_id` (purged immediately when a PDF is deleted). Evaluates claims with citation-ID filtering and verbatim/normalized quote checking.
- **Editorial Light UI & Export:** Responsive light-editorial interface with provider/model/fallback/token-usage/latency strips, qualitative evidence-strength labels, auto-suggested PDF questions, follow-up chips, browser-local search history, keyboard shortcuts (`/` and `Ctrl+Enter`), and Markdown export.

---

## 4. Architecture



Full architectural details, security trade-offs, and module contracts are documented in [docs/ARCHITECTURE.md](https://www.google.com/search?q=docs%2FARCHITECTURE.md).

---

## 5. Technology Stack

| Layer | Technologies Used |
|---|---|
| **Backend & API** | Python 3.11 / 3.12, FastAPI, Uvicorn, Pydantic v2, HTTPX |
| **LLM & Embeddings** | Google Gemini API (`gemini-3.5-flash-lite`, `gemini-embedding-001`), Groq Cloud API (`openai/gpt-oss-120b`) |
| **Web Search & Parsing** | Tavily REST API, DuckDuckGo (`ddgs` + HTML fallback), stdlib `HTMLParser` |
| **PDF & Hybrid RAG** | `pypdf`, `faiss-cpu` (`IndexFlatIP`, explicit NumPy fallback), SQLite + FTS5 BM25, Reciprocal Rank Fusion |
| **Frontend** | Vanilla HTML5, CSS3, ES6 JavaScript, pinned local PDF.js `3.11.174` (Apache 2.0) |
| **Testing & CI** | `pytest`, `httpx2` (Starlette TestClient), `reportlab`, GitHub Actions (`.github/workflows/ci.yml`) |

---

## 6. Installation & Quick Start

**Recommended Python:** Python **3.11** or **3.12** (tested in CI on 3.11 and 3.12, and locally on Windows 11).

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install runtime dependencies (or requirements-dev.txt for pytest & evals)
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env               # Windows: copy .env.example .env
```

Edit `.env` and add at least one API key:
- **Google Gemini API** (primary LLM + semantic PDF embeddings): [https://aistudio.google.com/apikey](https://www.google.com/search?q=https%3A%2F%2Faistudio.google.com%2Fapikey)
- **Groq Cloud API** (automatic fallback LLM — *not* xAI Grok): [https://console.groq.com/keys](https://www.google.com/search?q=https%3A%2F%2Fconsole.groq.com%2Fkeys)
- **Tavily API** *(optional — recommended for cloud deployments)*: [https://app.tavily.com](https://www.google.com/search?q=https%3A%2F%2Fapp.tavily.com)

```bash
# 4. Start the application
python -m uvicorn agent.app:app --reload
```

Open in your browser:
- **Web Application:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **Interactive Swagger API Docs:** [http://127.0.0.1:8000/docs](https://www.google.com/search?q=http%3A%2F%2F127.0.0.1%3A8000%2Fdocs)
- **Configuration Health Check:** [http://127.0.0.1:8000/health](https://www.google.com/search?q=http%3A%2F%2F127.0.0.1%3A8000%2Fhealth)

---

## 7. Environment Variables

All variables are documented in [.env.example](https://www.google.com/search?q=.env.example). API keys remain strictly on the backend and are automatically scrubbed from logs and error messages.

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | *(required for Gemini)* | Google Gemini API key (primary LLM & semantic embeddings) |
| `GROQ_API_KEY` | *(optional fallback)* | Groq Cloud API key (`console.groq.com/keys`) |
| `LLM_PROVIDER` / `LLM_FALLBACK_PROVIDER` | `gemini` / `groq` | Primary and fallback LLM order (`gemini`, `groq`, or `none`) |
| `GEMINI_MODEL` / `GROQ_MODEL` | `gemini-3.5-flash-lite` / `openai/gpt-oss-120b` | Active chat model identifiers |
| `GEMINI_EMBED_MODEL` / `GEMINI_EMBED_DIMENSIONS` | `gemini-embedding-001` / `768` | Semantic embedding model and output vector size |
| `EMBEDDING_FALLBACK_MODE` | `none` | `none` (strict semantic) or `hashing` (explicitly labelled degraded lexical mode) |
| `SEARCH_PROVIDER` / `SEARCH_FALLBACK_PROVIDER` | `duckduckgo` / `none` | Live search backend (`duckduckgo` or `tavily` with `TAVILY_API_KEY`) |
| `SEARCH_MAX_RESULTS` / `FETCH_PAGES` / `SEARCH_MAX_ITERATIONS` | `6` / `3` / `2` | Result cap, concurrent page fetches, and bounded self-correction limit |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` / `TOP_K` | `1000` / `200` / `5` | Sentence-aware chunking (in **characters**) and top-K passages |
| `PDF_RETRIEVAL_MODE` / `PDF_MIN_SIMILARITY` | `hybrid` / `0.15` | Retrieval mode (`hybrid`, `semantic`, `keyword`) and heuristic confidence floor |
| `PDF_MAX_SIZE_MB` / `PDF_MAX_PAGES` / `PDF_MAX_CHUNKS` | `20` / `200` / `2000` | PDF upload and extraction guardrails |
| `PDF_STORAGE_DIR` / `MAX_DOCUMENTS` | `data/pdfs` / `25` | Persistent SQLite, FAISS index, and stored PDF directory |
| `RATE_LIMIT_ENABLED` / `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_SECONDS` | `true` / `60` / `60` | Process-local sliding-window rate limiter on expensive `POST` routes |
| `TRUST_PROXY_HEADERS` | `false` | Set `true` behind a reverse proxy (e.g. Render) so rate limiting keys per client IP |

---

## 8. How to Use the Application

1. **Web Search Agent (`Web search` tab):** Type any question (press `/` to focus, `Ctrl+Enter` to submit) and click **Search**. Watch live stage progress and streamed answer deltas. Click inline `[S1]` chips to highlight the source card (showing domain category, retrieval status, and extracted publish date), expand **Execution timeline**, click **Check this answer** for claim-by-claim verification, or click **Export MD**.
2. **PDF Assistant (`PDF assistant` tab):** Drag and drop one or more PDFs into the upload zone. Persisted PDFs appear in the **Document library** across server restarts. Click a suggested question or type your own, click **Summarize document** for complete hierarchical coverage, or click **Compare two PDFs** when 2+ documents are uploaded.
3. **Interactive PDF Citations:** Click any `[P3-C5]`, `[A:P2-C1]`, or `[p2]` badge to open the actual stored PDF beside the answer on that exact page with normalized passage highlighting.
4. **Command Line:**
   ```bash
   python -m agent.cli search "What are the latest specs in MacBook this year?"
   python -m agent.cli pdf paper.pdf "Summarize the document. What methodology was used?"
   python -m agent.cli pdf paper.pdf
   ```

---

## 9. API Reference

Full interactive schemas are available at `/docs`. Core endpoints:

| Method & Path | Purpose |
|---|---|
| `GET /health` | Configuration status (`configured` / `no_llm_configured`), embedding & vector backend |
| `POST /api/search` / `POST /api/search/stream` | Challenge A web search (JSON or genuine SSE streaming with keepalive) |
| `POST /api/pdf/upload` | Validate, extract, chunk, embed, and persist a PDF + FAISS/FTS5 index |
| `GET /api/pdf/documents` / `GET /api/pdf/documents/{doc_id}` | List or inspect persisted document metadata |
| `GET /api/pdf/documents/{doc_id}/file` | Serve stored PDF (`application/pdf`, strict `doc_id` validation) |
| `DELETE /api/pdf/documents/{doc_id}` | Delete document, FAISS index, FTS5 entries, PDF file, and verification records |
| `POST /api/pdf/documents/{doc_id}/suggestions` | Generate/return cached document-specific suggested questions |
| `POST /api/pdf/summarize` | Complete single-pass or hierarchical map-reduce summary |
| `POST /api/pdf/ask` / `POST /api/pdf/ask/stream` | Grounded RAG Q&A (JSON or genuine SSE streaming with keepalive) |
| `POST /api/pdf/compare` | Isolated two-document comparison with `[A:P#-C#]` / `[B:P#-C#]` citations |
| `POST /api/verify` | Server-side claim-by-claim verification using stored evidence (`answer_id`) |

```bash
curl -s http://127.0.0.1:8000/api/search -H 'content-type: application/json' \
  -d '{"query":"What changed in the newest Python release?"}'

curl -s -F file=@paper.pdf http://127.0.0.1:8000/api/pdf/upload
curl -s http://127.0.0.1:8000/api/pdf/ask -H 'content-type: application/json' \
  -d '{"doc_id":"<doc_id>","question":"What methodology was used?"}'
```

---

## 10. Testing & Verification

```bash
pip install -r requirements-dev.txt
python -m compileall -q agent tests evals scripts
python -m pytest -q
node --check static/app.js
python -m pip check
```

### Verified Offline Test Results
- **`python -m pytest -q`:** **`79 passed` on Linux CI / `78 passed, 1 skipped` on Windows with App Control (0 warnings)** — exercises real **FAISS `1.16.1`** (`IndexFlatIP` save/reload/corrupt detection), real **SQLite + FTS5** persistence across simulated restarts, SSRF/redirect/prompt-injection/rate-limit security suites, and mocked HTTP tests for Gemini, Groq Cloud, Tavily, SSE streaming, and answer verification.
- **`node --check static/app.js` & GitHub Actions CI:** Passed across Python 3.11 and 3.12 (`compileall`, `pytest`, `node --check`, offline `evals`, and `git diff --check`).

### Live Provider & Browser Verification
To verify real API keys locally (never commit `.env`):
```bash
python -m scripts.verify_live_providers
```
Verified live against real cloud APIs and in-browser UI (local + Render):
- **Google Gemini:** `gemini-3.5-flash-lite` chat & SSE streaming, plus `gemini-embedding-001` (`768`-dim semantic embeddings).
- **Groq Cloud:** `openai/gpt-oss-120b` chat & SSE streaming.
- **Web Search:** Live Tavily Search (on Render) and DuckDuckGo Search + webpage extraction (locally).
- **Interactive UI:** Verified SSE streaming, Markdown tables, `[S#]` / `[P#-C#]` citation pills, PDF.js highlighting, and unanswerable-question refusal in Chrome.

---

## 11. Evaluation Results (Offline Preliminary Benchmark)

Run reproducibly offline with zero API keys:
```bash
python -m evals.scripts.run_evals --mode offline
```

Full artifacts: [evals/results/offline\_eval\_results.json](https://www.google.com/search?q=evals%2Fresults%2Foffline_eval_results.json), [evals/results/chunk\_size\_comparison.csv](https://www.google.com/search?q=evals%2Fresults%2Fchunk_size_comparison.csv), and [evals/results/SUMMARY.md](https://www.google.com/search?q=evals%2Fresults%2FSUMMARY.md).

### PDF Retrieval Benchmark (10 Questions: 8 Answerable + 2 Unanswerable, Real FAISS + SQLite FTS5)

> **Honesty Note:** This offline benchmark ran with the offline hashing embedder (`degraded_lexical`), **not** live Gemini `gemini-embedding-001` semantic embeddings. These numbers validate the FAISS + FTS5 + RRF pipeline mechanics on a small 5-page benchmark and **do not** establish live semantic retrieval quality. Latency reflects local vector/keyword lookup only (excluding cloud embedding and LLM generation time).

| Requested Mode | Actual Mode Executed | Vector Backend | Recall@1 | Recall@3 | MRR | Fact Coverage | Unanswerable Rejected | Mean Lookup (ms) |
|---|---|---|---:|---:|---:|---:|---|---:|
| `semantic` | `degraded_lexical` | `faiss` | 1.000 | 1.000 | 1.000 | 1.000 | **2/2** | 0.079 |
| `keyword` | `keyword` (FTS5 BM25) | `faiss` | 1.000 | 1.000 | 1.000 | 1.000 | **1/2** | 0.377 |
| `hybrid` | `degraded_lexical` + FTS5 RRF | `faiss` | 1.000 | 1.000 | 1.000 | 1.000 | **1/2** | 0.511 |

### Chunk-Size Comparison (Characters, Hybrid RRF)

| Chunk Size (characters) | Overlap (characters) | Chunks | Recall@1 | Recall@3 | MRR | Mean Lookup (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 100 | 5 | 1.000 | 1.000 | 1.000 | 0.499 |
| 1000 | 200 | 5 | 1.000 | 1.000 | 1.000 | 0.389 |
| 1500 | 250 | 5 | 1.000 | 1.000 | 1.000 | 0.604 |

### Web Citation & Answer Verification Guardrails (Offline)
- **Web Citation Snapshots (`3` cases):** `3/3` passed; `1/1` invalid citation (`[S99]`) caught and stripped (`0.36 ms` mean).
- **Answer Verification Guardrails (`9` manually labelled cases):** Macro-F1 = `1.000` (`3/3` `SUPPORTED`, `3/3` `WEAKLY_SUPPORTED`, `3/3` `NOT_FOUND`, `0.04 ms` mean). This measures deterministic citation-ID filtering and quote-downgrading rules on a small controlled set—not general live LLM verification accuracy.

---

## 12. Design Decisions & Trade-Offs

- **Plain HTTPX over Vendor SDKs:** Keeps dependencies minimal, unifies retry/backoff/redaction/SSE logic across Gemini and Groq Cloud, and makes mocked HTTP tests deterministic.
- **FAISS `IndexFlatIP` + SQLite FTS5 + RRF:** Exact cosine similarity on normalized vectors is fast and lossless for per-document RAG (hundreds to thousands of chunks), while SQLite FTS5 BM25 improves exact IDs/numbers without deploying external database servers. RRF (`k=60`) combines rankings cleanly without calibrating incompatible score scales.
- **Strict Semantic Default (`EMBEDDING_FALLBACK_MODE=none`):** Prevents silently substituting weaker lexical hashing when Gemini embeddings fail; degraded mode requires explicit opt-in and is prominently labelled in both API and UI.
- **Hierarchical Map-Reduce Summarization:** Processes 100% of extracted chunks in bounded windows instead of sampling a fixed subset, trading slightly higher latency on very long documents for complete document coverage.
- **Server-Side Verification Store:** Prevents browser tampering with source evidence by keeping evidence snapshots server-side behind an opaque, TTL-expiring `answer_id`.
- **No Frontend Build Step:** Vanilla HTML/CSS/JS + pinned local PDF.js runs directly from `uvicorn` with zero Node build tooling required.

---

## 13. Security Posture

- **SSRF Defense (`agent/web_fetcher.py`):** Public `http`/`https` only, rejects embedded credentials and private/loopback/link-local/reserved/IPv4-mapped IPv6 addresses (including mixed DNS answers), disables automatic redirects to revalidate every hop, and caps bytes, timeouts, and content types. *Limitation:* Pre-request DNS validation leaves a narrow TOCTOU DNS rebinding window unless outbound egress is also restricted at the OS/network layer.
- **Prompt-Injection Defense:** External webpages, snippets, and PDF excerpts are sanitized (control chars and spoofed delimiter tags stripped) and wrapped in untrusted-data boundaries. *Limitation:* Defense-in-depth reduces risk but does not guarantee absolute immunity.
- **PDF & Storage Hardening:** Filename sanitization blocks path traversal; document IDs are strictly validated (`^[a-f0-9]{12}$`); internal paths, API keys, and stack traces are never exposed in responses or logs.
- **Rate Limiting:** Bounded in-memory sliding-window limiter (`HTTP 429` + `Retry-After`) protects expensive `POST` routes and ignores `X-Forwarded-For` unless `TRUST_PROXY_HEADERS=true`. *Limitation:* Process-local (not shared across multi-worker deployments).

---

## 14. Cloud Data Privacy Disclosure

When live cloud API keys are configured in `.env`, this application is **not** fully offline:
- **Search queries** are transmitted to the configured search provider (DuckDuckGo or Tavily).
- **Retrieved webpage excerpts** are transmitted to Google Gemini or Groq Cloud for answer synthesis and claim verification.
- **Uploaded PDFs** are parsed and stored locally under `PDF_STORAGE_DIR` (excluded from Git via `.gitignore`). When Gemini embeddings are enabled, **extracted PDF chunk text** is sent to Google Gemini (`gemini-embedding-001`); retrieved passages and summarization batches are sent to Google Gemini or Groq Cloud for generation.
- **API keys** remain strictly on the backend and are never sent to the browser.
- External API processing is governed by each third-party provider's own privacy policy and terms of service.

---

## 15. Known Limitations

- **Scanned PDFs:** Image-only PDFs without embedded text are rejected clearly; OCR is out of scope.
- **Webpage extraction:** Arbitrary JS-rendered single-page apps are not executed (static HTML parsing with `3,000`-character bounded extraction).
- **Cloud IP search throttling:** Free-tier cloud hosts (such as Render) can be rate-limited by DuckDuckGo; setting `TAVILY_API_KEY` + `SEARCH_PROVIDER=tavily` resolves this cleanly.
- **Single-turn grounding:** Each question is grounded freshly in retrieved evidence; follow-up suggestions populate the input without carrying unverified prior answers as evidence.
- **Ephemeral free-tier storage:** On Render's free tier, `data/pdfs` resets when the container sleeps or redeploys unless a persistent disk is attached.

---

## 16. Project Structure

```text
slooze-ai-agents/
├── agent/
│   ├── app.py                # FastAPI REST & SSE endpoints (with keepalive), middleware, static hosting
│   ├── cli.py                # Terminal CLI for Challenge A & Challenge B
│   ├── config.py             # Validated environment settings & provider ordering
│   ├── embeddings.py         # Gemini semantic embeddings + explicit-only hashing fallback
│   ├── evidence_check.py     # Server-side VerificationStore & claim-by-claim AnswerVerifier
│   ├── llm.py                # Gemini primary + Groq Cloud fallback (standard & SSE streaming)
│   ├── logging_utils.py      # Consistent logging with automatic secret redaction
│   ├── pdf_rag.py            # PDF extraction, chunking, hybrid RRF RAG, hierarchical summary, compare
│   ├── pdf_store.py          # Persistent SQLite + FTS5 BM25 + isolated FAISS + PDF file store
│   ├── rate_limit.py         # Bounded process-local sliding-window rate limiter
│   ├── schemas.py            # Typed Pydantic request/response contracts
│   ├── vectorstore.py        # Persistent atomic FAISS IndexFlatIP + explicit NumPy fallback
│   ├── web_fetcher.py        # SSRF-hardened redirect-safe webpage fetcher & HTML/date extractor
│   └── web_search.py         # DuckDuckGo/Tavily router, dedup/ranking, self-correction, [S#] validator
├── static/
│   ├── index.html            # Editorial light-theme dual workspace + PDF viewer pane
│   ├── style.css             # Responsive styling (desktop, tablet, mobile)
│   ├── app.js                # SSE streaming, verification UI, PDF.js viewer, library, compare, export
│   └── vendor/pdfjs/         # Pinned local PDF.js 3.11.174 + Apache 2.0 LICENSE.txt
├── evals/                    # Reproducible offline & live benchmarks (datasets, scripts, results)
├── tests/                    # Automated pytest suite (79 tests, 0 warnings)
├── scripts/                  # Safe live-provider verification CLI
├── docs/
│   ├── ARCHITECTURE.md       # Detailed architecture, module contracts & security trade-offs
│   ├── architecture.svg      # System architecture diagram
│   └── images/               # Live Render UI captures embedded in README
├── .github/workflows/ci.yml  # GitHub Actions CI (Python 3.11/3.12, pytest + FAISS, JS check, evals)
├── requirements.txt          # Runtime dependencies
├── requirements-dev.txt      # Development & test dependencies (pytest, reportlab, httpx2)
├── .env.example              # Safe environment configuration template
└── README.md
```
