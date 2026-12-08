<div align="center">

# Slooze AI Agents

### Evidence-grounded web search and a persistent hybrid PDF RAG agent

**Both [Slooze take-home challenges](https://github.com/slooze-careers/software-engineering-AI), one FastAPI app.**
Gemini primary, Groq fallback, real streaming, claim-by-claim verification, and click-to-open PDF citations.

<br>

[![CI](https://github.com/mohamad-shafeez/slooze-ai-agents/actions/workflows/ci.yml/badge.svg)](https://github.com/mohamad-shafeez/slooze-ai-agents/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Gemini](https://img.shields.io/badge/Gemini-3.5%20Flash--Lite-4285F4?logo=googlegemini&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-fallback-F55036)
![FAISS](https://img.shields.io/badge/FAISS-%2B%20SQLite%20FTS5-059669)
![Tests](https://img.shields.io/badge/tests-79%20passing-059669)

<br>

[**Live demo**](https://slooze-ai-agents.onrender.com) &nbsp;|&nbsp;
[**API docs**](https://slooze-ai-agents.onrender.com/docs) &nbsp;|&nbsp;
[**Health check**](https://slooze-ai-agents.onrender.com/health) &nbsp;|&nbsp;
[**Architecture**](docs/ARCHITECTURE.md)

</div>

> [!NOTE]
> The demo runs on Render's free tier. The first request after inactivity can take about 50 seconds to wake, and uploaded PDFs reset when the container restarts.

<br>

<div align="center">

| Challenge A: Grounded web search | Challenge A: Cited sources and telemetry |
|:---:|:---:|
| ![Web search answer](docs/images/websearch1.png) | ![Web search sources](docs/images/websearch2.png) |

| Challenge B: PDF summary and document library | Challenge B: Hybrid RAG with a highlighted citation |
|:---:|:---:|
| ![PDF summary and library](docs/images/pdfextract1.png) | ![PDF Q&A with highlighted citation](docs/images/pdfextract2.png) |

<sub>Captured from the live deployment using Gemini 3.5 Flash-Lite, gemini-embedding-001, FAISS and Tavily.</sub>

</div>

---

## Contents

[Highlights](#highlights) · [Quick start](#quick-start) · [Architecture](#architecture) · [How it works](#how-it-works) · [Using the app](#using-the-app) · [API](#api-reference) · [Configuration](#configuration) · [Testing](#testing-and-verification) · [Evaluation](#evaluation-results) · [Design decisions](#design-decisions-and-trade-offs) · [Security](#security) · [Privacy](#cloud-data-privacy) · [Limitations](#known-limitations) · [Structure](#project-structure)

---

## Highlights

| | |
|---|---|
| **Answers you can check** | Every answer carries inline citations, and **Check this answer** tests each claim against the stored evidence as `SUPPORTED`, `WEAKLY_SUPPORTED` or `NOT_FOUND`. Fabricated citation IDs are stripped. |
| **Citations that open the real page** | Click `[P3-C5]` and the stored PDF opens beside the answer on that page, with the matching passage highlighted (local PDF.js). |
| **Hybrid retrieval** | Per-document FAISS vectors plus SQLite FTS5 BM25, fused with Reciprocal Rank Fusion, so exact numbers and names retrieve as well as concepts. |
| **A real agent loop** | If the first search misses key terms, the agent runs one targeted, non-repeating follow-up search. Every stage is timed and shown in an execution timeline. |
| **Genuine streaming** | Server-Sent Events straight from Gemini or Groq, with keepalives, pre-token fallback, and honest reporting if a stream breaks mid-answer. |
| **Hardened by default** | SSRF-safe fetching with redirect revalidation, prompt-injection boundaries, upload validation, and rate limiting. |
| **Measured, not claimed** | A reproducible `evals/` harness, 79 offline tests, and CI on Python 3.11 and 3.12. |

---

## Quick start

Requires **Python 3.11 or 3.12**.

```bash
# 1. Environment
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure: add at least one API key
cp .env.example .env                 # Windows: copy .env.example .env

# 3. Run
python -m uvicorn agent.app:app --reload
```

Then open **http://127.0.0.1:8000** (app), **/docs** (Swagger) or **/health** (configuration check).

| Key | Used for | Get it |
|---|---|---|
| `GEMINI_API_KEY` | Primary LLM and semantic PDF embeddings | [Google AI Studio](https://aistudio.google.com/apikey) |
| `GROQ_API_KEY` | Automatic fallback LLM (Groq Cloud, not xAI Grok) | [Groq console](https://console.groq.com/keys) |
| `TAVILY_API_KEY` | Optional search backend, recommended for cloud hosting | [Tavily](https://app.tavily.com) |

Check your keys safely, without exposing them:

```bash
python -m scripts.verify_live_providers
```

---

## Architecture

```mermaid
flowchart LR
    UI["Web UI<br/>vanilla JS + PDF.js"] <-->|JSON and SSE| API["FastAPI<br/>agent/app.py"]

    API --> WS["Web search agent<br/>Challenge A"]
    API --> PR["PDF RAG agent<br/>Challenge B"]
    API --> VF["Answer verifier"]

    WS --> SP["Tavily / DuckDuckGo"]
    WS --> WF["SSRF-safe page fetcher"]
    PR --> EMB["Gemini embeddings"]
    PR --> ST[("SQLite FTS5 + FAISS<br/>+ stored PDFs")]
    VF --> VS[("Verification store<br/>TTL, server-side")]

    WS --> LLM["LLM client"]
    PR --> LLM
    VF --> LLM
    LLM --> G["Gemini"]
    LLM -. fallback .-> Q["Groq"]
```

The detailed module contracts and security trade-offs are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), and there is a standalone diagram at [docs/architecture.svg](docs/architecture.svg).

---

## How it works

### Challenge A: web search agent

```mermaid
flowchart LR
    A["Question"] --> B["Normalize and validate"]
    B --> C["Search router<br/>Tavily or DuckDuckGo"]
    C --> D["Deduplicate and rank"]
    D --> E["Fetch top pages<br/>SSRF-safe"]
    E --> F{"Evidence<br/>sufficient?"}
    F -- no --> G["One corrective search"]
    G --> E
    F -- yes --> H["Stream answer<br/>Gemini, then Groq"]
    H --> I["Validate S# citations"]
    I --> J["Answer, sources,<br/>timeline"]
```

1. **Query processing:** validates length, and resolves relative phrases such as "this year" to the actual year.
2. **Search routing:** Tavily or DuckDuckGo, with an explicit fallback that is always reported and never silently substituted.
3. **Deduplication and ranking:** canonical URLs, using the provider's relevance score when there is one and a transparent rank plus keyword-overlap order otherwise.
4. **Page retrieval:** public `http`/`https` only, with every redirect hop revalidated. Pages are parsed for text and publish dates.
5. **Self-correction:** if the evidence is missing key query terms, one focused follow-up search is added (`SEARCH_MAX_ITERATIONS=2`).
6. **Grounded synthesis:** the web evidence is treated as untrusted data, and the answer cites `[S1]`, `[S2]` and so on. Unknown citation IDs are stripped.
7. **Transparency:** each source card shows its domain category, retrieval status and publish date, and the execution timeline shows real elapsed times.

### Challenge B: PDF summarization and Q&A

```mermaid
flowchart LR
    A["PDF upload"] --> B["Validate<br/>type, size, pages"]
    B --> C["Extract text<br/>per page"]
    C --> D["Sentence-aware chunks<br/>with overlap"]
    D --> E["Gemini embeddings"]
    E --> F[("FAISS index")]
    D --> G[("SQLite FTS5")]
    Q["Question"] --> H["Hybrid retrieval<br/>vectors + BM25, RRF k=60"]
    F --> H
    G --> H
    H --> I["Grounded answer<br/>P#-C# citations"]
    I --> J["PDF.js opens the page<br/>and highlights the passage"]
```

1. **Safe ingestion:** checks extension, `%PDF-` header, encryption, size and page limits, and sanitizes the filename. Scanned PDFs are rejected clearly, with no pretend OCR.
2. **Chunking:** sentence-aware chunks of about 1000 characters with 200 overlap that never cross a page, so every citation has an exact page.
3. **Persistent, isolated storage:** each document gets its own FAISS `IndexFlatIP`, FTS5 rows and stored PDF, and all of it survives restarts.
4. **Hybrid retrieval:** dense and keyword rankings are fused with Reciprocal Rank Fusion.
5. **Complete summaries:** 100% of chunks are summarized in bounded batches with recursive reduction, so nothing is silently dropped on long files. Summaries are cached.
6. **Honest answers:** if the document doesn't contain the answer, it says so. `[P#-C#]` citations are validated against the retrieved chunks.
7. **Compare two PDFs:** each document is retrieved independently and cited as `[A:P#-C#]` or `[B:P#-C#]`.

<details>
<summary><b>Full feature list</b></summary>

<br>

**Challenge A**
- Search provider routing for DuckDuckGo (`ddgs` plus a pure-Python HTML fallback) and Tavily, with explicit `SEARCH_FALLBACK_PROVIDER`.
- Canonical URL normalization: strips `www.`, tracking parameters and fragments.
- SSRF-hardened retrieval: blocks embedded credentials, private, loopback, link-local and IPv4-mapped IPv6 addresses (including mixed DNS answers), and caps timeouts, bytes and content types.

**Challenge B**
- Document metadata, chunks, cached summaries and suggested questions in `documents.db`, per-document FAISS indexes in `indexes/<doc_id>/`, and stored PDFs in `files/<doc_id>.pdf`.
- Auto-suggested, document-specific questions.
- Document library: open, view, and delete (which also purges the FAISS index, FTS5 rows and verification records).

**Shared**
- Unified LLM client: Gemini first, Groq fallback, with bounded exponential backoff and `Retry-After` support.
- Server-side verification: evidence snapshots are kept on the server behind an opaque, TTL-expiring `answer_id`, so the browser cannot tamper with them.
- Provider, model, fallback, token-usage and latency strip on every answer.
- Qualitative evidence-strength labels (Strong, Partial, Weak), never presented as probabilities.
- Browser-local search history, Markdown export, and keyboard shortcuts (`/` to focus, `Ctrl+Enter` to submit).

</details>

---

## Using the app

1. **Web search tab:** type a question and press `Ctrl+Enter`. Watch the live stages and the streamed answer. Click an `[S1]` chip to jump to its source card, open the **Execution timeline**, run **Check this answer**, or **Export MD**.
2. **PDF assistant tab:** drop in one or more PDFs, and they appear in the **Document library** across restarts. Click a suggested question or type your own, **Summarize document**, or **Compare two PDFs** once two are uploaded.
3. **Citations:** click any `[P3-C5]`, `[A:P2-C1]` or `[p2]` badge to open the real PDF page with the passage highlighted.
4. **Command line:**

```bash
python -m agent.cli search "What are the latest specs in MacBook this year?"
python -m agent.cli pdf paper.pdf "Summarize the document. What methodology was used?"
python -m agent.cli pdf paper.pdf          # summary only
```

---

## API reference

Interactive schemas are at `/docs`.

| Endpoint | Purpose |
|---|---|
| `GET /health` | Configuration status (`configured` or `no_llm_configured`) plus embedding and vector backend |
| `POST /api/search`, `POST /api/search/stream` | Challenge A, as JSON or streamed over SSE |
| `POST /api/pdf/upload` | Validate, extract, chunk, embed and persist a PDF |
| `GET /api/pdf/documents`, `GET /api/pdf/documents/{doc_id}` | List or inspect stored documents |
| `GET /api/pdf/documents/{doc_id}/file` | Serve the stored PDF (strict `doc_id` validation) |
| `DELETE /api/pdf/documents/{doc_id}` | Remove the document, its indexes, file and verification records |
| `POST /api/pdf/documents/{doc_id}/suggestions` | Cached, document-specific suggested questions |
| `POST /api/pdf/summarize` | Single-pass or hierarchical summary |
| `POST /api/pdf/ask`, `POST /api/pdf/ask/stream` | Grounded Q&A, as JSON or streamed over SSE |
| `POST /api/pdf/compare` | Isolated two-document comparison |
| `POST /api/verify` | Claim-by-claim verification against stored evidence |

```bash
curl -s http://127.0.0.1:8000/api/search -H 'content-type: application/json' \
  -d '{"query":"What changed in the newest Python release?"}'

curl -s -F file=@paper.pdf http://127.0.0.1:8000/api/pdf/upload
curl -s http://127.0.0.1:8000/api/pdf/ask -H 'content-type: application/json' \
  -d '{"doc_id":"<doc_id>","question":"What methodology was used?"}'
```

---

## Configuration

Everything is documented in [`.env.example`](.env.example). API keys stay on the backend and are scrubbed from logs and error messages.

<details>
<summary><b>All environment variables</b></summary>

<br>

| Variable | Default | Description |
|---|---|---|
| `GEMINI_API_KEY` | none | Primary LLM and semantic embeddings |
| `GROQ_API_KEY` | none | Fallback LLM |
| `LLM_PROVIDER` / `LLM_FALLBACK_PROVIDER` | `gemini` / `groq` | Provider order (`gemini`, `groq`, or `none`) |
| `GEMINI_MODEL` / `GROQ_MODEL` | `gemini-3.5-flash-lite` / `openai/gpt-oss-120b` | Chat models |
| `GEMINI_EMBED_MODEL` / `GEMINI_EMBED_DIMENSIONS` | `gemini-embedding-001` / `768` | Embedding model and vector size |
| `EMBEDDING_FALLBACK_MODE` | `none` | `none` for strict semantic, or `hashing` for an explicitly labelled degraded lexical mode |
| `SEARCH_PROVIDER` / `SEARCH_FALLBACK_PROVIDER` | `duckduckgo` / `none` | Search backend and explicit fallback |
| `SEARCH_MAX_RESULTS` / `FETCH_PAGES` / `SEARCH_MAX_ITERATIONS` | `6` / `3` / `2` | Result cap, pages read in full, self-correction limit |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` / `TOP_K` | `1000` / `200` / `5` | Chunking (in characters) and retrieved passages |
| `PDF_RETRIEVAL_MODE` / `PDF_MIN_SIMILARITY` | `hybrid` / `0.15` | `hybrid`, `semantic` or `keyword`, plus a heuristic confidence floor |
| `PDF_MAX_SIZE_MB` / `PDF_MAX_PAGES` / `PDF_MAX_CHUNKS` | `20` / `200` / `2000` | Upload guardrails |
| `PDF_STORAGE_DIR` / `MAX_DOCUMENTS` | `data/pdfs` / `25` | Persistent storage location and cap |
| `RATE_LIMIT_ENABLED` / `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_SECONDS` | `true` / `60` / `60` | Sliding-window limiter on expensive `POST` routes |
| `TRUST_PROXY_HEADERS` | `false` | Set `true` behind a reverse proxy such as Render |

</details>

---

## Testing and verification

```bash
pip install -r requirements-dev.txt
python -m compileall -q agent tests evals scripts
python -m pytest -q
node --check static/app.js
python -m pip check
```

**Offline suite: 79 passing, 0 warnings** (78 passed and 1 skipped on a Windows machine with App Control). It exercises real FAISS (save, reload and corrupt-index detection), real SQLite FTS5 persistence across simulated restarts, the SSRF, redirect, prompt-injection and rate-limit suites, and mocked HTTP for Gemini, Groq, Tavily, SSE streaming and verification. CI runs on Python 3.11 and 3.12.

**Live verification** (run with real keys, `python -m scripts.verify_live_providers`):

| Area | Verified |
|---|---|
| Google Gemini | `gemini-3.5-flash-lite` chat and SSE streaming, `gemini-embedding-001` (768-dim) |
| Groq Cloud | `openai/gpt-oss-120b` chat and SSE streaming |
| Web search | Tavily (on Render) and DuckDuckGo plus page extraction (locally) |
| Browser UI | SSE streaming, Markdown tables, `[S#]` and `[P#-C#]` citations, PDF.js highlighting, and refusal on unanswerable questions, in Chrome |

---

## Evaluation results

Reproduce offline with no API keys:

```bash
python -m evals.scripts.run_evals --mode offline
```

Artifacts: [`offline_eval_results.json`](evals/results/offline_eval_results.json) · [`chunk_size_comparison.csv`](evals/results/chunk_size_comparison.csv) · [`SUMMARY.md`](evals/results/SUMMARY.md)

> [!IMPORTANT]
> **Read these numbers honestly.** The offline benchmark uses the hashing embedder (`degraded_lexical`), **not** live Gemini embeddings, on a small 5-page document. It validates the FAISS, FTS5 and RRF mechanics. It does **not** measure live semantic retrieval quality. Latency covers local lookup only, not cloud embedding or LLM time.

**PDF retrieval** (10 questions: 8 answerable and 2 unanswerable)

| Requested mode | Mode executed | Recall@1 | Recall@3 | MRR | Fact coverage | Unanswerable rejected | Mean lookup |
|---|---|---:|---:|---:|---:|:---:|---:|
| `semantic` | `degraded_lexical` | 1.000 | 1.000 | 1.000 | 1.000 | **2/2** | 0.079 ms |
| `keyword` | FTS5 BM25 | 1.000 | 1.000 | 1.000 | 1.000 | **1/2** | 0.377 ms |
| `hybrid` | `degraded_lexical` + FTS5 RRF | 1.000 | 1.000 | 1.000 | 1.000 | **1/2** | 0.511 ms |

**Chunk-size sensitivity** (hybrid RRF)

| Chunk size | Overlap | Chunks | Recall@1 | Recall@3 | MRR | Mean lookup |
|---:|---:|---:|---:|---:|---:|---:|
| 500 | 100 | 5 | 1.000 | 1.000 | 1.000 | 0.499 ms |
| 1000 | 200 | 5 | 1.000 | 1.000 | 1.000 | 0.389 ms |
| 1500 | 250 | 5 | 1.000 | 1.000 | 1.000 | 0.604 ms |

**Citations and verification guardrails**
- **Web citation snapshots:** 3 of 3 passed, and the 1 fabricated citation (`[S99]`) was caught and stripped.
- **Verification guardrails:** macro-F1 1.000 on 9 hand-labelled cases (3 each of `SUPPORTED`, `WEAKLY_SUPPORTED`, `NOT_FOUND`). This tests the deterministic citation-filtering and quote-checking rules on a small controlled set, not live LLM verification accuracy.

---

## Design decisions and trade-offs

| Decision | Why | Trade-off |
|---|---|---|
| **Plain HTTPX, no vendor SDKs** | Fewer dependencies, one retry, backoff, redaction and SSE path for both providers, deterministic mocked tests | More protocol code to maintain |
| **FAISS `IndexFlatIP` plus SQLite FTS5 plus RRF** | Exact cosine search is fast and lossless at per-document scale, FTS5 handles exact IDs and numbers with no extra server, and RRF fuses incompatible score scales without calibration | Not built for millions of chunks |
| **Strict semantic default** (`EMBEDDING_FALLBACK_MODE=none`) | Never silently swaps in weaker lexical matching when Gemini fails, and the degraded mode is labelled in both the API and the UI | Embedding outages surface as errors rather than quietly degrading |
| **Hierarchical map-reduce summaries** | Covers 100% of the document instead of sampling a subset | Higher latency on very long PDFs |
| **Server-side verification store** | The browser cannot tamper with the evidence a claim is checked against | Short-lived (TTL) records held in memory |
| **No frontend build step** | Vanilla HTML, CSS and JS plus pinned local PDF.js run straight from `uvicorn` | Less structure than a component framework |

---

## Security

- **SSRF defense** (`agent/web_fetcher.py`): public `http`/`https` only, rejects embedded credentials and private, loopback, link-local, reserved and IPv4-mapped IPv6 addresses (including mixed DNS answers), disables automatic redirects to revalidate every hop, and caps bytes, timeouts and content types. *Limitation:* pre-request DNS validation leaves a narrow DNS-rebinding window unless egress is also restricted at the network layer.
- **Prompt-injection defense:** webpage text, snippets and PDF excerpts are sanitized (control characters and spoofed delimiter tags stripped) and wrapped as untrusted data. *Limitation:* this reduces risk but is not absolute immunity.
- **Storage hardening:** filename sanitization blocks path traversal, `doc_id` is strictly validated (`^[a-f0-9]{12}$`), and internal paths, keys and stack traces never appear in responses or logs.
- **Rate limiting:** bounded sliding window (`HTTP 429` with `Retry-After`) on expensive `POST` routes, ignoring `X-Forwarded-For` unless `TRUST_PROXY_HEADERS=true`. *Limitation:* process-local, so not shared across multiple workers.

---

## Cloud data privacy

With live keys configured, this app is **not** fully offline:

- **Search queries** go to the configured search provider (DuckDuckGo or Tavily).
- **Retrieved webpage excerpts** go to Google Gemini or Groq Cloud for answer synthesis and verification.
- **Uploaded PDFs** are parsed and stored locally under `PDF_STORAGE_DIR` (excluded from Git). With Gemini embeddings on, **extracted chunk text** is sent to Google Gemini. Retrieved passages and summarization batches go to Gemini or Groq for generation.
- **API keys** stay on the backend and are never sent to the browser.
- Each provider's own privacy policy and terms govern how it processes that data.

---

## Known limitations

- **Scanned PDFs:** image-only PDFs are rejected with a clear message. OCR is out of scope.
- **JavaScript-rendered pages:** extraction is static HTML only, bounded to 3,000 characters per page.
- **Cloud search throttling:** free-tier hosts can be rate-limited by DuckDuckGo. Set `SEARCH_PROVIDER=tavily` and `TAVILY_API_KEY` for a stable alternative.
- **Single-turn grounding:** every question is grounded freshly in retrieved evidence. Follow-up suggestions fill the input box and do not carry earlier answers forward as evidence.
- **Ephemeral demo storage:** on Render's free tier, `data/pdfs` resets when the container sleeps or redeploys.

---

## Project structure

<details>
<summary><b>Show the file tree</b></summary>

```text
slooze-ai-agents/
├── agent/
│   ├── app.py               # FastAPI REST and SSE endpoints, middleware, static hosting
│   ├── cli.py               # Terminal interface for both challenges
│   ├── config.py            # Validated environment settings and provider ordering
│   ├── embeddings.py        # Gemini embeddings plus explicit-only hashing fallback
│   ├── evidence_check.py    # Verification store and claim-by-claim verifier
│   ├── llm.py               # Gemini primary, Groq fallback, standard and SSE streaming
│   ├── logging_utils.py     # Logging with automatic secret redaction
│   ├── pdf_rag.py           # Extraction, chunking, hybrid RAG, summaries, comparison
│   ├── pdf_store.py         # SQLite + FTS5 + per-document FAISS + PDF file store
│   ├── rate_limit.py        # Bounded sliding-window rate limiter
│   ├── schemas.py           # Typed Pydantic request and response models
│   ├── vectorstore.py       # Persistent FAISS index with explicit NumPy fallback
│   ├── web_fetcher.py       # SSRF-hardened fetcher and HTML/date extractor
│   └── web_search.py        # Search router, ranking, self-correction, citation validation
├── static/                  # index.html, style.css, app.js, vendor/pdfjs (3.11.174)
├── evals/                   # Datasets, scripts and results for reproducible benchmarks
├── tests/                   # 79 automated tests
├── scripts/                 # Live-provider verification CLI
├── docs/                    # ARCHITECTURE.md, architecture.svg, images/
├── .github/workflows/ci.yml # CI: Python 3.11 and 3.12, pytest, JS check, evals
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── README.md
```

</details>

---

<div align="center">
<sub>Built for the Slooze Software Engineer (AI) take-home. Never commit your <code>.env</code> file.</sub>
</div>
