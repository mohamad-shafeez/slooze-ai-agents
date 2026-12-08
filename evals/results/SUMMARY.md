# Evaluation Summary (Offline Reproducible Benchmark)

- **Timestamp (UTC):** 2026-12-08T09:48:51.340214+00:00
- **Mode:** `offline` (zero external API calls; offline lexical embeddings + real FAISS + real SQLite FTS5)
- **Dataset Hashes:** PDF=`5c555551ed33a4d7`, Web=`2890dc30065e331b`, Verification=`93b30e03c56eef98`

## 1. PDF Retrieval Comparison (Degraded Lexical FAISS vs. SQLite FTS5 Keyword vs. RRF Hybrid)

| Requested Mode | Actual Mode | Vector Backend | Recall@1 | Recall@3 | MRR | Fact Coverage | Unanswerable Rejected | Mean Latency (ms) |
|---|---|---|---:|---:|---:|---:|---|---:|
| semantic | degraded_lexical | faiss | 1.000 | 1.000 | 1.000 | 1.000 | 2/2 | 0.067 |
| keyword | keyword | faiss | 1.000 | 1.000 | 1.000 | 1.000 | 1/2 | 0.273 |
| hybrid | degraded_lexical | faiss | 1.000 | 1.000 | 1.000 | 1.000 | 1/2 | 0.370 |

## 2. Chunk-Size Sensitivity (Characters, Hybrid RRF)

| Chunk Size (chars) | Overlap (chars) | Chunks | Recall@1 | Recall@3 | MRR | Fact Coverage | Mean Latency (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 500 | 100 | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 0.291 |
| 1000 | 200 | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 0.295 |
| 1500 | 250 | 5 | 1.000 | 1.000 | 1.000 | 1.000 | 0.396 |

## 3. Web Citation Validation (Offline Snapshots)

- Cases passed: **3/3** | Invalid citations caught & stripped: **1/1** | Mean pipeline latency: **0.35 ms**

## 4. Answer Verification Guardrail Benchmark

- Cases evaluated: **9** | Macro-F1: **1.000** | Mean verify latency: **0.04 ms**
- Per-class F1: SUPPORTED=1.000, WEAKLY_SUPPORTED=1.000, NOT_FOUND=1.000

## Honest Scope & Limitations

- Offline PDF numbers measure real FAISS + SQLite FTS5 BM25 + RRF behavior using the offline hashing embedder (not live Gemini `gemini-embedding-001` semantic embeddings).
- Sample size is compact (10 PDF questions, 3 web snapshots, 9 verification cases); latency figures are preliminary measurements.
- Run `python -m evals.scripts.run_evals --mode live` with `.env` API keys to benchmark live Gemini, Groq Cloud, DuckDuckGo, and Tavily.
