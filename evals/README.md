# Evaluation Framework (`evals/`)

Reproducible benchmark suite for Slooze AI Agents covering PDF retrieval (FAISS + SQLite FTS5 BM25 + RRF Hybrid), chunk-size sensitivity (500 / 1000 / 1500 **characters**), web citation validation, and answer verification guardrails.

## Commands

```bash
# Reproducible offline benchmark (zero external API calls or keys required)
python -m evals.scripts.run_evals --mode offline

# Live provider benchmark (runs real DuckDuckGo/webpage fetch + Gemini/Groq/Tavily when keys are in .env)
python -m evals.scripts.run_evals --mode live
```

## Layout

- `datasets/pdf_eval_dataset.json` — Deterministic 5-page enterprise AI report + 10 ground-truth questions (technical IDs, names, exact numbers, dates, abbreviations, conceptual, and 2 unanswerable).
- `datasets/web_eval_dataset.json` — Saved offline web-evidence snapshots for citation validation and insufficient-evidence checks.
- `datasets/verification_eval_dataset.json` — 9 manually labelled claim-verification ground-truth cases (`SUPPORTED`, `WEAKLY_SUPPORTED`, `NOT_FOUND`).
- `scripts/run_evals.py` — Benchmark runner outputting JSON, CSV, and Markdown summary under `results/`.
- `results/` — Generated `offline_eval_results.json`, `chunk_size_comparison.csv`, and `SUMMARY.md`.
