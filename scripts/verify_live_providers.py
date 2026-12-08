"""Safe live-provider verification CLI for local .env credentials.

Never prints API keys or Authorization headers. Skips any provider whose key is unset
and reports exact HTTP/API status, latency, and usage metadata for configured providers.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from agent.config import Settings, get_settings
from agent.embeddings import GeminiEmbedder
from agent.llm import LLMClient
from agent.web_fetcher import fetch_page
from agent.web_search import DuckDuckGoProvider, TavilyProvider, filter_and_rank_results


def main() -> int:
    load_dotenv(Path(".env"))
    st = get_settings()
    report: dict[str, object] = {}

    # 1. DuckDuckGo + Full Webpage Fetch (>400 chars)
    try:
        t0 = time.perf_counter()
        ddg = DuckDuckGoProvider(timeout=15.0, max_retries=2)
        raw = ddg.search("Python FastAPI tutorial", 5)
        ranked = filter_and_rank_results(raw, "Python FastAPI tutorial", 3)
        page_info = None
        if ranked:
            p = fetch_page(ranked[0].url, limit=3000)
            page_info = {
                "url": ranked[0].url, "status": p.status,
                "chars": len(p.text), "title": p.title[:80], "published_date": p.published_date,
            }
        report["duckduckgo"] = {
            "status": "passed", "raw_results": len(raw), "filtered": len(ranked),
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "page_fetch": page_info,
        }
    except Exception as exc:  # noqa: BLE001
        report["duckduckgo"] = {"status": "failed", "error": str(exc)}

    # 2. Gemini Chat + Streaming + Embeddings
    if st.gemini_api_key:
        try:
            g_client = LLMClient(Settings(gemini_api_key=st.gemini_api_key, llm_provider="gemini", llm_fallback_provider="none"))
            res = g_client.generate("Reply in 5 words.", "What is FastAPI?")
            deltas = [ev.delta for ev in g_client.generate_stream("Reply briefly.", "Say hello.") if ev.kind == "delta"]
            ge = GeminiEmbedder(st)
            vecs = ge.embed_documents(["FastAPI is a Python web framework."])
            report["gemini"] = {
                "status": "passed", "model": res.model, "chat_seconds": res.seconds,
                "usage": res.usage, "stream_chars": len("".join(deltas)),
                "embed_model": ge.model, "embed_shape": list(vecs.shape),
            }
        except Exception as exc:  # noqa: BLE001
            report["gemini"] = {"status": "failed", "error": str(exc)}
    else:
        report["gemini"] = {"status": "skipped", "reason": "GEMINI_API_KEY not set"}

    # 3. Groq Cloud Chat + Streaming
    if st.groq_api_key:
        try:
            q_client = LLMClient(Settings(groq_api_key=st.groq_api_key, llm_provider="groq", llm_fallback_provider="none"))
            res = q_client.generate("Reply in 5 words.", "What is FastAPI?")
            deltas = [ev.delta for ev in q_client.generate_stream("Reply briefly.", "Say hello.") if ev.kind == "delta"]
            report["groq"] = {
                "status": "passed", "model": res.model, "chat_seconds": res.seconds,
                "usage": res.usage, "stream_chars": len("".join(deltas)),
            }
        except Exception as exc:  # noqa: BLE001
            report["groq"] = {"status": "failed", "error": str(exc)}
    else:
        report["groq"] = {"status": "skipped", "reason": "GROQ_API_KEY not set"}

    # 4. Tavily Search
    if st.tavily_api_key:
        try:
            t0 = time.perf_counter()
            tv = TavilyProvider(st.tavily_api_key, timeout=15.0)
            res = tv.search("Python FastAPI documentation", 3)
            report["tavily"] = {
                "status": "passed", "results": len(res),
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            }
        except Exception as exc:  # noqa: BLE001
            report["tavily"] = {"status": "failed", "error": str(exc)}
    else:
        report["tavily"] = {"status": "skipped", "reason": "TAVILY_API_KEY not set"}

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
