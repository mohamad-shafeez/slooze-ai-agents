"""Foundational tests for configuration validation, secret redaction, and health reporting."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from agent.app import app, clear_dependency_caches, get_llm, get_pdf_agent, get_search_agent
from agent.config import ConfigError, Settings
from agent.llm import LLMClient
from agent.logging_utils import redact_secrets
from agent.pdf_rag import PDFAgent
from agent.web_search import SearchResult, WebSearchAgent
from tests.conftest import FakeLLM


def test_settings_validation_rejects_invalid_values():
    with pytest.raises(ConfigError):
        Settings(llm_provider="xai")
    with pytest.raises(ConfigError):
        Settings(llm_fallback_provider="openai")
    with pytest.raises(ConfigError):
        Settings(search_provider="bing")
    with pytest.raises(ConfigError):
        Settings(chunk_size=200, chunk_overlap=200)
    with pytest.raises(ConfigError):
        Settings(llm_timeout_seconds=0)
    with pytest.raises(ConfigError):
        Settings(llm_max_retries=0)


def test_settings_provider_order_respects_primary_and_fallback():
    s1 = Settings(gemini_api_key="AIzaTest12345678901234", groq_api_key="gsk_Test12345678901234")
    assert s1.provider_order() == ["gemini", "groq"]
    assert s1.configured_providers() == ["gemini", "groq"]

    s2 = Settings(
        gemini_api_key="AIzaTest12345678901234",
        groq_api_key="gsk_Test12345678901234",
        llm_provider="groq",
        llm_fallback_provider="gemini",
    )
    assert s2.provider_order() == ["groq", "gemini"]
    assert s2.configured_providers() == ["groq", "gemini"]

    s3 = Settings(
        gemini_api_key="AIzaTest12345678901234",
        groq_api_key="gsk_Test12345678901234",
        llm_fallback_provider="none",
    )
    assert s3.provider_order() == ["gemini"]
    assert s3.configured_providers() == ["gemini"]


def test_secret_redaction_scrubs_known_tokens():
    raw = "Authorization: Bearer gsk_1234567890abcdef123456 and x-goog-api-key=AIza1234567890abcdef123456"
    clean = redact_secrets(raw)
    assert "gsk_1234567890abcdef123456" not in clean
    assert "AIza1234567890abcdef123456" not in clean
    assert "[REDACTED]" in clean


def test_health_reports_configured_status_without_claiming_live_verification():
    configured_llm = LLMClient(
        Settings(
            gemini_api_key="AIzaTest12345678901234",
            groq_api_key="gsk_Test12345678901234",
        )
    )
    app.dependency_overrides[get_llm] = lambda: configured_llm
    try:
        resp = TestClient(app).get("/health")
        assert resp.status_code == 200
        assert "X-Request-ID" in resp.headers
        body = resp.json()
        assert body["status"] == "configured"
        assert body["llm_providers"] == ["gemini", "groq"]
        assert all(d["live_verified"] is False for d in body["llm_provider_details"])
        assert "does not probe live" in body["status_note"]
    finally:
        app.dependency_overrides.clear()
        clear_dependency_caches()


def test_api_responses_expose_provider_and_cached_summary_metadata(settings, sample_pdf):
    class _StubProvider:
        name = "fake"

        def search(self, query, n):
            return [SearchResult("Doc", "https://example.com/1", "Snippet.")]

    llm = FakeLLM("Grounded answer [1][p2].")
    search_agent = WebSearchAgent(llm, _StubProvider(), settings, fetcher=lambda _: "")
    pdf_agent = PDFAgent(llm, settings=settings)

    app.dependency_overrides[get_search_agent] = lambda: search_agent
    app.dependency_overrides[get_pdf_agent] = lambda: pdf_agent
    client = TestClient(app)
    try:
        sr = client.post("/api/search", json={"query": "test query"})
        assert sr.status_code == 200
        assert sr.json()["provider"] == "fake"
        assert sr.json()["model"] == "fake-model"
        assert sr.json()["fallback_used"] is False

        up = client.post("/api/pdf/upload", files={"file": ("paper.pdf", sample_pdf, "application/pdf")})
        assert up.status_code == 200
        assert up.json()["embedding_degraded"] is True
        doc_id = up.json()["doc_id"]

        s1 = client.post("/api/pdf/summarize", json={"doc_id": doc_id}).json()
        assert s1["provider"] == "fake" and s1["model"] == "fake-model"
        s2 = client.post("/api/pdf/summarize", json={"doc_id": doc_id}).json()
        assert s2["strategy"] == "cached"
        assert s2["provider"] == "fake" and s2["model"] == "fake-model"

        ask = client.post("/api/pdf/ask", json={"doc_id": doc_id, "question": "What methodology was used?"}).json()
        assert ask["provider"] == "fake" and ask["model"] == "fake-model"
    finally:
        app.dependency_overrides.clear()
