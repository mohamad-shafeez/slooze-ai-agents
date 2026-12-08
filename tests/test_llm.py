"""Offline unit tests for the Gemini + Groq Cloud LLM provider abstraction."""
from __future__ import annotations

import httpx
import pytest

from agent.config import Settings
from agent.llm import (
    GEMINI_URL,
    GROQ_URL,
    LLMClient,
    LLMUnavailable,
)


def _json_response(status: int, payload: dict, headers: dict | None = None, url: str = "https://example.test") -> httpx.Response:
    req = httpx.Request("POST", url)
    return httpx.Response(status, json=payload, headers=headers or {}, request=req)


def _gemini_ok(text: str = "Gemini answer") -> httpx.Response:
    return _json_response(
        200,
        {
            "candidates": [{"content": {"parts": [{"text": text}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 5, "totalTokenCount": 17},
        },
        url=GEMINI_URL.format(model="gemini-3.5-flash-lite"),
    )


def _groq_ok(text: str = "Groq answer") -> httpx.Response:
    return _json_response(
        200,
        {
            "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
        },
        url=GROQ_URL,
    )


def test_gemini_primary_success():
    calls = []

    def fake_post(url, headers, json, timeout):
        calls.append((url, headers, json, timeout))
        return _gemini_ok("Hello from Gemini")

    s = Settings(
        gemini_api_key="AIzaFakeKeyForUnitTest1234567890",
        groq_api_key="gsk_FakeKeyForUnitTest1234567890",
        llm_timeout_seconds=15.0,
    )
    client = LLMClient(s, post_fn=fake_post, sleep_fn=lambda _: None)
    res = client.generate("Be brief.", "Say hi.")

    assert res.text == "Hello from Gemini"
    assert res.provider == "gemini"
    assert res.model == s.gemini_model
    assert res.fallback_used is False
    assert res.attempted_providers == ["gemini"]
    assert res.usage == {"input_tokens": 12, "output_tokens": 5, "total_tokens": 17}
    assert len(calls) == 1
    url, headers, payload, timeout = calls[0]
    assert url == GEMINI_URL.format(model=s.gemini_model)
    assert headers["x-goog-api-key"] == s.gemini_api_key
    assert timeout == 15.0
    assert payload["contents"][0]["parts"][0]["text"] == "Say hi."


def test_groq_primary_when_configured():
    calls = []

    def fake_post(url, headers, json, timeout):
        calls.append((url, headers, json, timeout))
        return _groq_ok("Hello from Groq Cloud")

    s = Settings(
        gemini_api_key="AIzaFakeKeyForUnitTest1234567890",
        groq_api_key="gsk_FakeKeyForUnitTest1234567890",
        llm_provider="groq",
        llm_fallback_provider="gemini",
    )
    client = LLMClient(s, post_fn=fake_post, sleep_fn=lambda _: None)
    res = client.generate("Be brief.", "Say hi.")

    assert res.text == "Hello from Groq Cloud"
    assert res.provider == "groq"
    assert res.model == s.groq_model
    assert res.fallback_used is False
    assert calls[0][0] == GROQ_URL
    assert calls[0][1]["Authorization"] == f"Bearer {s.groq_api_key}"


def test_gemini_rate_limit_retries_then_falls_back_to_groq():
    sleeps = []
    urls = []

    def fake_post(url, headers, json, timeout):
        urls.append(url)
        if "generativelanguage.googleapis.com" in url:
            return _json_response(429, {"error": {"message": "Rate limit exceeded"}}, headers={"Retry-After": "2"})
        return _groq_ok("Recovered via Groq")

    s = Settings(
        gemini_api_key="AIzaFakeKeyForUnitTest1234567890",
        groq_api_key="gsk_FakeKeyForUnitTest1234567890",
        llm_max_retries=2,
    )
    client = LLMClient(s, post_fn=fake_post, sleep_fn=sleeps.append)
    res = client.generate("System", "Prompt")

    assert res.text == "Recovered via Groq"
    assert res.provider == "groq"
    assert res.fallback_used is True
    assert res.attempted_providers == ["gemini", "groq"]
    assert len(urls) == 3  # 2 Gemini attempts + 1 Groq attempt
    assert sleeps == [2.0]


def test_gemini_timeout_retries_then_falls_back_to_groq():
    sleeps = []
    attempts = {"gemini": 0, "groq": 0}

    def fake_post(url, headers, json, timeout):
        if "generativelanguage.googleapis.com" in url:
            attempts["gemini"] += 1
            raise httpx.ReadTimeout("timed out")
        attempts["groq"] += 1
        return _groq_ok("Groq after timeout")

    s = Settings(
        gemini_api_key="AIzaFakeKeyForUnitTest1234567890",
        groq_api_key="gsk_FakeKeyForUnitTest1234567890",
        llm_max_retries=2,
    )
    client = LLMClient(s, post_fn=fake_post, sleep_fn=sleeps.append)
    res = client.generate("System", "Prompt")

    assert res.provider == "groq"
    assert res.fallback_used is True
    assert attempts == {"gemini": 2, "groq": 1}
    assert sleeps == [1.0]


def test_non_retryable_401_falls_back_immediately_without_sleeping():
    sleeps = []
    urls = []

    def fake_post(url, headers, json, timeout):
        urls.append(url)
        if "generativelanguage.googleapis.com" in url:
            return _json_response(401, {"error": {"message": "API key invalid"}})
        return _groq_ok("Groq succeeded")

    s = Settings(
        gemini_api_key="AIzaFakeKeyForUnitTest1234567890",
        groq_api_key="gsk_FakeKeyForUnitTest1234567890",
        llm_max_retries=3,
    )
    client = LLMClient(s, post_fn=fake_post, sleep_fn=sleeps.append)
    res = client.generate("System", "Prompt")

    assert res.provider == "groq"
    assert res.fallback_used is True
    assert len(urls) == 2  # no retries on 401
    assert sleeps == []


def test_gemini_blocked_response_falls_back_to_groq():
    def fake_post(url, headers, json, timeout):
        if "generativelanguage.googleapis.com" in url:
            return _json_response(200, {"candidates": [], "promptFeedback": {"blockReason": "SAFETY"}})
        return _groq_ok("Groq fallback text")

    s = Settings(
        gemini_api_key="AIzaFakeKeyForUnitTest1234567890",
        groq_api_key="gsk_FakeKeyForUnitTest1234567890",
    )
    client = LLMClient(s, post_fn=fake_post, sleep_fn=lambda _: None)
    res = client.generate("System", "Prompt")

    assert res.provider == "groq"
    assert res.fallback_used is True


def test_retry_succeeds_on_second_attempt():
    state = {"n": 0}
    sleeps = []

    def fake_post(url, headers, json, timeout):
        state["n"] += 1
        if state["n"] == 1:
            return _json_response(503, {"error": {"message": "Temporarily unavailable"}})
        return _gemini_ok("Succeeded on retry")

    s = Settings(gemini_api_key="AIzaFakeKeyForUnitTest1234567890", llm_max_retries=3)
    client = LLMClient(s, post_fn=fake_post, sleep_fn=sleeps.append)
    res = client.generate("System", "Prompt")

    assert res.text == "Succeeded on retry"
    assert res.provider == "gemini"
    assert res.fallback_used is False
    assert sleeps == [1.0]


def test_fallback_disabled_stops_after_primary():
    urls = []

    def fake_post(url, headers, json, timeout):
        urls.append(url)
        return _json_response(500, {"error": {"message": "Server error"}})

    s = Settings(
        gemini_api_key="AIzaFakeKeyForUnitTest1234567890",
        groq_api_key="gsk_FakeKeyForUnitTest1234567890",
        llm_provider="gemini",
        llm_fallback_provider="none",
        llm_max_retries=1,
    )
    client = LLMClient(s, post_fn=fake_post, sleep_fn=lambda _: None)
    assert client.available() == ["gemini"]
    with pytest.raises(LLMUnavailable):
        client.generate("System", "Prompt")
    assert len(urls) == 1


def test_all_providers_fail_raises_without_leaking_api_keys():
    gemini_secret = "AIzaSuperSecretGeminiKey987654321"
    groq_secret = "gsk_SuperSecretGroqKey987654321"

    def fake_post(url, headers, json, timeout):
        if "generativelanguage.googleapis.com" in url:
            return _json_response(401, {"error": {"message": f"Invalid key {gemini_secret}"}})
        return _json_response(401, {"error": {"message": f"Invalid Bearer {groq_secret}"}})

    s = Settings(gemini_api_key=gemini_secret, groq_api_key=groq_secret, llm_max_retries=1)
    client = LLMClient(s, post_fn=fake_post, sleep_fn=lambda _: None)

    try:
        client.generate("System", "Prompt")
        raise AssertionError("Expected LLMUnavailable")
    except LLMUnavailable as exc:
        msg = str(exc)
        assert gemini_secret not in msg
        assert groq_secret not in msg
        assert "[REDACTED]" in msg


def test_no_configured_providers_raises_clear_error():
    client = LLMClient(Settings())
    assert client.available() == []
    with pytest.raises(LLMUnavailable):
        client.generate("System", "Prompt")


def test_gemini_payload_omits_temperature_for_new_models_only():
    from agent.llm import GeminiProvider

    assert GeminiProvider._supports_temperature("gemini-2.5-flash") is True
    assert GeminiProvider._supports_temperature("gemini-3.5-flash-lite") is False
    assert GeminiProvider._supports_temperature("gemini-4-argon") is False
