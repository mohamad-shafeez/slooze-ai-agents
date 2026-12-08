"""Unified LLM client with clean provider abstraction: Google Gemini + Groq Cloud.

Default provider order:
1. Google Gemini API (https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent)
2. Groq Cloud API (https://api.groq.com/openai/v1/chat/completions) — NOT xAI Grok.

Supports both standard generation and genuine Server-Sent Events (SSE) streaming:
- Gemini streaming: `:streamGenerateContent?alt=sse`
- Groq Cloud streaming: `chat/completions` with `"stream": true`
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator, Protocol

import httpx

from .config import Settings, get_settings
from .logging_utils import redact_secrets

log = logging.getLogger(__name__)

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_STREAM_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
MAX_RETRY_DELAY_SECONDS = 8.0


class LLMError(RuntimeError):
    """Base error raised by LLM providers."""


class ProviderRequestError(LLMError):
    """Single provider call failed with a structured reason."""

    def __init__(self, provider: str, message: str, status_code: int | None = None,
                 retryable: bool = False):
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable


class LLMUnavailable(LLMError):
    """No configured provider could produce an answer."""


class StreamInterruptedError(LLMError):
    """Streaming failed AFTER partial content was already emitted to the caller."""

    def __init__(self, provider: str, model: str, message: str, partial_text: str):
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.partial_text = partial_text


@dataclass
class LLMResult:
    text: str
    provider: str
    model: str
    seconds: float
    fallback_used: bool = False
    attempted_providers: list[str] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)


@dataclass
class LLMStreamEvent:
    """Single event emitted by LLMClient.generate_stream."""
    kind: str  # "delta" | "done"
    delta: str = ""
    result: LLMResult | None = None


class LLM(Protocol):
    def generate(self, system: str, prompt: str, temperature: float = 0.2,
                 max_tokens: int = 2048) -> LLMResult: ...

    def available(self) -> list[str]: ...


class LLMProvider(Protocol):
    name: str
    model: str

    def generate(self, system: str, prompt: str, temperature: float,
                 max_tokens: int) -> tuple[str, dict[str, int]]: ...

    def generate_stream(self, system: str, prompt: str, temperature: float,
                        max_tokens: int) -> Iterator[tuple[str, dict[str, int] | None]]: ...


def _retry_after_seconds(headers: httpx.Headers, default_delay: float) -> float:
    raw = headers.get("retry-after")
    if raw:
        try:
            val = float(raw.strip())
            if val > 0:
                return min(val, MAX_RETRY_DELAY_SECONDS)
        except ValueError:
            pass
    return min(default_delay, MAX_RETRY_DELAY_SECONDS)


def _extract_error_detail(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])[:240]
            if isinstance(err, str) and err:
                return err[:240]
            if data.get("message"):
                return str(data["message"])[:240]
    except Exception:  # noqa: BLE001
        pass
    return (resp.text or resp.reason_phrase or f"HTTP {resp.status_code}").strip()[:240]


class _BaseHTTPProvider:
    name: str = ""
    model: str = ""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout: float = 60.0,
        max_retries: int = 3,
        post_fn: Callable[..., httpx.Response] | None = None,
        stream_fn: Callable | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max(1, max_retries)
        self._post_fn = post_fn or httpx.post
        self._stream_fn = stream_fn or httpx.stream
        self._sleep_fn = sleep_fn

    def _post_json(self, url: str, headers: dict[str, str], payload: dict) -> dict:
        delay = 1.0
        last_error: ProviderRequestError | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._post_fn(url, headers=headers, json=payload, timeout=self.timeout)
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                msg = redact_secrets(f"{type(exc).__name__}: {exc}", (self.api_key,))
                last_error = ProviderRequestError(self.name, msg, retryable=True)
                if attempt < self.max_retries:
                    log.warning(
                        "LLM %s transient network error (attempt %d/%d): %s",
                        self.name, attempt, self.max_retries, msg,
                    )
                    self._sleep_fn(min(delay, MAX_RETRY_DELAY_SECONDS))
                    delay *= 2
                    continue
                raise last_error from exc
            except httpx.HTTPError as exc:
                msg = redact_secrets(f"{type(exc).__name__}: {exc}", (self.api_key,))
                raise ProviderRequestError(self.name, msg, retryable=False) from exc

            if resp.status_code in RETRYABLE_STATUS_CODES:
                detail = redact_secrets(_extract_error_detail(resp), (self.api_key,))
                last_error = ProviderRequestError(
                    self.name,
                    f"HTTP {resp.status_code}: {detail}",
                    status_code=resp.status_code,
                    retryable=True,
                )
                if attempt < self.max_retries:
                    wait = _retry_after_seconds(resp.headers, delay)
                    log.warning(
                        "LLM %s returned HTTP %d (attempt %d/%d); retrying in %.1fs",
                        self.name, resp.status_code, attempt, self.max_retries, wait,
                    )
                    self._sleep_fn(wait)
                    delay *= 2
                    continue
                raise last_error

            if resp.status_code >= 400:
                detail = redact_secrets(_extract_error_detail(resp), (self.api_key,))
                raise ProviderRequestError(
                    self.name,
                    f"HTTP {resp.status_code}: {detail}",
                    status_code=resp.status_code,
                    retryable=False,
                )

            try:
                data = resp.json()
            except ValueError as exc:
                raise ProviderRequestError(
                    self.name, "Invalid JSON response from provider.", status_code=resp.status_code
                ) from exc

            if not isinstance(data, dict):
                raise ProviderRequestError(
                    self.name, "Unexpected non-object JSON payload from provider."
                )
            return data

        raise last_error or ProviderRequestError(self.name, "Exhausted retries without response.")


class GeminiProvider(_BaseHTTPProvider):
    """Google Gemini API provider using generateContent and streamGenerateContent."""

    name = "gemini"

    @staticmethod
    def _supports_temperature(model: str) -> bool:
        """Gemini 3.5+ / 4 models deprecate sampling parameters (they are ignored or rejected)."""
        m = re.match(r"gemini-(\d+)(?:\.(\d+))?", model or "")
        if not m:
            return True
        major, minor = int(m.group(1)), int(m.group(2) or 0)
        return (major, minor) < (3, 5)

    def _payload(self, system: str, prompt: str, temperature: float, max_tokens: int) -> dict:
        config: dict = {"maxOutputTokens": max_tokens}
        if self._supports_temperature(self.model):
            config["temperature"] = temperature
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": config,
        }

    def _headers(self) -> dict[str, str]:
        return {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}

    @staticmethod
    def _parse_usage(data: dict) -> dict[str, int]:
        usage_raw = data.get("usageMetadata") or {}
        usage: dict[str, int] = {}
        if isinstance(usage_raw.get("promptTokenCount"), int):
            usage["input_tokens"] = usage_raw["promptTokenCount"]
        if isinstance(usage_raw.get("candidatesTokenCount"), int):
            usage["output_tokens"] = usage_raw["candidatesTokenCount"]
        if isinstance(usage_raw.get("totalTokenCount"), int):
            usage["total_tokens"] = usage_raw["totalTokenCount"]
        return usage

    def generate(self, system: str, prompt: str, temperature: float,
                 max_tokens: int) -> tuple[str, dict[str, int]]:
        data = self._post_json(
            GEMINI_URL.format(model=self.model),
            self._headers(),
            self._payload(system, prompt, temperature, max_tokens),
        )
        candidates = data.get("candidates") or []
        if not candidates:
            block = (data.get("promptFeedback") or {}).get("blockReason")
            reason = f"blocked ({block})" if block else "no candidates returned"
            raise ProviderRequestError(self.name, f"Gemini returned no text: {reason}.")

        first = candidates[0] or {}
        parts = (first.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
        if not text:
            finish = first.get("finishReason", "UNKNOWN")
            raise ProviderRequestError(self.name, f"Gemini returned empty text (finishReason={finish}).")
        return text, self._parse_usage(data)

    def generate_stream(self, system: str, prompt: str, temperature: float,
                        max_tokens: int) -> Iterator[tuple[str, dict[str, int] | None]]:
        url = GEMINI_STREAM_URL.format(model=self.model)
        payload = self._payload(system, prompt, temperature, max_tokens)
        headers = self._headers()
        usage: dict[str, int] = {}
        emitted = False

        try:
            with self._stream_fn("POST", url, headers=headers, json=payload, timeout=self.timeout) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    detail = redact_secrets(_extract_error_detail(resp), (self.api_key,))
                    raise ProviderRequestError(
                        self.name,
                        f"HTTP {resp.status_code}: {detail}",
                        status_code=resp.status_code,
                        retryable=(resp.status_code in RETRYABLE_STATUS_CODES),
                    )
                for line in resp.iter_lines():
                    if not line:
                        continue
                    s = line.decode("utf-8", errors="ignore") if isinstance(line, bytes) else line
                    if not s.startswith("data:"):
                        continue
                    raw = s[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(raw)
                    except ValueError:
                        continue
                    u = self._parse_usage(chunk)
                    if u:
                        usage = u
                    candidates = chunk.get("candidates") or []
                    if not candidates:
                        continue
                    parts = ((candidates[0] or {}).get("content") or {}).get("parts") or []
                    delta = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
                    if delta:
                        emitted = True
                        yield delta, None
        except ProviderRequestError:
            raise
        except httpx.HTTPError as exc:
            msg = redact_secrets(f"{type(exc).__name__}: {exc}", (self.api_key,))
            raise ProviderRequestError(self.name, msg, retryable=True) from exc

        if not emitted:
            raise ProviderRequestError(self.name, "Gemini stream ended without emitting any text.")
        yield "", usage


class GroqProvider(_BaseHTTPProvider):
    """Groq Cloud API provider (OpenAI-compatible chat completions, NOT xAI Grok)."""

    name = "groq"

    def _payload(self, system: str, prompt: str, temperature: float, max_tokens: int,
                 stream: bool = False) -> dict:
        safe_temp = max(0.0, min(float(temperature), 2.0))
        body: dict = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": safe_temp,
            "max_tokens": min(max_tokens, 4096),
        }
        if stream:
            body["stream"] = True
        return body

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

    @staticmethod
    def _parse_usage(data: dict) -> dict[str, int]:
        usage_raw = data.get("usage") or (data.get("x_groq") or {}).get("usage") or {}
        usage: dict[str, int] = {}
        if isinstance(usage_raw.get("prompt_tokens"), int):
            usage["input_tokens"] = usage_raw["prompt_tokens"]
        if isinstance(usage_raw.get("completion_tokens"), int):
            usage["output_tokens"] = usage_raw["completion_tokens"]
        if isinstance(usage_raw.get("total_tokens"), int):
            usage["total_tokens"] = usage_raw["total_tokens"]
        return usage

    def generate(self, system: str, prompt: str, temperature: float,
                 max_tokens: int) -> tuple[str, dict[str, int]]:
        data = self._post_json(
            GROQ_URL,
            self._headers(),
            self._payload(system, prompt, temperature, max_tokens, stream=False),
        )
        choices = data.get("choices") or []
        if not choices:
            raise ProviderRequestError(self.name, "Groq Cloud returned no choices.")
        message = (choices[0] or {}).get("message") or {}
        text = str(message.get("content") or "").strip()
        if not text:
            finish = (choices[0] or {}).get("finish_reason", "unknown")
            raise ProviderRequestError(
                self.name, f"Groq Cloud returned empty text (finish_reason={finish})."
            )
        return text, self._parse_usage(data)

    def generate_stream(self, system: str, prompt: str, temperature: float,
                        max_tokens: int) -> Iterator[tuple[str, dict[str, int] | None]]:
        payload = self._payload(system, prompt, temperature, max_tokens, stream=True)
        headers = self._headers()
        usage: dict[str, int] = {}
        emitted = False

        try:
            with self._stream_fn("POST", GROQ_URL, headers=headers, json=payload, timeout=self.timeout) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    detail = redact_secrets(_extract_error_detail(resp), (self.api_key,))
                    raise ProviderRequestError(
                        self.name,
                        f"HTTP {resp.status_code}: {detail}",
                        status_code=resp.status_code,
                        retryable=(resp.status_code in RETRYABLE_STATUS_CODES),
                    )
                for line in resp.iter_lines():
                    if not line:
                        continue
                    s = line.decode("utf-8", errors="ignore") if isinstance(line, bytes) else line
                    if not s.startswith("data:"):
                        continue
                    raw = s[5:].strip()
                    if not raw or raw == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(raw)
                    except ValueError:
                        continue
                    u = self._parse_usage(chunk)
                    if u:
                        usage = u
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = ((choices[0] or {}).get("delta") or {}).get("content") or ""
                    if delta:
                        emitted = True
                        yield str(delta), None
        except ProviderRequestError:
            raise
        except httpx.HTTPError as exc:
            msg = redact_secrets(f"{type(exc).__name__}: {exc}", (self.api_key,))
            raise ProviderRequestError(self.name, msg, retryable=True) from exc

        if not emitted:
            raise ProviderRequestError(self.name, "Groq Cloud stream ended without emitting any text.")
        yield "", usage


class LLMClient:
    """Orchestrates configured LLM providers in priority order with automatic fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        post_fn: Callable[..., httpx.Response] | None = None,
        stream_fn: Callable | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.settings = settings or get_settings()
        self.timeout = timeout if timeout is not None else self.settings.llm_timeout_seconds
        self.max_retries = max_retries if max_retries is not None else self.settings.llm_max_retries
        self._post_fn = post_fn
        self._stream_fn = stream_fn
        self._sleep_fn = sleep_fn
        self._providers: dict[str, LLMProvider] = self._build_providers()

    def _build_providers(self) -> dict[str, LLMProvider]:
        built: dict[str, LLMProvider] = {}
        if self.settings.gemini_api_key:
            built["gemini"] = GeminiProvider(
                api_key=self.settings.gemini_api_key,
                model=self.settings.gemini_model,
                timeout=self.timeout,
                max_retries=self.max_retries,
                post_fn=self._post_fn,
                stream_fn=self._stream_fn,
                sleep_fn=self._sleep_fn,
            )
        if self.settings.groq_api_key:
            built["groq"] = GroqProvider(
                api_key=self.settings.groq_api_key,
                model=self.settings.groq_model,
                timeout=self.timeout,
                max_retries=self.max_retries,
                post_fn=self._post_fn,
                stream_fn=self._stream_fn,
                sleep_fn=self._sleep_fn,
            )
        return built

    def available(self) -> list[str]:
        return [name for name in self.settings.provider_order() if name in self._providers]

    def provider_status(self) -> list[dict[str, object]]:
        """Describe configured providers without claiming unverified live connectivity."""
        status: list[dict[str, object]] = []
        for idx, name in enumerate(self.settings.provider_order()):
            configured = name in self._providers
            status.append({
                "provider": name,
                "role": "primary" if idx == 0 else "fallback",
                "model": self.settings.model_for(name),
                "configured": configured,
                "live_verified": False,
            })
        return status

    def generate(self, system: str, prompt: str, temperature: float = 0.2,
                 max_tokens: int = 2048) -> LLMResult:
        ordered = self.available()
        if not ordered:
            raise LLMUnavailable(
                "No LLM provider is configured. Set GEMINI_API_KEY and/or GROQ_API_KEY in your .env file."
            )

        errors: list[str] = []
        attempted: list[str] = []
        secrets = (self.settings.gemini_api_key, self.settings.groq_api_key)

        for idx, name in enumerate(ordered):
            provider = self._providers[name]
            attempted.append(name)
            start = time.perf_counter()
            try:
                text, usage = provider.generate(system, prompt, temperature, max_tokens)
                elapsed = round(time.perf_counter() - start, 3)
                fallback_used = idx > 0
                if fallback_used:
                    log.info(
                        "LLM fallback succeeded using %s (%s) after primary failure.",
                        provider.name, provider.model,
                    )
                return LLMResult(
                    text=text,
                    provider=provider.name,
                    model=provider.model,
                    seconds=elapsed,
                    fallback_used=fallback_used,
                    attempted_providers=list(attempted),
                    usage=usage,
                )
            except Exception as exc:  # noqa: BLE001 - intentional provider fallback
                safe_msg = redact_secrets(str(exc), secrets)
                log.warning("LLM provider %s (%s) failed: %s", name, provider.model, safe_msg)
                errors.append(f"{name}: {safe_msg}")

        raise LLMUnavailable("All configured LLM providers failed. " + " | ".join(errors))

    def generate_stream(self, system: str, prompt: str, temperature: float = 0.2,
                        max_tokens: int = 2048) -> Iterator[LLMStreamEvent]:
        """Stream genuine LLM deltas.

        Fallback rules:
        - If primary fails BEFORE any delta is emitted -> try configured fallback provider.
        - If a provider fails AFTER partial deltas were emitted -> raise StreamInterruptedError
          immediately (never silently restart or duplicate output).
        """
        ordered = self.available()
        if not ordered:
            raise LLMUnavailable(
                "No LLM provider is configured. Set GEMINI_API_KEY and/or GROQ_API_KEY in your .env file."
            )

        errors: list[str] = []
        attempted: list[str] = []
        secrets = (self.settings.gemini_api_key, self.settings.groq_api_key)

        for idx, name in enumerate(ordered):
            provider = self._providers[name]
            attempted.append(name)
            start = time.perf_counter()
            chunks: list[str] = []
            usage: dict[str, int] = {}
            try:
                for delta, maybe_usage in provider.generate_stream(system, prompt, temperature, max_tokens):
                    if maybe_usage is not None:
                        usage = maybe_usage
                    if delta:
                        chunks.append(delta)
                        yield LLMStreamEvent(kind="delta", delta=delta)
                full_text = "".join(chunks).strip()
                if not full_text:
                    raise ProviderRequestError(name, "Stream completed with empty text.")
                result = LLMResult(
                    text=full_text,
                    provider=provider.name,
                    model=provider.model,
                    seconds=round(time.perf_counter() - start, 3),
                    fallback_used=(idx > 0),
                    attempted_providers=list(attempted),
                    usage=usage,
                )
                yield LLMStreamEvent(kind="done", result=result)
                return
            except Exception as exc:  # noqa: BLE001
                safe_msg = redact_secrets(str(exc), secrets)
                if chunks:
                    log.warning(
                        "LLM stream %s (%s) interrupted after partial output: %s",
                        name, provider.model, safe_msg,
                    )
                    raise StreamInterruptedError(
                        provider=provider.name,
                        model=provider.model,
                        message=f"Stream interrupted by {provider.name} after partial output: {safe_msg}",
                        partial_text="".join(chunks),
                    ) from exc
                log.warning("LLM stream provider %s (%s) failed before output: %s", name, provider.model, safe_msg)
                errors.append(f"{name}: {safe_msg}")

        raise LLMUnavailable("All configured LLM providers failed. " + " | ".join(errors))
