"""Runtime configuration, read from environment variables / a local .env file.

All defaults are verified against official provider documentation:
- Google Gemini API: gemini-3.5-flash-lite (replacement for deprecated gemini-2.5-flash)
  and gemini-embedding-001 (stable text embedding model).
- Groq Cloud API (OpenAI-compatible, NOT xAI Grok): openai/gpt-oss-120b.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

VALID_LLM_PROVIDERS = ("gemini", "groq")
VALID_FALLBACK_PROVIDERS = ("gemini", "groq", "none")
VALID_SEARCH_PROVIDERS = ("duckduckgo", "tavily")
VALID_SEARCH_FALLBACK_PROVIDERS = ("duckduckgo", "tavily", "none")
VALID_EMBEDDING_FALLBACK_MODES = ("none", "hashing")
VALID_PDF_RETRIEVAL_MODES = ("hybrid", "semantic", "keyword")

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GEMINI_EMBED_MODEL = "gemini-embedding-001"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"


class ConfigError(ValueError):
    """Raised when runtime configuration values are invalid."""


def _int(name: str, default: int, alias: str | None = None) -> int:
    raw = os.getenv(name)
    if (raw is None or raw.strip() == "") and alias:
        raw = os.getenv(alias)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name} must be an integer, got {raw!r}.") from exc



def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")

def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name} must be a number, got {raw!r}.") from exc


@dataclass(frozen=True)
class Settings:
    # LLM providers (Gemini primary, Groq Cloud automatic fallback by default)
    gemini_api_key: str = ""
    gemini_model: str = DEFAULT_GEMINI_MODEL
    gemini_embed_model: str = DEFAULT_GEMINI_EMBED_MODEL
    gemini_embed_dimensions: int = 768
    embedding_fallback: str = "none"  # none | hashing (degraded lexical mode)
    embedding_timeout_seconds: float = 60.0
    embedding_max_retries: int = 3
    groq_api_key: str = ""
    groq_model: str = DEFAULT_GROQ_MODEL
    llm_provider: str = "gemini"
    llm_fallback_provider: str = "groq"
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 3

    # Challenge A — Web Search & Retrieval
    search_provider: str = "duckduckgo"  # duckduckgo | tavily
    search_fallback_provider: str = "none"  # duckduckgo | tavily | none
    tavily_api_key: str = ""
    search_timeout_seconds: float = 15.0
    search_max_retries: int = 2
    search_results: int = 6
    fetch_pages: int = 3  # how many top results to read in full
    fetch_timeout_seconds: float = 8.0
    fetch_max_bytes: int = 600_000
    fetch_max_redirects: int = 5
    fetch_max_concurrency: int = 4
    search_max_iterations: int = 2  # 1 initial + at most 1 bounded corrective search

    # Challenge B — PDF RAG
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 5
    max_pdf_mb: int = 20
    pdf_max_pages: int = 200
    pdf_max_chunks: int = 2000
    pdf_min_similarity: float = 0.15
    pdf_retrieval_mode: str = "hybrid"  # hybrid | semantic | keyword
    pdf_storage_dir: str = "data/pdfs"
    max_documents: int = 25

    # Application
    log_level: str = "INFO"
    rate_limit_enabled: bool = True
    rate_limit_requests: int = 60
    rate_limit_window_seconds: int = 60
    trust_proxy_headers: bool = False

    def __post_init__(self) -> None:
        if self.llm_provider not in VALID_LLM_PROVIDERS:
            raise ConfigError(
                f"LLM_PROVIDER must be one of {VALID_LLM_PROVIDERS}, got {self.llm_provider!r}."
            )
        if self.llm_fallback_provider not in VALID_FALLBACK_PROVIDERS:
            raise ConfigError(
                f"LLM_FALLBACK_PROVIDER must be one of {VALID_FALLBACK_PROVIDERS}, "
                f"got {self.llm_fallback_provider!r}."
            )
        if self.search_provider not in VALID_SEARCH_PROVIDERS:
            raise ConfigError(
                f"SEARCH_PROVIDER must be one of {VALID_SEARCH_PROVIDERS}, "
                f"got {self.search_provider!r}."
            )
        if self.search_fallback_provider not in VALID_SEARCH_FALLBACK_PROVIDERS:
            raise ConfigError(
                f"SEARCH_FALLBACK_PROVIDER must be one of {VALID_SEARCH_FALLBACK_PROVIDERS}, "
                f"got {self.search_fallback_provider!r}."
            )
        if self.embedding_fallback not in VALID_EMBEDDING_FALLBACK_MODES:
            raise ConfigError(
                f"EMBEDDING_FALLBACK_MODE must be one of {VALID_EMBEDDING_FALLBACK_MODES}, "
                f"got {self.embedding_fallback!r}."
            )
        if self.gemini_embed_dimensions < 128 or self.gemini_embed_dimensions > 3072:
            raise ConfigError("GEMINI_EMBED_DIMENSIONS must be between 128 and 3072.")
        if self.embedding_timeout_seconds <= 0:
            raise ConfigError("EMBEDDING_TIMEOUT_SECONDS must be greater than 0.")
        if self.embedding_max_retries < 1 or self.embedding_max_retries > 6:
            raise ConfigError("EMBEDDING_MAX_RETRIES must be between 1 and 6.")
        if self.llm_timeout_seconds <= 0:
            raise ConfigError("LLM_TIMEOUT_SECONDS must be greater than 0.")
        if self.llm_max_retries < 1 or self.llm_max_retries > 6:
            raise ConfigError("LLM_MAX_RETRIES must be between 1 and 6.")
        if self.search_timeout_seconds <= 0:
            raise ConfigError("SEARCH_TIMEOUT_SECONDS must be greater than 0.")
        if self.search_max_retries < 1 or self.search_max_retries > 5:
            raise ConfigError("SEARCH_MAX_RETRIES must be between 1 and 5.")
        if self.search_results < 1 or self.search_results > 20:
            raise ConfigError("SEARCH_MAX_RESULTS must be between 1 and 20.")
        if self.fetch_pages < 0 or self.fetch_pages > self.search_results:
            raise ConfigError("FETCH_PAGES must be between 0 and SEARCH_MAX_RESULTS.")
        if self.fetch_timeout_seconds <= 0:
            raise ConfigError("FETCH_TIMEOUT_SECONDS must be greater than 0.")
        if self.fetch_max_bytes < 10_000 or self.fetch_max_bytes > 5_000_000:
            raise ConfigError("FETCH_MAX_BYTES must be between 10000 and 5000000.")
        if self.fetch_max_redirects < 0 or self.fetch_max_redirects > 10:
            raise ConfigError("FETCH_MAX_REDIRECTS must be between 0 and 10.")
        if self.fetch_max_concurrency < 1 or self.fetch_max_concurrency > 10:
            raise ConfigError("FETCH_MAX_CONCURRENCY must be between 1 and 10.")
        if self.chunk_size < 100:
            raise ConfigError("CHUNK_SIZE must be at least 100.")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ConfigError("CHUNK_OVERLAP must be >= 0 and smaller than CHUNK_SIZE.")
        if self.top_k < 1 or self.top_k > 25:
            raise ConfigError("TOP_K must be between 1 and 25.")
        if self.max_pdf_mb < 1 or self.max_pdf_mb > 100:
            raise ConfigError("PDF_MAX_SIZE_MB must be between 1 and 100.")
        if self.pdf_max_pages < 1 or self.pdf_max_pages > 2000:
            raise ConfigError("PDF_MAX_PAGES must be between 1 and 2000.")
        if self.pdf_max_chunks < 10 or self.pdf_max_chunks > 20000:
            raise ConfigError("PDF_MAX_CHUNKS must be between 10 and 20000.")
        if self.pdf_min_similarity < -1.0 or self.pdf_min_similarity > 1.0:
            raise ConfigError("PDF_MIN_SIMILARITY must be between -1.0 and 1.0.")
        if self.max_documents < 1 or self.max_documents > 500:
            raise ConfigError("MAX_DOCUMENTS must be between 1 and 500.")
        if self.search_max_iterations < 1 or self.search_max_iterations > 3:
            raise ConfigError("SEARCH_MAX_ITERATIONS must be between 1 and 3.")
        if self.pdf_retrieval_mode not in VALID_PDF_RETRIEVAL_MODES:
            raise ConfigError(f"PDF_RETRIEVAL_MODE must be one of {VALID_PDF_RETRIEVAL_MODES}, got {self.pdf_retrieval_mode!r}.")
        if self.rate_limit_requests < 1 or self.rate_limit_requests > 10000:
            raise ConfigError("RATE_LIMIT_REQUESTS must be between 1 and 10000.")
        if self.rate_limit_window_seconds < 1 or self.rate_limit_window_seconds > 3600:
            raise ConfigError("RATE_LIMIT_WINDOW_SECONDS must be between 1 and 3600.")

    def provider_order(self) -> list[str]:
        """Return configured LLM provider preference order (primary, then optional fallback)."""
        order = [self.llm_provider]
        if self.llm_fallback_provider != "none" and self.llm_fallback_provider != self.llm_provider:
            order.append(self.llm_fallback_provider)
        return order

    def search_provider_order(self) -> list[str]:
        """Return configured search provider preference order."""
        order = [self.search_provider]
        if (
            self.search_fallback_provider != "none"
            and self.search_fallback_provider != self.search_provider
        ):
            order.append(self.search_fallback_provider)
        return order

    def configured_providers(self) -> list[str]:
        """Return LLM providers that have an API key configured, in preference order."""
        key_map = {
            "gemini": self.gemini_api_key,
            "groq": self.groq_api_key,
        }
        return [name for name in self.provider_order() if key_map.get(name)]

    def model_for(self, provider: str) -> str:
        if provider == "gemini":
            return self.gemini_model
        if provider == "groq":
            return self.groq_model
        raise ConfigError(f"Unknown LLM provider: {provider!r}")


def get_settings() -> Settings:
    """Read and validate settings fresh each call so tests can monkeypatch the environment."""
    fallback = os.getenv("LLM_FALLBACK_PROVIDER", "groq").strip().lower() or "none"
    search_fallback = os.getenv("SEARCH_FALLBACK_PROVIDER", "none").strip().lower() or "none"
    embed_fallback = os.getenv("EMBEDDING_FALLBACK_MODE", "none").strip().lower() or "none"
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL,
        gemini_embed_model=(
            os.getenv("GEMINI_EMBED_MODEL", DEFAULT_GEMINI_EMBED_MODEL).strip()
            or DEFAULT_GEMINI_EMBED_MODEL
        ),
        gemini_embed_dimensions=_int("GEMINI_EMBED_DIMENSIONS", 768),
        embedding_fallback=embed_fallback,
        embedding_timeout_seconds=_float("EMBEDDING_TIMEOUT_SECONDS", 60.0),
        embedding_max_retries=_int("EMBEDDING_MAX_RETRIES", 3),
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL,
        llm_provider=os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini",
        llm_fallback_provider=fallback,
        llm_timeout_seconds=_float("LLM_TIMEOUT_SECONDS", 60.0),
        llm_max_retries=_int("LLM_MAX_RETRIES", 3),
        search_provider=os.getenv("SEARCH_PROVIDER", "duckduckgo").strip().lower() or "duckduckgo",
        search_fallback_provider=search_fallback,
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        search_timeout_seconds=_float("SEARCH_TIMEOUT_SECONDS", 15.0),
        search_max_retries=_int("SEARCH_MAX_RETRIES", 2),
        search_results=_int("SEARCH_MAX_RESULTS", 6, alias="SEARCH_RESULTS"),
        fetch_pages=_int("FETCH_PAGES", 3),
        fetch_timeout_seconds=_float("FETCH_TIMEOUT_SECONDS", 8.0),
        fetch_max_bytes=_int("FETCH_MAX_BYTES", 600_000),
        fetch_max_redirects=_int("FETCH_MAX_REDIRECTS", 5),
        fetch_max_concurrency=_int("FETCH_MAX_CONCURRENCY", 4),
        search_max_iterations=_int("SEARCH_MAX_ITERATIONS", 2),
        chunk_size=_int("CHUNK_SIZE", 1000),
        chunk_overlap=_int("CHUNK_OVERLAP", 200),
        top_k=_int("TOP_K", 5),
        max_pdf_mb=_int("PDF_MAX_SIZE_MB", 20, alias="MAX_PDF_MB"),
        pdf_max_pages=_int("PDF_MAX_PAGES", 200),
        pdf_max_chunks=_int("PDF_MAX_CHUNKS", 2000),
        pdf_min_similarity=_float("PDF_MIN_SIMILARITY", 0.15),
        pdf_retrieval_mode=os.getenv("PDF_RETRIEVAL_MODE", "hybrid").strip().lower() or "hybrid",
        pdf_storage_dir=os.getenv("PDF_STORAGE_DIR", "data/pdfs").strip() or "data/pdfs",
        max_documents=_int("MAX_DOCUMENTS", 25),
        log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
        rate_limit_enabled=_bool("RATE_LIMIT_ENABLED", True),
        rate_limit_requests=_int("RATE_LIMIT_REQUESTS", 60),
        rate_limit_window_seconds=_int("RATE_LIMIT_WINDOW_SECONDS", 60),
        trust_proxy_headers=_bool("TRUST_PROXY_HEADERS", False),
    )
