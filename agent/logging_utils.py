"""Consistent application logging with automatic secret redaction."""
from __future__ import annotations

import logging
import re

_SECRET_PATTERNS = [
    re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE),
    re.compile(r"(x-goog-api-key['\"]?\s*[:=]\s*['\"]?)[A-Za-z0-9._\-]+", re.IGNORECASE),
    re.compile(r"(AIza[0-9A-Za-z\-_]{16,})"),
    re.compile(r"(gsk_[0-9A-Za-z]{16,})"),
    re.compile(r"(tvly-[0-9A-Za-z\-_]{16,})"),
]


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Remove API keys and bearer tokens from log lines or error messages."""
    out = text
    for secret in extra_secrets:
        if secret and len(secret) >= 6:
            out = out.replace(secret, "[REDACTED]")
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            out = pattern.sub(r"\1[REDACTED]", out)
        else:
            out = pattern.sub("[REDACTED]", out)
    return out


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs known API key patterns from emitted records."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:  # noqa: BLE001
            return True
        sanitized = redact_secrets(rendered)
        if sanitized != rendered:
            record.msg = sanitized
            record.args = ()
        return True


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging once with a clean, consistent format and secret filter."""
    numeric = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger()
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s", "%Y-%m-%d %H:%M:%S")
        )
        root.addHandler(handler)
    root.setLevel(numeric)
    for handler in root.handlers:
        if not any(isinstance(f, SecretRedactingFilter) for f in handler.filters):
            handler.addFilter(SecretRedactingFilter())
