"""Hardened public webpage fetching, SSRF protection, and HTML content extraction.

Security posture:
- Allows only http:// and https:// schemes.
- Rejects embedded URL credentials (user:pass@host).
- Resolves DNS and blocks loopback, private, link-local, multicast, reserved,
  unspecified, and IPv4-mapped private IPv6 addresses.
- Disables automatic redirects and re-validates every redirect hop before following.
- Enforces strict timeout, max redirect count, max response byte size, and content-type
  allowlist (text/html, application/xhtml+xml, text/plain).

Known limitation (documented honestly):
- Standard socket DNS validation prior to httpx connection leaves a narrow TOCTOU window
  for DNS rebinding unless outbound traffic is also restricted at the OS/network egress layer.
"""
from __future__ import annotations

import ipaddress
import json
import logging
import re
import socket
from dataclasses import dataclass
from html.parser import HTMLParser
from typing import Callable
from urllib.parse import urljoin, urlparse

import httpx

log = logging.getLogger(__name__)

ALLOWED_SCHEMES = frozenset({"http", "https"})
ALLOWED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
REDIRECT_STATUS_CODES = frozenset({301, 302, 303, 307, 308})
BLOCKED_HOSTNAMES = frozenset({"localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback"})
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (compatible; Google-Agent; "
    "+https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
)

_ISO_DATE_RE = re.compile(r"(?<!\d)(20\d{2}|19\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?!\d)")
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


@dataclass
class FetchedPage:
    url: str
    final_url: str
    status: str  # retrieved | partial | failed | blocked
    title: str = ""
    text: str = ""
    published_date: str | None = None
    truncated: bool = False
    error: str = ""


def _is_unsafe_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
        or not ip.is_global
    )


def validate_public_url(
    url: str,
    resolver: Callable[..., list] = socket.getaddrinfo,
) -> tuple[bool, str]:
    """Validate that a URL is a safe public http(s) destination."""
    if not url or not isinstance(url, str):
        return False, "Empty URL"
    try:
        parts = urlparse(url.strip())
    except ValueError:
        return False, "Malformed URL"

    if parts.scheme.lower() not in ALLOWED_SCHEMES:
        return False, f"Unsupported URL scheme: {parts.scheme or 'none'}"
    if parts.username is not None or parts.password is not None:
        return False, "URLs with embedded credentials are not allowed"
    host = (parts.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False, "Missing hostname"
    if host in BLOCKED_HOSTNAMES or host.endswith(".local") or host.endswith(".internal"):
        return False, f"Blocked local/internal host: {host}"

    # Reject direct literal IPs that are non-public before DNS lookup
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None
    if literal_ip is not None:
        if _is_unsafe_ip(literal_ip):
            return False, f"Blocked non-public IP: {literal_ip}"
        return True, ""

    try:
        infos = resolver(host, parts.port or (443 if parts.scheme.lower() == "https" else 80))
    except OSError as exc:
        return False, f"DNS resolution failed: {exc}"

    if not infos:
        return False, "DNS returned no addresses"

    for info in infos:
        addr = info[4][0]
        try:
            ip = ipaddress.ip_address(addr.split("%")[0])
        except ValueError:
            return False, f"Invalid resolved address: {addr}"
        if _is_unsafe_ip(ip):
            return False, f"Resolved to non-public IP: {ip}"

    return True, ""


def is_public_url(url: str) -> bool:
    """Boolean convenience wrapper around validate_public_url."""
    ok, _ = validate_public_url(url)
    return ok


def sanitize_untrusted_text(text: str) -> str:
    """Clean control/zero-width chars and neutralize delimiter spoofing in untrusted web text."""
    cleaned = _ZERO_WIDTH_RE.sub("", text or "")
    cleaned = _CONTROL_RE.sub(" ", cleaned)
    # Prevent external webpage text from closing our evidence XML-like boundary tags
    cleaned = re.sub(r"<\s*/?\s*evidence\b[^>]*>", "[tag-removed]", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _extract_iso_date(raw: str | None) -> str | None:
    if not raw:
        return None
    m = _ISO_DATE_RE.search(str(raw))
    return m.group(0) if m else None


class _PageHTMLParser(HTMLParser):
    SKIP_TAGS = frozenset({
        "script", "style", "noscript", "nav", "footer", "header",
        "aside", "form", "svg", "iframe", "template", "button",
    })
    DATE_META_KEYS = frozenset({
        "article:published_time", "og:published_time", "publishdate", "pubdate",
        "publish_date", "date", "dc.date", "dc.date.issued", "parsely-pub-date",
    })

    def __init__(self) -> None:
        super().__init__()
        self.all_parts: list[str] = []
        self.main_parts: list[str] = []
        self.title_parts: list[str] = []
        self.og_title: str = ""
        self.published_date: str | None = None
        self._skip_depth = 0
        self._main_depth = 0
        self._in_title = False
        self._in_jsonld = False
        self._jsonld_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}

        if tag == "meta":
            key = (attr_map.get("property") or attr_map.get("name") or "").strip().lower()
            content = attr_map.get("content", "").strip()
            if key == "og:title" and content and not self.og_title:
                self.og_title = content
            if key in self.DATE_META_KEYS and not self.published_date:
                self.published_date = _extract_iso_date(content)
            return

        if tag == "time" and not self.published_date:
            dt = _extract_iso_date(attr_map.get("datetime"))
            if dt:
                self.published_date = dt

        if tag == "script" and "ld+json" in attr_map.get("type", "").lower():
            self._in_jsonld = True
            self._jsonld_buf = []
            self._skip_depth += 1
            return

        if tag in self.SKIP_TAGS:
            self._skip_depth += 1
            return

        if tag == "title" and self._skip_depth == 0:
            self._in_title = True
        if tag in ("article", "main"):
            self._main_depth += 1

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "script" and self._in_jsonld:
            self._parse_jsonld("".join(self._jsonld_buf))
            self._in_jsonld = False
            self._jsonld_buf = []
            if self._skip_depth:
                self._skip_depth -= 1
            return

        if tag in self.SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
            return
        if tag == "title":
            self._in_title = False
        if tag in ("article", "main") and self._main_depth:
            self._main_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._in_jsonld:
            self._jsonld_buf.append(data)
            return
        if self._skip_depth > 0:
            return
        stripped = data.strip()
        if not stripped:
            return
        if self._in_title:
            self.title_parts.append(stripped)
            return
        self.all_parts.append(stripped)
        if self._main_depth > 0:
            self.main_parts.append(stripped)

    def _parse_jsonld(self, raw: str) -> None:
        if self.published_date:
            return
        try:
            obj = json.loads(raw)
        except Exception:  # noqa: BLE001
            return
        items = obj if isinstance(obj, list) else [obj]
        for item in items:
            if not isinstance(item, dict):
                continue
            graph = item.get("@graph")
            candidates = graph if isinstance(graph, list) else [item]
            for node in candidates:
                if isinstance(node, dict) and node.get("datePublished"):
                    dt = _extract_iso_date(str(node["datePublished"]))
                    if dt:
                        self.published_date = dt
                        return


def extract_page_content(html: str, limit: int = 3000) -> tuple[str, str, str | None, bool]:
    """Extract (title, text, published_date, truncated) from HTML."""
    parser = _PageHTMLParser()
    try:
        parser.feed(html)
    except Exception:  # noqa: BLE001 - malformed HTML is common
        pass

    main_text = sanitize_untrusted_text(" ".join(parser.main_parts))
    full_text = sanitize_untrusted_text(" ".join(parser.all_parts))
    chosen = main_text if len(main_text) >= 200 else full_text

    title = sanitize_untrusted_text(parser.og_title or " ".join(parser.title_parts))
    truncated = len(chosen) > limit
    return title, chosen[:limit], parser.published_date, truncated


def html_to_text(html: str, limit: int = 3000) -> str:
    """Backward-compatible helper returning clean article text from HTML."""
    _, text, _, _ = extract_page_content(html, limit=limit)
    return text


def fetch_page(
    url: str,
    *,
    limit: int = 3000,
    timeout: float = 8.0,
    max_bytes: int = 600_000,
    max_redirects: int = 5,
    resolver: Callable[..., list] = socket.getaddrinfo,
    stream_fn: Callable | None = None,
    user_agent: str = DEFAULT_USER_AGENT,
) -> FetchedPage:
    """Fetch a public webpage safely with manual redirect validation and size/type limits."""
    current_url = url
    stream_impl = stream_fn or httpx.stream
    headers = {"User-Agent": user_agent, "Accept": "text/html,application/xhtml+xml,text/plain;q=0.8"}

    for hop in range(max_redirects + 1):
        ok, reason = validate_public_url(current_url, resolver=resolver)
        if not ok:
            return FetchedPage(url=url, final_url=current_url, status="blocked", error=reason)

        try:
            with stream_impl(
                "GET",
                current_url,
                timeout=timeout,
                follow_redirects=False,
                headers=headers,
            ) as resp:
                if resp.status_code in REDIRECT_STATUS_CODES:
                    location = resp.headers.get("location", "").strip()
                    if not location:
                        return FetchedPage(
                            url=url, final_url=current_url, status="failed",
                            error=f"Redirect ({resp.status_code}) missing Location header.",
                        )
                    if hop >= max_redirects:
                        return FetchedPage(
                            url=url, final_url=current_url, status="failed",
                            error=f"Exceeded max redirects ({max_redirects}).",
                        )
                    current_url = urljoin(current_url, location)
                    continue

                if resp.status_code != 200:
                    return FetchedPage(
                        url=url, final_url=current_url, status="failed",
                        error=f"HTTP {resp.status_code}",
                    )

                ctype = (resp.headers.get("content-type") or "").split(";")[0].strip().lower()
                if not any(ctype == allowed for allowed in ALLOWED_CONTENT_TYPES):
                    return FetchedPage(
                        url=url, final_url=current_url, status="failed",
                        error=f"Unsupported content-type: {ctype or 'unknown'}",
                    )

                content_len = resp.headers.get("content-length")
                if content_len:
                    try:
                        if int(content_len) > max_bytes * 4:
                            return FetchedPage(
                                url=url, final_url=current_url, status="failed",
                                error=f"Response too large ({content_len} bytes).",
                            )
                    except ValueError:
                        pass

                chunks: list[bytes] = []
                total = 0
                bytes_truncated = False
                for chunk in resp.iter_bytes():
                    if not chunk:
                        continue
                    remaining = max_bytes - total
                    if len(chunk) > remaining:
                        chunks.append(chunk[:remaining])
                        total += remaining
                        bytes_truncated = True
                        break
                    chunks.append(chunk)
                    total += len(chunk)

                raw_text = b"".join(chunks).decode(resp.encoding or "utf-8", errors="ignore")
                if ctype == "text/plain":
                    cleaned = sanitize_untrusted_text(raw_text)
                    text_truncated = len(cleaned) > limit
                    text = cleaned[:limit]
                    title = ""
                    pub_date = None
                else:
                    title, text, pub_date, text_truncated = extract_page_content(raw_text, limit=limit)

                if not text:
                    return FetchedPage(
                        url=url, final_url=current_url, status="failed",
                        title=title, published_date=pub_date,
                        error="Page returned no extractable text.",
                    )

                truncated = bytes_truncated or text_truncated
                return FetchedPage(
                    url=url,
                    final_url=current_url,
                    status="partial" if truncated else "retrieved",
                    title=title,
                    text=text,
                    published_date=pub_date,
                    truncated=truncated,
                )
        except httpx.TimeoutException:
            return FetchedPage(url=url, final_url=current_url, status="failed", error="Request timed out.")
        except httpx.HTTPError as exc:
            return FetchedPage(
                url=url, final_url=current_url, status="failed",
                error=f"HTTP error: {type(exc).__name__}",
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("Unexpected fetch error for %s: %s", current_url, exc)
            return FetchedPage(
                url=url, final_url=current_url, status="failed",
                error=f"Fetch failed: {type(exc).__name__}",
            )

    return FetchedPage(url=url, final_url=current_url, status="failed", error="Redirect loop.")


def fetch_page_text(url: str, limit: int = 3000) -> str:
    """Backward-compatible helper returning extracted text or empty string."""
    page = fetch_page(url, limit=limit)
    return page.text if page.status in ("retrieved", "partial") else ""
