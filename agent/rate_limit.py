"""Bounded, process-local sliding-window rate limiter for expensive API endpoints.

Limitations (documented honestly):
- State is stored in-memory per Python process (not shared across multiple workers).
- Uses request.client.host by default; X-Forwarded-For is ONLY honored when
  TRUST_PROXY_HEADERS=true is explicitly enabled.
"""
from __future__ import annotations

import math
import threading
import time
from collections import OrderedDict, deque

from fastapi import Request


class RateLimiter:
    """Thread-safe, memory-bounded sliding-window rate limiter."""

    def __init__(
        self,
        max_requests: int = 60,
        window_seconds: int = 60,
        max_clients: int = 2048,
        trust_proxy_headers: bool = False,
        clock=time.monotonic,
    ):
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self.max_clients = max(16, int(max_clients))
        self.trust_proxy_headers = bool(trust_proxy_headers)
        self._clock = clock
        self._buckets: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def client_key(self, request: Request) -> str:
        if self.trust_proxy_headers:
            xff = request.headers.get("x-forwarded-for", "").strip()
            if xff:
                first = xff.split(",")[0].strip()
                if first:
                    return first
        if request.client and request.client.host:
            return request.client.host
        return "unknown"

    def check(self, key: str) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = self._clock()
        cutoff = now - self.window_seconds

        with self._lock:
            dq = self._buckets.get(key)
            if dq is None:
                dq = deque()
                self._buckets[key] = dq
            else:
                self._buckets.move_to_end(key)

            while dq and dq[0] <= cutoff:
                dq.popleft()

            if len(dq) >= self.max_requests:
                retry_after = max(1, int(math.ceil(self.window_seconds - (now - dq[0]))))
                return False, retry_after

            dq.append(now)
            while len(self._buckets) > self.max_clients:
                self._buckets.popitem(last=False)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._buckets.clear()
