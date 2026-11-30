"""In-process sliding-window rate limiter (per verified JWT subject).

Scope and limits, stated plainly: the counters live in this process's memory, so they reset on a
restart and are per instance. That is adequate for the single-instance public demo, whose write
paths are disabled anyway (it bounds read load per visitor); a multi-instance SaaS needs a shared
store (see docs/18_SAAS_MVP_ROADMAP.md). Supabase rate-limits anonymous sign-ups per IP itself.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Protocol

from sqlalchemy import Engine, text


class SlidingWindowLimiter:
    def __init__(
        self,
        limit: int,
        *,
        window_seconds: float = 60.0,
        max_keys: int = 50_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if limit < 1:
            raise ValueError("limit must be positive")
        self._limit = limit
        self._window = window_seconds
        self._max_keys = max_keys
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str) -> int | None:
        """Record a request for ``key``: ``None`` = allowed, else seconds until a slot frees."""
        now = self._clock()
        cutoff = now - self._window
        with self._lock:
            hits = self._hits.get(key)
            if hits is None:
                if len(self._hits) >= self._max_keys:
                    self._evict(cutoff)
                hits = self._hits[key] = deque()
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= self._limit:
                return max(1, math.ceil(hits[0] + self._window - now))
            hits.append(now)
            return None

    def _evict(self, cutoff: float) -> None:
        for k in [k for k, d in self._hits.items() if not d or d[-1] <= cutoff]:
            del self._hits[k]
        if len(self._hits) >= self._max_keys:  # still full of active keys: drop the oldest half
            for k in sorted(self._hits, key=lambda k: self._hits[k][-1])[: self._max_keys // 2]:
                del self._hits[k]


class RateLimiter(Protocol):
    def hit(self, key: str) -> int | None: ...


class PostgresRateLimiter:
    """Fixed-window counter shared by every API instance (docs/18 F-3).

    One statement per hit: ``INSERT .. ON CONFLICT DO UPDATE SET count = count + 1 RETURNING count``
    on ``rate_limit_counters`` - atomic under concurrency, no read-modify-write race. It runs in its
    own short autocommit connection so it never joins (or poisons) the request's transaction. Old
    windows are pruned by the worker's maintenance pass.
    """

    def __init__(
        self,
        engine: Engine,
        limit: int,
        *,
        window_seconds: int = 60,
        prefix: str = "rl",
        clock: Callable[[], float] = time.time,
    ) -> None:
        if limit < 1 or window_seconds < 1:
            raise ValueError("limit and window must be positive")
        self._engine = engine
        self._limit = limit
        self._window = window_seconds
        self._prefix = prefix
        self._clock = clock

    def hit(self, key: str) -> int | None:
        now = self._clock()
        start = int(now // self._window) * self._window
        bucket = f"{self._prefix}:{key}"[:200]
        with self._engine.begin() as conn:
            count = conn.execute(
                text(
                    "INSERT INTO rate_limit_counters (bucket_key, window_start, count) "
                    "VALUES (:k, to_timestamp(:s), 1) "
                    "ON CONFLICT (bucket_key, window_start) "
                    "DO UPDATE SET count = rate_limit_counters.count + 1 "
                    "RETURNING count"
                ),
                {"k": bucket, "s": start},
            ).scalar_one()
        if count > self._limit:
            return max(1, math.ceil(start + self._window - now))
        return None


def build_limiter(
    backend: str, engine: Engine | None, limit: int, *, window_seconds: int = 60, prefix: str
) -> RateLimiter:
    if backend == "postgres" and engine is not None:
        return PostgresRateLimiter(engine, limit, window_seconds=window_seconds, prefix=prefix)
    return SlidingWindowLimiter(limit, window_seconds=float(window_seconds))
