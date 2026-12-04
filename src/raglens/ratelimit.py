"""Per-client token-bucket rate limiting for the question endpoints."""

import math
import threading
import time
from collections.abc import Callable


class RateLimiter:
    """Token bucket per key: ``per_minute`` tokens refill evenly, up to ``burst`` stored.

    ``per_minute=0`` disables limiting. ``max_keys`` bounds memory; the oldest buckets are
    dropped first, which at worst gives a forgotten client a fresh bucket.
    """

    def __init__(
        self,
        per_minute: int,
        burst: int = 10,
        clock: Callable[[], float] | None = None,
        max_keys: int = 10_000,
    ) -> None:
        if per_minute < 0 or burst < 1:
            raise ValueError("per_minute must be >= 0 and burst >= 1")
        self.per_minute = per_minute
        self.burst = burst
        self.max_keys = max_keys
        self._clock = clock or time.monotonic
        self._buckets: dict[str, tuple[float, float]] = {}
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        """True when a limit is configured."""
        return self.per_minute > 0

    def check(self, key: str) -> tuple[bool, int]:
        """Spend one token for ``key``. Returns ``(allowed, retry_after_seconds)``."""
        if not self.enabled:
            return True, 0
        rate = self.per_minute / 60.0
        now = self._clock()
        with self._lock:
            tokens, updated = self._buckets.pop(key, (float(self.burst), now))
            tokens = min(float(self.burst), tokens + (now - updated) * rate)
            allowed = tokens >= 1.0
            if allowed:
                tokens -= 1.0
            self._buckets[key] = (tokens, now)
            if len(self._buckets) > self.max_keys:
                self._buckets.pop(next(iter(self._buckets)))
        retry_after = 0 if allowed else max(1, math.ceil((1.0 - tokens) / rate))
        return allowed, retry_after
