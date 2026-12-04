"""Small thread-safe LRU cache with a time-to-live, used for repeated questions."""

import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Generic, TypeVar

from pydantic import BaseModel

V = TypeVar("V")


class CacheStats(BaseModel):
    """Counters for monitoring."""

    entries: int
    max_entries: int
    ttl_s: float
    hits: int
    misses: int

    @property
    def hit_rate(self) -> float:
        """Hits over lookups (0 when there were none)."""
        lookups = self.hits + self.misses
        return self.hits / lookups if lookups else 0.0


class TTLCache(Generic[V]):
    """Least-recently-used cache whose entries also expire after ``ttl_s`` seconds.

    ``max_entries=0`` disables the cache (every lookup misses, nothing is stored).
    """

    def __init__(
        self, max_entries: int = 512, ttl_s: float = 600.0, clock: Callable[[], float] | None = None
    ) -> None:
        if max_entries < 0 or ttl_s <= 0:
            raise ValueError("max_entries must be >= 0 and ttl_s > 0")
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self._clock = clock or time.monotonic
        self._data: OrderedDict[Hashable, tuple[float, V]] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def get(self, key: Hashable) -> V | None:
        """Return the cached value, or None when missing or expired."""
        with self._lock:
            item = self._data.get(key)
            if item is None or item[0] <= self._clock():
                if item is not None:
                    del self._data[key]
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return item[1]

    def put(self, key: Hashable, value: V) -> None:
        """Store ``value``, evicting the least recently used entry when full."""
        if self.max_entries == 0:
            return
        with self._lock:
            self._data[key] = (self._clock() + self.ttl_s, value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def clear(self) -> None:
        """Drop every entry (counters are kept)."""
        with self._lock:
            self._data.clear()

    def stats(self) -> CacheStats:
        """Current size and hit/miss counters."""
        with self._lock:
            return CacheStats(
                entries=len(self._data),
                max_entries=self.max_entries,
                ttl_s=self.ttl_s,
                hits=self.hits,
                misses=self.misses,
            )
