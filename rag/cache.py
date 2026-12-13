"""Response cache and rate limiter.

In-process implementations by default; both expose tiny interfaces so a Redis
backend (``RAG_REDIS_URL``) can be dropped in for multi-replica deployments.

The cache key includes tenant, ACL groups, filters, the normalised query and
the *index version* — so an answer is never served to a user with different
permissions and is automatically invalidated when documents change.
"""
from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict, defaultdict, deque
from typing import Any

from rag.models import sha256


def normalize_query(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower()).rstrip("?!. ")


def cache_key(*, tenant: str, groups: list[str], query: str, filters: dict, index_version: str) -> str:
    return sha256(repr((tenant, sorted(groups), normalize_query(query), sorted(filters.items()), index_version)))


class TTLCache:
    def __init__(self, max_entries: int, ttl_s: int):
        self.max, self.ttl = max_entries, ttl_s
        self._d: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Any | None:
        with self._lock:
            item = self._d.get(key)
            if not item:
                return None
            ts, val = item
            if time.time() - ts > self.ttl:
                del self._d[key]
                return None
            self._d.move_to_end(key)
            return val

    def set(self, key: str, val: Any) -> None:
        with self._lock:
            self._d[key] = (time.time(), val)
            self._d.move_to_end(key)
            while len(self._d) > self.max:
                self._d.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._d.clear()


class RateLimiter:
    """Sliding-window limiter per key (API key / tenant)."""

    def __init__(self, per_minute: int):
        self.limit = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> tuple[bool, int]:
        now = time.time()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.limit:
                return False, int(60 - (now - q[0])) + 1
            q.append(now)
            return True, 0
