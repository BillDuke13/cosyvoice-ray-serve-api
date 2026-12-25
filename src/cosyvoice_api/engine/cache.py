"""Thread-safe LRU cache for precomputed CosyVoice 3.0 speaker conditioning features."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from cosyvoice_api.models.cosyvoice3.pipeline import SpeakerFeatures


@dataclass(frozen=True, slots=True)
class CacheStats:
    entries: int
    maxsize: int
    hits: int
    misses: int


class SpeakerConditioningCache:
    """Bounded LRU cache keyed by ``(voice_id or "", content_sha256)``."""

    def __init__(self, maxsize: int = 64) -> None:
        if maxsize < 1:
            raise ValueError("maxsize must be >= 1.")
        self._maxsize = maxsize
        self._lock = threading.Lock()
        self._store: OrderedDict[tuple[str, str], SpeakerFeatures] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def get_or_compute(
        self,
        *,
        voice_id: str | None,
        content_sha256: str,
        compute: Callable[[], SpeakerFeatures],
    ) -> tuple[SpeakerFeatures, bool]:
        """Return ``(features, cache_hit)``."""
        key = (voice_id or "", content_sha256)
        with self._lock:
            existing = self._store.get(key)
            if existing is not None:
                self._store.move_to_end(key)
                self._hits += 1
                return existing, True
            self._misses += 1

        computed = compute()
        with self._lock:
            self._store[key] = computed
            self._store.move_to_end(key)
            while len(self._store) > self._maxsize:
                self._store.popitem(last=False)
        return computed, False

    def evict_voice(self, voice_id: str) -> int:
        """Evict all cached entries associated with ``voice_id``."""
        with self._lock:
            keys = [k for k in self._store if k[0] == voice_id]
            for key in keys:
                del self._store[key]
            return len(keys)

    def resize(self, new_maxsize: int) -> None:
        if new_maxsize < 1:
            raise ValueError("new_maxsize must be >= 1.")
        with self._lock:
            self._maxsize = new_maxsize
            while len(self._store) > self._maxsize:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                entries=len(self._store),
                maxsize=self._maxsize,
                hits=self._hits,
                misses=self._misses,
            )
