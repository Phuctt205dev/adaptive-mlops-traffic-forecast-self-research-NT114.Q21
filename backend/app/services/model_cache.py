"""Process-level cache of loaded model artifacts, shared by every serving code path.

Before this module, ``predictions._load_model`` called ``joblib.load`` on every call
(192 times for one forecast dashboard) unless the deployed runtime had monkey-patched
it, which only worked when the runtime was imported before the routes.

Now every caller asks the *active* cache:

- :func:`get_cache` returns the process cache. A plain ``uvicorn app:app`` process uses
  a default cache that reads files from disk. The deployed serving runtime installs its
  own cache with :func:`install`, whose ``resolver`` restores a missing artifact from
  object storage and whose ``hold`` keeps the on-disk cache stable while a file is read.
- Entries are keyed by ``(path, mtime_ns, size, model_version_id)`` so a rewritten file
  or a different model version is never served from a stale entry. Older entries for
  the same path are dropped when a new one is loaded.
- Loading takes a per-key lock: two requests for the same cold model load it once,
  while requests for other (already cached) models are not blocked.

Fitted scikit-learn, LightGBM and XGBoost estimators are safe to ``predict`` from several
threads at once, so the cache hands out the shared object without a prediction lock.
"""
from __future__ import annotations

import gc
import logging
import os
import threading
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, Iterator

logger = logging.getLogger(__name__)

DEFAULT_MAX_ENTRIES = 2
DEFAULT_FILE_BUDGET = 900 * 1024 * 1024


class ArtifactMissing(FileNotFoundError):
    """The artifact file does not exist and could not be restored."""


def _default_resolver(path: str | os.PathLike) -> Path:
    resolved = Path(path)
    if not resolved.is_file():
        raise ArtifactMissing(str(path))
    return resolved


def _default_loader(path: str) -> Any:
    import joblib

    return joblib.load(path)


class ModelCache:
    def __init__(
        self,
        loader: Callable[[str], Any] | None = None,
        *,
        resolver: Callable[[str], Path] | None = None,
        hold: Callable[[], Any] | None = None,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        file_budget: int = DEFAULT_FILE_BUDGET,
    ):
        self.loader = loader or _default_loader
        self.resolver = resolver or _default_resolver
        self.hold = hold or nullcontext
        self.max_entries = max_entries
        # Serialized file sizes are a cache admission estimate, not a RAM limit.
        self.file_budget = file_budget
        self.entries: OrderedDict[tuple, tuple[Any, int]] = OrderedDict()
        self._lock = threading.RLock()          # guards ``entries`` and ``_key_locks``
        self._key_locks: dict[tuple, threading.Lock] = {}
        self.loads = 0                          # number of real loads (diagnostics/tests)

    # ---- file resolution -------------------------------------------------
    @contextmanager
    def resolved(self, path: str | os.PathLike) -> Iterator[Path]:
        """Ensure the artifact is on disk and keep it stable while the block runs."""
        with self.hold():
            yield Path(self.resolver(str(path)))

    # ---- loading ---------------------------------------------------------
    def _key_lock(self, key: tuple) -> threading.Lock:
        with self._lock:
            lock = self._key_locks.get(key)
            if lock is None:
                lock = self._key_locks[key] = threading.Lock()
            return lock

    def _lookup(self, key: tuple):
        with self._lock:
            entry = self.entries.get(key)
            if entry is not None:
                self.entries.move_to_end(key)
                return entry[0], True
        return None, False

    def load(self, path: str | os.PathLike, *, model_id: object = "") -> Any:
        with self.resolved(path) as resolved:
            stat = resolved.stat()
            key = (str(resolved), stat.st_mtime_ns, stat.st_size, str(model_id or ""))
            model, found = self._lookup(key)
            if found:
                return model
            with self._key_lock(key):
                model, found = self._lookup(key)   # another thread may have loaded it
                if found:
                    return model
                self._make_room(key, stat.st_size)
                model = self.loader(str(resolved))
                self.loads += 1
                with self._lock:
                    if stat.st_size <= self.file_budget:
                        self.entries[key] = (model, stat.st_size)
                    self._key_locks.pop(key, None)
                    cached = len(self.entries)
                logger.info("Prediction model loaded: %s (cached=%d)", resolved.name, cached)
                return model

    def _make_room(self, key: tuple, size: int) -> None:
        evicted = False
        with self._lock:
            for old in list(self.entries):
                if old[0] == key[0] and old != key:
                    del self.entries[old]
                    evicted = True
            while self.entries and (
                len(self.entries) >= self.max_entries
                or sum(item[1] for item in self.entries.values()) + size > self.file_budget
            ):
                self.entries.popitem(last=False)
                evicted = True
        if evicted:
            gc.collect()

    # ---- maintenance -----------------------------------------------------
    def evict(self, predicate: Callable[[tuple], bool]) -> int:
        with self._lock:
            keys = [key for key in self.entries if predicate(key)]
            for key in keys:
                del self.entries[key]
        return len(keys)

    def clear(self) -> None:
        with self._lock:
            self.entries.clear()


class InferenceGate:
    """Many predictions at once, or one exclusive holder (a model quality report).

    Replaces the single global ``RLock`` that serialized every prediction. Predictions
    take a *shared* slot and run concurrently. A quality report asks for the gate
    *exclusively* without waiting: it is refused (busy) while predictions run, and new
    predictions wait while it runs, which keeps the small API pod from holding two
    full evaluations in memory at once.
    """

    def __init__(self):
        self._condition = threading.Condition()
        self._shared = 0
        self._exclusive = False

    @contextmanager
    def shared(self) -> Iterator[None]:
        with self._condition:
            while self._exclusive:
                self._condition.wait()
            self._shared += 1
        try:
            yield
        finally:
            with self._condition:
                self._shared -= 1
                self._condition.notify_all()

    def try_exclusive(self) -> bool:
        with self._condition:
            if self._exclusive or self._shared:
                return False
            self._exclusive = True
            return True

    def release_exclusive(self) -> None:
        with self._condition:
            self._exclusive = False
            self._condition.notify_all()

    @property
    def active(self) -> int:
        return self._shared


inference_gate = InferenceGate()
def _configured_max_entries() -> int:
    from backend.app.core.config import get_settings

    return max(1, get_settings().model_cache_max_entries)


_default_cache = ModelCache(max_entries=_configured_max_entries())
_active_cache: ModelCache = _default_cache
_install_lock = threading.Lock()


def get_cache() -> ModelCache:
    return _active_cache


def install(cache: ModelCache) -> ModelCache:
    """Make ``cache`` the process cache (the serving runtime calls this once at startup)."""
    global _active_cache
    with _install_lock:
        _active_cache = cache
    return cache


def reset() -> None:
    """Return to the default disk cache (tests)."""
    global _active_cache
    with _install_lock:
        _default_cache.clear()
        _active_cache = _default_cache
