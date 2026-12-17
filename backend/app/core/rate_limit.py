"""Sliding-window rate limits for login, registration and predictions.

Per process: every API pod (and every uvicorn worker) counts on its own, so the
effective cluster-wide limit is ``limit x processes``. That is intended: the limits stop
brute force and runaway clients cheaply, without a shared store.

Memory is bounded: a bucket whose requests have all left the window is dropped, and at
most ``RATE_LIMIT_MAX_KEYS`` keys are remembered (least recently used evicted first).

Behind nginx/ngrok every request arrives from the proxy, so :func:`client_ip` uses
``X-Forwarded-For`` only when the direct peer is a trusted proxy (``TRUSTED_PROXIES``).
"""
import ipaddress
import threading
import time
from collections import OrderedDict, deque
from functools import lru_cache

from fastapi import Request

from backend.app.core.config import get_settings
from backend.app.core.errors import ApplicationError

SWEEP_EVERY_SECONDS = 60.0

_requests: "OrderedDict[str, deque[float]]" = OrderedDict()
_lock = threading.Lock()
_last_sweep = 0.0


def _sweep(now: float, window_seconds: int) -> None:
    """Drop buckets with no request inside the window (called with ``_lock`` held)."""
    global _last_sweep
    if now - _last_sweep < SWEEP_EVERY_SECONDS:
        return
    _last_sweep = now
    for key in [key for key, bucket in _requests.items() if not bucket or bucket[-1] <= now - window_seconds]:
        del _requests[key]


def check_rate_limit(key: str, limit: int, window_seconds: int, *, max_keys: int | None = None) -> None:
    now = time.monotonic()
    max_keys = max_keys or get_settings().rate_limit_max_keys
    with _lock:
        _sweep(now, window_seconds)
        bucket = _requests.get(key)
        if bucket is None:
            bucket = _requests[key] = deque()
        _requests.move_to_end(key)
        while bucket and bucket[0] <= now - window_seconds:
            bucket.popleft()
        if len(bucket) >= limit:
            raise ApplicationError(
                "rate_limit_exceeded",
                "Too many requests. Please try again later.",
                429,
            )
        bucket.append(now)
        while len(_requests) > max_keys:
            _requests.popitem(last=False)


def reset() -> None:
    """Forget every bucket (tests)."""
    global _last_sweep
    with _lock:
        _requests.clear()
        _last_sweep = 0.0


@lru_cache(maxsize=8)
def _networks(entries: tuple[str, ...]) -> tuple:
    networks = []
    for entry in entries:
        try:
            networks.append(ipaddress.ip_network(entry.strip(), strict=False))
        except ValueError:
            continue
    return tuple(networks)


def _is_trusted(address: str, networks: tuple) -> bool:
    try:
        ip = ipaddress.ip_address(address.strip())
    except ValueError:
        return False
    return any(ip in network for network in networks)


def client_ip(request: Request, trusted_proxies: list[str] | None = None) -> str:
    """The address to rate limit: the real client when the request came through a trusted proxy.

    ``X-Forwarded-For`` is read right to left (each proxy appends the address it saw) and
    the first address that is not itself a trusted proxy is the client. Headers from
    untrusted peers are ignored, so a client cannot choose its own key.
    """
    peer = request.client.host if request.client else "unknown"
    networks = _networks(tuple(trusted_proxies if trusted_proxies is not None else get_settings().trusted_proxies))
    if not _is_trusted(peer, networks):
        return peer
    forwarded = [
        part.strip()
        for header in request.headers.getlist("x-forwarded-for")
        for part in header.split(",")
        if part.strip()
    ]
    for address in reversed(forwarded):
        try:
            ipaddress.ip_address(address)
        except ValueError:
            break  # a malformed hop: stop and use the last trusted address seen
        if not _is_trusted(address, networks):
            return address
        peer = address
    return peer
