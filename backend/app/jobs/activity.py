"""When this process last did job work, so idle code can leave the database alone.

The worker loop marks it at startup and whenever it takes a job; /health reads
it to decide between a live queue check and its cached one. Neon's free plan
bills compute while the database is awake and suspends it only after a few
idle minutes, so a process that queries it every few seconds keeps it awake
around the clock (that used up the monthly quota on 2026-12-19).

Process-local: with a separate worker process (RUN_WORKER_IN_PROCESS=false)
the web process never sees the worker's activity and /health simply uses its
cache for longer.
"""
from __future__ import annotations

import time

_last = time.monotonic()  # process start counts as activity


def mark() -> None:
    global _last
    _last = time.monotonic()


def seconds_since() -> float:
    return time.monotonic() - _last
