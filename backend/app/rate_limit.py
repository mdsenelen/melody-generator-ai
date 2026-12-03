# Lets us write type hints that refer to classes defined later in the file.
from __future__ import annotations

# For picking random numbers.
import random
# For locks, so threads don't touch the same data at once.
import threading
# For reading the clock.
import time
# A dictionary that makes an empty list on its own when a key is new.
from collections import defaultdict

# The error type for answers like 429, and the request object.
from fastapi import HTTPException, Request

# Single-process, in-memory limiter. Correct as long as there's one web
# instance and no dedicated worker service (see CLAUDE.md's Production
# Readiness) -- state isn't shared across processes, so this would need to
# move to a shared store (e.g. the Redis already used for the job queue) if
# the app ever scales to multiple web instances.
# One lock that protects the list of hits below.
_LOCK = threading.Lock()
# For each (route name, person's address): the times of their recent requests.
_HITS: dict[tuple[str, str], list[float]] = defaultdict(list)

# Bigger than any configured window, so an opportunistic sweep (below) can
# drop buckets for IPs that never come back without needing a scheduled
# background task -- otherwise a bucket only gets pruned when its own IP
# makes another request, and one that never returns leaks forever.
# After this long (in seconds), an unused bucket is thrown away.
_STALE_BUCKET_TTL_SECONDS = 3600.0
# On roughly 1 request in 500, we also clean up old buckets.
_SWEEP_PROBABILITY = 1 / 500


# Works out who is calling, based on their address.
def _client_ip(request: Request) -> str:
    # Render (like most PaaS front ends) terminates the connection at a
    # proxy, so request.client.host is the proxy's address, not the real
    # caller -- X-Forwarded-For's left-most entry is the original client.
    # The proxy in front of us puts the real caller's address in this header.
    forwarded = request.headers.get("x-forwarded-for")
    # If the header is there...
    if forwarded:
        # ...the first address in it is the real caller.
        return forwarded.split(",")[0].strip()
    # Otherwise use the direct address, or "unknown".
    return request.client.host if request.client else "unknown"


# Throws away buckets that nobody has used for a long time.
def _sweep_stale_buckets(now: float) -> None:
    # Find buckets that are empty or whose last request is too old.
    stale_keys = [key for key, hits in _HITS.items() if not hits or hits[-1] < now - _STALE_BUCKET_TTL_SECONDS]
    # Go through them...
    for key in stale_keys:
        # ...and delete each one.
        del _HITS[key]


# Makes a check that allows only a few requests per time window for each person.
def rate_limiter(bucket_name: str, limit: int, window_seconds: float):
    """Returns a FastAPI dependency enforcing `limit` requests per
    `window_seconds` per client IP, scoped to `bucket_name` so different
    routes don't share a budget."""

    # The check that FastAPI runs before the route itself.
    async def _check(request: Request) -> None:
        # Find out who is calling.
        ip = _client_ip(request)
        # Each route and each person gets their own bucket.
        key = (bucket_name, ip)
        # Read the clock now.
        now = time.monotonic()
        # Anything before this time is outside the window.
        cutoff = now - window_seconds
        # Take the lock while we read and change the list.
        with _LOCK:
            # Get this person's recent requests.
            hits = _HITS[key]
            # While the oldest request is outside the window...
            while hits and hits[0] < cutoff:
                # ...remove it.
                hits.pop(0)

            # If they already used up their requests...
            if len(hits) >= limit:
                # ...work out how many seconds they must wait.
                retry_after = max(1, int(hits[0] + window_seconds - now) + 1)
                # Answer with a 429 "too many requests" error.
                raise HTTPException(
                    # The 429 status code.
                    status_code=429,
                    # The message that tells the person how long to wait.
                    detail=f"Too many requests. Please retry after {retry_after} seconds.",
                    # The standard header that says how long to wait.
                    headers={"Retry-After": str(retry_after)},
                )

            # Otherwise write down this request.
            hits.append(now)

            # Now and then...
            if random.random() < _SWEEP_PROBABILITY:
                # ...clean up the old buckets.
                _sweep_stale_buckets(now)

    # Give back the check function.
    return _check
