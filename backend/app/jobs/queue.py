# Lets us write type hints that refer to classes defined later in the file.
from __future__ import annotations

# For writing log messages.
import logging
# Python's built-in queue, safe to use from many threads.
import queue
# For locks, so two threads don't touch the same thing at once.
import threading
# Type hints for "maybe empty" values and for describing what a queue must be able to do.
from typing import Optional, Protocol

# A logger named after this file, so log lines show where they came from.
logger = logging.getLogger(__name__)


# Describes what any job queue must be able to do. It's a rulebook, not real code.
class JobQueue(Protocol):
    # Put a job id at the back of the line.
    def enqueue(self, job_id: str) -> None: ...

    # Take the next job id. Wait up to "timeout" seconds, and return nothing if no job comes.
    def dequeue(self, timeout: float) -> Optional[str]: ...


# A simple waiting line that lives in the program's memory. Used on your own computer and in tests.
class InProcessJobQueue:
    """Thread-safe, in-memory queue for local dev/tests and single-instance
    deployments. A job that's already 'processing' when the process dies is
    recovered by SQLJobStore.reclaim_stale_processing_jobs. A job that's
    still merely 'queued' (created but never claimed) has no such recovery
    path here, since it never had a queue message to lose -- main.py's
    startup re-enqueues any jobs already in 'queued' status for exactly this
    reason.
    """

    # Make the waiting line when the object is created.
    def __init__(self) -> None:
        # A thread-safe line of job ids.
        self._queue: "queue.Queue[str]" = queue.Queue()

    # Add a job id to the line.
    def enqueue(self, job_id: str) -> None:
        # Put it in.
        self._queue.put(job_id)

    # Take the next job id, waiting up to "timeout" seconds.
    def dequeue(self, timeout: float) -> Optional[str]:
        # Try to get one.
        try:
            # Wait for a job id. Return it as soon as one arrives.
            return self._queue.get(timeout=timeout)
        # If nothing arrived in time, the queue is empty.
        except queue.Empty:
            # Give back nothing, so the caller can check again.
            return None


# Client-side read deadline for every Redis call, and the longest a single
# BRPOP may block. The deadline must stay comfortably above the block.
# How long we wait for Redis to answer before we give up (in seconds).
REDIS_SOCKET_TIMEOUT_SECONDS = 30.0
# The longest one "wait for a job" call is allowed to block.
MAX_BLOCK_SECONDS = 20


# A waiting line that lives in Redis. Used in production, so it survives a restart of our server.
class RedisJobQueue:
    """Redis-backed queue for production: BRPUSH/BLPOP give cheap blocking
    pickup across multiple worker processes/instances, and the list survives
    a worker restart (unlike InProcessJobQueue)."""

    # Connect to Redis using its web address.
    def __init__(self, redis_url: str, list_key: str = "transcription_jobs"):
        # Redis is only needed in production, so we load it here and not at the top.
        try:
            # Import the Redis library.
            import redis
        # If the library isn't installed, we tell the developer clearly what to do.
        except ImportError as exc:  # pragma: no cover - exercised only when REDIS_URL is set
            # Stop with a clear error message.
            raise RuntimeError(
                "REDIS_URL is set but the redis package is not installed; add redis "
                "to requirements.txt / your production environment"
            ) from exc

        # The client read deadline must be finite but strictly longer than any
        # BRPOP block. Two failure modes pull in opposite directions:
        #   * too tight (redis-py's default 5s == the worker's 5s poll): the
        #     client's deadline races BRPOP's server-side "timed out, here's
        #     nil" reply and dequeue() intermittently raised TimeoutError.
        #   * unbounded (socket_timeout=None, the previous setting): a
        #     half-open connection (Redis restarted, an idle flow dropped by
        #     the network) blocks BRPOP forever with no exception, so the
        #     worker thread looks alive and consumes nothing. Jobs then sit
        #     in 'queued' indefinitely -- the 2026-11 production incident.
        # dequeue() clamps its BRPOP block to MAX_BLOCK_SECONDS, which is
        # well under REDIS_SOCKET_TIMEOUT_SECONDS, so the two can't race;
        # keepalive + health checks let a dead connection be noticed and
        # replaced between blocks. socket_connect_timeout stays short so an
        # unreachable Redis still fails fast on connect.
        # Open the connection to Redis with a time limit, keep-alive pings and regular health checks.
        self._redis = redis.Redis.from_url(
            redis_url,
            socket_timeout=REDIS_SOCKET_TIMEOUT_SECONDS,
            socket_keepalive=True,
            health_check_interval=15,
        )
        # The name of the Redis list that holds our job ids.
        self._list_key = list_key

    # Add a job id to the Redis list.
    def enqueue(self, job_id: str) -> None:
        # Push it onto the left end of the list.
        self._redis.lpush(self._list_key, job_id)

    # Take the next job id from Redis.
    def dequeue(self, timeout: float) -> Optional[str]:
        # brpop's timeout must be a whole number of seconds; round up so a
        # sub-second caller timeout still blocks at least briefly instead of
        # becoming a busy-poll (timeout=0 means "block forever" in Redis).
        # Work out how many seconds to wait. At least 1, at most the limit, because 0 would mean "wait forever".
        whole_seconds = min(MAX_BLOCK_SECONDS, max(1, int(timeout + 0.999)))
        # Wait for an item on the list, or give up after that many seconds.
        item = self._redis.brpop([self._list_key], timeout=whole_seconds)
        # If nothing came, the line is empty.
        if item is None:
            # Give back nothing.
            return None
        # Redis gives us the list name and the value. We only need the value.
        _, value = item
        # Redis returns bytes, so turn them into normal text.
        return value.decode("utf-8") if isinstance(value, (bytes, bytearray)) else value


# The one shared in-memory queue for the whole program (made on first use).
_IN_PROCESS_SINGLETON: Optional[InProcessJobQueue] = None
# A lock so only one thread creates that queue.
_SINGLETON_LOCK = threading.Lock()


# Chooses which queue to use: Redis if the address is set, otherwise the in-memory one.
def create_job_queue_from_env(env: Optional[dict[str, str]] = None) -> JobQueue:
    # Load the os module here, only when it's needed.
    import os

    # Use the settings given to us, or the real environment settings if none were given.
    env = env if env is not None else os.environ
    # Look for the Redis address.
    redis_url = env.get("REDIS_URL")
    # If we have an address, use Redis.
    if redis_url:
        # Write a log line saying we use Redis.
        logger.info("Using Redis job queue")
        # Make and return the Redis queue.
        return RedisJobQueue(redis_url)

    # The in-process queue must be a single shared instance per process: the
    # web handler's enqueue() and the in-process worker thread's dequeue()
    # need to see the same underlying queue.Queue.
    # We will change the shared queue below, so we say it's the global one.
    global _IN_PROCESS_SINGLETON
    # Take the lock so two threads don't both create a queue.
    with _SINGLETON_LOCK:
        # Only make the queue if we don't have one yet.
        if _IN_PROCESS_SINGLETON is None:
            # Log which queue we are using.
            logger.info("Using in-process job queue (set REDIS_URL for production)")
            # Create the in-memory queue and remember it.
            _IN_PROCESS_SINGLETON = InProcessJobQueue()
        # Return the one shared queue.
        return _IN_PROCESS_SINGLETON
