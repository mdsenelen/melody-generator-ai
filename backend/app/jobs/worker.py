# Lets us write type hints that refer to classes defined later in the file.
from __future__ import annotations

# For writing log messages.
import logging
# For running things on separate threads.
import threading
# For timing things.
import time
# Type hints for "anything", for functions, and for "maybe empty" values.
from typing import Any, Callable, Optional

# The error type that FastAPI uses for "bad request" and similar answers.
from fastapi import HTTPException

# The waiting line of jobs.
from .queue import JobQueue
# The file storage.
from .storage import ObjectStorage
# The job database.
from .store import JobStore

# A logger named after this file.
logger = logging.getLogger(__name__)

# How long a claimed job's lease is valid before the worker loop assumes
# its worker died and reclaims it. This is now a short "is the worker
# process still alive" window, not a budget sized to cover a whole job's
# compute time end to end: the background heartbeat thread started in
# process_one_job below renews it on a fixed clock for as long as the main
# thread is actually alive, so a legitimately slow job is never mistaken
# for a dead one no matter how long processing takes (see
# HEARTBEAT_INTERVAL_SECONDS).
#
# What this value actually bounds is the worst case for detecting a
# genuinely dead worker (e.g. an OOM kill) that dies the instant after
# claiming a job, before its heartbeat thread gets a chance to run even
# once. 120s (plus ~DEFAULT_POLL_TIMEOUT_SECONDS for the next idle tick to
# notice) keeps that worst case around two minutes. It used to be 900s,
# because the lease was only ever renewed from inside the main processing
# thread, at transcription-chunk boundaries (inference.py's on_progress
# callback, called only *after* each ~30s chunk finishes) -- a worker that
# died before reaching the end of its first chunk (including a long wait
# on HEAVY_WORK_LOCK, WORKER_HEAVY_WORK_WAIT_SEC=180s, before any chunk
# work even starts) got no renewal at all and sat on the full 900s.
# How long a worker "rents" a job, in seconds. If the worker dies and stops renewing, the job is given to someone else after this time.
DEFAULT_LEASE_SECONDS = 120.0
# How long a job may sit in "creating" before we check on it (in seconds).
DEFAULT_STUCK_CREATING_AFTER_SECONDS = 30.0
# How long the worker waits for a new job before it does its idle checks (in seconds).
DEFAULT_POLL_TIMEOUT_SECONDS = 5.0
# How often the background heartbeat thread (started in process_one_job)
# renews the lease while a job is being processed. ~3x margin under
# DEFAULT_LEASE_SECONDS (120s / 40s) so a renewal delayed by GIL scheduling
# jitter or a slow DB round-trip still lands well before the lease would
# actually expire -- renews 3 times within one lease window even if two
# consecutive renewals are missed.
# How often a running worker renews its rental on the job (in seconds). It is much shorter than the rental time, so a late renewal doesn't matter.
HEARTBEAT_INTERVAL_SECONDS = 40.0
# How long a job waits before being re-tried after inference.WarmingUpError
# (the boot warm-up marker was still fresh). Deliberately short and fixed,
# not exponential backoff like a real failure's -- this isn't a failure, so
# there's no reason to back off, only to give the warm-up a little more
# time before trying again. Termination is bounded by WARMUP_MAX_SECONDS
# itself (inference.py), not by anything here or by attempt_count, which
# this path never increments.
# How long we wait (in seconds) before we try again when the server was still warming up.
WARMUP_REQUEUE_DELAY_SECONDS = 10.0
# While running, an idle worker (queue empty for a full poll) re-enqueues any
# 'queued' row at most this often. Recovers rows whose queue message is gone
# (Redis restart/eviction, a push that never landed) without a redeploy; the
# startup bootstrap alone left them stranded for the life of the process.
# Duplicates are harmless -- process_one_job's claim is a no-op on a job that
# is no longer queued.
# How often an idle worker puts forgotten "queued" jobs back in line (in seconds).
ORPHAN_SWEEP_INTERVAL_SECONDS = 60.0

# Runs one step of the worker loop. If it fails, we only log it, so the whole worker never dies.
def _guarded(label: str, fn: Callable[[], Any]) -> Any:
    """Run one step of the worker loop; log and carry on if it raises. The
    loop is a daemon thread with nothing supervising it, so an exception
    that escapes it ends transcription for the life of the process while
    the web side keeps accepting jobs (202) -- see the 2026-11 incident."""
    # Try to run the step.
    try:
        # Run it and give back what it returns.
        return fn()
    # If it fails for any reason...
    except Exception:
        # ...write the error in the log and say we'll try again on the next tick.
        logger.exception("Worker step %r failed; will retry on the next tick", label)
        # Give back nothing.
        return None


# Runs a single job from start to finish.
def process_one_job(
    # The id of the job to run.
    job_id: str,
    # The job database.
    store: JobStore,
    # The file storage.
    storage: ObjectStorage,
    # The waiting line.
    queue: JobQueue,
    # How long the worker rents the job, in seconds.
    lease_seconds: float = DEFAULT_LEASE_SECONDS,
    # How often the worker renews the rental, in seconds.
    heartbeat_interval_seconds: float = HEARTBEAT_INTERVAL_SECONDS,
) -> None:
    """Claim and run a single job. A claim miss (already claimed/handled by
    another worker, or no longer queued) is not an error -- just a no-op."""
    # Load inference here, only when needed, so the jobs code stays light.
    from app import inference  # local import: avoids a hard import-time
    # dependency from this lightweight jobs package on inference.py's much
    # heavier one (torch, basic-pitch, librosa...), so job-store/queue unit
    # tests don't need those installed.

    # Try to take the job for ourselves. This returns nothing if someone else already has it.
    job = store.claim_job(job_id, lease_seconds=lease_seconds)
    # If we couldn't take it...
    if job is None:
        # ...write a log line and move on. That's not an error.
        logger.info("Job %s was not claimable (already handled?)", job_id)
        # Stop here.
        return
    # Remember the secret code that proves the job is ours.
    lease_token = job.lease_token
    # Make sure we really have it.
    assert lease_token is not None

    # Write a log line saying we start working.
    logger.info("Processing transcription job %s (%s)", job.id, job.source_filename)

    # Progress is recorded here, from the main thread, at each
    # transcription-chunk boundary (inference.py's on_progress callback);
    # the heartbeat thread below reads it on its own clock, independent of
    # chunk timing -- a plain dict behind a lock since the two threads
    # touch it on different schedules.
    # Keeps the progress number, so both threads can read it.
    progress_state = {"value": 0}
    # A lock, so two threads don't change the number at the same time.
    progress_lock = threading.Lock()

    # Called by the transcription each time a part is done.
    def _record_progress(progress: int) -> bool:
        # Take the lock.
        with progress_lock:
            # Save the progress, between 0 and 99.
            progress_state["value"] = max(0, min(99, int(progress)))
        # Tell the caller it worked.
        return True

    # A switch we flip to tell the heartbeat thread to stop.
    stop_heartbeat = threading.Event()

    # The heartbeat: a loop that renews our rental on the job.
    def _heartbeat_loop() -> None:
        # wait() returns True only when stop_heartbeat is set, so this
        # renews on a fixed interval and exits promptly once the main
        # thread is done, without an extra tick after the last real one.
        # Wait up to 40 seconds. If we are told to stop, leave the loop. Otherwise renew.
        while not stop_heartbeat.wait(timeout=heartbeat_interval_seconds):
            # Take the lock.
            with progress_lock:
                # Read the current progress number.
                current_progress = progress_state["value"]
            # Renew the rental and save the progress in the database.
            ok = store.heartbeat(
                # Which job.
                job.id,
                # Our secret code.
                lease_token=lease_token,
                # The progress number.
                progress=current_progress,
                # How long to rent it for.
                lease_seconds=lease_seconds,
            )
            # If the database says "no, your rental is no longer valid"...
            if not ok:
                # ...write a warning in the log.
                logger.warning(
                    "Job %s heartbeat rejected -- lease %s no longer current", job.id, lease_token,
                )
                # Stop the heartbeat, because the job isn't ours anymore.
                return

    # Prepare the heartbeat thread. "daemon" means it never keeps the program from closing.
    heartbeat_thread = threading.Thread(target=_heartbeat_loop, daemon=True)
    # Start it.
    heartbeat_thread.start()

    # Now the real work. If anything goes wrong we handle it below.
    try:
        # Read the audio file's bytes from storage.
        raw = storage.read_bytes(job.storage_key)
        # Run the transcription (Basic Pitch) and tell us the progress as it goes.
        result = inference.run_basic_pitch(raw, job.source_filename, on_progress=_record_progress)
        # Copy the MIDI and WAV files to shared storage, if there is any.
        _upload_generated_files(result, storage)
        # Save the result. This only works if the job is still ours.
        if not store.mark_completed(job.id, result, lease_token=lease_token):
            # Our lease was reclaimed (this attempt ran too long, another
            # worker already picked the job back up) before we finished --
            # a newer attempt owns the job now. Discard, don't overwrite.
            # It wasn't ours anymore, so we throw the result away and write a warning.
            logger.warning(
                "Job %s completed but lease %s is no longer current; discarding result",
                job.id, lease_token,
            )
        # Otherwise everything went fine...
        else:
            # ...so write a log line.
            logger.info("Transcription job %s completed", job.id)
    # If the audio was bad or the server wasn't ready (an HTTP error)...
    except HTTPException as exc:
        # 4xx from the pipeline (bad/undecodable audio, empty payload) is a
        # permanent failure -- retrying won't change the input. 5xx (model/
        # service temporarily unavailable) is the same category as an
        # unhandled exception below: worth retrying. Either way exc.detail
        # is already a short, curated, user-safe string (see inference.py),
        # never a raw exception message or traceback.
        # A 5xx error is worth retrying. A 4xx error (bad audio) will never work, so we don't retry.
        retryable = exc.status_code >= 500
        # Write a warning in the log.
        logger.warning(
            "Transcription job %s failed (%s, retryable=%s): %s",
            job.id, exc.status_code, retryable, exc.detail,
        )
        # Mark the job as failed and put it in line again if it can be retried.
        _mark_failed_and_maybe_requeue(
            store, queue, job.id, str(exc.detail), retry=retryable, lease_token=lease_token
        )
    # If the server was still warming up...
    except inference.WarmingUpError:
        # Not a failure -- the boot warm-up marker was still fresh when
        # this attempt tried to run. Put the job back in 'queued' with a
        # short fixed delay, WITHOUT counting it as a failed attempt (see
        # store.requeue_after_warmup's own docstring for why that's a
        # separate method from mark_failed). Termination is bounded by
        # WARMUP_MAX_SECONDS itself, not by anything here.
        # This is not a real failure, so just write a log line.
        logger.info(
            "Job %s requeued: boot warm-up still in progress (retrying in %.0fs, "
            "attempt not counted)",
            job.id, WARMUP_REQUEUE_DELAY_SECONDS,
        )
        # Put the job back in line after a short wait, without counting a failed try.
        if not store.requeue_after_warmup(
            job.id, lease_token=lease_token, delay_seconds=WARMUP_REQUEUE_DELAY_SECONDS
        ):
            # If the job isn't ours anymore, write a warning.
            logger.warning(
                "Job %s warm-up requeue write discarded; lease %s no longer current",
                job.id, lease_token,
            )
    # If anything else goes wrong...
    except Exception:
        # Unexpected/transient failure: retry up to the job's max_attempts,
        # and never leak internals (stack trace, exception text) to the
        # client -- only the sanitized message below.
        # Write the full error in the log (but never show it to the user).
        logger.exception("Transcription job %s failed unexpectedly", job.id)
        # Mark the job as failed and retry later, with a safe, short message.
        _mark_failed_and_maybe_requeue(
            store, queue, job.id, "Transcription failed unexpectedly",
            retry=True, lease_token=lease_token,
        )
    # Whatever happened, we always do this at the end.
    finally:
        # Event.set() wakes the thread immediately (wait() doesn't block
        # out its remaining timeout), so this join is just a safety bound,
        # not a real wait in practice.
        # Tell the heartbeat thread to stop.
        stop_heartbeat.set()
        # Wait up to 5 seconds for it to finish.
        heartbeat_thread.join(timeout=5.0)


# Marks a job as failed and, if it can be retried, puts it back in line.
def _mark_failed_and_maybe_requeue(
    store: JobStore, queue: JobQueue, job_id: str, error: str, *, retry: bool, lease_token: str
) -> None:
    # Write the failure to the database. This returns False if the job isn't ours anymore.
    if not store.mark_failed(job_id, error, retry=retry, lease_token=lease_token):
        # It wasn't ours, so write a warning.
        logger.warning(
            "Job %s failure write discarded; lease %s no longer current", job_id, lease_token,
        )
        # Stop here.
        return
    # mark_failed with retry=True moves the job back to 'queued' with a
    # backoff delay (next_attempt_at), not immediately runnable -- the
    # idle-tick sweep in run_worker_loop is what actually re-enqueues it
    # once that delay elapses. Nothing needs to happen here beyond the
    # store write; this function exists mainly so the two call sites above
    # share the discarded-lease logging.


# Copies the generated MIDI and WAV files from the local disk to shared storage.
def _upload_generated_files(result: dict[str, Any], storage: ObjectStorage) -> None:
    """run_basic_pitch (via inference._save_bytes) always writes the
    generated MIDI/WAV to local disk, regardless of which process calls
    it -- fine for the synchronous /api/transcribe route (same process
    serves /api/download), not fine here, where the worker may be a
    separate Render service from the web process serving /api/download.
    Mirror both files into the same object storage used for job input, so
    /api/download can fall back to it. No-op (and no local-disk
    dependency introduced) when object storage isn't configured, i.e.
    LocalFilesystemStorage is in use -- local dev keeps today's
    single-process, local-disk-only behavior unchanged."""
    # Load inference here, only when needed.
    from app import inference  # see process_one_job for why this is local

    # If the storage isn't shared (just a local folder), there's nothing to copy.
    if not storage.is_shared:
        # Stop here.
        return

    # Do the same for the MIDI file and then the WAV file.
    for filename_key, bytes_key in (("midi_filename", "midi_bytes"), ("wav_filename", "wav_bytes")):
        # Get the file's name from the result.
        filename = result.get(filename_key)
        # If there's no such file...
        if not filename:
            # ...skip it.
            continue
        # Find where it is on the local disk.
        local_path = inference.OUTPUT_DIR / filename
        # Try to read it.
        try:
            # Read the file's bytes.
            data = local_path.read_bytes()
        # If the file isn't there...
        except OSError:
            # ...write a warning in the log...
            logger.warning("Expected generated file %s missing on local disk", local_path)
            # ...and skip it.
            continue
        # Save a copy in shared storage.
        storage.write_bytes(f"generated/{filename}", data)


# The main loop of the worker. It runs until someone tells it to stop.
def run_worker_loop(
    # Everything below must be given by name.
    *,
    # The job database.
    store: JobStore,
    # The waiting line.
    queue: JobQueue,
    # The file storage.
    storage: ObjectStorage,
    # The switch that tells the loop to stop.
    stop_event: threading.Event,
    # How long to wait for a job each time.
    poll_timeout: float = DEFAULT_POLL_TIMEOUT_SECONDS,
    # How long a worker rents a job.
    lease_seconds: float = DEFAULT_LEASE_SECONDS,
    # How often a rental is renewed.
    heartbeat_interval_seconds: float = HEARTBEAT_INTERVAL_SECONDS,
    # How long a job may stay in "creating".
    stuck_creating_after_seconds: float = DEFAULT_STUCK_CREATING_AFTER_SECONDS,
    # An optional function we call each round, to show the worker is alive.
    on_tick: Optional[Callable[[], None]] = None,
) -> None:
    """Runs until stop_event is set. Safe to run as a daemon thread (dev, or
    a single-service deployment) or as the entrypoint of a standalone
    process (production; see worker_main.py) -- it only depends on the
    store/queue/storage adapters passed in, not on how it's hosted.

    `on_tick` is called at the top of every iteration, before the (possibly
    long) job processing: the in-process host uses it as a liveness signal
    for /health. It is not a progress heartbeat -- a job running for minutes
    keeps the loop inside process_one_job, so the tick simply stops advancing
    while the loop is busy (see InProcessWorker.status in main.py).

    Bootstraps by re-enqueueing anything already 'queued' in the store: an
    InProcessJobQueue restart loses unclaimed queue messages (it's pure
    in-memory), so a job created just before a dev-server reload would
    otherwise wait forever with nothing to wake a worker for it.
    """
    # Puts every job that is still "queued" in the database back into the waiting line.
    def _enqueue_queued_rows() -> None:
        # Go through all queued job ids.
        for queued_id in store.get_queued_job_ids():
            # Add each one to the line.
            queue.enqueue(queued_id)

    # Run that once at the start, in a safe way.
    _guarded("startup bootstrap", _enqueue_queued_rows)
    # Remember when we last did the big check.
    last_orphan_sweep = time.monotonic()

    # Keep going until we are told to stop.
    while not stop_event.is_set():
        # If there's a "I'm alive" callback...
        if on_tick is not None:
            # ...call it, in a safe way.
            _guarded("on_tick callback", on_tick)
        # Try to take the next job id from the line.
        try:
            # Wait up to a few seconds for a job.
            job_id = queue.dequeue(timeout=poll_timeout)
        # If the line breaks for some reason...
        except Exception:
            # dequeue() itself isn't guarded by process_one_job's try/except
            # below -- a transient queue-backend hiccup (e.g. RedisJobQueue's
            # BRPOP hitting a socket read timeout) would otherwise propagate
            # straight out of this loop and silently kill the whole worker
            # thread (it's a daemon thread in-process, so nothing restarts
            # it). Treat it like an empty poll: log and fall through to the
            # idle tick, then retry on the next iteration instead of dying.
            # ...write the error in the log and carry on instead of dying.
            logger.exception("Error dequeuing from job queue; will retry next poll")
            # Act as if there was no job.
            job_id = None
            # An error that returns instantly would otherwise spin this loop
            # hot; wait out one poll interval before trying again.
            # Wait a bit, so we don't loop in a hurry if the error comes back instantly.
            stop_event.wait(poll_timeout)
        # If we got a job id...
        if job_id:
            # Try to run it.
            try:
                # Run the job.
                process_one_job(
                    job_id, store, storage, queue,
                    lease_seconds=lease_seconds,
                    heartbeat_interval_seconds=heartbeat_interval_seconds,
                )
            # If something very unexpected goes wrong...
            except Exception:
                # process_one_job already catches pipeline errors into
                # mark_failed; this is a last-resort guard so one broken
                # job can't kill the whole worker loop (e.g. the storage
                # backend itself is unreachable).
                # ...write it in the log. One bad job must never kill the worker.
                logger.exception("Unhandled error processing job %s", job_id)
            # Go straight to the next round.
            continue

        # Idle tick: reconcile jobs whose worker died mid-processing,
        # re-enqueue retries whose backoff delay has elapsed, and resolve
        # jobs stuck in 'creating' (see service.create_transcription_job).
        # Each sweep is guarded separately so one failing (a Neon blip) can
        # neither end the thread nor starve the sweeps after it.
        # Looks for jobs whose worker died, and puts them back in line.
        def _reclaim() -> None:
            # Ask the database for stale jobs.
            for requeued_id in store.reclaim_stale_processing_jobs():
                # Write a warning in the log.
                logger.warning("Reclaimed stale job %s back to queued", requeued_id)
                # Put the job back in the line.
                queue.enqueue(requeued_id)

        # Puts jobs back in line when their waiting time after a failure is over.
        def _retries() -> None:
            # Ask the database which retries are ready.
            for ready_id in store.get_ready_retry_job_ids():
                # Write a log line.
                logger.info("Re-enqueueing retry %s after backoff", ready_id)
                # Put the job back in the line.
                queue.enqueue(ready_id)

        # Looks for jobs that were stuck while being created.
        def _stuck_creating() -> None:
            # Check each stuck job, using the storage to see if its audio is there.
            for released_id in store.reconcile_stuck_creating_jobs(
                stuck_creating_after_seconds, storage.exists
            ):
                # Write a log line.
                logger.info("Released stuck-creating job %s", released_id)
                # Put the job back in the line.
                queue.enqueue(released_id)

        # Run the check for dead workers.
        _guarded("reclaim stale jobs", _reclaim)
        # Run the check for retries.
        _guarded("re-enqueue due retries", _retries)
        # Run the check for stuck jobs.
        _guarded("release stuck-creating jobs", _stuck_creating)

        # We only get here when the queue was empty for a whole poll, so any
        # 'queued' row still in the store has no message waiting for it.
        # If a minute has passed since the last big check...
        if time.monotonic() - last_orphan_sweep >= ORPHAN_SWEEP_INTERVAL_SECONDS:
            # ...remember the time now...
            last_orphan_sweep = time.monotonic()

            # Looks for "queued" jobs that have no message in the line.
            def _orphans() -> None:
                # Go through the queued jobs.
                for orphan_id in store.get_queued_job_ids():
                    # Write a warning in the log.
                    logger.warning("Re-enqueueing queued job %s with no queue message", orphan_id)
                    # Put the job back in the line.
                    queue.enqueue(orphan_id)

            # Run that check in a safe way.
            _guarded("re-enqueue orphaned queued jobs", _orphans)
