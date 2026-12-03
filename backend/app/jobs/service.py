# Lets us write type hints that refer to classes defined later in the file.
from __future__ import annotations

# For making a short fingerprint (hash) of the audio.
import hashlib
# For writing log messages.
import logging
# For locks, so two threads don't set things up at the same time.
import threading
# For making random unique ids.
import uuid
# Path helps us work with file names.
from pathlib import Path
# Type hints for "anything" and for "maybe empty" values.
from typing import Any, Optional

# The job's data class, the "queued" status, and the check for "too old".
from .models import QUEUED, Job, is_past_retention
# The waiting line, and the function that makes the right kind of line.
from .queue import JobQueue, create_job_queue_from_env
# The file storage, and the function that makes the right kind of storage.
from .storage import ObjectStorage, create_object_storage_from_env
# The job database, and the function that makes the right kind of database.
from .store import JobStore, create_job_store_from_env

# A logger named after this file.
logger = logging.getLogger(__name__)

# Lazy module-level singletons, same pattern as inference.py's
# _CVAE_IDDM_BUNDLE / _BASIC_PITCH_MODEL: cheap to check, initialized once,
# swappable in tests via monkeypatch.
# The job database. Empty until someone first asks for it.
_JOB_STORE: Optional[JobStore] = None
# The waiting line. Empty until someone first asks for it.
_JOB_QUEUE: Optional[JobQueue] = None
# The file storage. Empty until someone first asks for it.
_OBJECT_STORAGE: Optional[ObjectStorage] = None
# A lock, so only one thread sets these three things up.
_INIT_LOCK = threading.Lock()


# Gives back the one shared job database, and makes it the first time.
def get_job_store() -> JobStore:
    # We will change the shared variable, so we say it's the global one.
    global _JOB_STORE
    # If we haven't made it yet...
    if _JOB_STORE is None:
        # ...take the lock, so only one thread does it.
        with _INIT_LOCK:
            # Check again, in case another thread just did it.
            if _JOB_STORE is None:
                # Make the database connection.
                _JOB_STORE = create_job_store_from_env()
    # Give it back.
    return _JOB_STORE


# Gives back the one shared job queue, and makes it the first time.
def get_job_queue() -> JobQueue:
    # We will change the shared variable, so we say it's the global one.
    global _JOB_QUEUE
    # If we haven't made it yet...
    if _JOB_QUEUE is None:
        # ...take the lock.
        with _INIT_LOCK:
            # Check again, in case another thread just did it.
            if _JOB_QUEUE is None:
                # Make the queue.
                _JOB_QUEUE = create_job_queue_from_env()
    # Give it back.
    return _JOB_QUEUE


# Gives back the one shared file storage, and makes it the first time.
def get_object_storage() -> ObjectStorage:
    # We will change the shared variable, so we say it's the global one.
    global _OBJECT_STORAGE
    # If we haven't made it yet...
    if _OBJECT_STORAGE is None:
        # ...take the lock.
        with _INIT_LOCK:
            # Check again, in case another thread just did it.
            if _OBJECT_STORAGE is None:
                # Make the storage.
                _OBJECT_STORAGE = create_object_storage_from_env()
    # Give it back.
    return _OBJECT_STORAGE


# Makes a new transcription job: saves the audio, writes the job, and puts it in line.
def create_transcription_job(
    # The audio file's bytes.
    raw: bytes,
    # The original file name.
    source_filename: str,
    # The id of the upload, if the browser already uploaded it.
    upload_id: Optional[str] = None,
) -> Job:
    """Persist the input audio, record job metadata, and hand the job off
    to the queue. Runs on the web process; the worker (in-process thread in
    dev, or a separate process in production) does the actual transcription.

    Idempotency key defaults to the upload_id when the client referenced an
    existing upload (so retrying the same upload_id reuses the in-flight/
    completed job), or a content hash of the raw bytes otherwise (so an
    identical direct-upload retry -- e.g. after a network timeout where the
    client can't tell if the first attempt landed -- doesn't double up).

    Three separate steps have to succeed for a job to actually be
    runnable -- the DB row, the storage write, and the queue push -- and
    nothing here makes all three atomic. Instead the row starts in the
    internal 'creating' state (see models.CREATING) and is only flipped to
    'queued' after the storage write succeeds; if this process dies in
    between (or the enqueue call itself fails), the job is left in
    'creating' rather than a 'queued' row pointing at input bytes that may
    not exist. Worker.reconcile_stuck_creating_jobs, run periodically by
    every worker regardless of which process created the job, is what
    resolves that afterward: it checks whether the bytes actually made it
    to storage and either releases the job to 'queued' (re-enqueuing it)
    or fails it outright if they never did. This works whether the web
    service and worker are the same process or, in production, entirely
    separate ones -- the reconciliation reads the same shared store/storage
    the creator wrote to, nothing web-process-local is required."""
    # Get the job database.
    store = get_job_store()
    # The key that stops duplicates: the upload id, or a fingerprint of the audio if there is no upload id.
    idempotency_key = upload_id or hashlib.sha256(raw).hexdigest()
    # The file extension (like ".wav"). Use ".wav" if the name has none.
    ext = Path(source_filename).suffix.lower() or ".wav"

    # create_job itself decides whether this reuses an existing job for the
    # idempotency key; only write bytes / enqueue for a genuinely new one,
    # so a client retry never duplicates the (potentially large) upload.
    #
    # A finished job past DATA_RETENTION_HOURS is the exception: its files
    # are gone and GET reports it 'expired', but the row (and its key) is
    # never deleted, so reusing it would hand back a dead job for these bytes
    # forever. Release its key and create a fresh job instead -- at most one
    # extra pass, since the second create_job either wins or finds the job a
    # concurrent request just created.
    # Load inference here, only when needed, so this file stays light to import.
    from app import inference  # lazy: keeps the jobs package import-light

    # We try at most twice: once normally, and once more if an old finished job was in the way.
    for attempt in (1, 2):
        # Make a fresh random id for the job.
        job_id = uuid.uuid4().hex
        # Decide where in storage the audio will be saved.
        storage_key = f"transcribe-jobs/{job_id}/input{ext}"
        # Ask the database to create the job (or give back an existing one).
        job, created = store.create_job(
            # The job's id.
            job_id=job_id,
            # The original file name.
            source_filename=source_filename,
            # Where the audio will be saved.
            storage_key=storage_key,
            # The upload id.
            upload_id=upload_id,
            # The duplicate-stopping key.
            idempotency_key=idempotency_key,
        )
        # If the job is brand new, we can stop looping and continue.
        if created:
            # Leave the loop.
            break
        # If an old job is in the way...
        if (
            # ...and this is our first try...
            attempt == 1
            # ...and that old job is too old to use...
            and is_past_retention(job, inference.DATA_RETENTION_HOURS)
            # ...and we managed to free up its key...
            and store.release_idempotency_key(job.id)
        ):
            # Write a log line saying the old job expired.
            logger.info("Job %s expired; creating a new job for the same upload", job.id)
            # Go around once more and create a fresh job.
            continue
        # Otherwise, it's the same upload again, so write a log line and reuse the job.
        logger.info("Reusing existing transcription job %s for idempotency key", job.id)
        # Give back the existing job instead of making a second one.
        return job

    # Save the audio file in storage.
    get_object_storage().write_bytes(storage_key, raw)
    # If this process dies between the write above and here, or the
    # enqueue call below fails, the row stays 'creating' -- recovered by
    # reconcile_stuck_creating_jobs rather than lost.
    # Now the audio is safely saved, so mark the job as ready.
    store.mark_creation_ready(job.id)
    # Put the job's id in the waiting line, so a worker can pick it up.
    get_job_queue().enqueue(job.id)
    # Update our copy of the job, so it says "queued".
    job.status = QUEUED
    # Give back the job.
    return job


# Saves a result that is already finished, as a completed job, so it gets a link you can share.
def create_completed_job(
    # The original file name.
    source_filename: str,
    # The finished result.
    result: dict[str, Any],
    *,
    # The audio bytes, if we have them.
    input_bytes: Optional[bytes] = None,
    # The upload id, if there is one.
    upload_id: Optional[str] = None,
) -> Job:
    """Persist an already-computed result -- from a synchronous generation
    endpoint (generate-variants, generate-progression) that has no timeout
    problem to fix and no async work left to do -- as a completed job, so it
    gets a shareable job_id backed by the same jobs table and result page as
    transcription jobs (see GP3 in docs/GUIDED-PASS.md). No queue involvement:
    this drives the store straight through its normal create -> ready ->
    claim -> complete sequence so the row ends up indistinguishable from one
    a real worker processed, without adding any new store method.

    `input_bytes` (browser-registered transcriptions) is stored under the same
    transcribe-jobs/{id}/input{ext} key a server transcription uses, so
    generate-variants' job_id path can read it back after a restart. Storing
    it is best-effort: a failed write leaves storage_key="" and the job still
    completes -- generate-variants then falls back to `upload_id`'s local file
    or answers 409, never 500."""
    # Get the job database.
    store = get_job_store()
    # Make a fresh random id.
    job_id = uuid.uuid4().hex
    # By default there is no stored audio.
    storage_key = ""
    # If we were given the audio...
    if input_bytes is not None:
        # ...work out where it would be saved.
        candidate_key = f"transcribe-jobs/{job_id}/input{Path(source_filename).suffix.lower() or '.wav'}"
        # Try to save it.
        try:
            # Save the audio file.
            get_object_storage().write_bytes(candidate_key, input_bytes)
            # It worked, so remember where it is.
            storage_key = candidate_key
        # If saving fails...
        except Exception:
            # ...write a log line, but carry on. The job can still finish without the audio.
            logger.exception("Could not store input audio for completed job %s", job_id)
    # Create the job in the database.
    job, _ = store.create_job(
        # Give it its id, name, storage key and upload id.
        job_id=job_id, source_filename=source_filename, storage_key=storage_key, upload_id=upload_id
    )
    # Mark it ready, like a normal job would be.
    store.mark_creation_ready(job.id)
    # Claim it for 60 seconds, like a worker would.
    claimed = store.claim_job(job.id, lease_seconds=60.0)
    # Make sure the claim worked.
    assert claimed is not None and claimed.lease_token is not None
    # Save the result and mark the job completed.
    store.mark_completed(job.id, result, lease_token=claimed.lease_token)
    # Read the job back from the database.
    completed = store.get_job(job.id)
    # Make sure it's there.
    assert completed is not None
    # Give it back.
    return completed
