# Lets us write type hints that refer to classes defined later in the file.
from __future__ import annotations

# dataclasses gives us a simple class that is just a bag of fields.
import dataclasses
# We need dates and time gaps to decide when a job is too old.
from datetime import datetime, timedelta, timezone
# Type hints only. They help readers and tools, they don't change how the code runs.
from typing import Any, Optional

# CREATING is an internal-only pre-queued state (row exists, input bytes not
# necessarily durable yet) -- never exposed externally. to_status_payload()
# reports it as "queued" so the public API's status enum stays exactly
# queued|processing|completed|failed.
# The row exists but the audio may not be saved yet. Users never see this status.
CREATING = "creating"
# Waiting in line for a worker.
QUEUED = "queued"
# A worker has picked it up and is working on it.
PROCESSING = "processing"
# Finished successfully. The result is ready.
COMPLETED = "completed"
# Finished with an error.
FAILED = "failed"
# Never stored -- computed at read time (see jobs/routes.py) once a
# terminal job's generated files are old enough that DATA_RETENTION_HOURS
# has almost certainly already deleted them from disk. Reported instead of
# "completed"/"failed" so a stale link reads as gone, not as a fresh error.
# Not stored in the database. We work it out when someone asks, once the job is old.
EXPIRED = "expired"

# Statuses a job never leaves once reached.
# Once a job reaches one of these, it never changes again.
TERMINAL_STATUSES = {COMPLETED, FAILED}

# The only recognized value of Job.waiting_reason / to_status_payload()'s
# "waiting_reason" field -- a job sitting in 'queued' because the boot
# warm-up marker is still fresh (see inference.WarmingUpError,
# jobs/worker.py, jobs/store.py's requeue_after_warmup). Allowlisted
# (to_status_payload only ever emits a value from this set, or None) so a
# future bug -- or a hand-edited DB row -- writing some other string into
# that column can never reach the client.
# The only reason text we are allowed to send to the browser.
WAITING_REASON_WARMING_UP = "warming_up"
# A safe list, so a wrong value in the database can never leak out to the user.
_ALLOWED_WAITING_REASONS = {WAITING_REASON_WARMING_UP}


# A Job is one piece of work, like "turn this audio into notes".
@dataclasses.dataclass
class Job:
    # A unique id. The browser uses it to ask "is my job done?".
    id: str
    # Where the job is now: queued, processing, completed or failed.
    status: str
    # The name of the file the user uploaded.
    source_filename: str
    # Where the audio is saved in storage (the "address" of the file).
    storage_key: str
    # When the job was created.
    created_at: str
    # When the job last changed.
    updated_at: str
    # The id of the upload this job came from.
    upload_id: Optional[str] = None
    # A key that makes the same upload give the same job, not a second one.
    idempotency_key: Optional[str] = None
    # When a worker started working on it.
    started_at: Optional[str] = None
    # When it finished.
    completed_at: Optional[str] = None
    # How many times we have tried to run it.
    attempt_count: int = 0
    # The most tries we allow before we give up.
    max_attempts: int = 3
    # A number from 0 to 99 that says how far along the work is.
    progress: int = 0
    # The finished output (notes, MIDI, and so on). Empty until it's done.
    result: Optional[dict[str, Any]] = None
    # The error message if something went wrong.
    error: Optional[str] = None
    # Fencing token: only the worker holding the lease that matches the
    # job's current lease_token may transition it to completed/failed. Set
    # fresh on every claim (including a stale-job reclaim), so a worker
    # whose job was reclaimed out from under it can't overwrite a newer
    # attempt's result -- its write will match zero rows once the token
    # has moved on.
    # A secret code for the worker that owns the job. An old worker can't overwrite newer work.
    lease_token: Optional[str] = None
    # When the worker's "rental" of the job runs out.
    lease_expires_at: Optional[str] = None
    # Backoff scheduling for a retried job sitting in 'queued': set by
    # mark_failed(retry=True) or requeue_after_warmup, cleared once the
    # worker loop's idle-tick sweep re-enqueues it.
    # When to try again after a failure. Empty if no retry is waiting.
    next_attempt_at: Optional[str] = None
    # Set by requeue_after_warmup, cleared by claim_job on the next claim
    # (and defensively by mark_failed / reclaim_stale_processing_jobs) --
    # see WAITING_REASON_WARMING_UP above for the allowlist this is
    # filtered through before ever reaching to_status_payload().
    # Why the job is waiting, if there's a special reason (like "the server is warming up").
    waiting_reason: Optional[str] = None

    # Turns the job into the small piece of data we send to the browser.
    def to_status_payload(self) -> dict[str, Any]:
        return {
            # The job's id.
            "job_id": self.id,
            # If the job is still being created, we say "queued", because users should only see four statuses.
            "status": "queued" if self.status == CREATING else self.status,
            # How far along the job is.
            "progress": self.progress,
            # The result, once there is one.
            "result": self.result,
            # The error, if there is one.
            "error": self.error,
            # Only send the waiting reason if it is on our safe list. Otherwise send nothing.
            "waiting_reason": (
                self.waiting_reason if self.waiting_reason in _ALLOWED_WAITING_REASONS else None
            ),
        }


# Checks if a finished job is old enough that its files are gone.
def is_past_retention(job: "Job", retention_hours: float) -> bool:
    """A terminal job's generated MIDI/WAV files live on local disk (or,
    once GP3's synchronous-generation jobs exist, may never have had a
    stored input at all) and are swept by inference.cleanup_stale_files
    after DATA_RETENTION_HOURS -- but the job row itself is never deleted.
    Without this check, an old job would keep reporting 'completed'/'failed'
    with download links that 404, instead of reading as gone. Also decides
    whether a repeat upload may reuse the row (service.create_transcription_job)."""
    # A job that isn't finished yet is never "too old".
    if job.status not in (COMPLETED, FAILED):
        return False
    # Use the finish time. If that's missing, use the last update time.
    reference = job.completed_at or job.updated_at
    # The time is saved as text, so we turn it back into a real date.
    try:
        # Read the date from the text.
        finished_at = datetime.fromisoformat(reference)
    # If the date is broken or missing, treat the job as not old.
    except (TypeError, ValueError):
        return False
    # If the date has no time zone, assume UTC so we can compare dates safely.
    if finished_at.tzinfo is None:
        # Add the UTC time zone to the date.
        finished_at = finished_at.replace(tzinfo=timezone.utc)
    # True if the job finished longer ago than the number of hours we keep data.
    return datetime.now(timezone.utc) - finished_at > timedelta(hours=retention_hours)
