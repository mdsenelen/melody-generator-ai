# Lets us write type hints that refer to classes defined later in the file.
from __future__ import annotations

# For saving and reading results as JSON text.
import json
# For writing log messages.
import logging
# SQLite is a small database stored in one file. We use it on your own computer.
import sqlite3
# For making random unique ids.
import uuid
# Date and time tools.
from datetime import datetime, timedelta, timezone
# Path helps us work with file locations.
from pathlib import Path
# Type hints for "anything", for functions, for "maybe empty" values, and for describing a rulebook.
from typing import Any, Callable, Optional, Protocol

# The job class, and the names of the job statuses.
from .models import COMPLETED, CREATING, FAILED, PROCESSING, QUEUED, WAITING_REASON_WARMING_UP, Job

# A logger named after this file.
logger = logging.getLogger(__name__)

# The table that holds our jobs. Each line below is one column (one piece of information about a job).
_SCHEMA = """
CREATE TABLE IF NOT EXISTS transcription_jobs (
    id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    source_filename TEXT NOT NULL,
    storage_key TEXT NOT NULL,
    upload_id TEXT,
    idempotency_key TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0,
    max_attempts INTEGER NOT NULL DEFAULT 3,
    progress INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    result TEXT,
    error TEXT,
    lease_token TEXT,
    lease_expires_at TEXT,
    next_attempt_at TEXT,
    waiting_reason TEXT
)
"""
# Older databases may lack some columns. This is the list of columns we try to add to them.
# Additive migration for a DB created before a given column existed --
# each ADD COLUMN is attempted and a "duplicate column" failure is
# swallowed, so this is safe to run against both a fresh local dev DB and
# the live production Postgres instance (see jobs/service.py).
# The columns we try to add: (name, type).
_MIGRATION_COLUMNS = (
    ("lease_token", "TEXT"),
    ("lease_expires_at", "TEXT"),
    ("next_attempt_at", "TEXT"),
    ("waiting_reason", "TEXT"),
)
# An index makes looking up jobs by status fast.
_STATUS_INDEX = (
    "CREATE INDEX IF NOT EXISTS ix_transcription_jobs_status "
    "ON transcription_jobs (status)"
)
# A rule inside the database: only one job at a time per upload key, unless that job failed.
# Partial unique index: at most one non-permanently-failed job per
# idempotency key. Enforced by the database itself (not a Python lock), so
# it's correct across any number of web instances/processes sharing the
# same database -- a failed job is excluded so a genuinely fresh retry
# after a permanent failure can still get a new row for the same key.
# Postgres and SQLite (3.24+) both support this exact syntax, including the
# matching `ON CONFLICT (...) WHERE ...` used in create_job below.
# create_job re-inserts when the row that blocked its INSERT is released before
# it can be re-read (see SQLJobStore.create_job).
# How many times we retry creating a job if a race with another request happens.
_CREATE_JOB_MAX_ATTEMPTS = 5

# The SQL that creates that "one job per key" rule.
_IDEMPOTENCY_UNIQUE_INDEX = (
    "CREATE UNIQUE INDEX IF NOT EXISTS ux_transcription_jobs_idempotency "
    "ON transcription_jobs (idempotency_key) WHERE status != 'failed'"
)
# An old, plain index that we remove, so it doesn't clash with the new one.
# Older SQLJobStore versions created a plain (non-unique) index with this
# name on the same column; drop it if present so it doesn't shadow/conflict
# with the unique one above on an upgraded local dev DB.
# The SQL that removes the old index.
_DROP_LEGACY_IDEMPOTENCY_INDEX = "DROP INDEX IF EXISTS ix_transcription_jobs_idempotency"


# Gives back the current time as text, in UTC.
def _now() -> str:
    # Take the current UTC time and turn it into text.
    return datetime.now(timezone.utc).isoformat()


# Works out how long to wait before a retry. It doubles each time, up to 60 seconds.
def _retry_backoff_seconds(attempt_count: int) -> float:
    # 2s, 4s, 8s, 16s, ... capped at 60s -- comfortably under
    # DEFAULT_STALE_AFTER_SECONDS (180s) so a backoff delay is never
    # mistaken for a dead worker.
    # 2 seconds, then 4, 8, 16 and so on, but never more than 60.
    return min(60.0, 2.0 * (2 ** max(0, attempt_count - 1)))


# Describes everything a job database must be able to do. It's a rulebook, not real code.
class JobStore(Protocol):
    # Create a job (or give back the one that already exists for this key).
    def create_job(
        self,
        *,
        source_filename: str,
        storage_key: str,
        upload_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        max_attempts: int = 3,
        job_id: Optional[str] = None,
    ) -> tuple[Job, bool]: ...

    # Look up one job by its id.
    def get_job(self, job_id: str) -> Optional[Job]: ...

    # Move a job from "creating" to "queued".
    def mark_creation_ready(self, job_id: str) -> bool: ...

    # A worker takes a queued job and starts working on it.
    def claim_job(self, job_id: str, lease_seconds: float) -> Optional[Job]: ...

    # The worker says "I'm still alive" and updates the progress.
    def heartbeat(
        self, job_id: str, *, lease_token: str, progress: int, lease_seconds: float
    ) -> bool: ...

    # Save the result and mark the job completed.
    def mark_completed(self, job_id: str, result: dict[str, Any], *, lease_token: str) -> bool: ...

    # Mark the job as failed (and maybe retry it).
    def mark_failed(
        self, job_id: str, error: str, *, retry: bool, lease_token: Optional[str] = None
    ) -> bool: ...

    # Put a job back in line without counting a failed try.
    def requeue_after_warmup(
        self, job_id: str, *, lease_token: str, delay_seconds: float
    ) -> bool: ...

    # Find jobs whose worker died and put them back in line.
    def reclaim_stale_processing_jobs(self) -> list[str]: ...

    # List the ids of jobs that are waiting in line.
    def get_queued_job_ids(self) -> list[str]: ...

    # Free up the job's upload key, so the same upload can create a new job.
    def release_idempotency_key(self, job_id: str) -> bool: ...

    # How long the oldest waiting job has been waiting.
    def oldest_queued_job_age_seconds(self) -> Optional[float]: ...

    # List the retries whose waiting time is over.
    def get_ready_retry_job_ids(self) -> list[str]: ...

    # Fix jobs that got stuck while being created.
    def reconcile_stuck_creating_jobs(
        self, stale_after_seconds: float, exists: Callable[[str], bool]
    ) -> list[str]: ...


# Turns one row from the database into a Job object.
def _row_to_job(row: tuple) -> Job:
    # Take the row apart into one named variable per column.
    (
        id_, status, source_filename, storage_key, upload_id, idempotency_key,
        attempt_count, max_attempts, progress, created_at, updated_at,
        started_at, completed_at, result_json, error,
        lease_token, lease_expires_at, next_attempt_at, waiting_reason,
    ) = row
    # Build the Job object from those variables.
    return Job(
        id=id_,
        status=status,
        source_filename=source_filename,
        storage_key=storage_key,
        upload_id=upload_id,
        idempotency_key=idempotency_key,
        attempt_count=attempt_count,
        max_attempts=max_attempts,
        progress=progress,
        created_at=created_at,
        updated_at=updated_at,
        started_at=started_at,
        completed_at=completed_at,
        # The result is saved as JSON text, so turn it back into a dictionary. If there is none, use nothing.
        result=json.loads(result_json) if result_json else None,
        error=error,
        lease_token=lease_token,
        lease_expires_at=lease_expires_at,
        next_attempt_at=next_attempt_at,
        waiting_reason=waiting_reason,
    )


# The list of columns we read, in the same order as the row above.
_COLUMNS = (
    "id, status, source_filename, storage_key, upload_id, idempotency_key, "
    "attempt_count, max_attempts, progress, created_at, updated_at, "
    "started_at, completed_at, result, error, "
    "lease_token, lease_expires_at, next_attempt_at, waiting_reason"
)


# Reads and writes jobs in a database. It works with SQLite (on your computer) and Postgres (in production).
class SQLJobStore:
    """Job metadata store backed by any DB-API 2.0 connection.

    Works unmodified against both sqlite3 (dev/tests) and psycopg (Postgres,
    production) -- the only per-backend difference is the parameter
    placeholder. Every state transition that matters for correctness
    (creation dedup, claim, completion, reclaim) is a single conditional
    SQL statement rather than read-then-write from Python, so it's correct
    under real concurrency (multiple web instances, multiple workers), not
    just under a single process's in-memory lock.
    """

    # Set up the store.
    def __init__(self, connect: Callable[[], Any], placeholder: str = "?"):
        # Remember how to open a database connection.
        self._connect = connect
        # Remember the symbol this database uses for "fill in a value here" (? or %s).
        self._ph = placeholder
        # Make sure the table exists.
        self._init_schema()

    # Swaps our "?" placeholders for the right symbol for this database.
    def _q(self, sql: str) -> str:
        # If the database already uses "?", leave the SQL alone. Otherwise swap them.
        return sql.replace("?", self._ph) if self._ph != "?" else sql

    # Creates the table and the indexes, and adds missing columns.
    def _init_schema(self) -> None:
        # Open a database connection.
        conn = self._connect()
        # Always close the connection at the end.
        try:
            # Get a cursor, the thing that runs SQL.
            cur = conn.cursor()
            # Create the table if it doesn't exist.
            cur.execute(_SCHEMA)
            # Commit before the migration loop below: on Postgres, an
            # ADD COLUMN failure (e.g. the column already exists on a
            # freshly created table, since _SCHEMA already defines it)
            # aborts the whole open transaction, and the except branch's
            # rollback() would otherwise discard this still-uncommitted
            # CREATE TABLE along with it. SQLite doesn't have this failure
            # mode, but committing here is harmless for it too.
            # Save the table now, so a later error can't undo it.
            conn.commit()
            # Go through the extra columns...
            for column, coltype in _MIGRATION_COLUMNS:
                # ...try to add each one...
                try:
                    # ...by running the "add column" SQL.
                    cur.execute(f"ALTER TABLE transcription_jobs ADD COLUMN {column} {coltype}")
                    # Save it.
                    conn.commit()
                # If the column was already there, the database complains...
                except Exception:
                    # ...so we undo that step and go on. That's fine.
                    conn.rollback()
            # Remove the old index, if it's there.
            cur.execute(_DROP_LEGACY_IDEMPOTENCY_INDEX)
            # Create the "one job per key" rule.
            cur.execute(_IDEMPOTENCY_UNIQUE_INDEX)
            # Create the index on status.
            cur.execute(_STATUS_INDEX)
            # Save everything.
            conn.commit()
        # Whatever happens, do this at the end.
        finally:
            # Close the connection.
            conn.close()

    # Creates a job, or gives back the one that already exists for the same key.
    def create_job(
        self,
        *,
        source_filename: str,
        storage_key: str,
        upload_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        max_attempts: int = 3,
        job_id: Optional[str] = None,
    ) -> tuple[Job, bool]:
        # Try a few times, in case another request wins a race against us.
        """Create a job, or return the existing one for `idempotency_key`.

        The INSERT is a no-op while another row holds the key, and the winner
        is then re-read by key. That row can lose the key in between -- a
        concurrent upload of an expired file releases it (see
        release_idempotency_key) before inserting its own replacement -- so
        the re-read comes back empty. Nothing holds the key at that moment,
        so the right move is simply to INSERT again; a few attempts cover any
        realistic number of racing requests."""
        for _ in range(_CREATE_JOB_MAX_ATTEMPTS):
            # Try once to create the job.
            outcome = self._create_job_once(
                source_filename=source_filename,
                storage_key=storage_key,
                upload_id=upload_id,
                idempotency_key=idempotency_key,
                max_attempts=max_attempts,
                job_id=job_id,
            )
            # If we got an answer...
            if outcome is not None:
                # ...give it back.
                return outcome
        # If we never got an answer after all the tries, we stop with an error.
        raise RuntimeError(
            f"Could not create or find a job for idempotency key after "
            f"{_CREATE_JOB_MAX_ATTEMPTS} attempts"
        )

    # Does one try at creating a job.
    def _create_job_once(
        self,
        *,
        source_filename: str,
        storage_key: str,
        upload_id: Optional[str] = None,
        idempotency_key: Optional[str] = None,
        max_attempts: int = 3,
        job_id: Optional[str] = None,
    ) -> Optional[tuple[Job, bool]]:
        # Atomic upsert: the partial unique index on idempotency_key (see
        # _IDEMPOTENCY_UNIQUE_INDEX) is what makes this safe across
        # multiple web instances -- if a row for this key already exists
        # and isn't 'failed', the INSERT becomes a no-op at the database
        # level (not a Python-level check-then-act), so two processes
        # racing to create the same job can't both succeed.
        # Use the given id, or make a new random one.
        job_id = job_id or uuid.uuid4().hex
        # Remember the time now.
        now = _now()
        # Open a database connection.
        conn = self._connect()
        # Always close it at the end.
        try:
            # Get a cursor.
            cur = conn.cursor()
            # If we have a duplicate-stopping key...
            if idempotency_key:
                # ...insert the job, and do nothing if a job with that key already exists.
                cur.execute(
                    # Swap the placeholders for this database.
                    self._q(
                        "INSERT INTO transcription_jobs "
                        "(id, status, source_filename, storage_key, upload_id, "
                        "idempotency_key, attempt_count, max_attempts, progress, "
                        "created_at, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, 0, ?, 0, ?, ?) "
                        "ON CONFLICT (idempotency_key) WHERE status != 'failed' DO NOTHING"
                    ),
                    # The values for the "?" placeholders, in order.
                    (job_id, CREATING, source_filename, storage_key, upload_id,
                     idempotency_key, max_attempts, now, now),
                )
            # Otherwise, there's no key...
            else:
                # ...so we simply insert the job.
                cur.execute(
                    self._q(
                        "INSERT INTO transcription_jobs "
                        "(id, status, source_filename, storage_key, upload_id, "
                        "idempotency_key, attempt_count, max_attempts, progress, "
                        "created_at, updated_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, 0, ?, 0, ?, ?)"
                    ),
                    (job_id, CREATING, source_filename, storage_key, upload_id,
                     idempotency_key, max_attempts, now, now),
                )
            # Save the change.
            conn.commit()
        # Always close the connection at the end.
        finally:
            # Close it.
            conn.close()

        # Whichever row now represents this idempotency key is the winner
        # of the race, regardless of which process's INSERT actually took
        # effect -- re-reading it (rather than trusting our own job_id) is
        # what makes the *caller* see a consistent result too.
        # Find the job that now owns this key. That is the "winner". Without a key, it's our own job.
        winner = self._find_by_idempotency_key(idempotency_key) if idempotency_key else self.get_job(job_id)
        # If no winner was found...
        if winner is None:
            # ...the key was freed in the meantime, so give back nothing and let the caller try again.
            return None  # the key holder was released after our no-op INSERT; create_job retries
        # Give back the winner, and True if it is our own new job.
        return winner, winner.id == job_id

    # Finds a job by its duplicate-stopping key (ignoring failed jobs).
    def _find_by_idempotency_key(self, idempotency_key: str) -> Optional[Job]:
        # Open a database connection.
        conn = self._connect()
        # Always close it at the end.
        try:
            # Get a cursor.
            cur = conn.cursor()
            # Look for the newest job with that key that hasn't failed.
            cur.execute(
                self._q(
                    f"SELECT {_COLUMNS} FROM transcription_jobs "
                    "WHERE idempotency_key = ? AND status != ? "
                    "ORDER BY created_at DESC LIMIT 1"
                ),
                (idempotency_key, FAILED),
            )
            # Get the first row, if there is one.
            row = cur.fetchone()
            # Turn the row into a Job, or give back nothing.
            return _row_to_job(tuple(row)) if row else None
        # Always close the connection at the end.
        finally:
            # Close it.
            conn.close()

    # Looks up a job by its id.
    def get_job(self, job_id: str) -> Optional[Job]:
        # Open a database connection.
        conn = self._connect()
        # Always close it at the end.
        try:
            # Get a cursor.
            cur = conn.cursor()
            # Look for the job with this id.
            cur.execute(
                self._q(f"SELECT {_COLUMNS} FROM transcription_jobs WHERE id = ?"),
                (job_id,),
            )
            # Get the row, if there is one.
            row = cur.fetchone()
            # Turn it into a Job, or give back nothing.
            return _row_to_job(tuple(row)) if row else None
        # Always close the connection at the end.
        finally:
            # Close it.
            conn.close()

    # Moves a job from "creating" to "queued" once its audio is safely saved.
    def mark_creation_ready(self, job_id: str) -> bool:
        """Transition creating -> queued once input bytes are durably
        stored. Returns False if the job wasn't in 'creating' (already
        handled, e.g. by the stuck-creating reconciler)."""
        # Remember the time now.
        now = _now()
        # Open a database connection.
        conn = self._connect()
        # Always close it at the end.
        try:
            # Get a cursor.
            cur = conn.cursor()
            # Change the status, but only if it is still "creating".
            cur.execute(
                self._q(
                    "UPDATE transcription_jobs SET status = ?, updated_at = ? "
                    "WHERE id = ? AND status = ?"
                ),
                (QUEUED, now, job_id, CREATING),
            )
            # Save the change.
            conn.commit()
            # True if exactly one job was changed.
            return cur.rowcount == 1
        # Always close the connection at the end.
        finally:
            # Close it.
            conn.close()

    # A worker takes a queued job. This is a single SQL step, so two workers can't both take it.
    def claim_job(self, job_id: str, lease_seconds: float) -> Optional[Job]:
        """Atomically transition queued -> processing and issue a fresh
        lease token. Returns None if the job doesn't exist or isn't queued
        (already claimed by another worker, already terminal, etc) -- the
        caller should treat that as "nothing to do", not an error."""
        # Remember the time now.
        now = _now()
        # Make a new secret code for this worker.
        lease_token = uuid.uuid4().hex
        # Work out when the rental runs out.
        lease_expires_at = (datetime.now(timezone.utc) + timedelta(seconds=lease_seconds)).isoformat()
        # Open a database connection.
        conn = self._connect()
        # Always close it at the end.
        try:
            # Get a cursor.
            cur = conn.cursor()
            # Change the status to "processing" and save the new code, but only if the job is still queued.
            cur.execute(
                self._q(
                    "UPDATE transcription_jobs "
                    "SET status = ?, started_at = ?, updated_at = ?, progress = 50, "
                    "lease_token = ?, lease_expires_at = ?, next_attempt_at = NULL, "
                    "waiting_reason = NULL "
                    "WHERE id = ? AND status = ?"
                ),
                (PROCESSING, now, now, lease_token, lease_expires_at, job_id, QUEUED),
            )
            # Save the change.
            conn.commit()
            # True if we took the job. False if someone else was faster.
            claimed = cur.rowcount == 1
        # Always close the connection at the end.
        finally:
            # Close it.
            conn.close()
        # Give back the job if we got it, otherwise nothing.
        return self.get_job(job_id) if claimed else None

    # Renews the worker's rental and updates the progress.
    def heartbeat(
        self, job_id: str, *, lease_token: str, progress: int, lease_seconds: float
    ) -> bool:
        """Extend a running job's lease and bump its progress. Used by
        long-running work (chunked transcription) to prove it's still alive
        so reclaim_stale_processing_jobs() doesn't hand the job to another
        worker mid-run. Returns False if lease_token no longer matches (the
        job was already reclaimed) or the job isn't 'processing' -- the
        caller should stop working on it."""
        # Remember the time now.
        now = _now()
        # Work out when the new rental runs out.
        lease_expires_at = (
            datetime.now(timezone.utc) + timedelta(seconds=lease_seconds)
        ).isoformat()
        # Open a database connection.
        conn = self._connect()
        # Always close it at the end.
        try:
            # Get a cursor.
            cur = conn.cursor()
            # Update the rental, but only if the secret code still matches and the job is still processing.
            cur.execute(
                self._q(
                    "UPDATE transcription_jobs "
                    "SET lease_expires_at = ?, progress = ?, updated_at = ? "
                    "WHERE id = ? AND lease_token = ? AND status = ?"
                ),
                (lease_expires_at, int(progress), now, job_id, lease_token, PROCESSING),
            )
            # Save the change.
            conn.commit()
            # True if it worked, False if the job isn't ours anymore.
            return cur.rowcount == 1
        # Always close the connection at the end.
        finally:
            # Close it.
            conn.close()

    # Saves the result and marks the job completed, but only if the secret code still matches.
    def mark_completed(self, job_id: str, result: dict[str, Any], *, lease_token: str) -> bool:
        """Returns False (write discarded) if lease_token no longer matches
        -- the job was reclaimed as stale and a different attempt now owns
        it. The caller must not treat this as its own failure; it just
        means this attempt's result doesn't count anymore."""
        # Remember the time now.
        now = _now()
        # Open a database connection.
        conn = self._connect()
        # Always close it at the end.
        try:
            # Get a cursor.
            cur = conn.cursor()
            # Save the status, the result (as JSON text) and the finish time, if the code matches.
            cur.execute(
                self._q(
                    "UPDATE transcription_jobs "
                    "SET status = ?, result = ?, progress = 100, "
                    "updated_at = ?, completed_at = ? WHERE id = ? AND lease_token = ?"
                ),
                (COMPLETED, json.dumps(result), now, now, job_id, lease_token),
            )
            # Save the change.
            conn.commit()
            # True if it worked, False if the job isn't ours anymore.
            return cur.rowcount == 1
        # Always close the connection at the end.
        finally:
            # Close it.
            conn.close()

    # Marks a job as failed. If it still has tries left and "retry" is on, it goes back in line.
    def mark_failed(
        self, job_id: str, error: str, *, retry: bool, lease_token: Optional[str] = None
    ) -> bool:
        """lease_token=None is used only by the stale-reclaim path itself
        (which owns the transition unconditionally, since it's the one
        deciding a lease has expired); every other caller must pass the
        lease_token it was issued at claim time, and the write is a no-op
        if that token is no longer current. Returns whether the write took
        effect."""
        # Remember the time now.
        now = _now()
        # Open a database connection.
        conn = self._connect()
        # Always close it at the end.
        try:
            # Get a cursor.
            cur = conn.cursor()
            # If we have a secret code, add a check for it to the SQL. Otherwise don't.
            lease_clause = "" if lease_token is None else " AND lease_token = ?"
            # The values for that check.
            params_prefix = () if lease_token is None else (lease_token,)

            # Read the current number of tries and the most tries allowed.
            cur.execute(
                self._q(
                    f"SELECT attempt_count, max_attempts FROM transcription_jobs "
                    f"WHERE id = ?{lease_clause}"
                ),
                (job_id, *params_prefix),
            )
            # Get the row.
            row = cur.fetchone()
            # If there's no such job (or the code doesn't match)...
            if row is None:
                # ...nothing was changed.
                return False
            # This failure counts as one more try.
            attempt_count, max_attempts = row[0] + 1, row[1]

            # If we should retry and have tries left...
            if retry and attempt_count < max_attempts:
                # ...work out when to try again, with a longer wait each time.
                next_attempt_at = (
                    datetime.now(timezone.utc)
                    + timedelta(seconds=_retry_backoff_seconds(attempt_count))
                ).isoformat()
                # Put the job back in line, forget the worker, and remember the error and the retry time.
                cur.execute(
                    self._q(
                        "UPDATE transcription_jobs "
                        "SET status = ?, attempt_count = ?, updated_at = ?, "
                        "started_at = NULL, error = ?, progress = 0, "
                        "lease_token = NULL, lease_expires_at = NULL, next_attempt_at = ?, "
                        "waiting_reason = NULL "
                        f"WHERE id = ?{lease_clause}"
                    ),
                    (QUEUED, attempt_count, now, error, next_attempt_at, job_id, *params_prefix),
                )
            # Otherwise we give up...
            else:
                # ...so mark the job as failed for good.
                cur.execute(
                    self._q(
                        "UPDATE transcription_jobs "
                        "SET status = ?, attempt_count = ?, updated_at = ?, "
                        "completed_at = ?, error = ?, lease_token = NULL, "
                        "lease_expires_at = NULL, next_attempt_at = NULL, waiting_reason = NULL "
                        f"WHERE id = ?{lease_clause}"
                    ),
                    (FAILED, attempt_count, now, now, error, job_id, *params_prefix),
                )
            # Save the change.
            conn.commit()
            # True if the change worked.
            return cur.rowcount == 1
        # Always close the connection at the end.
        finally:
            # Close it.
            conn.close()

    # Puts a job back in line after a "server is warming up" delay, without counting it as a failed try.
    def requeue_after_warmup(
        self, job_id: str, *, lease_token: str, delay_seconds: float
    ) -> bool:
        """Puts a job claimed by this attempt back into 'queued' without
        counting it as a failed attempt (attempt_count untouched) -- used
        when run_basic_pitch raises WarmingUpError (see jobs/worker.py), a
        not-actually-a-failure condition. Deliberately separate from
        mark_failed: that method always bumps attempt_count and can
        eventually exhaust max_attempts, which would wrongly turn "the
        server is still waking up" into a permanent, user-visible failure.

        Reuses the same backoff-then-idle-tick-sweep mechanism a real
        failure's retry already relies on (next_attempt_at +
        get_ready_retry_job_ids), just with a short fixed delay instead of
        exponential backoff. waiting_reason is what to_status_payload (see
        models.Job) surfaces to the client while the job sits in this
        state -- cleared on the next claim_job, and defensively on
        mark_failed / reclaim_stale_processing_jobs too.

        lease_token is required (unlike mark_failed's optional one): this
        is only ever called from the worker's own in-flight attempt, which
        always has one -- a write with a stale token is a no-op, same
        fencing guarantee as every other transition here.
        """
        # Remember the time now.
        now = _now()
        # Work out when to try again.
        next_attempt_at = (
            datetime.now(timezone.utc) + timedelta(seconds=delay_seconds)
        ).isoformat()
        # Open a database connection.
        conn = self._connect()
        # Always close it at the end.
        try:
            # Get a cursor.
            cur = conn.cursor()
            # Put the job back in line, remember why it waits, and forget the worker. Only if the secret code matches.
            cur.execute(
                self._q(
                    "UPDATE transcription_jobs "
                    "SET status = ?, updated_at = ?, started_at = NULL, progress = 0, "
                    "waiting_reason = ?, lease_token = NULL, lease_expires_at = NULL, "
                    "next_attempt_at = ? "
                    "WHERE id = ? AND lease_token = ?"
                ),
                (QUEUED, now, WAITING_REASON_WARMING_UP, next_attempt_at, job_id, lease_token),
            )
            # Save the change.
            conn.commit()
            # True if it worked.
            return cur.rowcount == 1
        # Always close the connection at the end.
        finally:
            # Close it.
            conn.close()

    # Finds jobs whose worker died (their rental ran out) and puts them back in line, or marks them failed.
    def reclaim_stale_processing_jobs(self) -> list[str]:
        """Recover jobs whose worker crashed (or is presumed dead) mid-
        processing. Staleness is governed entirely by lease_expires_at,
        set at claim time from claim_job's lease_seconds -- there's no
        separate "how long is too long" threshold here; whoever claims a
        job already decided that when it claimed it. Unlike a select-then-
        update, the lease is cleared in the *same* UPDATE that requeues
        the job, so it's atomic with respect to the original worker's own
        completion write: whichever of the two statements the database
        serializes first wins, and the other one's WHERE clause
        (status='processing' here, or lease_token=<old> there) simply
        matches zero rows."""
        # Remember the time now.
        now = _now()
        # Open a database connection.
        conn = self._connect()
        # Always close it at the end.
        try:
            # Get a cursor.
            cur = conn.cursor()
            # Find the jobs that are still "processing" but whose rental has run out.
            cur.execute(
                self._q(
                    f"SELECT {_COLUMNS} FROM transcription_jobs "
                    "WHERE status = ? AND lease_expires_at IS NOT NULL AND lease_expires_at < ?"
                ),
                (PROCESSING, now),
            )
            # Turn each row into a Job.
            stale = [_row_to_job(tuple(row)) for row in cur.fetchall()]

            # The ids of the jobs we put back in line.
            requeued: list[str] = []
            # Go through the stale jobs.
            for job in stale:
                # This counts as one more try.
                attempt_count = job.attempt_count + 1
                # If there are tries left...
                if attempt_count < job.max_attempts:
                    # ...put the job back in line with an error message and a retry time.
                    cur.execute(
                        self._q(
                            "UPDATE transcription_jobs "
                            "SET status = ?, attempt_count = ?, updated_at = ?, "
                            "started_at = NULL, error = ?, progress = 0, "
                            "lease_token = NULL, lease_expires_at = NULL, next_attempt_at = ?, "
                            "waiting_reason = NULL "
                            "WHERE id = ? AND status = ? AND lease_expires_at < ?"
                        ),
                        (QUEUED, attempt_count, now,
                         "Worker did not finish processing this job in time",
                         now, job.id, PROCESSING, now),
                    )
                    # If it worked...
                    if cur.rowcount == 1:
                        # ...remember this job id.
                        requeued.append(job.id)
                # Otherwise, no tries are left...
                else:
                    # ...so mark the job as failed for good.
                    cur.execute(
                        self._q(
                            "UPDATE transcription_jobs "
                            "SET status = ?, attempt_count = ?, updated_at = ?, "
                            "completed_at = ?, error = ?, lease_token = NULL, "
                            "lease_expires_at = NULL, next_attempt_at = NULL, "
                            "waiting_reason = NULL "
                            "WHERE id = ? AND status = ? AND lease_expires_at < ?"
                        ),
                        (FAILED, attempt_count, now, now,
                         "Worker did not finish processing this job in time (max attempts reached)",
                         job.id, PROCESSING, now),
                    )
            # Save the changes.
            conn.commit()
        # Always close the connection at the end.
        finally:
            # Close it.
            conn.close()
        # Give back the ids that were put back in line.
        return requeued

    # Lists the queued jobs that have no waiting retry time.
    def get_queued_job_ids(self) -> list[str]:
        """Jobs sitting in 'queued' with no corresponding queue message --
        e.g. after an InProcessJobQueue restart, which loses unclaimed
        messages. Used once at worker startup to re-enqueue them. Excludes
        jobs with a future next_attempt_at (backoff delay in progress);
        those are handled by get_ready_retry_job_ids instead."""
        # Open a database connection.
        conn = self._connect()
        # Always close it at the end.
        try:
            # Get a cursor.
            cur = conn.cursor()
            # Ask for the ids of queued jobs, oldest first, that have no future retry time.
            cur.execute(
                self._q(
                    "SELECT id FROM transcription_jobs "
                    "WHERE status = ? AND next_attempt_at IS NULL ORDER BY created_at"
                ),
                (QUEUED,),
            )
            # Give back just the ids.
            return [row[0] for row in cur.fetchall()]
        # Always close the connection at the end.
        finally:
            # Close it.
            conn.close()

    # Frees a finished job's duplicate-stopping key, so the same upload can create a fresh job.
    def release_idempotency_key(self, job_id: str) -> bool:
        """Detach a finished job from its idempotency key so the same upload
        can create a fresh job. The row itself stays (result, history, links
        by id keep resolving); only the key that makes a repeat upload match
        it is cleared. Limited to 'completed' rows: a job that is still in
        flight must keep deduplicating. Safe to call twice and from several
        web instances at once -- the new job's INSERT still goes through the
        unique index, so exactly one of them wins."""
        # Open a database connection.
        conn = self._connect()
        # Always close it at the end.
        try:
            # Get a cursor.
            cur = conn.cursor()
            # Clear the key, but only for completed jobs.
            cur.execute(
                self._q(
                    "UPDATE transcription_jobs SET idempotency_key = NULL "
                    "WHERE id = ? AND status = ?"
                ),
                (job_id, COMPLETED),
            )
            # Save the change.
            conn.commit()
            # True if a job was changed.
            return cur.rowcount > 0
        # Always close the connection at the end.
        finally:
            # Close it.
            conn.close()

    # How many seconds the oldest queued job has been waiting.
    def oldest_queued_job_age_seconds(self) -> Optional[float]:
        """How long the oldest job still in 'queued' has been waiting, or
        None when nothing is queued. Measured from created_at rather than
        updated_at so a job that has already been retried reports the total
        wait a user has experienced, not just its current attempt's -- this
        is the number /health surfaces, where the interesting case is "a job
        is sitting there with nothing picking it up"."""
        # Open a database connection.
        conn = self._connect()
        # Always close it at the end.
        try:
            # Get a cursor.
            cur = conn.cursor()
            # Find the oldest creation time among queued jobs.
            cur.execute(
                self._q("SELECT MIN(created_at) FROM transcription_jobs WHERE status = ?"),
                (QUEUED,),
            )
            # Get the row.
            row = cur.fetchone()
        # Always close the connection at the end.
        finally:
            # Close it.
            conn.close()
        # Take the time out of the row, if there is one.
        oldest = row[0] if row else None
        # If nothing is queued...
        if not oldest:
            # ...give back nothing.
            return None
        # Turn the time text into a date.
        created_at = datetime.fromisoformat(oldest)
        # If it has no time zone, assume UTC.
        if created_at.tzinfo is None:
            # Add the UTC time zone.
            created_at = created_at.replace(tzinfo=timezone.utc)
        # How many seconds ago that was. Never less than 0.
        return max(0.0, (datetime.now(timezone.utc) - created_at).total_seconds())

    # Lists the retries whose waiting time is over.
    def get_ready_retry_job_ids(self) -> list[str]:
        """Queued retries whose backoff delay has elapsed. Clears
        next_attempt_at as part of the same call so the next idle tick
        doesn't return the same job again before a worker has claimed it
        (claim_job also clears it, but that's only reached once a worker
        actually dequeues the id this method hands back)."""
        # Remember the time now.
        now = _now()
        # Open a database connection.
        conn = self._connect()
        # Always close it at the end.
        try:
            # Get a cursor.
            cur = conn.cursor()
            # Find the queued jobs whose retry time has passed.
            cur.execute(
                self._q(
                    "SELECT id FROM transcription_jobs "
                    "WHERE status = ? AND next_attempt_at IS NOT NULL AND next_attempt_at <= ?"
                ),
                (QUEUED, now),
            )
            # Make a list of their ids.
            ready = [row[0] for row in cur.fetchall()]
            # For each one...
            for job_id in ready:
                # ...clear the retry time, so the next check doesn't list it again.
                cur.execute(
                    self._q(
                        "UPDATE transcription_jobs SET next_attempt_at = NULL "
                        "WHERE id = ? AND status = ?"
                    ),
                    (job_id, QUEUED),
                )
            # Save the changes.
            conn.commit()
            # Give back the list of ids.
            return ready
        # Always close the connection at the end.
        finally:
            # Close it.
            conn.close()

    # Fixes jobs that got stuck while being created, for example because the server died.
    def reconcile_stuck_creating_jobs(
        self, stale_after_seconds: float, exists: Callable[[str], bool]
    ) -> list[str]:
        """Recovers from a crash between the DB insert and the storage
        write / queued transition in create_transcription_job (see
        service.py). `exists` checks whether the job's input bytes actually
        made it to object storage: if so, the row just missed its queued
        transition and is safe to release; if not, the input was never
        durably stored and the job can't be run. Returns ids that were
        released to 'queued' (the caller enqueues them)."""
        # Anything created before this time is "stuck".
        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=stale_after_seconds)).isoformat()
        # Open a database connection.
        conn = self._connect()
        # Always close it at the end.
        try:
            # Get a cursor.
            cur = conn.cursor()
            # Find the jobs that are still "creating" and are older than the cutoff.
            cur.execute(
                self._q(
                    "SELECT id, storage_key FROM transcription_jobs "
                    "WHERE status = ? AND created_at < ?"
                ),
                (CREATING, cutoff),
            )
            # Get all of those rows.
            stuck = cur.fetchall()
        # Always close the connection at the end.
        finally:
            # Close it.
            conn.close()

        # The ids we free up.
        released: list[str] = []
        # Go through the stuck jobs.
        for job_id, storage_key in stuck:
            # If the audio is safely in storage...
            if exists(storage_key):
                # ...the job only missed its last step, so release it...
                if self.mark_creation_ready(job_id):
                    # ...and remember its id.
                    released.append(job_id)
            # If the audio was never saved...
            else:
                # ...the job can never run, so mark it as failed.
                self.mark_failed(
                    job_id,
                    "Job creation did not complete (input audio was never stored)",
                    retry=False,
                )
        return released


# The default place for the SQLite file: "data/jobs.db" in the backend folder.
_DEFAULT_SQLITE_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "jobs.db"


# Opens a connection to the SQLite file.
def _sqlite_connect(path: str) -> sqlite3.Connection:
    # Make the folder for the file, if it isn't there yet.
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # Open the database file. Wait up to 30 seconds if another thread is using it.
    conn = sqlite3.connect(path, timeout=30)
    # Use WAL mode, so reading and writing can happen at the same time.
    conn.execute("PRAGMA journal_mode=WAL")
    # Give back the connection.
    return conn


# Makes a job store that uses a SQLite file.
def create_sqlite_job_store(path: Optional[str] = None) -> SQLJobStore:
    # Use the given path, or the default one.
    db_path = path or str(_DEFAULT_SQLITE_PATH)
    # Build the store with a function that opens the SQLite file.
    return SQLJobStore(connect=lambda: _sqlite_connect(db_path), placeholder="?")


# Makes a job store that uses Postgres (for production).
def create_postgres_job_store(dsn: str) -> SQLJobStore:
    # The Postgres library is only needed in production, so we load it here.
    try:
        # Import the Postgres library.
        import psycopg
    # If the library isn't installed, we explain clearly what to do.
    except ImportError as exc:  # pragma: no cover - exercised only when DATABASE_URL is set
        # Stop with a clear error message.
        raise RuntimeError(
            "DATABASE_URL is set but psycopg is not installed; add psycopg[binary] "
            "to requirements.txt / your production environment"
        ) from exc

    # Build the store with a function that connects to Postgres.
    return SQLJobStore(connect=lambda: psycopg.connect(dsn), placeholder="%s")


# Picks which database to use, based on settings.
def create_job_store_from_env(env: Optional[dict[str, str]] = None) -> SQLJobStore:
    # Load the os module here, only when it's needed.
    import os

    # Use the settings given to us, or the real environment settings if none were given.
    env = env if env is not None else os.environ
    # Look for the Postgres address.
    database_url = env.get("DATABASE_URL")
    # If there is one, use Postgres.
    if database_url:
        # Write a log line saying we use Postgres.
        logger.info("Using Postgres job store")
        # Make and return the Postgres store.
        return create_postgres_job_store(database_url)
    # No address was set, so write a log line saying we use SQLite.
    logger.info("Using SQLite job store (set DATABASE_URL for Postgres in production)")
    # Make and return the SQLite store.
    return create_sqlite_job_store(env.get("JOB_DB_PATH"))
