# Lets us write type hints that refer to classes defined later in the file.
from __future__ import annotations

# For writing log messages.
import logging
# For reading settings from the environment.
import os
# Date and time tools (not all of them are used here).
from datetime import datetime, timedelta, timezone
# "partial" lets us pre-fill some arguments of a function.
from functools import partial
# Type hints for "anything" and for "maybe empty" values.
from typing import Any, Optional

# The FastAPI tools: the router, form fields, file uploads and errors.
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
# Lets us run slow, blocking work on a separate thread, so the server stays responsive.
from fastapi.concurrency import run_in_threadpool
# Lets us send a JSON answer with a status code we choose.
from fastapi.responses import JSONResponse

# The tool that limits how often one person can call a route.
from app.rate_limit import rate_limiter
# The shapes of the request bodies for "analyze" and for "register transcription".
from app.schemas import AnalyzeRequest, RegisterTranscriptionRequest

# The job statuses, and the check for "too old".
from .models import COMPLETED, EXPIRED, FAILED, Job, is_past_retention
# The functions that create jobs and give us the job database.
from .service import create_completed_job, create_transcription_job, get_job_store

# The router holds our routes. Another file plugs it into the app.
router = APIRouter()
# A logger named after this file.
logger = logging.getLogger(__name__)

# Both trigger real Basic Pitch inference cost with no auth in front of
# them -- see CLAUDE.md's Production Readiness/Security notes.
# How many transcribe requests one person may send per time window. Default is 5.
TRANSCRIBE_RATE_LIMIT = int(os.environ.get("TRANSCRIBE_RATE_LIMIT", "5"))
# The length of that time window in seconds. Default is 300 (5 minutes).
TRANSCRIBE_RATE_WINDOW_SECONDS = float(os.environ.get("TRANSCRIBE_RATE_WINDOW_SECONDS", "300"))

# POST /api/transcriptions gets its own bucket rather than sharing
# "transcribe": a browser attempt whose registration 422s falls back to
# POST /api/transcribe, and sharing would count that one user action twice
# (a surprise 429 on the fallback). Higher limit than "transcribe" because
# registration is cheap -- MIDI-from-notes, no Basic Pitch, no heavy lock.
# How many "register transcription" requests are allowed per window. Default is 10.
REGISTER_TRANSCRIPTION_RATE_LIMIT = int(os.environ.get("REGISTER_TRANSCRIPTION_RATE_LIMIT", "10"))


# This route accepts POST requests at /transcribe.
@router.post(
    "/transcribe",
    # The limit: too many requests from one person gets a 429 "slow down" answer.
    dependencies=[Depends(rate_limiter("transcribe", TRANSCRIBE_RATE_LIMIT, TRANSCRIBE_RATE_WINDOW_SECONDS))],
)
# Starts a transcription job and answers right away with a job id.
async def create_transcribe_job(
    # The audio file, if the browser sends it with this request.
    file: Optional[UploadFile] = File(None),
    # The id of an earlier upload, if the file was uploaded before.
    upload_id: Optional[str] = Form(None),
    # The file name of that earlier upload.
    filename: Optional[str] = Form(None),
) -> JSONResponse:
    # Deliberately mirrors inference.py's _read_upload_bytes /
    # _resolve_upload_path pair (same validation, same "existing upload"
    # resolution) rather than duplicating that logic here.
    # Load inference here, only when needed, so this file stays light to import.
    from app import inference

    # If a file came with the request...
    if file is not None:
        # ...read all its bytes (with the size and type checks).
        raw = await inference._read_upload_bytes(file)
        # Use its name, or "audio.wav" if it has none.
        source_filename = file.filename or "audio.wav"
    # Otherwise the browser must be pointing at an earlier upload.
    else:
        # Find that earlier upload on disk.
        input_path = inference._resolve_upload_path(filename, upload_id)
        # If we can't find it...
        if input_path is None:
            # ...answer with a 404 "not found" error.
            raise HTTPException(
                status_code=404,
                detail="No file uploaded and no matching prior upload found",
            )
        # Read the earlier upload's bytes.
        raw = input_path.read_bytes()
        # Use its file name.
        source_filename = input_path.name

    # File I/O (storage write) and DB access are blocking; keep them off
    # the event loop like every other route in this app (see
    # inference.py's _run_generation).
    # Create the job on a separate thread, because saving files and databases is slow and would block the server.
    job = await run_in_threadpool(create_transcription_job, raw, source_filename, upload_id)

    # Reuse Job.to_status_payload()'s status normalization (it maps the
    # internal-only 'creating' state to 'queued') rather than reading
    # job.status directly -- an idempotent reuse can return a job that's
    # still in 'creating' if the original request is still mid-flight.
    # Answer 202 ("accepted, I'm working on it") with the job id and the job's status.
    return JSONResponse(status_code=202, content={"job_id": job.id, "status": job.to_status_payload()["status"]})


# This route accepts POST requests at /transcriptions.
@router.post(
    "/transcriptions",
    # Same idea: a limit on how often one person can call it.
    dependencies=[
        Depends(
            rate_limiter(
                "register_transcription",
                REGISTER_TRANSCRIPTION_RATE_LIMIT,
                TRANSCRIBE_RATE_WINDOW_SECONDS,
            )
        )
    ],
)
# Saves a transcription the browser already did as a finished job.
async def register_transcription(payload: RegisterTranscriptionRequest) -> dict[str, Any]:
    """Register note events the browser already transcribed (Basic Pitch via
    TF.js) as a completed job -- same result shape as a server transcription,
    so /api/analyze, GET /transcribe/{id} and generate-variants' jobId
    shortcut need no changes. Additive: the server path is untouched and
    remains the frontend's fallback."""
    # Load inference here, only when needed.
    from app import inference  # lazy import, see create_transcribe_job above

    # Turn the note objects into plain dictionaries.
    note_events = [n.model_dump() for n in payload.note_events]
    # Build the result (MIDI and so on) on a separate thread.
    result = await run_in_threadpool(
        # The function that builds a result from the browser's notes.
        inference.register_browser_transcription,
        # The notes the browser found.
        note_events,
        # How long the audio is, in seconds.
        payload.source_duration_sec,
        # Which TensorFlow.js backend the browser used (webgl, wasm or cpu).
        payload.tfjs_backend,
    )
    # Keep the audio with the job, like a server transcription does --
    # generate-variants' job_id path needs it for style conditioning.
    # Find the earlier upload on disk, if the browser sent an upload id.
    upload_path = (
        # Only look if there is an upload id. Otherwise there is nothing to find.
        inference._resolve_upload_path(None, payload.upload_id) if payload.upload_id else None
    )
    # Read the audio bytes on a separate thread, if the file exists.
    input_bytes = await run_in_threadpool(upload_path.read_bytes) if upload_path else None
    # Save the finished job on a separate thread.
    job = await run_in_threadpool(
        # "partial" pre-fills the extra arguments, so we can pass one function to the thread.
        partial(
            # The function that stores a completed job.
            create_completed_job,
            # The original file name.
            payload.source_filename,
            # The result we built.
            result,
            # The audio bytes, so variants can use them later.
            input_bytes=input_bytes,
            # The upload id.
            upload_id=payload.upload_id,
        )
    )
    # Write a log line with the job id, the number of notes, the duration and the backend.
    logger.info(
        "Registered browser transcription job %s (n_notes=%d, duration_sec=%.2f, tfjs_backend=%s, "
        "audio_stored=%s)",
        job.id, result["n_notes"], result["source_duration_sec"], payload.tfjs_backend,
        bool(job.storage_key),
    # Whether we stored the audio (True or False).
    )
    # Send the job's status back to the browser.
    return job.to_status_payload()


# This route accepts GET requests at /transcribe/{job_id}. The browser asks it again and again until the job is done.
@router.get("/transcribe/{job_id}")
# Gives back the status of one job.
async def get_transcribe_job(job_id: str) -> dict[str, Any]:
    # Get the job database.
    store = get_job_store()
    # Look up the job on a separate thread.
    job = await run_in_threadpool(store.get_job, job_id)
    # If there's no such job...
    if job is None:
        # ...answer with a 404 "not found" error.
        raise HTTPException(status_code=404, detail="Job not found")

    # Load inference here, only when needed.
    from app import inference  # lazy import, see create_transcribe_job above

    # If the job is too old, its files are gone.
    if is_past_retention(job, inference.DATA_RETENTION_HOURS):
        # Tell the browser the job is "expired" and send no result.
        return {"job_id": job.id, "status": EXPIRED, "progress": job.progress, "result": None, "error": None}

    # Otherwise send the job's normal status.
    return job.to_status_payload()


# This route accepts POST requests at /analyze.
@router.post("/analyze")
# Works out the mood, key, tempo and chords for a part of a finished job.
async def analyze_clip_route(payload: AnalyzeRequest) -> dict[str, Any]:
    """Mood / key / tempo / chords / pitch histogram for a clip of a completed
    transcribe job -- computed from its stored note events, re-runnable against
    any window without re-transcribing. No audio, no Basic Pitch, no
    HEAVY_WORK_LOCK (see docs/PLAN-full-transcription-split.md step 2)."""
    # Load inference here, only when needed.
    from app import inference  # lazy import, see create_transcribe_job above

    # Get the job database.
    store = get_job_store()
    # Look up the job on a separate thread.
    job = await run_in_threadpool(store.get_job, payload.job_id)
    # If there's no such job...
    if job is None:
        # ...answer with a 404 "not found" error.
        raise HTTPException(status_code=404, detail="Job not found")
    # If the job isn't finished, or has no result...
    if job.status != COMPLETED or not job.result:
        # ...answer with a 409 "not ready yet" error.
        raise HTTPException(
            status_code=409, detail="Transcription is not complete for this job yet"
        )

    # Take the notes out of the result.
    note_events = job.result.get("note_events")
    # If the job has no saved notes...
    if not note_events:
        # ...answer with a 409 error that says so.
        raise HTTPException(
            status_code=409,
            detail="This transcription has no stored note data — re-transcribe to analyze a clip.",
        )

    # The start of the part we analyse. Never less than 0.
    start = max(0.0, float(payload.clip_start_sec))
    # The end of the part. It can be empty, which means "until the end".
    end = payload.clip_end_sec
    # If an end was given...
    if end is not None:
        # ...turn it into a number.
        end = float(end)
        # If the end isn't after the start...
        if end <= start:
            # ...answer with a 400 "bad request" error.
            raise HTTPException(
                status_code=400, detail="clip_end_sec must be greater than clip_start_sec"
            )

    # Do the analysis on a separate thread and send back the answer.
    return await run_in_threadpool(inference.analyze_clip, note_events, start, end)
