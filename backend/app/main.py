# Lets us write type hints that refer to classes defined later in the file.
from __future__ import annotations

# For running async code.
import asyncio
# For tools that help us ignore certain errors on purpose.
import contextlib
# For saving and reading JSON.
import json
# For writing log messages.
import logging
# For reading settings from the environment.
import os
# For copying files in chunks.
import shutil
# For reading system details (like where logs go).
import sys
# For running things on separate threads.
import threading
# For timing things.
import time
# For making random unique ids.
import uuid
# A helper to write a "start and stop" block for the app.
from contextlib import asynccontextmanager
# For dates and times.
from datetime import datetime
# Path helps us work with file and folder locations.
from pathlib import Path
# Type hints.
from typing import Any, AsyncIterator, BinaryIO, Optional

# The FastAPI tools: the app, file uploads and errors.
from fastapi import FastAPI, File, HTTPException, UploadFile
# The tool that lets the browser (on another address) call our API.
from fastapi.middleware.cors import CORSMiddleware
# For sending JSON answers.
from fastapi.responses import JSONResponse
# Lets us run slow, blocking work on a separate thread.
from starlette.concurrency import run_in_threadpool

# Our big audio file, with the generation and transcription code.
from app import inference
# The routes for jobs, like transcribing.
from app.jobs import routes as job_routes
# The functions that give us the job queue, database and storage.
from app.jobs.service import get_job_queue, get_job_store, get_object_storage
# The worker loop that runs the jobs.
from app.jobs.worker import run_worker_loop
# The guard against huge request bodies.
from app.request_limits import MaxBodySizeMiddleware, RequestBodyTooLarge
# The shape of a "process" request.
from app.schemas import ProcessRequest

# Every app.* module just does logging.getLogger(__name__) with no handler
# of its own, and nothing here ever called logging.basicConfig/dictConfig --
# uvicorn configures its OWN loggers (uvicorn/uvicorn.access) but its config
# has no "root" entry, so it never touches the root logger either. Net
# result, confirmed directly against both a real local run and the live
# Render log stream: every logger.info() call in this codebase (22 of them
# at the time this was found) was silently dropped -- not delayed, not
# buffered, just never handled anywhere up to Python's logging.lastResort,
# which only fires at WARNING+. This must run before `app` and the FastAPI
# lifespan below are defined, so it's in place before uvicorn's own
# configure_logging() runs later at server start (which doesn't touch the
# root logger either, so this survives it rather than being overwritten).
#
# force=True is required, not optional: basic_pitch's own __init__.py calls
# logging.basicConfig() itself at import time (confirmed by testing, not
# guessed -- that's also why its "X is not installed" lines already print
# in the bare "WARNING:root:..." format), and basicConfig() is a documented
# no-op once the root logger already has a handler. Without force=True,
# this call above would silently do nothing whenever anything that pulls in
# basic_pitch gets imported first, which `from app import inference` above
# already does -- i.e. always, in this file.
# Turn on logging. Show every line with the time, level, name and message, and print to the console.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
    force=True,
)

# A handful of third-party libraries emit their own INFO-level noise that
# would otherwise compete with our own log lines in Render's stream.
# Checked each of numba/librosa/resampy/soundfile/basic_pitch directly
# (static source scan + exercising the real decode/predict warm-up path
# with level=INFO) -- none of them actually emit at INFO in this app's real
# code paths (numba's few INFO call sites are CUDA/tracing/AOT-compile only,
# none of which this CPU-only deploy ever touches; TensorFlow isn't even
# installed). botocore is the one that is: it logs "Found credentials in
# environment variables" at INFO every time a boto3 client is constructed
# (jobs/storage.py's B2/S3 client, built from JOB_STORAGE_* env vars) --
# confirmed firing, and confirmed silenced by this.
# Quiet the cloud library, so it doesn't fill the logs with notes we don't need.
logging.getLogger("botocore").setLevel(logging.WARNING)

# A logger named after this file.
logger = logging.getLogger(__name__)

# Dev/single-service default: run the transcription worker on a background
# thread inside the web process, so `uvicorn app.main:app --reload` alone
# is enough locally. Production must set this to "false" on the WEB
# service and run `python -m app.worker_main` as its own Render Background
# Worker service instead -- otherwise Basic Pitch inference is right back
# to running on a thread the web process spun up as a fire-and-forget
# workaround, which is the exact thing this job architecture replaces. See
# CLAUDE.md.
# Should the worker run inside this web server? Yes by default. "false", "0" or an empty value turns it off.
RUN_WORKER_IN_PROCESS = os.environ.get("RUN_WORKER_IN_PROCESS", "true").strip().lower() not in (
    "false", "0", "",
)
# Best-effort wait for the current job to reach a checkpoint on shutdown;
# the worker loop itself isn't forcibly interruptible mid-job (same
# fundamental limitation as GENERATION_TIMEOUT_SECONDS -- see
# inference.py's _run_generation), so this just bounds how long shutdown
# waits before moving on regardless.
# How long we wait for the worker to stop when the server shuts down (in seconds).
DEFAULT_WORKER_SHUTDOWN_TIMEOUT_SECONDS = 5.0
# How often the in-process worker's watchdog checks that its thread is still
# alive. Only a thread.is_alive() call in the common case, so a short interval
# costs nothing and bounds how long a dead thread can sit there with new jobs
# queueing up behind it.
# How often the watchdog checks that the worker thread is still alive (in seconds).
WORKER_WATCHDOG_INTERVAL_SECONDS = 30.0

# /api/upload used to read the whole request body into memory before any
# size check ran; a large-enough upload could exhaust memory or (now that
# B2 storage is billed) storage cost before any cap applied. Also covers
# the raw-file-upload fallback on /api/transcribe and /api/generate-variants,
# which had the same unbounded-read shape -- see MaxBodySizeMiddleware.
# The biggest upload we accept: 50 MB by default.
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_BYTES", str(50 * 1024 * 1024)))


# The backend folder.
BACKEND_DIR = Path(__file__).resolve().parent.parent
# The folder for all stored data.
DATA_DIR = BACKEND_DIR / "data"
# Where uploaded recordings are saved.
UPLOAD_DIR = DATA_DIR / "recordings"
# Where generated files are saved.
OUTPUT_DIR = DATA_DIR / "generated"
# Where small log files are saved.
LOG_DIR = DATA_DIR / "logs"

# Make sure all those folders exist.
for directory in (DATA_DIR, UPLOAD_DIR, OUTPUT_DIR, LOG_DIR):
    # Create the folder if it's missing.
    directory.mkdir(parents=True, exist_ok=True)


# Starts the worker thread, can restart it, and reports if it's alive.
class InProcessWorker:
    """Owns the in-process transcription worker thread, plus the liveness
    signal /health reports for it.

    run_worker_loop guards every per-job path, but nothing catches a failure
    in the loop itself (a MemoryError on the 512MB tier, or anything the
    store/queue adapters raise outside those guards). It runs as a daemon
    thread, so such a failure is completely silent: the process keeps
    serving, /health keeps saying ok, and every new job queues up behind a
    worker that no longer exists. Hence a supervisor that can restart the
    thread, and a heartbeat (the loop's own tick, via run_worker_loop's
    on_tick) so /health can distinguish "idle" from "not running".
    """

    # Set up the worker manager.
    def __init__(self) -> None:
        # A lock so two threads don't start or stop the worker at the same time.
        self._lock = threading.Lock()
        # The thread that runs the worker. None until we start it.
        self._thread: Optional[threading.Thread] = None
        # A switch we flip to tell the worker to stop.
        self._stop_event = threading.Event()
        # When the worker last said "I'm alive".
        self._last_tick_at: Optional[float] = None
        # How many times the thread had to be restarted.
        self._restarts = 0

    # Starts the worker thread.
    def start(self) -> None:
        # Take the lock.
        with self._lock:
            # Start the thread.
            self._start_locked()

    # Creates and starts the thread (only call this while holding the lock).
    def _start_locked(self) -> None:
        # Make the thread.
        self._thread = threading.Thread(
            # It runs the worker loop.
            target=run_worker_loop,
            # These are the settings we give to the worker loop.
            kwargs=dict(
                # The job database.
                store=get_job_store(),
                # The waiting line.
                queue=get_job_queue(),
                # The file storage.
                storage=get_object_storage(),
                # The stop switch.
                stop_event=self._stop_event,
                # A function the worker calls each round to say "I'm alive".
                on_tick=self._record_tick,
            ),
            # The thread's name, so it's easy to find in the logs.
            name="transcription-worker",
            # "daemon" means it never keeps the program from closing.
            daemon=True,
        )
        # Start it.
        self._thread.start()

    # Remembers the time of the worker's latest "I'm alive".
    def _record_tick(self) -> None:
        # Save the current time.
        self._last_tick_at = time.monotonic()

    # Restarts the thread if it died on its own.
    def ensure_running(self) -> bool:
        """Restart the thread if it died without being asked to stop.
        Returns True when a restart actually happened."""
        # Take the lock.
        with self._lock:
            # If we asked it to stop, don't restart it.
            if self._stop_event.is_set():
                # Nothing was restarted.
                return False
            # If the thread is running fine...
            if self._thread is not None and self._thread.is_alive():
                # ...don't do anything.
                return False
            # Otherwise the thread is dead. Write a warning in the log.
            logger.warning(
                "In-process transcription worker thread is not running; restarting it"
            )
            # Count the restart.
            self._restarts += 1
            # Start a new thread.
            self._start_locked()
            # Tell the caller we restarted it.
            return True

    # Asks the worker to stop, and waits a few seconds for it.
    def stop(self) -> None:
        # Flip the stop switch.
        self._stop_event.set()
        # Take the lock.
        with self._lock:
            # Get the thread.
            thread = self._thread
        # If there is a thread...
        if thread is not None:
            # ...wait up to 5 seconds for it to finish.
            thread.join(timeout=DEFAULT_WORKER_SHUTDOWN_TIMEOUT_SECONDS)

    # Reports the worker's state, for the /health page.
    def status(self) -> dict[str, Any]:
        # Take the lock.
        with self._lock:
            # Is the thread alive?
            alive = self._thread is not None and self._thread.is_alive()
            # When did it last say "I'm alive"?
            last_tick_at = self._last_tick_at
            # How many restarts so far?
            restarts = self._restarts
        # The report:
        return {
            # The worker runs inside this server.
            "mode": "in_process",
            # True if the thread is alive.
            "alive": alive,
            # None until the loop's first tick. Grows while a job is being
            # processed (the loop is inside process_one_job, not ticking), so
            # `alive` is the authority on whether the worker exists -- this
            # only says whether the loop itself has made progress recently.
            # How many seconds since the last "I'm alive". Empty before the first one.
            "last_tick_age_seconds": (
                None if last_tick_at is None else round(time.monotonic() - last_tick_at, 1)
            ),
            # How many restarts so far.
            "restarts": restarts,
        }


# The one worker manager for this server.
_in_process_worker = InProcessWorker()


# Reports the worker's state, whatever the mode.
def _worker_status() -> dict[str, Any]:
    # If the worker runs in another process...
    if not RUN_WORKER_IN_PROCESS:
        # The worker is a separate process (a Render Background Worker in
        # production), so this process has nothing to report on and must not
        # claim it's dead -- see RUN_WORKER_IN_PROCESS above.
        # ...we just say "external". We can't see it from here.
        return {"mode": "external"}
    # Otherwise ask our own worker manager.
    return _in_process_worker.status()


# Reports how long the oldest waiting job has waited, for /health.
def _queue_status() -> dict[str, Any]:
    """Best-effort: /health is what the keep-warm ping and any uptime monitor
    hit, so a store hiccup must not turn "is the web process up" into a 500.
    Reported as reachable=false instead, with the age unknown."""
    # Try to ask the database.
    try:
        # Get the age of the oldest queued job.
        age = get_job_store().oldest_queued_job_age_seconds()
    # If the database is not reachable...
    except Exception:
        # ...write a warning in the log, but don't break the health page...
        logger.warning("Could not read the job queue for /health", exc_info=True)
        # ...and say "not reachable".
        return {"reachable": False, "oldest_queued_job_age_seconds": None}
    # Otherwise report that it works...
    return {
        # It works.
        "reachable": True,
        # The age in seconds, rounded to one decimal. Empty if no job is waiting.
        "oldest_queued_job_age_seconds": None if age is None else round(age, 1),
    }


# Every 30 seconds, checks that the worker thread is alive.
async def _watch_in_process_worker() -> None:
    # Do this forever.
    while True:
        # Wait 30 seconds.
        await asyncio.sleep(WORKER_WATCHDOG_INTERVAL_SECONDS)
        # Restart the worker if it died.
        _in_process_worker.ensure_running()


# Marks the next function as the app's "start and stop" block.
@asynccontextmanager
# Runs when the server starts, and again when it stops.
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # At startup, delete old files first.
    inference.cleanup_stale_files()
    # Then keep deleting old files every so often, in the background.
    cleanup_task = asyncio.create_task(inference.run_periodic_cleanup())

    # Only warm up (load) Basic Pitch in a process that will actually run
    # transcription work. In production with RUN_WORKER_IN_PROCESS=false,
    # the web process never runs the pipeline via the job workflow, so
    # eagerly loading the model here would be pure waste on an instance
    # that's supposed to stay light. (The legacy synchronous
    # /api/transcribe route is a separate, narrower caveat: if that route
    # is actually called, the web process will still lazy-load the model
    # on demand regardless of this flag -- gating the eager warm-up here
    # doesn't change that, only the startup-time cost.)
    # Warm up Basic Pitch in the background, only if this server runs the worker.
    warm_up_task = (
        asyncio.create_task(inference.warm_up_basic_pitch()) if RUN_WORKER_IN_PROCESS else None
    )

    # Download the model weights in the background, so the first user doesn't wait.
    # Model weights, unlike Basic Pitch, are needed by generation -- which
    # always runs in the web process regardless of RUN_WORKER_IN_PROCESS --
    # so this prefetch is unconditional. Moves the (tiny, ~1.4MB) download
    # off the first generation request's critical path; a failed/slow fetch
    # here just means that request pays the same retry it always has.
    # Start that download.
    weights_warm_up_task = asyncio.create_task(inference.warm_up_model_weights())

    # The watchdog task. Empty until we start it.
    worker_watchdog_task: Optional[asyncio.Task] = None
    # If the worker runs inside this server...
    if RUN_WORKER_IN_PROCESS:
        # ...start it...
        _in_process_worker.start()
        # ...and start its watchdog.
        worker_watchdog_task = asyncio.create_task(_watch_in_process_worker())

    # The server now runs. We wait here while it handles requests.
    try:
        # Hand control to the app. Everything after this runs at shutdown.
        yield
    # When the server shuts down, always do the following.
    finally:
        # Stop the cleanup task.
        cleanup_task.cancel()
        # If there's a warm-up task...
        if warm_up_task is not None:
            # ...stop it.
            warm_up_task.cancel()
        # Stop the weights download.
        weights_warm_up_task.cancel()
        # If there's a watchdog...
        if worker_watchdog_task is not None:
            # ...stop it.
            worker_watchdog_task.cancel()
        # Wait for the cleanup task to end. Ignore the "cancelled" error, because that's what we expect.
        with contextlib.suppress(asyncio.CancelledError):
            # Wait for the task to finish.
            await cleanup_task
        # Ignore the "cancelled" error.
        if warm_up_task is not None:
            # If there was a warm-up task...
            with contextlib.suppress(asyncio.CancelledError):
                # ...wait for it, and ignore the "cancelled" error.
                await warm_up_task
        # Wait for the weights download to end, and ignore the "cancelled" error.
        with contextlib.suppress(asyncio.CancelledError):
            await weights_warm_up_task
        # If there's a watchdog...
        if worker_watchdog_task is not None:
            # ...wait for it, and ignore the "cancelled" error.
            with contextlib.suppress(asyncio.CancelledError):
                await worker_watchdog_task
        # If the worker runs here...
        if RUN_WORKER_IN_PROCESS:
            # ...tell it to stop.
            _in_process_worker.stop()


# Create the app. The title and version show up in the automatic docs.
app = FastAPI(
    title="Musical VAE Playground",
    description="AI-powered audio processing for musicians",
    version="1.0.0",
    # Tell the app to use our start and stop block.
    lifespan=lifespan,
)

# The web addresses allowed to call this API. The default is the local dev site.
CORS_ALLOWED_ORIGINS = [
    # Take each address from the setting...
    origin.strip()
    # The setting is a list separated by commas. The default is http://localhost:3000.
    for origin in os.environ.get("CORS_ALLOWED_ORIGINS", "http://localhost:3000").split(",")
    # Skip the empty ones.
    if origin.strip()
]


# Catches any unexpected error and turns it into a clean "500" answer, so users never see raw errors.
class UnhandledErrorMiddleware:
    """Turns any unhandled exception into a sanitized JSON 500.

    Not an @app.exception_handler(Exception): Starlette routes that handler
    through ServerErrorMiddleware, which always sits outside every user
    middleware -- so its 500 skipped CORSMiddleware and went out with no
    Access-Control-Allow-Origin. The browser (which uploads straight to this
    backend, cross-origin) then hid it behind an opaque "Failed to fetch",
    and the frontend could only say "Couldn't reach the server". Added before
    CORSMiddleware so CORS wraps it, same reasoning as the 413 above.
    """

    # Set up the middleware.
    def __init__(self, app: Any):
        # Remember the app it wraps.
        self.app = app

    # Runs for every request.
    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        # If it isn't a normal web request...
        if scope["type"] != "http":
            # ...just pass it on.
            await self.app(scope, receive, send)
            # Stop here.
            return

        # Did the answer already start?
        response_started = False

        # A wrapper around "send" that notes when the answer begins.
        async def tracking_send(message: Any) -> None:
            # We will change the variable from inside this function.
            nonlocal response_started
            # If this is the start of the answer...
            if message["type"] == "http.response.start":
                # ...remember that.
                response_started = True
            # Pass the message on.
            await send(message)

        # Try to handle the request.
        try:
            # Run the app, using our noting wrapper.
            await self.app(scope, receive, tracking_send)
        # If something unexpected goes wrong...
        except Exception:
            # ...write the full error in the log, with the method and path.
            logger.exception("Unhandled error on %s %s", scope.get("method"), scope.get("path"))
            # If part of the answer is already sent...
            if response_started:
                # ...we can't fix it, so pass the error on.
                raise
            # Otherwise make a clean JSON answer.
            response = JSONResponse(
                # The 500 status code means "server error".
                status_code=500,
                # A friendly message with no technical details.
                content={"detail": "An unexpected error occurred. Please try again."},
            )
            # Send that answer.
            await response(scope, receive, send)


# Starlette's add_middleware inserts each new middleware ahead of the previous
# ones, so the last one added is outermost. The body-size cap is added first
# and CORS last: the cap's 413 for an oversized upload is sent directly from
# the middleware, and if CORS sat inside it that response would carry no
# Access-Control-Allow-Origin header -- the browser would hide it behind an
# opaque "Failed to fetch" instead of showing the real "too large" message.
# The cap on body size is added first, so it ends up inside the others.
app.add_middleware(MaxBodySizeMiddleware, max_bytes=MAX_UPLOAD_BYTES)

# Then the catch-all for errors.
app.add_middleware(UnhandledErrorMiddleware)

# The CORS tool is added last, so it wraps everything and puts its headers on every answer.
app.add_middleware(
    # The CORS tool.
    CORSMiddleware,
    # Only these web addresses may call the API.
    allow_origins=CORS_ALLOWED_ORIGINS,
    # Allow all request types (GET, POST and so on).
    allow_methods=["*"],
    # Allow all headers.
    allow_headers=["*"],
)


# When a request body is too big, this function makes the answer.
@app.exception_handler(RequestBodyTooLarge)
# The function that makes the answer.
async def handle_request_body_too_large(request: Any, exc: RequestBodyTooLarge) -> JSONResponse:
    # Send JSON...
    return JSONResponse(
        # ...with the 413 "payload too large" status.
        status_code=413,
        # The message, showing the limit in megabytes.
        content={"detail": f"Request body exceeds the {exc.max_bytes // (1024 * 1024)}MB upload limit"},
    )


# No public static mount: data/recordings, data/generated, and data/logs all
# hold user-uploaded/generated content and were previously exposed under
# /static with no auth or sanitization, despite nothing in the app ever
# using that route. Generated files are served through the sanitized
# /api/download/{filename} endpoint instead.
#
# All routes are canonicalized under /api/*, served by inference.router
# below (chords, download, generate, generate-variants, generate-progression)
# and job_routes.router (the async transcription endpoints: POST /transcribe,
# GET /transcribe/{job_id} -- inference.router used to also serve a
# synchronous POST /transcribe; that route is retired, so job_routes.router
# is now the sole owner of that path). /api/upload, /model-info, /process/,
# and /health are the only routes registered directly on `app`.
# Plug in all the routes from the big audio file, under /api.
app.include_router(inference.router, prefix="/api")
# Plug in the job routes (transcribe, analyze and so on), under /api.
app.include_router(job_routes.router, prefix="/api")


# Saves a small log file for an event.
def log_event(event_id: str, data: dict[str, Any]) -> None:
    # Try to write it.
    try:
        # The file is named after the event id.
        path = LOG_DIR / f"{event_id}.json"
        # Write the data as nicely formatted JSON.
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    # If that fails, we don't want the request to fail...
    except Exception as exc:  # pragma: no cover
        # ...so we just print a message.
        print(f"Failed to log event {event_id}: {exc}")


# The health page: a quick way to see that the server is alive.
@app.get("/health")
# Answers GET /health.
def health() -> dict[str, Any]:
    # Say "ok" and add details:
    return {
        "status": "ok",
        # Details about the runtime (like memory).
        "runtime": inference.get_runtime_status(),
        # The state of the worker.
        "worker": _worker_status(),
        # The state of the job queue.
        "queue": _queue_status(),
    }


# How much of an upload we copy at a time: 1 MB.
UPLOAD_COPY_CHUNK_BYTES = 1024 * 1024


# Copies an upload to disk one piece at a time, so it never sits whole in memory.
def _stream_upload_to_disk(source: BinaryIO, dest_path: Path) -> int:
    # Open the destination file for writing.
    """Copy an upload to dest_path one chunk at a time; returns bytes written."""
    # Copy in chunks of 1 MB.
    with dest_path.open("wb") as dest:
        # Give back how many bytes were written.
        shutil.copyfileobj(source, dest, UPLOAD_COPY_CHUNK_BYTES)
        # Give back how many bytes were written.
        return dest.tell()


# Receives an uploaded audio file and saves it.
@app.post("/api/upload")
# The uploaded file.
async def upload_audio(
    file: UploadFile = File(...),
    # An optional sample rate.
    sample_rate: Optional[int] = None,
) -> JSONResponse:
    # If the file has no name, or it doesn't end in a supported audio type...
    if not file.filename or not file.filename.lower().endswith((".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm")):
        # ...answer with a 400 "bad request" error.
        raise HTTPException(
            status_code=400, detail="Supported formats: wav, mp3, flac, ogg, m4a, webm")

    # Make a random unique id for this upload.
    unique_id = uuid.uuid4().hex
    # Take the extension from the file name, or use ".wav".
    suffix = Path(file.filename).suffix.lower() or ".wav"
    # The new file name: "upload_" and the id.
    filename = f"upload_{unique_id}{suffix}"
    # The full path where we save it.
    file_path = UPLOAD_DIR / filename

    # Stream the (already spooled) body to disk in chunks rather than
    # `await file.read()`: uploads aren't serialized by HEAVY_WORK_LOCK, so a
    # 50MB body materialized in RAM during a transcription, or on a container
    # left at the post-generation floor, could OOM-kill the 512MB instance
    # mid-request. Anything rejected below is deleted before raising.
    # Try to save and check the file. If anything fails, we delete the file.
    try:
        # Copy the upload to disk on a separate thread.
        written = await run_in_threadpool(_stream_upload_to_disk, file.file, file_path)
        # If nothing was written...
        if not written:
            # ...answer with a 400 error "Empty upload".
            raise HTTPException(status_code=400, detail="Empty upload")

        # Best-effort duration cap before a job exists. The header probe only
        # reads wav/flac/ogg; mp3/m4a/webm return None and are hard-capped
        # later in the chunked transcribe path (MAX_UPLOAD_DURATION_SEC).
        # Read the audio's length from its header, if possible.
        probed = inference._probe_source_duration_sec(file_path)
        # If we know the length and it's over the limit...
        if probed is not None and probed > inference.MAX_UPLOAD_DURATION_SEC:
            # ...answer with a 400 error that says the audio is too long.
            raise HTTPException(
                status_code=400,
                detail=f"Audio is too long (max {inference.MAX_UPLOAD_DURATION_SEC / 60:.0f} minutes)",
            )
    # If anything went wrong (even a shutdown)...
    except BaseException:
        # ...delete the file we saved...
        file_path.unlink(missing_ok=True)
        # ...and pass the error on.
        raise

    # Save a small log file about this upload.
    log_event(unique_id, {
        # The upload's id.
        "id": unique_id,
        # What happened.
        "event": "upload",
        # The file name.
        "filename": filename,
        # The sample rate: the given one, or the model's default.
        "sample_rate": sample_rate or inference.get_model_info()["audio_config"]["sample_rate"],
        # The time of the upload.
        "timestamp": datetime.now().isoformat(),
    })

    # Answer 201 ("created") with the id and the file name.
    return JSONResponse(status_code=201, content={"id": unique_id, "filename": filename})


# Answers GET /model-info.
@app.get("/model-info")
# Gives information about the model.
def get_model_info() -> dict[str, Any]:
    # Ask the audio code for it and send it back.
    return inference.get_model_info()


# Answers POST /process/.
@app.post("/process/")
# Starts processing an uploaded file.
async def process_audio(payload: ProcessRequest) -> dict[str, Any]:
    # Hand the work to the audio code and send back its answer.
    return await inference.handle_generate_request(
        # The upload's id.
        upload_id=payload.id,
        # How creative the result should be.
        creativity=payload.creativity,
    )
