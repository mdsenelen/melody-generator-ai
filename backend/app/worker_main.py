"""Standalone transcription worker process.

Production entrypoint -- run this as its own Render Background Worker
service (NOT inside the web service), so Basic Pitch inference never runs
on a thread the web process spun up as a fire-and-forget workaround. See
CLAUDE.md's "Async Transcription Job Workflow" section for the full picture.

    python -m app.worker_main

Locally, you don't need to run this separately: main.py's lifespan starts
an equivalent worker on a background thread inside the dev server unless
RUN_WORKER_IN_PROCESS=false, so `uvicorn app.main:app --reload` alone is
enough for local development.
"""
# Lets us write type hints that refer to classes defined later in the file.
from __future__ import annotations

# For writing log messages.
import logging
# For reacting to "please stop" signals from the operating system.
import signal
# For running things on separate threads.
import threading
# The type of a "frame" that the signal handler receives.
from types import FrameType
# Type hint for "maybe empty".
from typing import Optional

# The functions that give us the job queue, database and storage.
from app.jobs.service import get_job_queue, get_job_store, get_object_storage
# The worker loop that runs the jobs.
from app.jobs.worker import run_worker_loop

# Set up logging, with the time, level, name and message on every line.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
# A logger named after this file.
logger = logging.getLogger(__name__)


# Starts the worker and keeps it running until we are told to stop.
def main() -> None:
    # A switch we flip to tell the worker to stop.
    stop_event = threading.Event()

    # Called when the system asks us to stop.
    def _handle_signal(signum: int, _frame: Optional[FrameType]) -> None:
        # Write a log line saying which signal we got.
        logger.info("Worker received signal %s, shutting down", signal.Signals(signum).name)
        # Flip the switch, so the worker stops after its current round.
        stop_event.set()

    # Run our handler when the system says "terminate".
    signal.signal(signal.SIGTERM, _handle_signal)
    # Run our handler when someone presses Ctrl+C.
    signal.signal(signal.SIGINT, _handle_signal)

    # Write a log line saying we start.
    logger.info("Transcription worker starting")
    # Run the worker loop until the stop switch is flipped.
    run_worker_loop(
        # The job database.
        store=get_job_store(),
        # The waiting line.
        queue=get_job_queue(),
        # The file storage.
        storage=get_object_storage(),
        # The stop switch.
        stop_event=stop_event,
    )
    # Write a log line saying we stopped.
    logger.info("Transcription worker stopped")


# Only run main() when this file is started directly.
if __name__ == "__main__":
    # Start the worker.
    main()
