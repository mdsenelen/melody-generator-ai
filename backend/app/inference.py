# This is the main brain of the backend: it reads audio, finds the notes, analyses them and generates new melodies.
from __future__ import annotations

# Standard library imports (files, time, threads, base64, ...).
import asyncio
import base64
import io
import json
import logging
import math
import os
import random
import subprocess
import tempfile
import threading
import time
import traceback
import uuid
import shutil
# Path helps us work with file and folder names.
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

# These imports are only for type hints, so we don't load the heavy model code just for that.
if TYPE_CHECKING:  # annotations only -- these pull in torch, deferred at runtime
    from .model.colab_parity import MelodyCVAE

# Third-party libraries: librosa and numpy for audio maths, soundfile to read and write audio files.
import librosa
import numpy as np
import soundfile as sf
# FastAPI pieces to build web routes, read uploads and send answers.
from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response

# The per-IP rate limiter (stops one visitor from sending too many heavy requests).
from app.rate_limit import rate_limiter

# torch (the deep learning library) is heavy: importing it costs a lot of memory. The server has only 512 MB.
# torch costs ~150-250 MB RSS to import and is only needed by the generation
# paths (CVAE / IDDM-PPO), never by module import or the transcription path.
# On the 512 MiB deploy that gap is the difference between fitting and getting
# So we use a small stand-in object that imports torch only the first time somebody really uses it.
# OOM-killed. This proxy defers `import torch` to the first attribute access;
# see docs/PROGRESS.md and the OOM investigation. The torch-free token/MIDI
# helpers and mood heuristic come from `.model.tokens` directly.
# A tiny "lazy module": it remembers the name and imports the real module only when you ask for something from it.
class _LazyModule:
    def __init__(self, name: str) -> None:
        self._lazy_name = name
        self._lazy_mod: Any = None

    # Called when someone asks for something like torch.zeros. Here we do the real import (once).
    def __getattr__(self, attr: str) -> Any:
        if self._lazy_mod is None:
            import importlib

            self._lazy_mod = importlib.import_module(self._lazy_name)
        return getattr(self._lazy_mod, attr)


# From now on, `torch` in this file is this lazy stand-in.
torch = _LazyModule("torch")

# The model classes also live in a file that imports torch, so they are loaded lazily too.
# The CVAE / IDDM-PPO model classes and build_mood_onehot live in
# colab_parity, which imports torch. They're resolved on demand (generation
# paths only) instead of at module load. _lazy_model also lets tests keep
# monkeypatching `inference.<Name>`; __getattr__ keeps `getattr(inference,
# <Name>)` (and `from app.inference import <Name>`) working for the same.
# The model class names that can be loaded on demand.
_LAZY_COLAB_NAMES = frozenset(
    {
        "ActorCritic",
        "MINENetwork",
        "MelStateEncoder",
        "MelodyCVAE",
        "TransitionDiscriminator",
        "build_mood_onehot",
    }
)


# Get a model class by name. If a test has replaced it in this file, use that one.
def _lazy_model(name: str) -> Any:
    patched = globals().get(name)
    if patched is not None:
        return patched
    # Otherwise import it now and return it.
    from .model import colab_parity

    return getattr(colab_parity, name)


# Python calls this when someone asks for a name that does not exist in this file; we look it up lazily in the model file.
def __getattr__(name: str) -> Any:  # PEP 562
    if name in _LAZY_COLAB_NAMES:
        from .model import colab_parity

        return getattr(colab_parity, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Helper functions for tokens (the numbers that stand for notes) and for guessing the mood. They don't need torch.
from .model.tokens import (
    MOOD_LABELS,
    heuristic_mood_from_metrics,
    midi_to_tokens,
    tokens_to_bar_idx,
    tokens_to_chord_idx,
    tokens_to_midi,
)
# List of all chord names we know.
from .chord_utils import get_all_chord_labels
# The request shapes (what the frontend sends us).
from .schemas import GenerateProgressionRequest, GenerateRequest

# pretty_midi is optional: if it's not installed, we just set it to None.
try:  # pragma: no cover - optional dependency
    import pretty_midi
except Exception:  # pragma: no cover - optional dependency
    pretty_midi = None

# Basic Pitch (the note-detection model) is optional too. If missing we set everything to None and use a fallback.
try:  # pragma: no cover - optional dependency
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import Model as BasicPitchModel
    from basic_pitch.inference import predict as basic_pitch_predict
except Exception:  # pragma: no cover - optional dependency
    ICASSP_2022_MODEL_PATH = None
    BasicPitchModel = None
    basic_pitch_predict = None


# The router groups the routes of this file.
router = APIRouter()
# The logger writes messages to the server logs.
logger = logging.getLogger(__name__)

# Work out where the important folders are, relative to this file.
APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent
DATA_DIR = BACKEND_DIR / "data"
# Folders for uploaded recordings, generated files and logs.
UPLOAD_DIR = DATA_DIR / "recordings"
OUTPUT_DIR = DATA_DIR / "generated"
LOG_DIR = DATA_DIR / "logs"
# Where the trained model weights should be.
WEIGHTS_DIR = APP_DIR / "model" / "weights"

# Make sure all these folders exist.
for directory in (DATA_DIR, UPLOAD_DIR, OUTPUT_DIR, LOG_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Paths of the individual weight files.
AUDIO_CONFIG_PATH = WEIGHTS_DIR / "audio_params.json"
CVAE_WEIGHTS_PATH = WEIGHTS_DIR / "cvae_weights.pth"
IDDM_WEIGHTS_PATH = WEIGHTS_DIR / "iddm_ppo_weights.pth"
# The joint checkpoint (the one we actually use for generation).
JOINT_WEIGHTS_PATH = WEIGHTS_DIR / "joint_e2e_weights.pth"

# The weights file is not in git (too big to commit). It is downloaded the first time it's needed from this URL.
# The trained joint checkpoint (~1.4 MB) is NOT in git -- it's fetched on first
# use from MODEL_WEIGHTS_URL (a GitHub release asset in prod). Unset -> the
# generation routes 503 as before. Downloaded once per container to the
# ephemeral disk; re-fetched after a redeploy/restart.
# The download URL comes from an environment variable. If it is empty, generation routes answer 503.
MODEL_WEIGHTS_URL = os.environ.get("MODEL_WEIGHTS_URL", "").strip()
# How many seconds we wait for that download (default 30).
MODEL_WEIGHTS_DOWNLOAD_TIMEOUT_SEC = float(
    os.environ.get("MODEL_WEIGHTS_DOWNLOAD_TIMEOUT_SEC", "30")
)
# Which device runs the model. It is "cpu" unless someone sets MELODY_DEVICE.
def _resolve_device() -> str:
    """Torch device string. Every supported deployment runs the pinned CPU
    torch wheel, so this is "cpu" unless MELODY_DEVICE says otherwise. Kept a
    plain string (torch accepts one anywhere a device is expected) so neither
    device resolution nor the status payload ever forces the torch import.
    """
    # A plain text value is enough, so this never has to import torch.
    return os.environ.get("MELODY_DEVICE", "cpu")


# The same device name, used in the status messages.
def _device_label() -> str:
    return _resolve_device()


# Audio file types we accept.
SUPPORTED_AUDIO_EXTENSIONS = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm")
# Generation requests must finish within this many seconds (default 60).
GENERATION_TIMEOUT_SECONDS = float(os.environ.get("GENERATION_TIMEOUT_SECONDS", "60"))
# Notes about the next limit (read them if you are curious why it exists).
# Historically this was kept close to GENERATION_TIMEOUT_SECONDS (first 60s,
# then 30s) because transcription ran synchronously inside the HTTP request
# that GENERATION_TIMEOUT_SECONDS bounds -- Basic Pitch runs roughly at
# realtime speed on Render's free-tier CPU, so an uncapped clip reliably blew
# through both that timeout and Render's own ~100s gateway timeout.
#
# Transcription now runs on the async job worker (see app/jobs/), which
# isn't bound by GENERATION_TIMEOUT_SECONDS or any HTTP request lifetime at
# all -- GENERATION_TIMEOUT_SECONDS still applies to the *other* synchronous
# routes (e.g. /generate-variants), just not this one anymore. This cap is
# no longer a timeout workaround; it exists purely to bound worst-case
# per-job memory (decode is bounded to this many seconds via the header-probe
# path in _read_audio_bytes below) and worst-case worker occupancy. Cut from
# 240s to 60s as part of the OOM investigation (docs/PROGRESS.md): on the
# 512MiB deploy, most of a transcription's memory turned out to be a fixed,
# one-time librosa/numba/tflite load cost rather than audio-length-
# proportional -- so this mainly bounds the worst case (a long real upload)
# rather than the everyday one, but every MB of margin matters at this
# ceiling, and a portfolio demo clip has no real reason to need more than a
# minute. The async chunked worker path (jobs/worker.py) isn't bounded by
# this value at all -- it has its own, continuously-renewed lease
# (DEFAULT_LEASE_SECONDS + a background heartbeat thread) that no longer
# needs margin above any single duration constant to avoid mistaking a
# legitimately slow job for a dead one.
# The longest piece of audio we analyse in one go (default 60 seconds). This keeps memory use low.
MAX_ANALYSIS_DURATION_SEC = float(os.environ.get("MAX_ANALYSIS_DURATION_SEC", "60"))
# The longest upload we accept at all.
# Hard ceiling on the uploaded audio the chunked transcription path will
# process. Full /api/upload-time enforcement lands in step 2 of
# docs/PLAN-full-transcription-split.md; for now the chunked path rejects
# anything longer so a pathological upload can't run for an hour.
# Default 600 seconds = 10 minutes.
MAX_UPLOAD_DURATION_SEC = float(os.environ.get("MAX_UPLOAD_DURATION_SEC", "600"))
# Long audio is cut into pieces for transcription:
# Chunked full-audio transcription (docs/PLAN-full-transcription-split.md).
# each piece is 30 seconds long...
TRANSCRIBE_CHUNK_SEC = float(os.environ.get("TRANSCRIBE_CHUNK_SEC", "30"))
# ...and neighbouring pieces overlap by 4 seconds, so notes at the borders aren't cut in half.
TRANSCRIBE_OVERLAP_SEC = float(os.environ.get("TRANSCRIBE_OVERLAP_SEC", "4"))
# Uploaded and generated files are kept for 24 hours.
DATA_RETENTION_HOURS = float(os.environ.get("DATA_RETENTION_HOURS", "24"))
# The cleanup job runs once an hour.
DATA_CLEANUP_INTERVAL_SECONDS = float(os.environ.get("DATA_CLEANUP_INTERVAL_SECONDS", "3600"))
# Generate-variants also runs Basic Pitch, so it uses the same rate limit as transcription.
# /generate-variants also runs Basic Pitch internally (see
# _run_basic_pitch_predict below), so its cost profile matches /transcribe,
# not lighter -- same default limit.
# At most 5 requests per window (default).
GENERATE_VARIANTS_RATE_LIMIT = int(os.environ.get("GENERATE_VARIANTS_RATE_LIMIT", "5"))
# The window is 300 seconds (5 minutes).
GENERATE_VARIANTS_RATE_WINDOW_SECONDS = float(
    os.environ.get("GENERATE_VARIANTS_RATE_WINDOW_SECONDS", "300"))
# Default temperatures for the four variants. Lower is safer, higher is more surprising.
NOTEBOOK_VARIANT_DEFAULT_TEMPERATURES = [0.7, 0.9, 1.0, 1.3]
# Audio settings that match the training notebook.
NOTEBOOK_VARIANT_AUDIO_DEFAULTS = {
    "sample_rate": 16000,
    "n_fft": 1024,
    "hop_length": 256,
    "mel_bins": 80,
    "T_win": 32,
}

# Fallback audio settings used if the weights folder has no settings file.
DEFAULT_AUDIO_CFG = {
    "audio": {
        "sample_rate": 22050,
        "n_fft": 2048,
        "hop_length": 512,
        "win_length": 1024,
        "n_mels": 128,
        "fmin": 30,
        "fmax": 8000,
        "max_frames": 256,
    }
}

# File that holds the ready-made chord progressions.
_PROGRESSIONS_JSON = Path(__file__).resolve().parent / "data" / "progressions.json"

# A small backup list, used if that file is missing.
_PRESET_PROGRESSIONS_FALLBACK: list[dict[str, Any]] = [
    {"id": "pop-1",   "name": "I-V-vi-IV",  "genre": "Pop",  "source": "fallback", "chords": ["C","G","Am","F"],           "song_title": None, "artist": None, "year": None},
    {"id": "jazz-2",  "name": "ii7-V7-I",   "genre": "Jazz", "source": "fallback", "chords": ["Dm7","G7","Cmaj7","A7"],     "song_title": None, "artist": None, "year": None},
    {"id": "rock-1",  "name": "I-vi-IV-V",  "genre": "Rock", "source": "fallback", "chords": ["Em","C","G","D"],            "song_title": None, "artist": None, "year": None},
    {"id": "pop-4",   "name": "I-vi-ii-V",  "genre": "Pop",  "source": "fallback", "chords": ["Am","F","C","G"],            "song_title": None, "artist": None, "year": None},
]


# Load the list of ready-made progressions.
def _load_preset_progressions() -> list[dict[str, Any]]:
    # If the file exists...
    if _PROGRESSIONS_JSON.exists():
        # ...try to read it as JSON.
        try:
            return json.loads(_PROGRESSIONS_JSON.read_text(encoding="utf-8"))
        # If it is broken, ignore the error and use the backup list.
        except Exception:
            pass
    # No file or a broken file: use the backup list.
    return _PRESET_PROGRESSIONS_FALLBACK


# Load once when the server starts.
PRESET_PROGRESSIONS: list[dict[str, Any]] = _load_preset_progressions()

# The twelve note names in one octave.
PITCH_CLASS_NAMES = ["C", "C#", "D", "D#",
                     "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Maps a note name to a number from 0 to 11 (C = 0, C# = 1 ...). Flat and sharp names of the same note give the same number.
PITCH_CLASS_TO_SEMITONE = {
    "C": 0,
    "B#": 0,
    "C#": 1,
    "Db": 1,
    "D": 2,
    "D#": 3,
    "Eb": 3,
    "E": 4,
    "Fb": 4,
    "E#": 5,
    "F": 5,
    "F#": 6,
    "Gb": 6,
    "G": 7,
    "G#": 8,
    "Ab": 8,
    "A": 9,
    "A#": 10,
    "Bb": 10,
    "B": 11,
    "Cb": 11,
}

# Typical "fingerprints" of a major key and a minor key (Krumhansl profiles). We compare the audio's note usage with them to guess the key.
MAJOR_PROFILE = np.asarray(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.asarray(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# The audio settings, loaded once and then cached here.
_AUDIO_CFG: Optional[dict[str, Any]] = None
# The loaded models (CVAE and IDDM-PPO), cached here after the first load.
_CVAE_IDDM_BUNDLE: Optional[dict[str, Any]] = None
# A lock so two requests don't load the models at the same time.
_CVAE_IDDM_LOAD_LOCK = threading.Lock()
# This lock makes sure only one Basic Pitch run (or load) happens at a time, to avoid running out of memory.
# Serializes every Basic Pitch invocation — both the one-time model load
# (see _get_basic_pitch_model) and every actual inference call. The load
# needs this so the startup warm-up task and a real request never cold-load
# the model concurrently (on Render's free-tier CPU, two simultaneous
# first-loads compete for the same limited cycles and can together take
# long enough to blow through GENERATION_TIMEOUT_SECONDS with no response at
# all). Inference needs it too, separately: Render's instance is memory-
# constrained, and two concurrent Basic Pitch inferences together are enough
# to exceed the instance's memory limit and get the whole service
# force-restarted — this caps Basic Pitch concurrency at 1 to bound peak
# memory, at the cost of one slow transcription queuing up others behind it.
# The lock itself.
_BASIC_PITCH_LOAD_LOCK = threading.Lock()
# The loaded Basic Pitch model, cached here.
_BASIC_PITCH_MODEL: Optional[Any] = None

# The big lock: only ONE heavy job (transcription or generation) may run at a time on this small server.
# Serializes every heavy pipeline process-wide: the transcribe worker
# (run_basic_pitch) and every generation route (via _run_generation) both
# acquire this before doing real work. _BASIC_PITCH_LOAD_LOCK above only
# serializes Basic Pitch against itself -- it does nothing to stop a
# /generate-variants request (which separately loads torch, ~200-250MB) from
# running concurrently with an in-flight transcribe job on this single
# 512MiB instance. Found during the OOM investigation (docs/PROGRESS.md): the
# two pipelines had no shared lock at all. Costs one request queuing behind
# another; on this instance that's a better trade than a second
# OOM-triggered restart.
#
# The Basic Pitch boot warm-up (_warm_up_basic_pitch_sync) deliberately does
# NOT acquire this lock, even though it does real CPU-bound work that can
# contend with a concurrent heavy request (the 2026-09-16 "run 3" 504
# regression, docs/PROGRESS.md). An earlier fix made warm-up take this lock
# -- reverted (2026-10-10): asyncio.wait_for cannot forcibly stop a running
# thread, and neither can anything else in CPython, so a warm-up that ever
# hung (slow disk, OS stall, whatever) would hold this lock forever with no
# way to release it, permanently 429ing every later request until a manual
# restart. See WARMUP_MAX_SECONDS below for the actual fix: a time-bounded,
# self-expiring advisory state that heavy endpoints check instead of a lock
# warm-up holds.
# The lock itself.
HEAVY_WORK_LOCK = threading.Lock()
# Generation routes answer "429 busy" right away if the lock is taken. The worker instead waits up to this many seconds.
# The generation HTTP routes 429 immediately if they can't get the lock (see
# _run_generation). The transcribe worker, being a single thread with jobs
# queued behind it in the store, instead waits this long for an in-flight
# generation to finish before giving up and letting the job be re-queued --
# comfortably above GENERATION_TIMEOUT_SECONDS.
# Default 180 seconds.
WORKER_HEAVY_WORK_WAIT_SEC = float(os.environ.get("WORKER_HEAVY_WORK_WAIT_SEC", "180"))

# Remembers who holds the big lock, only so we can write a helpful log message.
# Tracks who currently holds HEAVY_WORK_LOCK, purely for logging (a bare
# threading.Lock doesn't expose an owner). Written only by the holder itself,
# right after acquiring and right before releasing -- readers (the 429 path)
# just take a snapshot, so a stale/torn read in the narrow race window is
# merely a slightly-off log line, never a correctness issue.
# A small lock that protects that note.
_LOCK_HOLDER_STATE_GUARD = threading.Lock()
# The note itself: a label and the time the lock was taken.
_LOCK_HOLDER: Optional[dict[str, Any]] = None  # {"label": str, "acquired_at": float (monotonic)}


# Write down that someone took the big lock.
def _mark_lock_acquired(label: str) -> None:
    # We change the module-level variable.
    global _LOCK_HOLDER
    # Take the small lock while writing.
    with _LOCK_HOLDER_STATE_GUARD:
        # Save the label and the current time.
        _LOCK_HOLDER = {"label": label, "acquired_at": time.monotonic()}
    # Write a log line so we can see who took the big lock.
    logger.info("HEAVY_WORK_LOCK acquired by %s", label)


# Write down that the big lock was given back.
def _mark_lock_released(label: str) -> None:
    global _LOCK_HOLDER
    # Use the small lock while reading and writing.
    with _LOCK_HOLDER_STATE_GUARD:
        # How long was the big lock held? (None if we don't know.)
        held_for = (
            time.monotonic() - _LOCK_HOLDER["acquired_at"] if _LOCK_HOLDER is not None else None
        )
        # Nobody holds the lock anymore.
        _LOCK_HOLDER = None
    # Log it, with the time if we know it.
    if held_for is not None:
        logger.info("HEAVY_WORK_LOCK released by %s (held %.2fs)", label, held_for)
    else:
        logger.info("HEAVY_WORK_LOCK released by %s", label)


# Gives a readable text "who holds the lock and for how long". Used in the 429 log message.
def _describe_lock_holder() -> str:
    """Human-readable snapshot of who holds HEAVY_WORK_LOCK and for how
    long, for the 429 log line below."""
    # Copy the note while holding the small lock.
    with _LOCK_HOLDER_STATE_GUARD:
        holder = dict(_LOCK_HOLDER) if _LOCK_HOLDER is not None else None
    # If nobody has it (it was just released), say so.
    if holder is None:
        return "unknown (released just as this was logged)"
    # Compute how long it has been held.
    held_for = time.monotonic() - holder["acquired_at"]
    return f"{holder['label']} (held {held_for:.2f}s so far)"


# Try to take the big lock, but don't wait. Returns True if we got it.
def _acquire_heavy_work_lock_nonblocking(label: str) -> bool:
    # acquire(blocking=False) answers right away.
    acquired = HEAVY_WORK_LOCK.acquire(blocking=False)
    # If we got it, write down who has it.
    if acquired:
        _mark_lock_acquired(label)
    return acquired


# Try to take the big lock, and wait up to `timeout` seconds. Used by the transcription worker.
def _acquire_heavy_work_lock_blocking(label: str, timeout: float) -> bool:
    acquired = HEAVY_WORK_LOCK.acquire(timeout=timeout)
    if acquired:
        _mark_lock_acquired(label)
    return acquired


# Give the big lock back (first update the note, then release).
def _release_heavy_work_lock(label: str) -> None:
    _mark_lock_released(label)
    HEAVY_WORK_LOCK.release()


# The warm-up marker: while the server loads Basic Pitch at startup, heavy requests are rejected nicely.
# Advisory, time-bounded replacement for warm-up holding HEAVY_WORK_LOCK (see
# the lock's own comment above for why warm-up must not hold it). Heavy
# endpoints check this instead: a fresh warming marker gets a fast, distinct
# "starting up" rejection; a stale one (older than WARMUP_MAX_SECONDS) is
# ignored and the request proceeds as normal -- so a warm-up that never
# clears this (a hang, a crash before the finally, anything) can only ever
# block traffic for this long, never indefinitely.
#
# Default 240s (was 90s): a real warm-up on Render's free-tier CPU was
# measured at ~147s (docs/PROGRESS.md) -- almost entirely the first-ever
# librosa resample + numba JIT compile, not Basic Pitch's own inference,
# which finishes in ~2s once it actually starts. 90s expired mid-warm-up on
# that measurement, reopening the exact CPU-contention window this marker
# exists to close, for the last ~57s of every single cold start. 240s gives
# real margin above the one real measurement on hand; see
# warm_up_basic_pitch's own overage warning below if that margin ever turns
# out to be wrong again.
#
# The only place this value is set is this code default -- there's no
# render.yaml in this repo (Render is dashboard-configured) and the
# Dockerfile doesn't reference it either. A WARMUP_MAX_SECONDS env var set
# by hand on the Render dashboard overrides this unconditionally; nothing
# here can detect or warn about that, so check the dashboard directly if
# warm-up still looks capped at the old 90s after this deploys.
# How long a warm-up marker is trusted (default 240 s). After that we ignore it, so a stuck warm-up can never block the server forever.
WARMUP_MAX_SECONDS = float(os.environ.get("WARMUP_MAX_SECONDS", "240"))

# A small lock for the marker.
_WARMING_STATE_GUARD = threading.Lock()
# When the warm-up started (None means not warming up).
_WARMING_STARTED_AT: Optional[float] = None  # monotonic seconds; None = not warming


# Warm-up started now.
def _mark_warming_started() -> None:
    global _WARMING_STARTED_AT
    with _WARMING_STATE_GUARD:
        # Save the current time.
        _WARMING_STARTED_AT = time.monotonic()


# Warm-up is finished.
def _mark_warming_finished() -> None:
    global _WARMING_STARTED_AT
    with _WARMING_STATE_GUARD:
        # Clear the marker.
        _WARMING_STARTED_AT = None


# How long the warm-up has been running, or None if not warming up.
def _warming_elapsed_seconds() -> Optional[float]:
    """None if no warm-up is currently marked in progress."""
    with _WARMING_STATE_GUARD:
        started_at = _WARMING_STARTED_AT
    return None if started_at is None else time.monotonic() - started_at


# True only while the warm-up is running and the marker is still fresh. /health uses this.
def _is_warming_up() -> bool:
    """True only while a warm-up marker exists AND is within
    WARMUP_MAX_SECONDS. Powers /health's runtime.warming_up."""
    # Get the running time.
    elapsed = _warming_elapsed_seconds()
    # Warming up means: there is a marker and it isn't older than the limit.
    return elapsed is not None and elapsed < WARMUP_MAX_SECONDS


# Error code names that the frontend can read from the response headers.
WARMING_UP_ERROR_CODE = "warming_up"
BUSY_ERROR_CODE = "server_busy"


# Used by every generation route: reject the request nicely while the server is warming up.
def _reject_if_warming_up() -> None:
    """Used by _run_generation (every generation HTTP route). Raises a
    distinct, retryable error while warm-up is fresh; logs and does nothing
    once the marker is stale, so a stuck warm-up can't block requests past
    WARMUP_MAX_SECONDS."""
    # How long has the warm-up been going?
    elapsed = _warming_elapsed_seconds()
    # Not warming up: nothing to do.
    if elapsed is None:
        return
    # Fresh marker: reject the request.
    if elapsed < WARMUP_MAX_SECONDS:
        # Write a log line.
        logger.info(
            "Rejecting request: boot warm-up in progress (%.1fs elapsed, max %.0fs)",
            elapsed, WARMUP_MAX_SECONDS,
        )
        # 429 means "too many requests, try later". Retry-After tells the browser to wait 60 seconds.
        raise HTTPException(
            status_code=429,
            detail="The server is starting up. Please try again in about a minute.",
            headers={"Retry-After": "60", "X-Error-Code": WARMING_UP_ERROR_CODE},
        )
    # Stale marker: ignore it and go on.
    logger.info(
        "Ignoring stale warm-up marker (%.1fs old, max %.0fs) -- proceeding",
        elapsed, WARMUP_MAX_SECONDS,
    )


# A special error type for "warming up". The worker handles it differently from real failures: it puts the job back in the queue without counting an attempt.
class WarmingUpError(Exception):
    """Raised by run_basic_pitch instead of a generic RuntimeError when the
    boot warm-up marker is still fresh. Lets jobs/worker.py tell this apart
    from a real pipeline failure and requeue it (via
    store.requeue_after_warmup) without burning one of the job's
    max_attempts -- without a dedicated type, the worker's generic
    `except Exception` would eventually exhaust those attempts and
    surface a sanitized "Transcription failed unexpectedly" to the user
    for a condition that was never actually a failure."""


# The same check for the worker (which isn't an HTTP route): returns True if the job should wait.
def _warming_up_still_blocking() -> bool:
    """Same check as _reject_if_warming_up, for the non-HTTP worker path
    (run_basic_pitch) -- the caller raises the dedicated WarmingUpError
    instead of an HTTPException on True."""
    # Not warming up: nothing blocks.
    elapsed = _warming_elapsed_seconds()
    if elapsed is None:
        return False
    # Fresh marker: it blocks.
    if elapsed < WARMUP_MAX_SECONDS:
        logger.info(
            "Rejecting transcription: boot warm-up in progress (%.1fs elapsed, max %.0fs)",
            elapsed, WARMUP_MAX_SECONDS,
        )
        return True
    # Stale marker: ignore it.
    logger.info(
        "Ignoring stale warm-up marker (%.1fs old, max %.0fs) -- proceeding",
        elapsed, WARMUP_MAX_SECONDS,
    )
    return False


# Ask the operating system to take back memory we no longer use. Python normally keeps it, and on a 512 MB server this adds up.
def _release_memory_to_os() -> None:
    """Best-effort: ask glibc to hand freed heap pages back to the OS.

    CPython (and glibc's malloc under it) doesn't do this on its own --
    memory a job's large numpy/scipy/tflite buffers touched stays resident
    as the process's new floor even after gc'd, for the rest of the
    process's life. On the 512MiB deploy that's what turns a job that would
    fit fine on a fresh process into an OOM kill a few jobs later (observed
    directly: idle RSS ratcheted from ~94MB to ~500MB+ over a handful of
    real transcriptions). Not a full guarantee -- glibc can only return
    whole pages with no live objects on them -- but it costs nothing and
    directly targets the ratchet. Safe no-op anywhere malloc_trim isn't
    available (non-glibc, sandboxed, etc.).
    """
    # Best effort: any error is ignored.
    try:
        import ctypes
        import gc

        # First let Python free its unused objects.
        gc.collect()
        # Then ask the C memory library to give free pages back to the OS.
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    # If this isn't available (for example on macOS), just do nothing.
    except Exception:
        pass


# Write the current memory use of the server to the log. Helps us find memory problems.
def _log_memory_rss(label: str, **extra: Any) -> None:
    """Best-effort RSS snapshot for diagnosing the 512MiB tier's memory
    ceiling (see CLAUDE.md's "poisoned floor" section) -- never raises into
    a caller, and is a silent no-op if psutil isn't installed."""
    # Only works if psutil is installed.
    try:
        import psutil

        # RSS = how much memory the process really uses, converted to MB.
        rss_mb = psutil.Process().memory_info().rss / (1024 * 1024)
        # If there are extra details (like the function name), add them to the log line.
        if extra:
            detail = " ".join(f"{k}={v}" for k, v in extra.items())
            logger.info("RSS %s: %.1f MB (%s)", label, rss_mb, detail)
        else:
            logger.info("RSS %s: %.1f MB", label, rss_mb)
    # Never crash because of logging.
    except Exception:
        pass


# Load the audio settings once and keep them (cache).
def _load_audio_cfg() -> dict[str, Any]:
    global _AUDIO_CFG
    # Not loaded yet?
    if _AUDIO_CFG is None:
        # If a settings file exists, read it.
        if AUDIO_CONFIG_PATH.exists():
            with AUDIO_CONFIG_PATH.open("r", encoding="utf-8") as handle:
                _AUDIO_CFG = json.load(handle)
        else:
            # Otherwise use the built-in defaults.
            _AUDIO_CFG = DEFAULT_AUDIO_CFG
    # Return the cached settings.
    return _AUDIO_CFG


# File size in megabytes (0 if the file does not exist).
def _checkpoint_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return round(path.stat().st_size / (1024 * 1024), 2)


# Is the `fluidsynth` program installed? (It turns MIDI into audio.)
def _fluidsynth_available() -> bool:
    try:
        # shutil.which looks for the program in the PATH.
        return shutil.which("fluidsynth") is not None
    except Exception:
        return False


# Builds the "model status" the API returns: which checkpoint files exist and whether they are loaded.
def _variant_model_status() -> dict[str, Any]:
    # The cached models, or an empty dict if nothing is loaded yet.
    bundle = _CVAE_IDDM_BUNDLE or {}
    # Does the joint checkpoint exist?
    joint_exists = JOINT_WEIGHTS_PATH.exists()
    # If yes, both models come from that one file. If not, use the separate files.
    cvae_path = JOINT_WEIGHTS_PATH if joint_exists else CVAE_WEIGHTS_PATH
    iddm_path = JOINT_WEIGHTS_PATH if joint_exists else IDDM_WEIGHTS_PATH
    # The answer for the frontend:
    return {
        # status of the CVAE model...
        "cvae": {
            "path": str(cvae_path),
            "exists": cvae_path.exists(),
            "size_mb": _checkpoint_size_mb(cvae_path),
            "loaded": bool(bundle.get("cvae_loaded", False)),
        },
        # ...and of the IDDM-PPO model.
        "iddm_ppo": {
            "path": str(iddm_path),
            "exists": iddm_path.exists(),
            "size_mb": _checkpoint_size_mb(iddm_path),
            "loaded": bool(bundle.get("iddm_loaded", False)),
        },
        # Which device is used.
        "device": _device_label(),
        # Any error from loading the models.
        "load_error": bundle.get("load_error"),
        # Whether MIDI-to-audio is available.
        "fluidsynth_available": _fluidsynth_available(),
    }


# Answer with 503 "service unavailable" and the given reason.
def _raise_variant_service_unavailable(detail: str) -> None:
    raise HTTPException(status_code=503, detail=detail)


# Runs a heavy function in a separate thread, with a time limit, and only if no other heavy job is running.
async def _run_generation(func, *args, **kwargs) -> Any:
    """Run a blocking generation function off the event loop with a bounded
    wall-clock timeout.

    Note: asyncio.wait_for only bounds how long the caller waits for a
    result — it can't forcibly stop the underlying thread-pool worker, so a
    truly runaway computation keeps running (and holding a worker thread)
    after this raises. What it does guarantee is that a single pathological
    request can no longer hang the client, or a caller awaiting it,
    indefinitely.

    The actual call is serialized against every other heavy pipeline
    (including the transcribe worker) via HEAVY_WORK_LOCK. On the 512MB
    deploy a second heavy pipeline running concurrently OOM-kills the
    instance, so rather than block (and risk piling up threads that all
    OOM when they finally run), a request that can't get the lock
    **immediately** gets a 429 with a clear "try again" message. The lock
    is acquired inside the threadpool-run callable, not here, so this
    never stalls the asyncio event loop. Memory is released to the OS
    afterward — see _release_memory_to_os.

    Checks the boot warm-up's time-bounded marker first (_reject_if_warming_up)
    -- see HEAVY_WORK_LOCK's own comment for why that's a marker and not the
    lock itself. A fresh marker rejects fast, before ever touching the lock
    or the threadpool; a stale one is ignored.
    """
    # First: if the server is still warming up, reject right away.
    _reject_if_warming_up()

    # This inner function runs inside the thread.
    def _locked_call():
        # A name for the logs (the function's name).
        label = getattr(func, "__name__", "generation")
        # Try to take the big lock without waiting.
        if not _acquire_heavy_work_lock_nonblocking(label):
            # Someone else is using it: log who.
            logger.info("429: HEAVY_WORK_LOCK busy -- held by %s", _describe_lock_holder())
            # Answer 429 "busy, try again soon".
            raise HTTPException(
                status_code=429,
                detail=(
                    "The server is busy with another audio task and can only run one "
                    "at a time on this tier. Please try again in a moment."
                ),
                headers={"Retry-After": "30", "X-Error-Code": BUSY_ERROR_CODE},
            )
        # Log memory use before the work.
        _log_memory_rss("before generate", func=label)
        # Do the real work...
        try:
            # ...and return its result.
            return func(*args, **kwargs)
        # Whatever happens, at the end:
        finally:
            # give memory back to the OS,
            _release_memory_to_os()
            # log the memory again,
            _log_memory_rss("after generate + release_memory_to_os", func=label)
            # and release the big lock.
            _release_heavy_work_lock(label)

    # Run the inner function in the thread pool (so the server keeps answering other requests) and wait at most the time limit.
    try:
        return await asyncio.wait_for(
            run_in_threadpool(_locked_call),
            timeout=GENERATION_TIMEOUT_SECONDS,
        )
    # If it takes too long...
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            # Answer 504 "gateway timeout".
            status_code=504,
            detail=f"Generation timed out after {GENERATION_TIMEOUT_SECONDS:.0f}s",
        ) from exc


# Downloads the model weights file if it is not on disk yet.
def _ensure_joint_weights() -> None:
    """Fetch the joint checkpoint to disk if it isn't there yet and a source
    URL is configured. No-op when the file already exists (local dev, or an
    earlier download this container) or when MODEL_WEIGHTS_URL is unset (then
    the caller's exists-check 503s, same as before). Runs under
    _CVAE_IDDM_LOAD_LOCK via _load_cvae_iddm, so it's single-flighted.
    Stdlib only -- no torch, no new dependency.
    """
    # Nothing to do if the file is already there, or if no download URL is configured.
    if JOINT_WEIGHTS_PATH.exists() or not MODEL_WEIGHTS_URL:
        return

    # urllib is part of Python, so no extra library is needed.
    import urllib.request

    # Make sure the weights folder exists.
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    # Download to a temporary ".partial" file first, so a half-finished download is never mistaken for the real file.
    tmp_path = JOINT_WEIGHTS_PATH.with_suffix(".pth.partial")
    # Try the download.
    try:
        # Log where we download from.
        logger.info("Fetching model weights from %s", MODEL_WEIGHTS_URL)
        # Open the URL (with a time limit) and the temporary file...
        with urllib.request.urlopen(
            MODEL_WEIGHTS_URL, timeout=MODEL_WEIGHTS_DOWNLOAD_TIMEOUT_SEC
        ) as response, open(tmp_path, "wb") as out:
            # ...and copy the data over.
            shutil.copyfileobj(response, out)
        # A real weights file is much bigger than 1 KB, so a tiny file means something went wrong.
        if tmp_path.stat().st_size < 1024:
            raise ValueError(f"downloaded weights are implausibly small ({tmp_path.stat().st_size} B)")
        # Rename the temporary file to the real name. This happens in one step, so there is never a half-written file.
        tmp_path.replace(JOINT_WEIGHTS_PATH)  # atomic
        logger.info("Model weights ready at %s (%d bytes)",
                    JOINT_WEIGHTS_PATH, JOINT_WEIGHTS_PATH.stat().st_size)
    # If anything fails, log it and delete the temporary file.
    except Exception:
        # Remove the partial file.
        tmp_path.unlink(missing_ok=True)
        # The file stays missing, so generation will answer a clean 503 later.
        logger.exception("Model weights download failed")
        # Leave the file absent -- the exists-check below turns this into a
        # clean 503 rather than a torch-import-then-crash.


# At server start, download the weights in the background, so the first user doesn't have to wait for it.
async def warm_up_model_weights() -> None:
    """Fetch the joint checkpoint at boot instead of on the first generation
    request -- same rationale as warm_up_basic_pitch below, moving an I/O
    cost off the request path. No-op if MODEL_WEIGHTS_URL is unset or the
    file already exists (_ensure_joint_weights's own guards). Runs
    unconditionally (unlike warm_up_basic_pitch, not gated by
    RUN_WORKER_IN_PROCESS): generation always runs in the web process,
    regardless of where the transcribe worker runs. A failed/slow fetch here
    just means the first real generation request pays the same retry
    _load_cvae_iddm_locked already does -- no regression."""
    # Run the download in a thread so the server stays responsive.
    try:
        await run_in_threadpool(_ensure_joint_weights)
    # If it fails, we only log it. The first generation request will try again.
    except Exception:
        logger.exception("Startup model-weights prefetch failed; a generation request will retry")


# Returns the loaded models. If they are loaded already, it just gives them back.
def _load_cvae_iddm() -> dict[str, Any]:
    # Already loaded (or already failed)?
    if _CVAE_IDDM_BUNDLE is not None:
        # If the earlier load failed, answer 503 with the reason.
        if _CVAE_IDDM_BUNDLE.get("load_error"):
            _raise_variant_service_unavailable(
                str(_CVAE_IDDM_BUNDLE["load_error"]))
        # Otherwise return the loaded models.
        return _CVAE_IDDM_BUNDLE

    # First load: only one request may do it at a time.
    # Cold start: serialize the actual load so concurrent requests (routes now
    # run in a thread pool, see run_in_threadpool call sites) don't each pay
    # for torch.load + model construction at once.
    # Take the loading lock.
    with _CVAE_IDDM_LOAD_LOCK:
        # Another request may have finished the load while we waited for the lock. Check again.
        if _CVAE_IDDM_BUNDLE is not None:
            if _CVAE_IDDM_BUNDLE.get("load_error"):
                _raise_variant_service_unavailable(
                    str(_CVAE_IDDM_BUNDLE["load_error"]))
            return _CVAE_IDDM_BUNDLE
        # Nobody loaded them yet, so we do it now.
        return _load_cvae_iddm_locked()


# The real loading code (called with the lock held).
def _load_cvae_iddm_locked() -> dict[str, Any]:
    # We will save the result in this module-level variable.
    global _CVAE_IDDM_BUNDLE

    # Small helper: remember the failure, then answer 503.
    def _err(detail: str) -> None:
        global _CVAE_IDDM_BUNDLE
        # Save a "not loaded" result with the error text, so we don't try again and again.
        _CVAE_IDDM_BUNDLE = {
            "cfg": {},
            "cvae_loaded": False,
            "iddm_loaded": False,
            "load_error": detail,
            "ready": False,
        }
        # Then answer 503 with the same text.
        _raise_variant_service_unavailable(detail)

    # Try to download the weights file if needed.
    # Best-effort fetch of the joint checkpoint (stdlib download, no torch).
    _ensure_joint_weights()
    # Is there a joint checkpoint file now?
    use_joint = JOINT_WEIGHTS_PATH.exists()

    # Check that the weights exist BEFORE we import torch. If not, answering 503 is quick and doesn't cost memory.
    # Check the weights are on disk BEFORE importing torch. When they aren't,
    # this makes a generation request a ~1ms 503 that never touches torch,
    # rather than paying torch's ~150MB import just to fail. On the 512MB
    # tier that import is the difference between fitting and OOM for a later
    # transcription in the same process.
    # No joint file and no separate files either.
    if not use_joint and not (CVAE_WEIGHTS_PATH.exists() and IDDM_WEIGHTS_PATH.exists()):
        # There is a download URL, so the download probably failed. Answer 503 but don't cache the failure, so the next request retries.
        if MODEL_WEIGHTS_URL:
            # A URL is configured but the file still isn't here -- the fetch
            # in _ensure_joint_weights failed (likely transient). 503 without
            # caching so the next generation request retries the download.
            _raise_variant_service_unavailable(
                "Model weights are still downloading or the fetch failed — try again shortly."
            )
        # No URL and no file: the deployment simply doesn't have the weights.
        _err("Melody generation is unavailable here — the model weights file is missing from this deployment.")

    # Get the model classes now (this is the first time torch is imported).
    # Resolved here rather than imported at module load: these pull in torch
    # (via colab_parity) and only the generation paths reach this function.
    # _lazy_model also honours a test monkeypatch on inference.<name>.
    # The five networks: actor-critic, MINE, mel state encoder, the CVAE and the discriminator.
    ActorCritic = _lazy_model("ActorCritic")
    MINENetwork = _lazy_model("MINENetwork")
    MelStateEncoder = _lazy_model("MelStateEncoder")
    MelodyCVAE = _lazy_model("MelodyCVAE")
    TransitionDiscriminator = _lazy_model("TransitionDiscriminator")

    # Try to load everything. If something fails, we handle it at the bottom.
    try:
        # Case 1: one joint file with all the models inside.
        if use_joint:
            path = JOINT_WEIGHTS_PATH
            # File size in bytes.
            file_size = os.path.getsize(path)
            # Under about 10 KB is not a real checkpoint.
            if file_size <= 10_000:
                _err("Model weights file is corrupted or incomplete")
            # Log what we found.
            logger.info("Found joint checkpoint at %s (%.2f MB)", path, file_size / (1024 * 1024))

            # Load the file (as a dictionary of weights).
            ckpt = torch.load(path, map_location=_resolve_device())
            # Log which parts it contains.
            logger.info("CVAE checkpoint keys: %s", sorted(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt).__name__)
            logger.info("IDDM-PPO checkpoint keys: %s", sorted(ckpt.keys()) if isinstance(ckpt, dict) else type(ckpt).__name__)

            # It must be a dictionary with a "cvae" part.
            if not isinstance(ckpt, dict) or "cvae" not in ckpt:
                _err("Joint checkpoint is missing the 'cvae' state dict")

            # The settings that were saved with the weights (or empty).
            cfg = dict(ckpt.get("cfg") or {})
            # "alpha" is a saved number from training (0.1 by default).
            raw_alpha = ckpt.get("alpha", 0.1)
            # Turn it into a tensor (the number format torch uses).
            alpha = torch.tensor(float(raw_alpha), device=_resolve_device())

            # The weights of each network are stored under their own key.
            cvae_sd = ckpt["cvae"]
            state_enc_sd = ckpt.get("state_enc")
            ac_sd = ckpt.get("actor_critic")
            disc_sd = ckpt.get("discriminator")
            mine_sd = ckpt.get("mine")
            # "strict" means every weight name must match. If not, loading fails loudly.
            strict = True
        # Case 2: two separate files (the older layout).
        else:
            # Check both files exist and are big enough.
            for label, path in [("cvae", CVAE_WEIGHTS_PATH), ("iddm_ppo", IDDM_WEIGHTS_PATH)]:
                if not os.path.exists(path):
                    _err("Required model weights file is missing")
                file_size = os.path.getsize(path)
                if file_size <= 10_000:
                    _err("Model weights file is corrupted or incomplete")
                logger.info("Found %s checkpoint at %s (%.2f MB)", label, path, file_size / (1024 * 1024))

            # Load both files.
            cvae_ckpt = torch.load(CVAE_WEIGHTS_PATH, map_location=_resolve_device())
            iddm_ckpt = torch.load(IDDM_WEIGHTS_PATH, map_location=_resolve_device())
            # Log their keys.
            logger.info("CVAE checkpoint keys: %s", sorted(cvae_ckpt.keys()) if isinstance(cvae_ckpt, dict) else type(cvae_ckpt).__name__)
            logger.info("IDDM-PPO checkpoint keys: %s", sorted(iddm_ckpt.keys()) if isinstance(iddm_ckpt, dict) else type(iddm_ckpt).__name__)

            # Both must be dictionaries.
            if not isinstance(cvae_ckpt, dict):
                _err("CVAE checkpoint has an unexpected format")
            if not isinstance(iddm_ckpt, dict):
                _err("IDDM-PPO checkpoint has an unexpected format")

            # Settings from the CVAE file.
            cfg = dict(cvae_ckpt.get("cfg") or {})
            # Default alpha.
            alpha = torch.tensor(0.1, device=_resolve_device())

            # Older files call the CVAE weights "model", newer ones "cvae". We accept both.
            # Support both old key "model" and new key "cvae"
            cvae_sd = cvae_ckpt.get("cvae") or cvae_ckpt.get("model")
            if cvae_sd is None:
                _err("CVAE checkpoint is missing 'cvae' or 'model' state dict")

            # The other networks' weights come from the second file.
            state_enc_sd = iddm_ckpt.get("enc")
            ac_sd = iddm_ckpt.get("ac")
            disc_sd = iddm_ckpt.get("disc")
            mine_sd = iddm_ckpt.get("mine")
            # strict=True: a wrong or renamed weight name must fail, not silently leave random numbers in that part.
            # strict=True: a mismatched/renamed key must fail loudly here rather
            # than silently loading that submodule with random-initialized
            # weights for the unmatched parameters (see CLAUDE.md's documented
            # 503-on-schema-mismatch behavior).
            strict = True

        # No saved settings? Then we use the notebook's defaults.
        if not cfg:
            logger.warning("cfg not in checkpoint, using notebook defaults")

        # Read the model sizes from the settings, with defaults.
        latent_dim = int(cfg.get("latent_dim", 32))
        enc_dim = int(cfg.get("enc_dim", 96))
        mel_bins = int(cfg.get("mel_bins", NOTEBOOK_VARIANT_AUDIO_DEFAULTS["mel_bins"]))
        t_win = int(cfg.get("T_win", NOTEBOOK_VARIANT_AUDIO_DEFAULTS["T_win"]))
        n_moods = int(cfg.get("n_moods", 3))

        # Build the CVAE, load its weights and switch it to evaluation mode (no training).
        cvae_model = MelodyCVAE(cfg).to(_resolve_device())
        cvae_model.load_state_dict(cvae_sd, strict=strict)
        cvae_model.eval()

        # Same for the state encoder...
        state_encoder = MelStateEncoder(mel_bins=mel_bins, T_win=t_win, enc_dim=enc_dim).to(_resolve_device())
        if state_enc_sd is not None:
            state_encoder.load_state_dict(state_enc_sd, strict=strict)
        state_encoder.eval()

        # ...the discriminator...
        discriminator = TransitionDiscriminator(enc_dim=enc_dim).to(_resolve_device())
        if disc_sd is not None:
            discriminator.load_state_dict(disc_sd, strict=strict)
        discriminator.eval()

        # ...the actor-critic...
        actor_critic = ActorCritic(enc_dim=enc_dim, latent_dim=latent_dim).to(_resolve_device())
        if ac_sd is not None:
            actor_critic.load_state_dict(ac_sd, strict=strict)
        actor_critic.eval()

        # ...and the MINE network.
        mine = MINENetwork(sa_dim=enc_dim + latent_dim, sp_dim=enc_dim).to(_resolve_device())
        if mine_sd is not None:
            mine.load_state_dict(mine_sd, strict=strict)
        mine.eval()

        # Put everything into one dictionary and keep it in the cache.
        _CVAE_IDDM_BUNDLE = {
            "cfg": cfg,
            "cvae_model": cvae_model,
            "state_enc": state_encoder,
            "disc": discriminator,
            "ac": actor_critic,
            "mine": mine,
            "alpha": alpha,
            "cvae_loaded": True,
            "iddm_loaded": True,
            "load_error": None,
            "ready": True,
        }
        # Return the loaded models.
        return _CVAE_IDDM_BUNDLE
    # A 503 we raised ourselves: pass it on.
    except HTTPException:
        raise
    # Any other error: log it, remember the failure and answer 503.
    except Exception as exc:
        detail = "Failed to load model weights"
        logger.exception("Failed to load Colab parity models")
        _CVAE_IDDM_BUNDLE = {
            "cfg": {},
            "cvae_loaded": False,
            "iddm_loaded": False,
            "load_error": detail,
            "ready": False,
        }
        raise HTTPException(status_code=503, detail=detail) from exc


# Information for /health: device, what is available and whether the server is warming up.
def get_runtime_status() -> dict[str, Any]:
    return {
        "device": _device_label(),
        "vae_status": "cvae_iddm",
        "weights_dir": str(WEIGHTS_DIR),
        # Is Basic Pitch installed?
        "basic_pitch_available": basic_pitch_predict is not None,
        # Is pretty_midi installed?
        "pretty_midi_available": pretty_midi is not None,
        "variant_status": _variant_model_status(),
        # True only while the boot warm-up's marker is fresh (within
        # WARMUP_MAX_SECONDS) -- see _is_warming_up. For the frontend to use
        # later; not consumed anywhere yet.
        "warming_up": _is_warming_up(),
    }


# Information about the model for the info endpoint.
def get_model_info() -> dict[str, Any]:
    cfg = _load_audio_cfg()
    return {
        "model": "MelodyCVAE+IDDM-PPO",
        "latent_dim": 16,
        "audio_config": cfg["audio"],
        "device": _device_label(),
        "status": "cvae_iddm",
        "weights_dir": str(WEIGHTS_DIR),
    }


# The list of chords we support.
def get_available_chords() -> list[str]:
    return get_all_chord_labels()


# Short name for the audio settings.
def _audio_cfg() -> dict[str, Any]:
    return _load_audio_cfg()


# Turn audio into a mel spectrogram (a picture of the sound: time on one axis, pitch bands on the other).
def _waveform_to_mel(audio: np.ndarray, cfg: dict[str, Any]) -> np.ndarray:
    # The audio settings.
    audio_cfg = cfg["audio"]
    # librosa computes the mel spectrogram.
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=audio_cfg["sample_rate"],
        n_fft=audio_cfg["n_fft"],
        hop_length=audio_cfg["hop_length"],
        win_length=audio_cfg["win_length"],
        n_mels=audio_cfg["n_mels"],
        fmin=audio_cfg["fmin"],
        fmax=audio_cfg["fmax"],
    )
    # Convert loudness to decibels (a log scale).
    mel_db = librosa.power_to_db(mel, ref=np.max)
    # Keep values between -40 and 0 dB.
    mel_db = np.clip(mel_db, -40, 0)
    # Rescale to 0..1.
    mel_norm = (mel_db + 40) / 40
    # The model expects exactly this many time frames.
    max_frames = int(audio_cfg.get("max_frames", 256))
    # Too short? Pad the end with zeros.
    if mel_norm.shape[1] < max_frames:
        mel_norm = np.pad(
            mel_norm, ((0, 0), (0, max_frames - mel_norm.shape[1])))
    # Too long? Cut the end.
    else:
        mel_norm = mel_norm[:, :max_frames]
    # Use 32-bit floats, as the model expects.
    return mel_norm.astype(np.float32)


# The reverse: turn a mel spectrogram back into a WAV file (as bytes).
def _mel_to_audio_bytes(mel_norm: np.ndarray, cfg: dict[str, Any]) -> bytes:
    audio_cfg = cfg["audio"]
    # Undo the 0..1 scaling to get decibels again.
    mel = np.clip(mel_norm, 0.0, 1.0) * 80.0 - 40.0
    # Decibels to power.
    mel_power = librosa.db_to_power(mel)
    # Rebuild the audio (this is an estimate, so it sounds a bit rough).
    audio = librosa.feature.inverse.mel_to_audio(
        mel_power,
        sr=audio_cfg["sample_rate"],
        n_fft=audio_cfg["n_fft"],
        hop_length=audio_cfg["hop_length"],
        win_length=audio_cfg["win_length"],
        n_iter=32,
    )
    # Encode the audio as a WAV file.
    return _waveform_to_wav_bytes(audio, audio_cfg["sample_rate"])


# Turns audio samples into the bytes of a WAV file.
def _waveform_to_wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    # An in-memory "file".
    out = io.BytesIO()
    # Write the samples into it as WAV.
    sf.write(out, np.asarray(audio, dtype=np.float32),
             sample_rate, format="WAV")
    # Go back to the start and read all bytes.
    out.seek(0)
    return out.read()


# Finds out how long an audio file is by reading only its header, without decoding all the audio (fast and cheap on memory).
def _probe_source_duration_sec(source: bytes | str | Path) -> Optional[float]:
    """Best-effort duration of the raw upload from its header/frame count,
    without decoding any audio samples. Lets _read_audio_bytes below cap the
    actual decode to max_duration_sec while still reporting the true source
    clip length -- decoding a long upload in full before truncating it made
    peak memory scale with upload length instead of the analysis window,
    which is what MAX_ANALYSIS_DURATION_SEC was meant to bound.

    Also takes a file path, so /api/upload can probe the file it streamed to
    disk instead of holding the whole body in memory."""
    # Open the file (from bytes or from a path)...
    try:
        with sf.SoundFile(io.BytesIO(source) if isinstance(source, bytes) else source) as f:
            # ...length in frames divided by the sample rate = seconds.
            return float(len(f)) / float(f.samplerate)
    # If the file can't be read, we simply don't know the length.
    except Exception:
        return None


# Decodes audio bytes into numbers: mono, at the sample rate we need, and cut to a maximum length.
def _read_audio_bytes(
    raw: bytes,
    target_sr: int,
    max_duration_sec: Optional[float] = MAX_ANALYSIS_DURATION_SEC,
) -> tuple[np.ndarray, float, bool]:
    """Decode audio and cap it to max_duration_sec.

    Returns (audio, source_duration_sec, truncated), where source_duration_sec
    is the full source clip's duration before any truncation.
    """
    # No bytes at all: answer 400 "bad request".
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio payload")

    # Find the real length first.
    probed_duration_sec = _probe_source_duration_sec(raw)
    # Only pass a duration cap to librosa when we know the true source
    # duration from the header probe above -- otherwise we'd have no way
    # to tell afterward whether the file was actually longer than the cap.
    # Only cut while decoding if we know the true length, otherwise we couldn't tell later whether the file was cut.
    decode_duration_cap = max_duration_sec if probed_duration_sec is not None else None

    # Wrap the bytes like a file.
    buf = io.BytesIO(raw)
    # Did we cut the audio while decoding?
    decoded_bounded = False
    # First try: let librosa decode it directly.
    try:
        # Load as mono at the target rate, up to the maximum duration.
        audio, _ = librosa.load(buf, sr=target_sr, mono=True, duration=decode_duration_cap)
        # Remember whether the cut happened already.
        decoded_bounded = decode_duration_cap is not None
    # If librosa can't read it (for example a browser WebM recording), use ffmpeg as the backup.
    except Exception:
        # Fallback: convert via ffmpeg (handles WebM/Opus from browser
        # recordings). These are short mic recordings in practice, not the
        # long-upload memory risk above, so this path keeps decoding in
        # full rather than adding an ffprobe-based duration cap too.
        # Names of two temporary files.
        tmp_in = tmp_out = None
        try:
            # Write the bytes into a temporary input file.
            with tempfile.NamedTemporaryFile(delete=False) as f:
                f.write(raw)
                tmp_in = f.name
            # The output file will have this name.
            tmp_out = tmp_in + "_converted.wav"
            try:
                # Run ffmpeg to convert the audio to mono WAV at our sample rate.
                result = subprocess.run(
                    ["ffmpeg", "-y", "-i", tmp_in,
                     "-ar", str(target_sr), "-ac", "1", "-f", "wav", tmp_out],
                    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                )
            # ffmpeg is not installed on this machine.
            except FileNotFoundError as exc:
                # ffmpeg not on PATH (should be in the Docker image -- see the
                # Dockerfile). Degrade to a clean 400 instead of a bare
                # FileNotFoundError surfacing as "failed unexpectedly".
                # Answer 400 with a friendly message.
                raise HTTPException(
                    status_code=400,
                    detail="Could not decode this audio format on the server.",
                ) from exc
            # ffmpeg returned an error code.
            if result.returncode != 0:
                # Answer 400 and include the last line of ffmpeg's message.
                raise HTTPException(
                    status_code=400,
                    detail="Could not decode audio (ffmpeg: " + (
                        result.stderr.decode(errors="replace").strip().splitlines() or ["(no output)"]
                    )[-1] + ")",
                )
            # Read the converted file...
            with open(tmp_out, "rb") as f:
                wav_bytes = f.read()
            # ...and load it with librosa.
            audio, _ = librosa.load(io.BytesIO(wav_bytes), sr=target_sr, mono=True)
        # Always delete the temporary files.
        finally:
            for p in (tmp_in, tmp_out):
                if p:
                    try:
                        Path(p).unlink(missing_ok=True)
                    except Exception:
                        pass
    # If no audio came out, it's not valid.
    if audio.size == 0:
        raise HTTPException(status_code=400, detail="Could not decode audio")

    # The true length of the source: from the header, or from the number of samples.
    source_duration_sec = (
        probed_duration_sec if probed_duration_sec is not None else float(audio.size / target_sr)
    )
    # Was the audio longer than the allowed maximum?
    truncated = max_duration_sec is not None and source_duration_sec > max_duration_sec
    # If it was longer and we didn't cut it yet, cut it now.
    if truncated and not decoded_bounded:
        # Decode wasn't capped above (probe failed, or this went through
        # the ffmpeg fallback) -- fall back to the old post-hoc slice. Copy
        # rather than a bare view so the full-length decode buffer this
        # branch produced can actually be freed instead of staying
        # reachable through the slice's .base for the rest of the request.
        # The maximum number of samples.
        max_samples = int(max_duration_sec * target_sr)
        # Cut and copy (so the long original can be freed from memory).
        if audio.size > max_samples:
            audio = audio[:max_samples].copy()

    # Normalize the volume and return: audio, true length, and whether it was cut.
    return librosa.util.normalize(audio).astype(np.float32), source_duration_sec, truncated


# Check that the file name ends with a type we support.
def _ensure_supported_audio_filename(filename: Optional[str]) -> str:
    # No name or wrong ending: answer 400.
    if not filename or not filename.lower().endswith(SUPPORTED_AUDIO_EXTENSIONS):
        raise HTTPException(
            status_code=400, detail="Supported formats: wav, mp3, flac, ogg, m4a, webm")
    return filename


# Read the uploaded file's bytes.
async def _read_upload_bytes(file: UploadFile) -> bytes:
    # Check the file name first.
    _ensure_supported_audio_filename(file.filename)
    # Read the content.
    raw = await file.read()
    # Empty file: answer 400.
    if not raw:
        raise HTTPException(status_code=400, detail="Empty audio payload")
    return raw


# Read an upload and decode it into audio numbers.
def _read_audio_from_upload(file: UploadFile, target_sr: int) -> np.ndarray:
    _ensure_supported_audio_filename(file.filename)
    raw = file.file.read()
    audio, _source_duration_sec, _truncated = _read_audio_bytes(raw, target_sr)
    return audio


# Delete files that are older than 24 hours (uploads and generated files). Returns how many were removed.
def cleanup_stale_files(max_age_hours: Optional[float] = None) -> int:
    """Delete files under UPLOAD_DIR/OUTPUT_DIR older than max_age_hours.

    Uploaded and generated audio/MIDI files otherwise accumulate on disk
    forever — there was no retention policy at all before this. Returns the
    number of files removed. A non-positive max_age disables cleanup.
    """
    # Use the default retention unless a value is given.
    max_age = DATA_RETENTION_HOURS if max_age_hours is None else max_age_hours
    # Zero or negative means "never delete".
    if max_age <= 0:
        return 0
    # The cutoff time: files older than this are removed.
    cutoff = time.time() - max_age * 3600
    # Counter for removed files.
    removed = 0
    # Look in the uploads folder and the generated folder.
    for directory in (UPLOAD_DIR, OUTPUT_DIR):
        # Go through every entry.
        for path in directory.glob("*"):
            # Skip folders.
            if not path.is_file():
                continue
            # Compare the file's last modification time with the cutoff.
            try:
                if path.stat().st_mtime < cutoff:
                    # Delete the old file.
                    path.unlink(missing_ok=True)
                    removed += 1
            # If one file can't be deleted, log it and continue.
            except OSError:
                logger.warning("Failed to remove stale file %s", path, exc_info=True)
    # Log how many files we removed.
    if removed:
        logger.info("Cleanup removed %d stale file(s) older than %.1fh", removed, max_age)
    return removed


# A loop that runs forever in the background and cleans up old files once an hour.
async def run_periodic_cleanup() -> None:
    """Background loop that periodically clears stale upload/generated
    files. Started from main.py's lifespan; runs until cancelled at
    shutdown. A failed cleanup pass is logged and retried next interval
    rather than crashing the loop."""
    # Loop until the server shuts down.
    while True:
        # Run the cleanup in a thread (it touches the disk).
        try:
            await run_in_threadpool(cleanup_stale_files)
        # If it fails, just log it and try again next time.
        except Exception:
            logger.exception("Periodic cleanup failed")
        # Wait one interval before the next cleanup.
        await asyncio.sleep(DATA_CLEANUP_INTERVAL_SECONDS)


# Runs a tiny fake audio through the whole pipeline once, so the slow first-time work happens at startup and not in the user's first request.
def _warm_up_basic_pitch_sync() -> None:
    """Synthesize a short, real (non-silent) tone at a native rate that
    differs from the target decode rate, then run it through the same
    _read_audio_bytes decode _run_basic_pitch_predict pipeline a real
    request uses. Silence written straight to disk (the previous approach)
    skips both of the first-call JIT costs a real request actually pays:
    librosa/resampy's resample kernels (only compiled when a resample
    actually happens) and Basic Pitch/TFLite's real-content code paths
    (only exercised by non-zero input) -- see docs/PROGRESS.md's
    2026-09-15/16 entry (+66.7 MB and +48.8 MB respectively, measured).

    Does real, non-trivial CPU-bound work but deliberately does NOT hold
    HEAVY_WORK_LOCK (see that lock's own comment for why -- a hang here must
    never be able to wedge the lock forever). warm_up_basic_pitch, its only
    caller, sets/clears the time-bounded WARMUP_MAX_SECONDS marker instead;
    heavy endpoints check that marker, not this function or the lock, to
    avoid CPU-contending with it (the 2026-09-16 "run 3" regression,
    docs/PROGRESS.md).
    """
    # The sample rate we decode to.
    target_sr = NOTEBOOK_VARIANT_AUDIO_DEFAULTS["sample_rate"]
    # A 44.1 kHz source, so resampling really happens (this is the slow part we want to do early).
    native_sr = 44100  # a realistic upload/mic rate, deliberately != target_sr
    # One second of audio.
    duration_sec = 1.0
    # Time values for each sample.
    t = np.linspace(0.0, duration_sec, int(native_sr * duration_sec), endpoint=False)
    # A 440 Hz sine wave (the note A4), at half volume.
    tone = (0.5 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    # Write it as a WAV file in memory.
    raw_buf = io.BytesIO()
    # The same bytes a real upload would have.
    sf.write(raw_buf, tone, native_sr, format="WAV")

    # Decode it with the normal decoder...
    try:
        audio, _source_duration_sec, _truncated = _read_audio_bytes(
            raw_buf.getvalue(), target_sr)

        # ...save it to a temporary file...
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            temp_path = Path(handle.name)
        try:
            # ...write the decoded audio into it...
            sf.write(str(temp_path), audio, target_sr)
            # ...and run Basic Pitch on it, like a real request would.
            _run_basic_pitch_predict(str(temp_path))
        finally:
            # Always remove the temporary file.
            temp_path.unlink(missing_ok=True)
    finally:
        # And give memory back to the OS.
        _release_memory_to_os()


# Starts the warm-up in the background when the server boots.
async def warm_up_basic_pitch() -> None:
    """Load Basic Pitch's model at server startup instead of on the first
    real /transcribe request. Started from main.py's lifespan as a
    fire-and-forget task, so it runs in parallel with the app becoming
    ready to serve traffic. On a cold host, first-load can take long enough
    to blow through GENERATION_TIMEOUT_SECONDS on its own; a failed or slow
    warm-up here just means the first real request pays that cost instead,
    same as before this existed.

    Sets the WARMUP_MAX_SECONDS marker (_mark_warming_started) before doing
    any work and clears it (_mark_warming_finished) in a finally, so it's
    cleared on success, on a caught exception, or (per Python's normal
    finally semantics) if this coroutine itself is cancelled. It is NOT
    cleared if the underlying thread just never returns -- nothing can force
    that; WARMUP_MAX_SECONDS's own deadline is what bounds that case, not
    this finally.
    """
    # If Basic Pitch isn't installed, there is nothing to warm up.
    if basic_pitch_predict is None:
        return
    # Mark "warming up" so heavy requests are rejected nicely for now.
    _mark_warming_started()
    # Remember the start time.
    start = time.monotonic()
    # Log that we start.
    logger.info("Basic Pitch warm-up starting")
    # Log the memory use before.
    _log_memory_rss("boot (before warm-up)")
    try:
        # Run the warm-up in a thread (the server stays responsive).
        await run_in_threadpool(_warm_up_basic_pitch_sync)
        # How long did it take?
        elapsed = time.monotonic() - start
        logger.info("Basic Pitch model warm-up complete (%.2fs)", elapsed)
        _log_memory_rss("after warm-up")
        # If it took longer than the allowed time, log a warning so we know the limit should be raised.
        if elapsed > WARMUP_MAX_SECONDS:
            # Caught here, not just left to the "ignore stale marker" log
            # line elsewhere: that one only fires if a request actually
            # lands during the overrun, so a quiet cold start with no
            # traffic would otherwise hide this completely. This is the
            # thing to watch for if WARMUP_MAX_SECONDS ever needs raising
            # again (see its own definition for the last time this happened).
            logger.warning(
                "Basic Pitch warm-up took %.2fs, exceeding WARMUP_MAX_SECONDS (%.0fs) -- "
                "requests may have contended with it near the end",
                elapsed, WARMUP_MAX_SECONDS,
            )
    # If the warm-up fails, log it. The first real request will load the model instead.
    except Exception:
        logger.exception(
            "Basic Pitch model warm-up failed after %.2fs; first request will load it instead",
            time.monotonic() - start,
        )
    # At the end, always remove the warming marker.
    finally:
        _mark_warming_finished()


# Save bytes into a new file in the output folder with a random name.
def _save_bytes(raw: bytes, prefix: str, extension: str) -> tuple[str, Path]:
    # A name like "prefix_1a2b3c4d.wav".
    filename = f"{prefix}_{uuid.uuid4().hex[:8]}{extension}"
    # The full path.
    path = OUTPUT_DIR / filename
    # Write the bytes.
    path.write_bytes(raw)
    # Return the name and the path.
    return filename, path


# Prepare a WAV for the response: save it and also include it as base64 text.
def _package_audio_bytes(raw: bytes, prefix: str) -> dict[str, Any]:
    # Save the file.
    filename, _ = _save_bytes(raw, prefix, ".wav")
    return {
        # The audio as base64 text (so the browser can play it directly).
        "audio_b64": base64.b64encode(raw).decode("utf-8"),
        # The file name.
        "filename": filename,
        # Where to download it.
        "download_path": f"/api/download/{filename}",
    }


# Finds the audio of a finished transcription job (for the generate-variants route).
def _read_job_audio(
    job: Any, filename: Optional[str], upload_id: Optional[str]
) -> Optional[bytes]:
    """The audio behind a completed transcribe job, for generate-variants'
    job_id path. Tries, in order: the job's stored copy (server
    transcriptions, and browser ones registered with their upload), the
    job's own upload on local disk, then the upload reference the page sent.
    The last two cover browser-registered rows from before the job kept its
    audio (storage_key=""). None when none of them exist any more -- e.g.
    the stored object expired, or a restart wiped the ephemeral upload dir."""
    # Imported here, to avoid a circular import.
    from app.jobs.service import get_object_storage

    # If the job has a stored copy, try it first.
    if job.storage_key:
        try:
            # Read it from the storage (B2 or local disk).
            return get_object_storage().read_bytes(job.storage_key)
        # If that fails, log it and try the other places.
        except Exception:
            logger.warning("Stored audio for job %s is unreadable; trying its upload", job.id)
    # Try the job's own upload and then the upload the page named.
    for candidate in (_resolve_upload_path(None, job.upload_id), _resolve_upload_path(filename, upload_id)):
        # Found a file? Return its bytes.
        if candidate is not None:
            return candidate.read_bytes()
    # Nothing found (it may have expired).
    return None


# Find an uploaded file on disk, by name or by id.
def _resolve_upload_path(filename: Optional[str], upload_id: Optional[str]) -> Optional[Path]:
    # By file name: take only the last part (no folders), to prevent path tricks.
    if filename:
        candidate = (UPLOAD_DIR / Path(filename).name).resolve()
        # It must exist and really be inside the uploads folder.
        if candidate.exists() and candidate.parent == UPLOAD_DIR.resolve():
            return candidate

    # By id: files are named upload_<id>.<extension>.
    if upload_id:
        # Look for a match.
        matches = sorted(UPLOAD_DIR.glob(f"upload_{upload_id}.*"))
        if matches:
            # Return the first one.
            return matches[0]

    # Nothing found.
    return None


# Turn audio into a mel spectrogram tensor for the model (batch and channel dimensions added).
def _encode(audio: np.ndarray, cfg: dict[str, Any]) -> torch.Tensor:
    mel = _waveform_to_mel(audio, cfg)
    return torch.tensor(mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(_resolve_device())


# Turn a latent vector z back into a spectrogram using the CVAE decoder.
def _decode_from_latent(model: MelodyCVAE, z: torch.Tensor) -> np.ndarray:
    # No gradients needed, we only use the model.
    with torch.no_grad():
        # Decode.
        recon = model.decode(z)
    # Move to normal numpy numbers.
    return recon.squeeze().detach().cpu().numpy()


# Guesses the chord name from a "chroma" vector (12 numbers: how strong each note C, C#, D ... is).
def _infer_chord_from_chroma(chroma_vector: np.ndarray) -> str:
    # Chord shapes as templates: which notes belong to a major, minor, 7th, maj7 and m7 chord (1.0 = root, smaller = other notes).
    quality_templates = {
        "": np.array([1.0, 0.0, 0.0, 0.0, 0.85, 0.0, 0.0, 0.75, 0.0, 0.0, 0.0, 0.0]),
        "m": np.array([1.0, 0.0, 0.0, 0.85, 0.0, 0.0, 0.0, 0.75, 0.0, 0.0, 0.0, 0.0]),
        "7": np.array([1.0, 0.0, 0.0, 0.0, 0.85, 0.0, 0.0, 0.7, 0.0, 0.0, 0.6, 0.0]),
        "maj7": np.array([1.0, 0.0, 0.0, 0.0, 0.85, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.6]),
        "m7": np.array([1.0, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.7, 0.0, 0.0, 0.6, 0.0]),
    }
    # Make sure we have float numbers.
    chroma = np.asarray(chroma_vector, dtype=np.float32)
    # No sound at all: just say "C".
    if chroma.sum() <= 0:
        return "C"
    # Scale so the numbers add up to 1.
    chroma /= chroma.sum()

    # We look for the best matching chord.
    best_score = float("-inf")
    best_label = "C"
    # Try every root note (C, C#, D, ...)...
    for root_idx, root in enumerate(PITCH_CLASS_NAMES):
        # ...with every chord type.
        for quality, template in quality_templates.items():
            # Shift the template so it starts on this root.
            rolled = np.roll(template, root_idx)
            # Score = how much the sound matches the chord notes, minus a small penalty for the notes that are not in the chord.
            score = float(np.dot(chroma, rolled) - 0.12 *
                          np.dot(chroma, 1.0 - rolled))
            # The chord name, e.g. "Am" or "G7".
            label = f"{root}{quality}"
            # Keep the best one so far.
            if score > best_score:
                best_score = score
                best_label = label
    # Return the winner.
    return best_label


# Finds the chords of an audio signal.
def _detect_chords_from_audio(audio: np.ndarray, sample_rate: int) -> list[str]:
    # Chroma = how much of each note is in each moment. We try the better method (CQT) first.
    try:
        chroma = librosa.feature.chroma_cqt(y=audio, sr=sample_rate)
    # If it fails, use the simpler one (STFT).
    except Exception:
        chroma = librosa.feature.chroma_stft(y=audio, sr=sample_rate)

    # No frames at all: no chords.
    if chroma.shape[1] == 0:
        return []

    # Cut the audio into at most 8 parts.
    segment_count = min(8, max(1, chroma.shape[1] // 8))
    # Where each part starts and ends.
    boundaries = np.linspace(
        0, chroma.shape[1], num=segment_count + 1, dtype=int)
    # The list of chords we find.
    chords: list[str] = []
    # Go through each part.
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        # Skip empty parts.
        if end <= start:
            continue
        # Average the chroma of this part and find its chord.
        label = _infer_chord_from_chroma(np.mean(chroma[:, start:end], axis=1))
        # Only add it if it is different from the previous chord.
        if not chords or chords[-1] != label:
            chords.append(label)
    # Return the chords in order.
    return chords


# Finds the chords from the notes (no audio needed). This is what the Analyse page uses.
def _chords_from_note_events(
    note_events: list[dict[str, float | int]],
    *,
    window_sec: float = 2.0,
    start: Optional[float] = None,
    end: Optional[float] = None,
) -> list[str]:
    """Chord progression from note events -- no audio. Windows the notes into
    ``window_sec`` bins, builds a duration-weighted 12-bin pitch-class vector
    per window, and names it with the same template match
    ``_detect_chords_from_audio`` uses on a chroma vector. Consecutive repeats
    are collapsed. This is the analysis-path chord source (see
    docs/PLAN-full-transcription-split.md step 2); the chroma version stays for
    the generation route, which already has the decoded audio in hand.
    """
    # No notes: no chords.
    if not note_events:
        return []
    # Where the time range starts: the given start, or the start of the first note.
    span_start = start if start is not None else min(float(n["start"]) for n in note_events)
    # Where it ends: the given end, or the end of the last note.
    span_end = end if end is not None else max(float(n["end"]) for n in note_events)
    # An empty time range: no chords.
    if span_end <= span_start:
        return []

    # The chords we find.
    chords: list[str] = []
    # We move through the time in windows (2 seconds by default).
    t = span_start
    # The window runs from t to t_end.
    while t < span_end:
        # A 12-number vector: how long each note (C ... B) sounds in this window.
        t_end = min(t + window_sec, span_end)
        vec = np.zeros(12, dtype=np.float32)
        # Go through every note.
        for n in note_events:
            # How many seconds of this note fall inside the window?
            overlap = min(float(n["end"]), t_end) - max(float(n["start"]), t)
            if overlap > 0:
                # Add that time to the note's slot (pitch % 12 gives the note name, no matter the octave).
                vec[int(n["pitch"]) % 12] += overlap
        # If the window has any notes...
        if vec.sum() > 0:
            # ...find the chord that fits best...
            label = _infer_chord_from_chroma(vec)
            # ...and add it if it differs from the previous one.
            if not chords or chords[-1] != label:
                chords.append(label)
        # Move to the next window.
        t += window_sec
    return chords


# Keeps only start, end, pitch and velocity (rounded to milliseconds). This is what we store in the job result.
def _trim_note_events(
    note_events: list[dict[str, float | int]],
) -> list[dict[str, float | int]]:
    """Compact form persisted in the transcribe job result so /api/analyze can
    slice it later: just start/end/pitch/velocity, times rounded to ms."""
    # The cleaned list.
    trimmed: list[dict[str, float | int]] = []
    # For every note...
    for n in note_events:
        # ...round the start,
        start = round(float(n["start"]), 3)
        trimmed.append({
            "start": start,
            # ...make sure the end is not before the start,
            "end": max(start, round(float(n["end"]), 3)),
            # ...pitch as an integer,
            "pitch": int(n["pitch"]),
            # ...and velocity (90 if missing).
            "velocity": int(n.get("velocity", 90)),
        })
    return trimmed


# Keep only the notes that overlap a time range [start, end).
def _slice_note_events(
    note_events: list[dict[str, float | int]],
    start: float,
    end: Optional[float],
) -> list[dict[str, float | int]]:
    """Notes that overlap ``[start, end)``. ``end=None`` keeps everything from
    ``start`` onward (the full remaining span) -- shared by ``analyze_clip``
    and ``_transcription_summary_from_note_events`` so both windowing paths
    agree on what "in this clip" means."""
    # No end given: use the end of the last note.
    span_end = end if end is not None else max(
        (float(n["end"]) for n in note_events), default=start)
    # A note is in the clip if it ends after the start and starts before the end.
    return [
        n for n in note_events
        if float(n["end"]) > start and float(n["start"]) < span_end
    ]


# Analyses a part of the melody: tempo, average pitch, key, mood, chords and a histogram of the notes. Only uses the note list, so it's fast and uses almost no memory.
def analyze_clip(
    note_events: list[dict[str, float | int]],
    clip_start_sec: float = 0.0,
    clip_end_sec: Optional[float] = None,
) -> dict[str, Any]:
    """Mood / key / tempo / chords / pitch histogram for the note events that
    fall in ``[clip_start_sec, clip_end_sec)``. Pure arithmetic on the notes --
    no audio decode, no Basic Pitch, no ``HEAVY_WORK_LOCK``. Powers
    POST /api/analyze; the same numbers the transcription path reports today,
    just re-runnable against any sub-window without re-transcribing.
    """
    # The start can't be negative.
    clip_start_sec = max(0.0, float(clip_start_sec))
    # The end: the given one, or the end of the last note.
    span_end = (
        float(clip_end_sec)
        if clip_end_sec is not None
        else max((float(n["end"]) for n in note_events), default=clip_start_sec)
    )
    # Keep only the notes inside the window.
    clip = _slice_note_events(note_events, clip_start_sec, span_end)

    # No notes in this window: return neutral default values.
    if not clip:
        return {
            # 90 BPM...
            "tempo_bpm": 90.0,
            # ...pitch 60 (middle C)...
            "average_pitch": 60.0,
            # ...and a neutral mood.
            "mood_idx": 2,
            "mood_label": MOOD_LABELS[2],
            "key": "Unknown",
            "pitch_histogram": [0.0] * 12,
            "detected_chords": [],
            "n_notes": 0,
            "clip_start_sec": round(clip_start_sec, 3),
            "clip_end_sec": round(span_end, 3),
        }

    # A quick tempo guess.
    rough_tempo = _estimate_tempo(clip)
    # Make a temporary MIDI from the notes, so the tempo can be estimated more exactly.
    clip_midi_bytes = _tokens_to_midi_bytes(clip, bpm=rough_tempo, instrument=0)
    # The final tempo.
    tempo_bpm = round(float(_estimate_tempo(clip, clip_midi_bytes)), 2)
    # Average pitch of all notes.
    avg_pitch = round(float(np.mean([int(n["pitch"]) for n in clip])), 2)
    # How often each of the 12 notes is used.
    pitch_histogram = _pitch_histogram(clip)
    # Guess the key (like "C major") from the histogram.
    key = _key_from_histogram(pitch_histogram)
    # Guess the mood from tempo, pitch and key.
    mood_idx, mood_label = heuristic_mood_from_metrics(tempo_bpm, avg_pitch, key)
    # The chords inside this window.
    detected_chords = _chords_from_note_events(clip, start=clip_start_sec, end=span_end)

    # Return everything the frontend needs.
    return {
        "tempo_bpm": tempo_bpm,
        "average_pitch": avg_pitch,
        "mood_idx": int(mood_idx),
        "mood_label": mood_label,
        "key": key,
        "pitch_histogram": pitch_histogram,
        "detected_chords": detected_chords,
        "n_notes": len(clip),
        "clip_start_sec": round(clip_start_sec, 3),
        "clip_end_sec": round(span_end, 3),
    }


# Turns a chord name (like "Am7") into a list of MIDI note numbers.
def _parse_chord_notes(chord: str) -> list[int]:
    chord = chord.strip()
    # Empty name: use a C major chord (C, E, G).
    if not chord:
        return [60, 64, 67]

    # The first letter is the root note.
    root = chord[0].upper()
    # The rest is the chord type.
    suffix = chord[1:]
    # If it starts with # or b, it belongs to the root note (like "F#" or "Bb").
    if suffix.startswith(("#", "b")):
        root += suffix[0]
        suffix = suffix[1:]

    # Root note as a number 0..11.
    root_semitone = PITCH_CLASS_TO_SEMITONE.get(root, 0)
    # The chord type in lower case.
    quality = suffix.lower()
    # Default: major (root, major third, fifth).
    intervals = [0, 4, 7]
    # Minor.
    if quality in {"m", "min"}:
        intervals = [0, 3, 7]
    # Dominant 7th.
    elif quality == "7":
        intervals = [0, 4, 7, 10]
    # Major 7th.
    elif quality in {"maj7"}:
        intervals = [0, 4, 7, 11]
    # Minor 7th.
    elif quality in {"m7", "min7"}:
        intervals = [0, 3, 7, 10]
    # Diminished.
    elif quality == "dim":
        intervals = [0, 3, 6]
    # Augmented.
    elif quality == "aug":
        intervals = [0, 4, 8]
    # Power chord (no third).
    elif quality == "5":
        intervals = [0, 7]
    # Suspended 2nd.
    elif quality == "sus2":
        intervals = [0, 2, 7]
    # Suspended 4th.
    elif quality == "sus4":
        intervals = [0, 5, 7]
    # 9th chords...
    elif quality == "9":
        intervals = [0, 4, 7, 10, 14]
    elif quality == "maj9":
        intervals = [0, 4, 7, 11, 14]
    elif quality in {"m9", "min9"}:
        intervals = [0, 3, 7, 10, 14]
    elif quality == "add9":
        intervals = [0, 4, 7, 14]

    # Root note in the octave around middle C (60 = C4).
    root_midi = 60 + root_semitone
    # Add a bass note one octave below, then the chord notes.
    notes = [root_midi - 12] + [root_midi + interval for interval in intervals]
    # Sorted from low to high.
    return sorted(notes)


# Builds a list of notes for a chord progression. The temperature changes how the chord is played.
def _note_events_for_progression(
    progression: list[str],
    bpm: float,
    temperature: float = 1.0,
    variant_seed: int = 0,
    chord_beats: float = 4.0,
) -> list[dict[str, float | int]]:
    # A random generator with a fixed seed, so the same input always gives the same result.
    randomizer = random.Random(
        f"{variant_seed}:{temperature}:{','.join(progression)}")
    # Seconds per beat from the tempo.
    seconds_per_beat = 60.0 / max(bpm, 1.0)
    # How long one chord lasts (4 beats by default).
    chord_duration = seconds_per_beat * chord_beats
    # The notes we create.
    note_events: list[dict[str, float | int]] = []

    # Go through each chord.
    for chord_index, chord in enumerate(progression):
        # When this chord starts.
        chord_start = chord_index * chord_duration
        # When it ends (a tiny gap, 96%, so chords don't blur).
        chord_end = chord_start + chord_duration * 0.96
        # The note numbers of the chord.
        notes = _parse_chord_notes(chord)
        # Low temperature: "held" (all notes at once).
        variation_mode = "held"
        # Higher temperature: "arpeggio" (notes one after another).
        if temperature > 1.15:
            variation_mode = "arpeggio"
        # Very high temperature: sometimes "strum" (more random).
        if temperature > 1.45 and randomizer.random() > 0.5:
            variation_mode = "strum"

        # Held: every note starts and ends together, the lowest one a bit softer.
        if variation_mode == "held":
            for note in notes:
                note_events.append({
                    "start": chord_start,
                    "end": chord_end,
                    "pitch": note,
                    "velocity": 78 if note == notes[0] else 92,
                })
        # Arpeggio or strum: play the chord in small steps.
        else:
            # 4 steps for an arpeggio, 6 for a strum.
            subdivision = 4 if variation_mode == "arpeggio" else 6
            # Length of one step.
            step_duration = chord_duration / subdivision
            # Use the notes without the bass (the bass comes later).
            playable_notes = notes[1:] if len(notes) > 1 else notes
            # For every step...
            for step in range(subdivision):
                # ...pick the next note in a loop.
                note = playable_notes[step % len(playable_notes)]
                # In a strum, sometimes pick a random note instead.
                if variation_mode == "strum" and randomizer.random() > 0.65:
                    note = playable_notes[randomizer.randrange(
                        0, len(playable_notes))]
                # The step's start time.
                start = chord_start + step * step_duration
                # The end, a bit shorter than the step, with a little random variation.
                end = min(chord_end, start + step_duration *
                          (0.75 + randomizer.random() * 0.2))
                note_events.append({
                    "start": start,
                    "end": end,
                    "pitch": note,
                    # Velocity (loudness) with a little random variation.
                    "velocity": 74 + int(randomizer.random() * 40),
                })
            # The bass note is held for the whole chord.
            note_events.append({
                "start": chord_start,
                "end": chord_end,
                "pitch": notes[0],
                "velocity": 88,
            })

    # Return all notes.
    return note_events


# MIDI stores times as "variable length" numbers: small numbers use fewer bytes. This function writes one.
def _encode_var_len(value: int) -> bytes:
    # Take the lowest 7 bits.
    buffer = value & 0x7F
    bytes_out = [buffer]
    value >>= 7
    # While there are more bits, add them in front, with the "more bytes follow" bit set.
    while value:
        buffer = (value & 0x7F) | 0x80
        bytes_out.insert(0, buffer)
        value >>= 7
    # Return the bytes.
    return bytes(bytes_out)


# Builds the bytes of a MIDI file from a list of notes (without any extra library).
def _tokens_to_midi_bytes(tokens: list[dict[str, float | int]], bpm: float, instrument: int) -> bytes:
    # Time resolution: 480 ticks per beat.
    ticks_per_beat = 480
    # Tempo in microseconds per beat (the MIDI way).
    tempo_microseconds = int(60_000_000 / max(bpm, 1.0))

    # A list of events: (time, on/off, pitch, velocity).
    timeline: list[tuple[int, str, int, int]] = []
    # For every note...
    for token in tokens:
        # ...start time in ticks,
        start_tick = int(float(token["start"]) * bpm / 60.0 * ticks_per_beat)
        # ...end time in ticks,
        end_tick = int(float(token["end"]) * bpm / 60.0 * ticks_per_beat)
        # ...pitch and velocity.
        pitch = int(token["pitch"])
        velocity = int(token.get("velocity", 90))
        # Note on at the start...
        timeline.append((start_tick, "on", pitch, velocity))
        # ...and note off at the end (at least one tick later).
        timeline.append((max(end_tick, start_tick + 1), "off", pitch, 0))

    # Sort by time. At the same time, "off" comes before "on", so notes don't overlap.
    timeline.sort(key=lambda item: (
        item[0], 0 if item[1] == "off" else 1, item[2]))
    # The track data.
    track = bytearray()
    # First event: set the tempo.
    track.extend(_encode_var_len(0))
    track.extend(b"\xFF\x51\x03")
    track.extend(tempo_microseconds.to_bytes(3, byteorder="big"))

    # Next: choose the instrument (program change).
    track.extend(_encode_var_len(0))
    track.extend(bytes([0xC0, max(0, min(127, int(instrument)))]))

    # Now write every note event, using the time since the previous event (a "delta time").
    previous_tick = 0
    for tick, event_type, pitch, velocity in timeline:
        track.extend(_encode_var_len(max(0, tick - previous_tick)))
        # 0x90 means "note on", 0x80 means "note off".
        status = 0x90 if event_type == "on" else 0x80
        # Write the three MIDI bytes: status, pitch, velocity.
        track.extend(bytes([status, pitch, velocity]))
        # Remember this event's time for the next delta.
        previous_tick = tick

    # End of the track marker.
    track.extend(_encode_var_len(0))
    track.extend(b"\xFF\x2F\x00")

    # Now build the whole file: the header first.
    midi = bytearray()
    # "MThd" = header chunk.
    midi.extend(b"MThd")
    # The header is 6 bytes long.
    midi.extend((6).to_bytes(4, byteorder="big"))
    # Format 0: one single track.
    midi.extend((0).to_bytes(2, byteorder="big"))
    # One track.
    midi.extend((1).to_bytes(2, byteorder="big"))
    # The time resolution.
    midi.extend(ticks_per_beat.to_bytes(2, byteorder="big"))
    # "MTrk" = track chunk, followed by its length and its data.
    midi.extend(b"MTrk")
    midi.extend(len(track).to_bytes(4, byteorder="big"))
    midi.extend(track)
    return bytes(midi)


# Makes sound from a note list without any soundfont: a simple synthesizer built with sine waves.
def _synthesize_note_events_to_waveform(
    note_events: list[dict[str, float | int]],
    sample_rate: int,
    tail_seconds: float = 0.3,
) -> np.ndarray:
    # No notes: one second of silence.
    if not note_events:
        return np.zeros(sample_rate, dtype=np.float32)

    # Total length = end of the last note + a short tail.
    total_duration = max(float(event["end"])
                         for event in note_events) + tail_seconds
    # An empty sound buffer.
    waveform = np.zeros(int(total_duration * sample_rate), dtype=np.float32)

    # Add each note to the buffer.
    for event in note_events:
        # Start and end positions (in samples).
        start = max(0, int(float(event["start"]) * sample_rate))
        end = max(start + 1, int(float(event["end"]) * sample_rate))
        # Pitch and loudness.
        pitch = int(event["pitch"])
        velocity = int(event.get("velocity", 90))
        # MIDI pitch to frequency in Hz.
        frequency = librosa.midi_to_hz(pitch)
        # Time axis for this note.
        t = np.linspace(0.0, (end - start) / sample_rate,
                        end - start, endpoint=False)
        # Envelope: a quick fade in (15 ms), then a slow fade out. It makes the note sound like a plucked string.
        envelope = np.minimum(1.0, t / 0.015) * np.exp(-2.8 * t)
        # The tone: the base sine wave plus two quieter harmonics, so it sounds fuller.
        tone = (
            np.sin(2 * np.pi * frequency * t)
            + 0.25 * np.sin(2 * np.pi * frequency * 2 * t)
            + 0.1 * np.sin(2 * np.pi * frequency * 3 * t)
        )
        # Add it to the buffer, scaled by the velocity.
        waveform[start:end] += (velocity / 127.0) * 0.18 * envelope * tone

    # Find the loudest point...
    peak = float(np.max(np.abs(waveform)))
    if peak > 0:
        # ...and scale everything so it never goes above 1 (no clipping).
        waveform /= peak
    return waveform.astype(np.float32)


# Turns MIDI into audio (base64 WAV text). First try FluidSynth, a real synth with a soundfont, then our simple synth.
def _midi_bytes_to_wav_b64(
    midi_bytes: bytes,
    sample_rate: int,
    note_events: Optional[list[dict[str, float | int]]] = None,
    prefer_fluidsynth_only: bool = False,
) -> Optional[str]:
    # Only if pretty_midi is installed.
    if pretty_midi is not None:  # pragma: no branch
        temp_midi_path: Optional[Path] = None
        try:  # pragma: no cover
            # FluidSynth needs a MIDI file on disk, so write a temporary one.
            with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as handle:
                handle.write(midi_bytes)
                temp_midi_path = Path(handle.name)
            # Open it with pretty_midi.
            midi_obj = pretty_midi.PrettyMIDI(str(temp_midi_path))
            # The soundfont file (the piano sound). It can be set with an environment variable.
            _SF2 = os.environ.get(
                "SOUNDFONT_PATH",
                str(APP_DIR / "soundfonts" / "GeneralUser-GS.sf2")
            )

            # Render the audio with FluidSynth.
            rendered = midi_obj.fluidsynth(
                fs=sample_rate,
                sf2_path=_SF2 if Path(_SF2).exists() else None
            )
            # Convert it to WAV and base64.
            return base64.b64encode(_waveform_to_wav_bytes(rendered, sample_rate)).decode("utf-8")
        # If FluidSynth fails, log a warning and go on.
        except Exception as e:
            logger.warning("FluidSynth render failed: %s", e)
        # Always delete the temporary file.
        finally:
            if temp_midi_path and temp_midi_path.exists():
                temp_midi_path.unlink(missing_ok=True)

    # If the caller only wants FluidSynth, stop here.
    if prefer_fluidsynth_only:
        return None

    # Otherwise use our own synth. Get the notes from the MIDI only if we need them.
    # Lazily extract note events from midi_bytes when not provided, so callers
    # don't pay the parsing cost when FluidSynth succeeds.
    effective = note_events if note_events else _note_events_from_midi_bytes(midi_bytes)
    # No notes: nothing to play.
    if not effective:
        return None

    # Synthesize and return as base64 WAV.
    rendered = _synthesize_note_events_to_waveform(effective, sample_rate)
    return base64.b64encode(_waveform_to_wav_bytes(rendered, sample_rate)).decode("utf-8")


# Gets raw MIDI bytes from different kinds of objects.
def _extract_midi_bytes(midi_data: Any) -> Optional[bytes]:
    # Nothing in, nothing out.
    if midi_data is None:
        return None
    # Already bytes.
    if isinstance(midi_data, (bytes, bytearray)):
        return bytes(midi_data)
    # A path to a file that exists: read the file.
    if isinstance(midi_data, str) and os.path.exists(midi_data):
        return Path(midi_data).read_bytes()
    # An object with a write() method (like a PrettyMIDI): write it to a temporary file and read it.
    if hasattr(midi_data, "write"):
        temp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as handle:
                temp_path = Path(handle.name)
            midi_data.write(str(temp_path))
            return temp_path.read_bytes()
        except Exception:
            return None
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink(missing_ok=True)
    # Unknown type.
    return None


# Brings note lists from different formats into one: start, end, pitch, velocity.
def _coerce_note_events(raw_note_events: Any) -> list[dict[str, float | int]]:
    # The clean list.
    events: list[dict[str, float | int]] = []
    # Nothing to convert.
    if not raw_note_events:
        return events

    # Go through each raw note.
    for item in raw_note_events:
        # It may be a dictionary...
        if isinstance(item, dict):
            # ...read start, end, pitch and loudness (names can differ).
            start = float(item.get("start_time", item.get("start", 0.0)))
            end = float(item.get("end_time", item.get("end", start + 0.25)))
            pitch = int(item.get("pitch", 60))
            amplitude = float(
                item.get("amplitude", item.get("velocity", 0.85)))
            # Loudness above 1 is already MIDI velocity; below 1 it is 0..1, so multiply by 127.
            velocity = amplitude if amplitude > 1 else amplitude * 127
        # ...or a list like [start, end, pitch, amplitude].
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            start = float(item[0])
            end = float(item[1])
            pitch = int(item[2])
            amplitude = float(item[3]) if len(item) > 3 else 0.85
            velocity = amplitude if amplitude > 1 else amplitude * 127
        # Anything else is skipped.
        else:
            continue
        # Add the clean note. The end is at least 50 ms after the start, velocity stays between 1 and 127.
        events.append({
            "start": start,
            "end": max(start + 0.05, end),
            "pitch": pitch,
            "velocity": int(max(1, min(127, round(velocity)))),
        })

    return events


# Loads the Basic Pitch model once and keeps it in memory.
def _get_basic_pitch_model() -> Optional[Any]:
    """Load and cache Basic Pitch's model once. Callers pass the cached
    instance into predict() so only this one-time load needs the disk I/O
    and TF graph load that used to happen on every single request."""
    # The cached model lives in a module-level variable.
    global _BASIC_PITCH_MODEL
    # Not loaded yet and Basic Pitch is installed?
    if _BASIC_PITCH_MODEL is None and BasicPitchModel is not None:
        # Take the lock, so two threads don't load it at the same time.
        with _BASIC_PITCH_LOAD_LOCK:
            # Check again, because another thread may have loaded it while we waited.
            if _BASIC_PITCH_MODEL is None:
                # Load it.
                _BASIC_PITCH_MODEL = BasicPitchModel(ICASSP_2022_MODEL_PATH)
    return _BASIC_PITCH_MODEL


# Runs Basic Pitch on an audio file and returns the MIDI bytes and the note list.
def _run_basic_pitch_predict(audio_path: str) -> tuple[Optional[bytes], list[dict[str, float | int]]]:
    # Basic Pitch isn't installed: nothing.
    if basic_pitch_predict is None:
        return None, []

    # Get the cached model.
    try:
        cached_model = _get_basic_pitch_model()
    # If loading fails, log it and let Basic Pitch load the model itself on each call (slower).
    except Exception:
        logger.exception("Basic Pitch model load failed; falling back to per-call load")
        cached_model = None

    # Different versions of Basic Pitch want different arguments, so we try several ways.
    invocation_attempts = []
    # The preferred way: pass our cached model.
    if cached_model is not None:
        invocation_attempts.append(
            {"args": (audio_path,), "kwargs": {"model_or_model_path": cached_model}}
        )
    # Backup ways.
    invocation_attempts += [
        {"args": (audio_path,), "kwargs": {}},
        {"args": (audio_path,), "kwargs": {
            "model_or_model_path": ICASSP_2022_MODEL_PATH}},
        {"args": (audio_path, ICASSP_2022_MODEL_PATH), "kwargs": {}},
    ]

    # Only one Basic Pitch inference at a time, to save memory.
    # Basic Pitch inference itself (not just the model load) is serialized
    # under the same lock: Render's free-tier instance is memory-constrained,
    # and two concurrent inferences (each holding a loaded TF model's
    # activations/buffers) is enough to exceed the instance's memory limit
    # and trigger a Render-forced restart. Caching the loaded model above
    # already removes the per-call disk/graph-load cost that used to eat
    # most of the timeout budget; this lock just caps concurrency at 1.
    # Remember the last error.
    last_error: Optional[Exception] = None
    # Take the lock.
    with _BASIC_PITCH_LOAD_LOCK:
        # Try the ways one by one.
        for attempt in invocation_attempts:
            try:
                # Run Basic Pitch.
                result = basic_pitch_predict(*attempt["args"], **attempt["kwargs"])
                # The result has three parts: the model output, the MIDI and the note events.
                if isinstance(result, tuple) and len(result) >= 3:
                    _, midi_data, note_events = result[:3]
                else:
                    midi_data, note_events = None, []
                # Return the MIDI bytes and the clean notes.
                return _extract_midi_bytes(midi_data), _coerce_note_events(note_events)
            # A TypeError means "wrong arguments", so try the next way.
            except TypeError as exc:
                last_error = exc
            # Any other error: stop trying.
            except Exception as exc:  # pragma: no cover
                last_error = exc
                break

    # If every try failed, raise the last error.
    if last_error is not None:
        raise last_error
    # Nothing worked and no error: return empty results.
    return None, []


# The backup transcription when Basic Pitch isn't available: it tracks one single voice with the pYIN algorithm.
def _fallback_note_events_from_audio(audio: np.ndarray, sample_rate: int) -> list[dict[str, float | int]]:
    # The hop length (how far the analysis window moves each step).
    hop_length = int(_audio_cfg()["audio"]["hop_length"])
    # pYIN returns the pitch of every frame (f0) and whether it is voiced.
    f0, voiced_flag, _ = librosa.pyin(
        audio,
        # We search between the notes C2 and C7.
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sample_rate,
        hop_length=hop_length,
    )
    # The time of each frame.
    times = librosa.times_like(f0, sr=sample_rate, hop_length=hop_length)
    # The notes we find.
    note_events: list[dict[str, float | int]] = []

    # Where the current note started.
    start_index: Optional[int] = None
    # Pitches we measured during the current note.
    current_pitches: list[float] = []
    # Go through all frames.
    for index, (pitch_hz, is_voiced) in enumerate(zip(f0, voiced_flag)):
        # A frame counts only if it is voiced and has a real pitch.
        valid_pitch = bool(
            is_voiced) and pitch_hz is not None and not np.isnan(pitch_hz)
        # Pitch found: if no note is running, start one.
        if valid_pitch:
            if start_index is None:
                start_index = index
                current_pitches = []
            # Add this frame's pitch (as a MIDI number) to the current note.
            current_pitches.append(float(librosa.hz_to_midi(float(pitch_hz))))
            # Go to the next frame.
            continue

        # No pitch here: if a note was running, it ends now.
        if start_index is not None and current_pitches:
            # Note start time.
            start = float(times[start_index])
            # Note end time.
            end = float(times[index]) if index < len(
                times) else len(audio) / sample_rate
            # Keep only notes of at least 120 ms.
            if end - start >= 0.12:
                note_events.append({
                    "start": start,
                    "end": end,
                    # The note's pitch is the median of its frames (robust against outliers).
                    "pitch": int(round(float(np.median(current_pitches)))),
                    "velocity": 96,
                })
        # Reset for the next note.
        start_index = None
        current_pitches = []

    # If the audio ended while a note was running, close it too.
    if start_index is not None and current_pitches:
        start = float(times[start_index])
        end = len(audio) / sample_rate
        if end - start >= 0.12:
            note_events.append({
                "start": start,
                "end": end,
                "pitch": int(round(float(np.median(current_pitches)))),
                "velocity": 96,
            })

    # If we found notes, return them.
    if note_events:
        return note_events

    # Nothing found: use the chroma and make one long note on the strongest pitch class.
    chroma = librosa.feature.chroma_stft(y=audio, sr=sample_rate)
    average = np.mean(chroma, axis=1)
    dominant_pitch = int(np.argmax(average))
    return [{
        "start": 0.0,
        "end": max(0.4, len(audio) / sample_rate),
        "pitch": 60 + dominant_pitch,
        "velocity": 90,
    }]


# Estimates the tempo in BPM. First try pretty_midi, then a simple method.
def _estimate_tempo(note_events: list[dict[str, float | int]], midi_bytes: Optional[bytes] = None) -> float:
    # pretty_midi is installed and we have MIDI bytes?
    if pretty_midi is not None and midi_bytes:
        temp_midi_path: Optional[Path] = None
        try:  # pragma: no cover
            # Write a temporary MIDI file.
            with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as handle:
                handle.write(midi_bytes)
                temp_midi_path = Path(handle.name)
            midi_obj = pretty_midi.PrettyMIDI(str(temp_midi_path))
            # Let pretty_midi estimate the tempo.
            raw_bpm = float(midi_obj.estimate_tempo())
            # Too fast? Halve it until it is 180 or less.
            while raw_bpm > 180:
                raw_bpm /= 2
            # Too slow? Double it until it is 60 or more.
            while raw_bpm < 60:
                raw_bpm *= 2
            return raw_bpm
        # If it fails, go on to the simple method.
        except Exception:
            pass
        # Always delete the temporary file.
        finally:
            if temp_midi_path and temp_midi_path.exists():
                temp_midi_path.unlink(missing_ok=True)

    # Simple method: look at the gaps between note starts.
    starts = sorted({float(event["start"]) for event in note_events})
    # Not enough notes: use 90 BPM.
    if len(starts) < 2:
        return 90.0
    # Time between neighbouring starts.
    intervals = np.diff(starts)
    # Only gaps between 0.08 and 2 seconds are useful.
    valid = intervals[(intervals > 0.08) & (intervals < 2.0)]
    # No useful gaps: 90 BPM.
    if valid.size == 0:
        return 90.0
    # Typical gap between notes becomes BPM (60 divided by the median gap in seconds).
    bpm = float(60.0 / np.median(valid))
    # Too slow? Double it until it is at least 60.
    while bpm < 60:
        bpm *= 2
    # Too fast? Halve it until it is at most 180.
    while bpm > 180:
        bpm /= 2
    # Return the tempo.
    return bpm


# Reads the notes out of MIDI bytes (needs pretty_midi).
def _note_events_from_midi_bytes(midi_bytes: bytes) -> list[dict[str, float | int]]:
    # Without pretty_midi we can't, so return nothing.
    if pretty_midi is None:
        return []
    temp_path: Optional[Path] = None
    # Write the bytes to a temporary file, because pretty_midi reads files.
    try:
        with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as handle:
            handle.write(midi_bytes)
            temp_path = Path(handle.name)
        # Open the MIDI.
        pm = pretty_midi.PrettyMIDI(str(temp_path))
        events: list[dict[str, float | int]] = []
        # Go through every instrument track and every note.
        for inst in pm.instruments:
            for note in inst.notes:
                events.append({"start": note.start, "end": note.end, "pitch": note.pitch, "velocity": note.velocity})
        return events
    # If anything fails, return an empty list.
    except Exception:
        return []
    # Always delete the temporary file.
    finally:
        if temp_path and temp_path.exists():
            temp_path.unlink(missing_ok=True)


# Counts how often each of the 12 notes (C ... B) is used and turns it into shares that sum to 1.
def _pitch_histogram(note_events: list[dict[str, float | int]]) -> list[float]:
    # 12 slots, all zero.
    histogram = np.zeros(12, dtype=np.float32)
    # For each note...
    for event in note_events:
        # ...add one to its slot (the octave doesn't matter).
        histogram[int(event["pitch"]) % 12] += 1
    # Total number of notes.
    total = float(histogram.sum())
    if total > 0:
        # Divide, so the numbers sum to 1.
        histogram /= total
    # Round to 4 decimals and return as a normal list.
    return histogram.round(4).tolist()


# Guesses the key (like "A minor") by comparing the note histogram with typical major and minor patterns.
def _key_from_histogram(histogram: list[float]) -> str:
    """Krumhansl-Schmuckler key estimation from a 12-bin pitch-class histogram.

    This is the only key detector. music21's ``converter.parse(...).analyze("key")``
    used to run first (this was its fallback), but music21 costs ~240 submodules
    of import RSS at boot for a marginally different answer on an already-noisy
    machine transcription -- dropped for the 512 MiB tier (see docs/PROGRESS.md
    "Free-tier hardening").
    """
    # The histogram as numbers.
    hist = np.asarray(histogram, dtype=np.float32)
    # No notes: unknown key.
    if hist.sum() <= 0:
        return "Unknown"

    # Yeni kontrol: tüm değerler aynıysa korelasyon hesaplanamaz
    # If all values are equal, a correlation can't be computed.
    if np.std(hist) == 0:
        return "Unknown"

    # The best match so far.
    best_label = "Unknown"
    best_score = float("-inf")

    # Try all 12 possible roots...
    for root_idx, root_name in enumerate(PITCH_CLASS_NAMES):
        # ...compare with the major pattern moved to this root (correlation: 1 means a perfect match)...
        major_score = float(np.corrcoef(
            hist, np.roll(MAJOR_PROFILE, root_idx))[0, 1])
        # ...and with the minor pattern.
        minor_score = float(np.corrcoef(
            hist, np.roll(MINOR_PROFILE, root_idx))[0, 1])

        # Güvenli karşılaştırma — NaN gelirse -inf'e çekilmeli
        # A "not a number" score can't be compared, so we treat it as the worst possible.
        if np.isnan(major_score):
            major_score = float("-inf")
        if np.isnan(minor_score):
            minor_score = float("-inf")

        # If major fits better than anything so far, remember it...
        if major_score > best_score:
            best_score = major_score
            best_label = f"{root_name} major"
        # ...same for minor.
        if minor_score > best_score:
            best_score = minor_score
            best_label = f"{root_name} minor"

    # Return the best key.
    return best_label


# Default temperatures for N variants: the fixed list for 4, otherwise 0.7, 0.9, 1.1, ...
def _default_variant_temperatures(n_variants: int) -> list[float]:
    if n_variants == 4:
        return NOTEBOOK_VARIANT_DEFAULT_TEMPERATURES.copy()
    return [round(0.7 + 0.2 * index, 2) for index in range(n_variants)]


# Reads the temperatures the frontend sent (a JSON list as text).
def _parse_variant_temperatures(raw_temperatures: Optional[str], n_variants: int) -> list[float]:
    # Nothing sent: use the defaults.
    if raw_temperatures is None or not raw_temperatures.strip():
        return _default_variant_temperatures(n_variants)

    # Parse the JSON text.
    try:
        parsed = json.loads(raw_temperatures)
    # Broken JSON: answer 400.
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=400, detail="Invalid temperatures JSON") from exc

    # It must be a list of numbers.
    if not isinstance(parsed, list) or not all(isinstance(value, (int, float)) for value in parsed):
        raise HTTPException(
            status_code=400, detail="Invalid temperatures JSON")

    # Convert all to float.
    temperatures = [float(value) for value in parsed]
    # The count must match the number of variants.
    if len(temperatures) != n_variants:
        raise HTTPException(
            status_code=400, detail="temperatures array length must equal n_variants")
    # Return the temperatures.
    return temperatures


# Makes the mel spectrogram the generation model expects as its input (the "state").
def _audio_to_iddm_mel(
    audio_bytes: bytes,
    cfg: dict[str, Any],
    audio: Optional[np.ndarray] = None,
) -> torch.Tensor:
    # The audio settings from the notebook.
    sample_rate = NOTEBOOK_VARIANT_AUDIO_DEFAULTS["sample_rate"]
    n_fft = NOTEBOOK_VARIANT_AUDIO_DEFAULTS["n_fft"]
    hop_length = NOTEBOOK_VARIANT_AUDIO_DEFAULTS["hop_length"]
    # Number of mel bands (frequency bands).
    mel_bins = int(
        cfg.get("mel_bins", NOTEBOOK_VARIANT_AUDIO_DEFAULTS["mel_bins"]))
    # Number of time frames in the window.
    t_win = int(cfg.get("T_win", NOTEBOOK_VARIANT_AUDIO_DEFAULTS["T_win"]))

    # If we don't have decoded audio yet, decode it now.
    if audio is None:
        audio, _source_duration_sec, _truncated = _read_audio_bytes(audio_bytes, sample_rate)
    # Compute the mel spectrogram.
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=mel_bins,
    )
    # Convert to decibels.
    mel_db = librosa.power_to_db(mel, ref=np.max)
    # Normalize: subtract the mean and divide by the standard deviation.
    mel_db = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-8)
    # Take only the first t_win frames.
    mel_window = mel_db[:, :t_win]
    # If it's shorter, pad with zeros.
    if mel_window.shape[1] < t_win:
        mel_window = np.pad(
            mel_window, ((0, 0), (0, t_win - mel_window.shape[1])))
    # Convert to a torch tensor (with a batch dimension) on the right device.
    return torch.tensor(mel_window[np.newaxis, ...], dtype=torch.float32, device=_resolve_device())


# Makes MIDI bytes out of a list of token ids (the model's output).
def _token_ids_to_midi_bytes(token_ids: list[int], bpm: float) -> bytes:
    temp_midi_path: Optional[Path] = None
    try:
        # The helper library writes to a file, so we use a temporary file...
        with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as handle:
            temp_midi_path = Path(handle.name)
        # ...write the MIDI into it...
        tokens_to_midi(token_ids, bpm=bpm, out_path=temp_midi_path)
        # ...and read the bytes back.
        return temp_midi_path.read_bytes()
    # Always delete the temporary file.
    finally:
        if temp_midi_path and temp_midi_path.exists():
            temp_midi_path.unlink(missing_ok=True)


# Merges the notes of a new chunk into the notes we already have (chunks overlap, so notes at the borders may appear twice or be cut in half).
def _merge_chunk_notes(
    merged: list[dict[str, float | int]],
    new_notes: list[dict[str, float | int]],
    *,
    chunk_start: float,
    prev_chunk_end: Optional[float],
    edge_in: float = 0.30,
    edge_eps: float = 0.15,
    gap: float = 0.15,
    dedup: float = 0.15,
) -> list[dict[str, float | int]]:
    """Fold one chunk's note events (already shifted to absolute time) into
    the running merged list. See docs/PLAN-full-transcription-split.md,
    "The merge algorithm".

    - **weld**: a note born at this chunk's left edge whose pitch matches a
      merged note that was *truncated by the previous chunk's right edge*
      and lines up in time -> extend the merged note. Handles a sustained
      note split across the boundary and chains across >=3 chunks. The
      "truncated by the edge" check is the disambiguator: if the previous
      chunk ended the note cleanly, a same-pitch note starting now is a real
      re-articulation, not a continuation.
    - **dedup**: a note the previous chunk also saw in full within the
      overlap -> drop the duplicate.
    - otherwise append.

    Pure function: inputs are not mutated.
    """
    # First chunk: nothing to merge, just take the notes.
    if prev_chunk_end is None:
        return [dict(n) for n in new_notes]

    # Work on copies.
    out: list[dict[str, float | int]] = [dict(m) for m in merged]
    # Notes starting within the first 0.3 s of the chunk are "left edge" notes: they may continue an older note.
    threshold = chunk_start + edge_in
    # The left edge notes.
    left_edge = [dict(n) for n in new_notes if n["start"] <= threshold]
    # All the other notes.
    body = [dict(n) for n in new_notes if n["start"] > threshold]

    # Check each left-edge note.
    for n in left_edge:
        # Was it welded to an old note?
        welded = False
        # Look through the old notes, newest first.
        for m in reversed(out):
            # Different pitch: can't be the same note.
            if m["pitch"] != n["pitch"]:
                continue
            # The old note ended well before the border, so it wasn't cut: this is a new note.
            if m["end"] < prev_chunk_end - edge_eps:
                continue  # ended cleanly before the edge -> not a continuation
            # Too far apart in time: a different note.
            if n["start"] > m["end"] + gap:
                continue  # too far apart to be the same note
            # The old note already covers this one: it's a duplicate, drop it.
            if n["end"] <= m["end"] + gap:
                welded = True  # fully contained -> duplicate, drop n
                break
            # Otherwise extend the old note to the new end...
            m["end"] = n["end"]
            # ...and average the two velocities.
            if "velocity" in m and "velocity" in n:
                m["velocity"] = int(round((float(m["velocity"]) + float(n["velocity"])) / 2))
            welded = True
            break
        # Not welded: treat it as a normal new note.
        if not welded:
            body.append(n)

    # For the other notes, check duplicates from the overlap.
    for n in body:
        # Same pitch and nearly same start and end as an existing note? Then it's the same note.
        if any(
            m["pitch"] == n["pitch"]
            and abs(m["start"] - n["start"]) <= dedup
            and abs(m["end"] - n["end"]) <= dedup
            for m in out
        ):
            # Skip the duplicate.
            continue
        # Otherwise keep it.
        out.append(n)

    # Sort the result by time, then by pitch.
    out.sort(key=lambda x: (x["start"], x["pitch"]))
    return out


# Decodes only a small part of the audio (offset and length), so memory use doesn't grow with the file length.
def _decode_audio_window(
    raw: bytes, target_sr: int, offset_sec: float, duration_sec: float
) -> np.ndarray:
    """Decode just [offset_sec, offset_sec + duration_sec] of the audio at
    target_sr, mono. Keeps per-chunk memory independent of total length."""
    # Load just that piece, mono at the target rate.
    try:
        audio, _ = librosa.load(
            io.BytesIO(raw),
            sr=target_sr,
            mono=True,
            offset=offset_sec,
            duration=duration_sec,
        )
        return np.asarray(audio, dtype=np.float32)
    # If it fails, answer 400.
    except Exception as exc:  # pragma: no cover - format-specific
        raise HTTPException(
            status_code=400,
            detail="Could not decode audio for chunked transcription",
        ) from exc


# Transcribes the whole audio in pieces (chunks) with Basic Pitch and merges the results.
def _transcribe_full_chunked(
    audio_bytes: bytes,
    sample_rate: int,
    source_duration_sec: float,
    *,
    on_progress: Optional[Callable[[int], bool]] = None,
) -> tuple[list[dict[str, float | int]], int]:
    """Chunked Basic Pitch transcription of the WHOLE audio. Returns
    (merged_note_events_absolute, n_chunks). Peak memory is flat in input
    length -- only one chunk's posteriorgram is ever resident, and the
    accumulated note list is tiny.
    """
    # The step between chunk starts: chunk length minus the overlap (30 - 4 = 26 seconds).
    hop = max(1.0, TRANSCRIBE_CHUNK_SEC - TRANSCRIBE_OVERLAP_SEC)
    # How many chunks we need to cover the whole audio.
    n_chunks = max(1, math.ceil((source_duration_sec - TRANSCRIBE_OVERLAP_SEC) / hop))
    # The notes so far.
    merged: list[dict[str, float | int]] = []
    # Where the previous chunk ended.
    prev_chunk_end: Optional[float] = None

    # For every chunk...
    for k in range(n_chunks):
        # ...its start time...
        chunk_start = k * hop
        # ...and its length (the last one may be shorter).
        chunk_dur = min(TRANSCRIBE_CHUNK_SEC, source_duration_sec - chunk_start)
        # Nothing left: stop.
        if chunk_dur <= 0:
            break

        # Decode just this piece.
        window = _decode_audio_window(audio_bytes, sample_rate, chunk_start, chunk_dur)
        # Basic Pitch wants a file, so we write the piece into a temporary WAV.
        temp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
                temp_path = Path(handle.name)
            # Write it.
            sf.write(str(temp_path), window, sample_rate)
            # Free the audio from memory.
            del window
            # Run Basic Pitch on it.
            _, chunk_notes = _run_basic_pitch_predict(str(temp_path))
        # Always delete the temporary file.
        finally:
            if temp_path and temp_path.exists():
                temp_path.unlink(missing_ok=True)

        # The notes are relative to the chunk start. Shift them to absolute time.
        for note in chunk_notes:
            note["start"] = float(note["start"]) + chunk_start
            note["end"] = float(note["end"]) + chunk_start
        # Merge them into the list.
        merged = _merge_chunk_notes(
            merged, chunk_notes, chunk_start=chunk_start, prev_chunk_end=prev_chunk_end
        )
        # Remember where this chunk ended.
        prev_chunk_end = chunk_start + chunk_dur

        # Give memory back to the OS after every chunk.
        _release_memory_to_os()
        # Report progress (0 to 90 %) if someone is listening. The callback can also cancel.
        if on_progress is not None:
            on_progress(int(90 * (k + 1) / n_chunks))

    # Return the notes and how many chunks we used.
    return merged, n_chunks


# The transcription entry point for the job worker: the whole audio becomes MIDI and a list of notes.
def _transcribe_and_mood_chunked(
    audio_bytes: bytes,
    *,
    on_progress: Optional[Callable[[int], bool]] = None,
) -> dict[str, Any]:
    """Chunked full-audio transcription -> full-length MIDI + merged note
    events. No analysis fields any more (plan step 5 -- mood/key/tempo/chords
    come from POST /api/analyze, sliced from ``note_events``). Falls back to
    the bounded single-pass path when the source duration can't be probed
    (browser webm/opus recordings soundfile can't read). See
    docs/PLAN-full-transcription-split.md."""
    # The sample rate we use.
    sample_rate = NOTEBOOK_VARIANT_AUDIO_DEFAULTS["sample_rate"]

    # Find the length of the audio.
    source_duration_sec = _probe_source_duration_sec(audio_bytes)
    # If we can't find it (for example browser WebM recordings), use the old single-pass method.
    if source_duration_sec is None:
        logger.warning("Chunked transcription: duration probe failed, using single-pass path")
        return _transcribe_and_mood(audio_bytes)
    # Longer than the allowed maximum (10 minutes): answer 400.
    if source_duration_sec > MAX_UPLOAD_DURATION_SEC:
        raise HTTPException(
            status_code=400,
            detail=f"Audio is too long (max {MAX_UPLOAD_DURATION_SEC / 60:.0f} minutes)",
        )

    # Transcribe all chunks.
    merged, n_chunks = _transcribe_full_chunked(
        audio_bytes, sample_rate, source_duration_sec, on_progress=on_progress
    )

    # If we found notes...
    if merged:
        # Use the merged notes.
        note_events = merged
    else:
        # Basic Pitch found nothing in any chunk (almost silent audio).
        # Near-silent upload: Basic Pitch found nothing across every chunk.
        # Fall back to a pyin pass over the first analysis window so the MIDI
        # isn't empty.
        # So we try the simple pitch tracker on the first minute, so the MIDI isn't empty.
        clip_end = min(MAX_ANALYSIS_DURATION_SEC, source_duration_sec)
        clip_audio = _decode_audio_window(audio_bytes, sample_rate, 0.0, clip_end)
        note_events = _fallback_note_events_from_audio(clip_audio, sample_rate)
        del clip_audio

    # Build the MIDI file for the whole piece from the notes.
    full_midi_bytes = _tokens_to_midi_bytes(
        note_events, bpm=_estimate_tempo(note_events), instrument=0
    )

    # Return everything the worker needs to store.
    return {
        "midi_bytes": full_midi_bytes,
        "note_events": note_events,
        "n_notes": len(note_events),
        "n_chunks": n_chunks,
        "duration_sec": source_duration_sec,
        "source_duration_sec": source_duration_sec,
        "truncated": False,
    }


# The older single-pass method: decode up to a minute of audio, transcribe it and analyse it all in one go.
def _transcribe_and_mood(
    audio_bytes: bytes,
    decoded: Optional[tuple[np.ndarray, float, bool]] = None,
) -> dict[str, Any]:
    sample_rate = NOTEBOOK_VARIANT_AUDIO_DEFAULTS["sample_rate"]
    # Use the already decoded audio if the caller gives it, otherwise decode now.
    audio, source_duration_sec, truncated = (
        decoded if decoded is not None else _read_audio_bytes(audio_bytes, sample_rate)
    )
    # Length of the audio in seconds.
    duration_sec = float(len(audio) / sample_rate)

    # Temporary file (Basic Pitch needs a file).
    temp_audio_path: Optional[Path] = None
    # Notes and MIDI are filled below.
    note_events: list[dict[str, float | int]] = []
    midi_bytes: Optional[bytes] = None

    try:
        # Write the audio to the temporary file.
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as handle:
            temp_audio_path = Path(handle.name)
        sf.write(str(temp_audio_path), np.asarray(
            audio, dtype=np.float32), sample_rate)
        # Run Basic Pitch if it's installed.
        if basic_pitch_predict is not None:
            try:
                midi_bytes, note_events = _run_basic_pitch_predict(
                    str(temp_audio_path))
            # If it fails, log it and use the backup below.
            except Exception:
                logger.exception(
                    "Basic Pitch inference failed, falling back to heuristic notes")
                midi_bytes = None
                note_events = []
    # Always delete the temporary file.
    finally:
        if temp_audio_path and temp_audio_path.exists():
            temp_audio_path.unlink(missing_ok=True)

    # No notes? Use the backup pitch tracker.
    if not note_events:
        note_events = _fallback_note_events_from_audio(audio, sample_rate)

    # No MIDI from Basic Pitch? Build it from the notes.
    if midi_bytes is None:
        estimated_tempo = _estimate_tempo(note_events)
        midi_bytes = _tokens_to_midi_bytes(
            note_events, bpm=estimated_tempo, instrument=0)

    # Tempo from the notes and the MIDI.
    tempo_bpm = float(_estimate_tempo(note_events, midi_bytes))
    # Average pitch.
    avg_pitch = float(np.mean([int(note["pitch"])
                      for note in note_events])) if note_events else 60.0
    # How much each of the 12 notes is used.
    pitch_histogram = _pitch_histogram(note_events)
    # The key.
    key = _key_from_histogram(pitch_histogram)
    # The mood, guessed from tempo, average pitch and key.
    mood_idx, mood_label = heuristic_mood_from_metrics(tempo_bpm, avg_pitch, key)
    # The chords.
    detected_chords = _chords_from_note_events(note_events)

    # Return the transcription and the analysis.
    return {
        "midi_bytes": midi_bytes,
        "note_events": note_events,
        "n_notes": len(note_events),
        "duration_sec": duration_sec,
        "source_duration_sec": source_duration_sec,
        "truncated": truncated,
        "tempo_bpm": tempo_bpm,
        "avg_pitch": avg_pitch,
        "mood_idx": mood_idx,
        "mood_label": mood_label,
        "key": key,
        "pitch_histogram": pitch_histogram,
        "detected_chords": detected_chords,
    }


# Builds the same summary (MIDI, mood, tempo) from notes we already have, so generation doesn't need to transcribe the same audio again.
def _transcription_summary_from_note_events(
    note_events: list[dict[str, float | int]],
    clip_start_sec: float = 0.0,
    clip_end_sec: Optional[float] = None,
) -> dict[str, Any]:
    """The {midi_bytes, mood_idx, mood_label} generate_iddm_variants needs,
    built straight from an existing transcription's note events -- no audio
    decode, no Basic Pitch, no HEAVY_WORK_LOCK. Used when a generate-variants
    request references an already-completed transcribe job (job_id) instead
    of re-transcribing the same audio a second time. Same windowing and
    tempo/mood arithmetic as analyze_clip (_slice_note_events,
    heuristic_mood_from_metrics) -- just also returns MIDI bytes for the
    seed-token step generation needs, which analyze_clip's response doesn't.
    """
    # Keep only the notes in the chosen window.
    clip = _slice_note_events(note_events, max(0.0, float(clip_start_sec)), clip_end_sec)
    # No notes: neutral defaults.
    if not clip:
        return {
            "midi_bytes": _tokens_to_midi_bytes([], bpm=90.0, instrument=0),
            "mood_idx": 2,
            "mood_label": MOOD_LABELS[2],
            "tempo_bpm": 90.0,
        }

    # A rough tempo, then a MIDI, then the exact tempo.
    rough_tempo = _estimate_tempo(clip)
    midi_bytes = _tokens_to_midi_bytes(clip, bpm=rough_tempo, instrument=0)
    tempo_bpm = float(_estimate_tempo(clip, midi_bytes))
    # Average pitch of the notes.
    avg_pitch = float(np.mean([int(n["pitch"]) for n in clip]))
    # The key from the note histogram.
    key = _key_from_histogram(_pitch_histogram(clip))
    # The mood.
    mood_idx, mood_label = heuristic_mood_from_metrics(tempo_bpm, avg_pitch, key)
    # Return what generation needs.
    return {
        "midi_bytes": midi_bytes,
        "mood_idx": int(mood_idx),
        "mood_label": mood_label,
        "tempo_bpm": tempo_bpm,
    }


# Random numbers shaped like another tensor. If a generator (seed) is given, results are repeatable.
def _randn_like(tensor: torch.Tensor, generator: Optional[torch.Generator]) -> torch.Tensor:
    """torch.randn_like doesn't accept a generator, so route through
    torch.randn explicitly when the caller wants reproducible sampling;
    otherwise behave exactly like torch.randn_like (global RNG, unseeded)."""
    # No seed: normal random numbers.
    if generator is None:
        return torch.randn_like(tensor)
    # With a seed: use the seeded generator.
    return torch.randn(tensor.shape, generator=generator, device=tensor.device, dtype=tensor.dtype)


# Makes a seeded random generator, or None if no seed is given. Same seed gives the same melody.
def _seed_generator(seed: Optional[int]) -> Optional[torch.Generator]:
    if seed is None:
        return None
    return torch.Generator(device=_resolve_device()).manual_seed(seed)


# Older route: encodes the audio into a latent vector, adds noise and decodes it back (creativity = how much noise).
def generate_from_audio(
    audio_bytes_input: bytes,
    creativity: float = 0.7,
    chord: Optional[str] = None,
    seed: Optional[int] = None,
) -> tuple[list[list[float]], bytes, list[str]]:
    # Audio settings.
    cfg = _load_audio_cfg()
    sample_rate = int(cfg["audio"]["sample_rate"])
    # Decode the audio.
    audio, _source_duration_sec, _truncated = _read_audio_bytes(audio_bytes_input, sample_rate)
    # Detect the chords.
    detected_chords = _detect_chords_from_audio(audio, sample_rate)
    # Mel spectrogram of the input.
    mel_input = _waveform_to_mel(audio, cfg)

    # Try to load the models.
    try:
        bundle = _load_cvae_iddm()
    # If they are not available, return the input unchanged.
    except HTTPException:
        return mel_input.tolist(), _waveform_to_wav_bytes(audio, sample_rate), detected_chords

    # Run the model.
    try:
        # Encode the audio into a tensor.
        mel_tensor = _encode(audio, cfg)
        generator = _seed_generator(seed)
        # No gradients needed.
        with torch.no_grad():
            # The encoder gives the average (mu) and the spread (logvar) of the latent distribution.
            mu, logvar = bundle["cvae_model"].encode(mel_tensor)
            # Standard deviation from the log variance.
            std = torch.exp(0.5 * logvar)
            # Sample a point: the average plus random noise scaled by the creativity.
            z = mu + _randn_like(std, generator) * std * max(0.05, float(creativity))
            # Decode it back into a spectrogram.
            mel_output = _decode_from_latent(bundle["cvae_model"], z)
        # Return the spectrogram and the audio.
        return mel_output.tolist(), _mel_to_audio_bytes(mel_output, cfg), detected_chords
    # If anything goes wrong, log a warning and return the input unchanged.
    except Exception as exc:
        logger.warning("CVAE inference failed: %s", exc, exc_info=True)
        return mel_input.tolist(), _waveform_to_wav_bytes(audio, sample_rate), detected_chords


# Makes a sound for one chord. It uses the simple synth, not the model.
def generate_from_chord(
    chord: str,
    duration: float = 5.0,
    bpm: float = 120.0,
    instrument: int = 0,
) -> tuple[list[list[float]], bytes, list[str]]:
    cfg = _audio_cfg()
    sample_rate = int(cfg["audio"]["sample_rate"])
    # Chord length in beats from the wanted duration.
    chord_duration_beats = max(1.0, duration / (60.0 / max(bpm, 1.0)))
    # Make the notes of the chord.
    note_events = _note_events_for_progression(
        [chord], bpm=bpm, temperature=1.0, chord_beats=chord_duration_beats)
    # Synthesize them.
    waveform = _synthesize_note_events_to_waveform(note_events, sample_rate)
    # Return the spectrogram, the WAV bytes and the chord name.
    return _waveform_to_mel(waveform, cfg).tolist(), _waveform_to_wav_bytes(waveform, sample_rate), [chord]


# Renders a chord progression into MIDI and WAV, saves both files and returns everything the frontend needs.
def _generate_progression_payload(progression: list[str], bpm: float, instrument: int, prefix: str) -> dict[str, Any]:
    cfg = _audio_cfg()
    sample_rate = int(cfg["audio"]["sample_rate"])
    # Make the notes (all four beats per chord).
    note_events = _note_events_for_progression(progression, bpm=bpm)
    # Build the MIDI.
    midi_bytes = _tokens_to_midi_bytes(
        note_events, bpm=bpm, instrument=instrument)
    # Save the MIDI file.
    midi_filename, _ = _save_bytes(midi_bytes, prefix, ".mid")

    # Make the audio with the simple synth.
    waveform = _synthesize_note_events_to_waveform(note_events, sample_rate)
    # Convert it to WAV bytes.
    wav_bytes = _waveform_to_wav_bytes(waveform, sample_rate)
    # Save the WAV file.
    wav_filename, _ = _save_bytes(wav_bytes, prefix, ".wav")

    # The answer: the chords, tempo, the audio as base64, file names and download paths.
    return {
        "progression": progression,
        "bpm": bpm,
        "instrument": instrument,
        "audio_b64": base64.b64encode(wav_bytes).decode("utf-8"),
        "wav_b64": base64.b64encode(wav_bytes).decode("utf-8"),
        "filename": wav_filename,
        "download_path": f"/api/download/{wav_filename}",
        "midi_b64": base64.b64encode(midi_bytes).decode("utf-8"),
        "midi_filename": midi_filename,
        "midi_download_path": f"/api/download/{midi_filename}",
        "wav_filename": wav_filename,
        "wav_download_path": f"/api/download/{wav_filename}",
        "detected_chords": progression,
    }


# Builds one result entry for a generated variant (MIDI only, the browser plays it).
def _variant_entry(index: int, temperature: float, midi_bytes: bytes) -> dict[str, Any]:
    """Assemble one generated-variant result row. MIDI only -- the browser
    synthesizes playback (Tone.js), so nothing here renders audio. The
    ``wav_*`` keys stay in the shape (nullable, already handled everywhere on
    the frontend) so the response contract is unchanged.
    """
    # Save the MIDI file as "variant_1_xxxx.mid" etc.
    midi_filename, _ = _save_bytes(midi_bytes, f"variant_{index + 1}", ".mid")
    # The entry: index, temperature, the MIDI as base64 text, file name and download path.
    return {
        "index": index,
        "temperature": float(temperature),
        "midi_b64": base64.b64encode(midi_bytes).decode("utf-8"),
        "midi_filename": midi_filename,
        "midi_download_path": f"/api/download/{midi_filename}",
        # No audio here. The keys stay so the response format doesn't change.
        "wav_b64": None,
        "wav_filename": "",
        "wav_download_path": "",
    }


# The main generation function: from an audio clip it creates several new melodies, one per temperature.
def generate_iddm_variants(
    audio_bytes: bytes,
    n_variants: int,
    temperatures: list[float],
    seed: Optional[int] = None,
    known_note_events: Optional[list[dict[str, float | int]]] = None,
    clip_start_sec: float = 0.0,
    clip_end_sec: Optional[float] = None,
) -> dict[str, Any]:
    # Get the mood helper (needs torch).
    build_mood_onehot = _lazy_model("build_mood_onehot")  # torch-backed, gen path only

    # Everything is inside try so errors become clean HTTP errors at the end.
    try:
        # A seeded generator if a seed was given.
        generator = _seed_generator(seed)
        # Load the models.
        bundle = _load_cvae_iddm()
        # Decode the audio once and reuse it (decoding twice would need double memory).
        # Decode once and share it: _transcribe_and_mood and
        # _audio_to_iddm_mel both decode at the same
        # NOTEBOOK_VARIANT_AUDIO_DEFAULTS["sample_rate"], so decoding twice
        # meant two full copies of the same clip (plus a Basic Pitch
        # inference) resident at once on a memory-constrained instance.
        decoded = _read_audio_bytes(audio_bytes, NOTEBOOK_VARIANT_AUDIO_DEFAULTS["sample_rate"])
        # If we already know the notes (the user already analysed this clip), skip Basic Pitch.
        if known_note_events is not None:
            # The caller already has a completed transcription (job_id) --
            # skip re-running Basic Pitch on the same audio a second time.
            # The audio still gets decoded above: _audio_to_iddm_mel below
            # needs it for style conditioning, which only a real decode
            # provides -- only the redundant Basic Pitch pass is skipped.
            # Build the summary from these notes.
            transcription = _transcription_summary_from_note_events(
                known_note_events, clip_start_sec, clip_end_sec)
        # Otherwise transcribe now.
        else:
            transcription = _transcribe_and_mood(audio_bytes, decoded=decoded)
        # The mel spectrogram window for the model's "state" encoder.
        mel_window = _audio_to_iddm_mel(audio_bytes, bundle["cfg"], audio=decoded[0])
        # The model settings.
        cfg = bundle["cfg"]
        # The size of the latent space (32 by default).
        latent_dim = int(cfg.get("latent_dim", 32))
        # The number of moods (3).
        n_moods = int(cfg.get("n_moods", 3))
        # The sequence length (129 tokens).
        seq_len = int(cfg.get("seq_len", 129))
        # The number of bar position bins.
        n_bar_bins = int(cfg.get("n_bar_bins", 8))
        # The list of results.
        variants: list[dict[str, Any]] = []

        # Seed tokens: turn the input melody into the model's token format. It tells the model about the style of the input.
        # Build seed tokens from transcription MIDI (used for base_mu and chord/bar conditioning)
        # The tokens.
        seed_tokens: list[int] = []
        # Only possible with pretty_midi and a MIDI.
        if pretty_midi is not None and transcription.get("midi_bytes"):
            try:
                # Write the MIDI to a temporary file...
                with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as tmp:
                    tmp.write(transcription["midi_bytes"])
                    tmp_path = Path(tmp.name)
                # ...convert it to tokens (at most 64 notes)...
                seed_tokens = midi_to_tokens(tmp_path, max_notes=64)
                # ...and remove the file.
                tmp_path.unlink(missing_ok=True)
            # If it fails, use no tokens.
            except Exception:
                seed_tokens = []

        # Make the token list exactly seq_len long: pad if short...
        # Pad or truncate seed tokens to seq_len
        if len(seed_tokens) < seq_len:
            from .model.tokens import PAD_TOKEN
            seed_tokens = seed_tokens + [PAD_TOKEN] * (seq_len - len(seed_tokens))
        # ...or cut if long.
        else:
            seed_tokens = seed_tokens[:seq_len]

        # Put the tokens into a tensor.
        seed_t = torch.tensor(seed_tokens, dtype=torch.long, device=_resolve_device()).unsqueeze(0)
        # The mood number (0, 1 or 2).
        mood_idx = int(transcription["mood_idx"])
        # The tempo (BPM).
        tempo_bpm = float(transcription.get("tempo_bpm", 120.0))
        # Which chord the tokens suggest.
        chord_idx_val = tokens_to_chord_idx(seed_tokens)
        # Which bar position the tokens are at.
        bar_idx_val = tokens_to_bar_idx(seed_tokens, n_bins=n_bar_bins)

        # No gradients: we only generate.
        with torch.no_grad():
            # The state encoder turns the mel window into a vector.
            s_enc = bundle["state_enc"](mel_window)
            # The IDDM-PPO policy gives a distribution over changes to the latent vector (delta z).
            dist, _ = bundle["ac"].dist_and_value(s_enc)
            # The CVAE encodes the seed tokens into a base latent vector (mu).
            base_mu = bundle["cvae_model"].encode_mu(seed_t)
            # Mood as a one-hot vector.
            mood_oh = build_mood_onehot([mood_idx], n_moods=n_moods, device=_resolve_device())
            # Chord and bar as tensors.
            chord_t = torch.tensor([chord_idx_val], dtype=torch.long, device=_resolve_device())
            # The condition = mood + chord + bar.
            bar_t = torch.tensor([bar_idx_val], dtype=torch.long, device=_resolve_device())
            cond = bundle["cvae_model"].build_cond(mood_oh, chord_t, bar_t)
            # Alpha says how much of the delta z is applied (between 0 and 1).
            alpha = bundle["alpha"].clamp(0.0, 1.0)

            # For each temperature we make one variant.
            for index, temperature in enumerate(temperatures[:n_variants]):
                # The temperature as a number.
                temp = float(temperature)
                # Sample a delta z from the policy: the mean plus noise scaled by the temperature.
                delta_z = dist.loc + dist.scale * _randn_like(dist.loc, generator) * temp
                # The final latent vector = base + alpha times delta.
                z_final = base_mu + alpha * delta_z
                # The decoder generates the tokens step by step, with the same temperature.
                gen_tokens, _, _ = bundle["cvae_model"].decoder.sample(
                    torch.cat([z_final, cond], dim=-1),
                    seq_len=seq_len,
                    temperature=temp,
                    generator=generator,
                )
                # Convert the tokens to MIDI bytes.
                midi_bytes = _token_ids_to_midi_bytes(
                    gen_tokens.squeeze(0).detach().cpu().tolist(),
                    bpm=tempo_bpm,
                )
                # Add this variant's entry to the list.
                variants.append(_variant_entry(index, temp, midi_bytes))

        # The final answer: how many variants, their temperatures, the mood, the model status and the variants themselves.
        return {
            "n_variants": n_variants,
            "temperatures": temperatures[:n_variants],
            "mood_idx": transcription["mood_idx"],
            "mood_label": transcription["mood_label"],
            "model_status": _variant_model_status(),
            "variants": variants,
        }
    # HTTP errors we raised ourselves pass through unchanged.
    except HTTPException:
        raise
    # Any other error: log the full details and answer 500.
    except Exception as exc:
        logger.error("Unexpected Colab parity inference error:\n%s",
                     traceback.format_exc())
        raise HTTPException(
            status_code=500, detail="Variant generation failed") from exc


# Older route: mixes two audio files (a voice and a style) into one.
def _generate_style_payload(
    vocal_file: UploadFile,
    style_file: UploadFile,
    style_mix: float,
) -> dict[str, Any]:
    # Settings and sample rate.
    cfg = _audio_cfg()
    sample_rate = int(cfg["audio"]["sample_rate"])
    # Read both files as audio.
    vocal_audio = _read_audio_from_upload(vocal_file, sample_rate)
    # The style audio too.
    style_audio = _read_audio_from_upload(style_file, sample_rate)
    # How much of the style we mix in (clamped between 0 and 1).
    mix_ratio = float(np.clip(style_mix, 0.0, 1.0))
    # Mix the two, cut to the shorter length, and normalize the volume.
    mixed_audio = librosa.util.normalize(
        (1.0 - mix_ratio) * vocal_audio[: min(len(vocal_audio), len(style_audio))]
        + mix_ratio * style_audio[: min(len(vocal_audio), len(style_audio))]
    )
    # Encode as WAV.
    audio_bytes = _waveform_to_wav_bytes(mixed_audio, sample_rate)
    # Save and return it.
    return _package_audio_bytes(audio_bytes, "style")


# Older route: splits the audio into "harmonic" and "percussive" parts and keeps what the user asks for.
def _generate_lanes_payload(
    audio_file: UploadFile,
    keep_bass: bool,
    keep_piano: bool,
    keep_drums: bool,
    keep_other: bool,
) -> dict[str, Any]:
    cfg = _audio_cfg()
    sample_rate = int(cfg["audio"]["sample_rate"])
    # Read the audio.
    waveform = _read_audio_from_upload(audio_file, sample_rate)
    # Harmonic = melodies and chords, percussive = drums and clicks.
    harmonic, percussive = librosa.effects.hpss(waveform)
    # An empty mix.
    mix = np.zeros_like(waveform)
    # Keep the drums if asked.
    if keep_drums:
        mix += percussive
    # Keep the harmonic part if bass, piano or other is asked.
    if keep_bass or keep_piano or keep_other:
        mix += harmonic
    # Normalize (if everything was switched off, use the original).
    mix = librosa.util.normalize(mix if np.any(mix) else waveform)
    # Save and return.
    return _package_audio_bytes(_waveform_to_wav_bytes(mix, sample_rate), "lanes")


# Builds the result of a transcription (the same shape for server and browser results, so they can't drift apart).
def _build_transcription_result(
    transcription: dict[str, Any],
    *,
    transcribed_by: str,
    tfjs_backend: Optional[str] = None,
) -> dict[str, Any]:
    """The persisted /api/transcribe result shape, shared by the server path
    (run_basic_pitch) and browser registrations (register_browser_transcription)
    so the two can't drift. MIDI + note events only -- the analysis fields
    (mood/key/tempo/chords/histogram/avg-pitch) come from POST /api/analyze,
    which slices `note_events` to a clip window (plan step 5, contract step 3)."""
    # Save the MIDI as a file.
    midi_filename, _ = _save_bytes(transcription["midi_bytes"], "transcription", ".mid")
    # The result: note count, durations, the MIDI as base64 text, file names and the note list.
    result: dict[str, Any] = {
        "n_notes": int(transcription["n_notes"]),
        "duration_sec": round(float(transcription["duration_sec"]), 2),
        "source_duration_sec": round(float(transcription["source_duration_sec"]), 2),
        # Whether the audio was cut (never true now, because the whole audio is transcribed).
        "truncated": bool(transcription["truncated"]),
        "midi_b64": base64.b64encode(transcription["midi_bytes"]).decode("utf-8"),
        # No audio preview here.
        "wav_b64": None,
        "midi_filename": midi_filename,
        "wav_filename": "",
        "note_events": _trim_note_events(transcription.get("note_events") or []),
        # Who made it: "server" or "browser".
        "transcribed_by": transcribed_by,
    }
    # Add the number of chunks if we have it.
    if "n_chunks" in transcription:
        result["n_chunks"] = int(transcription["n_chunks"])
    # Add the TF.js backend if the browser sent it.
    if tfjs_backend is not None:
        result["tfjs_backend"] = tfjs_backend
    return result


# The browser already found the notes (Basic Pitch in the browser). Here the server only builds the MIDI and the result. It's cheap, so there's no lock.
def register_browser_transcription(
    note_events: list[dict[str, float | int]],
    source_duration_sec: float,
    tfjs_backend: Optional[str] = None,
) -> dict[str, Any]:
    """Result for note events the browser already transcribed with Basic
    Pitch (TF.js). Only the cheap tail of the server path runs here -- MIDI
    from notes, same tempo estimate as _transcribe_and_mood_chunked -- so no
    Basic Pitch, no torch, no HEAVY_WORK_LOCK, and it's safe to run during the
    boot warm-up."""
    # Too long: answer 422.
    if source_duration_sec > MAX_UPLOAD_DURATION_SEC:
        raise HTTPException(
            status_code=422,
            detail=f"Audio is too long (max {MAX_UPLOAD_DURATION_SEC / 60:.0f} minutes)",
        )
    # Build the MIDI from the notes.
    midi_bytes = _tokens_to_midi_bytes(
        note_events, bpm=_estimate_tempo(note_events), instrument=0
    )
    # Build and return the result.
    return _build_transcription_result(
        {
            "midi_bytes": midi_bytes,
            "note_events": note_events,
            "n_notes": len(note_events),
            "duration_sec": source_duration_sec,
            "source_duration_sec": source_duration_sec,
            "truncated": False,
        },
        # Mark that the browser did the transcription.
        transcribed_by="browser",
        tfjs_backend=tfjs_backend,
    )


# The only function the job worker calls to transcribe an uploaded file on the server.
def run_basic_pitch(
    file_bytes: bytes,
    original_filename: str,
    on_progress: Optional[Callable[[int], bool]] = None,
) -> dict[str, Any]:
    # The filename isn't needed here.
    _ = original_filename
    # Checks the boot warm-up's time-bounded marker first, same as
    # _run_generation -- see HEAVY_WORK_LOCK's own comment for why this is a
    # marker check and not the lock itself. Raising here (rather than
    # waiting) lets the job be re-queued immediately instead of tying up
    # the single worker thread for WORKER_HEAVY_WORK_WAIT_SEC first.
    # If the server is still warming up, stop at once and let the worker put the job back in the queue.
    if _warming_up_still_blocking():
        raise WarmingUpError("boot warm-up still in progress; job will be retried")
    # Serialized against every generation route too (HEAVY_WORK_LOCK, see its
    # definition) -- this is the only entry point the async job worker calls,
    # so this is also where the worker-side lock acquisition lives. The
    # worker is a single thread, so it can afford to wait a bounded while
    # for an in-flight generation to finish; if the wait runs out, raise so
    # the worker re-queues the job (retryable) instead of blocking forever.
    # Take the big lock (wait up to 3 minutes). Only one heavy task may run at a time.
    if not _acquire_heavy_work_lock_blocking("transcribe_worker", WORKER_HEAVY_WORK_WAIT_SEC):
        # Could not get it: raise an error so the job is retried later.
        raise RuntimeError("work lock still held after waiting; another heavy task is running")
    # Log the memory before.
    _log_memory_rss("before transcribe", input_bytes=len(file_bytes))
    # Do the work...
    try:
        # Full-audio chunked transcription -- the only path now (the flag and
        # the old truncating single-pass branch were removed in plan step 4).
        # No WAV preview for the full-length MIDI: mood/key/BPM/chords and any
        # clip audio come from POST /api/analyze instead.
        # Transcribe the whole file in chunks.
        transcription = _transcribe_and_mood_chunked(file_bytes, on_progress=on_progress)
        # Build the result.
        result = _build_transcription_result(transcription, transcribed_by="server")
        _log_memory_rss("after transcribe", duration_sec=result["duration_sec"])
        # Return it.
        return result
    # Whatever happens: give memory back, log, and release the lock.
    finally:
        _release_memory_to_os()
        _log_memory_rss("after transcribe + release_memory_to_os")
        _release_heavy_work_lock("transcribe_worker")


# The older route: generates audio from a chord or an uploaded file.
async def handle_generate_request(
    filename: Optional[str] = None,
    upload_id: Optional[str] = None,
    chord: Optional[str] = None,
    creativity: float = 0.7,
    duration: Optional[float] = None,
    bpm: float = 120.0,
    instrument: int = 0,
    seed: Optional[int] = None,
) -> dict[str, Any]:
    # Only a chord, no file: generate from the chord.
    if chord and not filename and not upload_id:
        # Run it with the big lock and a time limit.
        mel, audio_bytes, detected_chords = await _run_generation(
            generate_from_chord,
            chord=chord,
            duration=duration or 5.0,
            bpm=bpm,
            instrument=instrument,
        )
        # Package it as a WAV file.
        payload = _package_audio_bytes(audio_bytes, "chord")
        # Add the chord names.
        payload["detected_chords"] = detected_chords
        # Add the spectrogram.
        payload["mel"] = mel
        # Return it.
        return payload

    # Otherwise find the uploaded file.
    input_path = _resolve_upload_path(filename, upload_id)
    # Not found: answer 404.
    if input_path is None:
        raise HTTPException(status_code=404, detail="Uploaded file not found")

    # Generate from the audio with the model.
    mel, audio_bytes, detected_chords = await _run_generation(
        generate_from_audio,
        input_path.read_bytes(),
        creativity=creativity,
        chord=chord,
        seed=seed,
    )
    # Package and return.
    payload = _package_audio_bytes(audio_bytes, "generated")
    payload["detected_chords"] = detected_chords
    payload["mel"] = mel
    return payload


# Changes the instrument and tempo of an existing MIDI.
def _rerender_midi_bytes(midi_bytes: bytes, instrument: int, bpm: float) -> bytes:
    # Without pretty_midi we can't, so return the MIDI unchanged.
    if pretty_midi is None:
        return midi_bytes

    temp_in: Optional[Path] = None
    temp_out: Optional[Path] = None
    try:
        # Write the MIDI to a temporary file.
        with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as handle:
            handle.write(midi_bytes)
            temp_in = Path(handle.name)

        # Read it.
        src = pretty_midi.PrettyMIDI(str(temp_in))
        # The old tempo.
        _, tempo_vals = src.get_tempo_changes()
        # Use the first tempo, or 120 if there is none.
        original_bpm = float(tempo_vals[0]) if len(tempo_vals) > 0 else 120.0
        # How much to stretch the time.
        time_scale = original_bpm / max(bpm, 1.0)

        # A new MIDI with the new tempo.
        dst = pretty_midi.PrettyMIDI(initial_tempo=float(bpm))
        # The instrument number (0 to 127).
        program = max(0, min(127, int(instrument)))

        # Copy every track...
        for src_inst in src.instruments:
            # ...with the new instrument.
            dst_inst = pretty_midi.Instrument(
                program=program,
                is_drum=src_inst.is_drum,
                name=src_inst.name,
            )
            # ...and every note, with its time scaled.
            for note in src_inst.notes:
                dst_inst.notes.append(pretty_midi.Note(
                    velocity=note.velocity,
                    pitch=note.pitch,
                    start=note.start * time_scale,
                    end=note.end * time_scale,
                ))
            dst.instruments.append(dst_inst)

        # If there were no tracks, add an empty one.
        if not dst.instruments:
            dst_inst = pretty_midi.Instrument(program=program)
            dst.instruments.append(dst_inst)

        # Write the new MIDI to a second temporary file and read it back.
        with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as handle:
            temp_out = Path(handle.name)
        dst.write(str(temp_out))
        return temp_out.read_bytes()
    # If anything fails, return the original MIDI.
    except Exception:
        logger.warning("_rerender_midi_bytes failed, returning original", exc_info=True)
        return midi_bytes
    # Always delete the temporary files.
    finally:
        if temp_in and temp_in.exists():
            temp_in.unlink(missing_ok=True)
        if temp_out and temp_out.exists():
            temp_out.unlink(missing_ok=True)


# Sends a generated file (MIDI or WAV) to the user for download.
def download_generated_file(filename: str) -> FileResponse | Response:
    # Only the file name, no folders (so nobody can reach other files).
    safe_name = Path(filename).name
    # Where the file should be.
    file_path = OUTPUT_DIR / safe_name
    # The content type: MIDI or WAV.
    media_type = "audio/midi" if file_path.suffix.lower() == ".mid" else "audio/wav"

    # If the file is on this server's disk, send it.
    if file_path.exists():
        return FileResponse(file_path, filename=safe_name, media_type=media_type)

    # Otherwise it might be in shared storage (when the worker ran as a separate service).
    # Not on this process's local disk -- e.g. this file was produced by a
    # worker running as a separate Render service from the one serving this
    # request (see jobs/worker.py's _upload_generated_files, which mirrors
    # generated files into the same object storage used for job input).
    # Lazy import: inference.py otherwise has no dependency on jobs/.
    # Imported here to avoid a circular import.
    from app.jobs.service import get_object_storage

    # Get the storage (B2 or local).
    storage = get_object_storage()
    # Only shared storage can have it.
    if getattr(storage, "is_shared", False):
        # The storage key.
        key = f"generated/{safe_name}"
        # If it exists, read it and send it as a download.
        if storage.exists(key):
            return Response(
                content=storage.read_bytes(key),
                media_type=media_type,
                headers={"Content-Disposition": f'attachment; filename="{safe_name}"'},
            )

    # Not found anywhere: answer 404.
    raise HTTPException(status_code=404, detail="Generated file not found")


# Route: GET /model-status. Shows which models are loaded.
@router.get("/model-status")
def model_status() -> dict[str, Any]:
    return _variant_model_status()


# Route: GET /chords. The list of chords.
@router.get("/chords")
def chords() -> dict[str, list[str]]:
    return {"chords": get_available_chords()}


# Route: GET /progressions. The ready-made progressions, optionally filtered by genre.
@router.get("/progressions")
# All progressions.
def progressions(genre: Optional[str] = None) -> dict[str, Any]:
    result = PRESET_PROGRESSIONS
    # Filter by genre if one is given (case-insensitive).
    if genre:
        result = [p for p in result if p.get("genre", "").lower() == genre.lower()]
    # Return them.
    return {"progressions": result}


# Route: GET /download/<filename>. Downloads a generated file.
@router.get("/download/{filename}", response_model=None)
def download(filename: str) -> FileResponse | Response:
    return download_generated_file(filename)


# Route: POST /generate. Generates audio from a chord or an uploaded file.
@router.post("/generate")
async def generate_audio_route(payload: GenerateRequest) -> dict[str, Any]:
    # Pass the request fields on to the handler.
    return await handle_generate_request(
        filename=payload.filename,
        upload_id=payload.id,
        chord=payload.chord,
        creativity=payload.creativity,
        duration=payload.duration,
        bpm=payload.bpm,
        instrument=payload.instrument,
        seed=payload.seed,
    )


# Route: POST /generate-progression. Renders a chord progression to MIDI and audio.
@router.post("/generate-progression")
async def generate_progression_route(payload: GenerateProgressionRequest) -> dict[str, Any]:
    # No chords at all: answer 400.
    if not payload.progression:
        raise HTTPException(
            status_code=400, detail="Progression must include at least one chord")
    # Remove empty chord names and extra spaces.
    cleaned_progression = [chord.strip()
                           for chord in payload.progression if chord.strip()]
    # Nothing left after cleaning: answer 400.
    if not cleaned_progression:
        raise HTTPException(
            status_code=400, detail="Progression must include at least one chord")
    # Render it (with the big lock and the time limit).
    result = await _run_generation(
        _generate_progression_payload,
        cleaned_progression,
        bpm=float(payload.bpm),
        instrument=int(payload.instrument),
        prefix="progression",
    )
    # Also create a "completed job" for this result, so it has a shareable result page.
    # Gives this result a shareable job_id on the same result page as
    # transcription jobs, without re-uploading anything to get there -- see
    # jobs/service.create_completed_job (GP3).
    # Imported here to avoid a circular import.
    from app.jobs.service import create_completed_job

    # Create the job in the database.
    job = await run_in_threadpool(create_completed_job, "progression", result)
    # Put its id into the answer.
    result["job_id"] = job.id
    # Return the result.
    return result


# Route: POST /generate-variants. This is the main generation route: new melody variants from an audio clip.
@router.post(
    "/generate-variants",
    # Limit how often one visitor can call it (by IP address).
    dependencies=[
        Depends(rate_limiter(
            "generate-variants", GENERATE_VARIANTS_RATE_LIMIT, GENERATE_VARIANTS_RATE_WINDOW_SECONDS))
    ],
)
# The request is a form: it can contain a file, or a reference to an earlier upload, or a job id.
async def generate_variants_route(
    file: Optional[UploadFile] = File(None),
    upload_id: Optional[str] = Form(None),
    filename: Optional[str] = Form(None),
    job_id: Optional[str] = Form(None),
    n_variants: int = Form(4),
    temperatures: Optional[str] = Form(None),
    seed: Optional[int] = Form(None),
    clip_start_sec: Optional[float] = Form(None),
    clip_end_sec: Optional[float] = Form(None),
) -> dict[str, Any]:
    # At least 1 and at most 8 variants.
    count = max(1, min(8, int(n_variants)))
    # Notes we may already know from a finished transcription job.
    known_note_events: Optional[list[dict[str, float | int]]] = None

    # Direct callers (tests) leave Form params as their FieldInfo default
    # rather than None -- same coercion as clip_start_sec/seed below.
    # If a job id is given...
    if isinstance(job_id, str) and job_id:
        # ...the clip was already transcribed. We reuse its notes and skip Basic Pitch.
        # Caller already has a completed transcribe job for this audio --
        # reuse its stored note_events instead of re-running Basic Pitch a
        # second time on the same clip (see docs/PROGRESS.md's cold-start
        # memory investigation). 404/409 mirror /api/analyze's checks
        # exactly (jobs/routes.py's analyze_clip_route) for consistency.
        from app.jobs.models import COMPLETED
        from app.jobs.service import get_job_store

        # Look up the job in the database (in a thread).
        job = await run_in_threadpool(get_job_store().get_job, job_id)
        # No such job: answer 404.
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        # The job isn't finished: answer 409 (conflict).
        if job.status != COMPLETED or not job.result:
            raise HTTPException(
                status_code=409, detail="Transcription is not complete for this job yet"
            )
        # The notes of the transcription.
        known_note_events = job.result.get("note_events")
        # No notes stored: answer 409.
        if not known_note_events:
            raise HTTPException(
                status_code=409,
                detail="This transcription has no stored note data — upload audio directly instead.",
            )
        # Get the audio of the job (from storage or from the upload).
        raw = await run_in_threadpool(
            _read_job_audio,
            job,
            filename if isinstance(filename, str) else None,
            upload_id if isinstance(upload_id, str) else None,
        )
        # The audio is gone (it expired): answer 409 with a friendly message.
        if raw is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    "The audio for this clip is no longer on the server. "
                    "Record or upload it again."
                ),
            )
        # The name of the source (for the result).
        source_name = job.source_filename
    # Otherwise, if a file was sent, read its bytes.
    elif file is not None:
        raw = await _read_upload_bytes(file)
        source_name = file.filename or "audio"
    # Otherwise look for an earlier upload with the given name or id.
    else:
        input_path = _resolve_upload_path(filename, upload_id)
        # Not found: answer 404.
        if input_path is None:
            raise HTTPException(
                status_code=404,
                detail="No file uploaded and no matching prior upload found",
            )
        # Read the file.
        raw = input_path.read_bytes()
        source_name = input_path.name

    # The form values may not be numbers when the function is called directly (in tests), so we check them.
    # Direct callers (tests) leave Form params as their FieldInfo default
    # rather than None -- coerce non-numeric to None, same as `seed` below.
    # Keep them only if they are numbers.
    clip_start_sec = clip_start_sec if isinstance(clip_start_sec, (int, float)) else None
    clip_end_sec = clip_end_sec if isinstance(clip_end_sec, (int, float)) else None

    # If a window was chosen...
    if clip_start_sec is not None or clip_end_sec is not None:
        # ...generate only from that part of the audio.
        # Generate from just the selected window: decode it and hand the
        # rest of the pipeline a plain WAV of that slice.
        # Use the standard sample rate.
        clip_sr = NOTEBOOK_VARIANT_AUDIO_DEFAULTS["sample_rate"]
        # The start can't be negative.
        start = max(0.0, float(clip_start_sec or 0.0))
        # The end must come after the start: otherwise 400.
        if clip_end_sec is not None and float(clip_end_sec) <= start:
            raise HTTPException(
                status_code=400, detail="clip_end_sec must be greater than clip_start_sec"
            )
        # Length of the window (up to the maximum if no end).
        clip_dur = (
            float(clip_end_sec) - start if clip_end_sec is not None else MAX_ANALYSIS_DURATION_SEC
        )
        # Decode only the window and turn it into a small WAV.
        raw = _waveform_to_wav_bytes(
            _decode_audio_window(raw, clip_sr, start, clip_dur), clip_sr
        )

    # A seed must be a whole number; otherwise ignore it.
    if not isinstance(seed, int):
        seed = None

    # Run the generation with the big lock and the time limit.
    result = await _run_generation(
        generate_iddm_variants,
        audio_bytes=raw,
        n_variants=count,
        temperatures=_parse_variant_temperatures(temperatures, count),
        seed=seed,
        known_note_events=known_note_events,
        clip_start_sec=float(clip_start_sec or 0.0),
        clip_end_sec=float(clip_end_sec) if clip_end_sec is not None else None,
    )
    # See generate_progression_route above -- same job-id-for-a-result-page
    # mechanism (GP3).
    # Create a job for the result, so it gets a shareable result page.
    from app.jobs.service import create_completed_job

    # Save it in the database.
    job = await run_in_threadpool(create_completed_job, source_name, result)
    # Add the job id to the answer.
    result["job_id"] = job.id
    # Return the result.
    return result


# Route: POST /generate-accompaniment. Older route: a simple "accompaniment" from a voice file.
@router.post("/generate-accompaniment")
async def generate_accompaniment(
    vocal: UploadFile = File(...),
    creativity: float = Form(0.6),
) -> JSONResponse:
    try:
        # Read the file.
        raw = vocal.file.read()
        # Generate with the model.
        _, audio_bytes, _ = await _run_generation(
            generate_from_audio, raw, creativity=float(creativity))
        # Send it back as JSON.
        return JSONResponse(_package_audio_bytes(audio_bytes, "accomp"))
    # Pass HTTP errors on unchanged.
    except HTTPException:
        raise
    # Any other error: log and answer 500.
    except Exception as exc:
        logger.error("Accompaniment generation failed", exc_info=exc)
        raise HTTPException(
            status_code=500, detail="Accompaniment generation failed") from exc


# Route: POST /generate-style. Older route: mixes a voice with a style file.
@router.post("/generate-style")
async def generate_style(
    vocal: UploadFile = File(...),
    style: UploadFile = File(...),
    style_mix: float = Form(0.4),
    creativity: float = Form(0.6),
) -> JSONResponse:
    try:
        # Run it with the lock and the time limit.
        payload = await _run_generation(
            _generate_style_payload, vocal, style, float(style_mix))
        return JSONResponse(payload)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Stylized generation failed", exc_info=exc)
        raise HTTPException(
            status_code=500, detail="Stylized generation failed") from exc


# Route: POST /render-midi. Changes the instrument or tempo of a MIDI and renders it to audio.
@router.post("/render-midi")
async def render_midi_route(
    midi_b64: str = Body(...),
    instrument: int = Body(0),
    bpm: float = Body(120.0),
) -> dict[str, Any]:
    try:
        # Decode the base64 MIDI.
        midi_bytes = base64.b64decode(midi_b64)
    except Exception as exc:
        # Invalid base64: answer 400.
        raise HTTPException(status_code=400, detail="Invalid midi_b64") from exc

    # Sample rate for the audio.
    sample_rate = NOTEBOOK_VARIANT_AUDIO_DEFAULTS["sample_rate"]
    # Change the instrument and tempo.
    rerendered = await _run_generation(
        _rerender_midi_bytes, midi_bytes, instrument=instrument, bpm=bpm)
    # Render to audio with FluidSynth.
    wav_b64 = await _run_generation(
        _midi_bytes_to_wav_b64, rerendered, sample_rate=sample_rate, prefer_fluidsynth_only=True)
    # Return the audio as base64 text.
    return {"wav_b64": wav_b64}


# Route: POST /generate-lanes. Older route: keeps only parts of the sound (drums or harmonic).
@router.post("/generate-lanes")
async def generate_lanes(
    audio: UploadFile = File(...),
    keep_bass: bool = Form(True),
    keep_piano: bool = Form(True),
    keep_drums: bool = Form(True),
    keep_other: bool = Form(True),
) -> JSONResponse:
    # Run it with the lock and the time limit.
    try:
        # The work.
        payload = await _run_generation(
            _generate_lanes_payload, audio, keep_bass, keep_piano, keep_drums, keep_other)
        return JSONResponse(payload)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Lane masking failed", exc_info=exc)
        raise HTTPException(
            status_code=500, detail="Lane masking failed") from exc
