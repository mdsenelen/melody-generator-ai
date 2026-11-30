# Lets us write type hints that refer to classes defined later in the file.
from __future__ import annotations

# Type hints: "one of these exact values" and "maybe empty".
from typing import Literal, Optional

# Pydantic checks that incoming data has the right shape and values.
from pydantic import BaseModel, Field, model_validator

# Cap on note events a browser registration may carry. A dense 10-minute
# polyphonic clip from Basic Pitch lands in the low thousands; 20k leaves wide
# margin while bounding validation + MIDI-build work on the 0.1 vCPU tier. A
# 422 here is not user-facing: the frontend falls back to server transcription.
# The most notes a browser may send. Too many would be too slow to check on our small server.
MAX_REGISTERED_NOTE_EVENTS = 20_000

# Notes may end slightly past the probed duration (decoder padding, the last
# frame's hop); anything further out is malformed.
# How much later than the audio's length a note may end (in seconds).
NOTE_END_TOLERANCE_SEC = 1.0


# The shape of a request to /generate.
class GenerateRequest(BaseModel):
    # The name of an uploaded file.
    filename: Optional[str] = None
    # The id of an upload.
    id: Optional[str] = None
    # A chord to use.
    chord: Optional[str] = None
    # How creative the result should be (0 to 1).
    creativity: float = 0.7
    # How long the result should be.
    duration: Optional[float] = None
    # The tempo, in beats per minute.
    bpm: float = 140.0
    # The instrument number (0 is piano).
    instrument: int = 0
    # A seed number, so the same input gives the same result.
    seed: Optional[int] = None


# The shape of a "process" request.
class ProcessRequest(BaseModel):
    # The id of the thing to process.
    id: str
    # How strong the effect is.
    intensity: float = 0.5
    # How creative the result should be.
    creativity: float = 0.7


# The shape of a request to render a chord progression.
class GenerateProgressionRequest(BaseModel):
    # The chords, as a list of names.
    progression: list[str]
    # The tempo, in beats per minute.
    bpm: float = 120.0
    # The instrument number (0 is piano).
    instrument: int = 0


# The shape of a request to analyse a part of a finished job.
class AnalyzeRequest(BaseModel):
    """POST /api/analyze -- mood / key / tempo / chords / pitch histogram for a
    clip of a completed transcribe job, computed from its stored note events
    (no audio, no Basic Pitch). clip_end_sec None means "to the end"."""

    # The id of the finished job.
    job_id: str
    # The start of the part, in seconds.
    clip_start_sec: float = 0.0
    # The end of the part. Empty means "until the end".
    clip_end_sec: Optional[float] = None


# One note that the browser found.
class NoteEventIn(BaseModel):
    # When the note starts (never before 0).
    start: float = Field(ge=0.0)
    # When the note ends.
    end: float
    # The pitch as a MIDI number (0 to 127).
    pitch: int = Field(ge=0, le=127)
    # How loud the note is (1 to 127).
    velocity: int = Field(ge=1, le=127)

    # After the fields are checked, run this extra check.
    @model_validator(mode="after")
    # The check: a note can't end before it starts.
    def _end_not_before_start(self) -> "NoteEventIn":
        # end == start is allowed: the server's own _trim_note_events
        # produces zero-length notes via max(start, end).
        # If the end is before the start...
        if self.end < self.start:
            # ...reject the request with an error.
            raise ValueError("end must be >= start")
        # Otherwise accept it.
        return self


# The shape of the request the browser sends after it transcribed audio itself.
class RegisterTranscriptionRequest(BaseModel):
    """POST /api/transcriptions -- note events the browser already
    transcribed (Basic Pitch via TF.js), registered as a completed job.
    source_duration_sec's upper bound (MAX_UPLOAD_DURATION_SEC) is checked in
    the route, which can import inference lazily; this module can't."""

    # The id of the earlier upload. It must be exactly 32 letters/numbers, so nobody can sneak in a file pattern.
    # /api/upload's ids are uuid4().hex. Anything else is rejected so it can't
    # glob another upload (_resolve_upload_path matches upload_{id}.*).
    # The id of the earlier upload. It must be exactly 32 letters/numbers.
    upload_id: Optional[str] = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    # The original file name (1 to 255 characters).
    source_filename: str = Field(min_length=1, max_length=255)
    # How long the audio is, in seconds (must be above 0).
    source_duration_sec: float = Field(gt=0.0)
    # Which TensorFlow.js backend the browser used.
    tfjs_backend: Optional[Literal["webgl", "wasm", "cpu"]] = None
    # The list of notes, with a maximum length.
    note_events: list[NoteEventIn] = Field(max_length=MAX_REGISTERED_NOTE_EVENTS)

    # After the fields are checked, run this extra check.
    @model_validator(mode="after")
    # The check: no note may end long after the audio ends.
    def _notes_within_duration(self) -> "RegisterTranscriptionRequest":
        # The latest end time we allow.
        limit = self.source_duration_sec + NOTE_END_TOLERANCE_SEC
        # If any note ends after that limit...
        if any(n.end > limit for n in self.note_events):
            # ...reject the request with an error.
            raise ValueError("note_events extend past source_duration_sec")
        # Otherwise accept it.
        return self
