"""Token / MIDI helpers and the mood heuristic.

Split out of ``colab_parity`` so callers that only need these -- most
importantly the transcription path in ``app.inference`` -- don't transitively
import ``torch`` (which costs ~150-250 MB RSS and is the difference between
fitting and OOM-ing on the 512 MiB deploy). ``colab_parity`` re-exports every
name defined here, so existing ``from .model.colab_parity import ...`` sites
keep working unchanged.
"""

# Lets us write type hints that refer to classes defined later in the file.
from __future__ import annotations

# For fast searching in a sorted list.
import bisect
# Path helps us work with file locations.
from pathlib import Path
# Type hint for "maybe empty".
from typing import Optional

# pretty_midi is a library for reading and writing MIDI. It is optional.
try:  # pragma: no cover - optional dependency
    # Try to load it.
    import pretty_midi
# If it can't be loaded...
except Exception:  # pragma: no cover - optional dependency
    # ...we remember that it's missing, instead of crashing.
    pretty_midi = None


# Notes are tokens 0 to 127 (the MIDI pitch itself).
PITCH_OFFSET = 0
# Duration tokens start at 128.
DUR_OFFSET = 128
# Tempo tokens start at 160.
TEMPO_OFFSET = 160
# A "padding" token that fills empty space. It means nothing.
PAD_TOKEN = 176
# The total number of different tokens.
VOCAB_SIZE = 177
# The note lengths we can write, in beats (from a 16th note up to a whole 4 beats).
DUR_BINS = [0.0625, 0.125, 0.1875, 0.25, 0.375, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
# The tempo choices: 40, 50, 60, ... up to 200 beats per minute.
TEMPO_BINS = list(range(40, 205, 10))
# The three moods. The order matters: 0 is happy, 1 is sad, 2 is neutral.
MOOD_LABELS = ["happy", "sad", "neutral"]


# Guesses the main chord of a list of tokens. Gives back a number: 0-11 major, 12-23 minor, 24 "none".
def tokens_to_chord_idx(token_seq: list[int]) -> int:
    # Keep only the note tokens (pitches).
    pitches = [t for t in token_seq if 0 <= t < DUR_OFFSET]
    # If there are no notes...
    if not pitches:
        # ...answer 24, which means "no chord".
        return 24
    # Make 12 counters, one for each note name (C, C#, D ...).
    hist = [0] * 12
    # For each note...
    for p in pitches:
        # ...add one to its note name's counter. "% 12" ignores the octave.
        hist[p % 12] += 1
    # Count all the notes.
    total = sum(hist)
    # If there are none...
    if total == 0:
        # ...answer "no chord".
        return 24
    # Turn each counter into a share of the total (between 0 and 1).
    hist_n = [h / total for h in hist]
    # The best score so far.
    best_score = -1.0
    # The best chord so far (24 = none).
    best_idx = 24
    # Try each of the 12 possible root notes.
    for root in range(12):
        # Score the major chord: the root, plus the major third and the fifth (the fifth counts a bit less).
        maj = hist_n[root] + 0.85 * hist_n[(root + 4) % 12] + 0.75 * hist_n[(root + 7) % 12]
        # Score the minor chord: the root, plus the minor third and the fifth.
        minor = hist_n[root] + 0.85 * hist_n[(root + 3) % 12] + 0.75 * hist_n[(root + 7) % 12]
        # If major beats the best so far...
        if maj > best_score:
            # ...remember its score...
            best_score = maj
            # ...and remember this root as the best chord (0 to 11).
            best_idx = root
        # If minor beats the best so far...
        if minor > best_score:
            # ...remember its score...
            best_score = minor
            # ...and remember it (12 to 23 means minor).
            best_idx = root + 12
    # If even the best score is too low...
    if best_score < 0.55:
        # ...we say "no chord".
        return 24
    # Give back the best chord.
    return best_idx


# Works out where in the bar the notes end up (0 to 7). It is used as a clue for the model.
def tokens_to_bar_idx(token_seq: list[int], beats_per_bar: int = 4, n_bins: int = 8) -> int:
    # We start at the start of the bar.
    beat_pos = 0.0
    # Go through all tokens.
    for token in token_seq:
        # If it is a duration token...
        if DUR_OFFSET <= token < TEMPO_OFFSET:
            # ...find which length it stands for...
            dur_idx = token - DUR_OFFSET
            # ...and add that many beats (double, because of how the model counts).
            beat_pos += DUR_BINS[min(dur_idx, len(DUR_BINS) - 1)] * 2.0
    # How far into the bar we are, as a number from 0 to 1.
    bar_frac = (beat_pos % beats_per_bar) / beats_per_bar
    # Turn it into one of the 8 slots.
    return int(bar_frac * n_bins) % n_bins


# Reads a MIDI file and turns it into tokens (a tempo, then pitch and length for each note).
def midi_to_tokens(midi_path: str | Path, max_notes: int = 64) -> list[int]:
    # If we don't have pretty_midi...
    if pretty_midi is None:
        # ...stop with a clear error.
        raise RuntimeError("pretty_midi is required for midi_to_tokens")
    # Try to read the file.
    try:
        # Open the MIDI file.
        midi = pretty_midi.PrettyMIDI(str(midi_path))
        # Guess its tempo.
        tempo = midi.estimate_tempo()
    # If the file is broken...
    except Exception:
        # ...give back an empty list.
        return []

    # The first token is the tempo.
    tokens = [TEMPO_OFFSET + min(bisect.bisect_left(TEMPO_BINS, tempo), 15)]
    # Collect all notes from the instruments (not the drums), in time order.
    notes = sorted(
        # Take each note of each instrument that is not a drum.
        [note for instrument in midi.instruments if not instrument.is_drum for note in instrument.notes],
        # Order them by when they start.
        key=lambda note: note.start,
    )
    # For each of the first notes (up to the maximum)...
    for note in notes[:max_notes]:
        # ...work out how long it lasts...
        duration = note.end - note.start
        # ...add its pitch (kept between 0 and 127)...
        tokens.append(max(0, min(127, note.pitch)))
        # ...add its length token.
        tokens.append(DUR_OFFSET + min(bisect.bisect_left(DUR_BINS, duration), 31))
    # Give back the tokens.
    return tokens


# Turns tokens back into a MIDI file and gives back the file path.
def tokens_to_midi(tokens: list[int], bpm: float = 120.0, out_path: str | Path = "/tmp/gen.mid") -> str:
    # If we don't have pretty_midi...
    if pretty_midi is None:
        # ...stop with a clear error.
        raise RuntimeError("pretty_midi is required for tokens_to_midi")
    # Make an empty MIDI with this tempo.
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    # Make one instrument (program 0 is a piano).
    instrument = pretty_midi.Instrument(program=0)
    # We start at time 0.
    current_time = 0.0
    # A pitch we've read but haven't given a length yet.
    pending_pitch: Optional[int] = None
    # Go through all tokens.
    for token in tokens:
        # If it is a pitch token...
        if PITCH_OFFSET <= token < DUR_OFFSET:
            # ...remember the pitch.
            pending_pitch = token - PITCH_OFFSET
        # If it is a duration token and we have a pitch waiting...
        elif DUR_OFFSET <= token < TEMPO_OFFSET and pending_pitch is not None:
            # ...find the length in beats.
            duration = float(DUR_BINS[min(token - DUR_OFFSET, len(DUR_BINS) - 1)])
            # Add a note to the instrument.
            instrument.notes.append(
                pretty_midi.Note(
                    velocity=80,
                    pitch=pending_pitch,
                    start=current_time,
                    end=current_time + duration,
                )
            )
            # Move the clock forward by the note's length.
            current_time += duration
            # Forget the pitch, we used it.
            pending_pitch = None
    # Put the instrument into the MIDI.
    midi.instruments.append(instrument)
    # Write the file.
    midi.write(str(out_path))
    # Give back the path.
    return str(out_path)


# Guesses the mood from the tempo, the average pitch and the key. Gives back a number and a name.
def heuristic_mood_from_metrics(tempo_bpm: float, average_pitch: float, key_label: str = "") -> tuple[int, str]:
    # The key may be empty if we couldn't find it. Then both flags below are False and only the pitch matters.
    # key_label may be "" when key detection failed; both flags are False then,
    # which gracefully falls back to the original pitch-only heuristic.
    # Is the key minor?
    is_minor = "minor" in key_label.lower()
    # Is the key major?
    is_major = "major" in key_label.lower()

    # Fast and bright (major key or high notes) means happy.
    # Fast + bright key (or high register) → happy
    # The check: fast, and (major or high).
    if tempo_bpm > 110 and (is_major or average_pitch > 65):
        # Answer "happy".
        return 0, MOOD_LABELS[0]
    # Slow and dark (minor key or low notes) means sad.
    # Slow + dark key (or low register) → sad
    # The check: slow, and (minor or low).
    if tempo_bpm < 80 and (is_minor or average_pitch < 60):
        # Answer "sad".
        return 1, MOOD_LABELS[1]
    # A minor key at a middle tempo still sounds a bit sad.
    # Minor key at moderate tempo (80–100 BPM) still reads as melancholic
    # The check: minor and under 100 BPM.
    if is_minor and tempo_bpm < 100:
        # Answer "sad".
        return 1, MOOD_LABELS[1]
    # Otherwise: neutral.
    return 2, MOOD_LABELS[2]
