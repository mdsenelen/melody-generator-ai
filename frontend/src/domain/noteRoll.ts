// Framework-free geometry for the analysis page's piano roll + waveform.
// Everything here returns plain numbers so it can be unit-tested without a
// canvas; components/note-roll.tsx only paints the results.

// We only need the type of a note.
import type { NoteEvent } from "./contracts/job";

// The default pitch range to show: MIDI notes 48 to 84.
const DEFAULT_BOUNDS = { low: 48, high: 84 } as const;
// We add 2 semitones above and below the played notes.
const PITCH_PADDING = 2;
// We always show at least one octave (12 semitones).
const MIN_SPAN_SEMITONES = 12;

// The lowest and the highest pitch shown.
export type PitchBounds = { low: number; high: number };

/** Max |amplitude| per bucket -- the envelope drawn as the waveform. */
// Works out the waveform: the loudest value in each small slice of the audio.
export function waveformPeaks(samples: Float32Array, buckets: number): Float32Array {
  // An empty list with one number for each bucket.
  const peaks = new Float32Array(buckets);
  // If there's no audio or no buckets, give the empty list.
  if (samples.length === 0 || buckets <= 0) return peaks;
  // How many audio samples go in each bucket.
  const perBucket = samples.length / buckets;
  // Go through each bucket.
  for (let b = 0; b < buckets; b += 1) {
    // Where the bucket starts.
    const from = Math.floor(b * perBucket);
    // Where the bucket ends (at least one sample long).
    const to = Math.min(samples.length, Math.max(from + 1, Math.floor((b + 1) * perBucket)));
    // The loudest value found so far.
    let max = 0;
    // Go through the samples in the bucket.
    for (let i = from; i < to; i += 1) {
      // The size of the sample, ignoring if it's positive or negative.
      const v = Math.abs(samples[i]);
      // Remember it if it's the loudest so far.
      if (v > max) max = v;
    }
    // Save the loudest value of the bucket.
    peaks[b] = max;
  }
  // Give back the waveform.
  return peaks;
}

/** Visible MIDI pitch range: played range +/- 2 semitones, at least an octave. */
// Works out the pitch range to show, based on the notes.
export function pitchBounds(notes: NoteEvent[]): PitchBounds {
  // If there are no notes, use the default range.
  if (notes.length === 0) return { ...DEFAULT_BOUNDS };
  // The lowest pitch found. Start very high.
  let low = Infinity;
  // The highest pitch found. Start very low.
  let high = -Infinity;
  // Go through each note.
  for (const note of notes) {
    // Remember it if it's the lowest.
    if (note.pitch < low) low = note.pitch;
    // Remember it if it's the highest.
    if (note.pitch > high) high = note.pitch;
  }
  // Add the padding below.
  low -= PITCH_PADDING;
  // Add the padding above.
  high += PITCH_PADDING;
  // How many semitones are missing to reach the minimum span.
  const missing = MIN_SPAN_SEMITONES - (high - low);
  // If the range is too small...
  if (missing > 0) {
    // ...add half of the missing room below...
    low -= Math.floor(missing / 2);
    // ...and the other half above.
    high += Math.ceil(missing / 2);
  }
  // Keep the range inside the MIDI limits (0 to 127).
  return { low: Math.max(0, low), high: Math.min(127, high) };
}

// The position and size of one note in the picture.
export type NoteRect = {
  /** 0..1 of the time axis */
  // Where it starts (0 to 1 across the picture).
  x: number;
  // How wide it is.
  width: number;
  /** pitch - low, i.e. rows up from the bottom */
  // Which row it sits in, counted from the bottom.
  row: number;
  /** total rows (high - low + 1) */
  // How many rows there are in total.
  rows: number;
  /** 0.35..1, from velocity */
  // How see-through it is (louder notes are less see-through).
  opacity: number;
};

// Works out the position of every note in the picture.
export function layoutNotes(
  notes: NoteEvent[],
  view: PitchBounds & { durationSec: number },
): NoteRect[] {
  // The number of rows in the picture.
  const rows = view.high - view.low + 1;
  // If the audio has no length, there is nothing to draw.
  if (view.durationSec <= 0) return [];
  // The list of note shapes.
  const rects: NoteRect[] = [];
  // Go through each note.
  for (const note of notes) {
    // Skip notes that are outside the picture (too high, too low, or after the end).
    if (note.pitch < view.low || note.pitch > view.high || note.start >= view.durationSec) {
      // Go to the next note.
      continue;
    }
    // Cut the note's end at the end of the picture.
    const end = Math.min(note.end, view.durationSec);
    // Add the shape of this note.
    rects.push({
      // Where it starts, from 0 to 1.
      x: note.start / view.durationSec,
      // How wide it is, from 0 to 1.
      width: Math.max(0, end - note.start) / view.durationSec,
      // The row of the note.
      row: note.pitch - view.low,
      // The number of rows.
      rows,
      // The louder the note, the clearer it is (between 0.35 and 1).
      opacity: 0.35 + 0.65 * Math.min(1, Math.max(0, note.velocity / 127)),
    });
  }
  // Give back all shapes.
  return rects;
}
