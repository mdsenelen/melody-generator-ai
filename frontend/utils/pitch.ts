// The 12 note names, starting at C.
// Chromatic note names starting at C (pitch class 0)
export const NOTE_NAMES = [
  "C",
  "C#",
  "D",
  "D#",
  "E",
  "F",
  "F#",
  "G",
  "G#",
  "A",
  "A#",
  "B",
] as const;

// The type of a note name, taken from the list.
export type NoteName = (typeof NOTE_NAMES)[number];

/**
 * Convert a frequency in Hz to the nearest MIDI note number.
 * Formula: MIDI = 69 + 12 * log2(freq / 440)
 * A4 = 440 Hz = MIDI 69 is the anchor point.
 */
// Turns a frequency (Hz) into the nearest MIDI note number.
export function frequencyToMidi(freq: number): number {
  // The formula: 69 plus 12 times log2 of the frequency divided by 440. A is 440 Hz and note 69.
  return Math.round(69 + 12 * Math.log2(freq / 440));
}

/**
 * Convert a MIDI note number to a pitch class index (0 = C, 11 = B).
 * Uses modulo 12 so it works across all octaves.
 */
// Turns a MIDI note number into a note name index, 0 (C) to 11 (B).
export function midiToPitchClass(midi: number): number {
  // "% 12" removes the octave. Doing it twice keeps negative numbers positive.
  return ((midi % 12) + 12) % 12; // double-mod keeps negatives positive
}

/**
 * Convert a MIDI note number to a human-readable name like "A4" or "C#3".
 * Octave number = floor(midi / 12) - 1  (MIDI 60 = C4, middle C).
 */
// Turns a MIDI note number into a name like "A4".
export function midiToNoteName(midi: number): string {
  // The index of the note name.
  const pitchClass = midiToPitchClass(midi);
  // The octave number.
  const octave = Math.floor(midi / 12) - 1;
  // Put them together, for example "C#3".
  return `${NOTE_NAMES[pitchClass]}${octave}`;
}

/**
 * Check whether a frequency is in the range a human voice or instrument
 * can realistically produce (C2 = ~65 Hz to C7 = ~2093 Hz).
 */
// Tells if a frequency is one a voice or instrument can play (about 65 to 2100 Hz).
export function isInPlayableRange(freq: number): boolean {
  // True if it's in that range.
  return freq >= 65 && freq <= 2100;
}

// The minimum clarity to believe that Pitchy found a real note, not noise.
// Minimum Pitchy clarity score to treat a reading as real pitched audio (not noise/breath).
// Shared by the analyzer hook and the histogram display so both stay in sync.
// 0.85 on a scale from 0 to 1.
export const CLARITY_THRESHOLD = 0.85;

/**
 * Note names for the `count` most-weighted pitch classes in a 12-bin
 * histogram (as returned by `/api/analyze`'s `pitch_histogram`), highest
 * first. Pitch classes with zero weight are dropped even if that leaves
 * fewer than `count` results. Used to render "detected notes" chips without
 * inventing data the backend didn't return.
 */
// Gives the names of the most frequent notes in a histogram, highest first.
export function topPitchClasses(histogram: number[], count = 5): string[] {
  // Take the histogram...
  return (
    histogram
      // ...pair each count with its note index...
      .map((weight, index) => ({ weight, index }))
      // ...keep only notes that were played...
      .filter((entry) => entry.weight > 0)
      // ...sort from the most to the least...
      .sort((a, b) => b.weight - a.weight)
      // ...keep the first few...
      .slice(0, count)
      // ...and turn each one into its name.
      .map((entry) => NOTE_NAMES[entry.index])
  );
}
