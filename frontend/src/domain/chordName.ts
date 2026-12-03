// Enharmonic chord naming. Db and C# are the same chord on the instrument, so
// the label shows the more usual spelling plainly and the other one in italics
// (see components/ui/chord-name.tsx).
//
// "More usual" follows the key-signature convention, not usage counts (none
// exist): a chord is spelled the way the key it most often lives in spells it.
//   major-type: Db (5 flats, vs C# major's 7 sharps), Eb, Ab, Bb; F# (6 sharps
//               and Gb's 6 flats tie, F# is the guitar-chart default)
//   minor-type: C#m, F#m, G#m (3-5 sharps, vs 7-8 flats); Bbm (5 flats, vs 7
//               sharps); Ebm/D#m is a 6-6 tie, Ebm is the pick.

// The two names we show for a chord: the usual one and the other one (or nothing).
export type ChordNames = { primary: string; alternate: string | null };

// A table: for each note with two names (like C# and Db), which name to use for major and minor chords, and the other name.
// pitch class -> [major-type spelling, minor-type spelling] and the other name
// C# and Db are the same note. Major chords use "Db", minor chords use "C#".
const PAIRS: Record<string, { major: string; minor: string; other: Record<string, string> }> = {
  "C#": { major: "Db", minor: "C#", other: { Db: "C#", "C#": "Db" } },
  // Same table, entered under the other spelling.
  Db: { major: "Db", minor: "C#", other: { Db: "C#", "C#": "Db" } },
  // D# and Eb: we always use "Eb".
  "D#": { major: "Eb", minor: "Eb", other: { Eb: "D#", "D#": "Eb" } },
  Eb: { major: "Eb", minor: "Eb", other: { Eb: "D#", "D#": "Eb" } },
  // F# and Gb: we always use "F#".
  "F#": { major: "F#", minor: "F#", other: { "F#": "Gb", Gb: "F#" } },
  Gb: { major: "F#", minor: "F#", other: { "F#": "Gb", Gb: "F#" } },
  // G# and Ab: major uses "Ab", minor uses "G#".
  "G#": { major: "Ab", minor: "G#", other: { Ab: "G#", "G#": "Ab" } },
  Ab: { major: "Ab", minor: "G#", other: { Ab: "G#", "G#": "Ab" } },
  // A# and Bb: we always use "Bb".
  "A#": { major: "Bb", minor: "Bb", other: { Bb: "A#", "A#": "Bb" } },
  Bb: { major: "Bb", minor: "Bb", other: { Bb: "A#", "A#": "Bb" } },
};

// Checks if the chord ending means "minor" (like "m" or "m7", but not "maj").
function isMinorType(suffix: string) {
  // Make the ending lowercase.
  const lower = suffix.toLowerCase();
  // It's minor if it starts with "m" and is not "maj".
  return lower.startsWith("m") && !lower.startsWith("maj");
}

// Gives the usual name and the other name for a chord.
export function chordNames(chord: string): ChordNames {
  // Split the chord into the note ("C#") and the ending ("m7").
  const match = chord.match(/^([A-G][#b]?)(.*)$/);
  // Look up that note in the table.
  const pair = match ? PAIRS[match[1]] : undefined;
  // If it isn't a known chord or note with two names, give the chord back as it is.
  if (!match || !pair) return { primary: chord, alternate: null };

  // The ending of the chord.
  const suffix = match[2];
  // Pick the usual name for the root, depending on major or minor.
  const root = isMinorType(suffix) ? pair.minor : pair.major;
  // Give the usual name and the other name, both with the ending.
  return { primary: root + suffix, alternate: pair.other[root] + suffix };
}
