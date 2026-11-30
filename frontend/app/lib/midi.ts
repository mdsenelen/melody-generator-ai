// A library that reads MIDI files.
import { Midi } from "@tonejs/midi";

// Parsing helpers for the base64 MIDI the generation endpoints return. Pure and
// framework-free -- the Tone.js playback lifecycle lives in
// hooks/use-midi-player.ts, this file just turns bytes into a note list.

// One note, in the simple form the player needs.
export type PlayableNote = {
  /** Scientific pitch name, e.g. "C4" -- what Tone's synths accept. */
  name: string;
  /** Seconds from the start of the piece. */
  time: number;
  /** Seconds. */
  duration: number;
  /** 0..1. */
  velocity: number;
};

// The result of reading a MIDI file: all notes plus the total length.
export type ParsedMidi = {
  notes: PlayableNote[];
  durationSec: number;
};

// A special error so callers can tell "bad MIDI file" apart from other errors.
export class MidiParseError extends Error {
  constructor(message = "Could not read this MIDI data") {
    super(message);
    this.name = "MidiParseError";
  }
}

// Base64 is text; the MIDI reader needs raw bytes. This converts one into the other.
export function base64ToArrayBuffer(b64: string): ArrayBuffer {
  // atob decodes the base64 text into a string where each character is one byte.
  const binary = atob(b64);
  // Make a byte array of the same length.
  const bytes = new Uint8Array(binary.length);
  // Copy each character's code into the array.
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes.buffer;
}

// Read the base64 MIDI and return a sorted list of notes plus the duration.
export function parseMidi(b64: string): ParsedMidi {
  // The parsed MIDI object.
  let midi: Midi;
  try {
    // Decode the text to bytes and let the library parse them.
    midi = new Midi(new Uint8Array(base64ToArrayBuffer(b64)));
  } catch (error) {
    // If parsing fails, throw our own error type with a readable message.
    throw new MidiParseError(
      error instanceof Error ? `Could not read this MIDI data: ${error.message}` : undefined,
    );
  }

  // Gather the notes of all tracks (a drum track would be included too), keep only the fields we need.
  const notes: PlayableNote[] = midi.tracks
    .flatMap((track) => track.notes)
    .map((note) => ({
      name: note.name,
      time: note.time,
      duration: note.duration,
      velocity: note.velocity,
    }))
    // Sort by start time so playback goes in order.
    .sort((a, b) => a.time - b.time);

  return {
    notes,
    // If there are no notes the duration is 0, otherwise we use the MIDI's own length.
    durationSec: notes.length > 0 ? midi.duration : 0,
  };
}
