// Zod checks that data from the server has the shape we expect. This is its small version.
import * as z from "zod/mini";

// One entry of GET /api/progressions (backend/app/data/progressions.json,
// or inference.py's _PRESET_PROGRESSIONS_FALLBACK).
// One chord progression from the server's list.
export const progressionSchema = z.object({
  // Its id.
  id: z.string(),
  // Its name.
  name: z.string(),
  // Its music style.
  genre: z.string(),
  // Where it came from.
  source: z.string(),
  // The chords, as a list of names.
  chords: z.array(z.string()),
  // The song title, if it comes from a song.
  song_title: z.nullable(z.string()),
  // The artist, if it comes from a song.
  artist: z.nullable(z.string()),
  // The year, if it comes from a song.
  year: z.nullable(z.number()),
});

// The shape of the answer that lists all progressions.
export const progressionsResponseSchema = z.object({
  // A list of progressions.
  progressions: z.array(progressionSchema),
});

// POST /api/generate-progression body (backend/app/schemas.py
// GenerateProgressionRequest).
// What we send to ask for a progression to be played.
export type RenderProgressionRequest = {
  // The chords.
  progression: string[];
  // The tempo.
  bpm: number;
  // The instrument number.
  instrument: number;
};

// inference.py _generate_progression_payload, as a progression job stores it
// (jobs/service.create_completed_job) and the result page reads it.
// The result of a progression job, as stored and shown on the result page.
export const progressionJobResultSchema = z.object({
  // The chords.
  progression: z.array(z.string()),
  // The tempo.
  bpm: z.number(),
  // The instrument.
  instrument: z.number(),
  // The MIDI file, as text (base64).
  midi_b64: z.string(),
  // The MIDI file name.
  midi_filename: z.string(),
  // The path to download the MIDI.
  midi_download_path: z.string(),
  // The WAV file, as text (base64).
  wav_b64: z.string(),
  // The WAV file name.
  wav_filename: z.string(),
  // The path to download the WAV.
  wav_download_path: z.string(),
  // The chords found.
  detected_chords: z.array(z.string()),
});

// POST /api/generate-progression response: the same payload plus job_id.
// Only what ChordGraph reads is required.
// The server's answer when we ask for a progression to be played. We only ask for what the screen needs.
export const renderProgressionResponseSchema = z.object({
  // The sound, as text (base64).
  audio_b64: z.string(),
  // The MIDI file, as text (base64).
  midi_b64: z.string(),
  // The MIDI file name.
  midi_filename: z.string(),
  // The path to download the MIDI.
  midi_download_path: z.string(),
  // The WAV file name.
  wav_filename: z.string(),
  // The path to download the WAV.
  wav_download_path: z.string(),
  // The tempo.
  bpm: z.number(),
  // The instrument.
  instrument: z.number(),
  // The id of the saved job (not empty).
  job_id: z.string().check(z.minLength(1)),
});

// The TypeScript types, taken from the schemas above.
export type Progression = z.infer<typeof progressionSchema>;
export type ProgressionsResponse = z.infer<typeof progressionsResponseSchema>;
export type ProgressionJobResult = z.infer<typeof progressionJobResultSchema>;
export type RenderProgressionResponse = z.infer<typeof renderProgressionResponseSchema>;
