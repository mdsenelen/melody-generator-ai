// Zod checks that data from the server has the shape we expect. This is its small version.
import * as z from "zod/mini";

// backend/app/model/tokens.py MOOD_LABELS. Strict: MoodBadge styles exactly these.
// The three moods the server can send. Nothing else is allowed.
export const moodLabelSchema = z.enum(["happy", "sad", "neutral"]);
// The TypeScript type of a mood, taken from the list above.
export type MoodLabel = z.infer<typeof moodLabelSchema>;

// POST /api/analyze body (backend/app/schemas.py AnalyzeRequest). Omitted
// bounds mean "from the start" / "to the end".
// What we send to ask for an analysis: the job id, and optionally where the part starts and ends.
export type AnalyzeClipRequest = {
  // The id of the finished job.
  job_id: string;
  // Where the part starts, in seconds. If missing, from the start.
  clip_start_sec?: number;
  // Where the part ends, in seconds. If missing, until the end.
  clip_end_sec?: number;
};

// POST /api/analyze response (backend/app/inference.py analyze_clip): mood /
// key / tempo / chords / pitch histogram for one clip window of a completed
// transcription, computed from its stored note events.
// What the server answers for an analysis. If the answer has another shape, we reject it.
export const clipAnalysisSchema = z.object({
  // The tempo, in beats per minute.
  tempo_bpm: z.number(),
  // The average pitch (a MIDI number).
  average_pitch: z.number(),
  // The mood as a number.
  mood_idx: z.number(),
  // The mood as a word.
  mood_label: moodLabelSchema,
  // The key, like "C major".
  key: z.string(),
  // How many notes there are for each of the 12 note names.
  pitch_histogram: z.array(z.number()),
  // The chords found.
  detected_chords: z.array(z.string()),
  // How many notes were analysed.
  n_notes: z.number(),
  // The start of the part, in seconds.
  clip_start_sec: z.number(),
  // The end of the part, in seconds.
  clip_end_sec: z.number(),
});

// The TypeScript type of an analysis, taken from the schema.
export type ClipAnalysis = z.infer<typeof clipAnalysisSchema>;
