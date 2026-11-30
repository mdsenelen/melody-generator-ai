// Contracts use zod/mini (zod 4's functional API) rather than the classic
// `import { z } from "zod"`: the classic namespace pulls every locale and
// toJSONSchema into the client bundle (measured: ~+100 KB gzip per page vs
// ~+20 KB with mini).
// Zod checks that data from the server has the shape we expect. This is its small version.
import * as z from "zod/mini";

// The result shape of a progression job.
import { progressionJobResultSchema } from "./progressions";
// The result shape of a variants job.
import { variantsJobResultSchema } from "./variants";

// The async job API (backend/app/jobs/routes.py, jobs/models.py).

// One note: when it starts, when it ends, its pitch and its loudness.
export const noteEventSchema = z.object({
  // When it starts, in seconds.
  start: z.number(),
  // When it ends, in seconds.
  end: z.number(),
  // The pitch (a MIDI number).
  pitch: z.number(),
  // How loud it is.
  velocity: z.number(),
});

// The browser engines that can run the model: webgl, wasm or cpu.
export const tfjsBackendSchema = z.enum(["webgl", "wasm", "cpu"]);

// inference.py _build_transcription_result: MIDI + note events only. Mood /
// key / tempo / chords / histogram come from POST /api/analyze instead.
// The result of a transcription: the MIDI and the notes.
export const transcriptionResultSchema = z.object({
  // How many notes.
  n_notes: z.number(),
  // How long the transcribed audio is.
  duration_sec: z.number(),
  // How long the original audio is.
  source_duration_sec: z.number(),
  // True if the audio was cut short.
  truncated: z.boolean(),
  // The MIDI file, as text (base64).
  midi_b64: z.string(),
  // A WAV file as text, or nothing.
  wav_b64: z.nullable(z.string()),
  // The MIDI file name.
  midi_filename: z.string(),
  // The WAV file name.
  wav_filename: z.string(),
  // Only set by the chunked server path.
  // How many chunks the server used. Only on the server path.
  n_chunks: z.optional(z.number()),
  // The list of notes.
  note_events: z.array(noteEventSchema),
  // Which path produced the result. Optional: jobs persisted before the
  // browser path existed have neither field.
  // Who did the transcription: the browser or the server. Old jobs don't have this.
  transcribed_by: z.optional(z.enum(["browser", "server"])),
  // Which browser engine was used. Old jobs don't have this.
  tfjs_backend: z.optional(tfjsBackendSchema),
});

// jobs/models.py: the internal 'creating' state is reported as 'queued';
// 'expired' is synthesised by GET /transcribe/{id} past DATA_RETENTION_HOURS.
// The status of a job. "expired" is worked out by the server when the job is too old.
export const jobStatusSchema = z.enum(["queued", "processing", "completed", "failed", "expired"]);

// Builds the shape of a job status answer, for any kind of result.
function jobStatusResponseSchema<R extends z.ZodMiniType>(result: R) {
  // The answer has:
  return z.object({
    // The job's id (not empty).
    job_id: z.string().check(z.minLength(1)),
    // The status.
    status: jobStatusSchema,
    // The progress.
    progress: z.number(),
    // The result, or nothing.
    result: z.nullable(result),
    // The error message, or nothing.
    error: z.nullable(z.string()),
    // Allowlisted on the backend (_ALLOWED_WAITING_REASONS). Optional, not
    // just nullable: the 'expired' payload and jobs stored before the field
    // existed don't send it.
    // The reason the job waits, if any. It may be missing.
    waiting_reason: z.optional(z.nullable(z.enum(["warming_up"]))),
  });
}

// The shape of a transcription job's status.
// GET /api/transcribe/{id} and POST /api/transcriptions, for a transcription job.
export const transcribeJobStatusSchema = jobStatusResponseSchema(transcriptionResultSchema);

// The answer when we start a job: only the id and the status.
// POST /api/transcribe: 202 with the new job's id and status only -- no
// progress / result / error (jobs/routes.py create_transcribe_job).
// The shape of that answer.
export const createTranscribeJobResponseSchema = z.object({
  // The job's id (not empty).
  job_id: z.string().check(z.minLength(1)),
  // The status.
  status: jobStatusSchema,
});

// GET /api/transcribe/{id} serves every job kind: generate-variants and
// generate-progression also store their result as a completed job (GP3), and
// the store doesn't tag which kind a job is. Parsing tags it, so the result
// page switches on `kind` instead of probing for keys.
// The result of any kind of job. We try each shape, and add a "kind" label to the one that fits.
export const jobResultSchema = z.union([
  // A variants result gets the label "variants".
  z.pipe(
    variantsJobResultSchema,
    z.transform((data) => ({ kind: "variants" as const, data })),
  ),
  // A progression result gets the label "progression".
  z.pipe(
    progressionJobResultSchema,
    z.transform((data) => ({ kind: "progression" as const, data })),
  ),
  // A transcription result gets the label "transcription".
  z.pipe(
    transcriptionResultSchema,
    z.transform((data) => ({ kind: "transcription" as const, data })),
  ),
]);

// The shape of the status of any kind of job.
export const jobResultStatusSchema = jobStatusResponseSchema(jobResultSchema);

// POST /api/transcriptions body (backend/app/schemas.py
// RegisterTranscriptionRequest). Sent, not parsed: a type is enough.
// What we send to tell the server about a transcription done in the browser. We only send it, so a type is enough.
export type RegisterTranscriptionRequest = {
  // The upload's id, or nothing.
  upload_id: string | null;
  // The file name.
  source_filename: string;
  // How long the audio is.
  source_duration_sec: number;
  // Which browser engine was used.
  tfjs_backend: TfjsBackend;
  // The notes the browser found.
  note_events: NoteEvent[];
};

// The TypeScript types, taken from the schemas above.
export type NoteEvent = z.infer<typeof noteEventSchema>;
export type TfjsBackend = z.infer<typeof tfjsBackendSchema>;
export type TranscriptionResult = z.infer<typeof transcriptionResultSchema>;
export type JobStatus = z.infer<typeof jobStatusSchema>;
export type TranscribeJobStatusResponse = z.infer<typeof transcribeJobStatusSchema>;
export type CreateTranscribeJobResponse = z.infer<typeof createTranscribeJobResponseSchema>;
export type JobResult = z.infer<typeof jobResultSchema>;
export type JobResultStatusResponse = z.infer<typeof jobResultStatusSchema>;
