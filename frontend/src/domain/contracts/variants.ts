// Zod checks that data from the server has the shape we expect. This is its small version.
import * as z from "zod/mini";

// The mood shape from the analysis file.
import { moodLabelSchema } from "./analysis";

// One generated variant (backend/app/inference.py _variant_entry). MIDI only:
// the browser synthesises playback, so the wav_* keys are kept but empty.
// One generated melody variant.
export const variantSchema = z.object({
  // Its number in the list.
  index: z.number(),
  // The temperature used to make it.
  temperature: z.number(),
  // The MIDI file, as text (base64).
  midi_b64: z.string(),
  // The MIDI file name.
  midi_filename: z.string(),
  // The path to download the MIDI.
  midi_download_path: z.string(),
  // A WAV, or nothing. We play the sound in the browser, so this is empty.
  wav_b64: z.nullable(z.string()),
  // The WAV file name (empty).
  wav_filename: z.string(),
  // The path to download the WAV (empty).
  wav_download_path: z.string(),
});

// The status of one model file.
const checkpointStatusSchema = z.object({
  // Where it is.
  path: z.string(),
  // Whether it exists.
  exists: z.boolean(),
  // Its size in MB.
  size_mb: z.number(),
  // Whether it's loaded.
  loaded: z.boolean(),
});

// backend/app/inference.py _variant_model_status.
// The status of the model.
export const modelStatusSchema = z.object({
  // The CVAE file.
  cvae: checkpointStatusSchema,
  // The PPO file.
  iddm_ppo: checkpointStatusSchema,
  // The device the model runs on (like "cpu").
  device: z.string(),
  // The loading error, if there is one.
  load_error: z.nullable(z.string()),
  // Whether FluidSynth (a sound maker) is available.
  fluidsynth_available: z.boolean(),
});

// generate_iddm_variants' return value, which is also what a variants job
// stores as its result (jobs/service.create_completed_job).
// The whole result of a variants job.
export const variantsJobResultSchema = z.object({
  // How many variants.
  n_variants: z.number(),
  // The temperatures used.
  temperatures: z.array(z.number()),
  // The mood as a number.
  mood_idx: z.number(),
  // The mood as a word.
  mood_label: moodLabelSchema,
  // The status of the model.
  model_status: modelStatusSchema,
  // The list of variants.
  variants: z.array(variantSchema),
});

// POST /api/generate-variants: the result plus the job id it was stored
// under, for the shareable /result/{job_id} link.
// The answer when we ask for variants: the result plus the id of the saved job.
export const variantsResponseSchema = z.extend(variantsJobResultSchema, {
  // The id of the saved job (not empty).
  job_id: z.string().check(z.minLength(1)),
});

// The TypeScript types, taken from the schemas above.
export type Variant = z.infer<typeof variantSchema>;
export type VariantsJobResult = z.infer<typeof variantsJobResultSchema>;
export type VariantsResponse = z.infer<typeof variantsResponseSchema>;
