import {
  progressionsResponseSchema,
  renderProgressionResponseSchema,
  type Progression,
  type RenderProgressionRequest,
  type RenderProgressionResponse,
} from "../../src/domain/contracts/progressions";
import { requestJson } from "./request";

// The browser never calls the backend directly here; it calls our own Next.js routes, which forward the request.
// Both go through the same-origin Next.js proxy routes (app/api/*).

// Get the list of ready-made chord progressions.
/** GET /api/progressions: the curated chord-progression library. */
// It takes an AbortSignal so the caller can cancel the request.
export async function fetchProgressions(options: { signal: AbortSignal }): Promise<Progression[]> {
  // requestJson fetches, checks the content type and validates the answer with the schema.
  const data = await requestJson("/api/progressions", progressionsResponseSchema, {
    expectedContentType: "application/json",
    signal: options.signal,
  });
  // We return only the list, not the whole response object.
  return data.progressions;
}

// Ask the backend to turn one progression into audio and MIDI.
/** POST /api/generate-progression: renders a progression to audio + MIDI. */
export async function renderProgression(
  request: RenderProgressionRequest,
  options: { signal: AbortSignal },
): Promise<RenderProgressionResponse> {
  // Send the request as JSON with POST.
  const data = await requestJson("/api/generate-progression", renderProgressionResponseSchema, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(request),
    expectedContentType: "application/json",
    signal: options.signal,
  });
  // If the server answered without audio, treat it as a failure so the UI shows an error.
  if (!data.audio_b64) {
    throw new Error("Could not render progression");
  }
  return data;
}
