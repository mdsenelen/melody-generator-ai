import {
  clipAnalysisSchema,
  type AnalyzeClipRequest,
  type ClipAnalysis,
  // The shape of the answer and the request.
} from "../../src/domain/contracts/analysis";
// The function that gives the backend's address.
import { getPublicBackendApiUrl } from "./backendUrl";
// The function that sends a request and checks the answer.
import { requestJson } from "./request";

// POST /api/analyze -- mood / key / tempo / chords / pitch histogram for a
// clip window of a completed transcribe job, computed from its stored note
// events (no audio, no Basic Pitch). Re-runnable against any window.
// Asks the server to analyse a part of a finished job.
export async function analyzeClip(
  request: AnalyzeClipRequest,
  init: { signal: AbortSignal },
): Promise<ClipAnalysis> {
  // Send the request to /analyze and check the answer.
  return requestJson(getPublicBackendApiUrl("/analyze"), clipAnalysisSchema, {
    // Use the POST method.
    method: "POST",
    // We send JSON.
    headers: { "content-type": "application/json" },
    // The body is the request, as JSON text.
    body: JSON.stringify(request),
    // We expect JSON back.
    expectedContentType: "application/json",
    // The cancel signal.
    signal: init.signal,
  });
}
