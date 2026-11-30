import type { TfjsBackend } from "../../src/domain/contracts/job";

// Where the transcription ran: in the user's browser or on our server.
export type TranscribePath = "browser" | "server";

// Builds one log line when a transcription finishes, so we can see how long it took without opening the profiler.
// One console line per finished transcription, so a real run (local or
// prod) gives pick -> "Transcription ready" time without DevTools
// profiling, e.g. "[transcribe] path=browser backend=webgl notes=812
// elapsed=24.3s". backend is the TF.js backend that ran in the browser;
// "none" on the server path, which doesn't report its runtime.
export function formatTranscribeLog({
  path,
  backend,
  notes,
  elapsedMs,
}: {
  path: TranscribePath;
  // The TF.js backend used in the browser (webgl, wasm, cpu), or null on the server path.
  backend: TfjsBackend | null;
  notes: number;
  elapsedMs: number;
}): string {
  // Milliseconds to seconds, with one decimal.
  const elapsedSec = (elapsedMs / 1000).toFixed(1);
  // Put it all in one readable line. The server path doesn't tell us its backend, so we print "none".
  return `[transcribe] path=${path} backend=${backend ?? "none"} notes=${notes} elapsed=${elapsedSec}s`;
}
