// A helper that explains an upload network error in friendly words.
import { explainUploadNetworkError } from "./explainUploadNetworkError";
// A helper that spots a "server was waking up" error, and the error for "cancelled".
import { isWakeupSignature, RetryCancelledError } from "./retryOnWakeup";
// The type of the upload answer.
import type { UploadResponse } from "../../src/domain/contracts/upload";
// The function that uploads a file.
import { uploadFile } from "./upload";
// The function that waits for the server to wake up.
import { waitForBackend } from "./waitForBackend";

// The two phases: waking the server, or uploading.
export type UploadPhase = "waking" | "uploading";

// Pass along the message about waking the server.
export { WAKING_STATUS_MESSAGE } from "../../src/domain/statusCopy";

// A second wake-then-upload cycle covers a server that answered /health and
// then restarted (or OOM'd) mid-upload. More than that re-sends a large body
// over and over for what is probably a real outage.
// We try to wake and upload at most 2 times.
const MAX_CYCLES = 2;

// Wakes the backend with a cheap /health poll, then sends the upload once,
// with no per-attempt timeout -- a 50MB body on an ordinary connection can
// take well over a minute to send, and aborting it only restarts it from
// zero. Still cancellable through the caller's `signal`.
// Wakes the server, then uploads the file once.
export async function uploadWhenAwake(
  // The file to upload.
  file: File,
  // Optional: a signal to cancel, and a function that reports the phase.
  options: { signal?: AbortSignal; onPhase?: (phase: UploadPhase) => void } = {},
): Promise<UploadResponse> {
  // Take those options apart.
  const { signal, onPhase } = options;

  // Repeat, at most twice.
  for (let cycle = 1; ; cycle++) {
    // First, try to wake the server...
    try {
      // ...with the "waking" message while we wait.
      await waitForBackend({ signal, onWaiting: () => onPhase?.("waking") });
      // If waking fails...
    } catch (error) {
      // ...and the user cancelled...
      if (error instanceof RetryCancelledError) {
        // ...pass the cancel on.
        throw error;
      }
      // ...otherwise explain the network error in friendly words.
      throw await explainUploadNetworkError(error, signal);
    }
    // Tell the page we're now uploading.
    onPhase?.("uploading");
    // Try to upload the file...
    try {
      // ...and give back the answer if it works.
      return await uploadFile(file, { signal });
      // If the upload fails...
    } catch (error) {
      // ...and the user cancelled...
      if (signal?.aborted) {
        // ...throw the cancel error.
        throw new RetryCancelledError();
      }
      // If we've used both tries, or it wasn't a "server was waking" error...
      if (cycle >= MAX_CYCLES || !isWakeupSignature(error)) {
        // ...explain the network error in friendly words.
        throw await explainUploadNetworkError(error, signal);
      }
    }
  }
}
