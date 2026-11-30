import { getPublicBackendBaseUrl } from "./backendUrl";
import { createNetworkError, type RequestError } from "./request";
import { RetryCancelledError } from "./retryOnWakeup";

// How long we wait for the "is the server alive?" check before giving up.
// A probe is a tiny GET; past this, call the server unreachable rather than
// make the user wait out another hung Render wake.
export const REACHABILITY_PROBE_TIMEOUT_MS = 10_000;

// Message for "the server answered but the upload failed".
export const SERVER_REJECTED_MESSAGE =
  "The server rejected the upload — please try again; if it keeps happening, report it.";
// Message for "the server doesn't answer at all".
export const SERVER_UNREACHABLE_MESSAGE =
  "The server is restarting or unreachable — try again in a minute.";

// Asks the backend's /health URL: "is anyone there?" Returns true if any answer comes back.
// Resolves if anything answers at the backend's origin. A no-cors fetch gets
// an opaque response whether or not CORS headers are present, so it only
// rejects when no HTTP response arrives at all.
// A separate controller so we can cancel on timeout or when the caller cancels.
async function isServerReachable(signal?: AbortSignal): Promise<boolean> {
  // Helper that cancels our own request.
  const controller = new AbortController();
  // If the caller cancels, cancel the probe too.
  const abort = () => controller.abort();
  // If it takes more than 10 seconds, cancel it.
  signal?.addEventListener("abort", abort, { once: true });
  const timeoutId = setTimeout(abort, REACHABILITY_PROBE_TIMEOUT_MS);
  try {
    // no-cors means we don't care about the content, only whether a response arrives at all.
    await fetch(getPublicBackendBaseUrl("/health"), {
      mode: "no-cors",
      cache: "no-store",
      signal: controller.signal,
    });
    // Got any response, so the server is alive.
    return true;
    // The request failed.
  } catch {
    // If it failed because the user cancelled, report that as a cancel, not as "server down".
    if (signal?.aborted) {
      throw new RetryCancelledError();
    }
    // Always clean up the timer and the listener.
    return false;
  } finally {
    clearTimeout(timeoutId);
    signal?.removeEventListener("abort", abort);
  }
}

// A network error only says "no readable answer". This function finds out why, so the user gets better advice.
// A network_error only says the browser got no readable response. Probe
// once to split that into "the server is down/asleep" and "the server is up
// but this request failed" (a response without CORS headers, or the process
// dying mid-upload) -- they call for different advice. Keeps
// code: "network_error" so isWakeupSignature and existing callers still
// treat it the same; anything else is returned untouched.
export async function explainUploadNetworkError(
  error: unknown,
  signal?: AbortSignal,
): Promise<unknown> {
  // Only network errors are checked; any other error is passed along unchanged.
  if ((error as RequestError | null)?.code !== "network_error") {
    return error;
  }
  // Server alive -> "rejected the upload". Server not answering -> "restarting or unreachable".
  return createNetworkError(
    (await isServerReachable(signal)) ? SERVER_REJECTED_MESSAGE : SERVER_UNREACHABLE_MESSAGE,
  );
}
