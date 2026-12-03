// The function that gives the backend's address.
import { getPublicBackendBaseUrl } from "./backendUrl";
// The helpers for network errors and their type.
import { createNetworkError, type RequestError } from "./request";
// The function that retries while the server wakes up.
import { retryOnWakeup } from "./retryOnWakeup";

// A GET /health is tiny, so a ping that hasn't answered in this long is hung
// -- move on to the next one rather than waiting out Render's edge timeout.
// One /health ping may take up to 12 seconds, then we try again.
export const WAIT_ATTEMPT_TIMEOUT_MS = 12_000;
// Render's free-tier hibernate-wake can hang for several minutes before its
// edge gives up with a bare, CORS-less 503 (confirmed live -- see commit
// 6ba17de / docs/PROGRESS.md). Cover that observed window; beyond it, the
// server is more likely down than slow.
// We keep trying for up to 4 minutes (240 seconds).
export const WAIT_MAX_TOTAL_MS = 240_000;

// Sends one "are you awake?" request.
async function pingHealth(signal: AbortSignal): Promise<void> {
  // The answer.
  let response: Response;
  // Try to send it.
  try {
    // Ask the server's /health page. We don't use the cache.
    response = await fetch(getPublicBackendBaseUrl("/health"), { signal, cache: "no-store" });
    // If it fails (no connection, or too slow)...
  } catch {
    // A TypeError (unreachable / CORS-opaque) or this ping's own timeout.
    // Both mean "not awake yet"; report them uniformly so the last error
    // surfaced on budget exhaustion is the actionable network message, not
    // a raw AbortError. A caller abort is handled by retryOnWakeup itself.
    // ...we say "network error", so the retry code tries again.
    throw createNetworkError();
  }
  // Any other answer, even an error, means the server is awake.
  // Any other answer -- even a 500 -- means the process is up and serving.
  // If the answer is 502 or 503, the server is still starting...
  if (response.status === 502 || response.status === 503) {
    // ...so we make an error...
    const error = new Error(`Request failed (${response.status})`) as RequestError;
    // ...with the status...
    error.status = response.status;
    // ...and throw it, so we try again.
    throw error;
  }
}

// Resolves once the backend answers /health, polling with retryOnWakeup's
// bounded backoff. Lets a caller wake the server with a cheap request before
// committing a large upload body to it. `onWaiting` fires each time a ping
// fails, i.e. only when the server really is asleep -- a warm server never
// triggers it.
// Waits until the backend answers /health, trying again and again.
export function waitForBackend(
  // The optional settings: a signal to cancel, and a function called on each failed ping.
  options: { signal?: AbortSignal; onWaiting?: (elapsedMs: number) => void } = {},
): Promise<void> {
  // Retry the ping with our retry tool.
  return retryOnWakeup(pingHealth, {
    // Pass the cancel signal.
    signal: options.signal,
    // Call "onWaiting" on each failed try.
    onRetrying: options.onWaiting,
    // One ping may take up to 12 seconds.
    attemptTimeoutMs: WAIT_ATTEMPT_TIMEOUT_MS,
    // We stop after 4 minutes.
    maxTotalMs: WAIT_MAX_TOTAL_MS,
  });
}
