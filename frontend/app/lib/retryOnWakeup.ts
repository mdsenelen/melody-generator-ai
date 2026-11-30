// Our retry rules from the domain: the wait time, the "is it transient?" check and the limits.
import {
  backoffDelayMs,
  isTransientFailure,
  RETRY_ATTEMPT_TIMEOUT_MS,
  RETRY_MAX_TOTAL_MS,
} from "../../src/domain/retryPolicy";

// The timing constants live in src/domain/retryPolicy.ts, shared with the
// QueryClient's retry policy. RETRY_ATTEMPT_TIMEOUT_MS: how long a single
// attempt gets before we treat it as hung and move on. Measured against the
// deployed Render free-tier backend: a healthy response (warm or a normal
// cold start) lands in low single-digit seconds -- see CLAUDE.md's
// "poisoned floor" section. But Render's own hibernate-wake path can also
// fail silently: a request can sit with no response at all (confirmed live
// -- see docs/PROGRESS.md) until Render's edge itself gives up and returns a
// bare 503 with no CORS headers, which the browser then hides behind an
// opaque network error. Without a per-attempt timeout, retryOnWakeup would
// never even get a chance to retry: the very first attempt could hang for
// that entire multi-minute window before `fn` ever rejects.
// RETRY_MAX_TOTAL_MS: target budget for a Render free-tier cold start
// (~30-60s) plus margin. A hibernate-wake failure can take much longer than
// this in the worst case; this bound exists so the UI doesn't hang
// indefinitely, not to guarantee recovery from every possible outage.
// We pass those limits on, so other files can use them from here.
export {
  RETRY_ATTEMPT_TIMEOUT_MS,
  RETRY_INITIAL_DELAY_MS,
  RETRY_MAX_DELAY_MS,
  RETRY_MAX_TOTAL_MS,
} from "../../src/domain/retryPolicy";

// The error for "the retry was cancelled".
export class RetryCancelledError extends Error {
  // Set up the error.
  constructor() {
    // Its message.
    super("Cancelled");
    // Give it a name, so other code can recognise it.
    this.name = "RetryCancelledError";
  }
}

// A network/CORS-opaque error, a hung attempt, or a bare 502/503. One
// definition, shared with the QueryClient's retry policy.
// "The server is waking up" means: a network error, a hung try, or a 502/503.
export const isWakeupSignature = isTransientFailure;

// Abortable so a cancellation mid-backoff rejects immediately instead of
// waiting out the rest of the delay.
// Waits some time, but stops at once if it is cancelled.
function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  // It returns a promise that finishes after the wait.
  return new Promise((resolve, reject) => {
    // If it's already cancelled...
    if (signal?.aborted) {
      // ...stop with the cancel error...
      reject(new RetryCancelledError());
      // ...and leave.
      return;
    }
    // Start the timer.
    const timeoutId = setTimeout(resolve, ms);
    // If the cancel signal fires...
    signal?.addEventListener(
      // ...(only listen once)...
      "abort",
      () => {
        // ...stop the timer...
        clearTimeout(timeoutId);
        // ...and stop with the cancel error.
        reject(new RetryCancelledError());
      },
      { once: true },
    );
  });
}

// Retries `fn` with bounded exponential backoff while it keeps failing with
// the "server is waking up" signature (a network/CORS-opaque error, a bare
// 502/503, or an attempt that never settles at all) -- covers a Render
// free-tier cold start without surfacing the scary red error for what's
// actually a normal (if slow) startup. Any other error is rethrown
// immediately, and so is the last error once the retry budget runs out.
//
// `fn` receives a per-attempt AbortSignal (aborted on that attempt's own
// timeout, or immediately if the caller's `signal` aborts) so callers can
// thread it into their own fetch call -- every attempt is cancellable, not
// just the wait between them.
//
// The defaults suit a small request. Never wrap a large upload body in this:
// the per-attempt timeout covers the whole request, so a slow upload gets
// aborted and re-sent from zero -- use uploadWhenAwake instead.
// Runs a function again and again while the server is waking up, waiting a bit longer each time.
export async function retryOnWakeup<T>(
  // The function to try. It gets a signal that cancels that try.
  fn: (signal: AbortSignal) => Promise<T>,
  // The options:
  options: {
    // A signal to cancel everything.
    signal?: AbortSignal;
    // A function called each time we retry.
    onRetrying?: (elapsedMs: number) => void;
    // How long one try may take.
    attemptTimeoutMs?: number;
    // How long we keep retrying in total.
    maxTotalMs?: number;
  } = {},
): Promise<T> {
  // Take the options apart, with defaults.
  const {
    signal,
    attemptTimeoutMs = RETRY_ATTEMPT_TIMEOUT_MS,
    maxTotalMs = RETRY_MAX_TOTAL_MS,
  } = options;
  // If it's already cancelled...
  if (signal?.aborted) {
    // ...stop with the cancel error.
    throw new RetryCancelledError();
  }

  // When we started.
  const startedAt = Date.now();
  // The time when we stop trying.
  const deadline = startedAt + maxTotalMs;
  // How many retries so far.
  let retryIndex = 0;

  // Repeat until we return or throw.
  while (true) {
    // A controller that can cancel this try.
    const attemptController = new AbortController();
    // A function that cancels this try.
    const abortAttempt = () => attemptController.abort();
    // If the caller cancels, cancel this try too.
    signal?.addEventListener("abort", abortAttempt);
    // Cancel this try if it takes too long.
    const timeoutId = setTimeout(abortAttempt, attemptTimeoutMs);

    // Run the function.
    try {
      // Try it and give back the answer if it works.
      return await fn(attemptController.signal);
      // If it fails...
    } catch (error) {
      // ...and the caller cancelled...
      if (signal?.aborted) {
        // ...stop with the cancel error.
        throw new RetryCancelledError();
      }
      // Did this try hang? (Was it cancelled by our timer?)
      const hung = attemptController.signal.aborted;
      // If it didn't hang and isn't a "server waking up" error...
      if (!hung && !isWakeupSignature(error)) {
        // ...pass the error on.
        throw error;
      }
      // How long to wait before the next try.
      const delay = backoffDelayMs(retryIndex);
      // If waiting would go past the deadline...
      if (Date.now() + delay >= deadline) {
        // ...give up and pass the error on.
        throw error;
      }
      // Tell the caller we're retrying, and how long it took so far.
      options.onRetrying?.(Date.now() - startedAt);
      // Wait.
      await sleep(delay, signal);
      // Count the retry.
      retryIndex += 1;
      // At the end of each try...
    } finally {
      // ...stop the timer...
      clearTimeout(timeoutId);
      // ...and stop listening for the caller's cancel.
      signal?.removeEventListener("abort", abortAttempt);
    }
  }
}
