// The default time one try may take.
import { RETRY_ATTEMPT_TIMEOUT_MS } from "../../src/domain/retryPolicy";
// The function that makes the "this try hung" error.
import { createHungAttemptError } from "./request";

/**
 * Runs one attempt of a small request with its own deadline. `fn` gets a
 * signal that aborts when the caller's `signal` does, or when the attempt
 * runs past `timeoutMs`; the latter rejects with a hung-attempt error, which
 * the retry policy treats as transient (Render's wake can leave a request
 * unanswered for minutes). A caller abort rejects with whatever fetch threw.
 */
// Runs one try with its own time limit.
export async function withAttemptTimeout<T>(
  // The function to run, and the options.
  fn: (signal: AbortSignal) => Promise<T>,
  { signal, timeoutMs = RETRY_ATTEMPT_TIMEOUT_MS }: { signal?: AbortSignal; timeoutMs?: number },
): Promise<T> {
  // A controller that can cancel this try.
  const controller = new AbortController();
  // A function that cancels the try if the caller cancels.
  const abortFromCaller = () => controller.abort(signal?.reason);
  // If the caller already cancelled...
  if (signal?.aborted) {
    // ...cancel now.
    abortFromCaller();
    // Otherwise...
  } else {
    // ...cancel when the caller cancels later.
    signal?.addEventListener("abort", abortFromCaller, { once: true });
  }
  // A flag that says if we timed out.
  let timedOut = false;
  // Start a timer.
  const timeoutId = setTimeout(() => {
    // When it ends, remember that we timed out...
    timedOut = true;
    // ...and cancel the try.
    controller.abort();
    // The time limit.
  }, timeoutMs);

  // Now run the function.
  try {
    // Run it and give back its answer.
    return await fn(controller.signal);
    // If it fails...
  } catch (error) {
    // ...and it was our timeout (not the caller's cancel)...
    if (timedOut && !signal?.aborted) {
      // ...say that the try hung.
      throw createHungAttemptError();
    }
    // Otherwise pass the original error on.
    throw error;
    // At the end, always...
  } finally {
    // ...stop the timer...
    clearTimeout(timeoutId);
    // ...and stop listening for the caller's cancel.
    signal?.removeEventListener("abort", abortFromCaller);
  }
}
