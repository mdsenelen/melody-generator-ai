// When a failed request is worth repeating, and how long to wait first.
// Pure: no timers, no fetch. Used two ways: as the QueryClient's default
// `retry` / `retryDelay` (app/lib/queryClient.ts), and as the "is the server
// waking up?" test inside retryOnWakeup (app/lib/retryOnWakeup.ts), so both
// agree on what "transient" means.
//
// Errors are recognised structurally (`name`, `status`, `code`), like
// src/domain/errors.ts, so this module imports nothing from app/.

// The check that tells if an error means "cancelled on purpose".
import { isCancellation } from "./errors";

// How long a single attempt gets before it's treated as hung. Render's
// free-tier wake can leave a request with no response at all until its edge
// gives up minutes later -- see app/lib/retryOnWakeup.ts.
// How long one try may take before we say it's hung: 15 seconds.
export const RETRY_ATTEMPT_TIMEOUT_MS = 15_000;
// The first wait before a retry: 2 seconds.
export const RETRY_INITIAL_DELAY_MS = 2_000;
// The longest wait between retries: 10 seconds.
export const RETRY_MAX_DELAY_MS = 10_000;
// Each wait is twice as long as the one before.
export const RETRY_BACKOFF_FACTOR = 2;
// A Render free-tier cold start (~30-60s) plus margin. Bounds how long the UI
// keeps saying "waking up" before it shows the real error.
// The most total time we keep retrying: 90 seconds.
export const RETRY_MAX_TOTAL_MS = 90_000;

/** `code` on an attempt abandoned after RETRY_ATTEMPT_TIMEOUT_MS. */
// The code for "this try hung for too long".
export const HUNG_ATTEMPT_CODE = "attempt_timeout";

// The kinds of failure we tell apart.
export type FailureKind =
  | "transient" // network error, hung attempt, 502/503: the server is (re)starting
  | "cancelled" // the user or a newer run stopped it; never an error to show
  | "contract" // the response didn't match src/domain/contracts; retrying won't fix it
  | "busy" // 429 (HEAVY_WORK_LOCK held, or boot warm-up): has its own UI state
  | "rejected" // any other 4xx: the request itself is wrong
  | "permanent"; // 500 and anything unrecognised

// The extra details an error may carry.
type ErrorFields = {
  // The error's name.
  name?: unknown;
  // The HTTP status (like 503).
  status?: unknown;
  // A short code (like "network_error").
  code?: unknown;
  // How many seconds the server asked us to wait.
  retryAfterSeconds?: unknown;
};

// Reads those details from an error, or gives an empty set if it isn't an object.
function fieldsOf(error: unknown): ErrorFields {
  // If it's an object, use it. Otherwise use an empty object.
  return typeof error === "object" && error !== null ? error : {};
}

// Decides what kind of failure an error is.
export function classifyFailure(error: unknown): FailureKind {
  // If it was cancelled on purpose...
  if (isCancellation(error)) {
    // ...say "cancelled".
    return "cancelled";
  }
  // Read the name, status and code.
  const { name, status, code } = fieldsOf(error);
  // If the answer didn't have the right shape...
  if (name === "ContractError" || code === "contract_error") {
    // ...say "contract".
    return "contract";
  }
  // If it was a network problem, a hung try, or a 502/503...
  if (code === "network_error" || code === HUNG_ATTEMPT_CODE || status === 502 || status === 503) {
    // ...say "transient" (the server is probably restarting).
    return "transient";
  }
  // If the status is 429 (too many requests)...
  if (status === 429) {
    // ...say "busy".
    return "busy";
  }
  // If the status is another 4xx error...
  if (typeof status === "number" && status >= 400 && status < 500) {
    // ...say "rejected". Our request is wrong.
    return "rejected";
  }
  // Anything else is "permanent".
  return "permanent";
}

/** The one definition of "the server is waking up or restarting". */
// True if the server is waking up or restarting.
export function isTransientFailure(error: unknown): boolean {
  // It's true if the failure is "transient".
  return classifyFailure(error) === "transient";
}

/** The wait before retry number `retryIndex` (0-based), ignoring retry-after. */
// How long to wait before retry number "retryIndex".
export function backoffDelayMs(retryIndex: number): number {
  // Double the wait each time, but never more than the maximum.
  return Math.min(RETRY_INITIAL_DELAY_MS * RETRY_BACKOFF_FACTOR ** retryIndex, RETRY_MAX_DELAY_MS);
}

/**
 * TanStack Query's `retryDelay`: `failureCount` is how many attempts failed
 * before this one. A server-sent retry-after wins over the backoff.
 */
// How long TanStack Query waits before the next try.
export function retryDelayMs(failureCount: number, error: unknown): number {
  // Read the wait time the server asked for, if any.
  const { retryAfterSeconds } = fieldsOf(error);
  // If the server asked for a wait...
  if (typeof retryAfterSeconds === "number" && Number.isFinite(retryAfterSeconds)) {
    // ...use it, but keep it between 0 and the maximum.
    return Math.min(Math.max(0, retryAfterSeconds * 1000), RETRY_MAX_TOTAL_MS);
  }
  // Otherwise use the normal waiting time.
  return backoffDelayMs(failureCount);
}

/**
 * TanStack Query's `retry`: only transient failures, and only while the
 * backoff waited so far plus the next one stays inside RETRY_MAX_TOTAL_MS --
 * the same budget retryOnWakeup enforces with a clock.
 */
// Decides if we should try again.
export function shouldRetry(failureCount: number, error: unknown): boolean {
  // If the failure isn't transient...
  if (!isTransientFailure(error)) {
    // ...don't retry.
    return false;
  }
  // The total time we have waited so far.
  let waited = 0;
  // Add up all the waits so far, plus the next one.
  for (let index = 0; index <= failureCount; index += 1) {
    // Add this wait.
    waited += backoffDelayMs(index);
  }
  // Retry only while the total stays under the limit.
  return waited < RETRY_MAX_TOTAL_MS;
}

/**
 * True while a query is retrying after a transient failure: the moment to
 * say "waking the server" instead of flashing an error.
 */
// Tells if a query is retrying after a transient failure right now.
export function isRetryingTransient(query: {
  // Is it fetching, paused or idle?
  fetchStatus: "fetching" | "paused" | "idle";
  // How many tries have failed.
  failureCount: number;
  // Why the last try failed.
  failureReason: unknown;
}): boolean {
  // It's true if...
  return (
    // ...it is fetching now...
    query.fetchStatus === "fetching" &&
    // ...and has failed before...
    query.failureCount > 0 &&
    // ...and the failure was transient.
    isTransientFailure(query.failureReason)
  );
}
