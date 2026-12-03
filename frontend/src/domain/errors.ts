// Every failure the audio → melody pipeline can show, in the user's terms.
// Framework-free: no React, no fetch. Errors from app/lib are recognised
// structurally (by `name`, `status`, `code`) so the domain doesn't import them.

// All the kinds of problems the user can see.
export type DomainErrorCode =
  | "invalid_input" // the user's input can't be used as-is; retrying won't help
  | "busy" // HEAVY_WORK_LOCK held by another heavy audio task (429)
  | "warming_up" // boot warm-up grace window, also a 429 (x-error-code tells it apart)
  | "restarting" // 502/503/network failure: the free-tier instance restarting
  | "job_lost" // a transcription job lost to a restart
  | "failed";

// One problem, in a form we can show: a code, a message, and whether trying again can help.
export type DomainError = {
  // The kind of problem.
  code: DomainErrorCode;
  // The message to show.
  message: string;
  // True if trying again may work.
  retryable: boolean;
  // How many seconds to wait before trying again, if the server told us.
  retryAfterSeconds?: number;
};

// The message we show after the server restarted.
export const RESTARTED_MESSAGE =
  "The server restarted. Your clip wasn't lost — try again in a moment.";

// The extra details an error may carry: a status number, a code, and a wait time.
type RequestErrorFields = { status?: number; code?: string; retryAfterSeconds?: number };

// Gets the message from an error, or uses the fallback text.
function messageOf(error: unknown, fallback: string): string {
  // If it's a real Error, use its message. Otherwise use the fallback.
  return error instanceof Error ? error.message : fallback;
}

// Makes the error for "your input can't be used". Trying again won't help.
export function invalidInput(message: string): DomainError {
  // Build the error.
  return { code: "invalid_input", message, retryable: false };
}

// Makes the general "something failed" error. Trying again may help.
export function failed(message: string): DomainError {
  // Build the error.
  return { code: "failed", message, retryable: true };
}

/** Classifies a failed generate-variants request (see app/lib/request.ts). */
// Turns an error from the "generate variants" request into one of our error kinds.
export function toGenerationError(
  error: unknown,
  fallback = "Variant generation failed",
): DomainError {
  // If it isn't even an Error object...
  if (!(error instanceof Error)) {
    // ...give the general error.
    return failed(fallback);
  }
  // Read the extra details from the error.
  const { status, code, retryAfterSeconds } = error as Error & RequestErrorFields;
  // If the server says it is warming up...
  if (code === "warming_up") {
    // ...say so. The user may try again.
    return { code: "warming_up", message: error.message, retryable: true, retryAfterSeconds };
  }
  // If the server says "too many requests"...
  if (status === 429) {
    // ...say the server is busy. The user may try again.
    return { code: "busy", message: error.message, retryable: true, retryAfterSeconds };
  }
  // If it was a network problem or a 502/503 error...
  if (code === "network_error" || status === 502 || status === 503) {
    // ...say the server restarted. The user may try again.
    return { code: "restarting", message: RESTARTED_MESSAGE, retryable: true };
  }
  // Otherwise, use the general error with the error's message.
  return failed(error.message);
}

/**
 * Classifies a failed transcription. Unlike generation, the raw message is
 * kept for every failure: /analyse has always shown it verbatim.
 */
// Turns an error from the transcription into one of our error kinds.
export function toTranscriptionError(
  error: unknown,
  fallback = "Transcription failed",
): DomainError {
  // If the job was lost because the server restarted...
  if (error instanceof Error && error.name === "TranscribeJobLostError") {
    // ...say so. The user may try again.
    return { code: "job_lost", message: error.message, retryable: true };
  }
  // Otherwise, use the general error with the message.
  return failed(messageOf(error, fallback));
}

// The names of errors that mean "stopped on purpose", not "failed".
const CANCELLATION_NAMES = new Set([
  "RetryCancelledError",
  "TranscribeJobSupersededError",
  "AbortError",
]);

/**
 * True when a run stopped because it was cancelled (new clip, page left),
 * not because something failed. Cancelling the browser path terminates the
 * worker and rejects with a plain AbortError, as does an aborted fetch.
 * Checked by name, not `instanceof DOMException`: the AbortError can come
 * from another realm (a worker, or Node's fetch under test).
 */
// Tells if the error means the run was cancelled on purpose.
export function isCancellation(error: unknown): boolean {
  // If it isn't an object with a name...
  if (typeof error !== "object" || error === null || !("name" in error)) {
    // ...it isn't a cancellation.
    return false;
  }
  // It is, if its name is one of the cancellation names.
  return typeof error.name === "string" && CANCELLATION_NAMES.has(error.name);
}
