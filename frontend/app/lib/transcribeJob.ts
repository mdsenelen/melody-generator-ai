// The shapes of the answers and the requests for jobs.
import {
  createTranscribeJobResponseSchema,
  jobResultStatusSchema,
  transcribeJobStatusSchema,
  type CreateTranscribeJobResponse,
  type JobResultStatusResponse,
  type RegisterTranscriptionRequest,
  type TranscribeJobStatusResponse,
  type TranscriptionResult,
} from "../../src/domain/contracts/job";
// The rule that tells what kind of failure an error is.
import { classifyFailure } from "../../src/domain/retryPolicy";
// The helper that stops a try that takes too long.
import { withAttemptTimeout } from "./attemptTimeout";
// The function that gives the backend's address.
import { getPublicBackendApiUrl } from "./backendUrl";
// The function that sends a request and checks the answer.
import { requestJson, type RequestError } from "./request";

// The shapes of the answers live in the domain contracts.
// Response shapes live in src/domain/contracts/job.ts and are parsed there.

// Bypasses the Next.js /api proxy (same reasoning as uploadFile in
// lib/upload.ts): the file-upload fallback path below carries the full
// audio file, which can exceed Vercel's ~4.5MB serverless function body
// limit.
//
// `uploaded` lets the caller reference a file already stored via
// POST /api/upload instead of sending the same bytes again -- by the time
// page.tsx calls this, the file has always already been uploaded, so this
// is the path actually taken in practice. `file` is only sent directly
// when no prior upload reference exists.
// Starts a transcription job on the server.
export async function createTranscribeJob(
  // The file (only used if there's no earlier upload).
  file: File,
  // An earlier upload, if there is one.
  uploaded?: { id: string; filename: string } | null,
  // The options.
  options: { signal?: AbortSignal } = {},
): Promise<CreateTranscribeJobResponse> {
  // Make a form to carry the data.
  const formData = new FormData();
  // If we already uploaded the file...
  if (uploaded) {
    // ...send only its id...
    formData.append("upload_id", uploaded.id);
    // ...and its name.
    formData.append("filename", uploaded.filename);
    // Otherwise...
  } else {
    // ...send the file itself.
    formData.append("file", file);
  }

  // Send the form to /transcribe and check the answer.
  return requestJson(getPublicBackendApiUrl("/transcribe"), createTranscribeJobResponseSchema, {
    // Use the POST method.
    method: "POST",
    // The form is the body.
    body: formData,
    // We expect JSON back.
    expectedContentType: "application/json",
    // The cancel signal.
    signal: options.signal,
  });
}

// Registers note events the browser already transcribed (Basic Pitch via
// TF.js) as a completed job. Same response shape as a finished
// GET /transcribe/{id}, so the caller skips polling entirely.
// Tells the server about a transcription the browser did itself, as a finished job.
export async function registerBrowserTranscription(
  // The data to send.
  payload: RegisterTranscriptionRequest,
  // The options.
  options: { signal?: AbortSignal } = {},
): Promise<TranscribeJobStatusResponse> {
  // Send it to /transcriptions and check the answer.
  return requestJson(getPublicBackendApiUrl("/transcriptions"), transcribeJobStatusSchema, {
    // Use the POST method.
    method: "POST",
    // We send JSON.
    headers: { "Content-Type": "application/json" },
    // The body is the data, as JSON text.
    body: JSON.stringify(payload),
    // We expect JSON back.
    expectedContentType: "application/json",
    // The cancel signal.
    signal: options.signal,
  });
}

// Builds the address of one job's status.
function jobStatusUrl(jobId: string) {
  // Put the job id in the address, safely encoded.
  return getPublicBackendApiUrl(`/transcribe/${encodeURIComponent(jobId)}`);
}

/** GET /transcribe/{id} for a transcription job. */
// Asks the server for a transcription job's status.
export async function getTranscribeJob(
  // The job's id.
  jobId: string,
  // The cancel signal.
  options: { signal: AbortSignal },
): Promise<TranscribeJobStatusResponse> {
  // Send a GET request and check the answer.
  return requestJson(jobStatusUrl(jobId), transcribeJobStatusSchema, {
    // Use the GET method.
    method: "GET",
    // We expect JSON back.
    expectedContentType: "application/json",
    // The cancel signal.
    signal: options.signal,
  });
}

/**
 * GET /transcribe/{id} for any job kind -- generate-variants and
 * generate-progression results are stored as jobs too (GP3). The result
 * comes back tagged with its `kind`.
 */
// Asks the server for the status of any kind of job.
export async function getJob(
  // The job's id.
  jobId: string,
  // The cancel signal.
  options: { signal: AbortSignal },
): Promise<JobResultStatusResponse> {
  // Send a GET request and check the answer.
  return requestJson(jobStatusUrl(jobId), jobResultStatusSchema, {
    // Use the GET method.
    method: "GET",
    // We expect JSON back.
    expectedContentType: "application/json",
    // The cancel signal.
    signal: options.signal,
  });
}

// The first wait between asks: 1 second.
const POLL_INITIAL_DELAY_MS = 1000;
// The longest wait between asks: 5 seconds.
const POLL_MAX_DELAY_MS = 5000;
// Each wait is 1.5 times longer than the last.
const POLL_BACKOFF_FACTOR = 1.5;
// How long the browser keeps polling before giving up
// (TranscribeJobTimeoutError). Must cover the worst realistic recovery
// chain end to end, not just one normal transcription -- see CLAUDE.md's
// "poisoned floor" section for the full chain this budget has to survive:
//   - up to ~125s to detect a dead worker and have its job reclaimed:
//     the backend's claim lease (jobs/worker.py's DEFAULT_LEASE_SECONDS,
//     120s) plus one worker idle-tick interval (~5s) before a live
//     worker notices the stale lease
//   - up to WARMUP_MAX_SECONDS (240s) if the reclaimed job lands on a
//     container that's still warming up after a restart
//   - up to MAX_UPLOAD_DURATION_SEC (600s) for the reclaimed job's own
//     transcription, run at roughly real-time speed
// 125 + 240 + 600 = 965s minimum. 20 minutes (1200s) keeps ~235s (~24%)
// of margin on top for network latency, backoff overhead, and Render's
// own container-restart time (not bounded by anything in this codebase).
// Raised from 15 minutes (900s), which didn't even cover the *old*
// worst-case lease (900s) on its own, let alone warm-up or transcription
// stacked on top of it.
// We stop asking after 20 minutes.
export const POLL_MAX_TOTAL_MS = 20 * 60 * 1000;
// We allow up to 3 unexpected failures in a row.
const POLL_MAX_CONSECUTIVE_FAILURES = 3;

// The error for "a newer request replaced this one".
export class TranscribeJobSupersededError extends Error {
  // Set up the error.
  constructor() {
    // Its message.
    super("Superseded by a newer request");
    // Its name.
    this.name = "TranscribeJobSupersededError";
  }
}

// The error for "this took too long".
export class TranscribeJobTimeoutError extends Error {
  // Set up the error.
  constructor() {
    // Its message.
    super("This is taking longer than expected. Please try again in a moment.");
    // Its name.
    this.name = "TranscribeJobTimeoutError";
  }
}

// Thrown when the job can no longer be found (404) -- on this project's
// free-tier instance, a restart can happen mid-job (see CLAUDE.md's
// "poisoned floor"). Production job state lives in Postgres, so a restart
// alone shouldn't 404 an existing job id; this is for the genuine edge case
// (e.g. a truly expired/evicted row) where it does. Deliberately a distinct
// error from a generic failure so the caller can show a calm "upload again"
// message instead of a red error toast.
// The error for "the job can't be found anymore".
export class TranscribeJobLostError extends Error {
  // Set up the error.
  constructor() {
    // Its message.
    super("The server restarted and lost your clip. Please upload it again.");
    // Its name.
    this.name = "TranscribeJobLostError";
  }
}

// Abortable, so cancelling a poll rejects at once instead of waiting out
// the backoff.
// Waits some time, but stops at once if the request is cancelled.
function sleep(ms: number, signal: AbortSignal): Promise<void> {
  // It returns a promise that finishes after the wait.
  return new Promise((resolve, reject) => {
    // If it's already cancelled...
    if (signal.aborted) {
      // ...stop with the "replaced" error...
      reject(new TranscribeJobSupersededError());
      // ...and leave.
      return;
    }
    // What to do if it's cancelled.
    const onAbort = () => {
      // Stop the timer...
      clearTimeout(timeoutId);
      // ...and stop with the "replaced" error.
      reject(new TranscribeJobSupersededError());
    };
    // Start the timer.
    const timeoutId = setTimeout(() => {
      // When it ends, stop listening for the cancel...
      signal.removeEventListener("abort", onAbort);
      // ...and finish the wait.
      resolve();
    }, ms);
    // Listen for the cancel signal (only once).
    signal.addEventListener("abort", onAbort, { once: true });
  });
}

// Polls GET /transcribe/{id} with bounded exponential backoff until the
// job completes, fails, is cancelled through `signal` (a newer analysis
// started, or the component unmounted), or exceeds POLL_MAX_TOTAL_MS.
// Cancelling aborts the in-flight request and the wait between polls, and
// rejects with TranscribeJobSupersededError (see isCancellation). A handful
// of consecutive unexpected failures are tolerated rather than failing the
// whole flow on one dropped response.
// Asks the server again and again until the job is done, failed, cancelled, or too old.
export async function pollTranscribeJob(
  // The job's id.
  jobId: string,
  // The options.
  options: {
    // The signal that cancels everything.
    signal: AbortSignal;
    // A function called with each status from the server.
    onStatusChange?: (status: TranscribeJobStatusResponse, elapsedMs: number) => void;
    // Called instead of onStatusChange when a poll hits a 502/503, a
    // network error, or a hung request -- the signature of a free-tier
    // restart (raw platform 502 while nothing's listening yet, our own 503
    // while warming back up, or a dropped connection mid-restart). Doesn't
    // count toward the consecutive-failure cutoff below: the job survives
    // in Postgres across a restart, so the right move is to keep polling
    // within the normal POLL_MAX_TOTAL_MS budget, not give up after a
    // handful of attempts.
    // A function called when the server seems to be restarting.
    onRestarting?: (elapsedMs: number) => void;
  },
): Promise<TranscriptionResult> {
  // Take the signal out.
  const { signal } = options;
  // When we started.
  const startedAt = Date.now();
  // The time when we stop asking.
  const deadline = startedAt + POLL_MAX_TOTAL_MS;
  // The current wait.
  let delay = POLL_INITIAL_DELAY_MS;
  // How many failures in a row.
  let consecutiveFailures = 0;

  // Repeat until we return or throw.
  while (true) {
    // If it's cancelled...
    if (signal.aborted) {
      // ...stop with the "replaced" error.
      throw new TranscribeJobSupersededError();
    }
    // If we ran out of time...
    if (Date.now() > deadline) {
      // ...stop with the "took too long" error.
      throw new TranscribeJobTimeoutError();
    }

    // The server's answer.
    let status: TranscribeJobStatusResponse;
    // Try to ask for the status.
    try {
      // Ask the server, with a time limit per try.
      status = await withAttemptTimeout(
        // Get the job's status.
        (attemptSignal) => getTranscribeJob(jobId, { signal: attemptSignal }),
        // Pass the cancel signal.
        { signal },
      );
      // It worked, so the failures in a row are back to zero.
      consecutiveFailures = 0;
      // If asking failed...
    } catch (pollError) {
      // ...and we were cancelled...
      if (signal.aborted) {
        // ...stop with the "replaced" error.
        throw new TranscribeJobSupersededError();
      }
      // If the job was not found (404)...
      if ((pollError as RequestError).status === 404) {
        // ...it's gone. There's no point in retrying.
        // The job row itself is gone -- not worth retrying indefinitely,
        // unlike a transient restart below.
        // Stop with the "lost" error.
        throw new TranscribeJobLostError();
      }
      // Work out what kind of failure it is.
      const kind = classifyFailure(pollError);
      // If the answer had the wrong shape...
      if (kind === "contract") {
        // The same body would fail the same way on every poll.
        // ...asking again won't help, so throw.
        throw pollError;
      }
      // If the server seems to be restarting...
      if (kind === "transient") {
        // ...tell the caller. This doesn't count as a real failure.
        options.onRestarting?.(Date.now() - startedAt);
        // Otherwise...
      } else {
        // ...count one more failure in a row...
        consecutiveFailures += 1;
        // ...and if there are too many...
        if (consecutiveFailures >= POLL_MAX_CONSECUTIVE_FAILURES) {
          // ...throw the error.
          throw pollError;
        }
      }
      // Wait, then...
      await sleep(delay, signal);
      // ...make the wait longer (but not above the maximum), and ask again.
      delay = Math.min(delay * POLL_BACKOFF_FACTOR, POLL_MAX_DELAY_MS);
      // Go to the next round.
      continue;
    }

    // If it was cancelled while we waited...
    if (signal.aborted) {
      // ...stop with the "replaced" error.
      throw new TranscribeJobSupersededError();
    }
    // Tell the caller the new status.
    options.onStatusChange?.(status, Date.now() - startedAt);

    // If the job is done...
    if (status.status === "completed") {
      // ...but has no result...
      if (!status.result) {
        // ...that's an error.
        throw new Error("Job completed with no result");
      }
      // Otherwise give back the result.
      return status.result;
    }
    // If the job failed...
    if (status.status === "failed") {
      // ...throw its error.
      throw new Error(status.error || "Transcription failed");
    }

    // Still working: wait...
    await sleep(delay, signal);
    // ...and make the wait longer (but not above the maximum).
    delay = Math.min(delay * POLL_BACKOFF_FACTOR, POLL_MAX_DELAY_MS);
  }
}
