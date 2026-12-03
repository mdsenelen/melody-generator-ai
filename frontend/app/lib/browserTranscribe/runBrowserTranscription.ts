import type { RequestError } from "../request";
import { retryOnWakeup } from "../retryOnWakeup";
import type {
  TranscribeJobStatusResponse,
  TranscriptionResult,
} from "../../../src/domain/contracts/job";
import { registerBrowserTranscription } from "../transcribeJob";
import { checkBrowserEligibility, type IneligibleReason } from "./eligibility";
import { shouldFallBackToServer, transcribeInBrowser } from "./transcribeInBrowser";

// Registration runs on the backend's 0.1 vCPU -- on a cold container that's
// shared with the ~145 s Basic Pitch boot warm-up -- so one attempt gets
// longer than retryOnWakeup's 15 s default before it's treated as hung.
// On a cold server the registration can be slow, so one attempt may take up to 45 seconds.
const REGISTER_ATTEMPT_TIMEOUT_MS = 45_000;

// The uploaded file: its id on the server and its file name.
export type StoredUpload = { id: string; filename: string };

// Why we fell back to the server: the browser can't, the browser failed, or the server refused the notes.
export type FallbackReason = IneligibleReason | "browser_failed" | "register_rejected";

// The result: either "completed" with the job and notes, or "fallback" meaning "use the server instead".
export type BrowserOutcome =
  | {
      kind: "completed";
      stored: StoredUpload;
      job: TranscribeJobStatusResponse;
      result: TranscriptionResult;
    }
  // `stored` is the upload when it already happened, so the server path
  // reuses it instead of sending the file again.
  | { kind: "fallback"; reason: FallbackReason; stored: StoredUpload | null };

// The pieces this function needs, passed in so tests can replace them with fakes.
type Deps = {
  checkEligibility: typeof checkBrowserEligibility;
  transcribe: typeof transcribeInBrowser;
  register: typeof registerBrowserTranscription;
};

// The real pieces used in the app.
const DEFAULT_DEPS: Deps = {
  checkEligibility: checkBrowserEligibility,
  transcribe: transcribeInBrowser,
  register: registerBrowserTranscription,
};

// Rejected registrations go to the server path rather than the error toast:
// 404/405 mean the backend predates POST /api/transcriptions (Vercel usually
// deploys before Render), 422 means the server wouldn't accept these notes
// (e.g. over the note-count cap), 429 means the registration bucket is
// spent -- POST /api/transcribe has its own bucket, so the fallback isn't
// charged twice.
// Server answers that mean "don't use browser results, use the server path".
const REGISTER_REJECTION_STATUSES = new Set([404, 405, 422, 429]);

// Is this error one of those rejections?
function isRegisterRejection(error: unknown): boolean {
  const status = (error as RequestError | undefined)?.status;
  return status !== undefined && REGISTER_REJECTION_STATUSES.has(status);
}

// Transcribes in the browser (Basic Pitch on TF.js in a Worker) while the
// upload runs in parallel, then registers the notes as a completed job. Any
// outcome that should be retried on the server comes back as `fallback`;
// only cancellations, upload failures and unexpected server errors throw.
// Main function: transcribe in the browser while the upload runs, then register the notes as a finished job.
export async function runBrowserTranscription({
  file,
  signal,
  ensureUploaded,
  onProgress,
  onRegisterRetrying,
  deps = DEFAULT_DEPS,
}: {
  file: File;
  signal: AbortSignal;
  ensureUploaded: () => Promise<StoredUpload>;
  onProgress?: (fraction: number) => void;
  onRegisterRetrying?: () => void;
  deps?: Deps;
}): Promise<BrowserOutcome> {
  // First ask: can this browser handle this file? If not, go to the server path right away.
  const eligibility = await deps.checkEligibility(file);
  if (!eligibility.eligible) {
    return { kind: "fallback", reason: eligibility.reason, stored: null };
  }

  // Start uploading the file now, in parallel with the transcription.
  const upload = ensureUploaded();
  // Observed below on every path; this just stops an upload failure that
  // lands mid-transcription from being reported as unhandled in between.
  // Avoid an "unhandled error" warning if the upload fails while we are still transcribing.
  upload.catch(() => {});

  // Will hold the transcription result.
  let transcription;
  try {
    // Run Basic Pitch in the worker.
    transcription = await deps.transcribe(file, { signal, onProgress });
  } catch (error) {
    // A cancel is not a failure: pass it on.
    if (!shouldFallBackToServer(error)) {
      throw error;
    }
    // Otherwise, log it and let the server do the transcription.
    console.warn("[analysis] browser transcription failed; using the server", { error });
    return { kind: "fallback", reason: "browser_failed", stored: await upload };
  }

  // Wait until the upload is done too.
  const stored = await upload;
  let job: TranscribeJobStatusResponse;
  try {
    // Send the notes to the server, retrying if the server is still waking up.
    job = await retryOnWakeup(
      (attemptSignal) =>
        deps.register(
          {
            // Which uploaded file these notes belong to.
            upload_id: stored.id,
            source_filename: file.name,
            source_duration_sec: transcription.durationSec,
            tfjs_backend: transcription.tfjsBackend,
            note_events: transcription.noteEvents,
          },
          // Each retry attempt gets its own cancel signal.
          { signal: attemptSignal },
        ),
      { signal, onRetrying: onRegisterRetrying, attemptTimeoutMs: REGISTER_ATTEMPT_TIMEOUT_MS },
    );
    // If registration fails...
  } catch (error) {
    // ...only the "rejected" statuses fall back; any other error is real, so throw it.
    if (!isRegisterRejection(error)) {
      throw error;
    }
    console.warn("[analysis] browser transcription not accepted; using the server", { error });
    return { kind: "fallback", reason: "register_rejected", stored };
  }

  // If the server didn't return a finished job with a result, use the server path.
  if (job.status !== "completed" || !job.result) {
    return { kind: "fallback", reason: "register_rejected", stored };
  }
  // Success: the browser did the work and the server stored the result.
  return { kind: "completed", stored, job, result: job.result };
}
