import { RetryCancelledError } from "../retryOnWakeup";
import type { NoteEvent, TfjsBackend } from "../../../src/domain/contracts/job";
import { TranscribeJobSupersededError } from "../transcribeJob";
import { createTranscribeWorker } from "./createWorker";
import { decodeToMono22050, type DecodedAudio } from "./decode";
import { toNoteEvents } from "./noteEvents";
import type { WorkerFailureStage, WorkerRequest, WorkerResponse } from "./protocol";

export { BrowserDecodeError } from "./decode";

// Served from public/ by scripts/copy-ml-assets.mjs, so the model and the
// wasm binaries always match the installed package versions.
// Where the model files are served from.
const MODEL_URL = "/ml/basic-pitch/model.json";
// Where the WebAssembly files are served from.
const WASM_PATH = "/ml/tfjs-wasm/";

// How long the worker may go without a progress/done message before it's
// presumed hung. Basic Pitch reports progress once per 2 s audio window,
// and one window takes well under a few seconds even on the cpu backend, so
// the longest legitimate silence is before the first report: TF.js backend
// init (WebGL shader compile or wasm fetch), the ~2 MB model + wasm
// download, and framing the whole clip. 30 s covers that on a slow
// connection while still handing a hung worker to the server long before
// the user gives up.
// If the worker is silent for 30 seconds we think it hung.
export const WORKER_WATCHDOG_MS = 30_000;

// The other ways the worker can fail: it crashed or it timed out.
type BrowserWorkerFailureStage = WorkerFailureStage | "crash" | "timeout";

// Error type for worker problems; remembers the stage.
export class BrowserWorkerError extends Error {
  readonly stage: BrowserWorkerFailureStage;
  constructor(stage: BrowserWorkerFailureStage, message: string) {
    super(message);
    this.name = "BrowserWorkerError";
    this.stage = stage;
  }
}

// Is this error just a cancel (user left or pressed cancel)?
function isCancellation(error: unknown): boolean {
  return (
    (error instanceof DOMException && error.name === "AbortError") ||
    error instanceof TranscribeJobSupersededError ||
    error instanceof RetryCancelledError
  );
}

// Whether a failed browser attempt should be retried on the server rather
// than shown to the user. Only a cancellation stops quietly; everything
// else falls back, because the server path is the one that has always
// worked:
//   - BrowserDecodeError: WebAudio can't decode some containers the
//     server's ffmpeg can (and a genuinely corrupt file then fails there
//     with the server's own, already user-facing, message).
//   - BrowserWorkerError (backend init, model load, inference), RangeError
//     (allocation failure on a low-memory device), and anything unforeseen.
// Decides what to do after a failure: anything except a cancel falls back to the server.
export function shouldFallBackToServer(error: unknown): boolean {
  return !isCancellation(error);
}

// The minimum a worker needs to look like. Tests use a fake one with this shape.
export type WorkerLike = {
  onmessage: ((event: MessageEvent<WorkerResponse>) => void) | null;
  onerror: ((event: ErrorEvent) => void) | null;
  onmessageerror: ((event: MessageEvent) => void) | null;
  postMessage(message: WorkerRequest, transfer: Transferable[]): void;
  terminate(): void;
};

// The successful result: notes, audio length, and which backend was used.
export type BrowserTranscription = {
  noteEvents: NoteEvent[];
  durationSec: number;
  tfjsBackend: TfjsBackend;
};

// The two things we need: a decoder and a worker factory. Tests can replace them.
type Deps = {
  decode: (file: File) => Promise<DecodedAudio>;
  createWorker: () => WorkerLike;
};

// Makes a cancel error.
const abortError = () => new DOMException("Browser transcription cancelled", "AbortError");

// Main function: file in, notes out, using the worker.
export async function transcribeInBrowser(
  file: File,
  {
    signal,
    onProgress,
    deps = { decode: decodeToMono22050, createWorker: createTranscribeWorker },
  }: {
    signal?: AbortSignal;
    onProgress?: (fraction: number) => void;
    deps?: Deps;
  } = {},
): Promise<BrowserTranscription> {
  // If already cancelled, stop before doing anything.
  if (signal?.aborted) {
    throw abortError();
  }
  // Decode the file to 22,050 Hz mono audio.
  const { audio, durationSec } = await deps.decode(file);
  // Check again for cancel, since decoding takes time.
  if (signal?.aborted) {
    throw abortError();
  }

  // Create the worker.
  const worker = deps.createWorker();
  // Wrap the worker's callbacks into one promise.
  return new Promise<BrowserTranscription>((resolve, reject) => {
    // Holds the watchdog timer.
    let watchdog: ReturnType<typeof setTimeout> | undefined;
    // One place to finish: stop the timer, kill the worker, remove the listener, then finish.
    const settle = (finish: () => void) => {
      clearTimeout(watchdog);
      // Terminating frees the worker's TF.js tensors / WebGL context right
      // away instead of waiting for GC.
      worker.terminate();
      signal?.removeEventListener("abort", onAbort);
      finish();
    };
    // Finish with an error.
    const fail = (stage: BrowserWorkerFailureStage, message: string) =>
      settle(() => reject(new BrowserWorkerError(stage, message)));
    // Restart the 30-second silence timer.
    const armWatchdog = () => {
      clearTimeout(watchdog);
      watchdog = setTimeout(
        () => fail("timeout", `Worker silent for ${WORKER_WATCHDOG_MS / 1000}s`),
        WORKER_WATCHDOG_MS,
      );
    };
    // If the user cancels, finish with a cancel error.
    const onAbort = () => settle(() => reject(abortError()));
    // Listen for cancels.
    signal?.addEventListener("abort", onAbort, { once: true });

    // Handle messages from the worker.
    worker.onmessage = ({ data }) => {
      // Progress: reset the watchdog and tell the UI.
      if (data.type === "progress") {
        armWatchdog();
        onProgress?.(data.fraction);
        // Done: convert the notes and finish successfully.
      } else if (data.type === "done") {
        settle(() =>
          resolve({ noteEvents: toNoteEvents(data.notes), durationSec, tfjsBackend: data.backend }),
        );
        // Error from the worker: pass it on.
      } else {
        fail(data.stage, data.message);
      }
    };
    // If the worker crashes, fail.
    worker.onerror = (event) => fail("crash", event.message || "Worker crashed");
    // If a message can't be read, fail too.
    worker.onmessageerror = () => fail("crash", "Worker message could not be deserialized");

    // Transfer, don't copy: the main thread has no further use for the PCM.
    // Send the audio to the worker. Transfer means moving it instead of copying (faster, less memory).
    worker.postMessage({ type: "transcribe", audio, modelUrl: MODEL_URL, wasmPath: WASM_PATH }, [
      audio.buffer,
    ]);
    // Start the watchdog timer.
    armWatchdog();
  });
}
