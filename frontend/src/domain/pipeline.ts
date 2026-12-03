// The audio → melody pipeline as one typed state machine (ADR 0001).
// Framework-free: no React import, no I/O. Pages dispatch events; this
// module decides what state they lead to.

// We only need the error's type, so we import it as a type.
import type { DomainError } from "./errors";

// An upload that is already saved on the server: its id and file name.
export type StoredUpload = { id: string; filename: string };

// Where the audio came from: one of three kinds.
export type AudioSource =
  // A file the user picked, plus its saved copy on the server.
  | { kind: "upload"; file: File; stored: StoredUpload }
  // A recording from the microphone.
  | { kind: "recording"; file: File }
  // The last upload kept in the session store (already on the backend).
  // The last upload we remember (kept in the session store).
  | { kind: "session"; sourceName: string };

// Gives the display name of the audio.
export function sourceName(source: AudioSource): string {
  // For a remembered upload we use the saved name. Otherwise we use the file's own name.
  return source.kind === "session" ? source.sourceName : source.file.name;
}

// Gives the audio file itself, or nothing for a remembered upload (we don't keep the file).
export function sourceFile(source: AudioSource): File | null {
  // A remembered upload has no file, so nothing. Otherwise the file.
  return source.kind === "session" ? null : source.file;
}

// The two upload phases: sending the file, or waiting for the server to wake up.
export type UploadPhase = "uploading" | "waking";

// After this many milliseconds (8 seconds) we say the server is "slow".
/** A server status still counts as slow after this long. */
export const SLOW_AFTER_MS = 8000;

// What the status line says right now, before it turns into words for the user.
/** What the status line currently says, before it's turned into copy. */
export type TranscribeStep =
  // Just starting.
  | { kind: "starting" }
  // Uploading the file (or waking the server).
  | { kind: "uploading"; phase: UploadPhase }
  // Still working, after a while.
  | { kind: "stillWorking" }
  // The browser is working: 0 to 10, in steps of 10 percent.
  | { kind: "browser"; step: number } // 0–10, in 10% steps
  // Saving failed once and we try again.
  | { kind: "savingRetry" }
  // Sending the job failed once and we try again.
  | { kind: "submitRetry" }
  // The job is waiting in line. "slow" says if it has waited a long time.
  | { kind: "queued"; slow: boolean }
  // A worker is processing the job.
  | { kind: "processing"; slow: boolean }
  // The server is still warming up.
  | { kind: "warmingUp" }
  // The server is restarting.
  | { kind: "restarting" };

// The state while we transcribe (turn audio into notes).
export type Transcribing = {
  // The status name.
  status: "transcribing";
  // Which run this is. Old runs are ignored.
  runId: number;
  // Where the audio came from.
  source: AudioSource;
  // Browser first. "server" once the browser had to give up.
  // Basic Pitch runs in the browser first; "server" once it fell back.
  path: "browser" | "server";
  // A recording's upload runs alongside; its phase is shown only on the
  // A recording's upload happens at the same time. We only show its phase on the server path.
  // server path, and "waking" holds off the still-working copy.
  upload: UploadPhase | null;
  // What the status line says right now.
  step: TranscribeStep;
};

// All the states the page can be in, as one value (no loose true/false flags).
export type PipelineState<A> =
  // Nothing is happening.
  | { status: "idle" }
  // Transcribing.
  | Transcribing
  // Generating melodies.
  | { status: "generating"; runId: number; source: AudioSource }
  // Finished, with the result (the "artifact").
  | { status: "completed"; runId: number; source: AudioSource; artifact: A }
  // Failed, with the error and whether the user closed the error message.
  | {
      // The status name.
      status: "failed";
      // Which run this is.
      runId: number;
      // Where the audio came from.
      source: AudioSource;
      // What went wrong.
      error: DomainError;
      // True once the user dismissed the error.
      dismissed: boolean;
    };

// All the things that can happen. The state machine reacts to each one.
export type PipelineEvent<A> =
  // A new run starts.
  | { type: "start"; runId: number; source: AudioSource }
  // The browser reports progress (0 to 1).
  | { type: "browserProgress"; runId: number; fraction: number }
  // Saving to the server failed once and we retry.
  | { type: "savingRetry"; runId: number }
  // The browser gave up, so we go to the server path.
  | { type: "fellBack"; runId: number }
  // The upload changed phase.
  | { type: "uploadPhase"; runId: number; phase: UploadPhase }
  // The upload finished.
  | { type: "uploaded"; runId: number }
  // The server is still working.
  | { type: "stillWorking"; runId: number }
  // Sending the job failed once and we retry.
  | { type: "submitRetry"; runId: number }
  // The job was sent to the server.
  | { type: "submitted"; runId: number }
  // The server sent a status for our job.
  | {
      // The status name.
      type: "serverStatus";
      // Which run this is.
      runId: number;
      // The job status (queued, processing, ...).
      status: string;
      // How long we have been waiting, in milliseconds.
      elapsedMs: number;
      // Why the job waits, if the server tells us.
      waitingReason?: "warming_up" | null;
    }
  // The server is restarting.
  | { type: "restarting"; runId: number }
  // Melody generation started.
  | { type: "generationStarted"; runId: number }
  // A run finished successfully, with its result.
  | { type: "completed"; runId: number; artifact: A }
  // A run failed, with the error.
  | { type: "failed"; runId: number; error: DomainError }
  // The user cancelled the run.
  | { type: "cancel"; runId: number }
  // The user closed the error message.
  | { type: "dismissError" };

// The "nothing is happening" state, as a ready-made constant.
export const IDLE = { status: "idle" } as const;

// A safety check: if we ever forget one kind of event, TypeScript tells us.
function assertNever(value: never): never {
  // If this runs, an event was not handled. We stop with an error.
  throw new Error(`Unhandled pipeline event: ${JSON.stringify(value)}`);
}

// Returns the same state, with only the status line changed.
function withStep<A>(state: Transcribing, step: TranscribeStep): PipelineState<A> {
  // Copy the state and swap in the new step.
  return { ...state, step };
}

// The state machine's one function: (current state, event) gives the next state. It never does anything else.
/**
 * Pure transition function. Stale-run rule: an event carrying a runId that
 * isn't the current run's is ignored, which is what keeps a superseded
 * transcription from overwriting a newer one's progress.
 */
// Takes the current state and an event, and gives back the next state.
export function transition<A>(state: PipelineState<A>, event: PipelineEvent<A>): PipelineState<A> {
  // A new run always starts fresh, whatever the state was.
  if (event.type === "start") {
    // Make the "transcribing" state.
    return {
      // The state name.
      status: "transcribing",
      // The new run's id.
      runId: event.runId,
      // Where the audio comes from.
      source: event.source,
      // We always try the browser first.
      path: "browser",
      // No upload has started.
      upload: null,
      // We are at the "starting" step.
      step: { kind: "starting" },
    };
  }
  // If the user closes the error message...
  if (event.type === "dismissError") {
    // ...mark the error as dismissed (only if it was failed and not yet dismissed). Otherwise nothing changes.
    return state.status === "failed" && !state.dismissed ? { ...state, dismissed: true } : state;
  }
  // Ignore events from an old run, or when nothing is running. This is how a cancelled run can't overwrite a newer one.
  if (state.status === "idle" || event.runId !== state.runId) {
    // Do nothing. Keep the same state.
    return state;
  }

  // These three events can end a run, from either stage.
  // Events that end or advance a run, from either running stage.
  // Is something running right now?
  const running = state.status === "transcribing" || state.status === "generating";
  // Decide what to do for each kind of event.
  switch (event.type) {
    // The run finished.
    case "completed":
      // If it was running, move to "completed" with the result. Otherwise do nothing.
      return running
        ? {
            status: "completed",
            runId: state.runId,
            source: state.source,
            artifact: event.artifact,
          }
        : state;
    // The run failed.
    case "failed":
      // If it was running, move to "failed" with the error. Otherwise do nothing.
      return running
        ? {
            status: "failed",
            runId: state.runId,
            source: state.source,
            error: event.error,
            dismissed: false,
          }
        : state;
    // The user cancelled.
    case "cancel":
      // If it was running, go back to "nothing is happening".
      return running ? IDLE : state;
    // Any other event: go on below.
    default:
      // Leave this block.
      break;
  }

  // The rest only matters while transcribing.
  if (state.status !== "transcribing") {
    // Otherwise nothing changes.
    return state;
  }

  // Handle the events that belong to transcribing.
  switch (event.type) {
    // The browser reported progress.
    case "browserProgress": {
      // Turn it into a step from 0 to 10.
      const step = Math.min(10, Math.floor(event.fraction * 10));
      // If we're already at that step, change nothing. Otherwise move to the new step.
      return state.step.kind === "browser" && state.step.step === step
        ? state
        : withStep(state, { kind: "browser", step });
    }
    // Saving failed once and we retry.
    case "savingRetry":
      // Show the "saving, retrying" step.
      return withStep(state, { kind: "savingRetry" });
    // The browser gave up.
    case "fellBack":
      // Switch to the server path.
      return { ...state, path: "server" };
    // The upload moved to another phase.
    case "uploadPhase":
      // On the server path, show the upload step too.
      return state.path === "server"
        ? { ...state, upload: event.phase, step: { kind: "uploading", phase: event.phase } }
        : // Otherwise only remember the phase.
          { ...state, upload: event.phase };
    // The upload finished.
    case "uploaded":
      // We are no longer uploading.
      return { ...state, upload: null };
    // The server is still working.
    case "stillWorking":
      // Only say so on the server path, and not while the server wakes up.
      return state.path === "server" && state.upload !== "waking"
        ? withStep(state, { kind: "stillWorking" })
        : state;
    // Sending the job failed once and we retry.
    case "submitRetry":
      // Show the "retrying" step.
      return withStep(state, { kind: "submitRetry" });
    // The job was sent.
    case "submitted":
      // Now it waits in line.
      return withStep(state, { kind: "queued", slow: false });
    // The server sent a status.
    case "serverStatus": {
      // If we have waited a long time, we call it "slow".
      const slow = event.elapsedMs > SLOW_AFTER_MS;
      // If the job waits because the server is warming up...
      if (event.status === "queued" && event.waitingReason === "warming_up") {
        // ...show the "warming up" step.
        return withStep(state, { kind: "warmingUp" });
      }
      // If it waits in line, show "queued".
      if (event.status === "queued") return withStep(state, { kind: "queued", slow });
      // If it's being processed, show "processing".
      if (event.status === "processing") return withStep(state, { kind: "processing", slow });
      // Any other status: change nothing.
      return state;
    }
    // The server is restarting.
    case "restarting":
      // Show the "restarting" step.
      return withStep(state, { kind: "restarting" });
    // Melody generation started.
    case "generationStarted":
      // Switch to the "generating" state.
      return { status: "generating", runId: state.runId, source: state.source };
    // Any other event type...
    default:
      // ...is a mistake. TypeScript makes sure we never get here.
      return assertNever(event);
  }
}
