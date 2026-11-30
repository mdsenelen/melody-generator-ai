// Every pipeline status line, derived from state. Pure, so the copy is
// unit-tested without timers, workers, or fetch.

// The tools we need: the name of the audio source and the state types.
import { sourceName, type PipelineState, type Transcribing } from "./pipeline";

// The message shown while the server wakes up.
export const WAKING_STATUS_MESSAGE =
  "Waking the server — this can take a minute or two on the free tier…";

// A safety check: if we ever forget one kind of step, TypeScript tells us.
function assertNever(value: never): never {
  // If this runs, a step was not handled. We stop with an error.
  throw new Error(`Unhandled transcribe step: ${JSON.stringify(value)}`);
}

/** The /analyse spinner label while a clip is transcribing. */
// Gives the text shown next to the spinner while a clip is transcribed.
export function describeTranscription(state: Transcribing): string {
  // The name of the audio.
  const name = sourceName(state.source);
  // The current step.
  const step = state.step;
  // Choose the text for each kind of step.
  switch (step.kind) {
    // Just started.
    case "starting":
      // Say we're transcribing the file.
      return `Transcribing ${name}...`;
    // Uploading.
    case "uploading":
      // If the server is waking up, say so. Otherwise say we're uploading.
      return step.phase === "waking" ? WAKING_STATUS_MESSAGE : `Uploading ${name}...`;
    // Still working.
    case "stillWorking":
      // Say we're still transcribing.
      return `Still transcribing ${name}... this can take a minute or two if the server was idle.`;
    // The browser is transcribing.
    case "browser":
      // If it's at 100%...
      return step.step === 10
        ? // ...say it's done and we're saving the notes...
          `Transcribed ${name} in your browser. Saving the notes...`
        : // ...otherwise show the percent.
          `Transcribing ${name} in your browser... ${step.step * 10}%`;
    // Saving failed once and we try again.
    case "savingRetry":
      // Say the server was waking up and we're saving.
      return `Server was still waking up — saving the notes for ${name}...`;
    // Sending failed once and we try again.
    case "submitRetry":
      // Say the server was waking up and we're retrying.
      return `Server was still waking up — retrying ${name}...`;
    // Waiting in line.
    case "queued":
      // If it has waited long...
      return step.slow
        ? // ...say it's still waiting.
          `Still queued for ${name}... this can take a minute or two if the server was idle.`
        : // ...otherwise say it's waiting in line.
          `Queued for transcription...`;
    // Being processed.
    case "processing":
      // If it takes long...
      return step.slow
        ? // ...say longer clips take longer.
          `Still transcribing ${name}... longer clips take longer, and a cold server can add a minute or two on top.`
        : // ...otherwise say we're transcribing.
          `Transcribing ${name}...`;
    // The server is starting up.
    case "warmingUp":
      // The worker bounces a job queued during warm-up without failing it
      // (backend/app/jobs/worker.py): calm, specific copy, never an error.
      // Say the clip will be transcribed automatically, and how long it takes.
      return (
        "The server is starting up. Your clip will be transcribed automatically, " +
        "this can take about 2 to 4 minutes."
      );
    // The server restarted.
    case "restarting":
      // The job survives the restart in Postgres; polling continues.
      // Say the clip is safe and we keep checking.
      return "The server restarted and is coming back up. Your clip is safe -- we'll keep checking automatically.";
    // Any other step...
    default:
      // ...is a mistake. TypeScript makes sure we never get here.
      return assertNever(step);
  }
}

/**
 * The /generate-variants button label while busy. Variants only transcribes
 * in the browser, so every transcribing step reads that way, with a
 * percentage once Basic Pitch reports one.
 */
// Gives the text for the button on the variants page while it's busy.
export function describeVariantsProgress<A>(state: PipelineState<A>): string {
  // If we're not transcribing...
  if (state.status !== "transcribing") {
    // ...we're generating.
    return "Generating variants";
  }
  // The name of the audio.
  const name = sourceName(state.source);
  // If the browser is working, show the percent. Otherwise don't.
  return state.step.kind === "browser"
    ? // With the percent.
      `Transcribing ${name} in your browser... ${state.step.step * 10}%`
    : // Without the percent.
      `Transcribing ${name} in your browser...`;
}

/** The /analyse clip-analysis spinner while POST /api/analyze retries a cold server. */
// The message shown when the analysis retries because the server is waking up.
export const ANALYSIS_RETRY_MESSAGE = "Server was still waking up — retrying analysis...";
