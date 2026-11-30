// What the "generating variants" progress panel shows, derived from the
// pipeline state. Framework-free. Only transcription has a real percentage
// (Basic Pitch reports one in the browser); generation is a single server
// request with no progress feed, so it stays indeterminate (percent: null)
// rather than showing a made-up number.

// We only need the type of the pipeline state.
import type { PipelineState } from "./pipeline";

// A step can wait, be in progress, or be done.
export type GenerationStepStatus = "pending" | "active" | "done";

// One step shown in the progress panel.
export type GenerationStep = {
  // The step's id: transcribe or generate.
  id: "transcribe" | "generate";
  // The text shown to the user.
  label: string;
  // The step's status.
  status: GenerationStepStatus;
  /** 0-100 when the work reports real progress, null when it can't. */
  // A number from 0 to 100, or nothing if we can't measure the progress.
  percent: number | null;
};

// Works out the list of steps to show, from the current state.
export function generationSteps<A>(state: PipelineState<A>): GenerationStep[] {
  // While we transcribe...
  if (state.status === "transcribing") {
    // ...show two steps.
    return [
      // The first step is...
      {
        // ...the transcription...
        id: "transcribe",
        // ...with this label...
        label: "Transcribe your clip",
        // ...and it's in progress...
        status: "active",
        // ...with a percent if the browser reports one (otherwise nothing).
        percent: state.step.kind === "browser" ? state.step.step * 10 : null,
      },
      // The second step waits.
      { id: "generate", label: "Generate variants", status: "pending", percent: null },
    ];
  }
  // While we generate...
  if (state.status === "generating") {
    // ...show two steps.
    return [
      // The transcription is done (100%).
      { id: "transcribe", label: "Transcribe your clip", status: "done", percent: 100 },
      // The generation is in progress, and we can't measure its percent.
      { id: "generate", label: "Generate variants", status: "active", percent: null },
    ];
  }
  // In any other state, there are no steps to show.
  return [];
}
