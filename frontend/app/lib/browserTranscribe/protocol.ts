import type { TfjsBackend } from "../../../src/domain/contracts/job";

// The messages the page and the worker send each other.
// Messages between transcribeInBrowser (main thread) and
// transcribe.worker.ts. Type-only on purpose: importing this file must
// never pull TF.js into the main bundle.

// Basic Pitch's NoteEventTime, minus pitch bends (the server drops them too).
// One detected note: when it starts, how long it lasts, which pitch, how loud.
export type BasicPitchNote = {
  startTimeSeconds: number;
  durationSeconds: number;
  pitchMidi: number;
  amplitude: number;
};

// What the page sends to the worker: the audio and where to find the model files.
export type WorkerRequest = {
  type: "transcribe";
  // The audio is mono at 22,050 Hz, as the model needs.
  // 22050 Hz mono -- Basic Pitch's required input rate.
  audio: Float32Array;
  modelUrl: string;
  wasmPath: string;
};

// Where it failed: choosing a backend, loading the model, or running the model.
export type WorkerFailureStage = "backend" | "model" | "inference";

// What the worker sends back: progress updates, the finished notes, or an error.
export type WorkerResponse =
  | { type: "progress"; fraction: number }
  | { type: "done"; notes: BasicPitchNote[]; backend: TfjsBackend }
  | { type: "error"; stage: WorkerFailureStage; message: string };
