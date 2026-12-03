/// <reference lib="webworker" />
// The ONLY module that imports TF.js / Basic Pitch. Loaded via
// createWorker.ts's `new URL(..., import.meta.url)`, so all of it lands in
// the worker chunk and never in a page bundle.
// Must stay the first import: ES modules evaluate in import order, and the
// `window` shim has to exist before TF.js does (see installWindowShim).
// Must be imported first: it fixes the missing "window" before TF.js loads.
import "./workerWindowShim";
// The Basic Pitch model code and two helpers that turn model output into notes.
import { BasicPitch, noteFramesToTime, outputToNotesPoly } from "@spotify/basic-pitch";
// TensorFlow.js, the library that runs the model.
import * as tf from "@tensorflow/tfjs";
// Pinned to the exact @tensorflow/tfjs version @spotify/basic-pitch resolves
// (package.json) -- a core/backend version mismatch fails at runtime.
// Tells TF.js where its WebAssembly files are.
import { setWasmPaths } from "@tensorflow/tfjs-backend-wasm";
import type { TfjsBackend } from "../../../src/domain/contracts/job";
import type { BasicPitchNote, WorkerRequest, WorkerResponse } from "./protocol";
import { attachTranscribeHandlers, StageError } from "./workerScope";

// The worker's own global object.
const scope = self as unknown as DedicatedWorkerGlobalScope;

// Python basic-pitch==0.4.0's predict() defaults, so browser and server
// notes stay close: onset_threshold 0.5, frame_threshold 0.3,
// minimum_note_length 127.70 ms = round(0.1277 s x 22050/256 fps) = 11 frames
// (the TS default is 5 frames, which would keep many more short notes).
// Settings that decide what counts as a note. They match the Python server so both give similar notes.
const ONSET_THRESHOLD = 0.5;
const FRAME_THRESHOLD = 0.3;
const MIN_NOTE_LENGTH_FRAMES = 11;

// Short helper: send a message to the page.
function post(message: WorkerResponse) {
  scope.postMessage(message);
}

// Explicit order: WebGL needs OffscreenCanvas inside a worker; wasm is the
// next-fastest everywhere else; cpu is the always-available floor.
// tf.setBackend resolves false (rather than throwing) when a backend fails
// to initialise, so both outcomes move on to the next candidate.
// Pick the fastest TF.js backend that works: webgl (graphics card), then wasm, then cpu.
async function selectBackend(wasmPath: string): Promise<TfjsBackend> {
  // Tell the wasm backend where its files are.
  setWasmPaths(wasmPath);
  // OffscreenCanvas is needed for webgl inside a worker, so we only try webgl if it exists.
  const candidates: TfjsBackend[] =
    typeof OffscreenCanvas !== "undefined" ? ["webgl", "wasm", "cpu"] : ["wasm", "cpu"];
  // Try each backend in order.
  for (const name of candidates) {
    try {
      // If it starts, wait until it's ready and use it.
      if (await tf.setBackend(name)) {
        await tf.ready();
        return name;
      }
      // It failed: just try the next one.
    } catch {
      // try the next backend
    }
  }
  // Nothing worked: report a backend error.
  throw new StageError("backend", "No TF.js backend could be initialised");
}

// The whole job: choose backend, load model, run it, send back notes.
async function transcribe({ audio, modelUrl, wasmPath }: WorkerRequest) {
  // Choose the backend.
  const backend = await selectBackend(wasmPath);
  // Log which one is used.
  console.info(`[basic-pitch worker] tfjs backend: ${backend}`);

  let model: tf.GraphModel;
  // Load the model files.
  try {
    model = await tf.loadGraphModel(modelUrl);
  } catch (error) {
    // If loading fails, report it as a model error.
    throw new StageError("model", error);
  }

  // Will collect the model's output for every audio frame.
  const frames: number[][] = [];
  // Frames = which pitches are active, onsets = when a note starts.
  const onsets: number[][] = [];
  try {
    // Run the model over the audio in small windows.
    await new BasicPitch(Promise.resolve(model)).evaluateModel(
      audio,
      // Each window gives us more frames and onsets; collect them.
      (f, o) => {
        frames.push(...f);
        onsets.push(...o);
      },
      // Send progress (0..1) to the page so the UI can show a bar.
      (fraction) => post({ type: "progress", fraction }),
    );
  } catch (error) {
    // If the model run fails, report it as an inference error.
    throw new StageError("inference", error);
  } finally {
    // Always free the model's memory.
    model.dispose();
  }

  // Turn frames and onsets into notes, and then the note positions into seconds.
  // Pitch bends are skipped: the server drops them from note events too.
  const notes: BasicPitchNote[] = noteFramesToTime(
    outputToNotesPoly(frames, onsets, ONSET_THRESHOLD, FRAME_THRESHOLD, MIN_NOTE_LENGTH_FRAMES),
  ).map(({ startTimeSeconds, durationSeconds, pitchMidi, amplitude }) => ({
    startTimeSeconds,
    durationSeconds,
    pitchMidi,
    amplitude,
  }));
  // Send the finished notes and the backend name to the page.
  post({ type: "done", notes, backend });
}

// Start listening for requests from the page.
attachTranscribeHandlers(scope, transcribe);
