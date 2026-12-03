// Isolated so jest (which can't parse import.meta) never loads it -- tests
// inject a fake WorkerLike instead. The `new URL(..., import.meta.url)`
// form is what tells the bundler to emit the worker -- and TF.js with it --
// as its own chunk, keeping both out of the page bundle.
// Starts the background worker (a separate thread) that does the heavy transcription so the page doesn't freeze.
export function createTranscribeWorker(): Worker {
  // type "module" lets the worker use import statements.
  return new Worker(new URL("./transcribe.worker.ts", import.meta.url), { type: "module" });
}
