// Side-effect module: transcribe.worker.ts imports this FIRST, so the shim
// is in place before TF.js's own modules evaluate -- a call in the worker's
// body would only run after every import had. See installWindowShim.
// Needs to run before TF.js loads, so this tiny file is imported first.
import { installWindowShim } from "./workerScope";

// Apply the fix to the worker's own global object.
installWindowShim(self);
