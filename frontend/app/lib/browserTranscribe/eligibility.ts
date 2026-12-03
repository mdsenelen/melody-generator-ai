// Whether a file should be transcribed in the browser or go straight to the
// server. Decided BEFORE decoding, because decoding is the memory spike:
// decodeAudioData holds the whole clip as 32-bit float PCM. Worst case is
// 48 kHz stereo: duration x 48000 x 2 ch x 4 B = 384 KB per second, so
//   300 s -> ~115 MB  (plus a ~26 MB 22.05 kHz mono copy for Basic Pitch)
//   600 s -> ~230 MB  (the server's MAX_UPLOAD_DURATION_SEC)
// 300 s keeps the spike well inside an ordinary tab. Devices that report
// little memory (navigator.deviceMemory, Chromium-only, rounded down to a
// power of two) get a tighter cap: 120 s -> ~46 MB.
// Longest file (5 minutes) we allow in the browser path; longer ones go to the server.
export const BROWSER_MAX_DURATION_SEC = 300;
// A device with less than 4 GB memory counts as low-memory.
export const LOW_MEMORY_DEVICE_GB = 4;
// On low-memory devices we only allow 2 minutes.
export const LOW_MEMORY_MAX_DURATION_SEC = 120;
// How long we wait for the file's length before giving up (5 seconds).
const PROBE_TIMEOUT_MS = 5000;

// The reasons why a file can't be done in the browser.
export type IneligibleReason =
  "too_long" | "low_memory_too_long" | "duration_unknown" | "unsupported";

// Either "yes, eligible" with the length, or "no" with a reason.
export type Eligibility =
  { eligible: true; durationSec: number } | { eligible: false; reason: IneligibleReason };

// Pure decision function: given the length and the memory, decide if the browser can do it.
export function browserPathEligibility({
  durationSec,
  deviceMemoryGb,
}: {
  durationSec: number | null;
  deviceMemoryGb?: number;
}): Eligibility {
  // We don't know the length, so play it safe.
  if (durationSec === null) {
    return { eligible: false, reason: "duration_unknown" };
  }
  // Too long for any browser.
  if (durationSec > BROWSER_MAX_DURATION_SEC) {
    return { eligible: false, reason: "too_long" };
  }
  // Low-memory device and the file is longer than the lower limit.
  if (
    deviceMemoryGb !== undefined &&
    deviceMemoryGb < LOW_MEMORY_DEVICE_GB &&
    durationSec > LOW_MEMORY_MAX_DURATION_SEC
  ) {
    return { eligible: false, reason: "low_memory_too_long" };
  }
  // All checks passed, the browser can do it.
  return { eligible: true, durationSec };
}

// Reads the duration from the container header via an <audio> element --
// no full decode, so a 10-minute file costs nothing to reject. null when the
// browser can't read it (unsupported codec, or no metadata within the
// timeout); the server, which has ffmpeg, then handles it.
// Finds the file's length by loading only its header in a hidden audio element (cheap, no full decode).
export function probeDurationSec(file: File, timeoutMs = PROBE_TIMEOUT_MS): Promise<number | null> {
  // A promise that resolves with the seconds, or null if unknown.
  return new Promise((resolve) => {
    // An audio element that is never shown on the page.
    const audio = document.createElement("audio");
    // A temporary local URL that points to the file.
    const url = URL.createObjectURL(file);
    // Clean up everything and return the answer.
    const finish = (value: number | null) => {
      window.clearTimeout(timer);
      audio.removeAttribute("src");
      audio.load();
      // Release the temporary URL.
      URL.revokeObjectURL(url);
      resolve(value);
    };
    // If the browser doesn't answer in 5 seconds, give up (null).
    const timer = window.setTimeout(() => finish(null), timeoutMs);
    // Only load the metadata, not the whole audio.
    audio.preload = "metadata";
    // Metadata loaded: return the length if it is a real positive number.
    audio.onloadedmetadata = () =>
      finish(Number.isFinite(audio.duration) && audio.duration > 0 ? audio.duration : null);
    // If the file can't be read, return null.
    audio.onerror = () => finish(null);
    // Point the element at the file to start loading.
    audio.src = url;
  });
}

// Does this browser have Web Workers and OfflineAudioContext? Without them we can't do it here.
function supportsBrowserTranscription(): boolean {
  return typeof Worker !== "undefined" && typeof OfflineAudioContext !== "undefined";
}

// The one function the app calls: "can the browser transcribe this file?"
export async function checkBrowserEligibility(file: File): Promise<Eligibility> {
  if (!supportsBrowserTranscription()) {
    // If the browser can't do it, say so right away.
    return { eligible: false, reason: "unsupported" };
  }
  // Read the memory size (only Chrome-like browsers provide it; otherwise it's undefined).
  const deviceMemoryGb = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  // Get the length and combine it with the memory to decide.
  return browserPathEligibility({ durationSec: await probeDurationSec(file), deviceMemoryGb });
}
