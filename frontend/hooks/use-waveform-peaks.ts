"use client";

// The React tools for state and effects.
import { useEffect, useState } from "react";

// The function that decodes an audio file into numbers.
import { decodeToMono22050 } from "../app/lib/browserTranscribe/decode";
// The function that turns those numbers into a waveform.
import { waveformPeaks } from "../src/domain/noteRoll";

// The waveform has 1600 bars.
const BUCKETS = 1600;

// The states: nothing yet, loading, ready (with the bars), or an error.
export type WaveformState =
  | { status: "idle" }
  | { status: "loading" }
  | { status: "ready"; peaks: Float32Array }
  | { status: "error" };

/**
 * Decodes the picked file (native, off-thread decodeAudioData) and reduces it
 * to a fixed-size envelope. The raw samples are dropped right after; only the
 * 1600-float envelope is kept. A failure only costs the waveform lane, never
 * the piano roll, so it is a state, not a thrown error.
 */
// Turns a file into a waveform. If something fails, only the waveform is missing, not the whole page.
export function useWaveformPeaks(file: File | null): WaveformState {
  // Remembers which file the result belongs to, and the result.
  const [state, setState] = useState<{ file: File; value: WaveformState } | null>(null);

  // Run when the file changes.
  useEffect(() => {
    // If there's no file, do nothing.
    if (!file) return;
    // A flag: if the file changes before we finish, we drop the old result.
    let cancelled = false; // decodeAudioData has no abort signal; drop stale results instead
    // Decode the file into audio numbers.
    decodeToMono22050(file)
      // When it's done...
      .then(({ audio }) => {
        // ...and the file didn't change meanwhile...
        if (!cancelled) {
          // ...save the waveform bars.
          setState({ file, value: { status: "ready", peaks: waveformPeaks(audio, BUCKETS) } });
        }
      })
      // If decoding fails...
      .catch(() => {
        // ...and the file didn't change meanwhile, save "error".
        if (!cancelled) setState({ file, value: { status: "error" } });
      });
    // When the file changes or the page goes away...
    return () => {
      // ...tell the pending work to be ignored.
      cancelled = true;
    };
    // Run this again whenever "file" changes.
  }, [file]);

  // No file means nothing to show.
  if (!file) return { status: "idle" };
  // If the saved result is for this file, use it. Otherwise we're still loading.
  return state?.file === file ? state.value : { status: "loading" };
}
