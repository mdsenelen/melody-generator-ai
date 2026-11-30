"use client";

// The React tools for state, effects and refs.
import { useEffect, useRef, useState, useCallback } from "react";
// Pitchy: a small library that finds the pitch of a sound.
import { PitchDetector } from "pitchy";
// Our own helper functions for pitches.
import {
  frequencyToMidi,
  midiToPitchClass,
  midiToNoteName,
  isInPlayableRange,
  CLARITY_THRESHOLD,
} from "../utils/pitch";

// What the hook tells the page about the sound right now.
export type AudioAnalyzerState = {
  currentNote: string | null; // e.g. "A4"
  currentFrequency: number | null; // Hz
  pitchClass: number | null; // 0–11 (index into NOTE_NAMES)
  clarity: number; // 0–1 confidence from Pitchy
  noteHistogram: number[]; // length 12, accumulated count per pitch class
};

// The state when nothing is playing.
const INITIAL_STATE: AudioAnalyzerState = {
  // No note.
  currentNote: null,
  // No frequency.
  currentFrequency: null,
  // No pitch class.
  pitchClass: null,
  // Zero clarity.
  clarity: 0,
  // A list of 12 zeros: one counter for each note name.
  noteHistogram: new Array(12).fill(0),
};

// Listens to the microphone and finds the pitch many times per second.
export function useAudioAnalyzer(stream: MediaStream | null, enabled: boolean): AudioAnalyzerState {
  // The state that the page reads.
  const [state, setState] = useState<AudioAnalyzerState>(INITIAL_STATE);

  // Refs hold the Web Audio graph nodes so we can tear them down cleanly
  // A ref keeps the audio context (the audio "engine") between renders.
  const audioCtxRef = useRef<AudioContext | null>(null);
  // And the analyser, the part that gives us the raw samples.
  const analyserRef = useRef<AnalyserNode | null>(null);
  // And the id of the next animation frame, so we can cancel it.
  const rafRef = useRef<number | null>(null);
  // Pitchy detector instance — created once per stream, reused every frame
  // And the Pitchy detector.
  const detectorRef = useRef<PitchDetector<Float32Array> | null>(null);
  // Buffer reused every frame to avoid per-frame allocations
  // And the list we fill with samples each frame.
  const bufferRef = useRef<Float32Array<ArrayBuffer> | null>(null);

  // Stops everything and cleans up.
  const stopAnalysis = useCallback(() => {
    // If there's a scheduled frame...
    if (rafRef.current !== null) {
      // ...cancel it...
      cancelAnimationFrame(rafRef.current);
      // ...and forget it.
      rafRef.current = null;
    }
    // Disconnect the analyser.
    analyserRef.current?.disconnect();
    // Forget it.
    analyserRef.current = null;
    // Close the audio engine.
    audioCtxRef.current?.close();
    // Forget it.
    audioCtxRef.current = null;
    // Forget the detector.
    detectorRef.current = null;
    // Forget the buffer.
    bufferRef.current = null;
  }, []);

  // Starts or stops the listening when the stream or "enabled" changes.
  useEffect(() => {
    // If we're not enabled, or have no stream...
    if (!enabled || !stream) {
      // ...stop everything...
      stopAnalysis();
      // ...reset the state...
      setState(INITIAL_STATE);
      // ...and stop here.
      return;
    }

    // --- Build the Web Audio graph ---
    // Create the audio engine.
    const audioCtx = new AudioContext();
    // Create the analyser.
    const analyser = audioCtx.createAnalyser();

    // fftSize is how many samples we look at. 2048 is a good balance of detail and speed.
    // fftSize must be a power of 2. 2048 gives good frequency resolution (~21 Hz per bin at 44.1 kHz)
    // while still being fast enough for real-time use.
    // Look at 2048 samples at a time.
    analyser.fftSize = 2048;
    // No smoothing: we want the raw sound.
    analyser.smoothingTimeConstant = 0; // no smoothing — we want raw frames for pitch detection

    // Turn the microphone stream into an audio source.
    const source = audioCtx.createMediaStreamSource(stream);
    // Plug it into the analyser.
    source.connect(analyser);
    // We do NOT plug it into the speakers, so there's no feedback.
    // Deliberately NOT connecting to audioCtx.destination — avoids mic feedback

    // Remember the audio engine.
    audioCtxRef.current = audioCtx;
    // Remember the analyser.
    analyserRef.current = analyser;

    // Make the Pitchy detector, with the same size.
    // Create Pitchy detector sized to match the analyser buffer
    detectorRef.current = PitchDetector.forFloat32Array(analyser.fftSize);
    // Make the buffer that will hold the samples. We reuse it every frame.
    bufferRef.current = new Float32Array(
      new ArrayBuffer(analyser.fftSize * Float32Array.BYTES_PER_ELEMENT),
    );

    // Histogram accumulated across this recording session
    // A list of 12 counters, one for each note name, filled during this recording.
    const histogram = new Array<number>(12).fill(0);

    // --- rAF loop: runs every browser frame (~16 ms at 60fps) ---
    // The frame counter.
    let frameCount = 0;
    // The loop that runs on every screen frame.
    const loop = () => {
      // We only analyse every second frame: it halves the work.
      // Skip analysis on odd frames — reduces Pitchy work to ~30fps while rAF stays at 60fps
      // If it's an odd frame...
      if (++frameCount % 2 !== 0) {
        // ...schedule the next frame...
        rafRef.current = requestAnimationFrame(loop);
        // ...and stop here.
        return;
      }

      // Get the analyser.
      const analyserNode = analyserRef.current;
      // Get the detector.
      const detector = detectorRef.current;
      // Get the buffer.
      const buffer = bufferRef.current;

      // If any is missing, stop the loop.
      if (!analyserNode || !detector || !buffer) return;

      // Fill buffer with time-domain audio samples (range -1 to +1)
      // Fill the buffer with the sound samples (between -1 and 1).
      analyserNode.getFloatTimeDomainData(buffer);

      // Ask Pitchy for the best pitch estimate
      // Ask Pitchy: what is the pitch (frequency) and how sure is it (clarity)?
      const [frequency, clarity] = detector.findPitch(buffer, audioCtx.sampleRate);

      // If it's sure enough and in a playable range...
      if (clarity >= CLARITY_THRESHOLD && isInPlayableRange(frequency)) {
        // ...turn the frequency into a MIDI note number...
        const midi = frequencyToMidi(frequency);
        // ...then into a note name index (0 to 11)...
        const pc = midiToPitchClass(midi);
        // ...and into a name like "A4".
        const noteName = midiToNoteName(midi);

        // Add one to that note's counter.
        histogram[pc] += 1;

        // Update the state with the note.
        setState({
          // The note's name.
          currentNote: noteName,
          // The frequency, rounded.
          currentFrequency: Math.round(frequency),
          // The note's index.
          pitchClass: pc,
          // How sure Pitchy is.
          clarity,
          // Spread to create a new array reference so React re-renders
          // A new copy of the histogram, so React sees the change and redraws.
          noteHistogram: [...histogram],
        });
        // Otherwise it was noise, silence or breath.
      } else {
        // Signal present but not pitched (noise, silence, breath) — keep histogram, clear current note
        // Update the state.
        setState((prev) => ({
          // Keep what we had...
          ...prev,
          // ...but clear the current note...
          currentNote: null,
          // ...and the frequency...
          currentFrequency: null,
          // ...and the note index...
          pitchClass: null,
          // ...and update the clarity.
          clarity,
        }));
      }

      // Schedule the next frame.
      rafRef.current = requestAnimationFrame(loop);
    };

    // Start the loop.
    rafRef.current = requestAnimationFrame(loop);

    // When the effect is cleaned up...
    return () => {
      // ...stop everything.
      stopAnalysis();
    };
    // Run this again if the stream or "enabled" changes.
  }, [stream, enabled, stopAnalysis]);

  // Give the state to the page.
  return state;
}
