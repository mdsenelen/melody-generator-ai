"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { MidiParseError, parseMidi, type PlayableNote } from "../app/lib/midi";

// Client-side playback of the base64 MIDI the generation endpoints return.
// Tone.js is loaded with a dynamic import() inside the play handler -- never at
// module scope -- so it stays out of SSR and the initial bundle, and the
// AudioContext is only created after a user gesture.

export type MidiPlayerState =
  | { status: "empty" }
  | { status: "idle"; durationSec: number }
  | { status: "loading"; durationSec: number }
  | { status: "playing"; durationSec: number; positionSec: number }
  | { status: "paused"; durationSec: number; positionSec: number }
  | { status: "error"; message: string };

export type MidiPlayer = {
  state: MidiPlayerState;
  toggle: () => void;
  stop: () => void;
};

// Folder (inside /public) where the piano sound files live.
const SAMPLE_BASE_URL = "/audio/piano/";
// Salamander Grand Piano, every tritone C2-C6 (Tone.Sampler pitch-shifts to
// fill the gaps). Keys are scientific pitch names; "#" -> "s" in the filename.
const SAMPLE_URLS: Record<string, string> = {
  C2: "C2.mp3",
  "F#2": "Fs2.mp3",
  C3: "C3.mp3",
  "F#3": "Fs3.mp3",
  C4: "C4.mp3",
  "F#4": "Fs4.mp3",
  C5: "C5.mp3",
  "F#5": "Fs5.mp3",
  C6: "C6.mp3",
};

// How often (in ms) we ask the player "where are you now?" so the UI can show progress.
const POSITION_POLL_MS = 200;

// The type of the whole Tone.js library. We only import it later, when the user presses play.
type ToneModule = typeof import("tone");

// A tiny description of Tone's transport (the "play head"): where it is, and start/pause/stop.
type Transport = {
  seconds: number;
  position: string | number;
  start: (time?: string | number) => unknown;
  pause: (time?: string | number) => unknown;
  stop: (time?: string | number) => unknown;
  cancel: (after?: number) => unknown;
};

// The sampler is the piano: it holds the sound files and plays notes.
type Sampler = { dispose: () => void; toDestination: () => unknown };
// The part is the list of notes with their start times.
type Part = { dispose: () => void; start: (time: number) => unknown };
// Everything we create for one playback, kept together so we can clean it up in one go.
type Graph = { sampler: Sampler; part: Part; transport: Transport };

// The hook takes the melody as base64 text and gives back the player state plus toggle/stop buttons.
export function useMidiPlayer(midiB64: string | null): MidiPlayer {
  // Turn the base64 text into a note list once, and only again when the melody changes.
  const parsed = useMemo(() => {
    // No melody at all is fine: it just means an empty list.
    if (!midiB64) return { ok: true as const, notes: [] as PlayableNote[], durationSec: 0 };
    try {
      // Read the MIDI bytes and get the notes and the total length.
      const { notes, durationSec } = parseMidi(midiB64);
      return { ok: true as const, notes, durationSec };
    } catch (error) {
      // If the file is broken, remember an error message instead of crashing the page.
      return {
        ok: false as const,
        message:
          error instanceof MidiParseError
            ? "This melody couldn't be read for playback."
            : "This melody couldn't be prepared for playback.",
      };
    }
  }, [midiB64]);

  // Does this melody have at least one note to play?
  const hasNotes = parsed.ok && parsed.notes.length > 0;
  // Total length in seconds (0 when there is nothing to play).
  const durationSec = parsed.ok ? parsed.durationSec : 0;

  // Pick the starting state: error if parsing failed, idle if we can play, empty if there are no notes.
  const initialState: MidiPlayerState = !parsed.ok
    ? { status: "error", message: parsed.message }
    : hasNotes
      ? { status: "idle", durationSec }
      : { status: "empty" };

  // The state the UI reads. It starts from the value we just worked out.
  const [state, setState] = useState<MidiPlayerState>(initialState);

  // Holds the pile of Tone objects while something is playing (null when nothing is).
  const graphRef = useRef<Graph | null>(null);
  // Holds the Tone library after the first load, so we only import it once.
  const toneRef = useRef<ToneModule | null>(null);
  // Holds the timer id for the progress polling.
  const pollRef = useRef<ReturnType<typeof setInterval> | null>(null);
  // Bumped whenever the source changes or the component unmounts, so an
  // in-flight sampler load knows it has been superseded and bails.
  const loadTokenRef = useRef(0);

  const stopPolling = useCallback(() => {
    if (pollRef.current !== null) {
      clearInterval(pollRef.current);
      pollRef.current = null;
    }
  }, []);

  // Clean everything up: stop the timer, stop the transport and throw away the piano and the notes.
  const teardown = useCallback(() => {
    stopPolling();
    const graph = graphRef.current;
    if (graph) {
      // Wrapped in try/catch because a half-built setup can throw while being disposed, and that's fine.
      try {
        graph.transport.stop();
        graph.transport.cancel(0);
        graph.part.dispose();
        graph.sampler.dispose();
      } catch {
        // disposing a half-built graph is best-effort
      }
      graphRef.current = null;
    }
  }, [stopPolling]);

  // When the melody changes (or the page closes) we reset to the start and clean up.
  // Reset when the MIDI source changes (and tear down on unmount). initialState
  // is derived from midiB64, so keying the effect on midiB64 is enough.
  const initialStateRef = useRef(initialState);
  initialStateRef.current = initialState;
  // On every change: invalidate any load in progress, clean up, and go back to the starting state.
  useEffect(() => {
    loadTokenRef.current += 1;
    teardown();
    setState(initialStateRef.current);
    // On unmount: do the same cleanup so no sound keeps playing after the user leaves.
    return () => {
      loadTokenRef.current += 1;
      teardown();
    };
  }, [midiB64, teardown]);

  // Start a timer that reads the play head every 200 ms and updates the progress.
  const startPolling = useCallback(() => {
    stopPolling();
    pollRef.current = setInterval(() => {
      const graph = graphRef.current;
      if (!graph) return;
      const positionSec = graph.transport.seconds;
      // If we reached the end of the melody, stop and rewind to zero.
      if (durationSec > 0 && positionSec >= durationSec) {
        graph.transport.stop();
        graph.transport.position = 0;
        stopPolling();
        setState({ status: "paused", durationSec, positionSec: 0 });
        return;
      }
      // Otherwise just report the current position.
      setState({ status: "playing", durationSec, positionSec });
    }, POSITION_POLL_MS);
  }, [durationSec, stopPolling]);

  // The "press play for the first time" flow: load Tone, load the piano, schedule the notes, start.
  const startPlayback = useCallback(async () => {
    // Nothing to play? Do nothing.
    if (!parsed.ok || parsed.notes.length === 0) return;
    // Remember which load this is, so we can tell later if it got replaced by a newer one.
    const token = loadTokenRef.current;
    // Show the loading state while the piano samples download.
    setState({ status: "loading", durationSec });

    try {
      // Import Tone.js only now (first play), so it isn't in the first page download.
      let Tone = toneRef.current;
      if (!Tone) {
        Tone = await import("tone");
        toneRef.current = Tone;
      }
      // Browsers only allow sound after a user click, so we start the audio context here.
      await Tone.start();
      // If the melody changed while we were waiting, quit quietly.
      if (token !== loadTokenRef.current) return;

      // Create the piano and wait until all its sound files are loaded.
      const sampler = await new Promise<Sampler>((resolve, reject) => {
        const s: Sampler = new Tone!.Sampler({
          urls: SAMPLE_URLS,
          baseUrl: SAMPLE_BASE_URL,
          onload: () => resolve(s),
          onerror: (err: Error) => reject(err),
        }) as unknown as Sampler;
      });
      // Same check again: if this load was replaced while the files downloaded, throw the piano away.
      if (token !== loadTokenRef.current) {
        sampler.dispose();
        return;
      }
      // Connect the piano to the speakers.
      sampler.toDestination();

      // Build the list of notes to play. For each note Tone calls us with the exact time to play it.
      const part = new Tone.Part(
        (time: number, note: PlayableNote) => {
          (
            sampler as unknown as {
              triggerAttackRelease: (n: string, d: number, t: number, v: number) => void;
            }
          ).triggerAttackRelease(note.name, note.duration, time, note.velocity);
        },
        // Pairs of [time, note]: this is the format Tone.Part wants.
        parsed.notes.map((note) => [note.time, note] as [number, PlayableNote]),
      ) as unknown as Part;
      // Schedule the notes from the very beginning.
      part.start(0);

      // Get the global transport (the play head) and rewind it to zero.
      const transport = Tone.getTransport() as unknown as Transport;
      transport.position = 0;
      graphRef.current = { sampler, part, transport };
      // Hit play.
      transport.start();
      // Now the UI can show "playing", and the timer keeps the progress updated.
      setState({ status: "playing", durationSec, positionSec: 0 });
      startPolling();
      // Anything went wrong (no audio support, files failed to load): clean up and show a friendly error.
    } catch {
      // But if this load is already outdated, don't show an error for it.
      if (token !== loadTokenRef.current) return;
      teardown();
      setState({ status: "error", message: "Playback isn't available in this browser." });
    }
  }, [parsed, durationSec, startPolling, teardown]);

  // The play/pause button handler: it does a different thing depending on the current state.
  const toggle = useCallback(() => {
    // Playing -> pause, and stop the progress timer.
    if (state.status === "playing") {
      graphRef.current?.transport.pause();
      stopPolling();
      setState({ status: "paused", durationSec, positionSec: state.positionSec });
      return;
    }
    // Paused -> continue from where we stopped.
    if (state.status === "paused") {
      graphRef.current?.transport.start();
      setState({ status: "playing", durationSec, positionSec: state.positionSec });
      startPolling();
      return;
    }
    // Idle -> first play, so do the full loading flow.
    if (state.status === "idle") {
      void startPlayback();
    }
  }, [state, durationSec, startPlayback, startPolling, stopPolling]);

  // The stop button: rewind to zero.
  const stop = useCallback(() => {
    const graph = graphRef.current;
    stopPolling();
    // If something is loaded, stop it and show "paused at 0".
    if (graph) {
      graph.transport.stop();
      graph.transport.position = 0;
      setState({ status: "paused", durationSec, positionSec: 0 });
      // If nothing is loaded yet, just go back to idle.
    } else if (hasNotes) {
      setState({ status: "idle", durationSec });
    }
  }, [durationSec, hasNotes, stopPolling]);

  // Hand the state and the two buttons to the component.
  return { state, toggle, stop };
}
