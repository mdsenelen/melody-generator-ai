"use client";

// Zustand: a small tool for global state.
import { create } from "zustand";
// Its tools to save the state in the browser's storage.
import { createJSONStorage, persist } from "zustand/middleware";

// A short summary of the analysis.
export type TranscriptionSummary = {
  // The chords found.
  chords: string[];
  // The key.
  key: string;
  // The mood.
  moodLabel: "happy" | "sad" | "neutral";
  // How many notes there are for each of the 12 note names.
  pitchHistogram: number[];
};

// Everything we remember about the last upload.
export type UploadSession = {
  // The id of the upload.
  uploadId: string;
  // The file name on the server.
  filename: string;
  // The name to show.
  sourceName: string;
  // The summary of the analysis.
  transcription: TranscriptionSummary;
  // The completed transcribe job this upload produced, when there is one --
  // lets generate-variants skip re-transcribing the same audio (see
  // app/generate-variants/page.tsx). Optional: a direct upload on
  // generate-variants itself (no prior /analyse trip) has no job to point at.
  // The id of the job, if there is one. It lets the variants page skip transcribing again.
  jobId?: string;
  // The clip window (seconds) last analysed, so coming back to /analyse
  // reopens on the same section instead of the default one.
  // The part of the clip the user analysed last, in seconds.
  clipWindow?: { start: number; end: number };
};

// The state, and the functions that change it.
type SessionState = {
  // The last upload, or nothing.
  lastUpload: UploadSession | null;
  // A function to save the last upload.
  setLastUpload: (session: UploadSession) => void;
  // A function to forget it.
  clearLastUpload: () => void;
};

// On the server there's no sessionStorage, so we use an empty fake one there.
// sessionStorage doesn't exist during Next.js server rendering; fall back to
// a no-op storage there so the store can be imported by client components
// without throwing on the server render pass.
// The fake storage.
const noopStorage = {
  // It never has anything.
  getItem: () => null,
  // It saves nothing.
  setItem: () => {},
  // It deletes nothing.
  removeItem: () => {},
};

// Our store. Anywhere in the app, we can read the last upload from it.
export const useSessionStore = create<SessionState>()(
  // "persist" saves it to the browser.
  persist(
    // The starting state and the functions.
    (set) => ({
      // At the start, no upload.
      lastUpload: null,
      // Save an upload.
      setLastUpload: (session) => set({ lastUpload: session }),
      // Forget the upload.
      clearLastUpload: () => set({ lastUpload: null }),
    }),
    {
      // The key it's saved under.
      name: "melody-session",
      // Use sessionStorage (kept for this tab only), or the fake one on the server.
      storage: createJSONStorage(() =>
        typeof window !== "undefined" ? window.sessionStorage : noopStorage,
      ),
    },
  ),
);
