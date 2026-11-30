"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";

import { AudioRecorder } from "../../components/audio-recorder";
import { ChordDiagram } from "../../components/chord-diagram";
import { ClipRange, type ClipWindow } from "../../components/clip-range";
import ErrorBoundary from "../../components/error-boundary";
import { ErrorToast } from "../../components/error-toast";
import { NoteRoll } from "../../components/note-roll";
import { Spinner } from "../../components/spinner";
import { buttonClass } from "../../components/ui/button";
import { Card } from "../../components/ui/card";
import { WarningBanner } from "../../components/ui/feedback";
import { ChordSequence } from "../../components/ui/chord-sequence";
import { MoodBadge, StatusBadge } from "../../components/ui/badge";
import { ChordName } from "../../components/ui/chord-name";
import { PitchHistogram } from "../../components/ui/pitch-histogram";
import { Label, SectionHeading } from "../../components/ui/text";
import { UploadButton, type UploadSuccessPayload } from "../../components/upload-button";
import {
  runBrowserTranscription,
  type StoredUpload,
} from "../lib/browserTranscribe/runBrowserTranscription";
import { formatTranscribeLog, type TranscribePath } from "../lib/transcribeTiming";
import { retryOnWakeup } from "../lib/retryOnWakeup";
import { useSessionStore } from "../lib/session-store";
import { createTranscribeJob, pollTranscribeJob } from "../lib/transcribeJob";
import { topPitchClasses } from "../../utils/pitch";
import { uploadWhenAwake } from "../lib/uploadWhenAwake";
import { useClipAnalysis } from "../../hooks/use-clip-analysis";
import { useRestoredTranscription } from "../../hooks/use-restored-transcription";
import { usePipeline } from "../../hooks/use-pipeline";
import { useWaveformPeaks } from "../../hooks/use-waveform-peaks";
import type { TranscriptionResult } from "../../src/domain/contracts/job";
import { isCancellation, toTranscriptionError } from "../../src/domain/errors";
import { SLOW_AFTER_MS, sourceFile, sourceName, type AudioSource } from "../../src/domain/pipeline";
import { describeTranscription } from "../../src/domain/statusCopy";

// The transcription result, plus the file name, the uploaded file name and the job id.
type Transcription = TranscriptionResult & {
  sourceName: string;
  uploadedFilename: string;
  jobId: string;
};

// By default we analyse the first 60 seconds.
const DEFAULT_CLIP_SEC = 60;

// Seconds to "m:ss" text (for example 75 becomes 1:15).
function formatDuration(seconds: number) {
  const totalSeconds = Math.round(seconds);
  const minutes = Math.floor(totalSeconds / 60);
  const remainingSeconds = totalSeconds % 60;
  return `${minutes}:${remainingSeconds.toString().padStart(2, "0")}`;
}

function summariseChords(chords: string[]) {
  // detected_chords is already in playback order (one label per analysis
  // window). Keep that order for the progression view; collapse immediate
  // repeats so "C C C Am" reads as "C → Am".
  // The chords in order, with repeated neighbours merged.
  const sequence: string[] = [];
  for (const chord of chords) {
    if (sequence[sequence.length - 1] !== chord) {
      sequence.push(chord);
    }
  }

  // Count how often each chord appears.
  const counts = new Map<string, number>();
  for (const chord of chords) {
    counts.set(chord, (counts.get(chord) ?? 0) + 1);
  }
  // Sort chords from most to least used.
  const mostCommon = [...counts.entries()]
    .sort((a, b) => b[1] - a[1])
    .map(([chord, count]) => ({ chord, count }));

  // Give back both the ordered list and the counts.
  return { sequence, mostCommon };
}

// Turn base64 audio into a temporary URL the <audio> player can use.
function createAudioObjectUrl(base64Audio: string, mimeType: string) {
  const bytes = Uint8Array.from(atob(base64Audio), (character) => character.charCodeAt(0));
  return URL.createObjectURL(new Blob([bytes], { type: mimeType }));
}

// The Analyse page: upload or record audio, transcribe it, and look at the analysis.
export default function AnalysePage() {
  // Is the recorder panel open?
  const [showRecorder, setShowRecorder] = useState(false);
  // The microphone is capturing right now (not merely the recorder panel open).
  const [isCapturing, setIsCapturing] = useState(false);
  // The part of the audio we analyse (start and end in seconds).
  const [clipWindow, setClipWindow] = useState<ClipWindow>({ start: 0, end: DEFAULT_CLIP_SEC });
  // Temporary URL for the audio preview.
  const [previewAudioUrl, setPreviewAudioUrl] = useState<string | null>(null);
  // An upload that failed before any transcription started (UploadButton).
  // An upload error shown as a toast.
  const [uploadError, setUploadError] = useState<string | null>(null);
  // The run state machine (idle, transcribing, completed, failed) and its controls.
  const {
    state: pipeline,
    dispatch,
    start,
    dismissError: dismissFailure,
  } = usePipeline<Transcription>();

  // True while the transcription is running.
  const isTranscribing = pipeline.status === "transcribing";
  // The finished transcription, or null.
  const transcription = pipeline.status === "completed" ? pipeline.artifact : null;
  // The chosen audio file.
  const selectedFile = pipeline.status === "idle" ? null : sourceFile(pipeline.source);
  // Its display name.
  const sourceLabel = pipeline.status === "idle" ? null : sourceName(pipeline.source);
  // A job lost to a restart is a known server event, not a failure on the
  // user's end, so it never raises the red toast.
  // The message for the red error toast, or null if there is nothing to show.
  const errorMessage =
    uploadError ??
    (pipeline.status === "failed" && !pipeline.dismissed && pipeline.error.code !== "job_lost"
      ? pipeline.error.message
      : null);

  // Hide the error: both the upload error and the run error.
  const dismissError = useCallback(() => {
    setUploadError(null);
    dismissFailure();
  }, [dismissFailure]);

  // Clip analysis is a query per (job, window): a new transcription or a
  // new window moves to a new key, and the request for the old one is
  // aborted (see useClipAnalysis).
  // The analysis of the chosen window. It reloads when the job or the window changes.
  const { state: analysis, reanalyse } = useClipAnalysis(
    transcription ? { jobId: transcription.jobId, window: clipWindow } : null,
  );
  // The data, only when it is ready.
  const analysisData = analysis.status === "ready" ? analysis.data : null;
  // The waveform picture of the audio (only when there is a transcription).
  const waveform = useWaveformPeaks(transcription ? selectedFile : null);

  // Coming back to this page (from Progressions, or Back from the result
  // page) brings the earlier analysis back, once, unless the user has already
  // started or cancelled something here.
  // The earlier result from this session, if there is one.
  const restored = useRestoredTranscription();
  // Remember that we already handled an earlier run, so we do it only once.
  const handledEarlierRunRef = useRef(false);
  // Restore the earlier result when the user comes back to this page.
  useEffect(() => {
    // Do nothing if there is nothing to restore, or it was handled, or something is already running.
    if (!restored || handledEarlierRunRef.current || pipeline.status !== "idle") return;
    handledEarlierRunRef.current = true;
    // Start a run that is already finished, and put the old result into it.
    const { runId } = start({ kind: "session", sourceName: restored.sourceName });
    dispatch({
      type: "completed",
      runId,
      artifact: {
        ...restored.result,
        sourceName: restored.sourceName,
        uploadedFilename: restored.uploadedFilename,
        jobId: restored.jobId,
      },
    });
    // Restore the window that was used before, or use the default.
    setClipWindow(
      restored.clipWindow ?? {
        start: 0,
        end: Math.min(DEFAULT_CLIP_SEC, Math.max(1, restored.result.source_duration_sec)),
      },
    );
  }, [restored, pipeline.status, start, dispatch]);

  // Keep the session summary other pages (generate-variants) read in sync
  // with the window that's currently shown -- but never clobber the real
  // upload id / filename runTranscription stored.
  // Keep the saved session (used by other pages) in sync with the current analysis window.
  useEffect(() => {
    // Nothing to save until the analysis is ready.
    if (!analysisData) return;
    // The saved upload info, if any.
    const session = useSessionStore.getState().lastUpload;
    if (session) {
      useSessionStore.getState().setLastUpload({
        ...session,
        clipWindow: { start: analysisData.clip_start_sec, end: analysisData.clip_end_sec },
        transcription: {
          chords: analysisData.detected_chords,
          key: analysisData.key,
          moodLabel: analysisData.mood_label,
          pitchHistogram: analysisData.pitch_histogram,
        },
      });
    }
  }, [analysisData]);

  // Make a URL for the audio preview when there is audio, and release it when it's not needed anymore.
  useEffect(() => {
    // No audio: no preview.
    if (!transcription?.wav_b64) {
      setPreviewAudioUrl(null);
      return;
    }
    // Create the URL and show it.
    const url = createAudioObjectUrl(transcription.wav_b64, "audio/wav");
    setPreviewAudioUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [transcription?.wav_b64]);

  // The main flow: upload, transcribe (browser first, server as backup), and show the result.
  const runTranscription = async (source: AudioSource & { file: File }, pickedAt: number) => {
    const { file } = source;
    // If the file was already uploaded, remember it.
    const uploaded = source.kind === "upload" ? source.stored : null;
    // Clear the old upload error.
    setUploadError(null);
    handledEarlierRunRef.current = true; // a new run wins over restoring an old one
    // Aborts the previous run; its late events carry a stale runId and are dropped.
    // Start a new run (this cancels the old one).
    const { runId, signal } = start(source);

    // The reducer ignores this on the browser path and while the server is
    // being woken: the copy is about a slow server transcription.
    // After a while we show a "still working" message, if the server is slow.
    const slowTimer = window.setTimeout(
      () => dispatch({ type: "stillWorking", runId }),
      SLOW_AFTER_MS,
    );

    try {
      // Recordings aren't uploaded yet (file uploads are, by UploadButton).
      // Memoised so the browser path's parallel upload and the server
      // fallback share one upload rather than sending the file twice.
      // Holds the upload so the file is uploaded only once, even if two code paths need it.
      let uploadOnce: Promise<StoredUpload> | null = null;
      // Gives the upload info: uses the existing upload, or uploads now.
      const ensureUploaded = (): Promise<StoredUpload> => {
        if (uploaded) {
          return Promise.resolve(uploaded);
        }
        uploadOnce ??= uploadWhenAwake(file, {
          signal,
          onPhase: (phase) => dispatch({ type: "uploadPhase", runId, phase }),
        }).then(({ id, filename }) => {
          dispatch({ type: "uploaded", runId });
          return { id, filename };
        });
        return uploadOnce;
      };

      // Try the browser path first: it transcribes on the user's device while the file uploads.
      const browser = await runBrowserTranscription({
        file,
        signal,
        ensureUploaded,
        // Reported in 10% steps (see transition): the status is a live
        // region, and every Basic Pitch batch would otherwise be a
        // screen-reader announcement.
        onProgress: (fraction) => dispatch({ type: "browserProgress", runId, fraction }),
        onRegisterRetrying: () => dispatch({ type: "savingRetry", runId }),
      });

      // These will be filled by one of the two paths below.
      let stored: StoredUpload;
      let jobId: string;
      let result: TranscriptionResult;
      // Which path was used (for the log).
      const path: TranscribePath = browser.kind === "completed" ? "browser" : "server";
      // The browser did it: use its result.
      if (browser.kind === "completed") {
        window.clearTimeout(slowTimer);
        ({ stored, result } = browser);
        jobId = browser.job.job_id;
      } else {
        // The browser couldn't do it: tell the UI, then use the server.
        dispatch({ type: "fellBack", runId });
        // Make sure the file is on the server.
        stored = browser.stored ?? (await ensureUploaded());
        const serverUpload = stored;
        // Ask the server to create a transcription job (retry while it wakes up).
        const created = await retryOnWakeup(
          (attemptSignal) => createTranscribeJob(file, serverUpload, { signal: attemptSignal }),
          { signal, onRetrying: () => dispatch({ type: "submitRetry", runId }) },
        );
        window.clearTimeout(slowTimer);
        jobId = created.job_id;

        // If the user cancelled meanwhile, stop.
        if (signal.aborted) {
          return;
        }
        // Tell the UI the job was submitted.
        dispatch({ type: "submitted", runId });

        // Wait until the server finishes the job (we ask for the status every few seconds).
        result = await pollTranscribeJob(jobId, {
          signal,
          onStatusChange: (status, elapsedMs) =>
            dispatch({
              type: "serverStatus",
              runId,
              status: status.status,
              waitingReason: status.waiting_reason,
              elapsedMs,
            }),
          // Not the red ErrorToast -- the job survives the restart in
          // Postgres, so this is still a normal in-progress state.
          onRestarting: () => dispatch({ type: "restarting", runId }),
        });
      }

      // Cancelled? Stop.
      if (signal.aborted) {
        return;
      }

      // Tell the state machine we're done and give it the result.
      dispatch({
        type: "completed",
        runId,
        artifact: { ...result, sourceName: file.name, uploadedFilename: stored.filename, jobId },
      });
      // Log how long it took and which path was used.
      console.info(
        formatTranscribeLog({
          path,
          backend: path === "browser" ? (result.tfjs_backend ?? null) : null,
          notes: result.n_notes,
          elapsedMs: performance.now() - pickedAt,
        }),
      );

      // generate-variants / choose-progression reference the upload by id.
      // jobId lets generate-variants skip re-transcribing this same audio.
      // The transcription summary is filled in once the clip analysis lands
      // (from /api/analyze) -- the transcribe result no longer carries it.
      // Save the upload in the session so other pages (Variants, Compose) can reuse it.
      useSessionStore.getState().setLastUpload({
        uploadId: stored.id,
        filename: stored.filename,
        sourceName: file.name,
        jobId,
        transcription: { chords: [], key: "", moodLabel: "neutral", pitchHistogram: [] },
      });

      // Batched with the `completed` dispatch above, so the first analysis
      // already runs on this default window.
      // The default window: the first 60 seconds, or the whole file if it is shorter.
      const defaultEnd = Math.min(DEFAULT_CLIP_SEC, Math.max(1, result.source_duration_sec));
      setClipWindow({ start: 0, end: defaultEnd });
      // Something failed.
    } catch (transcribeError) {
      window.clearTimeout(slowTimer);
      // A cancel by the user is not an error.
      if (isCancellation(transcribeError)) {
        dispatch({ type: "cancel", runId });
        return;
      }
      // A real error: log it and show it.
      console.error("[analysis] failed", { file: file.name, error: transcribeError });
      dispatch({ type: "failed", runId, error: toTranscriptionError(transcribeError) });
    }
  };

  // The user uploaded a file: start transcribing it.
  const handleUploadSuccess = ({ id, filename, file, pickedAt }: UploadSuccessPayload) => {
    void runTranscription({ kind: "upload", file, stored: { id, filename } }, pickedAt);
  };

  // The user finished recording: start transcribing the recording.
  const handleRecordingComplete = (file: File) => {
    // A recording has no pick; timing starts when it's handed over.
    const pickedAt = performance.now();
    setShowRecorder(true);
    void runTranscription({ kind: "recording", file }, pickedAt);
  };

  // The user picked a new window: analyse it, or re-run if the window is the same.
  const handleClipCommit = (next: ClipWindow) => {
    if (!transcription) return;
    if (next.start === clipWindow.start && next.end === clipWindow.end) {
      reanalyse();
      return;
    }
    setClipWindow(next);
  };

  // The chords: in order, and the most used ones.
  const chordSummary = analysisData ? summariseChords(analysisData.detected_chords) : null;
  // The most common notes (pitch classes) of the window.
  const detectedNotes = analysisData ? topPitchClasses(analysisData.pitch_histogram) : [];

  // The page.
  return (
    <ErrorBoundary>
      {/* Page content, max 4xl wide. */}
      <div className="mx-auto max-w-4xl">
        {/* Title with small status badges on the right. */}
        <div className="mb-8 flex items-start justify-between">
          <SectionHeading sub="Upload or record a clip to extract key, tempo, pitch content, and chord structure.">
            Analyse Audio
          </SectionHeading>
          {/* The badges: Recording, Analysing or Complete. */}
          <div className="flex items-center gap-3">
            {isCapturing ? (
              <StatusBadge variant="error" dot>
                Recording
              </StatusBadge>
            ) : null}
            {isTranscribing ? (
              <StatusBadge variant="accent" dot>
                Analysing
              </StatusBadge>
            ) : null}
            {transcription && !isTranscribing ? (
              <StatusBadge variant="success" dot>
                Complete
              </StatusBadge>
            ) : null}
          </div>
        </div>

        {/* The page body. */}
        <div className="space-y-8">
          {/* Two cards side by side: upload and record. */}
          <section className="grid gap-6 xl:grid-cols-2">
            {/* Upload card. */}
            <Card>
              <Label>Upload audio</Label>
              <div className="mt-4">
                <UploadButton
                  onUploadSuccess={handleUploadSuccess}
                  onUploadError={setUploadError}
                />
              </div>

              {/* Show the name of the chosen file. */}
              {sourceLabel ? (
                <div className="border-border bg-background text-secondary-foreground mt-5 rounded-[var(--radius)] border p-4 text-sm">
                  <Label>Source</Label>
                  <p className="text-foreground mt-2">{sourceLabel}</p>
                </div>
              ) : null}
            </Card>

            {/* Record card with a big button that opens the recorder. */}
            <Card>
              <Label>Record audio</Label>
              <button
                type="button"
                onClick={() => setShowRecorder((current) => !current)}
                className="border-primary/45 bg-primary/6 text-foreground hover:border-primary/70 hover:bg-primary/12 mt-4 flex min-h-[220px] w-full flex-col items-center justify-center gap-4 rounded-[var(--radius)] border-2 border-dashed px-6 py-8 text-center transition-colors"
                aria-expanded={showRecorder}
              >
                <span className="border-primary/50 bg-primary/15 text-primary flex h-14 w-14 items-center justify-center rounded-full border text-2xl">
                  ●
                </span>
                <span className="font-display text-base">
                  {showRecorder ? "Hide recorder" : "Record audio"}
                </span>
                <span className="text-muted-foreground text-sm">
                  {showRecorder
                    ? "Close recording controls"
                    : "Use your microphone to record a clip"}
                </span>
              </button>

              {/* The recorder, only when open. */}
              {showRecorder ? (
                <div className="mt-5">
                  <AudioRecorder
                    onRecordingComplete={handleRecordingComplete}
                    onRecordingStateChange={setIsCapturing}
                    showLivePitch
                  />
                </div>
              ) : null}
            </Card>
          </section>

          {/* The results area. */}
          <div className="space-y-6">
            {/* A spinner with progress text while transcribing. */}
            {pipeline.status === "transcribing" ? (
              <Card>
                <div className="flex items-center justify-center py-14">
                  <Spinner size="lg" label={describeTranscription(pipeline)} />
                </div>
              </Card>
            ) : null}

            {/* A job lost to a restart is a known server event, not the
                user's failure: a calm banner, never the red toast. */}
            <div aria-live="polite">
              {pipeline.status === "failed" && pipeline.error.code === "job_lost" ? (
                <WarningBanner title="Server restarted" body={pipeline.error.message} />
              ) : null}
            </div>

            {/* Transcription result -- the full-length MIDI + downloads. */}
            {/* The transcription result card. */}
            {transcription ? (
              <Card variant="accent" className="space-y-5">
                <div>
                  <Label>Transcription</Label>
                  <h2 className="font-display text-foreground mt-1 text-2xl font-light">
                    {transcription.sourceName}
                  </h2>
                  <p className="text-muted-foreground mt-2 text-sm">
                    {transcription.n_notes} notes ·{" "}
                    {formatDuration(transcription.source_duration_sec)} of audio
                  </p>
                </div>

                {/* An audio player for the preview, if there is one. */}
                {previewAudioUrl ? (
                  <audio controls className="w-full" src={previewAudioUrl}>
                    Your browser does not support the audio element.
                  </audio>
                ) : null}

                {/* A link to the result page. */}
                <div className="flex flex-wrap gap-3">
                  <Link
                    href={`/result/${transcription.jobId}`}
                    className={buttonClass("secondary")}
                  >
                    View &amp; download result
                  </Link>
                </div>
              </Card>
            ) : null}

            {/* Clip analysis -- re-runnable against any window of the source. */}
            {/* The analysis card, shown after the transcription. */}
            {transcription ? (
              <Card className="space-y-5">
                {/* Header with the mood badge. */}
                <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
                  <div>
                    <Label>Clip analysis</Label>
                    <p className="text-muted-foreground mt-1 text-sm">
                      Mood, key, tempo and chords for a section of the audio. Pick a window and
                      re-analyse.
                    </p>
                  </div>
                  {analysisData ? (
                    <MoodBadge
                      mood={analysisData.mood_label}
                      label={`Mood: ${analysisData.mood_label}`}
                    />
                  ) : null}
                </div>

                {/* The note picture (piano roll). If it crashes only this part breaks. */}
                <ErrorBoundary>
                  <NoteRoll
                    notes={transcription.note_events}
                    durationSec={transcription.source_duration_sec}
                    peaks={waveform.status === "ready" ? waveform.peaks : null}
                    window={clipWindow}
                  />
                </ErrorBoundary>

                {/* The slider to pick the part (window) of the audio to analyse. */}
                <div className="border-border bg-background rounded-[var(--radius)] border p-5">
                  <ClipRange
                    sourceDurationSec={transcription.source_duration_sec}
                    value={clipWindow}
                    onCommit={handleClipCommit}
                    busy={analysis.status === "loading"}
                  />
                </div>

                {/* Loading spinner, error, the results or a button to start the analysis. */}
                <div aria-live="polite">
                  {analysis.status === "loading" ? (
                    <div className="flex items-center justify-center py-10">
                      <Spinner label={analysis.message ?? "Analysing this section..."} />
                    </div>
                  ) : analysis.status === "error" ? (
                    <div className="rounded-[var(--radius)] border border-red-500/40 bg-[#120808] p-4 text-sm text-red-100">
                      {analysis.error}
                    </div>
                  ) : analysisData ? (
                    <div className="space-y-6">
                      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
                        <Card variant="muted">
                          <Label>Key</Label>
                          <p className="font-display text-foreground mt-3 text-lg font-light">
                            {analysisData.key}
                          </p>
                        </Card>
                        <Card variant="muted">
                          <Label>Notes in window</Label>
                          <p className="font-display text-foreground mt-3 text-lg font-light">
                            {analysisData.n_notes}
                          </p>
                        </Card>
                        <Card variant="muted">
                          <Label>Tempo</Label>
                          <p className="font-display text-foreground mt-3 text-lg font-light">
                            {analysisData.tempo_bpm} BPM
                          </p>
                        </Card>
                        <Card variant="muted">
                          <Label>Average pitch</Label>
                          <p className="font-display text-foreground mt-3 text-lg font-light">
                            {analysisData.average_pitch}
                          </p>
                        </Card>
                      </div>

                      {/* The most common notes. */}
                      {detectedNotes.length > 0 ? (
                        <Card variant="muted">
                          <Label>Detected notes</Label>
                          <div className="mt-3">
                            <ChordSequence chords={detectedNotes} />
                          </div>
                        </Card>
                      ) : null}

                      {/* The pitch histogram: how much each note is used. */}
                      <Card variant="muted">
                        <Label>Pitch histogram</Label>
                        <p className="text-muted-foreground mt-1 text-sm">
                          Pitch-class balance across {formatDuration(analysisData.clip_start_sec)}–
                          {formatDuration(analysisData.clip_end_sec)}.
                        </p>
                        <div className="mt-5">
                          <PitchHistogram values={analysisData.pitch_histogram} />
                        </div>
                      </Card>

                      {/* The chord progression with guitar diagrams. */}
                      <Card variant="muted">
                        <Label>Chord progression</Label>
                        <p className="text-muted-foreground mt-2 text-sm">
                          The chords in playback order. Hover one to preview a guitar fingering.
                        </p>

                        {chordSummary && chordSummary.sequence.length > 0 ? (
                          <>
                            {/* The chords in order, with arrows between them. */}
                            <div className="mt-4 flex flex-wrap items-center gap-2">
                              {chordSummary.sequence.map((chord, index) => (
                                <div key={`${chord}-${index}`} className="flex items-center gap-2">
                                  <ChordDiagram chord={chord} />
                                  {index < chordSummary.sequence.length - 1 ? (
                                    <span aria-hidden="true" className="text-muted-foreground">
                                      →
                                    </span>
                                  ) : null}
                                </div>
                              ))}
                            </div>

                            {/* The three most used chords. */}
                            <p className="text-muted-foreground mt-4 text-sm">
                              Most used:{" "}
                              {chordSummary.mostCommon.slice(0, 3).map((entry, index) => (
                                <span key={entry.chord}>
                                  {index > 0 ? ", " : ""}
                                  <span className="text-foreground">
                                    <ChordName chord={entry.chord} />
                                  </span>
                                  <span className="text-muted-foreground"> ×{entry.count}</span>
                                </span>
                              ))}
                            </p>
                          </>
                        ) : (
                          <p className="text-muted-foreground mt-4 text-sm">
                            No chord labels were detected for this window.
                          </p>
                        )}
                      </Card>
                    </div>
                  ) : (
                    <div className="flex flex-col items-center gap-4 py-10 text-center">
                      <p className="text-muted-foreground text-sm">
                        Analysis for this window hasn&apos;t run yet.
                      </p>
                      <button
                        type="button"
                        onClick={reanalyse}
                        className={buttonClass("secondary", { small: true })}
                      >
                        Analyse this clip
                      </button>
                    </div>
                  )}
                </div>
              </Card>
            ) : null}
          </div>
        </div>

        {/* Shows the error toast if there is an error. */}
        {errorMessage ? <ErrorToast message={errorMessage} onDismiss={dismissError} /> : null}
      </div>
    </ErrorBoundary>
  );
}
