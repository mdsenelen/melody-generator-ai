"use client";

import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";

import { AudioRecorder } from "../../components/audio-recorder";
import { MidiPlayer } from "../../components/midi-player";
import { GenerationProgress } from "../../components/generation-progress";
import { Spinner } from "../../components/spinner";
import { MoodBadge } from "../../components/ui/badge";
import { buttonClass } from "../../components/ui/button";
import { Card } from "../../components/ui/card";
import { EmptyState, WarningBanner } from "../../components/ui/feedback";
import { Slider, TemperatureInput } from "../../components/ui/slider";
import { Label } from "../../components/ui/text";
import { VariantPicker } from "../../components/ui/variant-picker";
import { UploadButton, type UploadSuccessPayload } from "../../components/upload-button";
import {
  runBrowserTranscription,
  type StoredUpload,
} from "../lib/browserTranscribe/runBrowserTranscription";
import { requestJson } from "../lib/request";
import { variantsResponseSchema, type VariantsResponse } from "../../src/domain/contracts/variants";
import { useSessionStore } from "../lib/session-store";
import { uploadWhenAwake } from "../lib/uploadWhenAwake";
import { usePipeline } from "../../hooks/use-pipeline";
import {
  failed,
  invalidInput,
  isCancellation,
  toGenerationError,
  type DomainError,
} from "../../src/domain/errors";
import type { AudioSource } from "../../src/domain/pipeline";
import { describeVariantsProgress } from "../../src/domain/statusCopy";

// Greek letters used as names for the variants (α, β, γ, ...).
const GREEK = ["α", "β", "γ", "δ", "ε", "ζ", "η", "θ"];

// Adds "(retry in ~N s)" to a message when the server tells us when to try again.
function appendRetryHint(message: string, retryAfterSeconds: number | undefined): string {
  return retryAfterSeconds ? `${message} (retry in ~${retryAfterSeconds}s)` : message;
}

// A selected file or recording, once transcribed in the browser: the job
// lets generation skip server-side Basic Pitch.
type TranscribedSelection = { file: File; jobId: string; stored: StoredUpload };

// What generation can send for the selected clip.
type ClipSource =
  | { kind: "job"; jobId: string; stored: StoredUpload }
  // The browser path couldn't finish; `stored` is the upload if it happened.
  | { kind: "clip"; stored: StoredUpload | null };

// The starting temperatures (how random each variant is). With 4 variants we use fixed values; otherwise 0.7, 0.9, 1.1, ...
function buildDefaultTemperatures(count: number) {
  if (count === 4) {
    return [0.7, 0.9, 1.0, 1.3];
  }
  return Array.from({ length: count }, (_, index) => Number((0.7 + index * 0.2).toFixed(2)));
}

// The Variants page: the user chooses audio, sets the options and generates new melodies.
export default function GenerateVariantsPage() {
  // The last file the user uploaded (kept for the session), so they don't have to upload it again.
  const lastUpload = useSessionStore((state) => state.lastUpload);
  // Is the recorder panel open?
  const [showRecorder, setShowRecorder] = useState(false);
  // One source at a time: a fresh upload (already on the backend), a
  // recording (not uploaded yet), or the last upload kept in the session.
  // The chosen audio: an upload, a recording, or the last upload from this session.
  const [selection, setSelection] = useState<AudioSource | null>(null);
  // How many variants to generate (1 to 8).
  const [nVariants, setNVariants] = useState(4);
  // One temperature per variant. Higher = more surprising, lower = safer.
  const [temperatures, setTemperatures] = useState<number[]>(buildDefaultTemperatures(4));
  // An error raised before any run starts (failed upload, nothing chosen).
  // An error that happened before a run started, like a failed upload.
  const [notice, setNotice] = useState<DomainError | null>(null);
  // Kept beside the run state: a failed regeneration still shows the
  // previous variants under its error banner.
  // The last result. We keep it so it stays visible if a new run fails.
  const [result, setResult] = useState<VariantsResponse | null>(null);
  // Which variant is selected in the result.
  const [activeVariant, setActiveVariant] = useState(0);
  // Remembers the last file we already transcribed, so a second Generate doesn't repeat that work.
  const transcribedRef = useRef<TranscribedSelection | null>(null);
  // The run state machine (idle, transcribing, generating, done, failed) and its controls.
  const { state: run, dispatch, start, cancel, dismissError } = usePipeline<VariantsResponse>();

  // True while we are transcribing or generating.
  const loading = run.status === "transcribing" || run.status === "generating";
  // The error to show: a notice, or the run's error if the user hasn't dismissed it.
  const error = notice ?? (run.status === "failed" && !run.dismissed ? run.error : null);

  // The mood label of the result, if there is a result.
  const mood = useMemo(() => (result ? result.mood_label : null), [result]);

  // When the user changes the number of variants, keep the temperatures they already set and fill the new ones with defaults.
  const updateVariantCount = (count: number) => {
    setNVariants(count);
    setTemperatures((current) => {
      const defaults = buildDefaultTemperatures(count);
      return defaults.map((fallback, index) => current[index] ?? fallback);
    });
    // If the selected variant no longer exists, go back to the first.
    if (activeVariant >= count) {
      setActiveVariant(0);
    }
  };

  // Change the temperature of one variant.
  const updateTemperature = (index: number, value: number) => {
    setTemperatures((current) =>
      current.map((entry, entryIndex) => (entryIndex === index ? value : entry)),
    );
  };

  // Remove every error message.
  const clearErrors = () => {
    setNotice(null);
    dismissError();
  };

  // A file was uploaded: remember it as the source and clear old errors.
  const handleUploadSuccess = ({ id, filename, file }: UploadSuccessPayload) => {
    setSelection({ kind: "upload", file, stored: { id, filename } });
    transcribedRef.current = null;
    clearErrors();
  };

  // A recording is ready: use it as the source and close the recorder.
  const handleRecordingComplete = (file: File) => {
    setSelection({ kind: "recording", file });
    transcribedRef.current = null;
    clearErrors();
    setShowRecorder(false);
  };

  // The user wants to reuse their last upload.
  const handleUseStoredUpload = () => {
    if (!lastUpload) return;
    setSelection({ kind: "session", sourceName: lastUpload.sourceName });
    clearErrors();
  };

  // Upload failed: show the error.
  const handleUploadError = (message: string) => setNotice(failed(message));

  // Cancel unmounts with the run, so hand focus back to Generate -- once the
  // idle state has rendered, since Generate is disabled until then.
  // A reference to the Generate button, so we can move focus back to it after cancelling.
  const generateButtonRef = useRef<HTMLButtonElement>(null);
  const focusGenerateRef = useRef(false);
  // Cancel the run and ask for focus to go back to the Generate button.
  const cancelGeneration = () => {
    focusGenerateRef.current = true;
    cancel();
  };
  // After the loading state is gone, put the keyboard focus on the Generate button (good for keyboard and screen reader users).
  useEffect(() => {
    if (!loading && focusGenerateRef.current) {
      focusGenerateRef.current = false;
      generateButtonRef.current?.focus();
    }
  }, [loading]);

  // Basic Pitch inside the 60 s generation request timed out on the free
  // tier's 0.1 vCPU ("Generation timed out after 60s"). Transcribing in the
  // browser first (same path as /analyse) hands the server a job instead,
  // so it only decodes and generates. Any browser-side failure returns a
  // "clip" source and generation falls back to sending the clip as before.
  // Transcribe the chosen audio in the browser first, so the server doesn't need to do it (the server is slow on the free plan).
  const transcribeSelection = async (
    source: AudioSource & { file: File },
    runId: number,
    signal: AbortSignal,
  ): Promise<ClipSource> => {
    const { file } = source;
    // If we already transcribed this exact file, reuse that result.
    const cached = transcribedRef.current;
    if (cached?.file === file) {
      return { kind: "job", jobId: cached.jobId, stored: cached.stored };
    }
    // If the file is already on the server, remember it.
    const uploaded = source.kind === "upload" ? source.stored : null;
    // Will hold the upload promise so the file is only uploaded once.
    let uploadOnce: Promise<StoredUpload> | null = null;
    // Gives the upload id: uses the existing upload or uploads now.
    const ensureUploaded = (): Promise<StoredUpload> => {
      if (uploaded) {
        return Promise.resolve(uploaded);
      }
      uploadOnce ??= uploadWhenAwake(file, { signal }).then(({ id, filename }) => ({
        id,
        filename,
      }));
      return uploadOnce;
    };

    // Run the browser transcription (the upload runs in parallel).
    try {
      const outcome = await runBrowserTranscription({
        file,
        signal,
        ensureUploaded,
        // Reported in 10% steps (see transition): the spinner label is a live region.
        onProgress: (fraction) => dispatch({ type: "browserProgress", runId, fraction }),
      });
      // The browser finished: remember the result and give back the job id.
      if (outcome.kind === "completed") {
        transcribedRef.current = { file, jobId: outcome.job.job_id, stored: outcome.stored };
        return { kind: "job", jobId: outcome.job.job_id, stored: outcome.stored };
      }
      // The browser couldn't finish: send the clip to the server instead.
      return { kind: "clip", stored: outcome.stored };
      // Something failed in the browser path.
    } catch (error) {
      // A cancel by the user is not an error, pass it on.
      if (isCancellation(error)) {
        throw error;
      }
      console.warn("[variants] browser transcription failed; sending the clip instead", {
        error,
      });
      // Any other failure: fall back to sending the clip.
      return { kind: "clip", stored: null };
    }
  };

  // The Generate button handler.
  const generateVariants = async () => {
    // No audio chosen yet: show a message and stop.
    if (!selection) {
      setNotice(invalidInput("Choose or record an audio clip before generating variants."));
      return;
    }

    // Clear the old notice and start a new run.
    setNotice(null);
    const source = selection;
    const { runId, signal } = start(source);
    try {
      // We send the request as a form.
      const formData = new FormData();
      // Transcribe in the browser first (not needed when we reuse the session's last upload).
      const transcribed =
        source.kind === "session" ? null : await transcribeSelection(source, runId, signal);
      // Tell the state machine that generation is starting now.
      dispatch({ type: "generationStarted", runId });
      // Case 1: the browser made a job, so the server can skip transcription.
      if (transcribed?.kind === "job") {
        formData.append("job_id", transcribed.jobId);
        formData.append("filename", transcribed.stored.filename);
        formData.append("upload_id", transcribed.stored.id);
        // Case 2: the browser uploaded the file but didn't finish, so send the upload reference.
      } else if (transcribed?.stored) {
        // The browser path uploaded it before falling back.
        formData.append("filename", transcribed.stored.filename);
        formData.append("upload_id", transcribed.stored.id);
        // Case 3: the file is already uploaded.
      } else if (source.kind === "upload") {
        // Already on the backend (UploadButton uploads straight to it). This
        // request goes through a Vercel function, which rejects bodies over
        // ~4.5 MB with a 413, so send the reference, not the bytes again.
        formData.append("filename", source.stored.filename);
        formData.append("upload_id", source.stored.id);
        // Case 4: a fresh recording, send the file itself.
      } else if (source.kind === "recording") {
        // A fresh recording: small, and not uploaded anywhere yet.
        formData.append("file", source.file);
        // Case 5: the user reuses the last upload that already has a job.
      } else if (lastUpload?.jobId) {
        // Already transcribed (via /analyse) -- skip re-transcribing the
        // same audio server-side. The upload reference rides along: a job
        // registered from a browser transcription before the backend kept
        // its audio can only find that audio through it.
        formData.append("job_id", lastUpload.jobId);
        formData.append("filename", lastUpload.filename);
        formData.append("upload_id", lastUpload.uploadId);
        // Case 6: the user reuses the last upload without a job.
      } else if (lastUpload) {
        formData.append("filename", lastUpload.filename);
        formData.append("upload_id", lastUpload.uploadId);
      }
      // Add the options: how many variants and which temperatures.
      formData.append("n_variants", String(nVariants));
      formData.append("temperatures", JSON.stringify(temperatures.slice(0, nVariants)));

      // A body without a variants array fails the contract (ContractError).
      // Send the request to our API and check the answer against the schema.
      const data = await requestJson("/api/generate-variants", variantsResponseSchema, {
        method: "POST",
        body: formData,
        expectedContentType: "application/json",
        signal,
      });
      // If the run was cancelled meanwhile, ignore the answer.
      if (signal.aborted) {
        return;
      }
      // Save the result, show the first variant, and tell the state machine we're done.
      setResult(data);
      setActiveVariant(0);
      dispatch({ type: "completed", runId, artifact: data });
      // Something went wrong.
    } catch (generationError) {
      // A cancel by the user: just mark it as cancelled.
      if (isCancellation(generationError)) {
        dispatch({ type: "cancel", runId });
        return;
      }
      // busy / warming_up / restarting each render distinctly from a real
      // failure: see toGenerationError.
      // A real failure: show a matching message (busy, warming up, restarting or failed).
      dispatch({ type: "failed", runId, error: toGenerationError(generationError) });
    }
  };

  // The page layout.
  return (
    <div className="mx-auto max-w-6xl space-y-8">
      {/* Page title and short explanation. */}
      <div>
        <Label>Variants</Label>
        <h1 className="font-display text-foreground mt-2 text-2xl font-light">
          Transform your audio
        </h1>
        <p className="text-muted-foreground mt-2 max-w-xl text-sm">
          Configure the source and transformation controls, then generate new playable ideas.
        </p>
      </div>

      {/* Two columns: the controls on the left, the results on the right. */}
      <div className="grid gap-6 xl:grid-cols-[300px_minmax(0,1fr)]">
        {/* The controls card. */}
        <Card className="space-y-6">
          {/* Where the audio comes from. */}
          <div>
            <Label>Audio source</Label>
            {/* The two buttons: upload or record. */}
            <div className="mt-3 space-y-3">
              <UploadButton
                onUploadSuccess={handleUploadSuccess}
                onUploadError={handleUploadError}
                label="Upload audio"
              />
              <button
                type="button"
                onClick={() => setShowRecorder((v) => !v)}
                className={buttonClass("ghost", { className: "w-full" })}
              >
                {showRecorder ? "Hide recorder" : "Record audio"}
              </button>
            </div>

            {/* The recorder, shown only when the user opened it. */}
            {showRecorder ? (
              <div className="mt-4">
                <AudioRecorder onRecordingComplete={handleRecordingComplete} showLivePitch />
              </div>
            ) : null}

            {/* If there is a last upload, show a shortcut button to use it again. */}
            {lastUpload ? (
              <div className="border-border bg-background mt-4 rounded-[var(--radius)] border p-3">
                <p className="text-muted-foreground truncate text-xs">{lastUpload.sourceName}</p>
                <button
                  type="button"
                  onClick={handleUseStoredUpload}
                  disabled={selection?.kind === "session"}
                  className="border-primary/40 bg-primary/10 text-primary hover:border-primary/70 mt-3 w-full rounded-[var(--radius)] border px-3 py-2 text-left text-sm transition-colors disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {selection?.kind === "session" ? "Using this upload" : "Use my last upload"}
                </button>
              </div>
            ) : null}
          </div>

          {/* Slider for the number of variants. */}
          <div className="border-border border-t pt-6">
            <Slider
              label="Number of variants"
              value={nVariants}
              min={1}
              max={8}
              onChange={updateVariantCount}
            />
          </div>

          {/* One temperature input for each variant. */}
          <div className="border-border space-y-3 border-t pt-6">
            <div className="flex items-center justify-between">
              <Label>Temperature per variant</Label>
              <span className="text-muted-foreground font-mono text-[9px]">0.3 – 2.0</span>
            </div>
            <div className="space-y-3">
              {Array.from({ length: nVariants }, (_, index) => (
                <TemperatureInput
                  key={index}
                  label={GREEK[index]}
                  value={temperatures[index] ?? 1.0}
                  onChange={(value) => updateTemperature(index, value)}
                />
              ))}
            </div>
          </div>

          {/* The Generate button. It is disabled while loading or when no audio is chosen. */}
          <button
            type="button"
            ref={generateButtonRef}
            onClick={generateVariants}
            aria-label="Generate variants"
            disabled={loading || !selection}
            className={buttonClass("primary", { className: "mt-2 w-full" })}
          >
            {loading ? (
              <Spinner size="sm" label={describeVariantsProgress(run)} />
            ) : (
              `Generate ${nVariants} Variants`
            )}
          </button>
          {/* The Cancel button, only visible while loading. */}
          {loading ? (
            <button
              type="button"
              onClick={cancelGeneration}
              className={buttonClass("secondary", { className: "mt-2 w-full" })}
            >
              Cancel
            </button>
          ) : null}
        </Card>

        {/* Results take the placeholder's slot (right of the controls on wide
            screens, below them on narrow ones) instead of rendering below an
            empty 520px panel. */}
        {/* Right column: progress while generating, the results once ready, otherwise a hint. */}
        {loading ? (
          <GenerationProgress state={run} />
        ) : result ? (
          <Card className="self-start">
            {/* Header of the result with the mood badge. */}
            <div className="flex flex-wrap items-start justify-between gap-3">
              <div>
                <h2 className="font-display text-foreground text-2xl font-light">
                  Rendered variants
                </h2>
                <p className="text-muted-foreground mt-2 text-sm">
                  Play each melody below, or download the MIDI.
                </p>
                <p className="text-muted-foreground mt-1 text-xs">
                  The server here is small, so if you analyse a full clip right after generating, it
                  may restart. Your clip isn&apos;t lost, it gets picked up again by itself. If it
                  still isn&apos;t done after about 20 minutes, just upload it again.
                </p>
              </div>
              {/* Show the mood badge if we know the mood. */}
              {mood ? <MoodBadge mood={mood} label={`Mood: ${mood}`} /> : null}
            </div>

            {/* Two small info cards: model status and the options we used. */}
            <div className="mt-4 grid gap-4 md:grid-cols-2">
              <Card variant="muted" className="text-muted-foreground text-sm">
                <p className="text-foreground">Checkpoint status</p>
                <p className="mt-2">
                  CVAE loaded: {result.model_status.cvae.loaded ? "yes" : "no"}
                </p>
                <p>IDDM-PPO loaded: {result.model_status.iddm_ppo.loaded ? "yes" : "no"}</p>
                <p className="text-muted-foreground mt-2 font-mono text-xs">
                  CVAE {result.model_status.cvae.size_mb} MB, IDDM-PPO{" "}
                  {result.model_status.iddm_ppo.size_mb} MB
                </p>
              </Card>
              <Card variant="muted" className="text-muted-foreground text-sm">
                <p className="text-foreground">Variant controls used</p>
                <p className="mt-2">{result.n_variants} variants</p>
                <p className="mt-1">Temperatures: {result.temperatures.join(", ")}</p>
                {/* If the model reported a loading error, show it. */}
                {result.model_status.load_error ? (
                  <p className="mt-2 text-red-300">{result.model_status.load_error}</p>
                ) : null}
              </Card>
            </div>

            {/* Buttons to switch between the variants. */}
            <div className="mt-6">
              <VariantPicker
                count={result.variants.length}
                active={activeVariant}
                onSelect={setActiveVariant}
              />
            </div>

            {/* The selected variant: its temperature, a player and a link to the result page. */}
            {result.variants[activeVariant] ? (
              <div className="border-border bg-background mt-6 rounded-[var(--radius)] border p-5">
                <p className="text-muted-foreground text-sm">
                  Temperature:{" "}
                  <span className="text-foreground">
                    {result.variants[activeVariant].temperature}
                  </span>
                </p>
                {/* The player for this melody. The key makes it reset when the variant changes. */}
                <MidiPlayer
                  key={result.variants[activeVariant].index}
                  midiB64={result.variants[activeVariant].midi_b64}
                  className="mt-4"
                />
                {/* Link to the result page, where the MIDI can be downloaded. */}
                <div className="mt-4 flex flex-wrap gap-3">
                  <Link href={`/result/${result.job_id}`} className={buttonClass("secondary")}>
                    View &amp; download result
                  </Link>
                </div>
              </div>
            ) : null}
          </Card>
        ) : (
          <Card className="min-h-[520px]" variant="muted">
            <EmptyState
              title="Configure on the left"
              body="Load audio, set transformation parameters, and generate."
            />
          </Card>
        )}
      </div>

      {/* Error box below the page. Each kind of error has its own message. */}
      {error ? (
        <div aria-live="polite">
          {error.code === "warming_up" ? (
            <div data-testid="generation-error-warming_up">
              <WarningBanner
                title="Server is starting up"
                body={appendRetryHint(error.message, error.retryAfterSeconds)}
              />
            </div>
          ) : error.code === "busy" ? (
            <div data-testid="generation-error-busy">
              <WarningBanner
                title="Server is busy — try again"
                body={appendRetryHint(error.message, error.retryAfterSeconds)}
              />
            </div>
          ) : error.code === "restarting" ? (
            <div data-testid="generation-error-restarting">
              <WarningBanner title="Server restarted" body={error.message} />
            </div>
          ) : (
            <div
              className="rounded-[var(--radius)] border border-red-500/40 bg-[#120808] p-4 text-sm text-red-100"
              data-testid="generation-error-failed"
            >
              {error.message}
            </div>
          )}
        </div>
      ) : null}
    </div>
  );
}
