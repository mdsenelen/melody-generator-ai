"use client";

import { useCallback, useEffect, useId, useRef, useState } from "react";
import { useAudioAnalyzer } from "../hooks/use-audio-analyzer";
import { LivePitchHistogram } from "./live-pitch-histogram";
import { ListboxSelect } from "./ui/listbox-select";
import { toMonoStream, type MonoStream } from "../utils/mono-stream";

type AudioRecorderProps = {
  onRecordingComplete: (file: File) => void;
  showLivePitch?: boolean;
  // True while the microphone is capturing, false the moment it stops (or the
  // recorder goes away). Lets a parent show a "recording" indicator that
  // can't outlive the recording.
  onRecordingStateChange?: (recording: boolean) => void;
};

function getSupportedMimeType() {
  if (typeof MediaRecorder === "undefined") {
    return "";
  }

  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/wav"];
  return candidates.find((candidate) => MediaRecorder.isTypeSupported(candidate)) ?? "";
}

type InputDevice = { deviceId: string; label: string };

// What we ask the browser for. Browsers filter microphone audio for phone
// calls by default (echo cancellation, noise suppression, auto gain), and that
// flattens held notes and shifts pitch, so for a music app they're off unless
// the user opts back in.
function audioConstraints(deviceId: string, rawAudio: boolean): MediaTrackConstraints {
  return {
    ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
    ...(rawAudio
      ? { echoCancellation: false, noiseSuppression: false, autoGainControl: false }
      : {}),
  };
}

// Browsers hide microphone names until the user has granted access, and hide
// them again when a one-time permission lapses. A list with no names tells us
// nothing about which microphones exist, so it returns null and the caller
// keeps what it already knows.
async function listMicrophones(): Promise<InputDevice[] | null> {
  const mediaDevices = navigator.mediaDevices;
  if (!mediaDevices?.enumerateDevices) {
    return [];
  }
  const inputs = (await mediaDevices.enumerateDevices()).filter(
    (device) => device.kind === "audioinput",
  );
  if (inputs.length > 0 && inputs.every((device) => device.label === "")) {
    return null;
  }
  return inputs
    .filter(
      (device) =>
        device.label !== "" &&
        // Chrome adds virtual "Default - X" and "Communications - X" entries that
        // repeat a real microphone. "System default" already covers them.
        device.deviceId !== "default" &&
        device.deviceId !== "communications",
    )
    .map((device) => ({ deviceId: device.deviceId, label: device.label }));
}

export function AudioRecorder({
  onRecordingComplete,
  showLivePitch = false,
  onRecordingStateChange,
}: AudioRecorderProps) {
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  // The one-channel mix being recorded, when the mic has two channels.
  const monoRef = useRef<MonoStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const previewUrlRef = useRef<string | null>(null);

  const [isRecording, setIsRecording] = useState(false);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [recordedFile, setRecordedFile] = useState<File | null>(null);
  const [status, setStatus] = useState("Ready to record");
  const [error, setError] = useState<string | null>(null);
  // Mirrors streamRef as React state so useAudioAnalyzer re-runs when it changes
  const [liveStream, setLiveStream] = useState<MediaStream | null>(null);

  const [microphones, setMicrophones] = useState<InputDevice[]>([]);
  // "" means "whatever the system default is".
  const [deviceId, setDeviceId] = useState("");
  const [rawAudio, setRawAudio] = useState(true);
  const rawAudioId = useId();

  const refreshMicrophones = useCallback(async () => {
    try {
      const found = await listMicrophones();
      if (found === null) {
        return;
      }
      // Keep the same array when nothing changed, so React skips the re-render.
      setMicrophones((previous) =>
        previous.length === found.length &&
        previous.every(
          (mic, i) => mic.deviceId === found[i].deviceId && mic.label === found[i].label,
        )
          ? previous
          : found,
      );
      // A chosen microphone that was unplugged falls back to the default.
      setDeviceId((current) =>
        current && !found.some((mic) => mic.deviceId === current) ? "" : current,
      );
    } catch {
      // Listing is a convenience; recording still works with the default.
    }
  }, []);

  // Names stay hidden until the browser grants microphone access. When the
  // user opens the list before recording, ask for access once, close the
  // microphone straight away, and list again. Asking only once means a
  // refusal doesn't bring the prompt back on every click.
  const askedForNamesRef = useRef(false);
  const revealMicrophoneNames = useCallback(async () => {
    if (microphones.length > 0 || askedForNamesRef.current) {
      return;
    }
    askedForNamesRef.current = true;
    try {
      const probe = await navigator.mediaDevices.getUserMedia({ audio: true });
      probe.getTracks().forEach((track) => track.stop());
      await refreshMicrophones();
    } catch {
      // Refused or no microphone: the list keeps "System default", and
      // recording will explain the problem if the user tries it.
    }
  }, [microphones.length, refreshMicrophones]);

  useEffect(() => {
    const mediaDevices = typeof navigator === "undefined" ? undefined : navigator.mediaDevices;
    void refreshMicrophones();
    // Plugging in or removing a microphone updates the list.
    mediaDevices?.addEventListener?.("devicechange", refreshMicrophones);
    return () => mediaDevices?.removeEventListener?.("devicechange", refreshMicrophones);
  }, [refreshMicrophones]);

  const analyzerState = useAudioAnalyzer(liveStream, isRecording && showLivePitch);

  const stateChangeRef = useRef(onRecordingStateChange);
  useEffect(() => {
    stateChangeRef.current = onRecordingStateChange;
  });
  useEffect(() => {
    stateChangeRef.current?.(isRecording);
  }, [isRecording]);

  useEffect(() => {
    return () => {
      stateChangeRef.current?.(false);
      monoRef.current?.stop();
      streamRef.current?.getTracks().forEach((track) => track.stop());
      if (previewUrlRef.current) {
        URL.revokeObjectURL(previewUrlRef.current);
      }
    };
  }, []);

  const stopStream = () => {
    monoRef.current?.stop();
    monoRef.current = null;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
  };

  const clearPreviewState = () => {
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
    setPreviewUrl(null);
    setRecordedFile(null);
  };

  const startRecording = async () => {
    setError(null);
    clearPreviewState();
    stopStream();

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: audioConstraints(deviceId, rawAudio),
      });
      // Access is granted now, so the browser will tell us the microphone names.
      void refreshMicrophones();
      // A two-channel mic (e.g. an audio interface with the mic on input 1)
      // is recorded as one channel, so playback isn't one-sided or halved.
      // Live pitch keeps reading the original stream.
      const mono = toMonoStream(stream);
      monoRef.current = mono;
      const recorded = mono?.stream ?? stream;
      const mimeType = getSupportedMimeType();
      const recorder = mimeType
        ? new MediaRecorder(recorded, { mimeType })
        : new MediaRecorder(recorded);

      chunksRef.current = [];
      streamRef.current = stream;
      mediaRecorderRef.current = recorder;
      setLiveStream(stream);

      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          chunksRef.current.push(event.data);
        }
      };

      recorder.onstop = () => {
        const blobType = recorder.mimeType || "audio/webm";
        const blob = new Blob(chunksRef.current, { type: blobType });
        if (blob.size === 0) {
          // Stopped before any audio arrived: there is nothing to preview or send.
          setLiveStream(null);
          stopStream();
          mediaRecorderRef.current = null;
          setError("Nothing was recorded. Check your microphone and try again.");
          setStatus("Ready to record");
          return;
        }
        const extension = blobType.includes("wav") ? "wav" : "webm";
        const normalizedType = extension === "wav" ? "audio/wav" : "audio/webm";
        const file = new File([blob], `recording.${extension}`, { type: normalizedType });
        if (previewUrlRef.current) {
          URL.revokeObjectURL(previewUrlRef.current);
        }
        const nextPreviewUrl = URL.createObjectURL(blob);
        previewUrlRef.current = nextPreviewUrl;
        setPreviewUrl(nextPreviewUrl);
        setRecordedFile(file);
        setStatus("Preview ready. Use this recording or record again.");
        setLiveStream(null);
        stopStream();
        mediaRecorderRef.current = null;
      };

      recorder.start();
      setIsRecording(true);
      setStatus("Recording...");
    } catch (recordingError) {
      const chosenMicGone =
        deviceId !== "" &&
        recordingError instanceof Error &&
        (recordingError.name === "OverconstrainedError" || recordingError.name === "NotFoundError");
      if (chosenMicGone) {
        setDeviceId("");
      }
      const message = chosenMicGone
        ? "That microphone isn't available. Using the system default instead."
        : recordingError instanceof Error
          ? recordingError.message
          : "Microphone access failed";
      setError(message);
      setStatus("Recording unavailable");
    }
  };

  const stopRecording = () => {
    const recorder = mediaRecorderRef.current;
    if (recorder && recorder.state !== "inactive") {
      recorder.stop();
      setIsRecording(false);
    }
  };

  const useRecording = () => {
    if (!recordedFile) {
      return;
    }
    setStatus("Recording selected.");
    onRecordingComplete(recordedFile);
  };

  const recordAgain = () => {
    if (isRecording) {
      stopRecording();
    }
    setLiveStream(null);
    clearPreviewState();
    setStatus("Ready to record");
    setError(null);
  };

  return (
    <div className="border-border bg-card flex min-h-[220px] flex-col justify-between gap-5 rounded-[var(--radius)] border p-5">
      <div className="flex items-center justify-between gap-3">
        <div>
          <p className="text-muted-foreground font-mono text-[11px] tracking-widest uppercase">
            Record audio
          </p>
        </div>
      </div>

      <div className="flex flex-1 flex-col items-center justify-center gap-3">
        <div className="flex w-full max-w-xs flex-col gap-2">
          <ListboxSelect
            label="Microphone"
            value={deviceId}
            onChange={setDeviceId}
            onOpen={() => void revealMicrophoneNames()}
            disabled={isRecording}
            options={[
              { value: "", label: "System default" },
              ...microphones.map((mic) => ({ value: mic.deviceId, label: mic.label })),
            ]}
          />
          <label
            htmlFor={rawAudioId}
            className="text-secondary-foreground flex items-center gap-2 text-xs"
          >
            <input
              id={rawAudioId}
              type="checkbox"
              checked={rawAudio}
              onChange={(event) => setRawAudio(event.target.checked)}
              disabled={isRecording}
            />
            Raw audio (best for pitch)
          </label>
        </div>
        <button
          type="button"
          onClick={startRecording}
          aria-label="Record from microphone"
          disabled={isRecording}
          className="border-primary/60 bg-primary/8 font-display text-foreground hover:border-primary hover:bg-primary/14 inline-flex w-full max-w-xs items-center justify-center gap-3 rounded-[var(--radius)] border px-5 py-3 text-base transition-colors disabled:cursor-not-allowed disabled:opacity-60"
        >
          <span className="bg-primary flex h-3.5 w-3.5 items-center justify-center rounded-full" />
          {isRecording ? "Recording..." : "Record from microphone"}
        </button>
        <button
          type="button"
          onClick={stopRecording}
          aria-label="Stop"
          disabled={!isRecording}
          className="border-border text-secondary-foreground hover:border-border-strong hover:text-foreground inline-flex w-full max-w-xs items-center justify-center rounded-[var(--radius)] border px-5 py-3 text-sm transition-colors disabled:cursor-not-allowed disabled:opacity-35"
        >
          Stop
        </button>
      </div>

      <div className="border-border bg-background text-muted-foreground rounded-[var(--radius)] border p-4 text-sm">
        <p className="text-muted-foreground font-mono text-[12px] tracking-widest uppercase">
          Browser recorder
        </p>
        <p className="text-muted-foreground mt-2 text-sm">Uses the Web Audio API</p>
        {error ? <p className="mt-2 text-red-300">{error}</p> : null}
        {!isRecording ? <p className="text-muted-foreground mt-2 text-sm">{status}</p> : null}

        {showLivePitch && isRecording && (
          <div className="mt-4">
            <LivePitchHistogram
              noteHistogram={analyzerState.noteHistogram}
              pitchClass={analyzerState.pitchClass}
              currentNote={analyzerState.currentNote}
              currentFrequency={analyzerState.currentFrequency}
              clarity={analyzerState.clarity}
            />
          </div>
        )}

        {previewUrl ? (
          <div className="mt-4 space-y-4">
            <audio controls className="w-full">
              <source src={previewUrl} />
              Your browser does not support the audio element.
            </audio>
            <div className="flex flex-wrap gap-3">
              <button
                type="button"
                onClick={useRecording}
                className="rounded-[var(--radius)] border border-emerald-400/40 bg-emerald-500/15 px-4 py-2.5 text-sm text-emerald-100 transition-colors hover:border-emerald-300 hover:bg-emerald-500/20"
              >
                Use this recording
              </button>
              <button
                type="button"
                onClick={recordAgain}
                className="border-border text-secondary-foreground hover:border-border-strong hover:text-foreground rounded-[var(--radius)] border px-4 py-2.5 text-sm transition-colors"
              >
                Record again
              </button>
            </div>
          </div>
        ) : null}
      </div>
    </div>
  );
}
