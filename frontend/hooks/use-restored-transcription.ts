"use client";

// TanStack Query tools: "skipToken" means "don't fetch now", and "useQuery" fetches and caches data.
import { skipToken, useQuery } from "@tanstack/react-query";
// The React tools for state and effects.
import { useEffect, useState } from "react";

// The session store (it remembers the last upload in this tab) and its type.
import { useSessionStore, type UploadSession } from "../app/lib/session-store";
// The function that fetches a job from the server.
import { getJob } from "../app/lib/transcribeJob";
// The type of a transcription result.
import type { TranscriptionResult } from "../src/domain/contracts/job";
// The query keys (the cache addresses).
import { queryKeys } from "../src/domain/queryKeys";

// What this hook gives back when it finds something.
export type RestoredTranscription = {
  // The job's id.
  jobId: string;
  // The name to show.
  sourceName: string;
  // The name of the file on the server.
  uploadedFilename: string;
  // The part of the clip the user had chosen, or nothing.
  clipWindow: { start: number; end: number } | null;
  // The transcription result.
  result: TranscriptionResult;
};

/**
 * The transcription this browser tab analysed earlier, looked up again from
 * its job id, so leaving /analyse and coming back doesn't lose it. The job
 * lives on the backend (and in the query cache shared with /result/[id]),
 * so only the id and the chosen window sit in sessionStorage -- never the
 * audio or the notes. Null while loading, when nothing was analysed, or when
 * the job has expired: a quiet empty page, not an error.
 *
 * The id is read after mount, not during render, so the first client render
 * matches the server's.
 */
// Finds the transcription this tab analysed earlier, and fetches it again from the server.
export function useRestoredTranscription(): RestoredTranscription | null {
  // What we remembered. Empty at first.
  const [saved, setSaved] = useState<UploadSession | null>(null);
  // Run once, after the first draw of the page.
  useEffect(() => {
    // Read the last upload from the session store.
    const last = useSessionStore.getState().lastUpload;
    // Remember it if it has a job id. Otherwise nothing.
    setSaved(last?.jobId ? last : null);
  }, []);

  // The job id, or nothing.
  const jobId = saved?.jobId ?? null;
  // Fetch the job from the server, and keep it in the cache.
  const query = useQuery({
    // Use the job's cache address, or the "no job" address.
    queryKey: jobId ? queryKeys.job(jobId) : queryKeys.noJob(),
    // Fetch the job if we have an id. Otherwise skip the fetch.
    queryFn: jobId ? ({ signal }) => getJob(jobId, { signal }) : skipToken,
  });

  // The job's data from the server.
  const job = query.data;
  // If there's nothing remembered, or the job isn't finished, or it isn't a transcription...
  if (!saved || !jobId || job?.status !== "completed" || job.result?.kind !== "transcription") {
    // ...give back nothing. The page just stays empty.
    return null;
  }
  // Otherwise give back everything the page needs.
  return {
    // The job's id.
    jobId,
    // The name to show.
    sourceName: saved.sourceName,
    // The file's name on the server.
    uploadedFilename: saved.filename,
    // The chosen part of the clip, or nothing.
    clipWindow: saved.clipWindow ?? null,
    // The transcription result.
    result: job.result.data,
  };
}
