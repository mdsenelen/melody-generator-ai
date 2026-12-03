"use client";

// TanStack Query tools: "skipToken" means "don't fetch now", and "useQuery" fetches and caches data.
import { skipToken, useQuery } from "@tanstack/react-query";

// The function that asks the server to analyse a part of a clip.
import { analyzeClip } from "../app/lib/analyzeClip";
// A helper that gives up when one try takes too long.
import { withAttemptTimeout } from "../app/lib/attemptTimeout";
// The type of an analysis.
import type { ClipAnalysis } from "../src/domain/contracts/analysis";
// The query keys (the cache addresses).
import { queryKeys } from "../src/domain/queryKeys";
// The check "is this query retrying after a short failure?".
import { isRetryingTransient } from "../src/domain/retryPolicy";
// The message shown while we retry.
import { ANALYSIS_RETRY_MESSAGE } from "../src/domain/statusCopy";

// What we need to ask for an analysis: the job's id and the part of the clip.
/** One clip window (seconds) of a completed transcription job. */
export type ClipAnalysisRequest = { jobId: string; window: { start: number; end: number } };

// The states: idle, loading, ready (with data), or error.
export type AnalysisState =
  | { status: "idle" }
  | { status: "loading"; message?: string }
  | { status: "ready"; data: ClipAnalysis }
  | { status: "error"; error: string };

/**
 * POST /api/analyze for `request`, or nothing while it's null. Each window
 * is its own query: changing the window (or the job) moves to a new key and
 * aborts the request still running for the old one, so a stale analysis
 * can never land over a newer one.
 */
// Asks the server to analyse a part of the clip, or does nothing if there is no request.
export function useClipAnalysis(request: ClipAnalysisRequest | null): {
  state: AnalysisState;
  reanalyse: () => void;
} {
  // Ask TanStack Query for it.
  const query = useQuery({
    // Each part of the clip has its own cache address.
    queryKey: request
      ? queryKeys.clipAnalysis(request.jobId, request.window.start, request.window.end)
      : queryKeys.noClipAnalysis(),
    // How to fetch it (or skip if there's no request).
    queryFn: request
      ? ({ signal }) =>
          // Cancel the try if it takes too long.
          withAttemptTimeout(
            (attemptSignal) =>
              // Ask the server.
              analyzeClip(
                {
                  // The job's id.
                  job_id: request.jobId,
                  // The start of the part.
                  clip_start_sec: request.window.start,
                  // The end of the part.
                  clip_end_sec: request.window.end,
                },
                // The signal lets us cancel the request.
                { signal: attemptSignal },
              ),
            // The signal for the whole query.
            { signal },
          )
      : skipToken,
    // An analysis never changes for the same notes, so we keep it forever.
    // A window's analysis is a pure function of the stored note events.
    staleTime: Infinity,
  });

  // Take out the "refetch" function.
  const { refetch } = query;
  // A function to run the analysis again.
  const reanalyse = () => {
    // Run it.
    void refetch();
  };

  // No request means "idle".
  if (!request) {
    return { state: { status: "idle" }, reanalyse };
  }
  // If any request is running...
  // Any request in flight shows as loading, including an explicit re-run of
  // a window already analysed -- as every run did before this was a query.
  // ...we show "loading".
  if (query.fetchStatus === "fetching") {
    return {
      // If it's retrying a short failure, add the retry message.
      state: isRetryingTransient(query)
        ? { status: "loading", message: ANALYSIS_RETRY_MESSAGE }
        : { status: "loading" },
      reanalyse,
    };
  }
  // If it worked...
  if (query.status === "success") {
    // ...give back the analysis.
    return { state: { status: "ready", data: query.data }, reanalyse };
  }
  // If it failed...
  if (query.status === "error") {
    return {
      // ...give back the error message.
      state: { status: "error", error: query.error.message || "Analysis failed" },
      reanalyse,
    };
  }
  // Otherwise: idle.
  return { state: { status: "idle" }, reanalyse };
}
