"use client";

// TanStack Query fetches and caches data.
import { useQuery } from "@tanstack/react-query";
// React's tool for state.
import { useState } from "react";

// The function that fetches a job from the server.
import { getJob } from "../app/lib/transcribeJob";
// The types of a job result and of a job status answer.
import type { JobResult, JobResultStatusResponse } from "../src/domain/contracts/job";
// The query keys (the cache addresses).
import { queryKeys } from "../src/domain/queryKeys";
// The check "is this query retrying after a short failure?".
import { isRetryingTransient } from "../src/domain/retryPolicy";

// The states of a job on the result page.
export type JobResultState =
  // Still loading.
  | { status: "loading" }
  // A transient failure (502/503/network) is being retried: the free-tier
  // backend is waking up or restarting. The job itself survives that.
  // Retrying: the server is waking up or restarting.
  | { status: "waking" }
  // The job is queued or being processed.
  | { status: "running"; jobStatus: "queued" | "processing" }
  // Done, with the result.
  | { status: "succeeded"; result: JobResult }
  // The job failed, with a message.
  | { status: "failed"; error: string }
  // Covers both a fabricated/unknown job id (404) and a real job whose
  // generated files are past DATA_RETENTION_HOURS (backend reports this as
  // status "expired" -- see jobs/routes.py) -- from the user's side there's
  // no meaningful difference between "never existed" and "gone now".
  // The job is gone: it never existed, or it expired.
  | { status: "gone" };

// We ask the server again every 2 seconds.
const POLL_INTERVAL_MS = 2000;
// How long this page keeps polling a queued/processing job. Note: shorter
// than transcribeJob.ts's POLL_MAX_TOTAL_MS (20 min), which was raised to
// cover the worst-case restart-recovery chain; this one was not.
// We stop asking after 15 minutes.
const POLL_MAX_TOTAL_MS = 15 * 60 * 1000;

// The message when the job takes too long.
const TIMEOUT_MESSAGE = "This is taking longer than expected. Please try again in a moment.";

// The options for polling.
type PollOptions = { pollIntervalMs?: number; pollMaxTotalMs?: number };

// Tells if a job is queued or processing.
function isRunning(
  response: JobResultStatusResponse | undefined,
): response is JobResultStatusResponse & { status: "queued" | "processing" } {
  // It's true if the status is "queued" or "processing".
  return response?.status === "queued" || response?.status === "processing";
}

// Tells if an error has a given status number (like 404).
function hasStatus(error: unknown, status: number): boolean {
  return (
    // It's true if the error is an object with that status.
    typeof error === "object" && error !== null && "status" in error && error.status === status
  );
}

// Watches any job until it's done. It asks the server every few seconds, and stops after a while.
/**
 * Watches any job (transcription, variants, progression) until it settles.
 * Polls every `pollIntervalMs` while queued/processing, and gives up after
 * `pollMaxTotalMs` of watching.
 */
// Gets the job's id, and optional polling settings.
export function useJobResult(
  jobId: string,
  { pollIntervalMs = POLL_INTERVAL_MS, pollMaxTotalMs = POLL_MAX_TOTAL_MS }: PollOptions = {},
): JobResultState {
  // Remembers when this page started watching this job.
  // When this page started watching this job; reset when the id changes.
  // The time we started watching.
  const [watch, setWatch] = useState(() => ({ jobId, startedAt: Date.now() }));
  // If the job id changed...
  if (watch.jobId !== jobId) {
    // ...start counting again.
    setWatch({ jobId, startedAt: Date.now() });
  }
  // Tells if we have watched longer than the limit.
  const overBudget = (updatedAt: number) => updatedAt - watch.startedAt > pollMaxTotalMs;

  // Ask the server for the job's status.
  const query = useQuery({
    // The cache address of this job.
    queryKey: queryKeys.job(jobId),
    // How to fetch it.
    queryFn: ({ signal }) => getJob(jobId, { signal }),
    // How long to wait before asking again.
    refetchInterval: (current) => {
      // The newest data, when it arrived, and the status.
      const { data, dataUpdatedAt, status } = current.state;
      // Stop if it failed, isn't running, or we've waited too long.
      if (status === "error" || !isRunning(data) || overBudget(dataUpdatedAt)) {
        // Stop asking.
        return false;
      }
      // Otherwise ask again after a short wait.
      return pollIntervalMs;
    },
    // The old hand-rolled poll kept going in a background tab; so does this.
    // Keep asking even if the tab is in the background.
    refetchIntervalInBackground: true,
  });

  // If we're retrying a short failure...
  if (isRetryingTransient(query)) {
    // ...say the server is waking up.
    return { status: "waking" };
  }
  // If we have no data yet...
  if (query.status === "pending") {
    // ...say it's loading.
    return { status: "loading" };
  }
  // If there was an error...
  if (query.status === "error") {
    // ...a 404 means the job doesn't exist...
    if (hasStatus(query.error, 404)) {
      // ...so say "gone".
      return { status: "gone" };
    }
    // Otherwise show the error message.
    return { status: "failed", error: query.error.message || "Could not load this result" };
  }

  // The server's answer.
  const response = query.data;
  // Decide what to show, based on the job's status.
  switch (response.status) {
    // The job is done.
    case "completed":
      // If there is a result, show it. Otherwise say it failed.
      return response.result
        ? { status: "succeeded", result: response.result }
        : { status: "failed", error: "Job completed with no result" };
    // The job failed. Show its error.
    case "failed":
      return { status: "failed", error: response.error || "Generation failed" };
    // The job is too old: say "gone".
    case "expired":
      return { status: "gone" };
    // The job waits in line...
    case "queued":
    // ...or is being processed.
    case "processing":
      // If we've watched too long, say it failed. Otherwise say it's running.
      return overBudget(query.dataUpdatedAt)
        ? { status: "failed", error: TIMEOUT_MESSAGE }
        : { status: "running", jobStatus: response.status };
  }
}
