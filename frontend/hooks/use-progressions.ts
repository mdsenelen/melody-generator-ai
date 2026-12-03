"use client";

// TanStack Query fetches and caches data.
import { useQuery } from "@tanstack/react-query";

// The function that fetches the progressions.
import { fetchProgressions } from "../app/lib/progressions";
// The type of a progression.
import type { Progression } from "../src/domain/contracts/progressions";
// The query keys (the cache addresses).
import { queryKeys } from "../src/domain/queryKeys";
// The check "is this query retrying after a short failure?".
import { isRetryingTransient } from "../src/domain/retryPolicy";

// The states of the list: loading, waking up, failed, or ready.
export type ProgressionsState =
  // Still loading.
  | { status: "loading" }
  // Retrying a transient failure: the free-tier backend is waking up.
  // Retrying: the server is waking up.
  | { status: "waking" }
  // It failed, with a message.
  | { status: "failed"; error: string }
  // Done, with the list.
  | { status: "ready"; progressions: Progression[] };

// The list only changes when we deploy, so we keep it for 5 minutes before asking again.
// The library only changes on deploy; no need to refetch it per visit.
// 5 minutes, in milliseconds.
const PROGRESSIONS_STALE_MS = 5 * 60 * 1000;

// Gets the list of chord progressions for a screen.
export function useProgressions(): ProgressionsState {
  // Ask TanStack Query for the list.
  const query = useQuery({
    // The cache address.
    queryKey: queryKeys.progressions(),
    // How to fetch it (the signal lets us cancel).
    queryFn: ({ signal }) => fetchProgressions({ signal }),
    // How long the data stays fresh.
    staleTime: PROGRESSIONS_STALE_MS,
  });

  // If it worked...
  if (query.status === "success") {
    // ...give the list.
    return { status: "ready", progressions: query.data };
  }
  // If it failed...
  if (query.status === "error") {
    // ...give the error message.
    return { status: "failed", error: query.error.message || "Failed to load progressions" };
  }
  // Otherwise it's loading. Say "waking" if it's retrying after a short failure, and "loading" if not.
  return isRetryingTransient(query) ? { status: "waking" } : { status: "loading" };
}
