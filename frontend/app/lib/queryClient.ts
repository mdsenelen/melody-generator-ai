// TanStack Query's client: it fetches and caches data.
import { QueryClient } from "@tanstack/react-query";

// Our rules for which failures to retry and how long to wait.
import { retryDelayMs, shouldRetry } from "../../src/domain/retryPolicy";

/**
 * The app's one QueryClient configuration (app/providers.tsx creates the
 * instance). Queries retry transient failures only, per
 * src/domain/retryPolicy.ts; mutations never retry on their own.
 *
 * networkMode "always": a request goes out even when the browser reports
 * itself offline, and fails into the retry policy like any other network
 * error -- the cold-start handling already covers that path, and a query
 * silently paused on `navigator.onLine` would show neither waking nor error.
 */
// Makes the app's one QueryClient. "retry: false" turns retries off, which is handy for tests.
export function createQueryClient(options: { retry?: boolean } = {}): QueryClient {
  // Retry by default.
  const retry = options.retry ?? true;
  // Make the client.
  return new QueryClient({
    // The default settings for everything.
    defaultOptions: {
      // For fetching data (queries):
      queries: {
        // Retry only the failures our policy allows (or never, if turned off).
        retry: retry ? shouldRetry : false,
        // Wait as our policy says.
        retryDelay: retryDelayMs,
        // Send the request even if the browser says it's offline. Our code handles that case.
        networkMode: "always",
        // Don't fetch again just because the tab got focus.
        refetchOnWindowFocus: false,
      },
      // For actions (mutations):
      mutations: {
        // Never retry on their own.
        retry: false,
        // Send the request even if the browser says it's offline.
        networkMode: "always",
      },
    },
  });
}
