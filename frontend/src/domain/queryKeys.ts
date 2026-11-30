// Every TanStack Query key in the app. Object-based so a key reads as data
// (and partial matches like `[{ scope: "clipAnalysis" }]` work), never a
// concatenated string.

// All the query keys in one place. A key is the "address" of data in the cache.
export const queryKeys = {
  /** GET /api/transcribe/{jobId}: the status and result of a job of every kind. */
  // The key for one job's status and result.
  job: (jobId: string) => [{ scope: "job", jobId }] as const,
  /** The disabled job query, while there's no job to look up. */
  // The key used when there is no job yet, so nothing is fetched.
  noJob: () => [{ scope: "job", jobId: null }] as const,
  /** POST /api/analyze for one clip window of a completed transcription. */
  // The key for the analysis of one part (start to end) of a job.
  clipAnalysis: (jobId: string, startSec: number, endSec: number) =>
    [{ scope: "clipAnalysis", jobId, startSec, endSec }] as const,
  /** The disabled clip-analysis query, while there's no transcription to analyse. */
  // The key used when there is no job yet to analyse.
  noClipAnalysis: () => [{ scope: "clipAnalysis", jobId: null }] as const,
  /** GET /api/progressions: the curated library. */
  // The key for the list of chord progressions.
  progressions: () => [{ scope: "progressions" }] as const,
};
