"use client";

// TanStack Query's "mutation" tool is for actions like "play this".
import { useMutation } from "@tanstack/react-query";
// The React tools for state, effects and refs.
import { useCallback, useEffect, useRef, useState } from "react";

// The function that asks the server to render a progression.
import { renderProgression } from "../app/lib/progressions";
// The types of the request and the response.
import type {
  RenderProgressionRequest,
  RenderProgressionResponse,
} from "../src/domain/contracts/progressions";

/**
 * "Play progression": POST /api/generate-progression as a mutation. Each
 * render gets its own AbortSignal; starting another, or unmounting, aborts
 * the one still in flight. The last successful render stays available while
 * a new one runs or after it fails, as ChordGraph has always shown it.
 */
// A hook for the "Play progression" button.
export function useRenderProgression() {
  // The controller of the latest request, so we can cancel it.
  const abortRef = useRef<AbortController | null>(null);
  // The last successful result. We keep it even while a new one loads.
  const [lastResult, setLastResult] = useState<RenderProgressionResponse | null>(null);

  // When the page goes away, cancel the request that is still running.
  useEffect(() => () => abortRef.current?.abort(), []);

  // Sets up the "render" action.
  const mutation = useMutation({
    // What it does: send a request.
    mutationFn: (request: RenderProgressionRequest) => {
      // Cancel the previous request first.
      abortRef.current?.abort();
      // Make a new controller.
      const controller = new AbortController();
      // Remember it.
      abortRef.current = controller;
      // Send the request with the controller's signal.
      return renderProgression(request, { signal: controller.signal });
    },
  });

  // Take out the "mutate" function.
  const { mutate } = mutation;
  // Our "render" function.
  const render = useCallback(
    // It takes a request.
    (request: RenderProgressionRequest) => {
      // If a request is replaced by a newer one, only the newest result is saved.
      // Per-call callbacks only fire for the latest mutate call, so a
      // (An old, cancelled request can't overwrite a newer result.)
      // superseded (aborted) render can't overwrite a newer result.
      // Send it, and save the result when it works.
      mutate(request, { onSuccess: setLastResult });
    },
    // "mutate" doesn't change, so this function stays the same.
    [mutate],
  );

  // Give back what the screen needs:
  return {
    // The function to start a render.
    render,
    // True while a request is running.
    isRendering: mutation.isPending,
    // The error message, or nothing.
    error: mutation.error ? mutation.error.message || "Could not render progression" : null,
    // The last successful result.
    lastResult,
  };
}
