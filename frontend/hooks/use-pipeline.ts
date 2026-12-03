"use client";

// The React tools we need for state and side effects.
import { useCallback, useEffect, useReducer, useRef } from "react";

// From the state machine: the starting state, the transition function, and the types.
import {
  IDLE,
  transition,
  type AudioSource,
  type PipelineEvent,
  type PipelineState,
} from "../src/domain/pipeline";

// One run: its id and a signal that can cancel its requests.
export type PipelineRun = { runId: number; signal: AbortSignal };

/**
 * Wraps the pure pipeline machine in React: one reducer for state, and one
 * AbortController per run. Starting a run aborts the previous one, and
 * unmounting aborts whatever is running. Events from an aborted run carry a
 * stale runId, so the reducer drops them.
 */
// A hook that wraps the state machine for React. One reducer keeps the state, and one AbortController belongs to each run.
export function usePipeline<A>() {
  // The reducer: given the current state and an event, it asks the state machine for the next state.
  const [state, dispatch] = useReducer(
    // How the reducer works.
    (current: PipelineState<A>, event: PipelineEvent<A>) => transition(current, event),
    // The starting state is "nothing is happening".
    IDLE as PipelineState<A>,
  );
  // The id of the latest run. A ref keeps its value between renders without redrawing the page.
  const runIdRef = useRef(0);
  // The controller of the latest run, so we can cancel it.
  const abortRef = useRef<AbortController | null>(null);

  // When the page goes away, cancel whatever is running.
  useEffect(() => () => abortRef.current?.abort(), []);

  // Starts a new run.
  const start = useCallback((source: AudioSource): PipelineRun => {
    // Cancel the previous run first.
    abortRef.current?.abort();
    // Make a new controller for this run.
    const controller = new AbortController();
    // Remember it.
    abortRef.current = controller;
    // Give the run a new id.
    const runId = ++runIdRef.current;
    // Tell the state machine that a run started.
    dispatch({ type: "start", runId, source });
    // Give back the run id and its signal.
    return { runId, signal: controller.signal };
  }, []);

  // The user stopping the run. Aborting reaches every request the run made
  // with its signal; the cancel event returns a running pipeline to idle (a
  // finished one ignores it -- see transition).
  // Stops the run when the user cancels.
  const cancel = useCallback(() => {
    // Cancel all its requests.
    abortRef.current?.abort();
    // Tell the state machine the run was cancelled.
    dispatch({ type: "cancel", runId: runIdRef.current });
  }, []);

  // Closes the error message.
  const dismissError = useCallback(() => dispatch({ type: "dismissError" }), []);

  // Give back the state and the functions to control it.
  return { state, dispatch, start, cancel, dismissError };
}
