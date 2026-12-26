"use client";

import { useSyncExternalStore } from "react";

const canQuery = () => typeof window !== "undefined" && typeof window.matchMedia === "function";

/**
 * Whether a CSS media query matches, kept up to date as it changes.
 * `false` on the server, during hydration, and where matchMedia is missing
 * (jsdom), so anything gated on it renders only once the browser has answered.
 */
export function useMediaQuery(query: string): boolean {
  return useSyncExternalStore(
    (onChange) => {
      if (!canQuery()) return () => undefined;
      const list = window.matchMedia(query);
      list.addEventListener("change", onChange);
      return () => list.removeEventListener("change", onChange);
    },
    () => canQuery() && window.matchMedia(query).matches,
    () => false,
  );
}
