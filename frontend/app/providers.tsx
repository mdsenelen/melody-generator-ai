// This file runs in the browser (it uses React state).
"use client";

// React Query keeps server data (and its loading/error state) in one cache.
import { QueryClientProvider } from "@tanstack/react-query";
import { useState, type ReactNode } from "react";

// Our own function that creates a QueryClient with our default settings.
import { createQueryClient } from "./lib/queryClient";

// One QueryClient per browser session, created once per mount (not at module
// scope, so server renders never share a cache between requests).
// Wraps the pages so every page can use React Query.
export function Providers({ children }: { children: ReactNode }) {
  // Create the client once when the component first appears. Not at the top of the file, otherwise users on the server would share one cache.
  const [queryClient] = useState(() => createQueryClient());
  // Give the client to all children.
  return <QueryClientProvider client={queryClient}>{children}</QueryClientProvider>;
}
