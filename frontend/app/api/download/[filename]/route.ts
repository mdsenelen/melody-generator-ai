import { NextRequest } from "next/server";

// Helper that forwards the request to the Python backend.
import { proxyBackendGet } from "../../_lib/backend";

// Next.js gives us the file name from the URL (/api/download/<filename>) as a promise.
type DownloadRouteContext = {
  params: Promise<{ filename: string }>;
};

// Forward the download to the backend. The browser never talks to the backend directly.
export async function GET(request: NextRequest, context: DownloadRouteContext) {
  // Wait for the file name from the URL.
  const { filename } = await context.params;
  // encodeURIComponent makes the name safe to put in a URL (no sneaky slashes).
  return proxyBackendGet(`/download/${encodeURIComponent(filename)}`, request);
}
