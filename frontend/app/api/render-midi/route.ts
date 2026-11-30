import { NextRequest } from "next/server";

// Helper that forwards the request to the Python backend.
import { proxyBackendRequest } from "../_lib/backend";

// When the browser calls this URL, we pass it on to the backend's /render-midi (POST).
export async function POST(request: NextRequest) {
  return proxyBackendRequest(request, "/render-midi");
}
