import { NextRequest } from "next/server";

// Helper that forwards the request to the Python backend.
import { proxyBackendGet } from "../_lib/backend";

// When the browser calls this URL, we pass it on to the backend's /progressions (GET).
export async function GET(request: NextRequest) {
  return proxyBackendGet("/progressions", request);
}
