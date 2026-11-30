import { NextRequest, NextResponse } from "next/server";

// Used when no backend address is configured: the backend running on this computer.
const DEFAULT_BACKEND_BASE_URL = "http://127.0.0.1:8000";
// Only these headers are copied from the backend's answer back to the browser.
const RESPONSE_HEADER_ALLOWLIST = [
  "cache-control",
  "content-disposition",
  "content-type",
  "etag",
  "last-modified",
  // retry-after: how long to wait before retrying a 429/503 (HEAVY_WORK_LOCK
  // busy, or the boot warm-up grace window). x-error-code: distinguishes
  // those two 429 cases from each other (both share the same status code).
  "retry-after",
  "x-error-code",
];

// The example address from the docs is not a real server, so we treat it as "not configured".
function isPlaceholderBackendUrl(value: string) {
  return /your-backend-url\.onrender\.com/i.test(value);
}

// Find out where the backend lives, from environment variables, with a local default.
export function getBackendBaseUrl() {
  const configuredBaseUrl =
    process.env.BACKEND_BASE_URL ??
    process.env.BACKEND_URL ??
    process.env.NEXT_PUBLIC_BACKEND_URL ??
    DEFAULT_BACKEND_BASE_URL;
  // Replace the placeholder with the local default.
  const rawBaseUrl = isPlaceholderBackendUrl(configuredBaseUrl)
    ? DEFAULT_BACKEND_BASE_URL
    : configuredBaseUrl;

  // Remove slashes at the end.
  const normalizedBaseUrl = rawBaseUrl.replace(/\/+$/, "");
  // If the address already ends with /api, cut it off, because we add /api ourselves.
  return normalizedBaseUrl.endsWith("/api") ? normalizedBaseUrl.slice(0, -4) : normalizedBaseUrl;
}

// Build the full backend URL for a path, always with /api in front.
export function getBackendApiUrl(path: string) {
  // Make sure the path starts with a slash.
  const normalizedPath = path.startsWith("/") ? path : `/${path}`;
  return `${getBackendBaseUrl()}/api${normalizedPath}`;
}

// Copy the backend's answer into a new response for the browser.
async function buildProxyResponse(response: Response) {
  // Start with empty headers.
  const headers = new Headers();

  // Copy only the allowed headers.
  for (const headerName of RESPONSE_HEADER_ALLOWLIST) {
    const value = response.headers.get(headerName);
    if (value) {
      headers.set(headerName, value);
    }
  }

  // We don't copy the content-length on purpose; the new response sets it itself.
  // Do not forward the upstream length: an intermediary may repackage the
  // body, leaving the browser with a truncated JSON response.
  // Read the whole body at once.
  const body = await response.arrayBuffer();

  // Return the same status and body with only the allowed headers.
  return new NextResponse(body, {
    status: response.status,
    headers,
  });
}

// A backend that is down, restarting or still cold is a gateway problem, not a
// crash in this app. Answering 502 with a JSON detail keeps two things honest:
// the client's retry policy treats 502/503 as transient (src/domain/retryPolicy),
// so the UI says "waking up" and retries; and requestJson finds a `detail` to
// show instead of logging "[request] non-JSON error response". Letting the
// fetch throw would surface as an empty 500 with no content-type, which the
// policy classifies as permanent.
// Friendly message for when the backend can't be reached.
const BACKEND_UNAVAILABLE_DETAIL =
  "The server is unreachable or restarting. Please try again in a moment.";

// Builds the 502 ("bad gateway") answer. The frontend treats 502 as "server is waking up, try again".
function backendUnavailableResponse() {
  return new NextResponse(JSON.stringify({ detail: BACKEND_UNAVAILABLE_DETAIL }), {
    status: 502,
    headers: { "content-type": "application/json" },
  });
}

// Forward a GET request to the backend (no body).
export async function proxyBackendGet(path: string, request?: NextRequest) {
  // Headers for the backend request.
  const headers = new Headers();
  // Remember what kind of answer the browser wants.
  const accept = request?.headers.get("accept");
  // Work out the backend URL.
  const backendApiUrl = getBackendApiUrl(path);

  if (accept) {
    headers.set("accept", accept);
  }

  // Will hold the backend's answer.
  let response: Response;

  // Call the backend. We never cache, and we don't follow redirects.
  try {
    response = await fetch(backendApiUrl, {
      method: "GET",
      headers,
      cache: "no-store",
      redirect: "manual",
    });
    // The backend is not reachable (asleep, restarting, down).
  } catch (error) {
    // Log it for us, and give the browser a clean 502 answer.
    console.error("[backend proxy] fetch failed", { method: "GET", url: backendApiUrl, error });
    return backendUnavailableResponse();
  }

  // Send the backend's answer back to the browser.
  return buildProxyResponse(response);
}

// Forward any request that can have a body (POST etc.) to the backend.
export async function proxyBackendRequest(request: NextRequest, path: string) {
  const backendApiUrl = getBackendApiUrl(path);
  const headers = new Headers();
  const accept = request.headers.get("accept");
  // Remember the type of the body (JSON, form, ...).
  const contentType = request.headers.get("content-type") ?? "";
  // The body to forward, if there is one.
  let body: BodyInit | undefined;

  if (accept) {
    headers.set("accept", accept);
  }

  // Only requests that can carry a body need this.
  if (request.method !== "GET" && request.method !== "HEAD") {
    // File uploads come as a form; read them as a form.
    if (contentType.includes("multipart/form-data")) {
      body = await request.formData();
      // Everything else (like JSON) we forward as plain text.
    } else {
      const rawBody = await request.text();
      body = rawBody;

      // Pass the content type along so the backend can read the body.
      if (contentType) {
        headers.set("content-type", contentType);
      }
    }
  }

  // Log what we forward (helpful when debugging).
  console.log("[backend proxy] forwarding request", {
    method: request.method,
    url: backendApiUrl,
  });

  let response: Response;

  // Call the backend.
  try {
    response = await fetch(backendApiUrl, {
      method: request.method,
      headers,
      body,
      cache: "no-store",
      redirect: "manual",
    });
    // Backend not reachable: log and return a clean 502.
  } catch (error) {
    console.error("[backend proxy] fetch failed", {
      method: request.method,
      url: backendApiUrl,
      error,
    });
    return backendUnavailableResponse();
  }

  // Log what the backend answered.
  console.log("[backend proxy] backend response", {
    method: request.method,
    url: backendApiUrl,
    status: response.status,
    ok: response.ok,
  });

  // Send the answer back to the browser.
  return buildProxyResponse(response);
}
