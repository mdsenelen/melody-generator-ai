// The address we use for the backend on your own computer.
const DEFAULT_BACKEND_BASE_URL = "http://127.0.0.1:8000";

// Tells if the address is just the placeholder from the example file.
function isPlaceholderBackendUrl(value: string) {
  // Check the text.
  return /your-backend-url\.onrender\.com/i.test(value);
}

// Client-safe: only reads the NEXT_PUBLIC_ var, which Next.js inlines into
// the browser bundle. Server-only vars (BACKEND_BASE_URL, BACKEND_URL) are
// intentionally not read here since they aren't available client-side.
// Works out the backend's address for the browser.
function getPublicBackendOrigin() {
  // Read the public setting, without extra spaces.
  const trimmed = process.env.NEXT_PUBLIC_BACKEND_URL?.trim();
  // Use it, or use the default.
  const configured = trimmed ? trimmed : DEFAULT_BACKEND_BASE_URL;
  // If it's the placeholder, use the default.
  const rawBaseUrl = isPlaceholderBackendUrl(configured) ? DEFAULT_BACKEND_BASE_URL : configured;
  // Remove extra slashes at the end, and a trailing "/api".
  return rawBaseUrl.replace(/\/+$/, "").replace(/\/api$/, "");
}

// Makes sure a path starts with a slash.
function normalizePath(path: string) {
  // If it already starts with "/", keep it. Otherwise add one.
  return path.startsWith("/") ? path : `/${path}`;
}

// Gives the full address of an API route, like ".../api/upload".
export function getPublicBackendApiUrl(path: string) {
  // Address, then "/api", then the path.
  return `${getPublicBackendOrigin()}/api${normalizePath(path)}`;
}

// For the few routes registered on the FastAPI app directly rather than
// under /api (e.g. /health -- see backend/app/main.py).
// Gives the full address of a route that isn't under "/api", like "/health".
export function getPublicBackendBaseUrl(path: string) {
  // Address, then the path.
  return `${getPublicBackendOrigin()}${normalizePath(path)}`;
}
