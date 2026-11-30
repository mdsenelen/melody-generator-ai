// Zod's "safeParse" checks data against a shape without throwing.
import { safeParse } from "zod/mini";
// Types from Zod for issues, schemas and the checked output.
import type { $ZodIssue, $ZodType, output } from "zod/v4/core";

// The code for "this try hung for too long".
import { HUNG_ATTEMPT_CODE } from "../../src/domain/retryPolicy";

// The options for a request: the normal fetch options, plus the content type we expect.
type RequestJsonOptions = RequestInit & {
  expectedContentType?: string;
};

// Thrown by requestJson on a non-ok response. `code` and `retryAfterSeconds`
// are read from response headers (x-error-code, retry-after) rather than
// the JSON body, so `detail` stays a plain string everywhere -- no change
// to the shape of any existing error response.
// An error that carries extra details: the HTTP status, a short code, and a wait time.
export type RequestError = Error & {
  status?: number;
  code?: string;
  retryAfterSeconds?: number;
};

// Makes an error with a message and extra details.
function createRequestError(
  message: string,
  fields: { status?: number; code?: string; retryAfterSeconds?: number } = {},
): RequestError {
  // Make an Error and copy the extra details onto it.
  return Object.assign(new Error(message), fields);
}

// Say what the user can actually check instead of the opaque "Failed to
// fetch". Tagged with a distinct code (rather than left as a bare Error) so
// callers can tell "couldn't reach the server at all" apart from any other
// status-less Error thrown elsewhere in their own request flow.
// Makes the error for "we couldn't reach the server at all".
export function createNetworkError(
  message = "Couldn't reach the server. Check your connection and try again; if it keeps happening the server may be down or waking up.",
): RequestError {
  // It has the code "network_error", so other code can tell it apart.
  return createRequestError(message, { code: "network_error" });
}

// An attempt abandoned after its own timeout (see withAttemptTimeout): the
// server never answered, which on Render's free tier means it's still waking.
// Makes the error for "this try took too long and we gave up".
export function createHungAttemptError(): RequestError {
  // It has the "hung try" code.
  return createRequestError("The server took too long to answer.", { code: HUNG_ATTEMPT_CODE });
}

// The response arrived but doesn't match its contract (src/domain/contracts).
// Retrying gets the same body back, so this is never retried; the zod issues
// go to the console, not to the user.
// The error for "the server answered, but not in the shape we expect".
export class ContractError extends Error {
  // Its code.
  readonly code = "contract_error";
  // The list of problems Zod found.
  readonly issues: readonly $ZodIssue[];

  // Set up the error.
  constructor(issues: readonly $ZodIssue[]) {
    // Use a friendly message for the user.
    super(
      "The server sent a response this page can't read. Please reload and try again; if it keeps happening, report it.",
    );
    // Give it a name, so other code can recognise it.
    this.name = "ContractError";
    // Keep the list of problems (they go to the console, not to the user).
    this.issues = issues;
  }
}

// Reads text as JSON. If it isn't JSON, we give back nothing.
function tryParseJson(raw: string): unknown {
  // Try to parse it.
  try {
    // Read the JSON.
    return JSON.parse(raw);
    // If that fails...
  } catch {
    // ...give back nothing.
    return undefined;
  }
}

// Reads the "detail" message that our server puts in error answers.
function detailOf(body: unknown): string | null {
  // If the body is an object with a "detail"...
  if (typeof body === "object" && body !== null && "detail" in body) {
    // ...take it...
    const { detail } = body;
    // ...and give it back only if it's a non-empty text.
    return typeof detail === "string" && detail ? detail : null;
  }
  // Otherwise nothing.
  return null;
}

// Gives the address of a request as text, for logs.
function describeInput(input: RequestInfo | URL): string {
  // If it's already text, use it.
  if (typeof input === "string") return input;
  // If it's a URL object, use its address. Otherwise take the address from the request.
  return input instanceof URL ? input.href : input.url;
}

/**
 * fetch + parse. The body is validated against `schema` and the parsed value
 * returned, so nothing downstream ever trusts an unchecked cast.
 */
// Sends a request and checks the answer against the schema. It never trusts an unchecked answer.
export async function requestJson<S extends $ZodType>(
  // The address.
  input: RequestInfo | URL,
  // The shape the answer must have.
  schema: S,
  // Extra options.
  options: RequestJsonOptions = {},
): Promise<output<S>> {
  // The server's answer.
  let response: Response;
  // Try to send the request.
  try {
    // Send it.
    response = await fetch(input, options);
    // If it fails...
  } catch (error) {
    // Browsers reject fetch with a TypeError ("Failed to fetch") on network
    // or CORS failures. Anything else (e.g. an AbortError) is the caller's.
    // ...and it wasn't a TypeError (for example a cancel)...
    if (!(error instanceof TypeError)) {
      // ...pass it on as it is.
      throw error;
    }
    // A TypeError means the network or CORS failed, so we say "couldn't reach the server".
    throw createNetworkError();
  }
  // The type of content the server sent.
  const contentType = response.headers.get("content-type") ?? "";
  // The whole body as text.
  const rawBody = await response.text();
  // Try to read it as JSON.
  const body = tryParseJson(rawBody);

  // If the server answered with an error code...
  if (!response.ok) {
    // Look for our "detail" message.
    const detail = detailOf(body);
    // If there isn't one...
    if (!detail) {
      // ...write a note in the console, to help us debug.
      console.error("[request] non-JSON error response", {
        status: response.status,
        contentType,
        rawBody,
      });
    }
    // The error code in the header.
    const code = response.headers.get("x-error-code");
    // The wait time in the header.
    const retryAfterRaw = response.headers.get("retry-after");
    // Turn the wait time into a number.
    const retryAfterSeconds = retryAfterRaw ? Number(retryAfterRaw) : NaN;
    // Throw an error with the message and the details.
    throw createRequestError(detail || `Request failed (${response.status})`, {
      // The HTTP status.
      status: response.status,
      // The code, if there is one.
      ...(code ? { code } : {}),
      // The wait time, if it's a real number.
      ...(Number.isFinite(retryAfterSeconds) ? { retryAfterSeconds } : {}),
    });
  }

  // If the body isn't JSON...
  if (body === undefined) {
    // ...the content type we expected.
    const fallback = options.expectedContentType ?? "application/json";
    // Write a note in the console...
    console.error("[request] unexpected response content type", {
      expected: fallback,
      contentType,
      rawBody,
    });
    // ...and throw an error.
    throw new Error(`Expected ${fallback} response but received content-type "${contentType}"`);
  }

  // Check the body against the schema.
  const parsed = safeParse(schema, body);
  // If it doesn't match...
  if (!parsed.success) {
    // ...write a note in the console...
    console.error("[request] response failed its contract", {
      url: describeInput(input),
      issues: parsed.error.issues,
    });
    // ...and throw a "contract" error.
    throw new ContractError(parsed.error.issues);
  }
  // Everything is fine: give back the checked data.
  return parsed.data;
}
