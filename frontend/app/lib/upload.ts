// The function that checks if a file is acceptable.
import { checkAudioFile } from "../../src/domain/audioFile";
// The shape of the answer after an upload.
import { uploadResponseSchema, type UploadResponse } from "../../src/domain/contracts/upload";
// The function that gives the backend's address.
import { getPublicBackendApiUrl } from "./backendUrl";
// The function that sends a request and checks the answer.
import { requestJson } from "./request";

// Big files may be too large for the Next.js server, so we send them straight to the backend.
// Uploaded audio can exceed Vercel's ~4.5MB serverless function body limit,
// so this goes straight to the backend instead of through the Next.js
// /api/upload proxy route.
// Uploads a file to the backend.
export async function uploadFile(
  file: File,
  options: { signal?: AbortSignal } = {},
): Promise<UploadResponse> {
  // First check the file in the browser.
  const rejection = checkAudioFile(file);
  // If it's not acceptable...
  if (rejection) {
    // ...stop with its message.
    throw new Error(rejection.message);
  }

  // Make a form to carry the file.
  const formData = new FormData();
  // Put the file in the form.
  formData.append("file", file);

  // Send the form to /upload and check the answer.
  return requestJson(getPublicBackendApiUrl("/upload"), uploadResponseSchema, {
    // Use the POST method.
    method: "POST",
    // The form is the body.
    body: formData,
    // We expect JSON back.
    expectedContentType: "application/json",
    // The cancel signal.
    signal: options.signal,
  });
}
