// Zod checks that data from the server has the shape we expect. This is its small version.
import * as z from "zod/mini";

// POST /api/upload (backend/app/main.py upload_audio): 201 with the stored
// upload's id and on-disk filename. Both are sent back verbatim later
// (upload_id / filename form fields), so neither may be empty.
// The answer after an upload.
export const uploadResponseSchema = z.object({
  // The id of the upload (not empty).
  id: z.string().check(z.minLength(1)),
  // The file's name on the server (not empty).
  filename: z.string().check(z.minLength(1)),
});

// The TypeScript type of that answer.
export type UploadResponse = z.infer<typeof uploadResponseSchema>;
