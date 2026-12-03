// What the server will accept as an audio upload, checked before any bytes
// leave the browser. The server re-validates size (MAX_UPLOAD_BYTES
// middleware) and extension (POST /api/upload); this is the fast, friendly
// copy of those rules plus two the server can't phrase well: an empty file,
// and a non-audio file renamed to look like one.

/** Mirrors the backend's MAX_UPLOAD_BYTES default. */
// The biggest file we allow: 50 MB (the same as on the server).
export const MAX_UPLOAD_BYTES = 50 * 1024 * 1024;

/** Mirrors backend/app/inference.py SUPPORTED_AUDIO_EXTENSIONS. */
// The file types we accept. The same list as on the server.
export const AUDIO_EXTENSIONS = [".wav", ".mp3", ".flac", ".ogg", ".m4a", ".webm"] as const;

// Audio-only files in a container browsers often label as video.
// Types that browsers sometimes use for audio-only files.
const AUDIO_CONTAINER_TYPES = new Set(["video/webm", "video/mp4", "video/ogg"]);

// The reason a file was rejected, with a message for the user.
export type AudioFileRejection = {
  // The possible reasons.
  reason: "empty" | "unsupported_extension" | "unsupported_type" | "too_large";
  // A text for the user.
  message: string;
};

// We only need the file's name, type and size.
type FileLike = Pick<File, "name" | "type" | "size">;

// Checks if the file's name ends with a supported audio extension.
function hasAudioExtension(name: string): boolean {
  // Make the name lowercase.
  const lower = name.toLowerCase();
  // True if it ends with one of the allowed extensions.
  return AUDIO_EXTENSIONS.some((extension) => lower.endsWith(extension));
}

// An empty type means the browser doesn't know, so we let the extension decide.
// An empty type means the browser couldn't tell; the extension decides then.
// The type is OK if it's empty, starts with "audio/", or is a known audio container.
function hasAudioType(type: string): boolean {
  return type === "" || type.startsWith("audio/") || AUDIO_CONTAINER_TYPES.has(type);
}

// Checks a file. Gives nothing if it's fine, otherwise the first problem it has.
/** Null when the file can be uploaded; otherwise the first reason it can't. */
export function checkAudioFile(file: FileLike): AudioFileRejection | null {
  // If the file is empty...
  if (file.size === 0) {
    // ...reject it.
    return {
      // The reason.
      reason: "empty",
      // A message with the file's name.
      message: `“${file.name}” is empty (0 bytes). Choose a file with audio in it.`,
    };
  }
  // If the extension isn't supported...
  if (!hasAudioExtension(file.name)) {
    // ...reject it.
    return {
      // The reason.
      reason: "unsupported_extension",
      // A message that lists the supported formats.
      message: `“${file.name}” isn't a supported audio format. Use WAV, MP3, FLAC, OGG, M4A or WebM.`,
    };
  }
  // If the type isn't audio...
  if (!hasAudioType(file.type)) {
    // ...reject it.
    return {
      // The reason.
      reason: "unsupported_type",
      // A message that says what the file really is.
      message: `“${file.name}” isn't an audio file (it's ${file.type}). Choose an audio recording.`,
    };
  }
  // If the file is too big...
  if (file.size > MAX_UPLOAD_BYTES) {
    // ...reject it.
    return {
      // The reason.
      reason: "too_large",
      // A message that says the limit in MB.
      message: `File is too large. The limit is ${MAX_UPLOAD_BYTES / (1024 * 1024)} MB.`,
    };
  }
  // Everything is fine, so no problem to report.
  return null;
}
