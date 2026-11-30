// Split out of transcribeInBrowser.ts so tests can stub WebAudio decoding
// (jsdom has no OfflineAudioContext) while still running the real worker
// runner around it.

// Basic Pitch's required input rate (AUDIO_SAMPLE_RATE in @spotify/basic-pitch).
// The sample rate the Basic Pitch model needs: 22,050 audio values per second.
const BASIC_PITCH_SAMPLE_RATE = 22050;

// Special error for "the browser couldn't read this audio file".
export class BrowserDecodeError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "BrowserDecodeError";
  }
}

// The decoded audio: a list of numbers plus the length in seconds.
export type DecodedAudio = { audio: Float32Array; durationSec: number };

// decodeAudioData on an OfflineAudioContext resamples to that context's
// rate, so one native call both decodes and resamples to 22050 Hz -- no
// second full-length buffer at the source rate kept around in JS.
// Reads an audio file and returns mono audio at 22,050 Hz.
export async function decodeToMono22050(file: File): Promise<DecodedAudio> {
  let buffer: AudioBuffer;
  try {
    // An offline audio context is a decoder that doesn't play anything. We give it the target rate.
    const context = new OfflineAudioContext(1, 1, BASIC_PITCH_SAMPLE_RATE);
    // Read the file's bytes and let the browser decode and resample them in one step.
    buffer = await context.decodeAudioData(await file.arrayBuffer());
  } catch (error) {
    // If decoding fails, throw our own error so the caller can fall back to the server.
    throw new BrowserDecodeError(error instanceof Error ? error.message : "Could not decode audio");
  }
  // Make one empty channel (mono) as long as the audio.
  const mono = new Float32Array(buffer.length);
  // Go through each channel (left, right, ...).
  for (let channel = 0; channel < buffer.numberOfChannels; channel += 1) {
    // Take that channel's samples.
    const data = buffer.getChannelData(channel);
    // Go through each sample.
    for (let i = 0; i < data.length; i += 1) {
      // Add this channel's share, so the result is the average of all channels.
      mono[i] += data[i] / buffer.numberOfChannels;
    }
  }
  // Return the mono audio and how long it is.
  return { audio: mono, durationSec: buffer.duration };
}
