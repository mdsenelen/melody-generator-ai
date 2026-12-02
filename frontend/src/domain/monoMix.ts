// Rules for turning a two-channel microphone into one channel.
//
// Audio interfaces such as the Audient iD4 have two inputs. The browser
// records both, so a mic on input 1 lands in the left channel and input 2
// stays silent on the right. Played back, that sounds one-sided, and
// anything that mixes it down by averaging halves the level (-6 dB).

/** A channel quieter than this (RMS, dBFS) counts as unused. */
export const ACTIVE_CHANNEL_DB = -60;

/** Root-mean-square level of a block of samples, in dBFS. */
export function rmsDecibels(samples: Float32Array): number {
  let sum = 0;
  for (const sample of samples) {
    sum += sample * sample;
  }
  const rms = Math.sqrt(sum / samples.length);
  return rms === 0 ? -Infinity : 20 * Math.log10(rms);
}

export function isChannelActive(levelDb: number): boolean {
  return levelDb > ACTIVE_CHANNEL_DB;
}

/**
 * How much of each channel goes into the mono mix, given whether each has
 * ever carried sound. One live channel is passed at full level; otherwise
 * both are averaged, which can't clip even if they carry the same signal.
 */
export function monoGains(leftActive: boolean, rightActive: boolean): [number, number] {
  if (leftActive && !rightActive) return [1, 0];
  if (rightActive && !leftActive) return [0, 1];
  return [0.5, 0.5];
}
