// Seeds for variant generation. The generator samples at random; sending the
// same seed with the same clip and settings gives the same melodies, which
// is what lets a user repeat a result they liked.

/** Largest seed offered: fits a signed 32-bit int, well inside what the
 * backend's torch.Generator.manual_seed accepts. */
export const MAX_SEED = 2_147_483_647;

/** A random seed from 0 to MAX_SEED. `random` returns a number in [0, 1). */
export function newSeed(random: () => number = Math.random): number {
  return Math.min(MAX_SEED, Math.floor(random() * (MAX_SEED + 1)));
}

/** The seed a user typed, or null unless it is a whole number from 0 to MAX_SEED. */
export function parseSeed(text: string): number | null {
  const trimmed = text.trim();
  if (!/^\d+$/.test(trimmed)) {
    return null;
  }
  const value = Number(trimmed);
  return value <= MAX_SEED ? value : null;
}
