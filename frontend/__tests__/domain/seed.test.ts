import { MAX_SEED, newSeed, parseSeed } from "../../src/domain/seed";

describe("newSeed", () => {
  it("maps the random source onto whole numbers from 0 to MAX_SEED", () => {
    expect(newSeed(() => 0)).toBe(0);
    expect(newSeed(() => 0.5)).toBe(Math.floor(0.5 * (MAX_SEED + 1)));
    expect(newSeed(() => 0.999999999999)).toBe(MAX_SEED);
  });

  it("gives different seeds for different random draws", () => {
    expect(newSeed(() => 0.1)).not.toBe(newSeed(() => 0.2));
  });

  it("produces a valid seed with the default random source", () => {
    const seed = newSeed();
    expect(Number.isInteger(seed)).toBe(true);
    expect(seed).toBeGreaterThanOrEqual(0);
    expect(seed).toBeLessThanOrEqual(MAX_SEED);
  });
});

describe("parseSeed", () => {
  it.each([
    ["0", 0],
    ["42", 42],
    [" 7 ", 7],
    [String(MAX_SEED), MAX_SEED],
  ])("accepts %j", (text, expected) => {
    expect(parseSeed(text)).toBe(expected);
  });

  it.each(["", "  ", "-1", "1.5", "1e3", "abc", "12abc", String(MAX_SEED + 1)])(
    "rejects %j",
    (text) => {
      expect(parseSeed(text)).toBeNull();
    },
  );
});
