import { isChannelActive, monoGains, rmsDecibels } from "../../src/domain/monoMix";

describe("rmsDecibels", () => {
  it("is -Infinity for silence", () => {
    expect(rmsDecibels(new Float32Array(64))).toBe(-Infinity);
  });

  it("is about -6 dB for a constant half-scale signal", () => {
    expect(rmsDecibels(new Float32Array(64).fill(0.5))).toBeCloseTo(-6.02, 1);
  });
});

describe("isChannelActive", () => {
  it("treats an unused interface input (~-90 dB) as silent and a mic (~-35 dB) as active", () => {
    expect(isChannelActive(-90)).toBe(false);
    expect(isChannelActive(-35)).toBe(true);
  });
});

describe("monoGains", () => {
  it("uses only the left channel when the right one never had sound", () => {
    expect(monoGains(true, false)).toEqual([1, 0]);
  });

  it("uses only the right channel when the left one never had sound", () => {
    expect(monoGains(false, true)).toEqual([0, 1]);
  });

  it("averages both when both have sound, so a real stereo mic can't clip", () => {
    expect(monoGains(true, true)).toEqual([0.5, 0.5]);
  });

  it("averages both before anything has been heard", () => {
    expect(monoGains(false, false)).toEqual([0.5, 0.5]);
  });
});
