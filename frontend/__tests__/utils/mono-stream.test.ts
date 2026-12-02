import { toMonoStream } from "../../utils/mono-stream";
import {
  FakeAudioContext,
  installFakeAudioContext,
  stereoStream,
} from "../../src/test/fakes/audioContext";

describe("toMonoStream", () => {
  afterEach(() => {
    jest.useRealTimers();
  });

  it("leaves a one-channel microphone alone", () => {
    installFakeAudioContext();
    expect(toMonoStream(stereoStream(1))).toBeNull();
  });

  it("leaves the stream alone when the browser has no Web Audio", () => {
    (globalThis as unknown as { AudioContext?: unknown }).AudioContext = undefined;
    expect(toMonoStream(stereoStream(2))).toBeNull();
  });

  it("records a one-channel stream from a two-channel microphone", () => {
    installFakeAudioContext();
    const mono = toMonoStream(stereoStream(2));
    const context = FakeAudioContext.last!;

    expect(mono?.stream).toBe(context.destination.stream);
    expect(context.destination.channelCount).toBe(1);
    expect(context.destination.channelCountMode).toBe("explicit");
    // Nothing heard yet: both channels at half.
    expect(context.gains.map((gain) => gain.target)).toEqual([0.5, 0.5]);
  });

  it("drops a silent channel once the other has had sound (iD4: mic on input 1 only)", () => {
    jest.useFakeTimers();
    installFakeAudioContext();
    toMonoStream(stereoStream(2));
    const context = FakeAudioContext.last!;

    context.setLevels(0.05, 0.00003); // about -26 dB and -90 dB
    jest.advanceTimersByTime(150);

    expect(context.gains.map((gain) => gain.target)).toEqual([1, 0]);
  });

  it("goes back to averaging if the second channel starts to carry sound too", () => {
    jest.useFakeTimers();
    installFakeAudioContext();
    toMonoStream(stereoStream(2));
    const context = FakeAudioContext.last!;

    context.setLevels(0.05, 0);
    jest.advanceTimersByTime(150);
    context.setLevels(0.05, 0.05);
    jest.advanceTimersByTime(150);

    expect(context.gains.map((gain) => gain.target)).toEqual([0.5, 0.5]);
  });

  it("stop() ends the level checks and closes the audio context", () => {
    jest.useFakeTimers();
    installFakeAudioContext();
    const mono = toMonoStream(stereoStream(2))!;
    const context = FakeAudioContext.last!;

    mono.stop();
    context.setLevels(0.05, 0);
    jest.advanceTimersByTime(500);

    expect(context.closed).toBe(true);
    expect(context.gains.map((gain) => gain.target)).toEqual([0.5, 0.5]);
  });
});
