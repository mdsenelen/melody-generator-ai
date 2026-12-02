import { isChannelActive, monoGains, rmsDecibels } from "../src/domain/monoMix";

export type MonoStream = {
  /** One-channel stream to hand to MediaRecorder. */
  stream: MediaStream;
  /** Stops the level checks and closes the audio context. */
  stop: () => void;
};

const CHECK_EVERY_MS = 100;
// Smooths gain changes so switching channels doesn't click.
const GAIN_SMOOTHING_SEC = 0.02;

/**
 * Mixes a two-channel microphone down to one channel, dropping a channel
 * that has never carried sound (an unused interface input). Returns null
 * when there's nothing to do: a one-channel mic, a browser that doesn't
 * report the channel count, or no Web Audio.
 *
 * The level check reads two 1024-sample blocks ten times a second, which is
 * small enough for the main thread.
 */
export function toMonoStream(input: MediaStream): MonoStream | null {
  const AudioContextClass = globalThis.AudioContext;
  const channels = input.getAudioTracks()[0]?.getSettings().channelCount;
  if (!AudioContextClass || channels !== 2) {
    return null;
  }

  const context = new AudioContextClass();
  const source = context.createMediaStreamSource(input);
  const splitter = context.createChannelSplitter(2);
  const destination = context.createMediaStreamDestination();
  destination.channelCount = 1;
  destination.channelCountMode = "explicit";
  source.connect(splitter);

  const gains = [context.createGain(), context.createGain()];
  const analysers = [context.createAnalyser(), context.createAnalyser()];
  const buffers = analysers.map((analyser) => {
    analyser.fftSize = 1024;
    return new Float32Array(analyser.fftSize);
  });
  gains.forEach((gain, channel) => {
    splitter.connect(gain, channel);
    splitter.connect(analysers[channel]!, channel);
    // Two one-channel inputs into one node are summed, not averaged.
    gain.connect(destination);
  });

  // "Has ever had sound", so a pause in playing doesn't flip the mix back.
  const everActive = [false, false];
  const applyGains = () => {
    const [left, right] = monoGains(everActive[0]!, everActive[1]!);
    gains[0]!.gain.setTargetAtTime(left, context.currentTime, GAIN_SMOOTHING_SEC);
    gains[1]!.gain.setTargetAtTime(right, context.currentTime, GAIN_SMOOTHING_SEC);
  };
  applyGains();

  const timer = setInterval(() => {
    analysers.forEach((analyser, channel) => {
      const buffer = buffers[channel]!;
      analyser.getFloatTimeDomainData(buffer);
      if (isChannelActive(rmsDecibels(buffer))) {
        everActive[channel] = true;
      }
    });
    applyGains();
  }, CHECK_EVERY_MS);

  return {
    stream: destination.stream,
    stop: () => {
      clearInterval(timer);
      void context.close();
    },
  };
}
