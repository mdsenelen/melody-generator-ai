// Just enough Web Audio for toMonoStream: no sound is processed. Each
// channel's analyser reports a constant level the test sets with setLevels().

class FakeNode {
  connect(..._args: unknown[]) {
    void _args;
  }
  disconnect() {}
}

class FakeGain extends FakeNode {
  target = 1;
  gain = {
    value: 1,
    setTargetAtTime: (value: number) => {
      this.target = value;
    },
  };
}

class FakeAnalyser extends FakeNode {
  fftSize = 1024;
  constructor(private readonly level: () => number) {
    super();
  }
  getFloatTimeDomainData(buffer: Float32Array) {
    buffer.fill(this.level());
  }
}

class FakeDestination extends FakeNode {
  channelCount = 2;
  channelCountMode = "max";
  stream = { id: "mono-destination" } as unknown as MediaStream;
}

export class FakeAudioContext {
  static last: FakeAudioContext | null = null;

  currentTime = 0;
  closed = false;
  gains: FakeGain[] = [];
  destination = new FakeDestination();
  private levels: [number, number] = [0, 0];
  private analyserCount = 0;

  constructor() {
    FakeAudioContext.last = this;
  }

  setLevels(left: number, right: number) {
    this.levels = [left, right];
  }

  createMediaStreamSource() {
    return new FakeNode();
  }
  createChannelSplitter() {
    return new FakeNode();
  }
  createGain() {
    const gain = new FakeGain();
    this.gains.push(gain);
    return gain;
  }
  createAnalyser() {
    const channel = this.analyserCount++;
    return new FakeAnalyser(() => this.levels[channel] ?? 0);
  }
  createMediaStreamDestination() {
    return this.destination;
  }
  close() {
    this.closed = true;
    return Promise.resolve();
  }
}

export function installFakeAudioContext() {
  FakeAudioContext.last = null;
  (globalThis as unknown as { AudioContext: unknown }).AudioContext = FakeAudioContext;
}

/** A microphone stream whose track reports `channelCount` channels. */
export function stereoStream(channelCount: number): MediaStream {
  const track = { getSettings: () => ({ channelCount }), stop: () => {} };
  return {
    getAudioTracks: () => [track],
    getTracks: () => [track],
  } as unknown as MediaStream;
}
