import { jest } from "@jest/globals";

// jsdom has no MediaRecorder or getUserMedia. This fake records instantly:
// stop() emits one webm chunk, then onstop -- the same order a browser uses.

export class FakeMediaRecorder {
  static isTypeSupported() {
    return true;
  }

  /** The stream the most recent recorder was given. */
  static lastStream: MediaStream | null = null;

  state: "inactive" | "recording" = "inactive";
  mimeType = "audio/webm";
  ondataavailable: ((event: { data: Blob }) => void) | null = null;
  onstop: (() => void) | null = null;

  constructor(stream: MediaStream) {
    FakeMediaRecorder.lastStream = stream;
  }

  start() {
    this.state = "recording";
  }

  stop() {
    this.state = "inactive";
    this.ondataavailable?.({ data: new Blob(["fake-audio"], { type: "audio/webm" }) });
    this.onstop?.();
  }
}

/** Stopped before any audio arrived: the browser emits only an empty chunk. */
export class SilentMediaRecorder extends FakeMediaRecorder {
  stop() {
    this.state = "inactive";
    this.ondataavailable?.({ data: new Blob([], { type: "audio/webm" }) });
    this.onstop?.();
  }
}

export function fakeStream(): MediaStream {
  return { getTracks: () => [], getAudioTracks: () => [] } as unknown as MediaStream;
}

export type FakeInputDevice = { deviceId: string; label: string };

/**
 * A granted microphone: MediaRecorder + getUserMedia resolving a stream.
 *
 * `devices` is what enumerateDevices() reports. Like a real browser, labels
 * come back empty until getUserMedia has succeeded once (`labelsHidden`).
 * Returns the mocks so a test can read the constraints getUserMedia received,
 * plus `hideLabels()` (a one-time permission lapsing) and `fireDeviceChange()`
 * (a device being plugged in or switched on).
 */
export function installFakeMicrophone({
  silent = false,
  devices = [],
  stream,
}: { silent?: boolean; devices?: FakeInputDevice[]; stream?: MediaStream } = {}) {
  (globalThis as unknown as { MediaRecorder: unknown }).MediaRecorder = silent
    ? SilentMediaRecorder
    : FakeMediaRecorder;

  let permissionGranted = false;
  const getUserMedia = jest.fn((constraints?: MediaStreamConstraints) => {
    void constraints;
    permissionGranted = true;
    return Promise.resolve(stream ?? fakeStream());
  });
  const enumerateDevices = jest.fn(() =>
    Promise.resolve(
      devices.map((device) => ({
        kind: "audioinput" as const,
        groupId: "",
        deviceId: device.deviceId,
        label: permissionGranted ? device.label : "",
        toJSON: () => ({}),
      })),
    ),
  );
  const listeners = new Set<() => void>();
  Object.defineProperty(globalThis.navigator, "mediaDevices", {
    value: {
      getUserMedia,
      enumerateDevices,
      addEventListener: jest.fn((type: string, listener: () => void) => {
        if (type === "devicechange") listeners.add(listener);
      }),
      removeEventListener: jest.fn((type: string, listener: () => void) => {
        if (type === "devicechange") listeners.delete(listener);
      }),
    },
    configurable: true,
  });
  return {
    getUserMedia,
    enumerateDevices,
    hideLabels: () => {
      permissionGranted = false;
    },
    fireDeviceChange: () => listeners.forEach((listener) => listener()),
  };
}
