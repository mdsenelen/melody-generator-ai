import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import { AudioRecorder } from "../../components/audio-recorder";
import { FakeMediaRecorder, installFakeMicrophone } from "../../src/test/fakes/microphone";
import {
  FakeAudioContext,
  installFakeAudioContext,
  stereoStream,
} from "../../src/test/fakes/audioContext";

beforeEach(() => {
  installFakeMicrophone();
  global.URL.createObjectURL = jest.fn().mockReturnValue("blob:fake-url");
  global.URL.revokeObjectURL = jest.fn();
});

describe("AudioRecorder", () => {
  it("starts in a ready-to-record state with Stop disabled", () => {
    render(<AudioRecorder onRecordingComplete={jest.fn()} />);
    expect(screen.getByText("Ready to record")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /stop/i })).toBeDisabled();
  });

  it("goes through record -> stop -> preview -> use recording", async () => {
    const user = userEvent.setup();
    const onRecordingComplete = jest.fn();
    render(<AudioRecorder onRecordingComplete={onRecordingComplete} />);

    await user.click(screen.getByRole("button", { name: /record/i }));
    await waitFor(() => expect(screen.getByText("Recording...")).toBeInTheDocument());
    expect(screen.getByRole("button", { name: /record/i })).toBeDisabled();

    await user.click(screen.getByRole("button", { name: /stop/i }));
    expect(await screen.findByRole("button", { name: /use this recording/i })).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /use this recording/i }));

    expect(onRecordingComplete).toHaveBeenCalledTimes(1);
    const [file] = onRecordingComplete.mock.calls[0];
    expect(file).toBeInstanceOf(File);
  });

  it("reports when capture starts and when it stops", async () => {
    const user = userEvent.setup();
    const onRecordingStateChange = jest.fn();
    render(
      <AudioRecorder
        onRecordingComplete={jest.fn()}
        onRecordingStateChange={onRecordingStateChange}
      />,
    );

    await user.click(screen.getByRole("button", { name: /record/i }));
    await waitFor(() => expect(onRecordingStateChange).toHaveBeenLastCalledWith(true));

    await user.click(screen.getByRole("button", { name: /stop/i }));
    await waitFor(() => expect(onRecordingStateChange).toHaveBeenLastCalledWith(false));
  });

  it("lets the user discard a preview and record again", async () => {
    const user = userEvent.setup();
    render(<AudioRecorder onRecordingComplete={jest.fn()} />);

    await user.click(screen.getByRole("button", { name: /record/i }));
    await user.click(screen.getByRole("button", { name: /stop/i }));
    await screen.findByRole("button", { name: /use this recording/i });

    await user.click(screen.getByRole("button", { name: /record again/i }));

    expect(screen.getByText("Ready to record")).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /use this recording/i })).not.toBeInTheDocument();
  });

  it("shows an error message when microphone access is denied", async () => {
    const user = userEvent.setup();
    Object.defineProperty(global.navigator, "mediaDevices", {
      value: {
        getUserMedia: jest.fn().mockRejectedValue(new Error("Permission denied")),
      },
      configurable: true,
    });

    render(<AudioRecorder onRecordingComplete={jest.fn()} />);
    await user.click(screen.getByRole("button", { name: /record/i }));

    expect(await screen.findByText("Permission denied")).toBeInTheDocument();
    expect(screen.getByText("Recording unavailable")).toBeInTheDocument();
  });

  it("says nothing was recorded instead of offering an empty recording", async () => {
    installFakeMicrophone({ silent: true });
    const user = userEvent.setup();
    const onRecordingComplete = jest.fn();
    render(<AudioRecorder onRecordingComplete={onRecordingComplete} />);

    await user.click(screen.getByRole("button", { name: /record/i }));
    await user.click(screen.getByRole("button", { name: /stop/i }));

    expect(await screen.findByText(/nothing was recorded/i)).toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /use this recording/i })).not.toBeInTheDocument();
    expect(onRecordingComplete).not.toHaveBeenCalled();
  });

  // Record and Stop are stacked; "Recording..." is longer than "Stop", so both
  // must be pinned to the same width or the stack looks ragged mid-recording.
  it("gives Record and Stop the same width", () => {
    render(<AudioRecorder onRecordingComplete={jest.fn()} />);
    const widthClasses = (name: RegExp) =>
      screen
        .getByRole("button", { name })
        .className.split(" ")
        .filter((c) => /^(w-|max-w-)/.test(c))
        .sort();
    expect(widthClasses(/record from microphone/i)).toEqual(widthClasses(/^stop$/i));
  });

  describe("microphone choice", () => {
    const micPicker = () => screen.getByRole("combobox", { name: /microphone/i });
    // The list is only in the page while open, so every look at the options
    // opens it first.
    async function openMics(user: ReturnType<typeof userEvent.setup>) {
      await user.click(micPicker());
    }
    async function chooseMic(user: ReturnType<typeof userEvent.setup>, name: string) {
      await openMics(user);
      await user.click(screen.getByRole("option", { name }));
    }

    const devices = [
      { deviceId: "headset", label: "Headset Mic" },
      { deviceId: "usb", label: "USB Condenser" },
    ];

    it("does not ask for the microphone just by loading the page", () => {
      const { getUserMedia } = installFakeMicrophone({ devices });
      render(<AudioRecorder onRecordingComplete={jest.fn()} />);

      expect(micPicker()).toHaveTextContent("System default");
      expect(getUserMedia).not.toHaveBeenCalled();
    });

    it("lists the available microphones once a recording has granted access", async () => {
      const user = userEvent.setup();
      const { getUserMedia } = installFakeMicrophone({ devices });
      render(<AudioRecorder onRecordingComplete={jest.fn()} />);

      await user.click(screen.getByRole("button", { name: /record from microphone/i }));
      await user.click(screen.getByRole("button", { name: /stop/i }));
      await waitFor(() => expect(micPicker()).not.toBeDisabled());
      await openMics(user);

      expect(await screen.findByRole("option", { name: "USB Condenser" })).toBeInTheDocument();
      expect(screen.getByRole("option", { name: "Headset Mic" })).toBeInTheDocument();
      // Names were already known, so opening didn't ask a second time.
      expect(getUserMedia).toHaveBeenCalledTimes(1);
    });

    it("hides Chrome's virtual 'Default' and 'Communications' copies of a real microphone", async () => {
      const user = userEvent.setup();
      installFakeMicrophone({
        devices: [
          { deviceId: "default", label: "Default - Headset Mic" },
          { deviceId: "communications", label: "Communications - Headset Mic" },
          { deviceId: "headset", label: "Headset Mic" },
        ],
      });
      render(<AudioRecorder onRecordingComplete={jest.fn()} />);

      await user.click(screen.getByRole("button", { name: /record from microphone/i }));
      await user.click(screen.getByRole("button", { name: /stop/i }));
      await waitFor(async () => {
        await openMics(user);
        expect(screen.getByRole("option", { name: "Headset Mic" })).toBeInTheDocument();
      });

      // "System default" is already the first choice, so these would be duplicates.
      expect(screen.getAllByRole("option").map((option) => option.textContent)).toEqual([
        "System default",
        "Headset Mic",
      ]);
    });

    it("keeps the list when a device change arrives while the browser hides names", async () => {
      const user = userEvent.setup();
      const { hideLabels, fireDeviceChange } = installFakeMicrophone({ devices });
      render(<AudioRecorder onRecordingComplete={jest.fn()} />);

      await user.click(screen.getByRole("button", { name: /record from microphone/i }));
      await user.click(screen.getByRole("button", { name: /stop/i }));
      await waitFor(() => expect(micPicker()).not.toBeDisabled());
      await chooseMic(user, "USB Condenser");

      // A one-time permission lapsed, then an audio interface was switched on.
      hideLabels();
      await act(async () => fireDeviceChange());

      expect(micPicker()).toHaveTextContent("USB Condenser");
      await openMics(user);
      expect(screen.getAllByRole("option").map((option) => option.textContent)).toEqual([
        "System default",
        "Headset Mic",
        "USB Condenser",
      ]);
    });

    it("asks for microphone access when the list is opened, so names show without recording first", async () => {
      const user = userEvent.setup();
      const { getUserMedia } = installFakeMicrophone({ devices });
      render(<AudioRecorder onRecordingComplete={jest.fn()} />);

      await openMics(user);

      expect(await screen.findByRole("option", { name: "USB Condenser" })).toBeInTheDocument();
      expect(screen.getByRole("option", { name: "Headset Mic" })).toBeInTheDocument();
      expect(getUserMedia).toHaveBeenCalledTimes(1);
      // Only a permission check: nothing is being recorded.
      expect(screen.getByRole("button", { name: /record from microphone/i })).toBeEnabled();
    });

    it("asks only once, even if access was refused", async () => {
      const user = userEvent.setup();
      const { getUserMedia } = installFakeMicrophone({ devices });
      const refused = new Error("Permission denied");
      refused.name = "NotAllowedError";
      getUserMedia.mockRejectedValueOnce(refused);
      render(<AudioRecorder onRecordingComplete={jest.fn()} />);

      await openMics(user);
      await user.keyboard("{Escape}");
      await openMics(user);

      expect(getUserMedia).toHaveBeenCalledTimes(1);
      expect(screen.getAllByRole("option").map((option) => option.textContent)).toEqual([
        "System default",
      ]);
    });

    it("records from the chosen microphone", async () => {
      const user = userEvent.setup();
      const { getUserMedia } = installFakeMicrophone({ devices });
      render(<AudioRecorder onRecordingComplete={jest.fn()} />);

      // First recording just grants permission so the names appear.
      await user.click(screen.getByRole("button", { name: /record from microphone/i }));
      await user.click(screen.getByRole("button", { name: /stop/i }));
      await waitFor(() => expect(micPicker()).not.toBeDisabled());
      await chooseMic(user, "USB Condenser");
      await user.click(screen.getByRole("button", { name: /record again/i }));
      await user.click(screen.getByRole("button", { name: /record from microphone/i }));

      const audio = getUserMedia.mock.lastCall?.[0]?.audio as MediaTrackConstraints;
      expect(audio.deviceId).toEqual({ exact: "usb" });
    });

    it("uses the system default microphone when none is chosen", async () => {
      const user = userEvent.setup();
      const { getUserMedia } = installFakeMicrophone({ devices });
      render(<AudioRecorder onRecordingComplete={jest.fn()} />);

      await user.click(screen.getByRole("button", { name: /record from microphone/i }));

      const audio = getUserMedia.mock.lastCall?.[0]?.audio as MediaTrackConstraints;
      expect(audio.deviceId).toBeUndefined();
    });

    it("turns off voice processing by default, because it distorts pitch", async () => {
      const user = userEvent.setup();
      const { getUserMedia } = installFakeMicrophone({ devices });
      render(<AudioRecorder onRecordingComplete={jest.fn()} />);

      await user.click(screen.getByRole("button", { name: /record from microphone/i }));

      expect(getUserMedia.mock.lastCall?.[0]?.audio).toMatchObject({
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      });
    });

    it("leaves the browser's voice processing alone when the option is unticked", async () => {
      const user = userEvent.setup();
      const { getUserMedia } = installFakeMicrophone({ devices });
      render(<AudioRecorder onRecordingComplete={jest.fn()} />);

      await user.click(screen.getByRole("checkbox", { name: /raw audio/i }));
      await user.click(screen.getByRole("button", { name: /record from microphone/i }));

      const audio = getUserMedia.mock.lastCall?.[0]?.audio as MediaTrackConstraints;
      expect(audio.echoCancellation).toBeUndefined();
      expect(audio.noiseSuppression).toBeUndefined();
      expect(audio.autoGainControl).toBeUndefined();
    });

    it("locks the microphone choice while recording", async () => {
      const user = userEvent.setup();
      installFakeMicrophone({ devices });
      render(<AudioRecorder onRecordingComplete={jest.fn()} />);

      await user.click(screen.getByRole("button", { name: /record from microphone/i }));

      await waitFor(() => expect(micPicker()).toBeDisabled());
      expect(screen.getByRole("checkbox", { name: /raw audio/i })).toBeDisabled();
    });

    it("says the microphone is gone and falls back to default when it was unplugged", async () => {
      const user = userEvent.setup();
      const { getUserMedia } = installFakeMicrophone({ devices });
      render(<AudioRecorder onRecordingComplete={jest.fn()} />);

      await user.click(screen.getByRole("button", { name: /record from microphone/i }));
      await user.click(screen.getByRole("button", { name: /stop/i }));
      await waitFor(() => expect(micPicker()).not.toBeDisabled());
      await chooseMic(user, "USB Condenser");
      await user.click(screen.getByRole("button", { name: /record again/i }));

      const unplugged = new Error("Requested device not found");
      unplugged.name = "OverconstrainedError";
      getUserMedia.mockRejectedValueOnce(unplugged);
      await user.click(screen.getByRole("button", { name: /record from microphone/i }));

      expect(await screen.findByText(/that microphone isn.t available/i)).toBeInTheDocument();
      expect(micPicker()).toHaveTextContent("System default");
    });
  });

  describe("two-channel microphones", () => {
    afterEach(() => {
      (globalThis as unknown as { AudioContext?: unknown }).AudioContext = undefined;
    });

    it("records one channel, so an interface with one used input isn't one-sided", async () => {
      const user = userEvent.setup();
      installFakeAudioContext();
      installFakeMicrophone({ stream: stereoStream(2) });
      render(<AudioRecorder onRecordingComplete={jest.fn()} />);

      await user.click(screen.getByRole("button", { name: /record from microphone/i }));

      expect(FakeMediaRecorder.lastStream).toBe(FakeAudioContext.last?.destination.stream);
    });

    it("closes the mixing audio context when the recording stops", async () => {
      const user = userEvent.setup();
      installFakeAudioContext();
      installFakeMicrophone({ stream: stereoStream(2) });
      render(<AudioRecorder onRecordingComplete={jest.fn()} />);

      await user.click(screen.getByRole("button", { name: /record from microphone/i }));
      await user.click(screen.getByRole("button", { name: /stop/i }));

      expect(FakeAudioContext.last?.closed).toBe(true);
    });

    it("records a one-channel microphone as it is", async () => {
      const user = userEvent.setup();
      installFakeAudioContext();
      const mono = stereoStream(1);
      installFakeMicrophone({ stream: mono });
      render(<AudioRecorder onRecordingComplete={jest.fn()} />);

      await user.click(screen.getByRole("button", { name: /record from microphone/i }));

      expect(FakeMediaRecorder.lastStream).toBe(mono);
    });
  });
});
