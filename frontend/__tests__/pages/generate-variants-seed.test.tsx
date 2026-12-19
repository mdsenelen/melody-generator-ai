import { render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import GenerateVariantsPage from "../../app/generate-variants/page";
import { MAX_SEED } from "../../src/domain/seed";
import { variantsResponse } from "../../src/test/fixtures/variants";

// The generator samples at random; the same clip, settings and seed give the
// same melodies (measured against production, PR #56). These tests cover
// how the page chooses, sends, shows and reuses that seed.

jest.mock("../../components/upload-button", () => ({
  UploadButton: ({
    onUploadSuccess,
  }: {
    onUploadSuccess: (payload: {
      id: string;
      filename: string;
      file: File;
      pickedAt: number;
    }) => void;
  }) => (
    <button
      type="button"
      onClick={() =>
        onUploadSuccess({
          id: "0123456789abcdef0123456789abcdef",
          filename: "upload_0123456789abcdef0123456789abcdef.wav",
          file: new File([new Uint8Array(16)], "clip.wav", { type: "audio/wav" }),
          pickedAt: 0,
        })
      }
    >
      Fake upload
    </button>
  ),
}));

jest.mock("../../hooks/use-midi-player", () => ({
  useMidiPlayer: () => ({
    state: { status: "idle", durationSec: 3 },
    toggle: jest.fn(),
    stop: jest.fn(),
  }),
}));

function mockGenerateResponse() {
  global.fetch = jest.fn().mockImplementation(async () => ({
    ok: true,
    status: 200,
    headers: new Headers({ "content-type": "application/json" }),
    text: async () => JSON.stringify(variantsResponse()),
  })) as unknown as typeof fetch;
}

function sentSeeds(): (string | null)[] {
  return (global.fetch as jest.Mock).mock.calls.map(
    ([, init]) => (init.body as FormData).get("seed") as string | null,
  );
}

async function generate(user: ReturnType<typeof userEvent.setup>) {
  await user.click(screen.getByRole("button", { name: /generate variants/i }));
  await screen.findByRole("heading", { name: /rendered variants/i });
}

beforeEach(() => {
  mockGenerateResponse();
});

it("sends a fresh random seed with every generation and shows the one used", async () => {
  const user = userEvent.setup();
  render(<GenerateVariantsPage />);
  await user.click(screen.getByRole("button", { name: /fake upload/i }));

  await generate(user);
  await generate(user);

  const [first, second] = sentSeeds();
  for (const seed of [first, second]) {
    expect(seed).toMatch(/^\d+$/);
    expect(Number(seed)).toBeLessThanOrEqual(MAX_SEED);
  }
  expect(first).not.toBe(second);
  expect(screen.getByText(`Seed: ${second}`)).toBeInTheDocument();
});

it("sends the fixed seed the user typed", async () => {
  const user = userEvent.setup();
  render(<GenerateVariantsPage />);
  await user.click(screen.getByRole("button", { name: /fake upload/i }));

  const seedBox = screen.getByRole("spinbutton", { name: /seed/i });
  expect(seedBox).toBeDisabled();
  await user.click(screen.getByRole("checkbox", { name: /use a fixed seed/i }));
  expect(seedBox).toBeEnabled();
  await user.clear(seedBox);
  await user.type(seedBox, "42");

  await generate(user);
  await generate(user);

  expect(sentSeeds()).toEqual(["42", "42"]);
  expect(screen.getByText("Seed: 42")).toBeInTheDocument();
});

it("reuses the seed of a result so the next run repeats it", async () => {
  const user = userEvent.setup();
  render(<GenerateVariantsPage />);
  await user.click(screen.getByRole("button", { name: /fake upload/i }));

  await generate(user);
  const [used] = sentSeeds();
  const controlsUsed = screen.getByText(`Seed: ${used}`).closest("div") as HTMLElement;
  await user.click(within(controlsUsed).getByRole("button", { name: /reuse this seed/i }));

  expect(screen.getByRole("checkbox", { name: /use a fixed seed/i })).toBeChecked();
  expect(screen.getByRole("spinbutton", { name: /seed/i })).toHaveValue(Number(used));

  await generate(user);
  expect(sentSeeds()[1]).toBe(used);
});

it("refuses an invalid fixed seed without calling the server", async () => {
  const user = userEvent.setup();
  render(<GenerateVariantsPage />);
  await user.click(screen.getByRole("button", { name: /fake upload/i }));

  await user.click(screen.getByRole("checkbox", { name: /use a fixed seed/i }));
  const seedBox = screen.getByRole("spinbutton", { name: /seed/i });
  await user.clear(seedBox);
  await user.type(seedBox, "-3");
  await user.click(screen.getByRole("button", { name: /generate variants/i }));

  expect(await screen.findByText(/seed must be a whole number/i)).toBeInTheDocument();
  expect(global.fetch).not.toHaveBeenCalled();
});
