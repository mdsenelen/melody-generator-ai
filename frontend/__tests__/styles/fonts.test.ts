import { readFileSync } from "fs";
import { join } from "path";

// The fonts ship with the app. Fetching them from Google broke two ways:
// `next/font/google` downloads them during `next build`, so a blip reaching
// Google failed the build (seen in CI), and globals.css @imported the same
// fonts again from fonts.googleapis.com at page load, so text showed in a
// fallback font first and visibly swapped when the second copy arrived.
const root = join(__dirname, "..", "..");
const read = (path: string) => readFileSync(join(root, path), "utf8");

describe("fonts", () => {
  it("are not fetched from Google at page load", () => {
    expect(read("styles/globals.css")).not.toMatch(/fonts\.(googleapis|gstatic)\.com/);
  });

  it("are not downloaded from Google during the build", () => {
    expect(read("app/layout.tsx")).not.toContain("next/font/google");
  });

  it("are loaded from files that ship with the app", () => {
    expect(read("app/layout.tsx")).toContain("next/font/local");
  });
});
