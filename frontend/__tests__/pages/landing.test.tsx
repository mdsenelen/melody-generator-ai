import { render, screen } from "@testing-library/react";

import LandingPage from "../../app/page";

// jsdom has no matchMedia. Answer min-width queries as a screen this wide would.
function mockScreenWidth(width: number): () => void {
  const original = window.matchMedia;
  window.matchMedia = ((query: string) => {
    const minWidth = /min-width:\s*(\d+)px/.exec(query);
    return {
      matches: minWidth ? width >= Number(minWidth[1]) : false,
      media: query,
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
    };
  }) as unknown as typeof window.matchMedia;
  return () => {
    window.matchMedia = original;
  };
}

describe("LandingPage", () => {
  it("renders the hero heading", () => {
    render(<LandingPage />);
    expect(
      screen.getByRole("heading", {
        name: /analyse an audio clip and turn it into new melody ideas/i,
      }),
    ).toBeInTheDocument();
  });

  it("does not render the removed AI music generation tag", () => {
    render(<LandingPage />);
    expect(screen.queryByText(/ai music generation/i)).not.toBeInTheDocument();
  });

  it("links its primary call to action to /analyse", () => {
    render(<LandingPage />);
    expect(screen.getByRole("link", { name: /start analysing audio/i })).toHaveAttribute(
      "href",
      "/analyse",
    );
  });

  it("links every pipeline step to an existing route", () => {
    render(<LandingPage />);
    const expectedRoutes = ["/analyse", "/choose-progression", "/generate-variants"];
    for (const route of expectedRoutes) {
      expect(screen.getAllByRole("link").some((link) => link.getAttribute("href") === route)).toBe(
        true,
      );
    }
  });

  it("puts a decorative liquid background behind the whole page that never takes clicks", () => {
    jest.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
    const restore = mockScreenWidth(1440);
    const { container } = render(<LandingPage />);
    const background = container.querySelector("[data-page-background]");
    expect(background).toBeInTheDocument();
    expect(background).toHaveAttribute("aria-hidden", "true");
    // Fixed to the viewport behind everything (header and footer included),
    // not confined to the hero section.
    expect(background).toHaveClass("pointer-events-none", "fixed", "inset-0", "-z-10");
    expect(background?.closest("section")).toBeNull();
    expect(background?.querySelector("canvas")).toBeInTheDocument();
    expect(container.querySelector("[data-hero-background]")).not.toBeInTheDocument();
    restore();
    jest.restoreAllMocks();
  });

  it("leaves the background out on phone-width screens", () => {
    const getContext = jest.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
    const restore = mockScreenWidth(412);
    const { container } = render(<LandingPage />);
    // No canvas at all, so a phone never starts WebGL for it either.
    expect(container.querySelector("[data-page-background] canvas")).not.toBeInTheDocument();
    expect(getContext).not.toHaveBeenCalled();
    restore();
    jest.restoreAllMocks();
  });

  it("uses the lighter grey for its small text, so it stays readable over the background", () => {
    const { container } = render(<LandingPage />);
    // The muted grey (#6b6560) measured 1.75:1 over the moving liquid on a
    // phone; the secondary grey (#a09a90) is 7:1 on the plain page.
    expect(container.querySelector(".text-muted-foreground")).toBeNull();
    expect(screen.getByText(/record with your microphone or upload an audio file/i)).toHaveClass(
      "text-secondary-foreground",
    );
    expect(screen.getByText(/how it works/i)).toHaveClass("text-secondary-foreground");
  });

  it("drops the Good to know notes and the Coming soon list", () => {
    render(<LandingPage />);
    expect(screen.queryByText(/good to know/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/cold-server latency/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/coming soon/i)).not.toBeInTheDocument();
    expect(screen.queryByText("Sharing & collaboration")).not.toBeInTheDocument();
  });
});
