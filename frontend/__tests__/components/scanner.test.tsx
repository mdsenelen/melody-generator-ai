import { render } from "@testing-library/react";

import Scanner from "../../components/scanner";

describe("Scanner", () => {
  let getContext: jest.SpyInstance;

  beforeEach(() => {
    // jsdom has no WebGL: getContext returns null, as on a browser or device
    // without WebGL2. Spy so jsdom doesn't log "not implemented" either.
    getContext = jest.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  });

  afterEach(() => getContext.mockRestore());

  it("renders a decorative canvas hidden from assistive technology", () => {
    const { container } = render(<Scanner />);
    const canvas = container.querySelector("canvas");
    expect(canvas).toBeInTheDocument();
    expect(canvas).toHaveAttribute("aria-hidden", "true");
  });

  it("asks for WebGL2 and stays quietly empty when it is unavailable", () => {
    expect(() => render(<Scanner />)).not.toThrow();
    expect(getContext).toHaveBeenCalledWith("webgl2", expect.any(Object));
  });

  it("unmounts cleanly when WebGL2 is unavailable", () => {
    const { unmount } = render(<Scanner />);
    expect(() => unmount()).not.toThrow();
  });
});
