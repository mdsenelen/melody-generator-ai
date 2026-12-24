import { act, render } from "@testing-library/react";

import LiquidEther from "../../components/liquid-ether";

describe("LiquidEther", () => {
  let getContext: jest.SpyInstance;

  beforeEach(() => {
    // jsdom has no WebGL: getContext returns null, as on a browser or device
    // without WebGL2. Spy so jsdom doesn't log "not implemented" either.
    getContext = jest.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  });

  afterEach(() => getContext.mockRestore());

  it("renders a decorative canvas hidden from assistive technology", () => {
    const { container } = render(<LiquidEther />);
    const canvas = container.querySelector("canvas");
    expect(canvas).toBeInTheDocument();
    expect(canvas).toHaveAttribute("aria-hidden", "true");
  });

  it("asks for WebGL2 and stays quietly empty when it is unavailable", () => {
    expect(() => render(<LiquidEther />)).not.toThrow();
    expect(getContext).toHaveBeenCalledWith("webgl2", expect.any(Object));
  });

  it("unmounts cleanly when WebGL2 is unavailable", () => {
    const { unmount } = render(<LiquidEther />);
    expect(() => unmount()).not.toThrow();
  });
});

describe("LiquidEther with prefers-reduced-motion", () => {
  // A stand-in WebGL2 context: every call is a no-op except the few the
  // component reads back. It counts draws made with the splat program (the
  // first one linked), which is what pushes colour into the liquid: with none,
  // the simulation only moves an empty field and the canvas stays blank.
  const constants = { COMPILE_STATUS: 0x8b81, LINK_STATUS: 0x8b82, ACTIVE_UNIFORMS: 0x8b86 };
  let draws = 0;
  let advects = 0;
  let programs: object[] = [];
  let current: unknown = null;
  const fakeGl = new Proxy(
    {
      ...constants,
      getExtension: () => ({}),
      createShader: () => ({}),
      createProgram: () => {
        const program = {};
        programs.push(program);
        return program;
      },
      useProgram: (program: unknown) => {
        current = program;
      },
      createTexture: () => ({}),
      createFramebuffer: () => ({}),
      createVertexArray: () => ({}),
      getShaderParameter: () => true,
      getProgramParameter: (_program: unknown, name: number) =>
        name === constants.ACTIVE_UNIFORMS ? 0 : true,
      isContextLost: () => false,
      drawArrays: () => {
        if (current === programs[0]) draws += 1;
        // Linked in order: splat, smooth, divergence, pressure, project, advect, display.
        if (current === programs[5]) advects += 1;
      },
    } as Record<string | symbol, unknown>,
    {
      get: (target, key) => (key in target ? target[key] : () => undefined),
    },
  );

  const originals = {
    matchMedia: window.matchMedia,
    ResizeObserver: window.ResizeObserver,
    IntersectionObserver: window.IntersectionObserver,
    requestAnimationFrame: window.requestAnimationFrame,
  };
  let getContext: jest.SpyInstance;

  beforeEach(() => {
    draws = 0;
    advects = 0;
    programs = [];
    current = null;
    getContext = jest
      .spyOn(HTMLCanvasElement.prototype, "getContext")
      .mockReturnValue(fakeGl as unknown as RenderingContext);
    window.matchMedia = ((query: string) => ({
      matches: query.includes("reduce"),
      media: query,
      addEventListener: () => undefined,
      removeEventListener: () => undefined,
    })) as unknown as typeof window.matchMedia;
    class Inert {
      observe() {}
      disconnect() {}
    }
    window.ResizeObserver = Inert as unknown as typeof ResizeObserver;
    window.IntersectionObserver = Inert as unknown as typeof IntersectionObserver;
    // Run animation frames straight away, a bounded number of times, so a
    // loop that never stops would show up as a large count, not a hang.
    let frames = 0;
    window.requestAnimationFrame = (callback: FrameRequestCallback) => {
      frames += 1;
      if (frames < 500) callback(performance.now() + frames * 16);
      return frames;
    };
  });

  afterEach(() => {
    getContext.mockRestore();
    Object.assign(window, originals);
  });

  it("paints a still frame instead of leaving the background empty", () => {
    act(() => {
      render(<LiquidEther autoDemo />);
    });
    // Without a still frame nothing is ever splatted: the page shows nothing
    // at all on phones with "Remove animations" switched on.
    expect(draws).toBeGreaterThan(0);
  });

  it("does not keep animating", () => {
    act(() => {
      render(<LiquidEther autoDemo />);
    });
    const afterMount = draws;
    act(() => {
      window.requestAnimationFrame(() => undefined);
    });
    expect(draws).toBe(afterMount);
  });

  it("keeps the still frame instead of letting it fade out", () => {
    act(() => {
      render(<LiquidEther autoDemo />);
    });
    // Every simulation step ends in one advect pass, and each one lets the
    // liquid decay a little. Only the steps that make the still frame should
    // run: any more and the picture fades to black within seconds.
    expect(advects).toBe(60);
  });
});
