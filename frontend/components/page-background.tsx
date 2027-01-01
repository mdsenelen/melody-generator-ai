"use client";

import { useMediaQuery } from "../hooks/use-media-query";
import LiquidEther from "./liquid-ether";

// Tailwind's md breakpoint. Below it (phones) there is no background at all:
// on a phone it read as a smeared still frame rather than moving liquid, and
// leaving it out also spares the phone the WebGL work.
const WIDE_SCREEN = "(min-width: 768px)";

/**
 * Decorative WebGL background behind the whole page, header and footer
 * included: fixed to the viewport, so the simulation only covers one screen
 * and content scrolls over it. Hidden from screen readers, never takes clicks
 * (it listens on window for the cursor and click bursts), pauses off-screen
 * and in hidden tabs, and holds still under prefers-reduced-motion. Without
 * WebGL2 it stays empty and the page keeps its plain dark background. Kept
 * dim so the text keeps its contrast.
 */
export default function PageBackground() {
  const wide = useMediaQuery(WIDE_SCREEN);
  return (
    <div
      data-page-background
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 -z-10 opacity-60"
    >
      {wide ? (
        // Deep violets only: the fastest flow is brightened in the shader,
        // and a pale top colour turned it near-white behind the text.
        <LiquidEther
          colors={["#1c0b3a", "#3d1478", "#6e1fb8"]}
          intensity={0.8}
          mouseForce={20}
          cursorSize={100}
          persistence={0.75}
          autoDemo
          autoSpeed={0.5}
          autoIntensity={2.2}
          maxDevicePixelRatio={1.5}
        />
      ) : null}
    </div>
  );
}
