import "@testing-library/jest-dom/vitest";

import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

// Recharts measures its container with ResizeObserver, which jsdom does not
// implement. Charts render at zero size under test; that is fine — these tests
// assert on the labels, captions and values around the chart, not on its SVG
// geometry, which is Recharts' own business to get right.
class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}

globalThis.ResizeObserver ??= ResizeObserverStub as unknown as typeof ResizeObserver;

// jsdom has no layout engine, so every element measures 0x0 and Recharts'
// ResponsiveContainer refuses to draw. Give it a size.
Object.defineProperty(HTMLElement.prototype, "offsetWidth", {
  configurable: true,
  value: 800,
});
Object.defineProperty(HTMLElement.prototype, "offsetHeight", {
  configurable: true,
  value: 400,
});
