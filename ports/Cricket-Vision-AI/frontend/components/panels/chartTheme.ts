/**
 * Shared Recharts styling.
 *
 * Kept in one place so every chart in the dashboard reads as one system, and
 * so the palette matches `src/cricketvision/viz/charts.py` — a chart rendered
 * server-side into a PNG report and the same chart drawn live in the browser
 * should look like the same product.
 */

export const AXIS_COLOUR = "#94a3b8";
export const GRID_COLOUR = "#1e293b";
export const SURFACE = "#16233d";

export const axisProps = {
  stroke: GRID_COLOUR,
  tick: { fill: AXIS_COLOUR, fontSize: 11 },
  tickLine: false,
} as const;

export const gridProps = {
  stroke: GRID_COLOUR,
  strokeDasharray: "3 3",
} as const;

export const tooltipProps = {
  contentStyle: {
    background: SURFACE,
    border: "1px solid #1e293b",
    borderRadius: 8,
    fontSize: 12,
    color: "#e2e8f0",
  },
  labelStyle: { color: "#94a3b8", fontSize: 11 },
  cursor: { fill: "rgba(148, 163, 184, 0.08)" },
} as const;
