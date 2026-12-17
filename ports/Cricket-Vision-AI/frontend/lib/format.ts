/**
 * Display helpers.
 *
 * The rules encoded here are the product's editorial line, not cosmetics:
 *
 * - An `Estimate` is never rendered as a bare number. It carries its unit, and
 *   an uncalibrated one is visibly marked as an image-plane estimate.
 * - A value that is `null` because nobody supplied run data renders as "—"
 *   with an explanation, never as `0`. A zeroed strike rate is a fabricated
 *   scorecard.
 */

import type { Estimate } from "./types";

/** The dash used wherever a value is genuinely unknown. */
export const UNKNOWN = "—";

export function formatNumber(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return UNKNOWN;
  return value.toLocaleString(undefined, {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function formatInt(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return UNKNOWN;
  return Math.round(value).toLocaleString();
}

export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined || Number.isNaN(value)) return UNKNOWN;
  return `${formatNumber(value, digits)}%`;
}

/** `"132.4 km/h"` or `"940 px/s"` — the unit always travels with the value. */
export function formatEstimate(
  estimate: Estimate | null | undefined,
  digits?: number,
): string {
  if (!estimate || estimate.value === null || estimate.value === undefined) {
    return UNKNOWN;
  }
  // Pixel quantities are large and their decimals are meaningless; physical
  // ones are small enough that a decimal carries information.
  const precision = digits ?? (estimate.unit.startsWith("px") ? 0 : 1);
  return `${formatNumber(estimate.value, precision)} ${estimate.unit}`;
}

/** True when a value is a real physical measurement rather than a pixel proxy. */
export function isPhysical(estimate: Estimate | null | undefined): boolean {
  return Boolean(estimate?.calibrated);
}

export function formatDuration(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || Number.isNaN(seconds)) return UNKNOWN;
  const total = Math.max(0, Math.round(seconds));
  const minutes = Math.floor(total / 60);
  const remainder = total % 60;
  return `${minutes}:${String(remainder).padStart(2, "0")}`;
}

/** Precise clock for the video scrubber, where a second is too coarse. */
export function formatTimecode(seconds: number): string {
  const minutes = Math.floor(Math.max(0, seconds) / 60);
  const remainder = Math.max(0, seconds) % 60;
  return `${minutes}:${remainder.toFixed(1).padStart(4, "0")}`;
}

export function formatBytes(bytes: number): string {
  if (!bytes) return "0 B";
  const units = ["B", "KB", "MB", "GB"];
  const index = Math.min(units.length - 1, Math.floor(Math.log(bytes) / Math.log(1024)));
  return `${(bytes / 1024 ** index).toFixed(index === 0 ? 0 : 1)} ${units[index]}`;
}

export function formatDateTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    dateStyle: "medium",
    timeStyle: "short",
  });
}

export function formatRelative(iso: string): string {
  const then = new Date(iso).getTime();
  if (Number.isNaN(then)) return iso;
  const seconds = Math.round((Date.now() - then) / 1000);
  if (seconds < 60) return "just now";
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)}h ago`;
  return `${Math.floor(seconds / 86400)}d ago`;
}

/** `wicket_keeper` → `Wicket Keeper`. */
export function titleCase(value: string): string {
  return value
    .replace(/_/g, " ")
    .replace(/\b\w/g, (character) => character.toUpperCase());
}

export function formatRole(role: string, trackId?: number): string {
  const label = titleCase(role || "player");
  return trackId === undefined ? label : `${label} #${trackId}`;
}

const STAGE_LABELS: Record<string, string> = {
  pending: "Queued",
  starting: "Starting",
  probe: "Reading video",
  detect: "Detecting objects",
  detection: "Detecting objects",
  track: "Tracking",
  tracking: "Tracking",
  ball: "Reconstructing ball path",
  roles: "Identifying players",
  events: "Inferring events",
  pose: "Estimating pose",
  shots: "Classifying shots",
  render: "Pose, shots and rendering",
  analytics: "Computing analytics",
  artefacts: "Writing results",
  done: "Complete",
  failed: "Failed",
};

export function formatStage(stage: string): string {
  return STAGE_LABELS[stage] ?? titleCase(stage);
}

/** Colour token per detection class, matching `constants.CLASS_COLOURS`. */
export const CLASS_COLOURS: Record<string, string> = {
  ball: "#fbbf24",
  batsman: "#34d399",
  bowler: "#fb923c",
  fielder: "#cbd5e1",
  wicket: "#f87171",
  wicket_keeper: "#f0abfc",
  umpire: "#facc15",
};

export function colourFor(label: string): string {
  return CLASS_COLOURS[label] ?? "#94a3b8";
}

/** Categorical palette for charts, in a fixed order so colours stay stable. */
export const CHART_PALETTE = [
  "#38bdf8",
  "#34d399",
  "#fbbf24",
  "#f472b6",
  "#a78bfa",
  "#fb923c",
  "#4ade80",
  "#f87171",
  "#22d3ee",
  "#c084fc",
];
