/**
 * The formatting layer carries the product's editorial line, so these are not
 * cosmetic tests. Two rules matter more than the rest:
 *
 *  - a missing value renders as a dash, never as zero — a zeroed strike rate is
 *    a fabricated scorecard;
 *  - a unit always travels with its number, so a pixel measurement can never be
 *    mistaken for a physical one.
 */

import { describe, expect, it } from "vitest";

import type { Estimate } from "@/lib/types";
import {
  UNKNOWN,
  colourFor,
  formatBytes,
  formatDuration,
  formatEstimate,
  formatInt,
  formatNumber,
  formatPercent,
  formatRole,
  formatStage,
  formatTimecode,
  isPhysical,
  titleCase,
} from "@/lib/format";

describe("missing values", () => {
  it.each([null, undefined, NaN])("formatNumber(%s) is a dash, not a zero", (value) => {
    expect(formatNumber(value as number | null)).toBe(UNKNOWN);
  });

  it.each([null, undefined, NaN])("formatInt(%s) is a dash, not a zero", (value) => {
    expect(formatInt(value as number | null)).toBe(UNKNOWN);
  });

  it("formatPercent of nothing is a dash, not 0%", () => {
    expect(formatPercent(null)).toBe(UNKNOWN);
    expect(formatPercent(null)).not.toContain("0");
  });

  it("still renders a real zero as zero", () => {
    // The dash means "unknown". An actual zero — a dot ball, no fours — is a
    // measurement and must survive.
    expect(formatInt(0)).toBe("0");
    expect(formatNumber(0)).toBe("0.0");
    expect(formatPercent(0)).toBe("0.0%");
  });
});

/** An `Estimate` with the confidence and note fields the API always sends. */
function estimate(value: number, unit: string, calibrated: boolean): Estimate {
  return { value, unit, calibrated, confidence: 0.8, note: "" };
}

describe("estimates carry their unit", () => {
  it("keeps px/s on an uncalibrated speed", () => {
    const formatted = formatEstimate(estimate(940.4, "px/s", false));
    expect(formatted).toContain("px/s");
    expect(formatted).not.toContain("km/h");
  });

  it("rounds pixels but keeps a decimal on physical units", () => {
    // Decimals of a pixel quantity are noise; a tenth of a km/h is not.
    expect(formatEstimate(estimate(940.4, "px/s", false))).toBe("940 px/s");
    expect(formatEstimate(estimate(132.44, "km/h", true))).toBe("132.4 km/h");
  });

  it("is a dash when there is no estimate at all", () => {
    expect(formatEstimate(null)).toBe(UNKNOWN);
    expect(formatEstimate(undefined)).toBe(UNKNOWN);
    // The API omits a speed rather than sending a null value, but a panel that
    // reads one field off an absent object must still not print "NaN px/s".
    expect(formatEstimate({ ...estimate(0, "km/h", true), value: null as unknown as number }))
      .toBe(UNKNOWN);
  });

  it("only calls a calibrated estimate physical", () => {
    expect(isPhysical(estimate(1, "km/h", true))).toBe(true);
    expect(isPhysical(estimate(1, "px/s", false))).toBe(false);
    expect(isPhysical(null)).toBe(false);
  });
});

describe("labels", () => {
  it("turns ontology names into display names", () => {
    expect(titleCase("wicket_keeper")).toBe("Wicket Keeper");
  });

  it("numbers a role by its track", () => {
    expect(formatRole("batsman", 3)).toBe("Batsman #3");
    expect(formatRole("batsman")).toBe("Batsman");
  });

  it("falls back to a readable stage name for an unmapped stage", () => {
    expect(formatStage("detect")).toBe("Detecting objects");
    expect(formatStage("some_new_stage")).toBe("Some New Stage");
  });

  it("gives every ontology class a distinct colour", () => {
    const classes = [
      "ball",
      "batsman",
      "bowler",
      "fielder",
      "wicket",
      "wicket_keeper",
      "umpire",
    ];
    const colours = classes.map(colourFor);
    expect(new Set(colours).size).toBe(classes.length);
    // An unknown class gets a neutral colour rather than colliding with one of
    // the seven, which would mislabel it in the overlay legend.
    expect(colours).not.toContain(colourFor("something_else"));
  });
});

describe("time and size", () => {
  it("formats a duration as m:ss", () => {
    expect(formatDuration(95)).toBe("1:35");
    expect(formatDuration(0)).toBe("0:00");
    expect(formatDuration(null)).toBe(UNKNOWN);
  });

  it("keeps a tenth of a second in the scrubber timecode", () => {
    expect(formatTimecode(65.44)).toBe("1:05.4");
    expect(formatTimecode(5)).toBe("0:05.0");
  });

  it("formats byte sizes", () => {
    expect(formatBytes(0)).toBe("0 B");
    expect(formatBytes(900)).toBe("900 B");
    expect(formatBytes(1024 * 1024 * 3.5)).toBe("3.5 MB");
  });
});
