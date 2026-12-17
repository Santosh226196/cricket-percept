/**
 * The primitives that carry the honesty guarantees.
 *
 * `Metric` and `EstimateValue` are the two components through which almost
 * every number in the dashboard passes. If they can be made to show a bare
 * zero for an unknown value, or a pixel measurement without its unit, the
 * caveat text everywhere else is decoration.
 */

import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { Badge, Caveat, EmptyState, EstimateValue, ErrorState, Metric } from "@/components/ui";
import { UNKNOWN } from "@/lib/format";

describe("Metric", () => {
  it("shows the value when there is one", () => {
    render(<Metric label="Balls faced" value={24} />);
    expect(screen.getByText("24")).toBeInTheDocument();
  });

  it("shows a dash and the reason when the value is unavailable", () => {
    render(
      <Metric
        label="Strike rate"
        value={0}
        unavailable="Needs ball-by-ball run data."
      />,
    );
    expect(screen.getByText(UNKNOWN)).toBeInTheDocument();
    expect(screen.getByText("Needs ball-by-ball run data.")).toBeInTheDocument();
  });

  it("never renders the value it was handed while unavailable", () => {
    // The bug this guards: a run-dependent metric defaulting to 0 upstream and
    // being rendered as a real score of zero.
    render(<Metric label="Strike rate" value={0} unavailable="No runs supplied." />);
    expect(screen.queryByText("0")).not.toBeInTheDocument();
  });

  it("shows a hint when the value is present", () => {
    render(<Metric label="Strike rate" value={166.7} hint="From 50% of deliveries" />);
    expect(screen.getByText("166.7")).toBeInTheDocument();
    expect(screen.getByText("From 50% of deliveries")).toBeInTheDocument();
  });
});

describe("EstimateValue", () => {
  it("marks an uncalibrated speed as an estimate and keeps px/s", () => {
    render(
      <EstimateValue
        estimate={{ value: 940, unit: "px/s", calibrated: false, confidence: 0.5, note: "No calibration" }}
      />,
    );
    expect(screen.getByText("940 px/s")).toBeInTheDocument();
    expect(screen.getByText("estimate")).toBeInTheDocument();
  });

  it("does not badge a calibrated measurement", () => {
    render(<EstimateValue estimate={{ value: 132.4, unit: "km/h", calibrated: true, confidence: 0.9, note: "" }} />);
    expect(screen.getByText("132.4 km/h")).toBeInTheDocument();
    expect(screen.queryByText("estimate")).not.toBeInTheDocument();
  });

  it("never presents an uncalibrated number in physical units", () => {
    render(<EstimateValue estimate={{ value: 940, unit: "px/s", calibrated: false, confidence: 0.5, note: "" }} />);
    expect(screen.queryByText(/km\/h/)).not.toBeInTheDocument();
  });

  it("is a dash with no estimate at all", () => {
    render(<EstimateValue estimate={null} />);
    expect(screen.getByText(UNKNOWN)).toBeInTheDocument();
  });
});

describe("EmptyState", () => {
  it("always explains why it is empty", () => {
    render(
      <EmptyState
        title="No shot classification"
        reason="No trained model, so this stage was skipped."
      />,
    );
    expect(screen.getByText("No shot classification")).toBeInTheDocument();
    expect(
      screen.getByText("No trained model, so this stage was skipped."),
    ).toBeInTheDocument();
  });
});

describe("Caveat, Badge and ErrorState", () => {
  it("renders a caveat", () => {
    render(<Caveat tone="warn">Interpolated points are flagged.</Caveat>);
    expect(screen.getByText("Interpolated points are flagged.")).toBeInTheDocument();
  });

  it("puts the badge's explanation in its title attribute", () => {
    render(
      <Badge tone="estimate" title="Uncalibrated camera">
        estimate
      </Badge>,
    );
    expect(screen.getByText("estimate")).toHaveAttribute("title", "Uncalibrated camera");
  });

  it("shows the actual error message rather than a generic one", () => {
    render(<ErrorState message="Failed to fetch /api/videos" />);
    expect(screen.getByText("Failed to fetch /api/videos")).toBeInTheDocument();
  });
});
