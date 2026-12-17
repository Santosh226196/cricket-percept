/**
 * Panel behaviour under the conditions this deployment actually ships in:
 * no trained shot model, no camera calibration, and no run data.
 *
 * The interesting cases are all absences. A panel with nothing to show must
 * name the reason — an empty chart with no explanation reads as a bug, and a
 * run-dependent metric that renders as zero reads as a score.
 */

import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { BallTrackingPanel } from "@/components/panels/BallTracking";
import { BattingPanel } from "@/components/panels/Batting";
import { BowlingPanel } from "@/components/panels/Bowling";
import { PlayerTrackingPanel } from "@/components/panels/PlayerTracking";
import type {
  BallAnalysis,
  BallStage,
  BattingSummary,
  BowlingSummary,
  Video,
} from "@/lib/types";

const video: Video = {
  id: "v1",
  filename: "net.mp4",
  original_name: "net.mp4",
  size_bytes: 1024,
  duration: 12,
  fps: 25,
  width: 1920,
  height: 1080,
  frame_count: 300,
  codec: "h264",
  status: "analysed",
  uploaded_at: new Date().toISOString(),
  notes: "",
};

function battingSummary(overrides: Partial<BattingSummary> = {}): BattingSummary {
  return {
    track_id: 1,
    label: "Batsman #1",
    balls_faced: 6,
    shots_classified: 4,
    shot_distribution: { "Cover Drive": 50, Pull: 50 },
    shot_stats: [],
    attacking_shot_pct: 75,
    defensive_shot_pct: 25,
    mean_shot_confidence: 0.72,
    runs: null,
    strike_rate: null,
    fours: null,
    sixes: null,
    runs_coverage_pct: 0,
    runs_available: false,
    note: null,
    ...overrides,
  };
}

function trajectory(overrides: Partial<BallAnalysis> = {}): BallAnalysis {
  return {
    trajectory_id: 0,
    start_frame: 10,
    end_frame: 40,
    n_points: 20,
    detection_rate: 0.5,
    points: [
      { frame: 10, timestamp: 0.4, x: 900, y: 300, confidence: 0.8, interpolated: false, radius: 4 },
      { frame: 11, timestamp: 0.44, x: 910, y: 320, confidence: 0.4, interpolated: true, radius: 4 },
    ],
    bounces: [{ frame: 25, x: 950, y: 700 }],
    speed: {
      release_speed: { value: 940, unit: "px/s", calibrated: false, confidence: 0.5, note: "" },
      mean_speed: { value: 800, unit: "px/s", calibrated: false, confidence: 0.5, note: "" },
      max_speed: { value: 1100, unit: "px/s", calibrated: false, confidence: 0.5, note: "" },
      calibrated: false,
    },
    ...overrides,
  };
}

describe("BattingPanel without run data", () => {
  it("shows a dash for strike rate and says where runs come from", () => {
    render(
      <BattingPanel batting={battingSummary()} timeline={[]} technique={{}} />,
    );
    expect(screen.getByText("Strike rate")).toBeInTheDocument();
    // The reason has to name the action that would produce the number.
    expect(screen.getAllByText(/Deliveries tab/i).length).toBeGreaterThan(0);
  });

  it("never claims runs were inferred from the video", () => {
    render(<BattingPanel batting={battingSummary()} timeline={[]} technique={{}} />);
    expect(screen.getAllByText(/never infers runs from video/i).length).toBeGreaterThan(0);
  });

  it("still reports the metrics that do not depend on runs", () => {
    render(<BattingPanel batting={battingSummary()} timeline={[]} technique={{}} />);
    expect(screen.getByText("Balls faced")).toBeInTheDocument();
    expect(screen.getByText("6")).toBeInTheDocument();
    expect(screen.getByText("4")).toBeInTheDocument();
  });

  it("explains itself rather than rendering blank when there is no summary", () => {
    render(<BattingPanel batting={{}} timeline={[]} technique={{}} />);
    expect(screen.getByText("No batting analytics")).toBeInTheDocument();
  });
});

describe("BattingPanel with run data", () => {
  it("shows the strike rate once runs are supplied", () => {
    render(
      <BattingPanel
        batting={battingSummary({
          runs: 5,
          strike_rate: 166.7,
          fours: 1,
          sixes: 0,
          runs_coverage_pct: 100,
          runs_available: true,
        })}
        timeline={[]}
        technique={{}}
      />,
    );
    expect(screen.getByText("166.7")).toBeInTheDocument();
    expect(screen.queryByText(/Deliveries tab/i)).not.toBeInTheDocument();
  });

  it("flags a strike rate computed from part of the innings", () => {
    render(
      <BattingPanel
        batting={battingSummary({
          runs: 4,
          strike_rate: 200,
          fours: 1,
          sixes: 0,
          runs_coverage_pct: 33.3,
          runs_available: true,
        })}
        timeline={[]}
        technique={{}}
      />,
    );
    // A strike rate from a third of the deliveries is real but partial, and
    // presenting it unqualified overstates it.
    expect(screen.getByText(/From 33% of deliveries/i)).toBeInTheDocument();
  });
});

describe("BallTrackingPanel", () => {
  it("gives the detection rate equal billing with the path", () => {
    render(<BallTrackingPanel trajectories={[trajectory()]} video={video} />);
    // 50% observed: a half-reconstructed path looks as smooth as a real one, so
    // the number has to be on screen.
    expect(screen.getByText("Mean detection rate")).toBeInTheDocument();
    expect(screen.getAllByText("50%").length).toBeGreaterThan(0);
  });

  it("keeps uncalibrated speeds in px/s and says why", () => {
    render(<BallTrackingPanel trajectories={[trajectory()]} video={video} />);
    // The values keep their pixel unit...
    expect(screen.getAllByText(/\d px\/s/).length).toBeGreaterThan(0);
    expect(screen.queryByText(/\d+(\.\d+)? km\/h/)).not.toBeInTheDocument();
    // ...and the caveat explains that a pixel speed is not a physical one, so
    // the reader cannot mistake the scale for a real measurement.
    expect(screen.getByText(/not km\/h/i)).toBeInTheDocument();
  });

  it("explains why there is no trajectory rather than showing an empty chart", () => {
    render(<BallTrackingPanel trajectories={[]} video={video} />);
    expect(screen.getByText("No ball trajectories")).toBeInTheDocument();
    expect(screen.getByText(/train a custom detector/i)).toBeInTheDocument();
  });

  it("accounts for the detections when no path could be built", () => {
    // The case that looks like a bug: detections existed, but arrived too
    // scattered to be one flight. The panel has to say so, because the fix
    // (a better detector) is not the one "no trajectories" suggests.
    const stage: BallStage = {
      enabled: true,
      raw_ball_detections: 78,
      n_trajectories: 0,
      detections_accepted: 61,
      detections_rejected_by_gate: 17,
      runs_formed: 22,
      runs_too_short: 22,
    };
    render(<BallTrackingPanel trajectories={[]} video={video} stage={stage} />);
    expect(screen.getByText("78")).toBeInTheDocument();
    expect(screen.getByText("Rejected as too far from the prediction")).toBeInTheDocument();
    expect(screen.getByText(/detection-rate problem, not a tracking one/i)).toBeInTheDocument();
  });

  it("says plainly when the detector found no ball at all", () => {
    render(
      <BallTrackingPanel
        trajectories={[]}
        video={video}
        stage={{ enabled: true, raw_ball_detections: 0 }}
      />,
    );
    expect(screen.getByText(/no ball\s+detections at all/i)).toBeInTheDocument();
  });

  it("blames the detections when most were rejected as inconsistent", () => {
    render(
      <BallTrackingPanel
        trajectories={[]}
        video={video}
        stage={{
          enabled: true,
          raw_ball_detections: 90,
          detections_accepted: 10,
          detections_rejected_by_gate: 80,
          runs_formed: 6,
          runs_too_short: 6,
        }}
      />,
    );
    expect(screen.getByText(/false positives on other bright objects/i)).toBeInTheDocument();
  });

  it("shows no diagnosis table when the stage did not run", () => {
    render(<BallTrackingPanel trajectories={[]} video={video} stage={null} />);
    expect(screen.getByText("No ball trajectories")).toBeInTheDocument();
    expect(screen.queryByText("Ball detections")).not.toBeInTheDocument();
  });

  it("tells the reader which dots were reconstructed", () => {
    render(<BallTrackingPanel trajectories={[trajectory()]} video={video} />);
    expect(screen.getByText(/hollow dots were reconstructed/i)).toBeInTheDocument();
  });
});

describe("PlayerTrackingPanel on edited footage", () => {
  const someTracks = [1, 2, 3].map((id) => ({
    track_id: id,
    class_name: "fielder",
    role: "fielder",
    role_confidence: 0.5,
    first_frame: id * 50,
    last_frame: id * 50 + 40,
    n_points: 40,
    distance: 1200,
    distance_unit: "px",
    mean_speed: 500,
    max_speed: 900,
    calibrated: false,
    path: [[100, 200], [140, 240]] as [number, number][],
  }));

  const summary = {
    n_players: null,
    n_tracks: 92,
    n_shots: 15,
    edited: true,
    calibrated: false,
    unit: "px",
    total_distance: 234378,
    mean_distance: 2548,
    max_distance: 6385,
    mean_speed: 1425,
    most_active: "Fielder #114",
    note: "This video contains 15 scenes. Tracks do not cross a cut...",
  };

  it("does not claim a player count it cannot know", () => {
    render(
      <PlayerTrackingPanel
        tracks={someTracks}
        movement={[]}
        summary={summary}
        heatmap={{}}
        fielding={[]}
        video={video}
      />,
    );
    // 92 tracks across 15 scenes is not 92 people.
    expect(screen.getByText("Tracks")).toBeInTheDocument();
    expect(screen.queryByText("Players tracked")).not.toBeInTheDocument();
    expect(screen.getByText(/not a count of people/i)).toBeInTheDocument();
  });

  it("warns that the field map merges unrelated scenes", () => {
    render(
      <PlayerTrackingPanel
        tracks={someTracks}
        movement={[]}
        summary={summary}
        heatmap={{}}
        fielding={[]}
        video={video}
      />,
    );
    // A field setting belongs to one delivery from one camera; fifteen scenes
    // overlaid is not a field.
    expect(screen.getByText(/not as a field/i)).toBeInTheDocument();
    expect(screen.getByText(/one continuous camera/i)).toBeInTheDocument();
  });

  it("adds no such warning to single-scene footage", () => {
    render(
      <PlayerTrackingPanel
        tracks={someTracks}
        movement={[]}
        summary={{ ...summary, n_players: 6, n_tracks: 6, n_shots: 1, edited: false }}
        heatmap={{}}
        fielding={[]}
        video={video}
      />,
    );
    expect(screen.queryByText(/not as a field/i)).not.toBeInTheDocument();
  });

  it("still says players for a single continuous scene", () => {
    render(
      <PlayerTrackingPanel
        tracks={someTracks}
        movement={[]}
        summary={{ ...summary, n_players: 6, n_tracks: 6, n_shots: 1, edited: false }}
        heatmap={{}}
        fielding={[]}
        video={video}
      />,
    );
    expect(screen.getByText("Players tracked")).toBeInTheDocument();
  });
});


function bowlingSummary(overrides: Partial<BowlingSummary> = {}): BowlingSummary {
  return {
    track_id: 2,
    label: "Bowler #2",
    deliveries: 3,
    calibrated: true,
    speed_calibrated: true,
    speeds_rejected: 0,
    mean_speed: { value: 128.4, unit: "km/h", calibrated: true, confidence: 0.7, note: "" },
    max_speed: { value: 134.1, unit: "km/h", calibrated: true, confidence: 0.6, note: "" },
    speed_samples: [124.2, 128.0, 133.1],
    length_distribution: { "Good length": 2, Short: 1 },
    line_distribution: { "Off stump": 3 },
    pitch_map: [],
    dot_balls: null,
    boundaries_conceded: null,
    runs_conceded: null,
    economy: null,
    note: null,
    ...overrides,
  };
}

describe("BowlingPanel when the calibration is present but its speeds were refused", () => {
  /**
   * The homography still maps the ground, so line and length stay calibrated —
   * but a ball in the air projects as though it were rolling down the pitch,
   * and past a point that stops being a measurement. The backend then falls
   * back to px/s. The panel must follow the *speed estimate's* own flag: a
   * "calibrated" badge over a pixel number is the exact claim the whole
   * honesty layer exists to prevent.
   */
  const refused = bowlingSummary({
    speed_calibrated: false,
    speeds_rejected: 3,
    mean_speed: {
      value: 2735.8,
      unit: "px/s",
      calibrated: false,
      confidence: 0.5,
      note: "Image-plane velocity: pixels per second, not km/h.",
    },
    max_speed: {
      value: 2735.8,
      unit: "px/s",
      calibrated: false,
      confidence: 0.45,
      note: "Image-plane velocity: pixels per second, not km/h.",
    },
    speed_samples: [2735.8],
    note: "Line and length are calibrated. Speed is not: every one of the 3 trajectory(s) projected onto the ground plane at a speed above what a cricket ball reaches.",
  });

  it("badges the speeds as image-plane, not calibrated", () => {
    render(<BowlingPanel bowling={refused} />);
    expect(screen.getByText("image-plane")).toBeInTheDocument();
    expect(screen.queryByText("calibrated")).not.toBeInTheDocument();
  });

  it("labels the chart in px/s rather than km/h", () => {
    render(<BowlingPanel bowling={refused} />);
    expect(screen.getByText("Measured in px/s")).toBeInTheDocument();
  });

  it("still badges an ordinary calibrated run as calibrated", () => {
    render(<BowlingPanel bowling={bowlingSummary()} />);
    expect(screen.getByText("calibrated")).toBeInTheDocument();
    expect(screen.getByText("Measured in km/h")).toBeInTheDocument();
  });
});
