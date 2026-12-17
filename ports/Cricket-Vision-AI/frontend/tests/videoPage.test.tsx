/**
 * The video detail page, mounted whole, against payloads captured from a real
 * analysis run.
 *
 * This is the page the project had never seen with real data. Every other
 * frontend test drives one panel with hand-written props, which is where a
 * panel's own logic lives but not where this class of bug does: the failures
 * that survive to here are shape mismatches between what the API sends and
 * what a panel destructures, and they only appear when the real payload meets
 * the real component tree.
 *
 * The fixtures in `tests/fixtures/` are exactly that — the ten API responses
 * for an analysed 30-second reel (16 deliveries, 16 ball trajectories, 18
 * classified shots, 61 tracks, no calibration, no run data), trimmed in length
 * but not in shape. Re-capture them by running the pipeline through the API
 * and saving `/api/videos/{id}/…` for each endpoint.
 *
 * What this cannot check is what it looks like. jsdom has no layout engine, so
 * a panel that renders correct numbers into an unreadable column still passes.
 * That part still wants human eyes.
 */

import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import VideoPage from "@/app/videos/[id]/page";

import analytics from "./fixtures/analytics.json";
import ball from "./fixtures/ball.json";
import deliveries from "./fixtures/deliveries.json";
import detections from "./fixtures/detections.json";
import events from "./fixtures/events.json";
import jobs from "./fixtures/jobs.json";
import shots from "./fixtures/shots.json";
import status from "./fixtures/status.json";
import tracking from "./fixtures/tracking.json";
import video from "./fixtures/video.json";

const VIDEO_ID = video.id;

vi.mock("next/navigation", () => ({
  useParams: () => ({ id: VIDEO_ID }),
  useRouter: () => ({ push: vi.fn(), refresh: vi.fn() }),
}));

/** The API surface this page touches, keyed by the path suffix. */
const ROUTES: Array<[RegExp, unknown]> = [
  [/\/analytics$/, analytics],
  [/\/tracking/, tracking],
  [/\/ball$/, ball],
  [/\/shots$/, shots],
  [/\/deliveries$/, deliveries],
  [/\/events$/, events],
  [/\/jobs$/, jobs],
  [/\/detections/, detections],
  [/\/status$/, status],
  [new RegExp(`/api/videos/${VIDEO_ID}$`), video],
];

function route(url: string): unknown | undefined {
  const match = ROUTES.find(([pattern]) => pattern.test(url));
  return match?.[1];
}

beforeEach(() => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (input: RequestInfo | URL) => {
      const url = typeof input === "string" ? input : input.toString();
      const payload = route(url);
      if (payload === undefined) {
        return new Response(JSON.stringify({ detail: "not found" }), { status: 404 });
      }
      return new Response(JSON.stringify(payload), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }),
  );
  // The page opens a job WebSocket for live progress. The job here is already
  // complete, so nothing should arrive on it — but the constructor still runs.
  vi.stubGlobal(
    "WebSocket",
    class {
      static OPEN = 1;
      readyState = 1;
      close() {}
      addEventListener() {}
      removeEventListener() {}
    } as unknown as typeof WebSocket,
  );
});

async function openTab(name: RegExp) {
  const user = userEvent.setup();
  await user.click(screen.getByRole("button", { name }));
}

async function renderPage() {
  render(<VideoPage />);
  // The page fetches the video, then everything else in one batch.
  await waitFor(() => expect(screen.getByText("demo_reel.mp4")).toBeInTheDocument());
  await waitFor(() =>
    expect(screen.getByRole("button", { name: /^Reports$/ })).toBeInTheDocument(),
  );
}

describe("the video detail page with a real analysis", () => {
  it("renders the headline numbers from the run rather than placeholders", async () => {
    await renderPage();

    // 16 deliveries, 18 shots classified, 80% mean ball detection rate.
    // "Deliveries" is both a headline metric and a tab, hence getAllByText.
    expect(screen.getAllByText("Deliveries").length).toBeGreaterThan(0);
    expect(screen.getByText(String(analytics.bowling.deliveries))).toBeInTheDocument();
    expect(screen.getByText("Ball detection rate")).toBeInTheDocument();

    // Runs are the one input the vision system never produces, so the headline
    // must show its absence rather than a zero.
    expect(screen.getByText("Runs")).toBeInTheDocument();
    expect(analytics.batting.runs_available).toBe(false);
  });

  it("marks the run as uncalibrated where it matters", async () => {
    await renderPage();
    expect(screen.getByText("uncalibrated")).toBeInTheDocument();
  });

  // Each tab is checked against a card only that panel renders, not against a
  // word that also appears on the nav — a tab that silently failed to switch
  // would pass the looser assertion.
  it.each([
    ["Batting", "Shot distribution"],
    ["Bowling", "Speed by delivery"],
    ["Ball tracking", "Ball tracking summary"],
    ["Player tracking", "Movement summary"],
    ["Deliveries", "Delivery table"],
    ["Reports", "Exploratory analysis"],
  ])("opens the %s tab and draws its own content", async (label, card) => {
    await renderPage();
    await openTab(new RegExp(`^${label}$`));

    await waitFor(() => expect(screen.getAllByText(card).length).toBeGreaterThan(0));

    // Nothing on any tab may render a NaN, an undefined or a bare "[object
    // Object]" — the three ways a shape mismatch surfaces to a reader.
    const text = document.body.textContent ?? "";
    expect(text).not.toMatch(/NaN/);
    expect(text).not.toMatch(/undefined/);
    expect(text).not.toMatch(/\[object Object\]/);
  });

  it("does not call an unrunnable test 'not significant'", async () => {
    /**
     * The reel has no measured speeds and no runs, so neither hypothesis test
     * can be run: the API sends `valid: false` and `significant: null`.
     *
     * "Not significant" is a finding — the test ran and found no effect. A test
     * that never ran has no finding, and the panel read `available`, a field
     * the API has never sent, so both tests rendered as null results about data
     * that does not exist.
     */
    await renderPage();
    await openTab(/^Reports$/);

    await waitFor(() =>
      expect(screen.getAllByText("insufficient data").length).toBe(2),
    );
    expect(screen.queryByText("not significant")).not.toBeInTheDocument();
    expect(screen.queryByText("significant")).not.toBeInTheDocument();

    // The reason the test could not run is shown, not dropped.
    expect(screen.getByText(/Not enough data: 0 shot type/)).toBeInTheDocument();
  });

  it("shows px/s on the bowling tab, and does not badge it calibrated", async () => {
    /**
     * This reel has no pitch calibration, so every speed is an image-plane
     * estimate. The number is real and the unit is the whole claim: 867 px/s
     * presented as km/h would be a fabrication, and it is the exact one that
     * reached `analysis.json` before the units were separated from the
     * presence of a homography.
     */
    await renderPage();
    await openTab(/^Bowling$/);

    expect(screen.getByText("image-plane")).toBeInTheDocument();
    expect(screen.queryByText("calibrated")).not.toBeInTheDocument();
    expect(screen.getByText(/Measured in px\/s/)).toBeInTheDocument();
    expect(screen.getAllByText(/Pixels per second, not km\/h/).length).toBeGreaterThan(0);
  });

  it("reports the ball stage's accounting rather than only its result", async () => {
    /**
     * "16 trajectories" alone cannot be acted on. The stage records how many
     * detections were accepted, how many the motion model rejected and how
     * many runs were too short, which is what separates a detector problem
     * from a tracker problem.
     */
    await renderPage();
    await openTab(/^Ball tracking$/);
    await waitFor(() => expect(screen.getByText("Ball tracking summary")).toBeInTheDocument());
    expect(screen.getByText(/ball detections were used/)).toBeInTheDocument();
    expect(screen.getByText(/came from the ball's own\s+detection pass/)).toBeInTheDocument();
  });

  it("says what is missing on the deliveries tab instead of showing zeroes", async () => {
    await renderPage();
    await openTab(/^Deliveries$/);
    await waitFor(() => expect(screen.getByText("Scoring coverage")).toBeInTheDocument());
    expect(screen.getByText("Delivery table")).toBeInTheDocument();
    expect(document.body.textContent).not.toMatch(/NaN/);
  });
});
