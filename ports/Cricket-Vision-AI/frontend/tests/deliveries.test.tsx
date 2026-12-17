/**
 * The Deliveries panel is where a human supplies the one input the vision
 * system never produces. Two things must hold, and neither is visible from
 * looking at the component:
 *
 *  - a rapid run of taps becomes one request, not one per tap, because each
 *    request re-aggregates the whole analytics payload server-side;
 *  - no tap is ever lost — not to a debounce that never fires, and not to a
 *    request that fails.
 */

import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";

import { DeliveriesPanel } from "@/components/panels/Deliveries";
import { api } from "@/lib/api";
import type { Delivery } from "@/lib/types";

function delivery(id: number, overrides: Partial<Delivery> = {}): Delivery {
  return {
    delivery_id: id,
    start_time: id * 2,
    end_time: id * 2 + 1.5,
    start_frame: id * 50,
    end_frame: id * 50 + 40,
    bowler_track_id: 2,
    batsman_track_id: 1,
    shot_type: null,
    shot_confidence: null,
    ball_speed_px_s: null,
    ball_speed_kmh: null,
    bounce_x: null,
    bounce_y: null,
    length: null,
    line: null,
    contact_frame: null,
    runs: null,
    outcome: null,
    ...overrides,
  };
}

const deliveries = [delivery(0), delivery(1), delivery(2)];

describe("scoring an over", () => {
  beforeEach(() => {
    vi.spyOn(api, "updateDeliveries").mockResolvedValue({
      updated: 3,
      not_found: [],
      deliveries: [],
    });
  });

  it("sends one request for a burst of taps, not one per tap", async () => {
    const user = userEvent.setup();
    render(
      <DeliveriesPanel videoId="v1" deliveries={deliveries} onChange={() => {}} />,
    );

    // Score three deliveries in quick succession.
    const fours = screen.getAllByTitle("4 runs");
    const dots = screen.getAllByTitle("Dot ball");
    await user.click(fours[0]);
    await user.click(dots[1]);
    await user.click(fours[2]);

    await waitFor(() => expect(api.updateDeliveries).toHaveBeenCalledTimes(1), {
      timeout: 3000,
    });
    const [, updates] = vi.mocked(api.updateDeliveries).mock.calls[0];
    expect(updates).toHaveLength(3);
    expect(updates).toEqual(
      expect.arrayContaining([
        { delivery_id: 0, runs: 4 },
        { delivery_id: 1, runs: 0 },
        { delivery_id: 2, runs: 4 },
      ]),
    );
  });

  it("shows the score immediately, before the request is sent", async () => {
    const user = userEvent.setup();
    render(
      <DeliveriesPanel videoId="v1" deliveries={deliveries} onChange={() => {}} />,
    );

    expect(screen.getByText("0 / 3")).toBeInTheDocument();
    await user.click(screen.getAllByTitle("4 runs")[0]);
    // The coverage metric updates from the local edit, not from a round trip.
    expect(screen.getByText("1 / 3")).toBeInTheDocument();
  });

  it("says there are unsaved changes while they are pending", async () => {
    const user = userEvent.setup();
    render(
      <DeliveriesPanel videoId="v1" deliveries={deliveries} onChange={() => {}} />,
    );
    await user.click(screen.getAllByTitle("4 runs")[0]);
    expect(screen.getByText(/unsaved change/i)).toBeInTheDocument();
  });

  it("keeps the last value when a delivery is rescored before the flush", async () => {
    const user = userEvent.setup();
    render(
      <DeliveriesPanel videoId="v1" deliveries={deliveries} onChange={() => {}} />,
    );

    await user.click(screen.getAllByTitle("6 runs")[0]);
    await user.click(screen.getAllByTitle("1 run")[0]);

    await waitFor(() => expect(api.updateDeliveries).toHaveBeenCalledTimes(1), {
      timeout: 3000,
    });
    const [, updates] = vi.mocked(api.updateDeliveries).mock.calls[0];
    // A correction must replace the mistake, not queue behind it.
    expect(updates).toEqual([{ delivery_id: 0, runs: 1 }]);
  });

  it("refreshes the analytics once the batch lands", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();
    render(
      <DeliveriesPanel videoId="v1" deliveries={deliveries} onChange={onChange} />,
    );
    await user.click(screen.getAllByTitle("4 runs")[0]);
    await waitFor(() => expect(onChange).toHaveBeenCalled(), { timeout: 3000 });
  });
});

describe("when saving fails", () => {
  it("reports the error and does not discard the edits", async () => {
    vi.spyOn(api, "updateDeliveries").mockRejectedValue(new Error("network down"));
    const user = userEvent.setup();
    render(
      <DeliveriesPanel videoId="v1" deliveries={deliveries} onChange={() => {}} />,
    );

    await user.click(screen.getAllByTitle("4 runs")[0]);
    await waitFor(() => expect(screen.getByText(/network down/)).toBeInTheDocument(), {
      timeout: 3000,
    });
    // The tap is still on screen and still queued, so the user can retry rather
    // than discovering later that their scoring vanished.
    expect(screen.getByText("1 / 3")).toBeInTheDocument();
    expect(screen.getByText(/unsaved change/i)).toBeInTheDocument();
  });
});

describe("with no deliveries", () => {
  it("explains why rather than showing an empty table", () => {
    render(<DeliveriesPanel videoId="v1" deliveries={[]} onChange={() => {}} />);
    expect(screen.getByText("No deliveries detected")).toBeInTheDocument();
    expect(screen.getByText(/reconstructed ball trajectory/i)).toBeInTheDocument();
  });
});
