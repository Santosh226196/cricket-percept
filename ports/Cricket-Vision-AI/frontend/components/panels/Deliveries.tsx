"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { api } from "@/lib/api";
import { formatNumber, formatPercent, formatTimecode, titleCase } from "@/lib/format";
import type { Delivery, DeliveryBulkUpdateItem, DeliveryUpdate } from "@/lib/types";

import { Badge, Button, Card, Caveat, EmptyState, Metric, Table } from "../ui";

const SHOT_TYPES = [
  "cover",
  "defense",
  "flick",
  "hook",
  "late_cut",
  "lofted",
  "pull",
  "square_cut",
  "straight",
  "sweep",
];

/**
 * The delivery table (spec section 33) and the annotation UI.
 *
 * This panel is the hinge of the whole product. Everything above it is
 * inferred from video; runs are not, and cannot be. So this is the one place a
 * human supplies ground truth, and doing so unlocks strike rate, shot
 * effectiveness, economy and the outcome model — all of which sit as explicit
 * blanks until then rather than defaulting to zero.
 */
export function DeliveriesPanel({
  videoId,
  deliveries,
  onChange,
}: {
  videoId: string;
  deliveries: Delivery[];
  onChange: () => void;
}) {
  const [error, setError] = useState<string | null>(null);
  /**
   * Edits made but not yet sent.
   *
   * Scoring is one tap per delivery, and a user working through an over taps six
   * times in a couple of seconds. Sending each tap immediately makes the server
   * re-aggregate the entire analytics payload six times over for a number that
   * is still being entered. These are held briefly and flushed as one bulk
   * request, and rendered over the server's values in the meantime so the
   * buttons still respond instantly.
   */
  const [pending, setPending] = useState<Record<number, DeliveryUpdate>>({});
  const [flushing, setFlushing] = useState(false);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Mirrored into a ref so the debounce timer and the unmount cleanup — both of
  // which run outside the render that scheduled them — see the current edits
  // rather than the ones captured when the timer was set. Written in an effect
  // rather than during render, so a render React discards cannot leave the ref
  // describing state that was never committed.
  const pendingRef = useRef<Record<number, DeliveryUpdate>>({});
  useEffect(() => {
    pendingRef.current = pending;
  }, [pending]);

  // What the table shows: the server's rows with any unsent edits applied.
  const shown = useMemo(
    () =>
      deliveries.map((delivery) =>
        pending[delivery.delivery_id]
          ? { ...delivery, ...pending[delivery.delivery_id] }
          : delivery,
      ),
    [deliveries, pending],
  );

  const scored = useMemo(
    () => shown.filter((delivery) => delivery.runs !== null && delivery.runs !== undefined),
    [shown],
  );
  const coverage = shown.length ? scored.length / shown.length : 0;
  const totalRuns = scored.reduce((sum, delivery) => sum + (delivery.runs ?? 0), 0);

  const flush = useCallback(async () => {
    const batch = pendingRef.current;
    const updates: DeliveryBulkUpdateItem[] = Object.entries(batch).map(
      ([id, update]) => ({ delivery_id: Number(id), ...update }),
    );
    if (updates.length === 0) return;

    setPending({});
    setFlushing(true);
    setError(null);
    try {
      const result = await api.updateDeliveries(videoId, updates);
      if (result.not_found.length > 0) {
        setError(
          `The server did not recognise ${result.not_found.length} delivery ` +
            `id(s): ${result.not_found.join(", ")}. The rest were saved.`,
        );
      }
      onChange();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
      // Put the edits back so they are not lost to a dropped request.
      setPending((current) => ({ ...batch, ...current }));
    } finally {
      setFlushing(false);
    }
  }, [videoId, onChange]);

  const update = (deliveryId: number, payload: DeliveryUpdate) => {
    setPending((current) => ({
      ...current,
      [deliveryId]: { ...current[deliveryId], ...payload },
    }));
    if (timer.current) clearTimeout(timer.current);
    timer.current = setTimeout(flush, 700);
  };

  // Leaving the tab must not silently discard what was typed.
  useEffect(() => {
    return () => {
      if (timer.current) clearTimeout(timer.current);
      if (Object.keys(pendingRef.current).length > 0) void flush();
    };
  }, [flush]);

  if (deliveries.length === 0) {
    return (
      <EmptyState
        title="No deliveries detected"
        reason="Deliveries are built from ball-release events, which need a reconstructed ball trajectory. If the ball was never tracked, there are no deliveries to segment."
      />
    );
  }

  return (
    <div className="space-y-6">
      <Card
        title="Scoring coverage"
        subtitle="Run-based analytics are computed only over deliveries you have scored"
      >
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <Metric label="Deliveries" value={shown.length} />
          <Metric
            label="Scored"
            value={`${scored.length} / ${shown.length}`}
            tone={coverage === 1 ? "good" : coverage > 0 ? "estimate" : "default"}
            hint={formatPercent(coverage * 100, 0) + " coverage"}
          />
          <Metric
            label="Runs recorded"
            value={scored.length ? totalRuns : null}
            unavailable={scored.length ? undefined : "No runs supplied yet"}
          />
          <Metric
            label="With a classified shot"
            value={shown.filter((d) => d.shot_type).length}
          />
        </div>

        <Caveat>
          CricketVision does not read scoreboards and does not guess runs from ball trajectory —
          a plausible-looking scorecard built from a guess would be fiction. Enter the runs for
          each delivery below and strike rate, shot effectiveness, economy and the outcome model
          become available.
        </Caveat>
      </Card>

      {error && <Caveat tone="warn">Could not save: {error}</Caveat>}
      {(Object.keys(pending).length > 0 || flushing) && (
        <Caveat>
          {flushing
            ? "Saving…"
            : `${Object.keys(pending).length} unsaved change(s) — saving shortly.`}
        </Caveat>
      )}

      <Card title="Delivery table" subtitle="Spec section 33 — one row per delivery">
        <Table
          head={[
            "#",
            "Time",
            "Shot",
            "Confidence",
            "Speed",
            "Line / length",
            "Ball quality",
            "Runs",
          ]}
        >
          {shown.map((delivery) => (
            <tr key={delivery.delivery_id} className="hover:bg-ground-soft/40">
              <td className="px-3 py-2 tabular-nums text-slate-400">
                {delivery.delivery_id + 1}
              </td>
              <td className="px-3 py-2 tabular-nums text-slate-400">
                {formatTimecode(delivery.start_time)}
              </td>

              <td className="px-3 py-2">
                <select
                  value={delivery.shot_type ?? ""}
                  onChange={(event) =>
                    update(delivery.delivery_id, { shot_type: event.target.value })
                  }
                  className="rounded-md border border-ground-line bg-ground-soft px-2 py-1 text-xs text-slate-200"
                >
                  <option value="">— unclassified —</option>
                  {SHOT_TYPES.map((shot) => (
                    <option key={shot} value={shot}>
                      {titleCase(shot)}
                    </option>
                  ))}
                </select>
              </td>

              <td className="px-3 py-2">
                {delivery.shot_confidence === null ? (
                  <span className="text-slate-600">—</span>
                ) : delivery.shot_confidence === 1 ? (
                  <Badge tone="good" title="Corrected by a person; this is ground truth">
                    confirmed
                  </Badge>
                ) : (
                  <span className="tabular-nums text-slate-400">
                    {formatPercent(delivery.shot_confidence * 100, 0)}
                  </span>
                )}
              </td>

              <td className="px-3 py-2 tabular-nums">
                {delivery.ball_speed_kmh !== null ? (
                  <span className="text-slate-200">
                    {formatNumber(delivery.ball_speed_kmh)} km/h
                  </span>
                ) : delivery.ball_speed_px_s !== null ? (
                  <span className="text-estimate" title="Image-plane estimate, not km/h">
                    {formatNumber(delivery.ball_speed_px_s, 0)} px/s
                  </span>
                ) : (
                  <span className="text-slate-600">—</span>
                )}
              </td>

              <td className="px-3 py-2 text-slate-400">
                {delivery.line || delivery.length ? (
                  <>
                    {titleCase(delivery.line ?? "")}
                    {delivery.line && delivery.length ? " / " : ""}
                    {titleCase(delivery.length ?? "")}
                  </>
                ) : (
                  <span className="text-slate-600" title="Requires a pitch calibration">
                    —
                  </span>
                )}
              </td>

              <td className="px-3 py-2">
                {delivery.contact_frame !== null ? (
                  <Badge tone="info">contact</Badge>
                ) : (
                  <span className="text-slate-600">—</span>
                )}
              </td>

              <td className="px-3 py-2">
                <RunPicker
                  value={delivery.runs}
                  onSelect={(runs) => update(delivery.delivery_id, { runs })}
                />
              </td>
            </tr>
          ))}
        </Table>
      </Card>
    </div>
  );
}

/**
 * Runs 0-6 as buttons rather than a text field: it is a small closed set, and
 * one tap per delivery is the difference between a user scoring an over and
 * giving up.
 */
function RunPicker({
  value,
  onSelect,
}: {
  value: number | null | undefined;
  onSelect: (runs: number) => void;
}) {
  return (
    <div className="flex flex-wrap gap-1">
      {[0, 1, 2, 3, 4, 6].map((runs) => {
        const active = value === runs;
        return (
          <button
            key={runs}
            type="button"
            onClick={() => onSelect(runs)}
            title={runs === 0 ? "Dot ball" : `${runs} run${runs === 1 ? "" : "s"}`}
            className={[
              "h-6 w-6 rounded text-[11px] font-semibold tabular-nums transition-colors",
              active
                ? runs >= 4
                  ? "bg-bat text-slate-950"
                  : "bg-pitch text-slate-950"
                : "border border-ground-line text-slate-400 hover:border-slate-500 hover:text-slate-200",
            ].join(" ")}
          >
            {runs}
          </button>
        );
      })}
    </div>
  );
}
