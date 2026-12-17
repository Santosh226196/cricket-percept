"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { CHART_PALETTE, titleCase } from "@/lib/format";
import type { BowlingSummary, PitchMapEntry } from "@/lib/types";

import { Badge, Card, Caveat, EmptyState, EstimateValue, Metric, Table } from "../ui";
import { axisProps, gridProps, tooltipProps } from "./chartTheme";

const RUNS_UNAVAILABLE =
  "Needs ball-by-ball run data. Add runs on the Deliveries tab — this system never infers runs from video.";

export function BowlingPanel({
  bowling,
}: {
  bowling: BowlingSummary | Record<string, never>;
}) {
  const summary = bowling as BowlingSummary;

  if (!summary || summary.deliveries === undefined) {
    return <EmptyState title="No bowling analytics" reason="No deliveries were detected." />;
  }

  const speeds = (summary.speed_samples ?? []).map((value, index) => ({
    delivery: index + 1,
    speed: value,
  }));
  // The speed metrics follow the speed estimate's own flag, not the summary's.
  // `calibrated` says a homography exists — which still governs line and length,
  // because a bounce really is on the ground — while the speeds can fall back to
  // px/s when the ground-plane projection was refused as implausible.
  const speedCalibrated = summary.mean_speed?.calibrated ?? summary.speed_calibrated ?? summary.calibrated;
  const unit = summary.mean_speed?.unit ?? (speedCalibrated ? "km/h" : "px/s");

  return (
    <div className="space-y-6">
      <Card
        title={summary.label || "Bowling"}
        subtitle="Spec section 37"
        action={
          speedCalibrated ? (
            <Badge tone="good">calibrated</Badge>
          ) : (
            <Badge tone="estimate">image-plane</Badge>
          )
        }
      >
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <Metric label="Deliveries" value={summary.deliveries} />
          <Metric
            label="Mean speed"
            value={<EstimateValue estimate={summary.mean_speed} showBadge={false} />}
            tone={speedCalibrated ? "default" : "estimate"}
            hint={speedCalibrated ? undefined : "Pixels per second, not km/h"}
          />
          <Metric
            label="Fastest"
            value={<EstimateValue estimate={summary.max_speed} showBadge={false} />}
            tone={speedCalibrated ? "default" : "estimate"}
          />
          <Metric
            label="Runs conceded"
            value={summary.runs_conceded}
            unavailable={summary.runs_conceded === null ? RUNS_UNAVAILABLE : undefined}
          />
          <Metric
            label="Dot balls"
            value={summary.dot_balls}
            unavailable={summary.dot_balls === null ? RUNS_UNAVAILABLE : undefined}
          />
          <Metric
            label="Boundaries conceded"
            value={summary.boundaries_conceded}
            unavailable={summary.boundaries_conceded === null ? RUNS_UNAVAILABLE : undefined}
          />
          <Metric
            label="Economy"
            value={summary.economy}
            unavailable={summary.economy === null ? RUNS_UNAVAILABLE : undefined}
          />
        </div>

        {summary.note && <Caveat tone="warn">{summary.note}</Caveat>}
      </Card>

      {/*
        `items-start`, not the default stretch: the pitch map is a 1:2.6 strip
        and is roughly three times the height of a 250px bar chart, so a
        stretched row drew the speed card as a bordered box with 600px of
        nothing under its chart.
      */}
      <div className="grid items-start gap-6 lg:grid-cols-2">
        <Card title="Speed by delivery" subtitle={`Measured in ${unit}`}>
          {speeds.length === 0 ? (
            <EmptyState
              title="No speed measurements"
              reason="Speed needs a reconstructed ball trajectory with enough observed points."
            />
          ) : (
            <ResponsiveContainer width="100%" height={250}>
              <BarChart data={speeds} margin={{ left: 8, right: 16 }}>
                <CartesianGrid {...gridProps} vertical={false} />
                <XAxis dataKey="delivery" {...axisProps} />
                <YAxis {...axisProps} unit={unit === "km/h" ? "" : ""} />
                <Tooltip
                  {...tooltipProps}
                  formatter={(value: number) => [
                    `${value.toFixed(unit === "km/h" ? 1 : 0)} ${unit}`,
                    "Speed",
                  ]}
                  labelFormatter={(value) => `Delivery ${value}`}
                />
                <Bar
                  dataKey="speed"
                  radius={[3, 3, 0, 0]}
                  fill={speedCalibrated ? "#38bdf8" : "#f59e0b"}
                />
              </BarChart>
            </ResponsiveContainer>
          )}
        </Card>

        <PitchMap entries={summary.pitch_map ?? []} calibrated={summary.calibrated} />
      </div>

      {(Object.keys(summary.length_distribution ?? {}).length > 0 ||
        Object.keys(summary.line_distribution ?? {}).length > 0) && (
        <div className="grid gap-6 lg:grid-cols-2">
          <DistributionCard title="Length" data={summary.length_distribution} />
          <DistributionCard title="Line" data={summary.line_distribution} />
        </div>
      )}
    </div>
  );
}

function DistributionCard({
  title,
  data,
}: {
  title: string;
  data: Record<string, number>;
}) {
  const entries = Object.entries(data ?? {}).map(([name, count], index) => ({
    name: titleCase(name),
    count,
    fill: CHART_PALETTE[index % CHART_PALETTE.length],
  }));

  return (
    <Card title={`${title} distribution`}>
      {entries.length === 0 ? (
        <EmptyState
          title={`No ${title.toLowerCase()} data`}
          reason={`${title} is a physical measurement on the pitch, so it needs a camera calibration.`}
        />
      ) : (
        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={entries} layout="vertical" margin={{ left: 16, right: 24 }}>
            <CartesianGrid {...gridProps} horizontal={false} />
            <XAxis type="number" allowDecimals={false} {...axisProps} />
            <YAxis type="category" dataKey="name" width={110} {...axisProps} />
            <Tooltip {...tooltipProps} />
            <Bar dataKey="count" radius={[0, 4, 4, 0]}>
              {entries.map((entry) => (
                <Cell key={entry.name} fill={entry.fill} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      )}
    </Card>
  );
}

/**
 * Where each delivery pitched (spec section 38).
 *
 * With a calibration this is a real pitch in metres; without one it can only
 * be normalised image coordinates, and it says so rather than drawing a
 * plausible-looking pitch that means nothing.
 */
function PitchMap({
  entries,
  calibrated,
}: {
  entries: PitchMapEntry[];
  calibrated: boolean;
}) {
  if (entries.length === 0) {
    return (
      <Card title="Pitch map">
        <EmptyState
          title="No bounce points"
          reason="A pitch map needs detected bounces, which need a reconstructed ball trajectory."
        />
      </Card>
    );
  }

  // Pitch drawn as a 22-yard strip: 0 m at the striker's stumps (bottom),
  // 20.12 m at the bowler's end (top).
  const PITCH_M = 20.12;

  return (
    <Card
      title="Pitch map"
      subtitle={
        calibrated
          ? "Metres from the striker's stumps"
          : "Normalised image coordinates — not physical pitch positions"
      }
      action={calibrated ? <Badge tone="good">metres</Badge> : <Badge tone="estimate">image</Badge>}
    >
      <div className="mx-auto max-w-[220px]">
        <div className="relative aspect-[1/2.6] overflow-hidden rounded-lg border border-ground-line bg-gradient-to-b from-amber-950/40 to-amber-900/20">
          {/* Length bands, only meaningful when calibrated. */}
          {calibrated &&
            [
              { label: "Short", from: 0.0, to: 0.42 },
              { label: "Good", from: 0.42, to: 0.7 },
              { label: "Full", from: 0.7, to: 0.9 },
              { label: "Yorker", from: 0.9, to: 1.0 },
            ].map((band) => (
              <div
                key={band.label}
                className="absolute left-0 right-0 border-t border-dashed border-slate-600/40"
                style={{ top: `${band.from * 100}%`, height: `${(band.to - band.from) * 100}%` }}
              >
                <span className="absolute left-1 top-1 text-[9px] uppercase tracking-wide text-slate-500">
                  {band.label}
                </span>
              </div>
            ))}

          {/* Stumps at the striker's end. */}
          <div className="absolute bottom-2 left-1/2 h-3 w-4 -translate-x-1/2 border-x border-t border-slate-400/70" />

          {entries.map((entry, index) => {
            const top = calibrated
              ? 100 - ((entry.distance_from_striker_m ?? 0) / PITCH_M) * 100
              : (entry.normalised_y ?? 0.5) * 100;
            const left = calibrated
              ? 50 + ((entry.pitch_x_m ?? 0) / 3.05) * 100
              : (entry.normalised_x ?? 0.5) * 100;

            return (
              <span
                key={index}
                title={
                  calibrated
                    ? `Delivery ${index + 1}: ${entry.length} / ${entry.line}`
                    : `Delivery ${index + 1}: uncalibrated image position`
                }
                className="absolute h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border border-ground bg-ball"
                style={{
                  top: `${Math.max(2, Math.min(98, top))}%`,
                  left: `${Math.max(4, Math.min(96, left))}%`,
                }}
              />
            );
          })}
        </div>
      </div>

      {!calibrated && (
        <Caveat tone="warn">
          Uncalibrated: these are image positions, not pitch positions. Run{" "}
          <code className="text-slate-300">scripts/calibrate_pitch.py</code> to map pixels to
          metres and unlock real line and length.
        </Caveat>
      )}
    </Card>
  );
}
