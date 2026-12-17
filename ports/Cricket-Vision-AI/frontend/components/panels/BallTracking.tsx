"use client";

import { useState } from "react";

import { formatPercent } from "@/lib/format";
import type { BallAnalysis, BallStage, Video } from "@/lib/types";

import { Badge, Card, Caveat, EmptyState, EstimateValue, Metric, Table } from "../ui";

/**
 * Ball trajectories (spec sections 20-22).
 *
 * The detection rate is given equal billing with the trajectory itself: a path
 * that is 40% reconstructed looks exactly as smooth as one that was fully
 * observed, and the viewer has no way to tell them apart from the drawing
 * alone. Reconstructed points are drawn hollow for the same reason.
 */
export function BallTrackingPanel({
  trajectories,
  video,
  stage = null,
}: {
  trajectories: BallAnalysis[];
  video: Video;
  /** The ball stage's own diagnostics, used to explain an empty result. */
  stage?: BallStage | null;
}) {
  const [selected, setSelected] = useState(0);

  if (trajectories.length === 0) {
    return (
      <EmptyState
        title="No ball trajectories"
        reason="The ball is the hardest object in cricket footage: it is small, fast and often motion-blurred or hidden behind a player. Try a higher-resolution source, or train a custom detector — the pretrained fallback was never trained on a cricket ball."
        action={<NoTrajectoryDiagnosis stage={stage} />}
      />
    );
  }

  const active = trajectories[Math.min(selected, trajectories.length - 1)];
  const meanRate =
    trajectories.reduce((sum, t) => sum + t.detection_rate, 0) / trajectories.length;

  return (
    <div className="space-y-6">
      <Card title="Ball tracking summary">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <Metric label="Trajectories" value={trajectories.length} />
          <Metric
            label="Mean detection rate"
            value={formatPercent(meanRate * 100, 0)}
            tone={meanRate > 0.7 ? "good" : meanRate > 0.4 ? "estimate" : "warn"}
            hint="Share of each path actually observed rather than reconstructed"
          />
          <Metric
            label="Bounces detected"
            value={trajectories.reduce((sum, t) => sum + t.bounces.length, 0)}
          />
          <Metric
            label="Total points"
            value={trajectories.reduce((sum, t) => sum + t.n_points, 0)}
          />
        </div>
        <DetectionAccounting stage={stage} />
      </Card>

      <Card
        title="Trajectory viewer"
        subtitle="Filled dots were observed; hollow dots were reconstructed across a gap"
        action={
          <select
            value={selected}
            onChange={(event) => setSelected(Number(event.target.value))}
            className="rounded-lg border border-ground-line bg-ground-soft px-2.5 py-1.5 text-xs text-slate-200"
          >
            {trajectories.map((trajectory, index) => (
              <option key={trajectory.trajectory_id} value={index}>
                Delivery {index + 1} — frames {trajectory.start_frame}–{trajectory.end_frame}
              </option>
            ))}
          </select>
        }
      >
        <TrajectoryPlot trajectory={active} video={video} />

        <div className="mt-4 grid gap-3 sm:grid-cols-3">
          <Metric
            label="Detection rate"
            value={formatPercent(active.detection_rate * 100, 0)}
            tone={active.detection_rate > 0.7 ? "good" : "estimate"}
            hint={`${active.n_points} points, ${Math.round(active.detection_rate * active.n_points)} observed`}
          />
          <Metric
            label="Release speed"
            value={<EstimateValue estimate={active.speed?.release_speed} showBadge={false} />}
            tone={active.speed?.release_speed?.calibrated ? "default" : "estimate"}
          />
          <Metric
            label="Max speed"
            value={<EstimateValue estimate={active.speed?.max_speed} showBadge={false} />}
            tone={active.speed?.max_speed?.calibrated ? "default" : "estimate"}
          />
        </div>

        {active.speed?.release_speed && !active.speed.release_speed.calibrated && (
          <Caveat tone="warn">
            Speeds are image-plane pixels per second, not km/h. A pixel displacement means a
            different real distance depending on how far the ball is from the camera, so these
            numbers compare deliveries within this video only. Supply a pitch calibration for
            physical units.
          </Caveat>
        )}
      </Card>

      <Card title="All trajectories">
        <Table head={["#", "Frames", "Points", "Observed", "Bounces", "Release speed"]}>
          {trajectories.map((trajectory, index) => (
            <tr
              key={trajectory.trajectory_id}
              onClick={() => setSelected(index)}
              className="cursor-pointer hover:bg-ground-soft/40"
            >
              <td className="px-3 py-2 text-slate-300">{index + 1}</td>
              <td className="px-3 py-2 tabular-nums text-slate-400">
                {trajectory.start_frame}–{trajectory.end_frame}
              </td>
              <td className="px-3 py-2 tabular-nums text-slate-300">{trajectory.n_points}</td>
              <td className="px-3 py-2">
                <span className="tabular-nums text-slate-300">
                  {formatPercent(trajectory.detection_rate * 100, 0)}
                </span>
                {trajectory.detection_rate < 0.5 && (
                  <Badge tone="warn" title="Most of this path was reconstructed">
                    sparse
                  </Badge>
                )}
              </td>
              <td className="px-3 py-2 tabular-nums text-slate-400">
                {trajectory.bounces.length}
              </td>
              <td className="px-3 py-2">
                <EstimateValue estimate={trajectory.speed?.release_speed} showBadge={false} />
              </td>
            </tr>
          ))}
        </Table>
      </Card>
    </div>
  );
}

/** The trajectory in image space, drawn as inline SVG over the frame extent. */
function TrajectoryPlot({
  trajectory,
  video,
}: {
  trajectory: BallAnalysis;
  video: Video;
}) {
  const width = video.width || 1920;
  const height = video.height || 1080;
  const points = trajectory.points;

  if (points.length < 2) {
    return <EmptyState title="Too few points to plot" />;
  }

  const path = points.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");

  return (
    <div className="overflow-hidden rounded-lg border border-ground-line bg-ground-soft/40">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="block w-full"
        role="img"
        aria-label={`Ball trajectory across ${points.length} frames`}
      >
        <rect width={width} height={height} fill="#0f172a" />

        {/* Frame thirds, purely as a spatial reference. */}
        {[1, 2].map((i) => (
          <g key={i} stroke="#1e293b" strokeWidth={2}>
            <line x1={(width / 3) * i} y1={0} x2={(width / 3) * i} y2={height} />
            <line x1={0} y1={(height / 3) * i} x2={width} y2={(height / 3) * i} />
          </g>
        ))}

        <polyline
          points={path}
          fill="none"
          stroke="#fbbf24"
          strokeWidth={3}
          strokeOpacity={0.5}
          strokeLinejoin="round"
        />

        {points.map((point, index) =>
          point.interpolated ? (
            <circle
              key={index}
              cx={point.x}
              cy={point.y}
              r={6}
              fill="none"
              stroke="#fbbf24"
              strokeWidth={2}
              strokeDasharray="4 3"
            />
          ) : (
            <circle key={index} cx={point.x} cy={point.y} r={6} fill="#fbbf24" />
          ),
        )}

        {trajectory.bounces.map((bounce, index) => (
          <g key={`bounce-${index}`}>
            <circle
              cx={bounce.x}
              cy={bounce.y}
              r={16}
              fill="none"
              stroke="#f87171"
              strokeWidth={3}
            />
            <text
              x={bounce.x + 22}
              y={bounce.y + 6}
              fill="#f87171"
              fontSize={26}
              fontWeight={600}
            >
              bounce
            </text>
          </g>
        ))}
      </svg>

      <div className="flex flex-wrap items-center gap-4 border-t border-ground-line px-3 py-2 text-[11px] text-slate-400">
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full bg-ball" /> observed
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full border border-dashed border-ball" />{" "}
          reconstructed
        </span>
        <span className="flex items-center gap-1.5">
          <span className="h-2.5 w-2.5 rounded-full border-2 border-alert" /> bounce
        </span>
        <span className="ml-auto">
          image plane · {width}×{height}
        </span>
      </div>
    </div>
  );
}

/**
 * Why there is no trajectory, in the pipeline's own numbers.
 *
 * "No ball trajectories" alone cannot be acted on. These four counts separate
 * the two failures that produce it: a detector that never sees the ball, and a
 * detector that sees it in scattered single frames that can never be joined
 * into one flight. The fix is different in each case, so the panel says which.
 */
/**
 * Where the ball detections went, on a run that succeeded.
 *
 * The same accounting already explains an *empty* result, and it is worth as
 * much on a full one: these trajectories were reconstructed from a minority of
 * the detections the detector produced, and a reader comparing "16
 * trajectories" against "551 detections" should be able to see why rather than
 * guess. The motion gate rejecting a large share is normal — most ball
 * detections in broadcast footage are single frames that belong to no coherent
 * flight — but it is the number that moves when the detector or the gate
 * changes, so it belongs on the page.
 */
function DetectionAccounting({ stage }: { stage?: BallStage | null }) {
  if (!stage || stage.enabled === false || !stage.raw_ball_detections) return null;

  const raw = stage.raw_ball_detections;
  const accepted = stage.detections_accepted ?? 0;
  const gated = stage.detections_rejected_by_gate ?? 0;
  const pass = stage.detection_pass;

  return (
    <p className="mt-4 border-t border-ground-line pt-3 text-[11px] leading-relaxed text-slate-500">
      {accepted.toLocaleString()} of {raw.toLocaleString()} ball detections were used;{" "}
      {gated.toLocaleString()} were rejected as inconsistent with the ball&apos;s motion
      {stage.runs_too_short ? `, and ${stage.runs_too_short} run(s) were too short to keep` : ""}.
      {pass?.enabled && pass.recovered > 0 && (
        <>
          {" "}
          <span className="text-slate-400">
            {pass.recovered.toLocaleString()} of those detections came from the ball&apos;s own
            detection pass rather than the tracker, which keeps only what it could associate
            between frames.
          </span>
        </>
      )}
    </p>
  );
}

function NoTrajectoryDiagnosis({ stage }: { stage: BallStage | null }) {
  if (!stage || stage.enabled === false) return null;

  const raw = stage.raw_ball_detections ?? 0;
  if (raw === 0) {
    return (
      <p className="mx-auto max-w-md text-xs leading-relaxed text-slate-500">
        The detector produced <strong className="text-slate-300">no ball
        detections at all</strong> in this video, so there was nothing for the
        tracker to join up.
      </p>
    );
  }

  const accepted = stage.detections_accepted ?? 0;
  const gated = stage.detections_rejected_by_gate ?? 0;
  const runs = stage.runs_formed ?? 0;
  const tooShort = stage.runs_too_short ?? 0;

  return (
    <div className="mx-auto max-w-lg space-y-2 text-left">
      <Table head={["Ball detections", ""]}>
        {[
          ["Found by the detector", raw],
          ["Accepted by the motion model", accepted],
          ["Rejected as too far from the prediction", gated],
          ["Grouped into runs of consecutive frames", runs],
          ["Runs too short to be a delivery", tooShort],
        ].map(([what, n]) => (
          <tr key={String(what)}>
            <td className="px-3 py-1.5 text-xs text-slate-400">{what}</td>
            <td className="px-3 py-1.5 text-right text-xs tabular-nums text-slate-200">
              {n}
            </td>
          </tr>
        ))}
      </Table>
      <p className="text-xs leading-relaxed text-slate-500">
        {gated > accepted
          ? "Most detections were rejected as inconsistent with the ball's motion, which usually means they are false positives on other bright objects rather than the ball."
          : "The detections were accepted but arrived too scattered in time to form a single flight — this is a detection-rate problem, not a tracking one."}
      </p>
    </div>
  );
}
