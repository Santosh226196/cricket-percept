"use client";

import { colourFor, formatNumber, formatPercent, titleCase } from "@/lib/format";
import type {
  FieldingPosition,
  MovementHeatmap,
  MovementSummary,
  PlayerMovement,
  Track,
  Video,
} from "@/lib/types";

import { Badge, Card, Caveat, EmptyState, EstimateValue, Metric, Table } from "../ui";

/** Player tracking and movement analytics (spec sections 18, 19, 39). */
export function PlayerTrackingPanel({
  tracks,
  movement,
  summary,
  heatmap,
  fielding,
  video,
}: {
  tracks: Track[];
  movement: PlayerMovement[];
  summary: MovementSummary;
  heatmap: MovementHeatmap | Record<string, never>;
  fielding: FieldingPosition[];
  video: Video;
}) {
  if (tracks.length === 0) {
    return (
      <EmptyState
        title="No tracks"
        reason="No object was tracked for long enough to count as a player. Short flickers are discarded deliberately — keeping them would put phantom fielders in the movement analytics."
      />
    );
  }

  const calibrated = Boolean(summary?.calibrated);

  return (
    <div className="space-y-6">
      <Card
        title="Movement summary"
        subtitle="Spec section 39"
        action={
          calibrated ? <Badge tone="good">metres</Badge> : <Badge tone="estimate">pixels</Badge>
        }
      >
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {summary?.edited ? (
            <Metric
              label="Tracks"
              value={summary.n_tracks ?? tracks.length}
              hint={`Across ${summary.n_shots} scenes — not a count of people`}
              tone="estimate"
            />
          ) : (
            <Metric label="Players tracked" value={summary?.n_players ?? tracks.length} />
          )}
          <Metric
            label="Total distance"
            value={`${formatNumber(summary?.total_distance, 0)} ${summary?.unit ?? "px"}`}
            tone={calibrated ? "default" : "estimate"}
          />
          <Metric
            label={summary?.edited ? "Mean per track" : "Mean per player"}
            value={`${formatNumber(summary?.mean_distance, 0)} ${summary?.unit ?? "px"}`}
            tone={calibrated ? "default" : "estimate"}
          />
          <Metric label="Most active" value={summary?.most_active ?? "—"} />
        </div>

        {summary?.note && <Caveat tone="warn">{summary.note}</Caveat>}
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card
          title="Occupancy heat map"
          subtitle="Where tracked players spent their time, in image space"
        >
          <Heatmap heatmap={heatmap as MovementHeatmap} />
          {summary?.edited && (
            <Caveat tone="warn">
              This video has {summary.n_shots} scenes and they are overlaid here.
              Occupancy is only a field-position reading when the footage is one
              continuous camera.
            </Caveat>
          )}
        </Card>

        <Card
          title="Field positions"
          subtitle="Mean standing position of each fielder and the keeper"
        >
          <FieldMap positions={fielding} video={video} />
          {summary?.edited && (
            <Caveat tone="warn">
              A field setting belongs to one delivery from one camera. These
              positions come from {summary.n_shots} different scenes, so read them
              as where tracks sat on screen, not as a field.
            </Caveat>
          )}
        </Card>
      </div>

      <Card title="Tracked objects" subtitle="Roles are inferred geometrically unless a cricket-trained detector assigned them">
        <Table
          head={["Track", "Role", "Role confidence", "Frames", "Distance", "Mean speed", "Max speed"]}
        >
          {tracks.map((track) => (
            <tr key={track.track_id} className="hover:bg-ground-soft/40">
              <td className="px-3 py-2">
                <span className="flex items-center gap-2">
                  <span
                    className="h-2.5 w-2.5 rounded-full"
                    style={{ background: colourFor(track.role || track.class_name) }}
                  />
                  <span className="font-medium text-slate-200">#{track.track_id}</span>
                </span>
              </td>
              <td className="px-3 py-2 text-slate-300">
                {titleCase(track.role || track.class_name)}
              </td>
              <td className="px-3 py-2">
                <span className="tabular-nums text-slate-400">
                  {formatPercent(track.role_confidence * 100, 0)}
                </span>
                {track.role_confidence < 0.45 && (
                  <Badge tone="estimate" title="Low-confidence role: treat this label as a guess">
                    uncertain
                  </Badge>
                )}
              </td>
              <td className="px-3 py-2 tabular-nums text-slate-400">
                {track.first_frame}–{track.last_frame}
                <span className="ml-1 text-slate-600">({track.n_points})</span>
              </td>
              <td className="px-3 py-2 tabular-nums text-slate-300">
                {formatNumber(track.distance, 0)} {track.distance_unit}
              </td>
              <td className="px-3 py-2 tabular-nums text-slate-400">
                {formatNumber(track.mean_speed, 1)} {track.distance_unit}/s
              </td>
              <td className="px-3 py-2 tabular-nums text-slate-400">
                {formatNumber(track.max_speed, 1)} {track.distance_unit}/s
              </td>
            </tr>
          ))}
        </Table>

        {!calibrated && (
          <Caveat tone="warn">
            Distances are in pixels. A fielder at the boundary covers far more ground per pixel
            than the batsman at the stumps, so these totals are not comparable between players —
            only within one player's own footage over time.
          </Caveat>
        )}
      </Card>

      {movement.length > 0 && <MovementPaths movement={movement} video={video} />}
    </div>
  );
}

function Heatmap({ heatmap }: { heatmap: MovementHeatmap }) {
  if (!heatmap?.cells?.length) {
    return <EmptyState title="No occupancy data" />;
  }

  return (
    <div>
      <div
        className="grid overflow-hidden rounded-lg border border-ground-line"
        style={{
          gridTemplateColumns: `repeat(${heatmap.grid}, minmax(0, 1fr))`,
          aspectRatio: `${heatmap.frame_width} / ${heatmap.frame_height}`,
        }}
      >
        {heatmap.cells.flatMap((row, rowIndex) =>
          row.map((value, columnIndex) => (
            <div
              key={`${rowIndex}-${columnIndex}`}
              title={value > 0 ? `${(value * 100).toFixed(0)}% of peak occupancy` : undefined}
              style={{
                // Single-hue ramp: intensity alone carries the value, so it
                // stays readable and does not imply categories that aren't there.
                backgroundColor: `rgba(56, 189, 248, ${value * 0.9})`,
              }}
            />
          )),
        )}
      </div>
      <p className="mt-2 text-[11px] text-slate-500">
        {heatmap.total_samples.toLocaleString()} position samples over a {heatmap.grid}×
        {heatmap.grid} grid, normalised to the busiest cell.
      </p>
    </div>
  );
}

function FieldMap({ positions, video }: { positions: FieldingPosition[]; video: Video }) {
  if (positions.length === 0) {
    return (
      <EmptyState
        title="No fielders identified"
        reason="Field placement needs tracks that role assignment labelled as fielders or the wicket-keeper."
      />
    );
  }

  const width = video.width || 1920;
  const height = video.height || 1080;

  return (
    <div className="overflow-hidden rounded-lg border border-ground-line bg-ground-soft/40">
      <svg viewBox={`0 0 ${width} ${height}`} className="block w-full" role="img" aria-label="Field positions">
        <rect width={width} height={height} fill="#0f172a" />
        <ellipse
          cx={width / 2}
          cy={height / 2}
          rx={width * 0.46}
          ry={height * 0.46}
          fill="#14532d"
          fillOpacity={0.25}
          stroke="#1e293b"
          strokeWidth={3}
        />
        {positions.map((position) => (
          <g key={position.track_id}>
            <circle
              cx={position.x}
              cy={position.y}
              r={14}
              fill={colourFor(position.label)}
              fillOpacity={0.85}
            />
            <text
              x={position.x}
              y={position.y + 40}
              fill="#94a3b8"
              fontSize={24}
              textAnchor="middle"
            >
              #{position.track_id}
            </text>
          </g>
        ))}
      </svg>
      <p className="border-t border-ground-line px-3 py-2 text-[11px] text-slate-500">
        Image-space positions from a single camera — this is where players appear in frame, not a
        true overhead field plan.
      </p>
    </div>
  );
}

function MovementPaths({ movement, video }: { movement: PlayerMovement[]; video: Video }) {
  const width = video.width || 1920;
  const height = video.height || 1080;

  return (
    <Card title="Movement paths" subtitle="Each tracked player's route through the frame">
      <div className="overflow-hidden rounded-lg border border-ground-line">
        <svg viewBox={`0 0 ${width} ${height}`} className="block w-full" role="img" aria-label="Player movement paths">
          <rect width={width} height={height} fill="#0f172a" />
          {movement.map((player) => {
            if (player.positions.length < 2) return null;
            const colour = colourFor(player.label);
            return (
              <g key={player.track_id}>
                <polyline
                  points={player.positions.map(([x, y]) => `${x},${y}`).join(" ")}
                  fill="none"
                  stroke={colour}
                  strokeWidth={3}
                  strokeOpacity={0.7}
                  strokeLinejoin="round"
                />
                <circle
                  cx={player.average_position[0]}
                  cy={player.average_position[1]}
                  r={10}
                  fill={colour}
                />
              </g>
            );
          })}
        </svg>
      </div>

      <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1.5 text-[11px] text-slate-400">
        {movement.map((player) => (
          <span key={player.track_id} className="flex items-center gap-1.5">
            <span
              className="h-2.5 w-2.5 rounded-full"
              style={{ background: colourFor(player.label) }}
            />
            {player.display_name} · <EstimateValue estimate={player.distance} showBadge={false} />
          </span>
        ))}
      </div>
    </Card>
  );
}
