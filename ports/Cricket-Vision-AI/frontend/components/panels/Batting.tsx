"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { CHART_PALETTE, formatPercent, titleCase } from "@/lib/format";
import type { BattingSummary, ShotTimelineEntry, TechniqueScore } from "@/lib/types";

import { Badge, Card, Caveat, EmptyState, Metric, Table } from "../ui";
import { axisProps, gridProps, tooltipProps } from "./chartTheme";

const RUNS_UNAVAILABLE =
  "Needs ball-by-ball run data. Add runs on the Deliveries tab — this system never infers runs from video.";

export function BattingPanel({
  batting,
  timeline,
  technique,
}: {
  batting: BattingSummary | Record<string, never>;
  timeline: ShotTimelineEntry[];
  technique: TechniqueScore | Record<string, never>;
}) {
  const summary = batting as BattingSummary;

  if (!summary || summary.shots_classified === undefined) {
    return (
      <EmptyState
        title="No batting analytics"
        reason="This video has not produced a batting summary yet."
      />
    );
  }

  const distribution = Object.entries(summary.shot_distribution ?? {}).map(
    ([name, share], index) => ({
      name,
      share,
      fill: CHART_PALETTE[index % CHART_PALETTE.length],
    }),
  );

  return (
    <div className="space-y-6">
      <Card title={summary.label || "Batting"} subtitle="Spec sections 34-36">
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          <Metric label="Balls faced" value={summary.balls_faced} />
          <Metric label="Shots classified" value={summary.shots_classified} />
          <Metric
            label="Runs"
            value={summary.runs}
            unavailable={summary.runs_available ? undefined : RUNS_UNAVAILABLE}
          />
          <Metric
            label="Strike rate"
            value={summary.strike_rate}
            unavailable={summary.runs_available ? undefined : RUNS_UNAVAILABLE}
            hint={
              summary.runs_available && summary.runs_coverage_pct < 100
                ? `From ${formatPercent(summary.runs_coverage_pct, 0)} of deliveries`
                : undefined
            }
          />
          <Metric
            label="Fours"
            value={summary.fours}
            unavailable={summary.runs_available ? undefined : RUNS_UNAVAILABLE}
          />
          <Metric
            label="Sixes"
            value={summary.sixes}
            unavailable={summary.runs_available ? undefined : RUNS_UNAVAILABLE}
          />
          <Metric
            label="Attacking shots"
            value={formatPercent(summary.attacking_shot_pct)}
            hint="Describes intent, not quality"
          />
          <Metric
            label="Mean shot confidence"
            value={formatPercent((summary.mean_shot_confidence ?? 0) * 100)}
            tone={summary.mean_shot_confidence > 0.6 ? "default" : "estimate"}
          />
        </div>

        {summary.note && <Caveat>{summary.note}</Caveat>}
      </Card>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card title="Shot distribution" subtitle="Share of classified shots">
          {distribution.length === 0 ? (
            <EmptyState
              title="No shots classified"
              reason="Either no shot classifier is trained, or no candidate windows were found in this video."
            />
          ) : (
            <ResponsiveContainer width="100%" height={280}>
              <BarChart data={distribution} layout="vertical" margin={{ left: 16, right: 24 }}>
                <CartesianGrid {...gridProps} horizontal={false} />
                <XAxis type="number" unit="%" {...axisProps} />
                <YAxis type="category" dataKey="name" width={110} {...axisProps} />
                <Tooltip
                  {...tooltipProps}
                  formatter={(value: number) => [`${value.toFixed(1)}%`, "Share"]}
                />
                <Bar dataKey="share" radius={[0, 4, 4, 0]}>
                  {distribution.map((entry) => (
                    <Cell key={entry.name} fill={entry.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          )}
        </Card>

        <TechniqueCard technique={technique as TechniqueScore} />
      </div>

      <Card
        title="Shot effectiveness"
        subtitle="Spec section 36 — run-based columns appear once runs are supplied"
      >
        {(summary.shot_stats ?? []).length === 0 ? (
          <EmptyState title="No shots to summarise" />
        ) : (
          <Table
            head={["Shot", "Count", "Share", "Confidence", "Avg runs", "Boundary %", "Dot %"]}
          >
            {summary.shot_stats.map((stat) => (
              <tr key={stat.shot_type} className="hover:bg-ground-soft/40">
                <td className="px-3 py-2 font-medium text-slate-200">{stat.display_name}</td>
                <td className="px-3 py-2 tabular-nums text-slate-300">{stat.count}</td>
                <td className="px-3 py-2 tabular-nums text-slate-300">
                  {formatPercent(stat.share_pct)}
                </td>
                <td className="px-3 py-2 tabular-nums text-slate-400">
                  {formatPercent(stat.mean_confidence * 100, 0)}
                </td>
                <RunCell value={stat.average_runs} available={stat.runs_available} digits={2} />
                <RunCell value={stat.boundary_pct} available={stat.runs_available} suffix="%" />
                <RunCell value={stat.dot_ball_pct} available={stat.runs_available} suffix="%" />
              </tr>
            ))}
          </Table>
        )}
      </Card>

      {timeline.length > 0 && <ShotTimeline timeline={timeline} />}
    </div>
  );
}

function RunCell({
  value,
  available,
  suffix = "",
  digits = 1,
}: {
  value: number | null;
  available: boolean;
  suffix?: string;
  digits?: number;
}) {
  if (!available || value === null) {
    return (
      <td className="px-3 py-2 text-slate-600" title={RUNS_UNAVAILABLE}>
        —
      </td>
    );
  }
  return (
    <td className="px-3 py-2 tabular-nums text-slate-200">
      {value.toFixed(digits)}
      {suffix}
    </td>
  );
}

function TechniqueCard({ technique }: { technique: TechniqueScore }) {
  if (!technique?.available) {
    return (
      <Card title="Batting technique" subtitle="Spec section 55 — prototype">
        <EmptyState
          title="No technique score"
          reason={
            technique?.reason ??
            "Pose quality was insufficient to compute technique features from this footage."
          }
        />
      </Card>
    );
  }

  const components = Object.entries(technique.components ?? {}).map(([key, value]) => ({
    axis: titleCase(key),
    score: value,
  }));

  return (
    <Card
      title="Batting technique"
      subtitle="Prototype heuristic, not a coaching verdict"
      action={<Badge tone="estimate">unvalidated</Badge>}
    >
      <div className="flex items-baseline gap-3">
        <span className="text-3xl font-semibold tabular-nums text-estimate">
          {technique.overall?.toFixed(1)}
        </span>
        <span className="text-xs text-slate-500">
          overall · pose confidence {formatPercent((technique.confidence ?? 0) * 100, 0)}
        </span>
      </div>

      {components.length >= 3 && (
        <ResponsiveContainer width="100%" height={230}>
          <RadarChart data={components} outerRadius="72%">
            <PolarGrid stroke="#1e293b" />
            <PolarAngleAxis dataKey="axis" tick={{ fill: "#94a3b8", fontSize: 11 }} />
            <PolarRadiusAxis domain={[0, 100]} tick={{ fill: "#475569", fontSize: 10 }} />
            <Radar dataKey="score" stroke="#f59e0b" fill="#f59e0b" fillOpacity={0.25} />
            <Tooltip {...tooltipProps} />
          </RadarChart>
        </ResponsiveContainer>
      )}

      <Caveat tone="warn">{technique.note}</Caveat>
    </Card>
  );
}

function ShotTimeline({ timeline }: { timeline: ShotTimelineEntry[] }) {
  const data = timeline.map((entry) => ({
    time: entry.time,
    confidence: entry.confidence * 100,
    shot: entry.shot,
    attacking: entry.attacking,
  }));

  return (
    <Card
      title="Shot timeline"
      subtitle="Every classified shot in order, coloured by intent. Height is classifier confidence."
    >
      <ResponsiveContainer width="100%" height={220}>
        <BarChart data={data} margin={{ left: 8, right: 16 }}>
          <CartesianGrid {...gridProps} vertical={false} />
          <XAxis
            dataKey="time"
            unit="s"
            {...axisProps}
            tickFormatter={(value: number) => value.toFixed(0)}
          />
          <YAxis domain={[0, 100]} unit="%" {...axisProps} />
          <Tooltip
            {...tooltipProps}
            formatter={(value: number, _name, entry: any) => [
              `${value.toFixed(1)}%`,
              entry?.payload?.shot ?? "Shot",
            ]}
            labelFormatter={(value: number) => `t = ${Number(value).toFixed(1)}s`}
          />
          <Legend
            wrapperStyle={{ fontSize: 11, color: "#94a3b8" }}
            payload={[
              { value: "Attacking", type: "square", color: "#34d399", id: "a" },
              { value: "Defensive", type: "square", color: "#38bdf8", id: "d" },
            ]}
          />
          <Bar dataKey="confidence" radius={[3, 3, 0, 0]}>
            {data.map((entry, index) => (
              <Cell key={index} fill={entry.attacking ? "#34d399" : "#38bdf8"} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </Card>
  );
}
