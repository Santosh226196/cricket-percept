"use client";

import { api } from "@/lib/api";
import { formatDuration, formatNumber, titleCase } from "@/lib/format";
import type { Analytics, Job, Statistics } from "@/lib/types";

import { Badge, Card, Caveat, EmptyState, Table } from "../ui";

/**
 * Statistical analysis, provenance and downloadable artefacts.
 *
 * Spec section 52 asks for real questions — "does ball speed affect shot
 * type?" — and the honest answer on a short clip is usually "not enough data".
 * The statistics layer says so explicitly, and this panel renders that answer
 * as prominently as it would render a significant result.
 */
export function ReportsPanel({
  videoId,
  analytics,
  job,
}: {
  videoId: string;
  analytics: Analytics;
  job: Job | null;
}) {
  const statistics = analytics.statistics as Statistics;
  const exploratory = statistics?.exploratory ?? {};
  const tests = statistics?.tests ?? [];

  const artefacts = Object.entries(job?.artefacts ?? {});
  const charts = artefacts.filter(([key]) => key.startsWith("chart_"));
  const files = artefacts.filter(([key]) => !key.startsWith("chart_"));

  return (
    <div className="space-y-6">
      <Card
        title="Exploratory analysis"
        subtitle="Spec section 52 — the structured dataset this video produced"
      >
        {Object.keys(exploratory).length === 0 ? (
          <EmptyState title="No statistical analysis" reason="No deliveries were extracted." />
        ) : (
          <>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <Coverage label="Deliveries" value={exploratory.n_deliveries} />
              <Coverage
                label="With a shot"
                value={exploratory.n_with_shot}
                of={exploratory.n_deliveries}
              />
              <Coverage
                label="With runs"
                value={exploratory.n_with_runs}
                of={exploratory.n_deliveries}
              />
              <Coverage
                label="With speed"
                value={exploratory.n_with_speed}
                of={exploratory.n_deliveries}
              />
            </div>

            {exploratory.speed && (
              <div className="mt-4 rounded-lg border border-ground-line bg-ground-soft/40 p-4">
                <p className="flex items-center gap-2 text-xs font-medium uppercase tracking-wide text-slate-400">
                  Speed distribution
                  {!exploratory.speed.calibrated && <Badge tone="estimate">image-plane</Badge>}
                </p>
                <div className="mt-2 flex flex-wrap gap-x-6 gap-y-1 text-sm tabular-nums text-slate-300">
                  {["mean", "median", "min", "max", "std"].map((key) =>
                    exploratory.speed[key] !== undefined ? (
                      <span key={key}>
                        <span className="text-slate-500">{key}</span>{" "}
                        {formatNumber(exploratory.speed[key], 1)} {exploratory.speed.unit}
                      </span>
                    ) : null,
                  )}
                </div>
              </div>
            )}

            {exploratory.runs_by_shot && (
              <div className="mt-4">
                <p className="mb-2 text-xs font-medium uppercase tracking-wide text-slate-400">
                  Runs by shot
                </p>
                <Table head={["Shot", "Balls", "Mean runs", "Total", "Boundary %"]}>
                  {Object.entries(exploratory.runs_by_shot).map(
                    ([shot, stats]: [string, any]) => (
                      <tr key={shot}>
                        <td className="px-3 py-2 text-slate-200">{titleCase(shot)}</td>
                        <td className="px-3 py-2 tabular-nums text-slate-400">{stats.n}</td>
                        <td className="px-3 py-2 tabular-nums text-slate-300">{stats.mean}</td>
                        <td className="px-3 py-2 tabular-nums text-slate-400">{stats.total}</td>
                        <td className="px-3 py-2 tabular-nums text-slate-400">
                          {stats.boundary_pct}%
                        </td>
                      </tr>
                    ),
                  )}
                </Table>
              </div>
            )}
          </>
        )}
      </Card>

      <Card
        title="Hypothesis tests"
        subtitle="Questions the delivery table can be asked, and whether it has enough data to answer them"
      >
        {tests.length === 0 ? (
          <EmptyState title="No tests run" reason="There were no deliveries to analyse." />
        ) : (
          <ul className="space-y-3">
            {tests.map((test, index) => {
              // `valid === false` means the test could not be run, and a null
              // `significant` means the same thing from the other direction.
              // Neither is a null *result*, and neither may render as one:
              // "not significant" asserts that the test ran and found nothing.
              const unavailable = test.valid === false || test.significant == null;
              return (
                <li
                  key={index}
                  className="rounded-lg border border-ground-line bg-ground-soft/40 px-4 py-3"
                >
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-medium text-slate-200">
                      {test.question ?? test.name}
                    </span>
                    {unavailable ? (
                      <Badge>insufficient data</Badge>
                    ) : test.significant ? (
                      <Badge tone="good">significant</Badge>
                    ) : (
                      <Badge tone="neutral">not significant</Badge>
                    )}
                  </div>

                  {unavailable ? (
                    <p className="mt-1.5 text-xs leading-relaxed text-slate-500">
                      {test.conclusion}
                    </p>
                  ) : (
                    <>
                      <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                        {test.conclusion}
                      </p>
                      <p className="mt-1 text-[11px] tabular-nums text-slate-600">
                        {test.name}
                        {test.statistic !== null && test.statistic !== undefined && (
                          <> · statistic {formatNumber(test.statistic, 3)}</>
                        )}
                        {test.p_value !== null && test.p_value !== undefined && (
                          <> · p = {formatNumber(test.p_value, 4)}</>
                        )}
                      </p>
                    </>
                  )}
                </li>
              );
            })}
          </ul>
        )}

        <Caveat>
          A single short clip yields very few deliveries. Treat any result here as exploratory
          until it holds across several videos.
        </Caveat>
      </Card>

      {charts.length > 0 && (
        <Card title="Generated charts" subtitle="Rendered server-side during the analysis run">
          {/* The charts are matplotlib renders with very different aspect
              ratios — a portrait pitch map beside a squat bar chart — so the
              row must not stretch the short one's frame to the tall one's
              height. */}
          <div className="grid items-start gap-4 sm:grid-cols-2">
            {charts.map(([key, path]) => {
              const name = path.split(/[\\/]/).pop() ?? "";
              return (
                <figure key={key} className="overflow-hidden rounded-lg border border-ground-line">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={api.artefactUrl(videoId, `charts/${name}`)}
                    alt={titleCase(key.replace("chart_", ""))}
                    className="block w-full bg-ground-soft"
                    loading="lazy"
                  />
                  <figcaption className="border-t border-ground-line px-3 py-2 text-[11px] text-slate-400">
                    {titleCase(key.replace("chart_", ""))}
                  </figcaption>
                </figure>
              );
            })}
          </div>
        </Card>
      )}

      {files.length > 0 && (
        <Card
          title="Download the data"
          subtitle="The structured outputs, for analysis outside this dashboard"
        >
          <ul className="flex flex-wrap gap-2">
            {files.map(([key, path]) => {
              const name = path.split(/[\\/]/).pop() ?? "";
              return (
                <li key={key}>
                  <a
                    href={api.artefactUrl(videoId, name)}
                    download
                    className="inline-flex items-center gap-2 rounded-lg border border-ground-line bg-ground-soft px-3 py-2 text-xs text-slate-200 hover:border-slate-500"
                  >
                    <span aria-hidden>⤓</span>
                    {name}
                  </a>
                </li>
              );
            })}
          </ul>
        </Card>
      )}

      {job && <Provenance job={job} />}
    </div>
  );
}

function Coverage({
  label,
  value,
  of,
}: {
  label: string;
  value: number | undefined;
  of?: number;
}) {
  const pct = of && of > 0 && value !== undefined ? (value / of) * 100 : null;
  return (
    <div className="rounded-lg border border-ground-line bg-ground-soft/60 px-4 py-3">
      <p className="text-[11px] font-medium uppercase tracking-wide text-slate-400">{label}</p>
      <p className="mt-1 text-xl font-semibold tabular-nums text-white">{value ?? 0}</p>
      {pct !== null && (
        <p className="mt-1 text-[11px] text-slate-500">{pct.toFixed(0)}% of deliveries</p>
      )}
    </div>
  );
}

/**
 * Which models produced this result.
 *
 * Two runs of the same video can differ because a detector was trained in
 * between; without this block a reader cannot tell which result they are
 * looking at.
 */
function Provenance({ job }: { job: Job }) {
  const stages = job.stages ?? {};
  const timings = job.timings ?? {};

  return (
    <Card
      title="How this result was produced"
      subtitle="What actually ran, with which models"
    >
      <Table head={["Stage", "State", "Detail"]}>
        {Object.entries(stages).map(([name, detail]: [string, any]) => {
          const enabled = detail?.enabled !== false && detail?.available !== false;
          return (
            <tr key={name}>
              <td className="px-3 py-2 font-medium text-slate-200">{titleCase(name)}</td>
              <td className="px-3 py-2">
                {enabled ? <Badge tone="good">ran</Badge> : <Badge>skipped</Badge>}
              </td>
              {/*
                The note *and* the numbers. A stage that carries a note used to
                show only the note, which hid the counts on exactly the stages
                that have most to say: "Trained cricket shot classifier" instead
                of how many windows it was given and where they came from.
              */}
              <td className="px-3 py-2 text-xs leading-relaxed text-slate-400">
                {[detail?.note ?? detail?.reason, summarise(detail)]
                  .filter(Boolean)
                  .join(" · ")}
              </td>
            </tr>
          );
        })}
      </Table>

      <div className="mt-4 flex flex-wrap gap-x-5 gap-y-1 text-[11px] tabular-nums text-slate-500">
        {Object.entries(timings).map(([stage, seconds]) => (
          <span key={stage}>
            {titleCase(stage)} {formatDuration(seconds)}
          </span>
        ))}
      </div>
    </Card>
  );
}

function summarise(detail: unknown): string {
  if (!detail || typeof detail !== "object") return "";
  return Object.entries(detail as Record<string, unknown>)
    .filter(
      ([key, value]) =>
        !["enabled", "available", "note", "reason", "assignments", "classes"].includes(key) &&
        (typeof value === "string" || typeof value === "number" || typeof value === "boolean"),
    )
    .slice(0, 4)
    .map(([key, value]) => `${key.replace(/_/g, " ")}: ${value}`)
    .join(" · ");
}
