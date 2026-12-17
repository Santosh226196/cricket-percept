"use client";

import { useState } from "react";

import { api } from "@/lib/api";
import { useAsync } from "@/lib/hooks";
import type { Comparison, ComparisonRow } from "@/lib/types";

import { Badge, Button, Card, Caveat, EmptyState, ErrorState, Spinner, Table } from "./ui";

/**
 * Side-by-side comparison of analysed videos (spec section 56).
 *
 * The interesting part is what the table refuses to do. A metric that needs
 * runs is marked incomparable rather than compared on nulls, and a metric
 * where "higher" is not "better" — attacking shot share, for instance — is
 * shown without a winner, because declaring one would be a judgement the data
 * cannot support.
 */
export function PlayerComparison() {
  const videos = useAsync(() => api.listVideos(200), []);
  const [selected, setSelected] = useState<string[]>([]);
  const [result, setResult] = useState<Comparison | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const analysed = (videos.data?.videos ?? []).filter((video) => video.status === "analysed");

  const toggle = (id: string) => {
    setSelected((current) =>
      current.includes(id)
        ? current.filter((value) => value !== id)
        : current.length >= 4
          ? current
          : [...current, id],
    );
  };

  const run = async () => {
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const labels = selected.map(
        (id) =>
          analysed.find((video) => video.id === id)?.original_name ?? id.slice(0, 8),
      );
      setResult(await api.compare(selected, labels));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <Card
      title="Compare videos"
      subtitle="Pick two to four analysed videos to compare batting profiles"
      action={
        <Button disabled={selected.length < 2 || loading} onClick={run}>
          {loading ? "Comparing…" : `Compare ${selected.length || ""}`}
        </Button>
      }
    >
      {videos.loading ? (
        <Spinner />
      ) : analysed.length < 2 ? (
        <EmptyState
          title="Not enough analysed videos"
          reason="Comparison needs at least two videos that have completed analysis."
        />
      ) : (
        <div className="flex flex-wrap gap-2">
          {analysed.map((video) => {
            const active = selected.includes(video.id);
            return (
              <button
                key={video.id}
                type="button"
                onClick={() => toggle(video.id)}
                className={[
                  "rounded-lg border px-3 py-1.5 text-xs transition-colors",
                  active
                    ? "border-pitch bg-pitch/10 text-pitch"
                    : "border-ground-line bg-ground-soft text-slate-300 hover:border-slate-500",
                ].join(" ")}
              >
                {video.original_name || video.filename}
              </button>
            );
          })}
        </div>
      )}

      {error && <ErrorState message={error} />}

      {result && <ComparisonTable comparison={result} />}
    </Card>
  );
}

function ComparisonTable({ comparison }: { comparison: Comparison }) {
  if (comparison.available === false) {
    return <EmptyState title="Cannot compare" reason={comparison.reason} />;
  }

  const rows = (comparison.rows ?? []) as ComparisonRow[];
  const names = comparison.players ?? Object.keys(rows[0]?.values ?? {});

  return (
    <div className="mt-5">
      <Table head={["Metric", ...names]}>
        {rows.map((row) => {
          const values = names.map((name) => row.values[name]);
          const comparable = row.comparable !== false;
          const numeric = values.filter(
            (value): value is number => typeof value === "number",
          );
          const best =
            comparable && row.higher_is_better !== null && numeric.length === names.length
              ? row.higher_is_better
                ? Math.max(...numeric)
                : Math.min(...numeric)
              : null;

          return (
            <tr key={row.metric} className="align-top hover:bg-ground-soft/40">
              <td className="px-3 py-2">
                <span className="font-medium text-slate-200">{row.metric}</span>
                {!comparable && (
                  <Badge tone="estimate" title={row.note ?? undefined}>
                    not comparable
                  </Badge>
                )}
                {row.note && (
                  <p className="mt-1 max-w-xs text-[11px] leading-snug text-slate-500">
                    {row.note}
                  </p>
                )}
              </td>
              {names.map((name) => {
                const value = row.values[name];
                const isBest = best !== null && value === best;
                return (
                  <td
                    key={name}
                    className={[
                      "px-3 py-2 tabular-nums",
                      value === null || value === undefined
                        ? "text-slate-600"
                        : isBest
                          ? "font-semibold text-bat"
                          : "text-slate-300",
                    ].join(" ")}
                  >
                    {value === null || value === undefined ? "—" : value}
                    {row.unit && value !== null && value !== undefined ? row.unit : ""}
                  </td>
                );
              })}
            </tr>
          );
        })}
      </Table>

      <Caveat>
        Rows are highlighted only where "higher" genuinely means "better". Shot shares and
        attacking percentages describe how someone bats, not how well.
      </Caveat>
    </div>
  );
}
