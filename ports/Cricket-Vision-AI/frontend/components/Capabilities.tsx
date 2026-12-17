"use client";

import { api } from "@/lib/api";
import { useAsync } from "@/lib/hooks";
import { titleCase } from "@/lib/format";
import type { Capabilities as CapabilitiesPayload } from "@/lib/types";

import { Badge, Card, ErrorState, Spinner } from "./ui";

const ORDER: (keyof CapabilitiesPayload)[] = [
  "detection",
  "tracking",
  "ball_tracking",
  "pose",
  "shot_classification",
  "events",
  "physical_units",
  "runs_and_scoring",
];

/**
 * What this deployment can actually do right now.
 *
 * Rendered prominently rather than buried in a settings page: a user looking
 * at an empty shot-distribution chart needs to know whether the batsman played
 * no classifiable shots or whether no shot model has been trained. Those are
 * completely different facts and the dashboard must never conflate them.
 */
export function CapabilityGrid({ compact = false }: { compact?: boolean }) {
  const { data, error, loading, reload } = useAsync(() => api.capabilities(), []);

  if (loading) return <Spinner label="Checking capabilities…" />;
  if (error) return <ErrorState message={error} onRetry={reload} />;
  if (!data) return null;

  const entries = ORDER.filter((key) => key in data);
  const shown = compact ? entries.filter((key) => !data[key].available) : entries;

  if (compact && shown.length === 0) {
    return (
      <Card title="Capabilities">
        <p className="text-sm text-bat">Every pipeline stage is available.</p>
      </Card>
    );
  }

  return (
    <Card
      title="Pipeline capabilities"
      subtitle={
        compact
          ? "Stages that are limited or unavailable in this deployment"
          : "What each stage can do with the models currently installed"
      }
    >
      <ul className="space-y-2.5">
        {shown.map((key) => {
          const capability = data[key];
          return (
            <li
              key={key}
              className="rounded-lg border border-ground-line bg-ground-soft/40 px-3.5 py-2.5"
            >
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-sm font-medium text-slate-200">
                  {titleCase(key)}
                </span>
                {capability.available ? (
                  capability.trained === false || capability.mode === "coco_fallback" ? (
                    <Badge tone="estimate">fallback</Badge>
                  ) : (
                    <Badge tone="good">ready</Badge>
                  )
                ) : (
                  <Badge tone="warn">unavailable</Badge>
                )}
                {capability.tracker && <Badge>{capability.tracker}</Badge>}
                {capability.backend && <Badge>{capability.backend}</Badge>}
              </div>
              {capability.note && (
                <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                  {capability.note}
                </p>
              )}
            </li>
          );
        })}
      </ul>
    </Card>
  );
}
