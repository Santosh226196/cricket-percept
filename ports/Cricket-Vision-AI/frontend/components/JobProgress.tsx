"use client";

import { api } from "@/lib/api";
import { formatStage } from "@/lib/format";
import type { AnalyseRequest, JobStatusPayload } from "@/lib/types";

import { Badge, Button, Caveat, ProgressBar } from "./ui";

/**
 * Live analysis state for one video.
 *
 * Shows the named stage rather than an indeterminate spinner, because a full
 * analysis takes minutes and "Reconstructing ball path — 62%" is the
 * difference between waiting and wondering whether it has hung.
 */
export function JobProgress({
  videoId,
  status,
  live,
  onQueued,
}: {
  videoId: string;
  status: JobStatusPayload | null;
  live: boolean;
  onQueued: () => void;
}) {
  if (!status) return null;

  const queue = async (options: AnalyseRequest) => {
    await api.analyse(videoId, options);
    onQueued();
  };

  if (status.status === "not_started") {
    return (
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-ground-line bg-ground-card/60 px-5 py-4">
        <div>
          <p className="text-sm font-medium text-slate-200">Not analysed yet</p>
          <p className="mt-0.5 text-xs text-slate-500">
            Run the pipeline to produce tracking, ball trajectories and analytics.
          </p>
        </div>
        <div className="flex gap-2">
          <Button variant="secondary" onClick={() => queue({ max_frames: 450 })}>
            Quick preview
          </Button>
          <Button onClick={() => queue({})}>Analyse</Button>
        </div>
      </div>
    );
  }

  if (status.status === "failed") {
    return (
      <div className="space-y-3 rounded-xl border border-alert/30 bg-alert/5 px-5 py-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="text-sm font-medium text-alert">Analysis failed</p>
          <Button variant="secondary" onClick={() => queue({})}>
            Retry
          </Button>
        </div>
        {status.error && (
          // The worker records the exception and traceback; showing the first
          // lines beats sending the user to the server logs.
          <pre className="max-h-40 overflow-auto whitespace-pre-wrap rounded-lg bg-ground/70 p-3 text-[11px] leading-relaxed text-slate-400">
            {status.error.split("\n").slice(0, 12).join("\n")}
          </pre>
        )}
      </div>
    );
  }

  if (status.status === "completed") {
    return (
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-ground-line bg-ground-card/60 px-5 py-3">
        <div className="flex items-center gap-2.5">
          <Badge tone="good">Analysis complete</Badge>
          {status.message && (
            <span className="text-xs text-slate-500">{status.message}</span>
          )}
        </div>
        <Button variant="ghost" onClick={() => queue({})}>
          Re-run
        </Button>
      </div>
    );
  }

  // pending or running
  return (
    <div className="space-y-3 rounded-xl border border-pitch/25 bg-pitch/5 px-5 py-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <span className="h-2 w-2 animate-pulse-soft rounded-full bg-pitch" />
          <span className="text-sm font-medium text-slate-100">
            {formatStage(status.stage)}
          </span>
          <span className="tabular-nums text-xs text-slate-400">
            {Math.round(status.progress * 100)}%
          </span>
        </div>
        <Badge tone={live ? "info" : "neutral"}>{live ? "live" : "polling"}</Badge>
      </div>

      <ProgressBar value={status.progress} />

      {status.message && <p className="text-xs text-slate-400">{status.message}</p>}

      {status.status === "pending" && (
        <Caveat>
          Queued behind another run. Analyses are processed one at a time because they
          share a single GPU — running two at once would make both slower.
        </Caveat>
      )}
    </div>
  );
}
