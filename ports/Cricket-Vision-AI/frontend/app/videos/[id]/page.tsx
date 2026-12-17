"use client";

import clsx from "clsx";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useMemo } from "react";

import { JobProgress } from "@/components/JobProgress";
import { VideoPlayer } from "@/components/VideoPlayer";
import { BallTrackingPanel } from "@/components/panels/BallTracking";
import { BattingPanel } from "@/components/panels/Batting";
import { BowlingPanel } from "@/components/panels/Bowling";
import { DeliveriesPanel } from "@/components/panels/Deliveries";
import { PlayerTrackingPanel } from "@/components/panels/PlayerTracking";
import { ReportsPanel } from "@/components/panels/Reports";
import {
  Badge,
  Card,
  Caveat,
  EmptyState,
  ErrorState,
  Metric,
  Spinner,
  StatusPill,
} from "@/components/ui";
import { api, orNull } from "@/lib/api";
import { formatDuration, formatPercent } from "@/lib/format";
import { useAsync, useJobProgress, useLocalState } from "@/lib/hooks";
import type { Analytics, BattingSummary, BowlingSummary } from "@/lib/types";

const TABS = [
  { id: "video", label: "Video" },
  { id: "batting", label: "Batting" },
  { id: "bowling", label: "Bowling" },
  { id: "ball", label: "Ball tracking" },
  { id: "players", label: "Player tracking" },
  { id: "deliveries", label: "Deliveries" },
  { id: "reports", label: "Reports" },
] as const;

type TabId = (typeof TABS)[number]["id"];

export default function VideoPage() {
  const params = useParams<{ id: string }>();
  const videoId = params.id;

  const [tab, setTab] = useLocalState<TabId>("cv:video-tab", "video");

  const video = useAsync(() => api.getVideo(videoId), [videoId]);
  const initialStatus = useAsync(() => api.status(videoId), [videoId]);

  /**
   * Everything the panels need, in one request batch.
   *
   * Fetched together rather than per-tab so switching tabs is instant — the
   * payloads are small next to the video itself, and a spinner on every tab
   * click would make the dashboard feel broken.
   */
  const results = useAsync(
    async () => {
      const [analytics, tracks, ball, shots, deliveries, detections, jobs] = await Promise.all([
        orNull(api.analytics(videoId)),
        api.tracking(videoId),
        api.ball(videoId),
        api.shots(videoId),
        api.deliveries(videoId),
        orNull(api.detections(videoId, undefined, 8000)),
        api.jobs(videoId),
      ]);
      return { analytics, tracks, ball, shots, deliveries, detections, jobs };
    },
    [videoId],
  );

  const reloadAll = useCallback(() => {
    video.reload();
    initialStatus.reload();
    results.reload();
  }, [video, initialStatus, results]);

  const { status, live } = useJobProgress(videoId, initialStatus.data, {
    onComplete: reloadAll,
  });

  const latestJob = useMemo(() => results.data?.jobs?.[0] ?? null, [results.data]);
  const analytics = results.data?.analytics ?? null;

  if (video.loading) return <Spinner label="Loading video…" />;
  if (video.error) return <ErrorState message={video.error} onRetry={video.reload} />;
  if (!video.data) {
    return (
      <EmptyState
        title="Video not found"
        reason="It may have been deleted."
        action={
          <Link href="/videos" className="text-sm text-pitch hover:underline">
            Back to videos
          </Link>
        }
      />
    );
  }

  const meta = video.data;
  const analysed = Boolean(analytics);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <Link href="/videos" className="text-xs text-slate-500 hover:text-slate-300">
            ← All videos
          </Link>
          <h1 className="mt-1 text-2xl font-semibold text-white">
            {meta.original_name || meta.filename}
          </h1>
          <p className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-500">
            <StatusPill status={meta.status} />
            <span className="tabular-nums">{formatDuration(meta.duration)}</span>
            <span className="tabular-nums">
              {meta.width}×{meta.height} @ {meta.fps.toFixed(0)} fps
            </span>
            <span className="tabular-nums">{meta.frame_count.toLocaleString()} frames</span>
            {analytics && !analytics.calibrated && (
              <Badge tone="estimate" title="Speeds and distances are image-plane estimates">
                uncalibrated
              </Badge>
            )}
          </p>
        </div>
      </div>

      <JobProgress videoId={videoId} status={status} live={live} onQueued={reloadAll} />

      {meta.notes && <Caveat tone="warn">{meta.notes}</Caveat>}

      {results.loading ? (
        <Spinner label="Loading analysis…" />
      ) : results.error ? (
        <ErrorState message={results.error} onRetry={results.reload} />
      ) : (
        <>
          {analysed && <Headline analytics={analytics!} />}

          <nav className="flex flex-wrap gap-1 border-b border-ground-line">
            {TABS.map((entry) => (
              <button
                key={entry.id}
                type="button"
                onClick={() => setTab(entry.id)}
                className={clsx(
                  "-mb-px border-b-2 px-3.5 py-2 text-sm transition-colors",
                  tab === entry.id
                    ? "border-pitch text-white"
                    : "border-transparent text-slate-400 hover:text-slate-200",
                )}
              >
                {entry.label}
              </button>
            ))}
          </nav>

          <div className="animate-fade-in">
            {tab === "video" && (
              <VideoPlayer
                video={meta}
                detections={results.data?.detections?.detections ?? []}
                ballTrajectories={analytics?.ball_trajectories ?? []}
                shots={results.data?.shots ?? []}
                hasAnnotated={Boolean(latestJob?.output_video)}
              />
            )}

            {tab !== "video" && !analysed && (
              <EmptyState
                title="Not analysed yet"
                reason="Run the analysis to populate this tab. The video itself is viewable now."
              />
            )}

            {analysed && tab === "batting" && (
              <BattingPanel
                batting={analytics!.batting}
                timeline={analytics!.shot_timeline ?? []}
                technique={analytics!.technique_score}
              />
            )}

            {analysed && tab === "bowling" && <BowlingPanel bowling={analytics!.bowling} />}

            {analysed && tab === "ball" && (
              <BallTrackingPanel
                trajectories={analytics!.ball_trajectories ?? []}
                video={meta}
                stage={latestJob?.stages?.ball ?? null}
              />
            )}

            {analysed && tab === "players" && (
              <PlayerTrackingPanel
                tracks={results.data?.tracks ?? []}
                movement={analytics!.movement ?? []}
                summary={analytics!.movement_summary ?? { n_players: 0 }}
                heatmap={analytics!.movement_heatmap}
                fielding={analytics!.fielding_positions ?? []}
                video={meta}
              />
            )}

            {analysed && tab === "deliveries" && (
              <DeliveriesPanel
                videoId={videoId}
                deliveries={results.data?.deliveries ?? []}
                onChange={reloadAll}
              />
            )}

            {analysed && tab === "reports" && (
              <ReportsPanel videoId={videoId} analytics={analytics!} job={latestJob} />
            )}
          </div>
        </>
      )}
    </div>
  );
}

/** The four numbers worth seeing before choosing a tab. */
function Headline({ analytics }: { analytics: Analytics }) {
  const batting = analytics.batting as BattingSummary;
  const bowling = analytics.bowling as BowlingSummary;
  const trajectories = analytics.ball_trajectories ?? [];

  const meanDetection = trajectories.length
    ? trajectories.reduce((sum, t) => sum + t.detection_rate, 0) / trajectories.length
    : null;

  return (
    <Card>
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        <Metric label="Deliveries" value={bowling.deliveries ?? 0} />
        <Metric
          label="Shots classified"
          value={batting.shots_classified ?? 0}
          hint={
            batting.shots_classified
              ? `${formatPercent((batting.mean_shot_confidence ?? 0) * 100, 0)} mean confidence`
              : "No shot classifier available"
          }
        />
        <Metric
          label="Ball detection rate"
          value={meanDetection === null ? "—" : formatPercent(meanDetection * 100, 0)}
          tone={meanDetection === null ? "default" : meanDetection > 0.6 ? "good" : "estimate"}
          hint="Observed rather than reconstructed"
        />
        <Metric
          label="Runs"
          value={batting.runs}
          unavailable={
            batting.runs_available
              ? undefined
              : "Score the deliveries to unlock run-based analytics"
          }
        />
      </div>
    </Card>
  );
}
