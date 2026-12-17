"use client";

import Link from "next/link";

import { api } from "@/lib/api";
import { useAsync } from "@/lib/hooks";
import { formatBytes, formatDuration, formatRelative } from "@/lib/format";
import type { Video } from "@/lib/types";

import { Button, EmptyState, ErrorState, Spinner, StatusPill, Table } from "./ui";

export function VideoList({ limit = 50 }: { limit?: number }) {
  const { data, error, loading, reload } = useAsync(() => api.listVideos(limit), [limit]);

  if (loading) return <Spinner label="Loading videos…" />;
  if (error) return <ErrorState message={error} onRetry={reload} />;
  if (!data || data.videos.length === 0) {
    return (
      <EmptyState
        title="No videos yet"
        reason="Upload a cricket video to run the detection, tracking, ball-trajectory and analytics pipeline over it."
        action={
          <Link href="/">
            <Button>Upload a video</Button>
          </Link>
        }
      />
    );
  }

  return (
    <Table head={["Video", "Status", "Duration", "Resolution", "Size", "Uploaded", ""]}>
      {data.videos.map((video) => (
        <Row key={video.id} video={video} onDeleted={reload} />
      ))}
    </Table>
  );
}

function Row({ video, onDeleted }: { video: Video; onDeleted: () => void }) {
  return (
    <tr className="hover:bg-ground-soft/40">
      <td className="px-3 py-2.5">
        <Link
          href={`/videos/${video.id}`}
          className="font-medium text-slate-100 hover:text-pitch"
        >
          {video.original_name || video.filename}
        </Link>
        {video.notes && (
          <p className="mt-0.5 text-[11px] text-estimate">{video.notes}</p>
        )}
      </td>
      <td className="px-3 py-2.5">
        <StatusPill status={video.status} />
      </td>
      <td className="px-3 py-2.5 tabular-nums text-slate-300">
        {formatDuration(video.duration)}
      </td>
      <td className="px-3 py-2.5 tabular-nums text-slate-400">
        {video.width > 0 ? `${video.width}×${video.height}` : "—"}
        {video.fps > 0 && (
          <span className="ml-1 text-slate-600">@{video.fps.toFixed(0)}fps</span>
        )}
      </td>
      <td className="px-3 py-2.5 tabular-nums text-slate-400">
        {formatBytes(video.size_bytes)}
      </td>
      <td className="px-3 py-2.5 text-slate-400">{formatRelative(video.uploaded_at)}</td>
      <td className="px-3 py-2.5 text-right">
        <Button
          variant="ghost"
          className="text-xs text-slate-500 hover:text-alert"
          onClick={async () => {
            // Deleting removes the source file and every derived artefact, so
            // it is worth one confirmation.
            if (!window.confirm(`Delete "${video.original_name}" and all its results?`)) {
              return;
            }
            await api.deleteVideo(video.id);
            onDeleted();
          }}
        >
          Delete
        </Button>
      </td>
    </tr>
  );
}
