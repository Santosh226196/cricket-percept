"use client";

import clsx from "clsx";
import { useRouter } from "next/navigation";
import { useCallback, useRef, useState } from "react";

import { api } from "@/lib/api";
import type { AnalyseRequest, Video } from "@/lib/types";

import { Button, Caveat, ProgressBar } from "./ui";

const ACCEPTED = [".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"];

type Phase = "idle" | "uploading" | "queuing" | "done" | "error";

/**
 * Upload a video and immediately queue its analysis.
 *
 * The two steps are separate API calls but one user intention, so they are one
 * control here — landing on an uploaded-but-unanalysed video with a second
 * button to press is a needless step.
 */
export function Upload({ onUploaded }: { onUploaded?: (video: Video) => void }) {
  const router = useRouter();
  const inputRef = useRef<HTMLInputElement>(null);

  const [phase, setPhase] = useState<Phase>("idle");
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [options, setOptions] = useState<AnalyseRequest>({
    frame_skip: 1,
    write_video: true,
    enable_pose: true,
    enable_shots: true,
    enable_events: true,
  });
  const [previewOnly, setPreviewOnly] = useState(false);

  const handleFile = useCallback(
    async (file: File) => {
      setError(null);
      setProgress(0);
      setPhase("uploading");

      try {
        const video = await api.uploadVideo(file, setProgress);
        setPhase("queuing");

        // A preview run caps the work so a first-time user sees a result in
        // under a minute rather than waiting out a full match.
        await api.analyse(video.id, {
          ...options,
          max_frames: previewOnly ? 450 : null,
        });

        setPhase("done");
        onUploaded?.(video);
        router.push(`/videos/${video.id}`);
      } catch (err) {
        setPhase("error");
        setError(err instanceof Error ? err.message : String(err));
      }
    },
    [options, previewOnly, onUploaded, router],
  );

  const busy = phase === "uploading" || phase === "queuing";

  return (
    <div className="space-y-4">
      <div
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          const file = event.dataTransfer.files?.[0];
          if (file && !busy) void handleFile(file);
        }}
        className={clsx(
          "rounded-xl border-2 border-dashed px-6 py-10 text-center transition-colors",
          dragging
            ? "border-pitch bg-pitch/5"
            : "border-ground-line bg-ground-soft/40 hover:border-slate-600",
        )}
      >
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPTED.join(",")}
          className="hidden"
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) void handleFile(file);
            event.target.value = "";
          }}
        />

        {busy ? (
          <div className="mx-auto max-w-sm space-y-3">
            <p className="text-sm text-slate-300">
              {phase === "uploading"
                ? `Uploading… ${Math.round(progress * 100)}%`
                : "Queuing analysis…"}
            </p>
            <ProgressBar value={phase === "uploading" ? progress : 1} />
          </div>
        ) : (
          <>
            <p className="text-3xl" aria-hidden>
              🎥
            </p>
            <p className="mt-3 text-sm font-medium text-slate-200">
              Drop a cricket video here
            </p>
            <p className="mt-1 text-xs text-slate-500">
              {ACCEPTED.join("  ·  ")} — analysis starts automatically
            </p>
            <Button className="mt-4" onClick={() => inputRef.current?.click()}>
              Choose a file
            </Button>
          </>
        )}
      </div>

      {error && (
        <Caveat tone="warn">
          Upload failed: {error}
        </Caveat>
      )}

      <fieldset className="grid gap-2 sm:grid-cols-2" disabled={busy}>
        <legend className="sr-only">Analysis options</legend>
        <Toggle
          label="Quick preview (first 15 s)"
          hint="Runs every stage on a short window so you see results fast."
          checked={previewOnly}
          onChange={setPreviewOnly}
        />
        <Toggle
          label="Render annotated video"
          hint="Second pass that draws boxes, ball trail and pose onto the footage."
          checked={options.write_video ?? true}
          onChange={(value) => setOptions((o) => ({ ...o, write_video: value }))}
        />
        <Toggle
          label="Pose estimation"
          hint="Keypoints and batting technique features."
          checked={options.enable_pose ?? true}
          onChange={(value) => setOptions((o) => ({ ...o, enable_pose: value }))}
        />
        <Toggle
          label="Shot classification"
          hint="Skipped automatically if no shot model is trained."
          checked={options.enable_shots ?? true}
          onChange={(value) => setOptions((o) => ({ ...o, enable_shots: value }))}
        />
      </fieldset>
    </div>
  );
}

function Toggle({
  label,
  hint,
  checked,
  onChange,
}: {
  label: string;
  hint: string;
  checked: boolean;
  onChange: (value: boolean) => void;
}) {
  return (
    <label className="flex cursor-pointer items-start gap-3 rounded-lg border border-ground-line bg-ground-soft/40 px-3 py-2.5">
      <input
        type="checkbox"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
        className="mt-0.5 h-4 w-4 shrink-0 accent-pitch"
      />
      <span>
        <span className="block text-xs font-medium text-slate-200">{label}</span>
        <span className="mt-0.5 block text-[11px] leading-snug text-slate-500">{hint}</span>
      </span>
    </label>
  );
}
