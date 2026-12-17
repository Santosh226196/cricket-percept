"use client";

import { useEffect, useMemo, useRef, useState } from "react";

import { api } from "@/lib/api";
import { colourFor, formatTimecode, titleCase } from "@/lib/format";
import type { BallAnalysis, Detection, Shot, Video } from "@/lib/types";

import { Button } from "./ui";

interface Props {
  video: Video;
  detections: Detection[];
  ballTrajectories: BallAnalysis[];
  shots: Shot[];
  /** True when the pipeline rendered an annotated output video. */
  hasAnnotated: boolean;
}

/**
 * Video with live overlays drawn on a canvas above it.
 *
 * The pipeline can also burn overlays into an output file, and that file is
 * the right thing for sharing a clip. This canvas exists for the opposite
 * case: it draws from the JSON, so the viewer can toggle layers, see the
 * per-frame confidences, and tell a reconstructed ball position from an
 * observed one — none of which survives being baked into pixels.
 */
export function VideoPlayer({
  video,
  detections,
  ballTrajectories,
  shots,
  hasAnnotated,
}: Props) {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const frameRef = useRef<number>(0);

  const [annotated, setAnnotated] = useState(hasAnnotated);
  const [showBoxes, setShowBoxes] = useState(true);
  const [showTrail, setShowTrail] = useState(true);
  const [currentTime, setCurrentTime] = useState(0);
  const [decodeError, setDecodeError] = useState(false);

  const fps = video.fps > 0 ? video.fps : 30;

  // Index detections by frame once: doing this per animation frame would mean
  // a linear scan over tens of thousands of rows sixty times a second.
  const byFrame = useMemo(() => {
    const map = new Map<number, Detection[]>();
    for (const detection of detections) {
      const bucket = map.get(detection.frame);
      if (bucket) bucket.push(detection);
      else map.set(detection.frame, [detection]);
    }
    return map;
  }, [detections]);

  const ballPoints = useMemo(
    () => ballTrajectories.flatMap((trajectory) => trajectory.points),
    [ballTrajectories],
  );

  const currentShot = useMemo(() => {
    const frame = Math.round(currentTime * fps);
    return shots.find((shot) => frame >= shot.start_frame && frame <= shot.end_frame) ?? null;
  }, [shots, currentTime, fps]);

  // --- overlay rendering ----------------------------------------------------
  useEffect(() => {
    const element = videoRef.current;
    const canvas = canvasRef.current;
    if (!element || !canvas) return;

    let raf = 0;

    const draw = () => {
      raf = requestAnimationFrame(draw);

      const context = canvas.getContext("2d");
      if (!context) return;

      // Match the canvas to the source video's pixel geometry so overlay
      // coordinates need no scaling; CSS stretches it to the display size.
      if (canvas.width !== video.width || canvas.height !== video.height) {
        canvas.width = video.width || 1920;
        canvas.height = video.height || 1080;
      }

      context.clearRect(0, 0, canvas.width, canvas.height);

      // The annotated file already has overlays burned in; drawing again on
      // top of it would double every box.
      if (annotated) return;

      const frame = Math.round(element.currentTime * fps);
      frameRef.current = frame;

      if (showTrail && ballPoints.length > 0) {
        drawBallTrail(context, ballPoints, frame);
      }
      if (showBoxes) {
        for (const detection of byFrame.get(frame) ?? []) {
          drawBox(context, detection);
        }
      }
    };

    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [annotated, showBoxes, showTrail, byFrame, ballPoints, fps, video.width, video.height]);

  const seek = (seconds: number) => {
    if (videoRef.current) videoRef.current.currentTime = seconds;
  };

  return (
    <div className="space-y-3">
      <div className="relative overflow-hidden rounded-xl border border-ground-line bg-black">
        <video
          ref={videoRef}
          key={annotated ? "annotated" : "source"}
          src={api.streamUrl(video.id, annotated)}
          controls
          playsInline
          className="block w-full"
          onTimeUpdate={(event) => setCurrentTime(event.currentTarget.currentTime)}
          onLoadedData={() => setDecodeError(false)}
          onError={() => setDecodeError(true)}
        />
        <canvas
          ref={canvasRef}
          className="pointer-events-none absolute inset-0 h-full w-full"
        />

        {/* A codec the browser cannot decode produces a black box and no other
            signal — the element lays out correctly and stays empty, which is
            indistinguishable from a video of black frames. Say so instead. */}
        {decodeError && (
          <div className="absolute inset-0 flex items-center justify-center p-6">
            <div className="max-w-md rounded-lg border border-ground-line bg-ground/95 p-4 text-center">
              <p className="text-sm font-semibold text-white">
                This browser cannot decode this file
              </p>
              <p className="mt-1 text-xs text-slate-400">
                {annotated
                  ? "The rendered output is in a codec your browser does not support."
                  : `The uploaded file is ${video.codec || "in an unknown codec"}, which browsers do not decode.`}{" "}
                Browsers play H.264, VP8/VP9 and AV1 only. The analysis is
                unaffected — every number on the other tabs came from this file.
              </p>
              {!annotated && hasAnnotated && (
                <p className="mt-2 text-xs text-pitch">
                  Switch to “Rendered overlays”, which the pipeline writes as H.264.
                </p>
              )}
            </div>
          </div>
        )}

        {currentShot && (
          <div className="pointer-events-none absolute right-3 top-3 rounded-lg border border-ground-line bg-ground/85 px-3 py-2 backdrop-blur">
            <p className="text-[10px] uppercase tracking-wide text-slate-400">Shot</p>
            <p className="text-sm font-semibold text-white">
              {titleCase(currentShot.shot_type)}
            </p>
            <p className="tabular-nums text-[11px] text-pitch">
              {(currentShot.confidence * 100).toFixed(1)}%
            </p>
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span className="tabular-nums text-slate-500">
          {formatTimecode(currentTime)} · frame {Math.round(currentTime * fps)}
        </span>

        <div className="ml-auto flex flex-wrap items-center gap-2">
          {hasAnnotated && (
            <Button
              variant={annotated ? "primary" : "secondary"}
              className="px-2.5 py-1 text-xs"
              onClick={() => {
                setDecodeError(false);
                setAnnotated((value) => !value);
              }}
              title="Switch between the rendered output video and live overlays drawn from the analysis data"
            >
              {annotated ? "Rendered overlays" : "Live overlays"}
            </Button>
          )}
          {!annotated && (
            <>
              <LayerToggle label="Boxes" checked={showBoxes} onChange={setShowBoxes} />
              <LayerToggle label="Ball trail" checked={showTrail} onChange={setShowTrail} />
            </>
          )}
        </div>
      </div>

      {shots.length > 0 && (
        <ShotStrip shots={shots} duration={video.duration} current={currentTime} onSeek={seek} />
      )}
    </div>
  );
}

function LayerToggle({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (value: boolean) => void;
}) {
  return (
    <label className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-ground-line bg-ground-soft px-2.5 py-1 text-slate-300">
      <input
        type="checkbox"
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
        className="h-3 w-3 accent-pitch"
      />
      {label}
    </label>
  );
}

/** Clickable shot markers along the timeline, for jumping between shots. */
function ShotStrip({
  shots,
  duration,
  current,
  onSeek,
}: {
  shots: Shot[];
  duration: number;
  current: number;
  onSeek: (seconds: number) => void;
}) {
  const span = duration > 0 ? duration : 1;
  return (
    <div>
      <div className="relative h-8 overflow-hidden rounded-lg border border-ground-line bg-ground-soft/60">
        {shots.map((shot) => (
          <button
            key={shot.shot_id}
            type="button"
            title={`${titleCase(shot.shot_type)} — ${(shot.confidence * 100).toFixed(0)}% at ${formatTimecode(shot.start_time)}`}
            onClick={() => onSeek(shot.start_time)}
            className="absolute top-0 h-full min-w-[3px] bg-bat/70 transition-colors hover:bg-bat"
            style={{
              left: `${(shot.start_time / span) * 100}%`,
              width: `${Math.max(0.4, ((shot.end_time - shot.start_time) / span) * 100)}%`,
              // Fainter when the classifier was unsure, so a wall of shots is
              // not read as a wall of certainty.
              opacity: 0.35 + 0.65 * shot.confidence,
            }}
          />
        ))}
        <div
          className="pointer-events-none absolute top-0 h-full w-px bg-white"
          style={{ left: `${(current / span) * 100}%` }}
        />
      </div>
      <p className="mt-1 text-[11px] text-slate-500">
        {shots.length} classified shot{shots.length === 1 ? "" : "s"} — click to jump. Opacity
        shows classifier confidence.
      </p>
    </div>
  );
}

// ---------------------------------------------------------------------------
// Canvas drawing
// ---------------------------------------------------------------------------

function drawBox(context: CanvasRenderingContext2D, detection: Detection) {
  const [x1, y1, x2, y2] = detection.bbox;
  const colour = colourFor(detection.label);

  context.lineWidth = 2;
  context.strokeStyle = colour;
  context.strokeRect(x1, y1, x2 - x1, y2 - y1);

  const label =
    detection.track_id !== null
      ? `${titleCase(detection.label)} #${detection.track_id}  ${detection.confidence.toFixed(2)}`
      : `${titleCase(detection.label)}  ${detection.confidence.toFixed(2)}`;

  context.font = "600 15px ui-sans-serif, system-ui, sans-serif";
  const width = context.measureText(label).width + 10;

  context.fillStyle = colour;
  context.fillRect(x1, Math.max(0, y1 - 21), width, 21);
  context.fillStyle = "#0f172a";
  context.fillText(label, x1 + 5, Math.max(15, y1 - 6));
}

const TRAIL_FRAMES = 45;

function drawBallTrail(
  context: CanvasRenderingContext2D,
  points: { frame: number; x: number; y: number; interpolated: boolean }[],
  frame: number,
) {
  const recent = points.filter((p) => p.frame <= frame && frame - p.frame <= TRAIL_FRAMES);
  if (recent.length === 0) return;

  context.strokeStyle = "rgba(251, 191, 36, 0.55)";
  context.lineWidth = 2.5;
  context.beginPath();
  recent.forEach((point, index) => {
    if (index === 0) context.moveTo(point.x, point.y);
    else context.lineTo(point.x, point.y);
  });
  context.stroke();

  for (const point of recent) {
    const age = (frame - point.frame) / TRAIL_FRAMES;
    const radius = 3 + 4 * (1 - age);
    context.beginPath();
    context.arc(point.x, point.y, radius, 0, Math.PI * 2);

    if (point.interpolated) {
      // Hollow: this position was reconstructed, not measured. Filling it the
      // same as an observation would present a guess as a sighting.
      context.strokeStyle = `rgba(251, 191, 36, ${0.85 - age * 0.6})`;
      context.lineWidth = 1.5;
      context.setLineDash([3, 2]);
      context.stroke();
      context.setLineDash([]);
    } else {
      context.fillStyle = `rgba(251, 191, 36, ${0.95 - age * 0.7})`;
      context.fill();
    }
  }
}
