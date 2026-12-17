"use client";

import { CapabilityGrid } from "@/components/Capabilities";
import {
  Badge,
  Card,
  Caveat,
  ErrorState,
  Metric,
  SectionHeading,
  Spinner,
} from "@/components/ui";
import { api } from "@/lib/api";
import { useAsync } from "@/lib/hooks";

/**
 * Deployment status.
 *
 * Exists so "why are my results poor?" has an answer that is not a log file:
 * the detector may be running pretrained COCO weights, the shot classifier may
 * not exist, and the camera is almost certainly uncalibrated.
 */
export default function SystemPage() {
  const health = useAsync(() => api.health(), []);
  const worker = useAsync(() => api.worker(), []);

  return (
    <div className="space-y-6">
      <SectionHeading
        title="System"
        description="What this deployment is running, and which parts of the pipeline are limited by a missing model or calibration."
      />

      <Card title="Health">
        {health.loading ? (
          <Spinner />
        ) : health.error ? (
          <ErrorState message={health.error} onRetry={health.reload} />
        ) : health.data ? (
          <>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <Metric
                label="API"
                value={health.data.status === "ok" ? "Healthy" : "Degraded"}
                tone={health.data.status === "ok" ? "good" : "warn"}
                hint={`v${health.data.version}`}
              />
              <Metric
                label="Database"
                value={health.data.database ? "Connected" : "Unreachable"}
                tone={health.data.database ? "good" : "warn"}
              />
              <Metric
                label="GPU"
                value={health.data.gpu_available ? "Available" : "CPU only"}
                tone={health.data.gpu_available ? "good" : "estimate"}
                hint={health.data.gpu_name ?? "No CUDA device detected"}
              />
              <Metric
                label="Worker"
                value={health.data.worker}
                hint={
                  health.data.worker === "in-process"
                    ? "Single background thread, one analysis at a time"
                    : "Celery"
                }
              />
              <Metric
                label="Cricket detector"
                value={health.data.detector_ready ? "Trained" : "Fallback"}
                tone={health.data.detector_ready ? "good" : "estimate"}
                hint={
                  health.data.detector_ready
                    ? "Custom cricket model"
                    : "Pretrained COCO weights remapped into the cricket ontology"
                }
              />
              <Metric
                label="Shot classifier"
                value={health.data.shot_classifier_ready ? "Trained" : "Not trained"}
                tone={health.data.shot_classifier_ready ? "good" : "warn"}
                hint={
                  health.data.shot_classifier_ready
                    ? undefined
                    : "Shot classification is skipped rather than guessed"
                }
              />
            </div>

            {health.data.detector_is_fallback && (
              <Caveat tone="warn">
                <strong>Running the fallback detector.</strong> Pretrained COCO weights detect
                people and a generic sports ball, then those detections are remapped into the
                cricket ontology and roles are inferred geometrically. It is enough to
                demonstrate the whole pipeline, but a cricket ball is much smaller and faster
                than the balls COCO was trained on, so ball detection will be poor. Train a
                detector with <code className="text-slate-300">scripts/train_detector.py</code>{" "}
                for real accuracy.
              </Caveat>
            )}

            {!health.data.gpu_available && (
              <Caveat tone="warn">
                No CUDA device detected. Analysis will run on CPU, which is roughly an order of
                magnitude slower — use <code className="text-slate-300">--max-frames</code> or
                the quick-preview option on upload.
              </Caveat>
            )}
          </>
        ) : null}
      </Card>

      <CapabilityGrid />

      <Card title="Worker">
        {worker.loading ? (
          <Spinner />
        ) : worker.data ? (
          <dl className="grid gap-x-6 gap-y-2 text-sm sm:grid-cols-2">
            {Object.entries(worker.data).map(([key, value]) => (
              <div key={key} className="flex items-baseline justify-between gap-4">
                <dt className="text-slate-400">{key.replace(/_/g, " ")}</dt>
                <dd className="tabular-nums text-slate-200">
                  {value === null ? "—" : String(value)}
                </dd>
              </div>
            ))}
          </dl>
        ) : null}
        <Caveat>
          Analyses are queued and run one at a time. With a single GPU that is deliberate —
          running two concurrently would thrash VRAM and finish both later than running them in
          sequence.
        </Caveat>
      </Card>

      <Card title="Known limitations" subtitle="Spec section 57">
        <ul className="space-y-2.5 text-sm text-slate-400">
          {[
            [
              "Single camera",
              "One view cannot resolve true 3D positions. Depth is inferred, never measured.",
            ],
            [
              "Uncalibrated speed",
              "Without a pitch homography, speeds are image-plane pixels per second. The same pixel displacement means different real distances at different depths.",
            ],
            [
              "Occlusion",
              "The ball disappears behind the batsman and the bowler's body. Those gaps are reconstructed and flagged, not observed.",
            ],
            [
              "Similar shots",
              "A pull and a hook differ mainly in ball height at contact, which is exactly what a single camera struggles to resolve.",
            ],
            [
              "Dataset bias",
              "The public training data is not representative of every ground, uniform, lighting condition or camera angle — amateur footage especially.",
            ],
            [
              "Runs",
              "Never inferred. Scoring is a human input, and every run-based metric reports the coverage it was computed from.",
            ],
          ].map(([title, detail]) => (
            <li key={title} className="flex gap-3">
              <Badge tone="neutral">{title}</Badge>
              <span className="flex-1 leading-relaxed">{detail}</span>
            </li>
          ))}
        </ul>
      </Card>
    </div>
  );
}
