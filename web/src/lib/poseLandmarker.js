import { seekTo } from "./videoSeek.js";

const WASM_ROOT = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.4.0/wasm";
const MODEL_URL = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task";
const BODY_LANDMARKS = Array.from({ length: 22 }, (_, i) => i + 11);
const VISIBILITY_MIN = 0.3;
const PERSON_HEIGHT_M = 1.6;
const HALF_BAT_M = 0.43;
let visionPromise;

const confidence = (point) => Math.min(
  Number.isFinite(point?.visibility) ? point.visibility : 1,
  Number.isFinite(point?.presence) ? point.presence : 1,
);

const boxIou = (a, b) => {
  const w = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
  const h = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const intersection = w * h;
  const areaA = Math.max(0, a[2] - a[0]) * Math.max(0, a[3] - a[1]);
  const areaB = Math.max(0, b[2] - b[0]) * Math.max(0, b[3] - b[1]);
  return intersection / Math.max(1, areaA + areaB - intersection);
};

/** Convert one MediaPipe result into the existing pixel-space bat-swing format. */
export function poseSwingPoint(result, { batter, width, height, t } = {}) {
  if (!Array.isArray(batter) || batter.length < 4 || !(width > 0 && height > 0) || !Number.isFinite(t)) return null;
  const batterHeight = batter[3] - batter[1];
  if (!(batterHeight > 8)) return null;

  let best = null;
  for (const landmarks of result?.landmarks || []) {
    if (!Array.isArray(landmarks) || landmarks.length < 17) continue;
    const body = BODY_LANDMARKS.map((i) => landmarks[i]).filter((p) => p && confidence(p) >= VISIBILITY_MIN
      && Number.isFinite(p.x) && Number.isFinite(p.y));
    if (body.length < 4) continue;
    const box = [
      Math.min(...body.map((p) => p.x * width)),
      Math.min(...body.map((p) => p.y * height)),
      Math.max(...body.map((p) => p.x * width)),
      Math.max(...body.map((p) => p.y * height)),
    ];
    const cx = (box[0] + box[2]) / 2, cy = (box[1] + box[3]) / 2;
    const batterCx = (batter[0] + batter[2]) / 2, batterCy = (batter[1] + batter[3]) / 2;
    const distance = Math.hypot(cx - batterCx, cy - batterCy) / batterHeight;
    const overlap = boxIou(box, batter);
    if (distance > 0.9 || (overlap < 0.01 && distance > 0.55)) continue;
    const meanConfidence = body.reduce((sum, p) => sum + confidence(p), 0) / body.length;
    const score = distance + (1 - overlap) * 0.2 - meanConfidence * 0.05;
    if (!best || score < best.score) best = { landmarks, score };
  }
  if (!best) return null;

  const points = best.landmarks;
  const wrists = [15, 16].map((i) => points[i]).filter((p) => p && confidence(p) >= VISIBILITY_MIN
    && Number.isFinite(p.x) && Number.isFinite(p.y));
  if (!wrists.length) return null;
  const hands = {
    u: wrists.reduce((sum, p) => sum + p.x * width, 0) / wrists.length,
    v: wrists.reduce((sum, p) => sum + p.y * height, 0) / wrists.length,
  };

  const arms = [[13, 15], [14, 16]].map(([elbow, wrist]) => {
    const e = points[elbow], w = points[wrist];
    if (!e || !w || confidence(e) < VISIBILITY_MIN || confidence(w) < VISIBILITY_MIN) return null;
    return { du: (w.x - e.x) * width, dv: (w.y - e.y) * height, weight: Math.min(confidence(e), confidence(w)) };
  }).filter(Boolean);
  let du = arms.reduce((sum, arm) => sum + arm.du * arm.weight, 0);
  let dv = arms.reduce((sum, arm) => sum + arm.dv * arm.weight, 0);
  let length = Math.hypot(du, dv);
  if (length < 1e-6 && arms.length) {
    ({ du, dv } = arms.sort((a, b) => b.weight - a.weight)[0]);
    length = Math.hypot(du, dv);
  }
  if (length < 1e-6) return null;

  const halfBatPx = (batterHeight / PERSON_HEIGHT_M) * HALF_BAT_M;
  return {
    t,
    u: hands.u + (du / length) * halfBatPx,
    v: hands.v + (dv / length) * halfBatPx,
    src: "pose",
    hands: [hands.u, hands.v],
  };
}

export function mergePoseSwingResult(result, pose) {
  if (!result?.players || !Array.isArray(pose?.swing) || pose.swing.length < 3) return result;
  const existing = Array.isArray(result.players.swing) ? result.players.swing : [];
  const swing = existing.filter((point) => !pose.swing.some((p) => Math.abs(p.t - point.t) <= 0.04))
    .concat(pose.swing).sort((a, b) => a.t - b.t);
  return {
    ...result,
    players: {
      ...result.players,
      swing,
      pose: { engine: "MediaPipe Pose Landmarker Lite", landmarks: pose.landmarkCount, frames: pose.detectedFrames },
    },
  };
}

async function createLandmarker() {
  const { FilesetResolver, PoseLandmarker } = await import("@mediapipe/tasks-vision");
  if (!visionPromise) {
    visionPromise = FilesetResolver.forVisionTasks(WASM_ROOT);
    visionPromise.catch(() => { visionPromise = null; });
  }
  const vision = await visionPromise;
  const options = {
    runningMode: "VIDEO",
    numPoses: 3,
    minPoseDetectionConfidence: 0.5,
    minPosePresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  };
  try {
    return await PoseLandmarker.createFromOptions(vision, {
      ...options,
      baseOptions: { modelAssetPath: MODEL_URL, delegate: "GPU" },
    });
  } catch (gpuError) {
    try {
      return await PoseLandmarker.createFromOptions(vision, {
        ...options,
        baseOptions: { modelAssetPath: MODEL_URL, delegate: "CPU" },
      });
    } catch (cpuError) {
      throw new Error(`MediaPipe pose model could not start: ${cpuError?.message || gpuError?.message || "unknown error"}`);
    }
  }
}

/**
 * Read the selected delivery in order and derive batter swing points from its
 * 33-point pose landmarks. Video frames stay in the browser; only model assets
 * are fetched from the configured public CDNs.
 */
export async function scanBatterPose(video, {
  batter,
  startSeconds = 0,
  endSeconds,
  fps = 30,
  maxFrames = 300,
  signal,
  onProgress,
} = {}) {
  if (!video || !Array.isArray(batter) || batter.length < 4 || !(video.videoWidth > 0 && video.videoHeight > 0)) return null;
  const end = Math.min(Number.isFinite(video.duration) ? video.duration : Infinity,
    Number.isFinite(endSeconds) ? endSeconds : video.duration);
  const start = Math.max(0, Number.isFinite(startSeconds) ? startSeconds : 0);
  if (!(Number.isFinite(end) && end > start)) return null;
  const sampleFps = Math.min(60, Math.max(1, Number(fps) || 30));
  const frameCount = Math.min(maxFrames, Math.ceil((end - start) * sampleFps));
  if (!frameCount) return null;

  const previousTime = video.currentTime;
  const wasPaused = video.paused;
  let landmarker;
  const swing = [];
  let detectedFrames = 0;
  try {
    landmarker = await createLandmarker();
    let lastTimestamp = 0;
    for (let i = 0; i < frameCount; i++) {
      if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
      const t = Math.min(end - 0.001, start + (i + 0.5) / sampleFps);
      await seekTo(video, t);
      if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
      const timestampMs = Math.max(lastTimestamp + 1, Math.round((t - start) * 1000) + 1);
      lastTimestamp = timestampMs;
      const result = landmarker.detectForVideo(video, timestampMs);
      const point = poseSwingPoint(result, { batter, width: video.videoWidth, height: video.videoHeight, t });
      if (point) {
        swing.push(point);
        detectedFrames++;
      }
      onProgress?.((i + 1) / frameCount);
    }
    return { swing, frames: frameCount, detectedFrames, landmarkCount: 33 };
  } finally {
    landmarker?.close();
    if (Number.isFinite(previousTime)) {
      try { await seekTo(video, Math.min(previousTime, Math.max(0, end - 0.001))); } catch { /* preserve the analysis result */ }
    }
    if (!wasPaused) video.play?.().catch?.(() => {});
  }
}