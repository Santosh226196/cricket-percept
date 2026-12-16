// poseRunner.js — run MediaPipe Pose Landmarker (in the browser, no server) on
// the frames around the shot and find the batter.
//
// The wasm ships with the app (same origin, works over ngrok); the model file
// is fetched once from MediaPipe's model host and then cached by the browser.
// A far-away batter is only a few dozen pixels tall in a phone video, so each
// frame is cropped around where the ball met the bat and enlarged first.
import { summariseBatter, pickBatter, torso, L, seenPct, personBox, findBat } from "./batterPose.js";

const MODEL_URLS = [
  "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
  "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full/resolve/main/pose_landmarker_full.task",
];

let landmarkerPromise = null;

async function createLandmarker() {
  const [{ PoseLandmarker }, loader, binary] = await Promise.all([
    import("@mediapipe/tasks-vision"),
    import("@mediapipe/tasks-vision/vision_wasm_internal.js?url"),
    import("@mediapipe/tasks-vision/vision_wasm_internal.wasm?url"),
  ]);
  const fileset = { wasmLoaderPath: loader.default, wasmBinaryPath: binary.default };
  let lastErr;
  for (const modelAssetPath of MODEL_URLS) {
    for (const delegate of ["GPU", "CPU"]) {
      try {
        return await PoseLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath, delegate },
          runningMode: "IMAGE",
          numPoses: 4,
          minPoseDetectionConfidence: 0.35,
          minPosePresenceConfidence: 0.35,
          minTrackingConfidence: 0.35,
        });
      } catch (e) { lastErr = e; }
    }
  }
  throw lastErr || new Error("pose model unavailable");
}

/** The shared pose model, loaded on first use. */
export function getPoseLandmarker() {
  if (!landmarkerPromise) landmarkerPromise = createLandmarker().catch((e) => { landmarkerPromise = null; throw e; });
  return landmarkerPromise;
}

function seek(v, t) {
  return new Promise((resolve) => {
    const done = () => { v.removeEventListener("seeked", done); resolve(); };
    v.addEventListener("seeked", done);
    v.currentTime = Math.max(0, Math.min((v.duration || t) - 0.01, t));
  });
}

/**
 * Crop around the batter: centred on the contact point (pixels) when known,
 * tall enough for a standing person at that distance; else the whole frame.
 */
export function cropFor(W, H, hint, box) {
  if (Array.isArray(box) && box.length === 4 && box.every(Number.isFinite)) {
    const [x0, y0, x1, y1] = box, bw = x1 - x0, bh = y1 - y0, s = Math.max(bw, bh) * 1.8;
    const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
    return clampCrop(cx - s / 2, cy - s / 2, s, s, W, H);
  }
  if (hint && Number.isFinite(hint.u) && Number.isFinite(hint.v)) {
    // The bat meets the ball about knee-to-waist high: the body is above it.
    const s = Math.max(160, Math.min(W, H) * 0.32);
    return clampCrop(hint.u - s / 2, hint.v - s * 0.65, s, s, W, H);
  }
  return { x: 0, y: 0, w: W, h: H };
}

function clampCrop(x, y, w, h, W, H) {
  w = Math.min(w, W); h = Math.min(h, H);
  return { x: Math.max(0, Math.min(W - w, x)), y: Math.max(0, Math.min(H - h, y)), w, h };
}

/**
 * Batter pose around the shot.
 * @param url       video URL (object URL of the dropped clip)
 * @param contactT  seconds; the window is contactT-0.8 … contactT+0.3
 * @param hint      {u,v} contact point in video pixels (optional)
 * @param box       engine batter box [x0,y0,x1,y1] in video pixels (optional)
 * @returns {Promise<object|null>} summariseBatter() + picture with the skeleton
 */
export async function analyseBatterPose(url, { contactT, hint = null, box = null, cameraEnd = "bowler", hand = "right", signal } = {}) {
  if (!url || typeof document === "undefined") return null;
  const landmarker = await getPoseLandmarker();
  const v = document.createElement("video");
  v.muted = true; v.playsInline = true; v.preload = "auto"; v.src = url;
  await new Promise((resolve, reject) => {
    v.onloadeddata = resolve; v.onerror = () => reject(new Error("video unreadable"));
    setTimeout(() => reject(new Error("video load timeout")), 8000);
  });
  try {
    const W = v.videoWidth, H = v.videoHeight, dur = v.duration || 0;
    const tc = Number.isFinite(contactT) ? contactT : dur / 2;
    const crop = cropFor(W, H, hint, box);
    const side = 512, k = side / Math.max(crop.w, crop.h);
    const c = document.createElement("canvas");
    c.width = Math.round(crop.w * k); c.height = Math.round(crop.h * k);
    const ctx = c.getContext("2d", { willReadFrequently: true });
    const hintN = hint && Number.isFinite(hint.u) ? { x: (hint.u - crop.x) / crop.w, y: (hint.v - crop.y) / crop.h } : null;
    const frames = [];
    let shot = null;
    for (let t = Math.max(0, tc - 0.8); t <= Math.min(dur, tc + 0.3) + 1e-6; t += 1 / 15) {
      if (signal?.aborted) throw new DOMException("cancelled", "AbortError");
      await seek(v, t);
      ctx.drawImage(v, crop.x, crop.y, crop.w, crop.h, 0, 0, c.width, c.height);
      const res = landmarker.detect(c);
      // Filmed from behind the bowler the batter is ~20 m away, a torso about
      // 2% of the picture height (35 px in a 1920 px phone video). A torso over
      // 6% is someone next to the phone (the bowler running in, a fielder).
      const all = res.landmarks || [];
      // The crop is about three batter-heights tall, so a body (≈ 3.2 torsos
      // tall) filling most of it is also someone close to the phone, seen in part.
      const near = (lm) => cameraEnd !== "batter" && crop.h < H &&
        ((torso(lm) || 0) * crop.h > H * 0.06 || (torso(lm) || 0) * 3.2 > 0.8);
      const i = pickBatter(all.map((lm) => (near(lm) ? null : lm)), hintN);
      const f = { t, landmarks: i >= 0 ? res.landmarks[i] : null, world: i >= 0 ? res.worldLandmarks?.[i] : null };
      frames.push(f);
      if (f.landmarks && (!shot || Math.abs(t - tc) < Math.abs(shot.t - tc))) {
        const others = all.filter((lm, k) => k !== i && !near(lm));
        shot = { t, lm: f.landmarks, others, img: ctx.getImageData(0, 0, c.width, c.height) };
      }
    }
    const summary = summariseBatter(frames, { contactT: tc, cameraEnd, hand });
    if (!summary) return { source: "mediapipe-pose", framesSeen: 0, framesTried: frames.length, seenRate: 0, stance: { hand: null, confidence: 0 } };
    // Picture at the shot with the skeleton drawn on it.
    ctx.putImageData(shot.img, 0, 0);
    const bat = findBat(shot.img, shot.lm);
    for (const lm of shot.others) drawBox(ctx, personBox(lm, c.width, c.height), `Person ${seenPct(lm)}%`, "#a8e06a");
    drawSkeleton(ctx, shot.lm, c.width, c.height);
    const batterBox = personBox(shot.lm, c.width, c.height);
    drawBox(ctx, batterBox, `Batter ${seenPct(shot.lm)}%`, "#7CFC3A");
    if (bat) drawBox(ctx, bat.box, "Bat", "#ff6b5a");
    // Landmarks back in video pixels, for overlays on the full frame.
    const toVideo = (p) => ({ x: crop.x + p.x * crop.w, y: crop.y + p.y * crop.h, v: p.visibility ?? 1 });
    return {
      ...summary,
      picture: c.toDataURL("image/jpeg", 0.82),
      atT: Math.round(shot.t * 100) / 100,
      keypoints: shot.lm.map(toVideo).map((p) => ({ x: Math.round(p.x), y: Math.round(p.y), v: Math.round(p.v * 100) / 100 })),
      crop,
      // Boxes in video pixels: the batter, and the bat when it was found.
      boxes: {
        batter: scaleBox(batterBox, crop, c),
        bat: bat ? scaleBox(bat.box, crop, c) : null,
        others: shot.others.map((lm) => scaleBox(personBox(lm, c.width, c.height), crop, c)),
      },
    };
  } finally {
    v.removeAttribute("src"); v.load?.();
  }
}

const BONES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28]];

function drawSkeleton(ctx, lm, w, h) {
  ctx.lineWidth = Math.max(2, w / 180);
  for (const [a, b] of BONES) {
    const p = lm[a], q = lm[b];
    if ((p.visibility ?? 1) < 0.4 || (q.visibility ?? 1) < 0.4) continue;
    // The person's left side green, right side orange.
    ctx.strokeStyle = a % 2 ? "#2ee66b" : "#ffb020";
    ctx.beginPath(); ctx.moveTo(p.x * w, p.y * h); ctx.lineTo(q.x * w, q.y * h); ctx.stroke();
  }
  ctx.fillStyle = "#ffffff";
  for (const i of [L.nose, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]) {
    const p = lm[i];
    if ((p.visibility ?? 1) < 0.4) continue;
    ctx.beginPath(); ctx.arc(p.x * w, p.y * h, Math.max(2, w / 160), 0, Math.PI * 2); ctx.fill();
  }
}

function scaleBox(b, crop, c) {
  if (!b) return null;
  const kx = crop.w / c.width, ky = crop.h / c.height;
  return { x: Math.round(crop.x + b.x * kx), y: Math.round(crop.y + b.y * ky), w: Math.round(b.w * kx), h: Math.round(b.h * ky) };
}

function drawBox(ctx, b, label, color) {
  if (!b) return;
  const lw = Math.max(2, ctx.canvas.width / 200);
  ctx.lineWidth = lw; ctx.strokeStyle = color;
  ctx.strokeRect(b.x, b.y, b.w, b.h);
  const fs = Math.max(11, Math.round(ctx.canvas.width / 34));
  ctx.font = `bold ${fs}px system-ui, sans-serif`;
  const tw = ctx.measureText(label).width + 8, ty = b.y >= fs + 4 ? b.y - fs - 4 : b.y;
  ctx.fillStyle = color; ctx.fillRect(b.x - lw / 2, ty, tw, fs + 4);
  ctx.fillStyle = "#08140a"; ctx.fillText(label, b.x + 4, ty + fs);
}
