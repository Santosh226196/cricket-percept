// cameraEnd.js — which end of the pitch was the camera at?
//
// Every left/right and front/back reading depends on this. Filmed from behind
// the bowler the ball shrinks as it travels to the batter; filmed from behind
// the batter (or the keeper) it grows. Getting this wrong mirrors every shot,
// so we read it from the clip itself instead of trusting a setting.
import { PITCH_M } from "./cricketMath.js";
import { sizeTrend } from "./depth.js";

export const CAMERA_ENDS = {
  bowler: { label: "Behind the bowler", facing: -1 },
  batter: { label: "Behind the batter", facing: 1 },
};

/** Camera position for an end: 4 m behind the stumps at that end, looking down the pitch. */
export function camForEnd(end, base = {}, pitchLen = PITCH_M) {
  if (base.calibrated === "stumps") return base;   // measured, not assumed
  return end === "batter"
    ? { ...base, facing: 1, z0: -4 }
    : { ...base, facing: -1, z0: pitchLen + 4 };
}

/**
 * Detect the camera end from the pixel track of the delivery.
 * Uses the first half of the track (release → batter, before any shot).
 * @param opts.firstHalf  use only the first half (default) — set false for points already cut at bat contact
 * @returns {{ end:"bowler"|"batter"|null, confidence:"high"|"medium"|"low", trend:number }}
 */
export function detectCameraEnd(pixelPts = [], { firstHalf = true } = {}) {
  const pts = (pixelPts || []).filter((p) => Number.isFinite(p?.t) && p?.d > 0);
  if (pts.length < 6) return { end: null, confidence: "low", trend: 0 };
  const t0 = pts[0].t, t1 = pts[pts.length - 1].t;
  // Without a known contact time only the first half is safe (it is before any
  // shot). With points already cut at contact, the whole delivery is used.
  const half = firstHalf ? pts.filter((p) => p.t <= t0 + (t1 - t0) * 0.5) : pts;
  const tr = sizeTrend(half.length >= 5 ? half : pts);
  if (!tr) return { end: null, confidence: "low", trend: 0 };
  // A delivery covers ~18 m: from behind either end the ball changes size by
  // 3–6x, so |slope| of log size is large. Small or noisy trends are not trusted.
  const strong = Math.abs(tr.t) >= 4 && Math.abs(tr.slope) >= 0.6;
  const medium = Math.abs(tr.t) >= 2.5 && Math.abs(tr.slope) >= 0.3;
  if (!strong && !medium) return { end: null, confidence: "low", trend: tr.slope };
  return {
    end: tr.slope < 0 ? "bowler" : "batter",
    confidence: strong ? "high" : "medium",
    trend: tr.slope,
  };
}

/**
 * Pick the end to analyse with. A confident detection overrides the setting;
 * otherwise the setting (default: behind the bowler) is used.
 */
export function resolveCameraEnd(setting = "auto", detected = {}) {
  // "front": the phone is always in front of the batter (behind the bowler's
  // stumps). Fixed by the user, so the clip never switches it.
  if (setting === "front") return { end: "bowler", source: "fixed", overridden: false };
  const fallback = setting === "batter" ? "batter" : "bowler";
  if (detected?.end && detected.confidence === "high") {
    return { end: detected.end, source: "clip", overridden: setting !== "auto" && setting !== detected.end };
  }
  if (setting === "auto" && detected?.end) return { end: detected.end, source: "clip", overridden: false };
  return { end: fallback, source: setting === "auto" ? "default" : "setting", overridden: false };
}
