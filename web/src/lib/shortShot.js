// shortShot.js — a shot seen for only a few frames after the bat.
//
// From behind the bowler a hit ball is often visible for 2–4 frames before a
// fielder, the umpire or the bowler's follow-through hides it. Too few points
// for the full flight fit, but enough for a direction, because the START is
// known: the engine's batter-first pass (service/batfirst.py) measured where
// and when the delivery met the shot. That point is at the striker, so its
// distance from the camera is known; each later point's distance follows from
// how much bigger or smaller the ball looks than at contact.
import { BALL_D, toWorld } from "./cricketMath.js";
import { regionForAngle, relativeX } from "./pitch.js";
import { ballPath, launchFromAngles } from "./runPredict.js";

const STRIKER_Z = 1.0;        // contact: about a metre in front of the stumps
const median = (a) => { const b = [...a].sort((p, q) => p - q); return b.length ? b[Math.floor(b.length / 2)] : NaN; };

const atDepth = (u, v, zc, cam) => toWorld({ u, v, d: (cam.f * BALL_D) / zc, t: 0 }, cam);

/** Camera depth of pixel (u, v) where its ray crosses the plane z = Z. */
function depthAtPlane(u, v, cam, Z) {
  const a = atDepth(u, v, 10, cam), b = atDepth(u, v, 20, cam);
  if (Math.abs(b.z - a.z) < 1e-6) return null;
  const zc = 10 + (10 * (Z - a.z)) / (b.z - a.z);
  return zc > 0.5 ? zc : null;
}

/**
 * @param shot     pixel points after contact [{t,u,v,d}]
 * @param contact  {t,u,v} pixel contact from the engine
 * @param before   pixel points just before contact (ball size at the bat)
 * @param cam      camera for the clip (camForEnd / stump calibration)
 * @returns {{ angleDeg, region, side, exitKmh, launchDeg, type, distanceM, points }} | null
 *          angle hand-relative (0 straight, + off side), like every shot here
 */
export function shortShot({ shot, contact, before = [], cam, hand = "right" }) {
  const pts = (shot || []).filter((p) => [p.t, p.u, p.v, p.d].every(Number.isFinite) && p.d > 0 && p.t > contact?.t);
  if (!contact || pts.length < 2 || !cam?.f) return null;
  const zc0 = depthAtPlane(contact.u, contact.v, cam, STRIKER_Z);
  if (!zc0) return null;
  // Ball size at the bat: the last few points of the delivery, else the first shot point.
  const ref = median(before.slice(-3).map((p) => p.d).filter((d) => d > 0));
  const d0 = Number.isFinite(ref) ? ref : pts[0].d;
  const C = atDepth(contact.u, contact.v, zc0, cam);
  const W = pts.map((p) => {
    const k = Math.min(2.5, Math.max(0.4, d0 / p.d));       // size noise: never more than 2.5x
    return { ...atDepth(p.u, p.v, zc0 * k, cam), t: p.t };
  });
  const last = W[W.length - 1];
  const dx = relativeX(last.x - C.x, hand), dz = last.z - C.z;
  const flat = Math.hypot(dx, dz);
  if (flat < 0.3) return null;
  const angleDeg = (Math.atan2(dx, dz) * 180) / Math.PI;
  const dt = last.t - contact.t;
  const rise = last.y - C.y;
  const launchDeg = Math.max(0, Math.min(55, (Math.atan2(rise, flat) * 180) / Math.PI));
  // Image scale is the weak part without calibration: keep speed believable.
  const rawKmh = dt > 0 ? (Math.hypot(flat, rise) / dt) * 3.6 : null;
  const exitKmh = Math.max(40, Math.min(150, Number.isFinite(rawKmh) ? rawKmh : 80));
  const type = launchDeg < 10 ? "ground" : launchDeg < 30 ? "lofted" : "high";
  const path = ballPath(launchFromAngles({ angleDeg, exitKmh, launchDeg }));
  return {
    angleDeg: Math.round(angleDeg * 10) / 10,
    region: regionForAngle(angleDeg),
    side: Math.abs(angleDeg) < 8 ? "straight" : angleDeg > 0 ? "off" : "leg",
    exitKmh: Math.round(exitKmh),
    speedClamped: !Number.isFinite(rawKmh) || rawKmh !== exitKmh,
    launchDeg: Math.round(launchDeg),
    type,
    distanceM: Math.round((type === "ground" ? path.total : path.carry) * 10) / 10,
    points: W.length,
  };
}
