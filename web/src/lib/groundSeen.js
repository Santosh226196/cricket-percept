// groundSeen.js — a hit ball after it landed, read from the picture.
// Pure: no DOM, no React.
//
// Where the ball touches the ground its pixel row fixes the distance, far better
// than its size does. Two such places and the time between them give the speed it
// ran on with and how high it bounced: nothing has to be assumed about the turf.
import { BALL_D, G, toWorld } from "./cricketMath.js";
import { groundDepth } from "./pitch.js";

const NEAR = 4;            // frames looked at on both sides of a touch

/** The ball touches the ground: lowest in the picture, and clearly higher on both sides. */
function touches(pts, from, cam) {
  const least = Math.max(6, cam.f / 300), out = [];
  for (let i = 2; i < pts.length - 2; i++) {
    const p = pts[i];
    if (!(p.t >= from)) continue;
    const near = pts.slice(Math.max(0, i - NEAR), i + NEAR + 1);
    if (near.some((q) => q.v > p.v)) continue;
    const before = Math.min(...pts.slice(Math.max(0, i - NEAR), i).map((q) => q.v)), later = Math.min(...pts.slice(i + 1, i + NEAR + 1).map((q) => q.v));
    if (p.v - before < least || p.v - later < least || near[near.length - 1].t - near[0].t > 0.25) continue;
    if (out.length && p.t - out[out.length - 1].t < 0.1) continue;
    out.push(p);
  }
  return out;
}

/**
 * @param pts  ball positions in the picture: [{ t, u, v, d }]
 * @param cam  calibrated camera (distance known from the lens)
 * @param at   { contactT, landT }: when it was hit and when it first landed
 * @returns {{ ms:number, vx:number, vz:number, upMs:number, airM:number, hopM:number, hopS:number, untilT:number }|null}
 *          speed along the ground and upwards as it left the ground after the first
 *          landing; null when no second touch was seen.
 */
export function groundSeen(pts, cam, { contactT = null, landT = null } = {}, drag = 0) {
  if (cam?.calibrated !== "lens" || !Number.isFinite(landT) || !Number.isFinite(contactT) || !(landT > contactT)) return null;
  const after = (pts || []).filter((p) => p.t > contactT && [p.u, p.v].every(Number.isFinite));
  // The lowest frame there is the one nearest the ground.
  const first = after.filter((p) => Math.abs(p.t - landT) <= 0.04).reduce((a, p) => (!a || p.v > a.v ? p : a), null);
  if (!first) return null;
  const second = touches(after, landT + 0.12, cam)[0];
  if (!second) return null;
  const onGround = (p) => { const z = groundDepth(p.v, cam); return z ? toWorld({ ...p, d: (cam.f * BALL_D) / z }, cam) : null; };
  const a = onGround(first), b = onGround(second), hopS = second.t - first.t;
  if (!a || !b) return null;
  const bat = after.reduce((m, p) => (p.t < m.t ? p : m)), at = toWorld({ ...bat, d: (cam.f * BALL_D) / cam.batterDist }, cam);
  const airM = Math.hypot(a.x - at.x, a.z - at.z), hopM = Math.hypot(b.x - a.x, b.z - a.z), mean = hopM / hopS;
  if (!(mean > 0.3 && mean < 45) || hopS > 2) return null;
  const ms = mean * (1 + (drag * mean * hopS) / 2);
  return { ms, vx: ((b.x - a.x) / hopM) * ms, vz: ((b.z - a.z) / hopM) * ms, upMs: (G * hopS) / 2, airM, hopM, hopS, untilT: second.t };
}
