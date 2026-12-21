// track3d.js — keep a small copy of each ball's flight so the 3D ground can
// replay any logged ball (after a reload too), and rebuild a plausible flight
// from the stored angles for balls that only have summary data.
import { BALL_R, PITCH_M } from "./cricketMath.js";
import { regionForAngle } from "./pitch.js";

const r = (n, d = 2) => (Number.isFinite(n) ? Math.round(n * 10 ** d) / 10 ** d : null);
const ok = (p) => p && Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z);
const handSign = (hand) => (hand === "left" ? -1 : 1);   // relative (+ off) → world x

/** At most `max` points, always keeping the first and last. */
export function thin(points = [], max = 36) {
  const pts = (points || []).filter(ok);
  if (!pts.length) return [];
  const step = Math.max(1, Math.ceil(pts.length / max));
  const out = pts.filter((_, i) => i % step === 0);
  if (out[out.length - 1] !== pts[pts.length - 1]) out.push(pts[pts.length - 1]);
  return out.map((p) => ({ t: r(p.t ?? 0, 3), x: r(p.x), y: r(p.y), z: r(p.z) }));
}

/** Position on a stored flight at normalized progress 0–1. */
export function flightPointAt(points = [], progress = 0) {
  const pts = (Array.isArray(points) ? points : [])
    .filter(ok)
    .map((p, i) => ({ ...p, t: Number.isFinite(p.t) ? p.t : i }))
    .sort((a, b) => a.t - b.t);
  if (!pts.length) return null;
  if (pts.length === 1) return { ...pts[0] };
  const f = Math.max(0, Math.min(1, Number.isFinite(progress) ? progress : 0));
  const start = pts[0].t, end = pts[pts.length - 1].t;
  const time = end > start ? start + (end - start) * f : null;
  const position = (pts.length - 1) * f;
  const at = time == null ? position : pts.findIndex((p) => p.t >= time);
  const right = time == null
    ? Math.max(1, Math.min(pts.length - 1, Math.ceil(position)))
    : Math.max(1, Math.min(pts.length - 1, at < 0 ? pts.length - 1 : at));
  const left = pts[right - 1], next = pts[right];
  const span = time == null ? 1 : next.t - left.t;
  const blend = time == null ? at - (right - 1) : span > 0 ? (time - left.t) / span : 0;
  return {
    t: time ?? left.t + (next.t - left.t) * blend,
    x: left.x + (next.x - left.x) * blend,
    y: left.y + (next.y - left.y) * blend,
    z: left.z + (next.z - left.z) * blend,
  };
}

/** Compact, storable flight for one analysed ball (null if nothing was tracked). */
export function compactTrack(ball) {
  if (!ball) return null;
  const out = {};
  // Batting records keep the delivery's report separately (report = the shot).
  const rep = ball.report?.bounce ? ball.report : ball.bowlReport;
  if (rep?.bounce && Array.isArray(rep.path)) {
    const b = rep.bounce;
    out.bowl = { path: thin(rep.path), bounce: { t: r(b.t, 3), x: r(b.x), y: r(b.y ?? BALL_R), z: r(b.z) } };
  }
  const shot = ball.shotResult;
  if (shot?.path?.length) {
    // Only the gated top-level measure is authoritative. A plausibility gate
    // can withdraw carry/speed while shotResult still holds the raw flight;
    // storing that raw distance would let the wagon draw a landing the report
    // explicitly marks unavailable.
    const gatedCarry = Number.isFinite(ball.carry) ? ball.carry : null;
    out.shot = {
      flight: ball.side === "batting" ? thin(ball.path, 20) : [],
      path: thin(shot.path, 30),
      angleDeg: r(Number.isFinite(ball.angleDeg) ? ball.angleDeg : shot.direction?.angleDeg, 1),
      region: shot.direction?.region ?? ball.shot,
      ...(gatedCarry != null ? { distance: r(gatedCarry, 1) } : {}),
      ...(gatedCarry == null ? { carryUnavailable: true } : {}),
    };
  }
  return out.bowl || out.shot ? out : null;
}

function synthBowl(ball, hand) {
  const p = ball.angles?.bowl?.points;
  if (!p?.release || !p?.bounce) return null;
  const s = handSign(hand);
  // Never bake in a pace. A synthetic flight with a made-up 110 km/h looks
  // measured downstream; if no pace was observed, there is no timed flight.
  const kmh = ball.pace?.kmh ?? (ball.side === "bowling" || ball.side === "both" ? ball.speed : null);
  if (!Number.isFinite(kmh) || kmh <= 0) return null;
  const v = Math.max(8, kmh / 3.6);
  const tb = Math.max(0.05, (p.release.z - p.bounce.z) / v);
  const stumps = ball.angles.bowl.stumps;
  const bounce = { t: tb, x: p.bounce.xr * s, y: BALL_R, z: p.bounce.z };
  const path = [
    { t: 0, x: p.release.xr * s, y: p.release.y, z: p.release.z },
    { t: tb * 0.5, x: (p.release.xr + p.bounce.xr) / 2 * s, y: p.release.y * 0.62, z: (p.release.z + p.bounce.z) / 2 },
    bounce,
  ];
  if (stumps) path.push({ t: tb + p.bounce.z / v, x: stumps.xr * s, y: stumps.y, z: 0 });
  return { path, bounce };
}

function synthShot(ball, hand) {
  const angle = ball.angles?.bat?.shotDeg ?? ball.angleDeg;
  if (!Number.isFinite(angle) || !(ball.carry > 0)) return null;
  const a = (angle * Math.PI) / 180, s = handSign(hand), d = ball.carry;
  const peak = ball.angles?.bat?.maxHeightM ?? Math.max(1.5, d * 0.12);
  const z0 = 1.6, n = 14, hang = ball.angles?.bat?.hangS ?? 1.5;
  const path = Array.from({ length: n + 1 }, (_, i) => {
    const f = i / n;
    return { t: f * hang, x: Math.sin(a) * d * f * s, y: Math.max(BALL_R, 1 + (peak - 1) * 4 * f * (1 - f) - f), z: z0 + Math.cos(a) * d * f };
  });
  return { flight: path.slice(0, 2), path, angleDeg: angle, region: ball.shot, distance: d };
}

/* ── bat contact is always at the striker ──
   A shot whose contact point lies on the bowler's half was rebuilt with the
   wrong camera end. Switching ends maps (x, z) → (−x, L − z) exactly, so the
   correction is a half-turn about mid-pitch, and the shot angle turns by 180°. */
const turnPt = (p, L) => (ok(p) ? { ...p, x: -p.x, z: L - p.z } : p);
export const turnAngle = (a) => (Number.isFinite(a) ? (a > 0 ? a - 180 : a + 180) : a);

/** True when a shot path starts on the bowler's half (impossible for bat contact). */
export function shotReversed(path, pitchLen = PITCH_M) {
  const s = (path || []).find(ok);
  return Boolean(s && s.z > pitchLen / 2);
}

function fixShot(shot, pitchLen = PITCH_M) {
  if (!shot?.path?.length || !shotReversed(shot.path, pitchLen)) return shot;
  const path = shot.path.map((p) => turnPt(p, pitchLen));
  const land = path[path.length - 1];
  const angleDeg = turnAngle(shot.angleDeg);
  return {
    ...shot,
    path,
    flight: (shot.flight || []).map((p) => turnPt(p, pitchLen)),
    angleDeg,
    region: Number.isFinite(angleDeg) ? regionForAngle(angleDeg) : shot.region,
    distance: ok(land) ? r(Math.hypot(land.x, land.z), 1) : shot.distance,
    reversedFixed: true,
  };
}

/**
 * Repair a stored ball whose shot was logged with the camera end reversed
 * (contact on the bowler's half). Returns the same object when nothing is wrong.
 */
export function fixReversedShot(ball, pitchLen = PITCH_M) {
  const shot = ball?.track?.shot;
  if (!shot || !shotReversed(shot.path, pitchLen)) return ball;
  const fixed = fixShot(shot, pitchLen);
  const land = fixed.path[fixed.path.length - 1];
  return {
    ...ball,
    track: { ...ball.track, shot: fixed },
    angleDeg: Number.isFinite(ball.angleDeg) ? turnAngle(ball.angleDeg) : ball.angleDeg,
    shot: ball.contact ? fixed.region : ball.shot,
    carry: Number.isFinite(fixed.distance) ? Math.round(fixed.distance) : ball.carry,
    landing: ok(land) ? { x: land.x, z: land.z } : ball.landing,
  };
}

/**
 * One direction everywhere: the shot angle (which also names the region and
 * draws the wagon line) decides where the ball went. If the simulated landing
 * drifted off that bearing (straight-drive snapping, depth noise, drag), turn
 * the path about the contact point so it lands on the same line.
 */
export function alignShotToAngle(shot, hand = "right") {
  const pts = shot?.path;
  if (!pts?.length || !Number.isFinite(shot.angleDeg)) return shot;
  const c = pts.find(ok), land = pts[pts.length - 1];
  if (!c || !ok(land)) return shot;
  const dx = land.x - c.x, dz = land.z - c.z;
  if (Math.hypot(dx, dz) < 0.5) return shot;
  const want = (handSign(hand) * shot.angleDeg * Math.PI) / 180;   // world bearing
  const have = Math.atan2(dx, dz);
  let d = want - have;
  d = Math.atan2(Math.sin(d), Math.cos(d));
  if (Math.abs(d) < (0.5 * Math.PI) / 180) return shot;
  const cs = Math.cos(d), sn = Math.sin(d);
  const turn = (p) => {
    if (!ok(p)) return p;
    const px = p.x - c.x, pz = p.z - c.z;
    return { ...p, x: r(c.x + px * cs + pz * sn), z: r(c.z + pz * cs - px * sn) };
  };
  return { ...shot, path: pts.map(turn), aligned: true };
}

/**
 * Props for <Field3D> for any ball: the full live analysis when present,
 * otherwise the stored compact track, otherwise a flight rebuilt from angles.
 * @param want "auto" | "bowler" | "batter"
 */
export function view3D(ball, { hand = "right", want = "auto" } = {}) {
  if (!ball) return null;
  const track = ball.track || compactTrack(ball) || {};
  const bowl = track.bowl || synthBowl(ball, hand);
  const shot = alignShotToAngle(fixShot(track.shot || synthShot(ball, hand)), hand);
  const preferBat = want === "batter" || (want === "auto" && ball.side === "batting");
  const synthetic = !ball.track && !(ball.report && ball.path);
  // Carry/distance is only known when a measured carry survived the plausibility
  // gate. Without it the 3D view may show the launch direction, but must never
  // draw a landing arrow at an invented 20 m default.
  const carryKnown = Number.isFinite(ball.carry) && ball.carry > 0;
  if (shot && (preferBat || !bowl)) {
    return {
      mode: "batter", synthetic,
      report: {
        path: shot.path,
        direction: { angleDeg: shot.angleDeg, region: shot.region },
        distance: carryKnown ? shot.distance : null,
        carryKnown,
      },
      points: shot.flight?.length ? shot.flight : shot.path.slice(0, 2),
      has: { bowl: Boolean(bowl), shot: true },
    };
  }
  if (bowl) {
    return {
      mode: "bowler", synthetic,
      report: { path: bowl.path, bounce: bowl.bounce },
      points: bowl.path,
      has: { bowl: true, shot: Boolean(shot) },
    };
  }
  return null;
}

export { PITCH_M };
