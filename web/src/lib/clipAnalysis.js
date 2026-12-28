// clipAnalysis.js — pixel tracks of one clip in, one validated ball out.
// The app and the tests run this same function, so every fallback and every
// validation rule here is covered. Pure: no DOM, no React.
import { batFlow } from "./batFlow.js";
import { batSpeed3d } from "./biomech.js";
import { BALL_D, DRAG_K, PITCH_M, TENNIS_DRAG_K, toWorld } from "./cricketMath.js";
import { groundDepth, lengthZone, lineZone, regionForAngle, relativeX, trackToWorld } from "./pitch.js";
import { fitDepthAt } from "./depth.js";
import { withBounce } from "./bounceSeen.js";
import { groundSeen } from "./groundSeen.js";
import { calibrateFromStumps } from "./crease.js";
import { fitFlight, flightErrors } from "./flightFit.js";
import { analyseTracks } from "./delivery.js";
import { camForEnd, detectCameraEnd, resolveCameraEnd } from "./cameraEnd.js";
import { cleanPixelTrack, contactTimeOf, stitchTracks } from "./trackGuard.js";
import { batterMotion } from "./batterMotion.js";
import { applyPlausibilityGate } from "./plausibility.js";
import { nameShot } from "./battingCharts.js";
import { estimateRuns } from "./match.js";
import { batReach, deliveryFlight, deliveryLegs, deliverySpeeds, paceFromBounce, releasePace } from "./releasePace.js";

// Bat contact happens at the striker (z ≈ 0–3 m). A shot that starts on the
// bowler's half means the clip was reconstructed from the wrong camera end.
const contactAtWrongEnd = (ball, pitchLen) => {
  if (!ball?.contact) return false;
  const s = ball.shotResult?.path?.[0] ?? ball.path?.[0];
  return Boolean(s && Number.isFinite(s.z) && s.z > pitchLen * 0.5);
};

const headingWrong = (ball) => Boolean(ball?.flight?.issues?.some((i) => i.id === "heading" && i.level === "error"));

/**
 * Net practice: the tracker often first sees the ball after it has struck a
 * side net and come back across the pitch. Then the tracked path is the
 * rebound, not the shot. Recognised in the image, where it needs no depth:
 * the tracked ball appears long after the hit (≥ 0.3 s: any real shot is
 * metres away by then) yet still beside the batter, moving sideways back
 * across the batter's line.
 * @param ball   analysed ball (path: post-contact points carrying pixel u, v)
 * @param batter batter box [x1, y1, x2, y2] in the same pixels
 * @returns true when the ball's flight is a rebound off a side net.
 */
export function sideNetRebound(ball, hitT, batter) {
  const post = (ball?.path || []).filter((p) => [p.t, p.u, p.v].every(Number.isFinite));
  if (!ball?.contact || !Number.isFinite(ball.angleDeg) || !Number.isFinite(hitT) || !batter || post.length < 5) return false;
  const p0 = post[0];
  const bw = batter[2] - batter[0], bh = batter[3] - batter[1], cu = (batter[0] + batter[2]) / 2;
  if (p0.t - hitT < 0.3) return false;
  const rel = p0.u - cu;
  const beside = Math.abs(rel) < bw * 1.5 && p0.v > batter[1] && p0.v < batter[3] + bh;
  const k = Math.min(post.length - 1, 6);
  const du = post[k].u - p0.u, dv = post[k].v - p0.v;
  const sideways = Math.abs(du) > Math.abs(dv) && Math.abs(du) > bw * 0.5;
  return beside && sideways && (rel * du < 0 || Math.abs(rel) < bw * 0.25);
}

/** The shot that made a side-net rebound: the net reverses only the sideways travel. */
function mirrorShot(ball) {
  const flip = (side) => (side === "off" ? "leg" : side === "leg" ? "off" : side);
  const deg = -ball.angleDeg, region = regionForAngle(deg);
  ball.angleDeg = deg;
  ball.shot = region;
  ball.shotFrom = "net rebound";
  if (ball.angles?.bat) ball.angles.bat = { ...ball.angles.bat, shotDeg: Math.round(deg * 10) / 10, region, shotSide: flip(ball.angles.bat.shotSide) };
  if (ball.shotResult?.direction) ball.shotResult = { ...ball.shotResult, direction: { ...ball.shotResult.direction, angleDeg: deg, region, side: flip(ball.shotResult.direction.side) } };
  if (ball.landing) ball.landing = { ...ball.landing, x: -ball.landing.x };
  // A ball rolling back off a net says nothing about how high the shot went.
  if (ball.angles?.bat) ball.angles.bat = { ...ball.angles.bat, launchDeg: null, plane: null, maxHeightM: null, hangS: null };
}

const DELIVERY_KEYS = ["flight", "lengthM", "lengthZone", "line", "lineSide", "movement", "moveCm", "swingKind", "bounce", "pace", "bowlReport"];

/**
 * The delivery read from its own track, joined to a shot seen only later.
 * The engine refuses to glue a delivery and a shot across a gap (they may be
 * two balls), but the batter's swing is a witness: when the swing falls after
 * the delivery ends and before the shot track starts, both are the same ball
 * (the bowler or the bat hid it in between, or it was caught off a net).
 * Returns true when delivery data was added to `ball`.
 */
export function graftDelivery(ball, worlds, hitT, opts) {
  if (!ball?.contact || Number.isFinite(ball.lengthM) || !Number.isFinite(hitT)) return false;
  const shotStart = (ball.path || []).find((p) => Number.isFinite(p.t))?.t;
  if (!Number.isFinite(shotStart) || shotStart < hitT - 0.05) return false;
  const before = (worlds || []).filter((w) => w.length >= 6 && w[w.length - 1].t <= hitT + 0.15 && w[w.length - 1].t >= hitT - 0.6);
  if (!before.length) return false;
  const r = analyseTracks(before, { ...opts, side: "bowling" });
  if (!r.ok || !Number.isFinite(r.ball.lengthM) || !r.ball.flight?.ok) return false;
  for (const k of DELIVERY_KEYS) if (r.ball[k] !== undefined) ball[k] = r.ball[k];
  if (!ball.pace && Number.isFinite(r.ball.speed)) ball.pace = { kmh: r.ball.speed };
  ball.angles = { ...(ball.angles || {}), bowl: r.ball.angles?.bowl ?? null };
  ball.bowlReport = ball.bowlReport || r.ball.report;
  const end = before.map((w) => w[w.length - 1].t).sort((a, b) => b - a)[0];
  ball.merge = { gapS: Math.round((shotStart - end) * 100) / 100, via: "batter swing" };
  delete ball.mergeRejected;
  return true;
}

const PERSON_H = 1.6;     // batter in stance, helmet to boots (m), as batterMotion.js
const STRIKER_Z = 1.0;    // the striker's usual distance in front of the stumps (m)

/**
 * Camera zoom and tilt from the batter. A person model gives the batter's
 * whole height in pixels; the striker stands at the crease, a known distance
 * from a camera at either end. So pixels-per-metre at the batter gives the
 * focal length, and the batter's feet (on the ground) with the camera height
 * give the horizon, hence the tilt. Phone clips rarely match the default lens
 * setting (a zoomed video can be 3x off), and ball size alone cannot fix it.
 */
export function calibrateFromBatter(players, camC, height) {
  const b = players?.batter;
  if (!b || !(players.detector === "yolo" || players.detector === "hog")) return null;
  const hPx = b[3] - b[1];
  if (!(hPx > height * 0.03 && hPx < height * 0.7) || !Number.isFinite(camC.z0)) return null;
  const zb = Math.abs(camC.z0 - STRIKER_Z);
  const pxm = hPx / PERSON_H;
  const f = zb * pxm;
  const horizon = b[3] - pxm * (camC.height ?? 1.6);
  const tiltDeg = (Math.atan((camC.cy - horizon) / f) * 180) / Math.PI;
  if (!(f > 200 && f < 30000) || !(tiltDeg > -10 && tiltDeg < 45)) return null;
  return { ...camC, f, tiltDeg, calibrated: "batter" };
}

/** A phone's main camera (26-27 mm equivalent) as a share of the long side in pixels. */
const PHONE_FOCAL = 0.78;

const TENNIS_BALL_D = 0.067;   // the yellow-green ball the colour path follows (m)

/**
 * Same calibration when the clip says which lens filmed it: the focal length is
 * known, so the batter's height gives how far away the camera stood instead of
 * the other way round. Nets are short: a camera 10 m from the batter read as
 * 24 m away makes every speed more than twice too high.
 */
export function calibrateFromLens(lens, players, camC, height) {
  const b = players?.batter, f = lens?.focalPx;
  if (!b || !(f > 200) || !(players.detector === "yolo" || players.detector === "hog")) return null;
  const hPx = b[3] - b[1];
  if (!(hPx > height * 0.03 && hPx < height * 0.7)) return null;
  const pxm = hPx / PERSON_H, dist = f / pxm;
  if (!(dist > 4 && dist < 60)) return null;
  const horizon = b[3] - pxm * (camC.height ?? 1.6);
  const tiltDeg = (Math.atan((camC.cy - horizon) / f) * 180) / Math.PI;
  if (!(tiltDeg > -25 && tiltDeg < 45)) return null;
  // `dist` runs along the view; a tilted phone's distance over the ground to those feet is a little more or less.
  const th = (tiltDeg * Math.PI) / 180, flat = dist * Math.cos(th) + (((camC.cy - b[3]) * dist) / f) * Math.sin(th);
  return { ...camC, f, tiltDeg, z0: STRIKER_Z - camC.facing * flat, batterDist: dist, calibrated: "lens" };
}

/**
 * Ball sizes that agree with the two distances the picture fixes far better than
 * a 15 px ball can: it bounces on the ground (its pixel row gives the distance)
 * and it meets the bat at the batter. Size still gives the speed towards or away
 * from the camera; each stretch is only shifted, never rescaled, onto its anchor.
 * An anchor that disagrees with the size by more than 40 % is not used.
 */
export function anchorPathDepth(pts, camC, { bounceT = null, contactT = null, landT = null, colour = null, missed = false } = {}) {
  const ts = pts.map((p) => p.t);
  const size = pts.map((p) => (camC.f * ballMake(colour).ballD) / Math.max(1, p.d));
  // A stretch too short to measure its own speed shares the line next to it.
  const knots = [Number.isFinite(bounceT) && bounceT - ts[0] >= 0.25 ? bounceT : null, contactT,
    Number.isFinite(landT) && Number.isFinite(contactT) && landT - contactT >= 0.25 ? landT : null];
  const fit = pts.length >= 6 ? fitDepthAt(ts, size, knots) : null;
  const depth = (t, i) => (fit ? fit.predict(t) : size[i]);
  const anchor = (t, target) => {
    if (!Number.isFinite(t)) return null;
    const i = ts.reduce((b, q, k) => (Math.abs(q - t) < Math.abs(ts[b] - t) ? k : b), 0);
    const want = target(pts[i]), got = depth(ts[i], i);
    return Math.abs(ts[i] - t) <= 0.05 && want > 0 && got > 0 && want / got > 0.6 && want / got < 1.4 ? { t, dz: want - got } : null;
  };
  const a = anchor(bounceT, (p) => groundDepth(p.v, camC));
  const b = anchor(contactT, () => camC.batterDist);
  const shift = (t) => {
    if (!a || !b) return (a || b)?.dz ?? 0;
    const k = Math.max(0, Math.min(1, (t - a.t) / (b.t - a.t)));
    return a.dz + (b.dz - a.dz) * k;
  };
  // Never on the ground, so nothing on the way in gives its distance but the way it fell.
  const full = Number.isFinite(bounceT) ? null : deliveryFlight(pts, camC, { contactT, missed }, ballMake(colour));
  // Down to where it pitched, and up again to the bat: gravity on both ways, and the ground between them.
  const legs = Number.isFinite(bounceT) ? deliveryLegs(pts, camC, { bounceT, contactT }, ballMake(colour)) : null;
  const leg = (t) => (!legs ? null : t <= bounceT ? legs.down?.(t) : Number.isFinite(contactT) && t <= contactT ? legs.up?.(t) : null);
  const bySize = (i) => (full && ts[i] < full.until ? full.depth(ts[i]) : leg(ts[i]) ?? depth(ts[i], i) + shift(ts[i]));
  // After the hit, a single flight through position and size replaces size alone.
  const flight = shotFlight(pts, camC, { contactT, landT, colour });
  const lastIn = flight ? pts.reduce((k, p, i) => (p.t <= flight.until ? i : k), -1) : -1;
  const carryOn = lastIn >= 0 ? flight.depth(ts[lastIn]) - bySize(lastIn) : 0;
  return pts.map((p, i) => {
    const z = !flight || p.t <= contactT ? bySize(i) : i <= lastIn ? flight.depth(p.t) : bySize(i) + carryOn;
    return { ...p, d: (camC.f * BALL_D) / Math.max(0.5, z) };
  });
}

/**
 * The flight off the bat, over the longest stretch that one flight explains:
 * a net or the ground ends it, and what comes after must not bend it.
 */
export function shotFlight(pts, camC, { contactT = null, landT = null, colour = null } = {}) {
  if (!Number.isFinite(contactT) || !(camC.batterDist > 1)) return null;
  const end = Math.min(Number.isFinite(landT) ? landT : Infinity, pts[pts.length - 1].t);
  for (const span of [1.4, 0.8, 0.5, 0.35, 0.22, 0.14]) {
    const until = Math.min(end, contactT + span);
    if (span !== 0.14 && end < contactT + span * 0.7) continue;
    const fit = fitFlight(pts.filter((p) => p.t <= until), camC, { t0: contactT, z0: camC.batterDist, ...ballMake(colour) });
    // Too short a look to tell its speed along the view: leave it to the size.
    if (fit?.okPx && fit.vzSd <= 8) return { ...fit, until };
  }
  return null;
}

/** The ball in play: yellow-green and red net balls fly like tennis balls, a white one is a cricket ball. */
const ballMake = (colour) => (colour === "white" ? { ballD: BALL_D, drag: DRAG_K } : { ballD: TENNIS_BALL_D, drag: TENNIS_DRAG_K });

/**
 * A hit ball seen for two to five frames: the bowler's back or the edge of the
 * picture hid it. One flight from the bat through those frames (gravity, never
 * under the ground) still says which way it went, with a wide error.
 * @returns {{ frames:number, flight:object }|null}
 */
export function briefShot(pts, camC, { contactT = null, contactU = null, contactV = null, colour = null } = {}) {
  if (![contactT, contactU, contactV].every(Number.isFinite) || camC.calibrated !== "lens" || !(camC.batterDist > 1)) return null;
  const after = pts.filter((p) => p.t > contactT);
  if (after.length < 2 || after.length > 5 || after[after.length - 1].t - contactT > 0.25) return null;
  const fit = fitFlight(after, camC, { t0: contactT, z0: camC.batterDist, ...ballMake(colour), brief: { u: contactU, v: contactV } });
  return fit?.okPx && Number.isFinite(fit.vzSd) ? { frames: after.length, flight: { ...fit, until: after[after.length - 1].t } } : null;
}

/** The bat met it, but too little of the shot was seen to say where it went: not a dot ball, and no runs are made up. */
function hitNotMeasured(ball, frames) {
  const reason = `The ball was hit, but only ${frames} frame${frames === 1 ? "" : "s"} of the shot could be followed: something hid it, or it left the picture`;
  Object.assign(ball, { contact: true, shot: "Shot not measured", runs: null, batterRuns: null, dot: null, runUnverified: true,
    runDetail: { runs: null, label: "unverified", reason, confidence: 0, unverified: true } });
  ball.fallbacks.push({ id: "shot-not-seen", level: "warn", label: "Shot not measured", detail: `${reason}.` });
}

/** Sizes far off their neighbours (blur, a mesh in front) take the local median. */
export function steadySizes(pts) {
  return pts.map((p, i) => {
    const near = pts.slice(Math.max(0, i - 3), i + 4).map((q) => q.d).sort((a, b) => a - b);
    const mid = near[Math.floor(near.length / 2)];
    return near.length >= 5 && mid >= 4 && (p.d < 0.72 * mid || p.d > 1.35 * mid) ? { ...p, d: mid } : p;
  });
}

/**
 * How firmly the ball's size fixes the shot direction: the same flight is read
 * again from two halves of the size readings after contact. Returns the widest
 * disagreement in degrees, or null when it cannot be tested.
 */
export function directionSpread(read, tracks, contactT) {
  const base = read(tracks);
  if (!Number.isFinite(base) || !Number.isFinite(contactT)) return null;
  const half = (odd) => tracks.map((pts) => {
    const after = pts.map((p, i) => i).filter((i) => pts[i].t > contactT);
    const keep = after.filter((_, k) => k % 2 === odd);
    if (keep.length < 4) return pts;
    return pts.map((p, i) => {
      if (!after.includes(i) || keep.includes(i)) return p;
      const [a, b] = [...keep].sort((x, y) => Math.abs(x - i) - Math.abs(y - i));
      return { ...p, d: (pts[a].d + pts[b].d) / 2 };
    });
  });
  const off = [0, 1].map((k) => read(half(k))).filter(Number.isFinite)
    .map((x) => Math.abs(((x - base + 540) % 360) - 180));
  return off.length ? Math.max(...off) : null;
}

/**
 * How far below level the line from the batter's shoulders to the ball is at
 * contact (degrees). Read in the picture, so ball-size depth plays no part.
 */
export function batSlopeAtContact(pts, players, contactT, at = null) {
  const near = (list) => (list || []).reduce((b, p) => (!b || Math.abs(p.t - contactT) < Math.abs(b.t - contactT) ? p : b), null);
  // `at`: where the engine placed the contact between two frames.
  const p = at && Number.isFinite(at.u) && Number.isFinite(at.v) ? { ...at, t: contactT } : near(pts), b = near(players?.batterTrack);
  if (!Number.isFinite(contactT) || !p || Math.abs(p.t - contactT) > 0.03) return null;
  const slope = (x, shoulderV) => Math.round((Math.atan2(p.v - shoulderV, Math.abs(p.u - x)) * 180) / Math.PI);
  if (b?.box && Math.abs(b.t - contactT) <= 0.06) {
    const [x1, y1, x2, y2] = b.box;
    return y2 > y1 ? slope((x1 + x2) / 2, y1 + 0.2 * (y2 - y1)) : null;
  }
  // The person detector lost the batter here but the pose did not: shoulders
  // and hips give the same angle (median 2° apart, 8° at most, on 14 net clips).
  const j = near((players?.swing || []).filter((s) => [5, 6, 11, 12].every((k) => s.joints?.[k])));
  if (!j || Math.abs(j.t - contactT) > 0.03) return null;
  return slope((j.joints[11][0] + j.joints[12][0]) / 2, (j.joints[5][1] + j.joints[6][1]) / 2);
}

/** Ball size is no use for depth: tiny, or jumping more than 3x within the track. */
function sizeUnreliable(pts) {
  const ds = pts.map((p) => p.d).filter((d) => d > 0).sort((a, b) => a - b);
  if (ds.length < 4) return true;
  const q = (k) => ds[Math.floor((ds.length - 1) * k)];
  return q(0.5) < 4 || q(0.9) / q(0.1) > 3;
}

/** World point nearest a measured time, used to check where the bat met the ball. */
function worldPointAt(worlds, t) {
  if (!Number.isFinite(t)) return null;
  let best = null;
  for (const w of worlds || []) {
    for (const p of w || []) {
      if (!Number.isFinite(p?.t) || !Number.isFinite(p?.z)) continue;
      const d = Math.abs(p.t - t);
      if (!best || d < best.d) best = { p, d };
    }
  }
  return best?.p || null;
}

/** Where the ball pitched, from the ground it touched. Needs no flight before it: a video may start just then. */
function pitchedAt(ball, pts, cam, bp, hand) {
  const p = pts.reduce((a, q) => (Math.abs(q.t - bp.bounceT) < Math.abs(a.t - bp.bounceT) ? q : a)), z = groundDepth(p.v, cam);
  if (Math.abs(p.t - bp.bounceT) > 0.02 || !z) return;
  const w = toWorld({ ...p, d: (cam.f * BALL_D) / z }, cam), off = (groundDepth(p.v - 6, cam) ?? z) - z;
  if (!(w.z > -0.5 && w.z < PITCH_M)) return;
  // The ball's middle, the lens and the camera height are each a little off: six pixels covers them.
  ball.lengthErrM = Math.max(0.2, Math.round(off * 10) / 10);
  if (Number.isFinite(ball.lengthM)) return;
  const xr = relativeX(w.x, hand), line = lineZone(xr);
  Object.assign(ball, { lengthM: Math.max(0, w.z), lengthZone: lengthZone(w.z).label, line: line.label, lineSide: line.side, bounce: { x: w.x, z: w.z, xr } });
}

/** Angles that were not really seen are taken back: a figure is measured or it is missing. */
function settleAngles(ball, pts, bp, speeds, { facing, hand }) {
  const a = ball.angles?.bowl;
  if (!a) return;
  const next = { ...a }, end = bp.bounceT ?? bp.contactT;
  if (Number.isFinite(bp.bounceT)) {
    // Read from the two fitted flights. Two or three frames between the pitch and the bat say nothing about an angle.
    const turn = speeds?.turnDeg == null ? null : relativeX(speeds.turnDeg * facing, hand);
    Object.assign(next, { entryDeg: speeds?.inDeg ?? null, bounceDeg: speeds?.outDeg ?? null, deviationDeg: turn,
      deviationLabel: turn == null ? null : Math.abs(turn) < 1 ? "Held its line" : `${Math.abs(turn).toFixed(1)}° toward ${turn > 0 ? "off" : "leg"}` });
  }
  // The video starts with the ball already well on its way: that is not where it was let go.
  if (Number.isFinite(end) && (end - pts[0].t < 0.3 || a.releaseHeightM < 1.2)) Object.assign(next, { releaseHeightM: null, releaseCm: null, releaseSide: null, releaseDeg: null, lateStart: true, ...(end - pts[0].t < 0.15 ? { approachDeg: null, approachLabel: null } : {}) });
  ball.angles = { ...ball.angles, bowl: next };
}

function runEnd(end, tracks, cam, pitchLen, opts, calib = null) {
  const camC0 = camForEnd(end, cam, pitchLen);
  let camC = (calib && ((calib.ballPath && calibrateFromStumps(calib.crease, calib.players, camC0, calib.height))
    || (calib.ballPath && calibrateFromLens(calib.lens, calib.players, camC0, calib.height))
    || calibrateFromBatter(calib.players, camC0, calib.height))) || camC0;
  let bp = calib?.ballPath;
  if (bp) {
    // The whole path was seen and its bounce and contact times measured.
    let steady = tracks.map(steadySizes);
    // The ball pitched between two frames: put that moment into its path.
    if (steady.length && camC.calibrated === "lens") {
      const exact = withBounce(steady[0], bp);
      steady = [exact.pts, ...steady.slice(1)]; bp = exact.path;
      const reach = batReach(steady[0], camC, bp, ballMake(bp.colour));
      if (reach > 1 && reach < camC.batterDist - 0.3) camC = { ...camC, batterDist: reach };
    }
    const make = ballMake(bp.colour), short = briefShot(steady[0], camC, bp);
    // The ball in, as seen, then the flight that explains the few frames after the bat.
    const joined = (pts) => {
      const n = Math.max(6, Math.round((short.flight.until - bp.contactT) * 240));
      const times = Array.from({ length: n + 1 }, (_, i) => bp.contactT + ((short.flight.until - bp.contactT) * i) / n);
      return [...anchorPathDepth(pts.filter((p) => p.t < bp.contactT - 0.004), camC, bp),
        ...short.flight.seen(times).map(({ z, ...p }) => ({ ...p, d: (camC.f * BALL_D) / Math.max(0.5, z), fitted: true }))];
    };
    const toWorlds = (list) => list.map((pts, k) => (short && k === 0
      ? trackToWorld(joined(pts), camC, { smoothHalf: 0, regularize: false })
      : camC.calibrated === "lens"
      ? trackToWorld(anchorPathDepth(pts, camC, bp), camC, { smoothHalf: 0, regularize: false })
      : trackToWorld(pts, camC, { knots: [bp.bounceT, bp.contactT, bp.landT] }))).filter((wl) => wl.length >= 4);
    const ws = toWorlds(steady);
    // A net is shorter than a pitch: the ball cannot start behind the camera.
    const len = camC.calibrated === "lens" ? Math.min(pitchLen, Math.max(5, Math.abs(camC.z0))) : pitchLen;
    // Seen to land and come down again: what the ground did to it is measured, not assumed.
    const after = groundSeen(steady[0], camC, bp, make.drag);
    const read = (wl) => analyseTracks(wl, { ...opts, pitchLen: len, pathMeasured: true, drag: make.drag, after, ...(short?.flight.landT ? { landT: short.flight.landT } : {}) });
    const result = read(ws);
    if (result.ok && camC.calibrated === "lens") {
      result.ball.distanceFrom = camC.from === "stumps" ? "stumps" : "lens";
      result.ball.lensAssumed = calib.lens?.assumed === true;
      const speeds = deliverySpeeds(steady[0], camC, bp, make);
      if (Number.isFinite(bp.bounceT)) pitchedAt(result.ball, steady[0], camC, bp, opts.hand);
      settleAngles(result.ball, steady[0], bp, speeds, { facing: camC.facing, hand: opts.hand });
      if (speeds) result.ball.deliverySpeeds = speeds;
      const pace = releasePace(steady[0], camC, bp, make) || paceFromBounce(speeds);
      if (pace) {
        result.ball.pace = pace;
        if (result.ball.side !== "batting") result.ball.speed = Math.round(pace.kmh);
      }
    }
    if (result.ok && result.ball.contact) {
      const spread = short ? null : directionSpread((list) => { const q = read(toWorlds(list)); return q.ok && q.ball.contact ? q.ball.angleDeg : null; }, steady, bp.contactT);
      result.ball.directionSpreadDeg = spread == null ? null : Math.round(spread);
      // Runs are replayed across this ball's own measured error.
      const flight = short ? short.flight : camC.calibrated === "lens" ? shotFlight(steady[0], camC, bp) : null;
      const errors = flight && flightErrors(flight);
      // So few frames: the assumed lens and the batter's distance weigh more than the fit admits.
      if (short && errors) Object.assign(errors, { angleDeg: Math.max(15, errors.angleDeg), speed: Math.max(0.15, errors.speed) });
      if (errors && result.ball.shotResult) {
        result.ball.shotFit = { missPx: Math.round(flight.rmsPx * 10) / 10, seconds: Math.round((flight.until - bp.contactT) * 100) / 100 };
        result.ball.shotResult.errors = errors;
        if ((short || errors.angleDeg > 12) && result.ball.directionQuality?.ok !== false) {
          result.ball.directionQuality = { ...(result.ball.directionQuality || {}), ok: false, approx: true, confidence: "low", ...(short ? { frames: short.frames, depth: "weak", sizeT: null } : {}),
            reason: `Direction could be about ${Math.round(errors.angleDeg)}° either way: only ${short ? `${short.frames} frames` : `${result.ball.shotFit.seconds} s`} of the shot ${short ? "were" : "was"} seen` };
        }
        // How much of the distance was watched, not worked out.
        const [from, to] = flight.seen([bp.contactT, flight.until]).map((p) => toWorld({ ...p, d: (camC.f * BALL_D) / Math.max(0.5, p.z) }, camC));
        result.ball.shotResult.seen = { m: Math.hypot(to.x - from.x, to.z - from.z), s: flight.until - bp.contactT, ground: false };
        const d = estimateRuns(result.ball.shotResult, { ropeM: opts.ropeM, fieldKey: opts.fieldKey });
        Object.assign(result.ball, { runDetail: d, runs: d.runs, batterRuns: d.runs, dot: d.runs === 0 });
      }
      if (after && result.ball.shotResult) result.ball.shotResult.seen = { m: after.airM + after.hopM, s: after.untilT - bp.contactT, ground: true };
      if (spread > 20 && result.ball.directionQuality?.ok !== false) {
        result.ball.directionQuality = { ...(result.ball.directionQuality || {}), ok: false, approx: true, confidence: "low",
          reason: `Direction could be about ${Math.round(spread)}° either way: the ball's size barely changes after contact` };
      }
    }
    return { end, worlds: ws, cam: camC, result };
  }
  const worlds = tracks.map((pts) => trackToWorld(pts, camC)).filter((wl) => wl.length >= 4);
  let run = { end, worlds, cam: camC, result: analyseTracks(worlds, { ...opts, pitchLen }) };
  // A low shot of a ball too small to size: place it on the ground plane from
  // the hit on. Size-depth noise otherwise swings the direction toward the
  // camera (a square shot reads as nearly straight). Needs the calibrated camera.
  const hitT = calib?.hitT;
  const ball = run.result.ok ? run.result.ball : null;
  // Tried for a low shot, or when the size-based reading found nothing at all.
  const lowShot = ball ? ball.contact && !((ball.angles?.bat?.launchDeg ?? 0) > 18 || (ball.angles?.bat?.maxHeightM ?? 0) > 2.5) : true;
  if (camC.calibrated && Number.isFinite(hitT) && lowShot) {
    const after = tracks.flat().filter((p) => p.t >= hitT);
    if (after.length >= 5 && sizeUnreliable(after)) {
      const gw = tracks.map((pts) => trackToWorld(pts, camC, { groundFrom: hitT })).filter((wl) => wl.length >= 4);
      const gr = analyseTracks(gw, { ...opts, pitchLen });
      if (gr.ok && gr.ball.contact && Number.isFinite(gr.ball.angleDeg)) {
        gr.ball.shotDepth = "ground";
        // On the ground plane the ball has no height to read: launch is level,
        // and the height at the hit is unknown (not the ground it was placed on).
        const bat = gr.ball.angles?.bat;
        if (bat) gr.ball.angles.bat = { ...bat, launchDeg: 0, plane: "Along the ground", maxHeightM: null, contactHeightM: null, contactBand: null };
        run = { end, worlds: gw, cam: camC, result: gr };
      }
    }
  }
  // A far, few-pixel ball can have a diameter that says "mid-pitch" while its
  // pixels put the bat contact at the batter's feet. Camera geometry reads that
  // contact row on the ground; when the ball then rises, the ground plane is no
  // longer a valid flight, so anchor only the contact depth to the batter and
  // keep the measured size-based shape of the shot.
  // The striker stands at the batter's end in world coordinates regardless of
  // which end the camera is at. Using pitchLen-1 for a batter-end camera put the
  // striker at the bowler's end and inverted contactFar on those clips.
  const strikerZ = STRIKER_Z;
  const sizeContact = worldPointAt(run.worlds, ball?.contactT ?? hitT);
  const contactFar = Boolean(sizeContact && Math.abs(sizeContact.z - strikerZ) > 5);
  if (camC.calibrated && Number.isFinite(hitT) && ball?.contact && contactFar) {
    const gw = tracks.map((pts) => trackToWorld(pts, camC, { groundFrom: hitT })).filter((wl) => wl.length >= 4);
    const groundContact = worldPointAt(gw, hitT);
    if (groundContact && Math.abs(groundContact.z - strikerZ) < 6) {
      const post = run.worlds.flat().filter((p) => Number.isFinite(p?.t) && Number.isFinite(p?.y) && p.t >= hitT);
      const rising = post.length >= 4 && post[post.length - 1].y - post[0].y > 0.3;
      const groundEndsOffPitch = gw.some((w) => w.some((p) => p.t >= hitT && (p.z < -2 || p.z > pitchLen + 2)));
      if (rising || groundEndsOffPitch) {
        const dz = groundContact.z - sizeContact.z;
        const shifted = run.worlds.map((w) => w.map((p) => (p.t < hitT - 0.02 ? p : { ...p, z: p.z + dz })));
        const sr = analyseTracks(shifted, { ...opts, pitchLen });
        const anchored = worldPointAt(shifted, hitT);
        if (sr.ok && sr.ball.contact && Number.isFinite(sr.ball.angleDeg)
            && anchored && Math.abs(anchored.z - strikerZ) < 6) {
          sr.ball.shotDepth = "size, contact anchored by batter camera";
          run = { end, worlds: shifted, cam: camC, result: sr };
        }
      }
    }
  }
  return run;
}

/** What the full ball path says about the delivery before the batter met it. */
export function deliveryRead(pts, bp) {
  const end = Number.isFinite(bp.contactT) ? bp.contactT : pts[pts.length - 1].t;
  const before = pts.filter((p) => p.t <= end);
  return { bounced: Number.isFinite(bp.bounceT), reached: Number.isFinite(bp.contactT) || Boolean(bp.missed),
    seenS: before.length >= 5 ? Math.round((before[before.length - 1].t - before[0].t) * 100) / 100 : 0 };
}

/**
 * @param res      { pts, alternatives:[{pts}], width, height } from either engine
 * @param opts     { cam, cameraEnd:"auto"|"bowler"|"batter", side, hand, pitchLen, ropeM, fieldKey, n, ms }
 * @returns {{ ok:true, ball, worlds } | { ok:false, reason }}
 *          ball carries camera, trackClean, sampleFps, contactT and its own fallbacks.
 */
export function analyseClipTracks(res, {
  cam = {}, cameraEnd = "auto", side = "bowling", hand = "right", pitchLen = PITCH_M, ropeM = 65, fieldKey, n, ms,
  lockEnd = false,
} = {}) {
  // lockEnd: the user films from one known end (the app records from the
  // front only). Nothing may flip it: a shot coming back at the camera looks
  // like a delivery from the other end and mirrored every label.
  if (lockEnd && cameraEnd !== "bowler" && cameraEnd !== "batter") lockEnd = false;
  const w = res?.width, h = res?.height;
  if (!(w > 0 && h > 0)) {
    return { ok: false, reason: "Could not read the video size, so the ball cannot be placed on the pitch. Try another file." };
  }
  if (hand !== "right" && hand !== "left") return { ok: false, reason: "Choose RH or LH batter before analysing." };
  // Clean every track first: drop invalid, repeated and one-frame-jump positions.
  const rawPts = res?.pts;
  if (!Array.isArray(rawPts)) {
    return { ok: false, reason: `Invalid track input: expected res.pts array, got ${rawPts === null ? 'null' : typeof rawPts}.` };
  }
  if (rawPts.length < 4) {
    const bad = rawPts.filter((p) => !(p && [p.t, p.u, p.v].every(Number.isFinite))).length;
    const noise = bad ? `; ${bad} unusable, so the tracker locked onto noise, not a ball` : "";
    return { ok: false, reason: `Not enough ball positions to analyse (${rawPts.length} point${rawPts.length === 1 ? '' : 's'} provided${noise}; need at least 4).` };
  }
  const main = cleanPixelTrack(rawPts, { width: w, height: h });
  if (main.pts.length < 4) {
    const r = main.report || {};
    const detail = `kept ${r.kept ?? 0}/${r.input ?? rawPts.length} (invalid ${r.invalid ?? 0}, duplicates ${r.duplicates ?? 0}, spikes ${r.spikes ?? 0}, static ${r.staticDrops ?? 0})`;
    return { ok: false, reason: `Ball track unusable after cleaning: ${detail}.` };
  }
  const alts = (res.alternatives || []).map((a) => cleanPixelTrack(Array.isArray(a) ? a : a?.pts, { width: w, height: h }).pts)
    .filter((p) => p.length >= 4);
  // Join the pieces of one ball path first (bounce blur, bat hiding the ball,
  // a dropped frame): one continuous path is what the analysis reads best.
  // The engine's full path is already joined; other paths are other balls.
  // A full toss that was missed has neither a bounce nor a hit, and is still a whole path.
  const ballPath = res.ballPath && (Number.isFinite(res.ballPath.contactT) || Number.isFinite(res.ballPath.bounceT) || res.ballPath.missed) ? res.ballPath : null;
  const stitched = ballPath ? { joined: 1, tracks: [main.pts] } : stitchTracks([main.pts, ...alts], { width: w, height: h });
  const tracks = stitched.joined ? stitched.tracks.filter((p) => p.length >= 4) : [main.pts, ...alts];
  const camC = { ...cam, cx: w / 2, cy: h / 2 };
  // Batter-based camera calibration (person model only) and the hit time the
  // engine read from the batter's swing; see calibrateFromBatter.
  const pl = res.players;
  const calib = pl?.batter ? {
    players: pl, height: h, ballPath, crease: res.crease,
    // Sent through a chat app or an editor, a clip loses its lens details. A phone's
    // main camera is then a far better guess than a camera a full pitch away.
    lens: res.lens?.focalPx > 0 ? res.lens : ballPath ? { focalPx: PHONE_FOCAL * Math.max(w, h), assumed: true } : null,
    hitT: Number.isFinite(pl.contact?.t) ? pl.contact.t : Number.isFinite(pl.swingT) ? pl.swingT : null,
  } : null;

  // Which end was the camera? It decides left/right, so it is read only from the
  // DELIVERY: the ball shrinks toward a batter filmed from behind the bowler and
  // grows when filmed from behind the batter. The shot must never be used: a
  // drive coming back at a camera behind the bowler also grows, which would
  // mirror every label. First guess: the earliest track (the delivery comes first).
  const earliest = [...tracks].sort((a, b) => a[0].t - b[0].t)[0];
  let detected = detectCameraEnd(earliest);
  let endInfo = lockEnd ? { end: cameraEnd, source: "setting", overridden: false } : resolveCameraEnd(cameraEnd, detected);
  // The engine found the batter's swing AFTER the ball track ended: the track
  // is the delivery, lost just before the bat (camera behind the bowler).
  // It must never be re-read as a shot that starts at "contact".
  const trackIsDelivery = res?.players?.swingCentre === "after-track";
  // The batter detector can confirm a soft contact that has no sharp turn in
  // the pixel track. Use its time, but never when it says the ball never
  // reached the batter. The shot splitter still bounce-checks it.
  const measuredContact = ballPath ? (ballPath.contactT ?? null) : pl && pl.ballReachedBatter !== false && Number.isFinite(pl.contact?.t)
    ? pl.contact.t
    : null;
  // A reliable person detector that says the ball never reached the batter is
  // stronger than a kink in the pixel path: that kink is a bounce, net or
  // fielder. Stop the browser half from inventing a bat contact there.
  // The same applies when the engine found no verified striker and timed no
  // swing: without a batter there is no way to time contact, so a short bowler
  // arm fragment must not turn into a shot. Unknown is not "no contact" for the
  // service, but here it must not be promoted to a measured bat strike either.
  const strikerUnverified = Boolean(pl) && (Boolean(pl.batterUnreliable) || !pl.batter);
  const timedByPerson = Number.isFinite(pl?.contact?.t) || Number.isFinite(pl?.swingT);
  const noContact = ballPath ? !Number.isFinite(ballPath.contactT) : Boolean(
    (pl?.batter && pl.ballReachedBatter === false && pl.batterPick?.reliable !== false) ||
    (strikerUnverified && !timedByPerson)
  );
  const analysis = { side, hand, ropeM, fieldKey, n, ms, trackIsDelivery, contactT: measuredContact, noContact,
    bounceT: ballPath?.bounceT ?? null, landT: ballPath?.landT ?? null };
  let run = runEnd(endInfo.end, tracks, camC, pitchLen, analysis, calib);

  // Then re-read the end from every ball position before bat contact only.
  // Without enough of the delivery (the bowler hid it, or the clip starts at
  // the shot) the first guess may have come from the SHOT: a drive coming back
  // to a camera behind the bowler grows and reads as "behind the batter",
  // mirroring mid-on to mid-off. So the clip decides only from ≥0.2 s and ≥6
  // positions of delivery; otherwise the setting (default: behind the bowler).
  const ct = run.result.ok ? contactTimeOf(run.result.ball).t : null;
  const seen = new Set();
  const pre = Number.isFinite(ct)
    ? tracks.flat().filter((p) => p.t < ct - 0.02).sort((a, b) => a.t - b.t)
      .filter((p) => { const k = Math.round(p.t * 1000); if (seen.has(k)) return false; seen.add(k); return true; })
    : [];
  // ...and those positions must behave like a delivery (bounce / valid flight),
  // not the start of a shot with bat contact found too late.
  const rb = run.result.ok ? run.result.ball : null;
  // A bounce is what a shot coming at the camera does not have.
  const deliveryLike = Boolean(rb && Number.isFinite(rb.lengthM));
  const deliverySeen = pre.length >= 6 && pre[pre.length - 1].t - pre[0].t >= 0.2 && deliveryLike;
  // A separate earlier track that ends before contact is the delivery itself.
  const firstIsDelivery = tracks.length > 1 && earliest.length >= 6 && Number.isFinite(ct) && earliest[earliest.length - 1].t < ct;
  // Delivery not seen: a shot coming toward the camera looks exactly like a
  // delivery filmed from the other end, so the clip cannot decide the end.
  if (run.result.ok && !lockEnd) {
    detected = deliverySeen ? detectCameraEnd(pre, { firstHalf: false })
      : firstIsDelivery ? detected : { end: null, confidence: "low", trend: 0 };
    const again = resolveCameraEnd(cameraEnd, detected);
    if (again.end !== endInfo.end) {
      endInfo = again;
      run = runEnd(endInfo.end, tracks, camC, pitchLen, analysis, calib);
    } else endInfo = again;
  }
  let camera = { end: endInfo.end, source: endInfo.source, overridden: endInfo.overridden, confidence: detected.confidence };

  const endWarning = [];
  // Physical cross-check: the delivery must travel toward the batter. If it runs
  // the other way, try the other end; switch only when that flight is valid.
  if (lockEnd) {
    // Fixed end: report a wrong-way flight, never switch.
    if (run.result.ok && headingWrong(run.result.ball)) {
      endWarning.push({ id: "camera-end-mismatch", level: "warn", label: "Ball direction unusual", detail: "The ball does not travel from the bowler to the batter as seen from the front camera. Check the selected section." });
    }
  } else if (run.result.ok && headingWrong(run.result.ball)) {
    const other = endInfo.end === "batter" ? "bowler" : "batter";
    const alt = runEnd(other, tracks, camC, pitchLen, analysis, calib);
    const canSwitch = alt.result.ok && !headingWrong(alt.result.ball) && alt.result.ball.flight?.ok && Number.isFinite(alt.result.ball.lengthM);
    if (canSwitch && cameraEnd === "auto") {
      run = alt;
      camera = { end: other, source: "flight", overridden: false, confidence: detected.confidence };
    } else if (canSwitch) {
      endWarning.push({ id: "camera-end-mismatch", level: "warn", label: "Camera end may be wrong", detail: "Ball direction suggests the opposite camera end. Result kept using your selected camera setting." });
    }
  } else if (!run.result.ok && endInfo.source !== "clip") {
    // Nothing found from an assumed end: the other end may be the real one.
    const other = endInfo.end === "batter" ? "bowler" : "batter";
    const alt = runEnd(other, tracks, camC, pitchLen, analysis, calib);
    const canSwitch = alt.result.ok && alt.result.ball.flight?.ok && !headingWrong(alt.result.ball);
    if (canSwitch && cameraEnd === "auto") {
      run = alt;
      camera = { end: other, source: "flight", overridden: false, confidence: detected.confidence };
    } else if (canSwitch) {
      endWarning.push({ id: "camera-end-mismatch", level: "warn", label: "Camera end may be wrong", detail: "Tracking fits better from the opposite camera end. Result kept using your selected camera setting." });
    }
  }

  // Physical cross-check on the shot: the bat meets the ball at the striker.
  // Shot-only clips (delivery hidden) cannot use the heading check above, and a
  // shot coming at the camera looks like a delivery from the other end; where
  // the contact lands on the pitch settles it.
  if (!lockEnd && run.result.ok && contactAtWrongEnd(run.result.ball, pitchLen)) {
    const other = camera.end === "batter" ? "bowler" : "batter";
    const alt = runEnd(other, tracks, camC, pitchLen, analysis, calib);
    const canSwitch = alt.result.ok && alt.result.ball.contact && !contactAtWrongEnd(alt.result.ball, pitchLen) && !headingWrong(alt.result.ball);
    if (canSwitch) {
      // The bat can only meet the ball at the striker's end. A result with the
      // hit at the bowler's end is impossible and mirrors the shot, so this
      // overrides even a manual setting (the way a confident clip does), and says so.
      const manual = cameraEnd !== "auto";
      run = alt;
      camera = { end: other, source: "contact", overridden: manual, confidence: detected.confidence };
      if (manual) endWarning.push({ id: "camera-end-mismatch", level: "warn", label: "Camera end corrected", detail: `Bat contact would be at the bowler's end with the camera behind the ${cameraEnd}; analysed with the camera behind the ${other} instead.` });
    }
  }

  if (!run.result.ok) {
    // Batting shot-only windows (camera behind batter, selected around contact):
    // accept a clear post-contact shot even when delivery was not visible.
    if (side === "batting" || side === "both") {
      const battingRuns = [];
      // Height does not depend on the camera end: a ball released high that
      // only comes down is a delivery. Read from the other end it would look
      // like a "straight drive" leaving the batter, so only the end that sees
      // it as a delivery may be tried. A shot starts low and rises.
      const probe = trackToWorld(earliest, camForEnd(endInfo.end, camC, pitchLen)).map((p) => p.y).filter(Number.isFinite);
      const deliveryShape = probe.length >= 4 && probe[0] > 1.2 && probe[probe.length - 1] < probe[0] - 0.5;
      const other = endInfo.end === "batter" ? "bowler" : "batter";
      for (const end of (deliveryShape || lockEnd) ? [endInfo.end] : [endInfo.end, other]) {
        const camTry = (calib && calibrateFromBatter(calib.players, camForEnd(end, camC, pitchLen), calib.height)) || camForEnd(end, camC, pitchLen);
        const worldsTry = tracks.map((pts) => trackToWorld(pts, camTry)).filter((wl) => wl.length >= 4);
        const r = analyseTracks(worldsTry, { ...analysis, side: "batting", pitchLen });
        if (r.ok && r.ball?.contact) battingRuns.push({ end, worlds: worldsTry, cam: camTry, result: r });
      }
      battingRuns.sort((a, b) => (b.result.ball?.path?.length || 0) - (a.result.ball?.path?.length || 0));
      if (battingRuns[0]) {
        run = battingRuns[0];
        const switched = run.end !== endInfo.end;
        endInfo = { ...endInfo, end: run.end, source: switched ? "batting-shot" : (endInfo.source || "batting-shot") };
        // The label must say which end the result was actually computed for.
        camera = { end: run.end, source: endInfo.source, overridden: endInfo.overridden, confidence: switched ? "low" : detected.confidence };
      }
    }
  }
  if (!run.result.ok) {
    return {
      ok: false,
      reason: endInfo.source === "clip" || lockEnd ? run.result.reason
        : `${run.result.reason} If the camera was behind the batter, set it under Camera & ground settings.`,
    };
  }
  const t = main.pts.map((p) => p.t);
  const sampleFps = t.length > 1 ? (t.length - 1) / Math.max(1e-3, t[t.length - 1] - t[0]) : null;
  const ball = {
    ...run.result.ball,
    ...(side === "both" ? { side: "both" } : {}),
    hand,
    camera,
    sampleFps: sampleFps ? Math.round(sampleFps) : null,
    contactT: contactTimeOf(run.result.ball).t,
    trackClean: main.report,
    // The ball was followed past the bat with no change of path: play and miss.
    ...(ballPath?.missed ? { missed: true } : {}),
    ...(ballPath && camera.end === "bowler" ? { batSlopeDeg: batSlopeAtContact(main.pts, pl, ballPath.contactT, { u: ballPath.contactU, v: ballPath.contactV }) } : {}),
    // The bat itself at contact, seen in the picture: 0 upright, 90 flat.
    ...(ballPath && camera.end === "bowler" ? { batContactDeg: batFlow({ players: pl })?.contactDeg ?? null } : {}),
    fallbacks: [...(endWarning || [])],
    ...(res.crease ? { crease: res.crease } : {}),
    // How much of the delivery itself was followed, and whether it bounced.
    ...(ballPath ? { deliveryRead: deliveryRead(main.pts, ballPath) } : {}),
  };
  // Where a ball that never pitched would have come down is not a length.
  if (ball.deliveryRead?.reached && !ball.deliveryRead.bounced && ball.deliveryRead.seenS >= 0.2) Object.assign(ball, { lengthM: null, lengthZone: "Full toss" });
  if (ballPath && Number.isFinite(ballPath.contactT) && !ball.contact) hitNotMeasured(ball, main.pts.filter((p) => p.t > ballPath.contactT).length);
  if (ball.lensAssumed) ball.fallbacks.push({ id: "lens-assumed", level: "warn", label: "Speeds assume a normal phone camera", detail: "This file no longer says which lens filmed it, as happens after sharing or editing. If the video was zoomed in, speed, length and carry are wrong. Use the original file for the best result." });
  // Footwork and bat swing (Python engine only: it reports the batter's box
  // and the bat's position per frame), placed in the ball's own world.
  if (res.players && (res.players.batterTrack?.length || res.players.swing?.length)) {
    try {
      // For footwork use real ball contact time when available; fall back to swingT
      // (player motion peak) only to locate the impact window. Never invent contact.
      const moveContactT = Number.isFinite(ball.contactT) ? ball.contactT
        : (Number.isFinite(res.players.contact?.t) ? res.players.contact.t
        : (Number.isFinite(res.players.swingT) ? res.players.swingT : null));
      const move = batterMotion(res.players, {
        cam: run.cam || camForEnd(camera.end, camC, pitchLen), pixelPts: tracks.flat(), hand, pitchLen,
        contactT: moveContactT,
      });
      if (move) ball.batterMove = move;
      // One bat speed everywhere: the 3D one, once the engine measured the bat's reach.
      if (res.players.swing?.some((p) => Number.isFinite(p.reach)) && Number.isFinite(moveContactT)) {
        ball.batSpeed = batSpeed3d(res.players.swing, res.players.contact?.t ?? moveContactT, ball);
        if (move) ball.batterMove.batKmh = ball.batSpeed.kmh;
      }
    } catch { /* footwork is extra: never lose the ball over it */ }
  }
  if (res.players?.batter && sideNetRebound(ball, calib?.hitT, res.players.batter)) {
    mirrorShot(ball);
    // The runs were worked out toward the wrong side of the field.
    if (ball.shotResult) {
      ball.runDetail = estimateRuns(ball.shotResult, { ropeM, fieldKey });
      ball.runs = ball.batterRuns = ball.runDetail.runs;
      ball.dot = ball.runs === 0;
    }
  }
  // Delivery hidden from the shot by a gap: join it through the batter's swing.
  if (pl?.detector === "yolo" || pl?.detector === "hog") {
    try { graftDelivery(ball, run.worlds, calib?.hitT, { ...analysis, pitchLen }); } catch { /* delivery is extra */ }
  }
  // Canonical plausibility gate: speed/carry/power unavailable when no pre-contact/size-depth artifact.
  // Compute preContactCount explicitly from track when contact time is known.
  // Unknown preContactCount means "not proven", not "absent" (plausibility gate respects this).
  const contactTForCount = Number.isFinite(ball.contactT) ? ball.contactT : (Number.isFinite(pl?.contact?.t) ? pl.contact.t : (Number.isFinite(pl?.swingT) ? pl.swingT : null));
  if (ball.preContactCount == null && Number.isFinite(contactTForCount)) {
    const pts = Array.isArray(ball.path) ? ball.path : [];
    ball.preContactCount = pts.filter((p) => Number.isFinite(p?.t) && p.t < contactTForCount - 0.02).length;
    ball.contactT = ball.contactT ?? contactTForCount;
  }
  const gatedBall = nameShot(applyPlausibilityGate(ball, { pitchLen, warnings: [...(ball.fallbacks || []), ...(res.warnings || [])] }));
  return { ok: true, ball: gatedBall, worlds: run.worlds };
}
