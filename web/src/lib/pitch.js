// pitch.js — bounce point, line, length and direction for both sides of the ball.
// Pure functions: no DOM, no React. Coordinates come from cricketMath.toWorld:
//   origin = batter's stumps on the ground, +z toward the bowler, y up,
//   +x = off side for a right-handed batter (see relativeX below).

import { BALL_D, BALL_R, PITCH_M, STUMP_W, fitLaunch, shotResult, toWorld } from "./cricketMath.js";
import { fitDepth, fitDepthAt, sizeTrend } from "./depth.js";

export const PITCH_W = 3.05;            // 10 ft
export const HALF_PITCH_W = PITCH_W / 2;
export const FT_PER_M = 3.280839895;

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

/** Hand-relative lateral position: always + = off side, - = leg side. */
export const relativeX = (x, hand = "right") => x * (hand === "left" ? -1 : 1);

/* ───────────── small numeric helpers ───────────── */

function fitPoly(ts, vs, degree) {
  const n = degree + 1;
  const m = Array.from({ length: n }, () => Array(n + 1).fill(0));
  for (let k = 0; k < ts.length; k++) {
    for (let i = 0; i < n; i++) {
      const p = ts[k] ** i;
      for (let j = 0; j < n; j++) m[i][j] += p * ts[k] ** j;
      m[i][n] += p * vs[k];
    }
  }
  for (let i = 0; i < n; i++) {
    let pivot = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(m[r][i]) > Math.abs(m[pivot][i])) pivot = r;
    if (Math.abs(m[pivot][i]) < 1e-12) return null;
    [m[i], m[pivot]] = [m[pivot], m[i]];
    const d = m[i][i];
    for (let c = i; c <= n; c++) m[i][c] /= d;
    for (let r = 0; r < n; r++) {
      if (r === i) continue;
      const f = m[r][i];
      if (!f) continue;
      for (let c = i; c <= n; c++) m[r][c] -= f * m[i][c];
    }
  }
  return m.map((row) => row[n]);
}

const evalPoly = (c, t) => c.reduce((acc, v, i) => acc + v * t ** i, 0);

function median(values) {
  const s = [...values].sort((a, b) => a - b);
  return s[Math.floor(s.length / 2)];
}

/** Ball diameter from a motion blob is noisy; smooth it before converting to depth. */
function smooth(values, half = 2) {
  return values.map((_, i) => median(values.slice(Math.max(0, i - half), Math.min(values.length, i + half + 1))));
}

/**
 * Camera depth of a ball rolling on the ground at pixel row v: where the
 * pixel's ray meets the plane y = ball radius. Null at or above the horizon.
 */
export function groundDepth(v, cam) {
  const th = (cam.tiltDeg * Math.PI) / 180;
  const den = Math.sin(th) - ((cam.cy - v) / cam.f) * Math.cos(th);
  if (!(den > 1e-4)) return null;
  const zc = (cam.height - BALL_R) / den;
  return zc > 0.3 && zc < 400 ? zc : null;
}

/**
 * Pixel track ({ t, u, v, d }) -> world points ({ t, x, y, z }, plus the source u, v, d).
 * opts.groundFrom: from this time on the ball is placed on the ground plane
 * instead of by its size (a small, noisy ball rolling along the ground).
 * opts.knots: measured times where the ball's speed changed (bounce, contact).
 */
export function trackToWorld(points, cam, { smoothHalf = 2, regularize = true, groundFrom = null, knots = null } = {}) {
  if (!points || points.length < 2 || !cam) return [];
  let ds = smooth(points.map((p) => Math.max(2, p.d || 10)), smoothHalf);
  if (Number.isFinite(groundFrom) && Number.isFinite(cam.f)) {
    ds = ds.map((d, i) => {
      if (points[i].t < groundFrom) return d;
      const zc = groundDepth(points[i].v, cam);
      return zc ? (cam.f * BALL_D) / zc : d;
    });
    regularize = false;              // ground depth is already smooth: no size noise to fit away
  }
  // Replace per-frame depth with a robust piecewise-linear fit over time, so
  // size noise cannot jitter the lateral position or flip the travel direction.
  if (regularize && points.length >= 6 && Number.isFinite(cam.f)) {
    const ts = points.map((p) => p.t);
    const zc = ds.map((d) => (cam.f * BALL_D) / d);
    const fit = knots ? fitDepthAt(ts, zc, knots) : fitDepth(ts, zc);
    if (fit) {
      ds = ds.map((d, i) => {
        const z = fit.predict(ts[i]);
        return z > 0.3 ? (cam.f * BALL_D) / z : d;
      });
    }
  }
  const raw = points
    .map((p, i) => ({ ...toWorld({ ...p, d: ds[i] }, cam), u: p.u, v: p.v, d: p.d }))
    .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z) && p.y > -2 && p.y < 6);
  if (raw.length < 3) return raw;
  // Ball diameter -> depth is the noisiest part of motion tracking. A short
  // median on each world axis removes single-frame spikes without rounding off
  // the sharp bounce and bat-contact edges we classify on.
  const xs = smooth(raw.map((p) => p.x), 1);
  const ys = smooth(raw.map((p) => p.y), 1);
  const zs = smooth(raw.map((p) => p.z), 1);
  return raw.map((p, i) => ({ ...p, x: xs[i], y: ys[i], z: zs[i] }));
}

/* ───────────── classification ───────────── */

export function lengthZone(lengthM) {
  const L = clamp(lengthM, 0, PITCH_M);
  if (L < 1.5) return { key: "yorker", label: "Yorker", range: "0–1.5 m", color: "#e5383b" };
  if (L < 4) return { key: "full", label: "Full length", range: "1.5–4 m", color: "#f4a261" };
  if (L < 8) return { key: "good", label: "Good length", range: "4–8 m", color: "#7bd389" };
  if (L < 13) return { key: "short", label: "Short ball", range: "8–13 m", color: "#5da9e9" };
  return { key: "bouncer", label: "Bouncer", range: "13–20 m", color: "#b98cff" };
}

/** x is hand-relative (+ off side).distances are from the middle stump. */
export function lineZone(x) {
  const a = Math.abs(x);
  const side = x >= 0 ? "off" : "leg";
  if (a <= STUMP_W / 2) return { key: "middle", label: "Middle stump", side: "middle", cm: 0 };
  if (a <= STUMP_W * 1.5) return { key: "stump", label: side === "off" ? "Off stump" : "Leg stump", side, cm: a * 100 };
  if (a <= 0.7) return { key: "just", label: `Just outside ${side}`, side, cm: a * 100 };
  if (a <= 1.15) return { key: "outside", label: side === "off" ? "Outside off" : "Down leg", side, cm: a * 100 };
  return { key: "wide", label: side === "off" ? "Wide outside off" : "Well down leg", side, cm: a * 100 };
}

/* ───────────── bowling side ───────────── */

/** Lowest point of the flight. Projected forward if the bounce is off-clip. */
export function findBounce(points, { ballR = BALL_R, bounceT = null } = {}) {
  if (!points || points.length < 4) return null;
  // The engine saw the ball turn upwards in the picture: that is the bounce.
  if (Number.isFinite(bounceT)) {
    const p = points.reduce((b, q) => (Math.abs(q.t - bounceT) < Math.abs(b.t - bounceT) ? q : b));
    if (Math.abs(p.t - bounceT) <= 0.05) return { t: p.t, x: p.x, y: ballR, z: p.z, method: "observed" };
  }
  const t0 = points[0].t;
  // The delivery bounce is the FIRST low valley where the ball stops falling
  // and starts to rise. Taking the global minimum picked up a later shot
  // landing instead, which corrupted length and even rejected valid deliveries.
  let minIdx = -1;
  for (let i = 1; i < points.length - 1; i++) {
    if (points[i].y <= 0.35 && points[i].y <= points[i - 1].y && points[i].y < points[i + 1].y) {
      minIdx = i; break;
    }
  }
  if (minIdx < 0) {
    // No clear valley (e.g. the clip ends on the way down): use the lowest point.
    minIdx = 0;
    for (let i = 1; i < points.length; i++) if (points[i].y < points[minIdx].y) minIdx = i;
  }
  const seenBounce = minIdx > 0 && minIdx < points.length - 1 && points[minIdx].y <= 0.35;
  const descent = seenBounce ? points.slice(0, minIdx + 1) : points;
  const ts = descent.map((p) => p.t - t0);
  const last = ts[ts.length - 1];
  const cy = fitPoly(ts, descent.map((p) => p.y), 2);
  if (!cy || cy[2] >= 0) return null;             // no downward arc in view

  // Ground contact is the descending root of y(t) = ball radius (the vertex
  // of the parabola is the apex, not the bounce).
  const disc = cy[1] ** 2 - 4 * cy[2] * (cy[0] - ballR);
  if (disc < 0) return null;
  const tb = Math.max((-cy[1] + Math.sqrt(disc)) / (2 * cy[2]), (-cy[1] - Math.sqrt(disc)) / (2 * cy[2]));
  const method = tb <= last + 0.02 ? "observed" : "projected";
  if (!Number.isFinite(tb) || tb < -0.05 || tb > last + 1 || tb > 2) return null;

  const cx = fitPoly(ts, points.map((p) => p.x), 2) || [points[0].x];
  const cz = fitPoly(ts, points.map((p) => p.z), 2) || [points[0].z];
  const bounce = { t: t0 + tb, x: evalPoly(cx, tb), y: ballR, z: evalPoly(cz, tb), method };
  return Number.isFinite(bounce.x) && Number.isFinite(bounce.z) ? bounce : null;
}

export function swingDirection(points, bounce, hand = "right") {
  // Swing is how far the ball left the straight line it set out on. A ball bowled
  // across the pitch arrives wide of where it started without swinging at all.
  const pre = points.filter((p) => p.t < bounce.t && Number.isFinite(p.x) && Number.isFinite(p.z));
  const from = pre[0]?.z, run = from - bounce.z;
  const bend = pre.length >= 8 && run > 3 ? fitPoly(pre.map((p) => (from - p.z) / run), pre.map((p) => relativeX(p.x, hand)), 2) : null;
  const moveM = bend ? bend[2] : 0;
  const cm = Math.round(Math.abs(moveM) * 100);
  const kind = Math.abs(moveM) < 0.1 ? "straight" : moveM < 0 ? "in" : "out";
  const label = {
    straight: bend ? "Straight through" : "–",
    in: "Inswinger (into the batter)",
    out: "Outswinger (away from the batter)",
  }[kind];
  const lateral = kind === "straight"
    ? "little lateral movement"
    : `${cm} cm toward the ${moveM > 0 ? "off" : "leg"} side`;
  return { kind: bend ? kind : null, label, lateral, moveM, cm: bend ? cm : null };
}

function flightPath(points, bounce) {
  const before = points.filter((p) => p.t < bounce.t).map((p) => ({ ...p, phase: "before" }));
  const after = points.filter((p) => p.t >= bounce.t).map((p) => ({ ...p, phase: "after" }));
  return [...before, { ...bounce, phase: "bounce" }, ...after];
}

export function bowlReport(points, { hand = "right", pitchLen = PITCH_M, bounceT = null } = {}) {
  const bounce = findBounce(points, { bounceT });
  if (!bounce) return null;
  const lengthM = clamp(bounce.z, 0, pitchLen);
  const x = relativeX(bounce.x, hand);
  return {
    bounce: { ...bounce, xr: x },
    path: flightPath(points, bounce),
    release: points[0],
    arrival: points[points.length - 1],
    lengthM,
    lengthFt: lengthM * FT_PER_M,
    length: lengthZone(lengthM),
    lineM: x,
    line: lineZone(x),
    direction: swingDirection(points, bounce, hand),
    fullToss: bounce.z < 0.6,
  };
}

/**
 * Delivery gate. Motion, a fielder walking, a bat swing or camera shake must
 * not become a "ball". A real delivery needs a tracked ball travelling from
 * the bowler's end toward the batter, with a bounce and a plausible duration.
 */
export function validateBowl(report, points, {
  pitchLen = PITCH_M, minSpan = 0.14, minTravel = 3,
} = {}) {
  if (!report?.bounce || !Array.isArray(points) || points.length < 6)
    return { ok: false, reason: "Not enough tracked ball frames" };
  const t0 = points[0]?.t, t1 = points[points.length - 1]?.t;
  if (!Number.isFinite(t0) || !Number.isFinite(t1) || t1 - t0 < minSpan)
    return { ok: false, reason: "Clip is too short to contain a delivery" };
  const zs = points.map((p) => p.z).filter(Number.isFinite);
  if (zs.length < 4) return { ok: false, reason: "No depth track for the ball" };
  const zRange = Math.max(...zs) - Math.min(...zs);
  const netTravel = zs[0] - zs[zs.length - 1];
  if (zRange < minTravel || netTravel < minTravel * 0.5)
    return { ok: false, reason: "Ball did not travel from the bowler toward the batter" };
  const releaseZ = report.release?.z;
  const bounceZ = report.bounce?.z;
  if (!Number.isFinite(releaseZ) || !Number.isFinite(bounceZ)) 
    return { ok: false, reason: "Release or bounce is not measurable" };
  if (releaseZ - bounceZ < minTravel * 0.5)
    return { ok: false, reason: "Bounce is too close to release for a delivery" };
  if (!Number.isFinite(report.lengthM) || report.lengthM < -0.5 || report.lengthM > pitchLen + 2)
    return { ok: false, reason: "Bounce point is outside the pitch" };
  return { ok: true, reason: "Valid delivery" };
}

/**
 * Bat contact = the sharp change in ball velocity after the bounce.
 *
 * The lowest point of a delivery is the bounce, not the bat. A real bat strike
 * shows up as a sudden vertical launch (a drive), a sharp direction change (a
 * cut/pull) or a clear speed gain (a punched single). We score every point
 * after the bounce for those three signals and take the strongest one. The old
 * version skipped every low point, which silently rejected low contact — the
 * exact moment a bat meets a ball. `bounceT` is optional so a clip that starts
 * at contact still works via the rise fallback.
 */
export function findContact(points, { bounceT = null, contactT = null, noContact = false } = {}) {
  // The person detector can measure that the ball never reached the batter.
  // A sharp turn somewhere else is then a bounce/net/fielding deflection, not
  // a bat strike: never promote it to contact just because the pixel path kinks.
  if (noContact || !points || points.length < 4) return null;
  const n = points.length;
  const vel = (from, to) => {
    const a = points[from], b = points[to];
    const dt = b.t - a.t;
    if (!(dt > 1e-6)) return null;
    return { x: (b.x - a.x) / dt, y: (b.y - a.y) / dt, z: (b.z - a.z) / dt };
  };
  const bounceIdx = Number.isFinite(bounceT)
    ? points.reduce((best, p, i) =>
      Math.abs(p.t - bounceT) < Math.abs(points[best].t - bounceT) ? i : best, 0)
    : -1;
  // A batter detector can see a soft check or a deflected bat that leaves no
  // sharp pixel jump. Its contact time is measured evidence, not a guess: use
  // it when a tracked frame exists near that time. The bounce gate below still
  // rejects a contact placed at the bounce.
  if (Number.isFinite(contactT)) {
    const at = points.reduce((best, p, i) =>
      Math.abs(p.t - contactT) < Math.abs(points[best].t - contactT) ? i : best, 0);
    // A measured contact time may coincide with the first tracked frame (a
    // shot-only clip). Index 0 is valid here: no previous point is needed.
    if (Math.abs(points[at].t - contactT) <= 0.09 && at >= 0 && at < n - 2) {
      const thisT = points[at].t;
      if (!Number.isFinite(bounceT) || thisT > bounceT + 0.02) return at;
    }
  }
  const start = bounceIdx >= 0 ? bounceIdx + 1 : 1;

  let best = null;
  for (let i = Math.max(start, 1); i < n - 1; i++) {
    if (bounceIdx >= 0 && Math.abs(i - bounceIdx) <= 1) continue; // the bounce itself
    const pre = vel(Math.max(start, i - 2), i);
    const post = vel(i, Math.min(n - 1, i + 2));
    if (!pre || !post) continue;
    const preH = Math.hypot(pre.x, pre.z);
    const postH = Math.hypot(post.x, post.z);
    const dvy = post.y - pre.y;                 // upward kick
    const dvh = postH - preH;                   // speed off the bat
    const turn = preH > 1 && postH > 1
      ? (Math.acos(clamp((pre.x * post.x + pre.z * post.z) / (preH * postH), -1, 1)) * 180) / Math.PI
      : 0;
    const launched = dvy > 1.5;
    const accelerated = dvh > 2.5;
    const turned = turn > 35 && postH > 4;
    if (!(launched || accelerated || turned)) continue;
    // An unseen bounce looks like an upward kick at ground level, but the ball
    // keeps its heading and speed. That is the pitch, not the bat.
    const atGround = Number.isFinite(points[i].y) && points[i].y < 0.3;
    if (!Number.isFinite(bounceT) && atGround && !accelerated && turn < 20 && post.z < 0) continue;
    const score = Math.max(0, dvy) + Math.max(0, dvh) * 0.5 + Math.max(0, turn - 20) / 10;
    if (score < 4) continue;
    if (!best || score > best.score) best = { i, score };
  }
  if (best) return best.i;

  // No bat strike. A clip that starts at contact still shows a clean rise; only
  // use this when no bounce was supplied, otherwise the low point is the bounce.
  if (Number.isFinite(bounceT)) return null;
  let low = 0;
  for (let i = 1; i < n; i++) {
    if (Number.isFinite(points[i].y) && points[i].y < points[low].y) low = i;
  }
  if (low >= n - 2) return null;
  const after = points.slice(low + 1).map((p) => p.y).filter(Number.isFinite);
  if (!after.length) return null;
  const rise = Math.max(...after) - points[low].y;
  return rise >= 0.06 ? low : null;
}

/** Ball-in-play gate for batting mode: no bat contact means no shot stats. */
export function validateShot(shot, { minCarry = 1.5, minLaunch = -30 } = {}) {
  if (!shot) return { ok: false, reason: "No bat contact / shot trajectory" };
  const nums = [shot.distance, shot.exitKmh, shot.launchAngle, shot.rms];
  if (nums.some((n) => !Number.isFinite(n)))
    return { ok: false, reason: "Shot trajectory is not measurable" };
  if (shot.distance < minCarry)
    return { ok: false, reason: "Ball did not travel off the bat" };
  if (shot.exitKmh < 15 || shot.exitKmh > 200)
    return { ok: false, reason: "Exit speed is outside a realistic range" };
  if (shot.launchAngle < minLaunch || shot.launchAngle > 90)
    return { ok: false, reason: "Launch angle is outside a realistic range" };
  if (shot.rms > 3.5)
    return { ok: false, reason: "Tracked flight is too noisy to trust" };
  return { ok: true, reason: "Valid shot" };
}

/* ───────────── batting side ───────────── */

export const REGIONS = [
  // Leg side mirrors the off side (mid-on ↔ mid-off, mid-wicket ↔ cover,
  // square leg ↔ point); behind square is fine leg ↔ third man.
  [-90, -60, "Square leg"], [-60, -30, "Mid-wicket"], [-30, -12, "Mid-on"],
  [-12, 12, "Straight"], [12, 30, "Mid-off"], [30, 60, "Cover / extra cover"], [60, 90, "Point"],
];

/** angle: 0 = straight down the ground, + = off side, - = leg side (hand-relative). */
export function regionForAngle(angle) {
  const a = clamp(angle, -180, 180);
  if (Math.abs(a) > 90) return a > 0 ? "Third man" : "Fine leg";
  return REGIONS.find(([lo, hi]) => a >= lo && a < hi)?.[2] ?? "Straight";
}

function medianNum(values) {
  const a = values.filter(Number.isFinite).sort((x, y) => x - y);
  if (!a.length) return null;
  const m = Math.floor(a.length / 2);
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}

export function shotDirection(launch, hand = "right", points = []) {
  const pts = (points || []).filter((p) => Number.isFinite(p?.x) && Number.isFinite(p?.z) && Number.isFinite(p?.t));
  // Use early post-contact displacement (stable) and median of local directions to
  // reduce depth/jitter flips that misread direction.
  let vx = relativeX(launch.vx, hand);
  let vz = launch.vz;
  if (pts.length >= 3) {
    const t0 = pts[0].t;
    const early = pts.filter((p) => p.t - t0 <= 0.25);
    const use = early.length >= 3 ? early : pts.slice(0, Math.min(pts.length, 6));
    const first = use[0];
    const last = use[use.length - 1];
    const dx = relativeX(last.x - first.x, hand);
    const dz = last.z - first.z;
    const dt = Math.max(1e-6, last.t - first.t);
    const local = [];
    for (let i = 1; i < use.length; i++) {
      const p0 = use[i - 1], p1 = use[i];
      const ldx = relativeX(p1.x - p0.x, hand);
      const ldz = p1.z - p0.z;
      const ldt = Math.max(1e-6, p1.t - p0.t);
      const sp = Math.hypot(ldx, ldz) / ldt;
      if (sp > 1.5) local.push(Math.atan2(ldx, ldz) * 180 / Math.PI);
    }
    const localMed = medianNum(local);
    // Prefer observed displacement when launch fit is tiny/noisy.
    const dispSpeed = Math.hypot(dx, dz) / dt;
    if (dispSpeed > 1.2) {
      const w = Math.max(0, Math.min(1, (dispSpeed - 1) / 8)); // trust observed more when moving clearly
      vx = vx * (1 - w) + (dx / dt) * w;
      vz = vz * (1 - w) + (dz / dt) * w;
    }
    if (localMed != null && Math.abs(localMed) > 12) {
      // Keep local median as guard against sign flips.
      const fitAng = Math.atan2(vx, Math.abs(vz) < 1e-6 ? Math.sign(vz || 1) * 1e-6 : vz) * 180 / Math.PI;
      if (Math.sign(fitAng || 0) !== Math.sign(localMed || 0) && Math.abs(fitAng) < 90) {
        vx = Math.abs(Math.hypot(vx, vz)) * Math.sin(localMed * Math.PI / 180);
        vz = Math.hypot(vx, vz) * Math.cos(localMed * Math.PI / 180);
      }
    }
  }

  // A straight drive travels down the pitch: depth must dominate lateral
  // movement. When it does, force the angle to 0° (or 180° if the ball is
  // coming back at the batter) so an off-line camera or tracking jitter
  // cannot read a straight hit as a square cut/cover.
  let angleDeg;
  if (Math.abs(vz) > 1e-6 && Math.abs(vx) / Math.abs(vz) < 0.18) {
    angleDeg = vz >= 0 ? 0 : 180;
  } else {
    angleDeg = (Math.atan2(vx, vz) * 180) / Math.PI;
  }
  angleDeg = clamp(angleDeg, -180, 180);
  return {
    angleDeg,
    region: regionForAngle(angleDeg),
    side: Math.abs(angleDeg) < 8 ? "straight" : angleDeg > 0 ? "off" : "leg",
    behindWicket: Math.abs(angleDeg) > 90,
  };
}

export function shotReport(points, { hand = "right", ropeM = 65, drag, runOn = null, after = null } = {}) {
  if (!points || points.length < 3) return null;
  const result = shotResult(points, { ropeM, drag, runOn, after });
  if (!result) return null;
  const launch = fitLaunch(points, { runOn, drag: result.drag, after });
  const seen = runOn?.length > points.length ? runOn : points;
  // The long path is already one fitted line: its first frames add only noise.
  const direction = shotDirection(launch, hand, seen === points ? points : []);
  return { ...result, ...(seen !== points ? { grounded: true } : {}), launch, direction, directionQuality: directionQuality(seen, launch, direction) };
}

/**
 * How far the shot direction can be trusted.
 * Lateral (off vs leg) comes from sideways image motion and is robust. Front vs
 * behind square comes from the ball changing size, which needs a clear trend.
 */
export function directionQuality(points, launch, direction) {
  const pts = (points || []).filter((p) => Number.isFinite(p?.x) && Number.isFinite(p?.z));
  const vh = Math.hypot(launch?.vx || 0, launch?.vz || 0);
  const span = pts.length >= 2 ? pts[pts.length - 1].t - pts[0].t : 0;
  const lateralM = Math.abs((launch?.vx || 0) * span);
  const trend = sizeTrend(pts);
  const lateral = lateralM >= 0.4 || Math.abs(direction?.angleDeg ?? 0) < 12 ? "clear" : "weak";
  // A real shot changes the ball's size clearly; if it does not, front vs behind
  // square is a guess. Shots close to square need it least.
  const depth = !trend ? "weak" : Math.abs(trend.t) >= 3 ? "clear" : "weak";
  const nearSquare = Math.abs(Math.abs(direction?.angleDeg ?? 0) - 90) < 20;
  const ok = pts.length >= 5 && vh > 3 && lateral === "clear" && (depth === "clear" || nearSquare);
  let reason = null;
  if (!ok) {
    if (pts.length < 5) reason = `Too few post-contact points (${pts.length}) for direction`;
    else if (vh <= 3) reason = `Weak launch speed (${vh.toFixed(1)} m/s) — direction approximate`;
    else if (lateral !== "clear") reason = "Lateral movement unclear — direction approximate";
    else if (depth !== "clear" && !nearSquare) reason = "Depth cue weak (ball size change unclear) — direction approximate";
    else reason = "Direction evidence weak — approximate";
  }
  return { ok, lateral, depth, frames: pts.length, sizeT: trend ? Math.round(trend.t * 10) / 10 : null, reason, approx: !ok };
}

/* ───────────── batting power rating ───────────── */

const fmt0 = (n) => (Number.isFinite(n) ? Math.round(n) : 0);
const powerLabel = (n) => (n >= 85 ? "Explosive" : n >= 70 ? "Powerful" : n >= 55 ? "Strong" : n >= 40 ? "Average" : "Soft contact");
const powerColor = (n) => (n >= 85 ? "#e5383b" : n >= 70 ? "#ffd166" : n >= 55 ? "#7bd389" : "#8fa3b5");
const qualityLabel = (n) => (n >= 85 ? "Clean timing" : n >= 65 ? "Good contact" : n >= 45 ? "Uncertain contact" : "Low-confidence contact");

/**
 * 0–100 batting power from the measured shot.
 * Weights: exit speed 45%, carry 30%, launch window 15%, contact/timing 10%.
 * The timing term penalises very high/low launch angles, shots behind the
 * wicket and a noisy trajectory fit — nothing here needs a radar or bat sensor.
 */
export function batterPower(shot) {
  if (!shot) return null;
  const speed = clamp(((shot.exitKmh || 0) - 30) / 110 * 100, 0, 100);
  const carry = clamp(((shot.distance || 0) - 15) / 85 * 100, 0, 100);
  const launch = 100 - clamp(Math.abs((shot.launchAngle || 0) - 30) / 60 * 100, 0, 100);
  const timing = 100 - clamp(
    Math.abs((shot.launchAngle || 0) - 30) * 1.2 +
    (shot.direction?.behindWicket ? 25 : 0) +
    clamp((shot.rms || 0) * 10, 0, 30), 0, 100
  );
  const score = Math.round(0.45 * speed + 0.30 * carry + 0.15 * launch + 0.10 * timing);
  const qualityScore = Math.round(0.6 * launch + 0.4 * timing);
  return {
    score,
    label: powerLabel(score),
    color: powerColor(score),
    quality: { score: qualityScore, label: qualityLabel(qualityScore) },
    components: [
      { key: "speed", label: "Exit speed", value: Math.round(speed), weight: 45, detail: `${fmt0(shot.exitKmh)} km/h` },
      { key: "carry", label: "Carry", value: Math.round(carry), weight: 30, detail: `${fmt0(shot.distance)} m` },
      { key: "launch", label: "Launch window", value: Math.round(launch), weight: 15, detail: `${fmt0(shot.launchAngle)}°` },
      { key: "timing", label: "Contact / timing", value: Math.round(timing), weight: 10, detail: qualityLabel(qualityScore) },
    ],
  };
}
