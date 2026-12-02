// pitch.js — bounce point, line, length and direction for both sides of the ball.
// Pure functions: no DOM, no React. Coordinates come from cricketMath.toWorld:
//   origin = batter's stumps on the ground, +z toward the bowler, y up,
//   +x = off side for a right-handed batter (see relativeX below).

import { BALL_R, PITCH_M, STUMP_W, fitLaunch, shotResult, toWorld } from "./cricketMath.js";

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

/** Pixel track ({ t, u, v, d }) -> world points ({ t, x, y, z }). */
export function trackToWorld(points, cam, { smoothHalf = 2 } = {}) {
  if (!points || points.length < 2 || !cam) return [];
  const ds = smooth(points.map((p) => Math.max(2, p.d || 10)), smoothHalf);
  return points
    .map((p, i) => toWorld({ ...p, d: ds[i] }, cam))
    .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z) && p.y > -2 && p.y < 6);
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
export function findBounce(points, { ballR = BALL_R } = {}) {
  if (!points || points.length < 4) return null;
  const t0 = points[0].t;
  // A low interior minimum is the bounce itself: fit only the descent to it.
  let minIdx = 0;
  for (let i = 1; i < points.length; i++) if (points[i].y < points[minIdx].y) minIdx = i;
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
  const moveM = relativeX(bounce.x, hand) - relativeX(points[0].x, hand);
  const cm = Math.round(Math.abs(moveM) * 100);
  const kind = Math.abs(moveM) < 0.08 ? "straight" : moveM < 0 ? "in" : "out";
  const label = {
    straight: "Straight through",
    in: "Inswinger (into the batter)",
    out: "Outswinger (away from the batter)",
  }[kind];
  const lateral = kind === "straight"
    ? "little lateral movement"
    : `${cm} cm toward the ${moveM > 0 ? "off" : "leg"} side`;
  return { kind, label, lateral, moveM, cm };
}

function flightPath(points, bounce) {
  const before = points.filter((p) => p.t < bounce.t).map((p) => ({ ...p, phase: "before" }));
  const after = points.filter((p) => p.t >= bounce.t).map((p) => ({ ...p, phase: "after" }));
  return [...before, { ...bounce, phase: "bounce" }, ...after];
}

export function bowlReport(points, { hand = "right", pitchLen = PITCH_M } = {}) {
  const bounce = findBounce(points);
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

/** The lowest point of a shot, followed by a genuine rise after bat contact. */
export function findContact(points) {
  if (!points || points.length < 5) return null;
  let low = 0;
  for (let i = 1; i < points.length; i++) {
    if (Number.isFinite(points[i].y) && points[i].y < points[low].y) low = i;
  }
  if (low <= 0 || low >= points.length - 2) return null;
  const rise = Math.max(...points.slice(low + 1).map((p) => p.y)) - points[low].y;
  return rise >= 0.12 ? low : null;
}

/** Ball-in-play gate for batting mode: no bat contact means no shot stats. */
export function validateShot(shot, { minCarry = 1.5 } = {}) {
  if (!shot) return { ok: false, reason: "No bat contact / shot trajectory" };
  const nums = [shot.distance, shot.exitKmh, shot.launchAngle, shot.rms];
  if (nums.some((n) => !Number.isFinite(n)))
    return { ok: false, reason: "Shot trajectory is not measurable" };
  if (shot.distance < minCarry)
    return { ok: false, reason: "Ball did not travel off the bat" };
  if (shot.exitKmh < 15 || shot.exitKmh > 200)
    return { ok: false, reason: "Exit speed is outside a realistic range" };
  if (shot.launchAngle < -30 || shot.launchAngle > 90)
    return { ok: false, reason: "Launch angle is outside a realistic range" };
  if (shot.rms > 3.5)
    return { ok: false, reason: "Tracked flight is too noisy to trust" };
  return { ok: true, reason: "Valid shot" };
}

/* ───────────── batting side ───────────── */

export const REGIONS = [
  [-90, -60, "Fine leg"], [-60, -30, "Square leg"], [-30, -12, "Mid-wicket / mid-on"],
  [-12, 12, "Straight"], [12, 30, "Mid-off"], [30, 60, "Cover / extra cover"], [60, 90, "Point"],
];

/** angle: 0 = straight down the ground, + = off side, - = leg side (hand-relative). */
export function regionForAngle(angle) {
  const a = clamp(angle, -180, 180);
  if (Math.abs(a) > 90) return a > 0 ? "Third man" : "Behind square leg";
  return REGIONS.find(([lo, hi]) => a >= lo && a < hi)?.[2] ?? "Straight";
}

export function shotDirection(launch, hand = "right") {
  const angleDeg = (Math.atan2(relativeX(launch.vx, hand), launch.vz) * 180) / Math.PI;
  return {
    angleDeg,
    region: regionForAngle(angleDeg),
    side: Math.abs(angleDeg) < 8 ? "straight" : angleDeg > 0 ? "off" : "leg",
    behindWicket: Math.abs(angleDeg) > 90,
  };
}

export function shotReport(points, { hand = "right", ropeM = 65 } = {}) {
  if (!points || points.length < 3) return null;
  const result = shotResult(points, { ropeM });
  if (!result) return null;
  const launch = fitLaunch(points);
  return { ...result, launch, direction: shotDirection(launch, hand) };
}

/* ───────────── batting power rating ───────────── */

const fmt0 = (n) => (Number.isFinite(n) ? Math.round(n) : 0);
const powerLabel = (n) => (n >= 85 ? "Explosive" : n >= 70 ? "Powerful" : n >= 55 ? "Strong" : n >= 40 ? "Average" : "Soft / mistimed");
const powerColor = (n) => (n >= 85 ? "#e5383b" : n >= 70 ? "#ffd166" : n >= 55 ? "#7bd389" : "#8fa3b5");
const qualityLabel = (n) => (n >= 85 ? "Clean timing" : n >= 65 ? "Good contact" : n >= 45 ? "Mistimed" : "Poor contact");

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
