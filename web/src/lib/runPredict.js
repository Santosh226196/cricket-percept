// runPredict.js — physics run prediction for one shot. Pure, deterministic.
//
// The ball is flown with gravity + air drag, bounces, and rolls with grass
// friction. Every fielder of the chosen field reacts, accelerates and runs to
// the earliest point on that path they can reach. The first one there stops
// the ball (or takes the catch). The throw goes to the nearer stumps; the
// batters' running times decide how many runs were safe.
//
// Coordinates are hand-relative metres from the striker's stumps:
//   +x = the batter's off side, +z = toward the bowler, y = up.
// The same input always gives the same answer (no randomness).
import { DRAG_K, G, BALL_R, PITCH_M, rollAfterBounce } from "./cricketMath.js";
import { getField, fielderMetres } from "./field.js";

const DT = 0.002;           // integration step (s), same as simulateFlight
const SAMPLE = 0.02;        // path sample (s)
const MAX_T = 12;

/** Fielding levels: how fast fielders react, run and throw, and how fast batters run. */
export const LEVELS = {
  street: { label: "Street / gully", reaction: 0.55, accel: 3.5, topSpeed: 5.8, reach: 1.2, pickup: 0.9, throwMs: 17, catchMax: 2.3, startRun: 0.4, firstRun: 3.5, nextRun: 3.2 },
  club:   { label: "Club",           reaction: 0.45, accel: 4.0, topSpeed: 6.5, reach: 1.5, pickup: 0.7, throwMs: 22, catchMax: 2.5, startRun: 0.3, firstRun: 3.2, nextRun: 2.9 },
  pro:    { label: "Professional",   reaction: 0.35, accel: 4.8, topSpeed: 7.4, reach: 1.8, pickup: 0.55, throwMs: 28, catchMax: 2.7, startRun: 0.25, firstRun: 2.9, nextRun: 2.6 },
};
export const DEFAULT_LEVEL = "club";

const SAFETY = 0.25;        // a run needs this much time to spare (s)
const RISKY = 0.6;          // a run made by less than this is a close call (s)

const r1 = (n) => Math.round(n * 10) / 10;
const r2 = (n) => Math.round(n * 100) / 100;
const rad = (d) => (d * Math.PI) / 180;
const dist2 = (a, b) => Math.hypot(a.x - b.x, a.z - b.z);

/** Launch state from a direction, speed and launch angle (what a calculator gives). */
export function launchFromAngles({ angleDeg = 0, exitKmh = 80, launchDeg = 10, height = 0.8, z0 = 1.0 } = {}) {
  const v = Math.max(0, exitKmh) / 3.6;
  const a = rad(angleDeg), e = rad(launchDeg);
  const vh = v * Math.cos(e);
  return { x: 0, y: height, z: z0, vx: vh * Math.sin(a), vy: v * Math.sin(e), vz: vh * Math.cos(a) };
}

/**
 * Launch state for a tracked shot. Prefers the fitted launch (world metres),
 * turned hand-relative; falls back to the reported angle/speed/launch.
 */
export function launchFromShot(shot, hand = "right") {
  if (!shot) return null;
  const s = hand === "left" ? -1 : 1;
  const L = shot.launch;
  if (L && [L.x, L.y, L.z, L.vx, L.vy, L.vz].every(Number.isFinite)) {
    return { x: s * L.x, y: Math.max(BALL_R, L.y), z: L.z, vx: s * L.vx, vy: L.vy, vz: L.vz };
  }
  const angleDeg = shot.direction?.angleDeg;
  if (![angleDeg, shot.exitKmh].every(Number.isFinite)) return null;
  return launchFromAngles({ angleDeg, exitKmh: shot.exitKmh, launchDeg: Number.isFinite(shot.launchAngle) ? shot.launchAngle : 10 });
}

/** The ball's path with nobody fielding: air, bounce, roll, stop. */
export function ballPath(launch) {
  let { x, y, z, vx, vy, vz } = launch;
  const pts = [{ t: 0, x, y, z, phase: "air" }];
  let t = 0, next = SAMPLE, maxH = y, landing = null;
  // Air.
  while (t < MAX_T) {
    const sp = Math.hypot(vx, vy, vz);
    vx += -DRAG_K * sp * vx * DT;
    vy += (-G - DRAG_K * sp * vy) * DT;
    vz += -DRAG_K * sp * vz * DT;
    x += vx * DT; y += vy * DT; z += vz * DT; t += DT;
    maxH = Math.max(maxH, y);
    if (y <= BALL_R && vy < 0) { y = BALL_R; break; }
    if (t >= next) { pts.push({ t, x, y, z, phase: "air" }); next += SAMPLE; }
  }
  landing = { t, x, z };
  pts.push({ t, x, y: BALL_R, z, phase: "ground" });
  // Bounce and roll: straight on, slowing with constant friction.
  const vh = Math.hypot(vx, vz);
  const { v0, decel, rollM, rollS: rollT } = rollAfterBounce({ vx, vy, vz });
  const ux = vh > 1e-6 ? vx / vh : 0, uz = vh > 1e-6 ? vz / vh : 1;
  for (let k = SAMPLE; k < rollT; k += SAMPLE) {
    const s = v0 * k - 0.5 * decel * k * k;
    pts.push({ t: t + k, x: landing.x + ux * s, y: BALL_R, z: landing.z + uz * s, phase: "ground" });
  }
  const stop = { t: t + rollT, x: landing.x + ux * rollM, z: landing.z + uz * rollM };
  pts.push({ ...stop, y: BALL_R, phase: "ground" });
  return {
    points: pts, landing, stop, maxHeight: maxH, flightTime: landing.t,
    carry: Math.hypot(landing.x, landing.z), total: Math.hypot(stop.x, stop.z), rollM,
  };
}

/** At most `max` points for storage and drawing; keeps the ends and the landing. */
function thinPath(points, max = 70) {
  if (points.length <= max) return points.map(round);
  const step = Math.ceil(points.length / max);
  return points.filter((p, i) => i % step === 0 || i === points.length - 1 ||
    (p.phase === "ground" && points[i - 1]?.phase === "air")).map(round);
}
const round = (p) => ({ t: r2(p.t), x: r2(p.x), y: r2(p.y), z: r2(p.z), phase: p.phase });

/** Time for a fielder to cover `d` metres from standing (react, accelerate, run). */
export function runTime(d, lv) {
  const dd = Math.max(0, d);
  const accelD = (lv.topSpeed * lv.topSpeed) / (2 * lv.accel);
  const move = dd <= accelD ? Math.sqrt((2 * dd) / lv.accel) : lv.topSpeed / lv.accel + (dd - accelD) / lv.topSpeed;
  return lv.reaction + move;
}

/** Point where the path first reaches `ropeM` from the striker (interpolated). */
function ropeCrossing(points, ropeM) {
  for (let i = 1; i < points.length; i++) {
    const a = points[i - 1], b = points[i];
    const da = Math.hypot(a.x, a.z), db = Math.hypot(b.x, b.z);
    if (da < ropeM && db >= ropeM) {
      const f = (ropeM - da) / Math.max(1e-9, db - da);
      return { t: a.t + f * (b.t - a.t), x: a.x + f * (b.x - a.x), z: a.z + f * (b.z - a.z), y: a.y + f * (b.y - a.y), phase: b.phase };
    }
  }
  return null;
}

const CLEAN_CATCH = 0.15;    // a catch needs the fielder there this early (s)

/**
 * Where each fielder can first get to the ball.
 * catch: in the air, below catch height. stop: on the ground (or a ball that
 * has stopped, which waits for whoever arrives first).
 */
function intercepts(path, fielders, lv, untilT) {
  const catches = [], stops = [];
  for (const f of fielders) {
    let air = null, ground = null;
    for (const p of path.points) {
      if (p.t > untilT) break;
      if (p.phase === "air" && (air || p.y > lv.catchMax)) continue;
      const need = runTime(Math.max(0, dist2(f, p) - lv.reach), lv);
      if (need > p.t) continue;
      const hit = { t: p.t, x: p.x, z: p.z, y: p.y, phase: p.phase, spare: p.t - need };
      if (p.phase === "air") air = hit; else { ground = hit; break; }
    }
    if (!ground && path.stop.t <= untilT) {
      const need = runTime(Math.max(0, dist2(f, path.stop) - lv.reach), lv);
      ground = { t: Math.max(need, path.stop.t), x: path.stop.x, z: path.stop.z, y: BALL_R, phase: "ground", spare: 0 };
    }
    const tag = (h) => ({ name: f.name, role: f.role, fx: f.x, fz: f.z, ...h, runM: Math.hypot(f.x - h.x, f.z - h.z) });
    if (air) catches.push(tag(air));
    if (ground) stops.push(tag(ground));
  }
  const byT = (a, b) => a.t - b.t;
  return { catches: catches.sort((a, b) => b.spare - a.spare), stops: stops.sort(byT) };
}

/**
 * Predict the runs for one launch.
 * @param launch  {x,y,z,vx,vy,vz} hand-relative (launchFromAngles / launchFromShot)
 * @param opts    { ropeM, fieldKey, level, pitchLen }
 */
export function predictRuns(launch, { ropeM = 65, fieldKey, level = DEFAULT_LEVEL, pitchLen = PITCH_M } = {}) {
  if (!launch) return null;
  const lv = LEVELS[level] || LEVELS[DEFAULT_LEVEL];
  const path = ballPath(launch);
  const exitKmh = Math.hypot(launch.vx, launch.vy, launch.vz) * 3.6;
  const launchDeg = (Math.atan2(launch.vy, Math.hypot(launch.vx, launch.vz)) * 180) / Math.PI;
  const angleDeg = (Math.atan2(launch.vx, launch.vz) * 180) / Math.PI;
  const field = getField(fieldKey).fielders
    .filter((f) => f.role !== "bowler" || Math.abs(angleDeg) < 25)       // the bowler only fields straight hits
    .map((f) => ({ ...f, ...fielderMetres(f, "right") }));               // already hand-relative

  const rope = ropeCrossing(path.points, ropeM);
  const untilT = rope ? rope.t : Infinity;
  const { catches, stops } = intercepts(path, field, lv, untilT);
  const bestCatch = catches[0] || null;
  const clean = bestCatch && bestCatch.spare >= CLEAN_CATCH ? bestCatch : null;
  // A clean catch ends it; a half-chance is reported but the ball goes on.
  const first = clean || stops[0] || null;
  const halfChance = !clean && bestCatch ? { name: bestCatch.name, spare: r2(bestCatch.spare), heightM: r1(bestCatch.y), clean: false } : null;

  const base = {
    path: thinPath(path.points.filter((p) => !rope || p.t <= rope.t).concat(rope ? [rope] : [])),
    landing: path.landing, stop: path.stop, rope,
    carry: r1(path.carry), total: r1(path.total), maxHeight: r1(path.maxHeight), hangS: r2(path.flightTime),
    exitKmh: r1(exitKmh), launchDeg: r1(launchDeg), angleDeg: r1(angleDeg),
    level, levelLabel: lv.label, fieldKey: getField(fieldKey).key, ropeM, pitchLen,
  };

  if (rope && (!first || first.t > rope.t)) {
    const six = rope.phase === "air";
    return {
      ...base, runs: six ? 6 : 4, label: six ? "SIX" : "FOUR", wicket: false, fielder: null, catchChance: halfChance,
      reason: six ? `Clears the rope in the air at ${Math.round(Math.hypot(rope.x, rope.z))} m` :
        `Lands at ${Math.round(path.carry)} m and runs away to the rope`,
      confidence: 0.85,
    };
  }
  if (!first) {
    return { ...base, runs: 0, label: "DOT BALL", wicket: false, fielder: null, catchChance: null, reason: "Ball does not leave the square", confidence: 0.5 };
  }

  // from: where the fielder stood; at: where they reach the ball.
  const fielder = { name: first.name, from: { x: first.fx, z: first.fz }, at: { x: first.x, z: first.z }, runM: r1(first.runM), atT: r2(first.t) };

  if (clean) {
    return {
      ...base, runs: 0, label: "CAUGHT?", wicket: false, fielder,
      catchChance: { name: clean.name, spare: r2(clean.spare), heightM: r1(clean.y), clean: true },
      reason: `${clean.name} gets under it ${clean.spare.toFixed(1)} s early, ${r1(clean.y)} m high — likely caught`,
      confidence: 0.7,
    };
  }

  // Ground stop → throw to the nearer stumps. Batters must beat it.
  const ends = [{ x: 0, z: 0 }, { x: 0, z: pitchLen }];
  const throwM = Math.min(...ends.map((e) => dist2(first, e)));
  const throwS = lv.pickup + throwM / lv.throwMs;
  const ballAtStumps = first.t + throwS;
  const runsAt = (n) => lv.startRun + lv.firstRun + (n - 1) * lv.nextRun;
  let runs = 0;
  while (runs < 3 && runsAt(runs + 1) + SAFETY <= ballAtStumps) runs++;
  const spareNext = ballAtStumps - runsAt(runs + 1);
  const spareMade = runs > 0 ? ballAtStumps - runsAt(runs) : null;
  const closeCall = spareMade != null && spareMade < RISKY;

  const label = runs === 0 ? "DOT BALL" : runs === 1 ? "ONE" : `${runs} RUNS`;
  const where = first.t > path.stop.t ? `rolls to a stop and ${first.name} collects` : `${first.name} stops it`;
  const reason = runs === 0
    ? `${first.name} fields it in ${first.t.toFixed(1)} s — no run`
    : `${where} after ${first.t.toFixed(1)} s, ${Math.round(throwM)} m throw — ${runs} safe${closeCall ? " (tight)" : ""}`;
  return {
    ...base, runs, label, wicket: false, fielder, catchChance: halfChance,
    reason: halfChance ? `${reason} · half-chance to ${halfChance.name}` : reason,
    timeline: { collectS: r2(first.t), throwS: r2(throwS), ballAtStumpsS: r2(ballAtStumps), throwM: r1(throwM),
      runS: [1, 2, 3].map((n) => r2(runsAt(n))) },
    runOutRisk: spareNext > -RISKY ? { run: runs + 1, shortS: r2(-spareNext) } : null,
    confidence: closeCall ? 0.55 : 0.75,
  };
}

// A phone tracks a shot for only a few frames, so the fitted speed and launch
// carry real error. Below this many shot positions the runs are taken from a
// small spread of nearby launches (most common answer wins), not one guess.
const SHORT_SHOT_PTS = 10;
const SPREAD = [[1, 0], [0.85, 0], [1.15, 0], [1, -5], [1, 5]];   // speed ×, launch ±°

/** Keep a fitted launch inside what a bat can produce (noise can't make a 300 km/h shot). */
function plausible(launch) {
  if (!launch) return null;
  const h = Math.hypot(launch.vx, launch.vz), v = Math.hypot(h, launch.vy);
  if (!(v > 0)) return null;
  const k = Math.min(1, Math.max(15, Math.min(160, v * 3.6)) / (v * 3.6));
  // Launch from -10° (chopped down) to 65° (skied).
  const e = Math.max(rad(-10), Math.min(rad(65), Math.atan2(launch.vy, h)));
  const vk = v * k;
  const a = Math.atan2(launch.vx, launch.vz);
  return { ...launch, vx: vk * Math.cos(e) * Math.sin(a), vy: vk * Math.sin(e), vz: vk * Math.cos(e) * Math.cos(a) };
}

function nudge(launch, speedK, launchDeltaDeg) {
  const h = Math.hypot(launch.vx, launch.vz), v = Math.hypot(h, launch.vy) * speedK;
  const e = Math.atan2(launch.vy, h) + rad(launchDeltaDeg);
  const a = Math.atan2(launch.vx, launch.vz);
  return { ...launch, vx: v * Math.cos(e) * Math.sin(a), vy: v * Math.sin(e), vz: v * Math.cos(e) * Math.cos(a) };
}

/** Predict straight from a tracked shot (shotReport result). */
export function predictFromShot(shot, { hand = "right", ...opts } = {}) {
  const launch = plausible(launchFromShot(shot, hand));
  if (!launch) return null;
  const pts = Array.isArray(shot?.path) ? shot.path.length : 0;
  const main = predictRuns(launch, opts);
  if (!main || pts >= SHORT_SHOT_PTS) return main;
  const all = SPREAD.map(([k, d]) => predictRuns(nudge(launch, k, d), opts)).filter(Boolean);
  const runsOf = (p) => (p.label === "CAUGHT?" ? -1 : p.runs);
  const votes = new Map();
  for (const p of all) votes.set(runsOf(p), (votes.get(runsOf(p)) || 0) + 1);
  // Most votes wins; ties go to the measured launch's own answer.
  const best = [...votes.entries()].sort((a, b) => b[1] - a[1] || (a[0] === runsOf(main) ? -1 : b[0] === runsOf(main) ? 1 : 0))[0];
  const pick = runsOf(main) === best[0] ? main : all.find((p) => runsOf(p) === best[0]);
  const runs = all.map((p) => p.runs);
  const agree = best[1] / all.length;
  return {
    ...pick,
    runsRange: [Math.min(...runs), Math.max(...runs)],
    confidence: Math.round(Math.min(pick.confidence, 0.4 + 0.45 * agree) * 100) / 100,
    reason: agree < 1 ? `${pick.reason} · short track: ${Math.min(...runs)}–${Math.max(...runs)} possible` : pick.reason,
  };
}

/* ── calculator: drag a target on the ground ── */

export const SHOT_TYPES = {
  ground: { label: "Along the ground", launchDeg: 3, height: 0.5, target: "total" },
  lofted: { label: "Lofted", launchDeg: 26, height: 1.0, target: "carry" },
  high:   { label: "Big hit", launchDeg: 38, height: 1.1, target: "carry" },
};

/**
 * Launch that sends the ball `distanceM` along `angleDeg`.
 * Ground shots: the ball stops there (nobody fielding). Aerial shots: it lands there.
 */
export function launchForTarget({ angleDeg = 0, distanceM = 30, type = "ground" } = {}) {
  const st = SHOT_TYPES[type] || SHOT_TYPES.ground;
  const reach = (kmh) => {
    const p = ballPath(launchFromAngles({ angleDeg, exitKmh: kmh, launchDeg: st.launchDeg, height: st.height }));
    return st.target === "total" ? p.total : p.carry;
  };
  let lo = 5, hi = 220;
  if (reach(hi) < distanceM) lo = hi;
  for (let i = 0; i < 40 && hi - lo > 0.05; i++) {
    const mid = (lo + hi) / 2;
    if (reach(mid) < distanceM) lo = mid; else hi = mid;
  }
  const exitKmh = (lo + hi) / 2;
  return { launch: launchFromAngles({ angleDeg, exitKmh, launchDeg: st.launchDeg, height: st.height }), exitKmh: r1(exitKmh), launchDeg: st.launchDeg };
}
