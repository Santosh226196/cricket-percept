// gameReplay.js — a game-style replay of one shot, built from the run
// prediction (runPredict.js). Pure: no drawing here, so it is tested.
//
// Everything shown comes from the prediction, nothing is invented: the ball
// follows the predicted flight, bounce and roll; the fielder the model picked
// runs to where the model says they reach it, then throws to the nearer
// stumps; the batters run exactly the runs the model gives, finishing each
// run when the model says. The replay only adds the in-between motion.
//
// World (metres): batter's stumps at the origin, +z toward the bowler, y up,
// X to the right as seen from behind the batter (the keeper's view). A
// right-hander's off side is to the right there; a left-hander's to the left.

import { getField, fielderMetres } from "./field.js";
import { regionForAngle } from "./pitch.js";
import { PITCH_M } from "./cricketMath.js";

const CREASE = 1.22;
const TAIL_S = 1.6;            // hold the final picture this long
const lerp = (a, b, f) => a + (b - a) * f;
const clamp01 = (f) => Math.max(0, Math.min(1, f));
const ease = (f) => { f = clamp01(f); return f * f * (3 - 2 * f); };

/** Position on a time-stamped path at time t (clamped to its ends). */
export function pathAt(path, t) {
  if (!path?.length) return null;
  if (t <= path[0].t) return { ...path[0] };
  for (let i = 1; i < path.length; i++) {
    const a = path[i - 1], b = path[i];
    if (t <= b.t) {
      const f = (t - a.t) / Math.max(1e-6, b.t - a.t);
      return { t, x: lerp(a.x, b.x, f), y: lerp(a.y, b.y, f), z: lerp(a.z, b.z, f), phase: f < 1 ? a.phase : b.phase };
    }
  }
  return { ...path[path.length - 1] };
}

/**
 * @param p     predictRuns() / predictFromShot() result
 * @param opts  { hand, fieldKey }
 * @returns timeline: { duration, ballAt(t), fieldersAt(t), runnersAt(t), runsAt(t), events, result, field }
 *          or null without a usable prediction.
 */
export function buildReplay(p, { hand = "right", fieldKey } = {}) {
  if (!p?.path?.length) return null;
  const sx = hand === "left" ? -1 : 1;                 // hand-relative x → screen X
  const toX = (pt) => ({ ...pt, x: sx * pt.x });
  const path = p.path.map(toX);
  const pitchLen = p.pitchLen || PITCH_M;
  const fielded = p.fielder && Number.isFinite(p.fielder.atT);
  const caught = p.label === "CAUGHT?";
  const boundary = p.runs === 4 || p.runs === 6;
  const tl = p.timeline || null;

  // The field the prediction used, same positions, screen X.
  const field = getField(p.fieldKey || fieldKey).fielders.map((f) => {
    const m = fielderMetres(f, "right");
    return { name: f.name, role: f.role, x: sx * m.x, z: m.z };
  });
  const keyName = fielded ? p.fielder.name : null;
  const from = fielded ? { x: sx * p.fielder.from.x, z: p.fielder.from.z } : null;
  const at = fielded ? { x: sx * p.fielder.at.x, z: p.fielder.at.z } : null;

  // Times.
  const lastPathT = path[path.length - 1].t;
  const collectT = fielded ? p.fielder.atT : null;
  const throwEnd = tl ? tl.ballAtStumpsS : null;
  const stumpsEnd = at ? (Math.hypot(at.x, at.z) <= Math.hypot(at.x, at.z - pitchLen) ? 0 : pitchLen) : 0;
  const ballEnd = caught ? collectT : fielded && throwEnd ? throwEnd : lastPathT;

  // Runs: the n-th run completes at timeline.runS[n-1] (the model's own times).
  const runs = boundary ? 0 : Math.max(0, p.runs || 0);       // a boundary is not run
  const runS = tl?.runS || [];
  const per = runS.length > 1 ? runS[1] - runS[0] : 3.2;
  const runEnds = Array.from({ length: runs }, (_, k) => runS[k] ?? (runS[0] ?? per) + k * per);
  const runStart = runs ? Math.max(0.2, runEnds[0] - per * 1.05) : null;

  const boundaryT = boundary && p.rope ? p.rope.t : boundary ? lastPathT : null;
  const resultT = boundary ? boundaryT : caught ? collectT : runs ? runEnds[runs - 1] : ballEnd;
  const duration = Math.max(ballEnd || 0, resultT || 0) + TAIL_S;

  const ballAt = (t) => {
    if (fielded && t >= collectT) {
      if (caught) return { x: at.x, y: 1.6, z: at.z, held: true };
      // Pick up, then a flat throw to the nearer stumps.
      const pick = tl ? Math.max(collectT, tl.ballAtStumpsS - (tl.throwS || 0) + 0.35) : collectT + 0.4;
      if (t < pick) return { x: at.x, y: 0.5, z: at.z, held: true };
      const f = clamp01((t - pick) / Math.max(0.1, (throwEnd || pick + 1) - pick));
      return { x: lerp(at.x, 0, f), y: 0.5 + 4 * f * (1 - f) * Math.min(6, Math.hypot(at.x, at.z - stumpsEnd) / 12), z: lerp(at.z, stumpsEnd, f), thrown: true };
    }
    return pathAt(path, t);
  };

  const fieldersAt = (t) => field.map((f) => {
    if (f.name === keyName && from) {
      const start = 0.35;                               // reaction
      const g = ease((t - start) / Math.max(0.2, collectT - start));
      return { ...f, x: lerp(from.x, at.x, g), z: lerp(from.z, at.z, g), active: true, running: t > start && t < collectT };
    }
    // The others take a few steps toward the ball, like real fielders backing up.
    const b = ballAt(Math.min(t, ballEnd));
    const d = Math.hypot(b.x - f.x, b.z - f.z) || 1;
    const step = Math.min(3, d * 0.15) * ease((t - 0.5) / 1.5);
    return { ...f, x: f.x + ((b.x - f.x) / d) * step, z: f.z + ((b.z - f.z) / d) * step, active: false, running: false };
  });

  // Striker starts at his crease, non-striker at the other; they swap each run.
  const runnersAt = (t) => {
    const a = CREASE, b = pitchLen - CREASE;
    let s = a, n = b;
    if (runs && t > runStart) {
      for (let k = 0; k < runs; k++) {
        const t0 = k === 0 ? runStart : runEnds[k - 1];
        const t1 = runEnds[k];
        const f = ease((t - t0) / Math.max(0.2, t1 - t0));
        const sFrom = k % 2 ? b : a, nFrom = k % 2 ? a : b;
        if (t < t1) { s = lerp(sFrom, nFrom, f); n = lerp(nFrom, sFrom, f); break; }
        s = nFrom; n = sFrom;
      }
    }
    return [{ who: "striker", x: 0.6 * sx, z: s }, { who: "non-striker", x: -0.6 * sx, z: n }];
  };

  const runsAt = (t) => (boundary ? (t >= boundaryT ? p.runs : 0) : runEnds.filter((e) => t >= e).length);

  const events = [];
  if (Number.isFinite(p.hangS) && p.hangS > 0.05) events.push({ t: p.hangS, kind: "land", text: `Lands ${Math.round(p.carry)} m` });
  if (fielded) events.push({ t: collectT, kind: caught ? "catch" : "field", text: caught ? `${keyName} takes it!` : `${keyName} fields` });
  runEnds.forEach((e, k) => events.push({ t: e, kind: "run", text: `${k + 1} run${k ? "s" : ""}` }));
  if (boundary) events.push({ t: boundaryT, kind: "boundary", text: p.runs === 6 ? "SIX!" : "FOUR!" });
  events.sort((x, y) => x.t - y.t);

  const banner = p.runs === 6 ? "SIX!" : p.runs === 4 ? "FOUR!" : caught ? "CAUGHT!" : runs === 0 ? "DOT BALL" : runs === 1 ? "1 RUN" : `${runs} RUNS`;
  return {
    duration, ballAt, fieldersAt, runnersAt, runsAt, events, field, pitchLen,
    ropeM: p.ropeM || 65, hand,
    result: {
      runs: p.runs || 0, label: p.label, banner, bannerT: resultT ?? duration - TAIL_S,
      region: regionForAngle(p.angleDeg ?? 0), angleDeg: p.angleDeg, side: (p.angleDeg ?? 0) >= 0 ? "off" : "leg",
      exitKmh: p.exitKmh, carry: p.carry, total: p.total, maxHeight: p.maxHeight, fielder: keyName,
      reason: p.reason, confidence: p.confidence,
    },
  };
}
