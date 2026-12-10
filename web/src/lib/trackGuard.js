// trackGuard.js — refuse to guess. Every place the pipeline would otherwise fall
// back silently (bad samples, tracker jumps, a flight going the wrong way, two
// tracks glued together) is checked here and reported as an issue with a level:
//   "ok"    fine, shown for transparency
//   "warn"  usable, but an operator should look before it goes on air
//   "error" the numbers it affects must not be shown
// Pure functions, no DOM.

const median = (a) => {
  if (!a.length) return 0;
  const s = [...a].sort((x, y) => x - y);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const finiteAll = (...v) => v.every(Number.isFinite);
export const issue = (id, level, label, detail = "") => ({ id, level, label, detail });

/**
 * Clean a pixel track {t,u,v,d} before any maths:
 *  - drops non-finite / non-positive-size samples and points far outside the frame
 *  - sorts by time and removes duplicate timestamps
 *  - removes single-frame spikes (tracker jumped to another object for one frame)
 * Bat contact is a change of direction, not a spike, so it survives.
 * @returns {{ pts:Array, report:{ input, kept, invalid, duplicates, spikes, reordered, maxGapS } }}
 */
export function cleanPixelTrack(points, { width = 0, height = 0 } = {}) {
  const input = Array.isArray(points) ? points.length : 0;
  const margin = 0.1;
  let invalid = 0;
  const ok = (Array.isArray(points) ? points : []).filter((p) => {
    const good = p && finiteAll(p.t, p.u, p.v, p.d) && p.d > 0 && p.t >= 0 &&
      (!(width > 0) || (p.u >= -width * margin && p.u <= width * (1 + margin))) &&
      (!(height > 0) || (p.v >= -height * margin && p.v <= height * (1 + margin)));
    if (!good) invalid++;
    return good;
  });
  let reordered = false;
  for (let i = 1; i < ok.length; i++) if (ok[i].t < ok[i - 1].t) { reordered = true; break; }
  const sorted = reordered ? [...ok].sort((a, b) => a.t - b.t) : ok;
  let duplicates = 0;
  const uniq = [];
  for (const p of sorted) {
    if (uniq.length && Math.abs(p.t - uniq[uniq.length - 1].t) < 1e-4) { duplicates++; continue; }
    uniq.push(p);
  }
  // Single-frame spikes: far from both neighbours, while the neighbours agree.
  const speed = (a, b) => Math.hypot(b.u - a.u, b.v - a.v) / Math.max(1e-3, b.t - a.t);
  const steps = [];
  for (let i = 1; i < uniq.length; i++) steps.push(speed(uniq[i - 1], uniq[i]));
  const med = median(steps);
  let spikes = 0;
  const despiked = [];
  for (let i = 0; i < uniq.length; i++) {
    if (i > 0 && i < uniq.length - 1 && med > 0) {
      const a = speed(uniq[i - 1], uniq[i]), b = speed(uniq[i], uniq[i + 1]), c = speed(uniq[i - 1], uniq[i + 1]);
      if (a > 4 * med && b > 4 * med && c < 2 * med) { spikes++; continue; }
    }
    despiked.push(uniq[i]);
  }
  // Remove near-stationary points (fixed bright spots/floodlights) when there is
  // also real moving-ball evidence in the same track.
  let staticDrops = 0;
  let out = despiked;
  if (despiked.length >= 6) {
    const moving = [];
    for (let i = 0; i < despiked.length; i++) {
      const a = despiked[Math.max(0, i - 2)];
      const b = despiked[Math.min(despiked.length - 1, i + 2)];
      const dt = Math.max(1e-3, b.t - a.t);
      const pxPerS = Math.hypot(b.u - a.u, b.v - a.v) / dt;
      moving.push(pxPerS);
    }
    const moveMed = median(moving);
    if (moveMed > 25) {
      out = despiked.filter((_, i) => {
        const keep = moving[i] >= Math.max(8, moveMed * 0.12);
        if (!keep) staticDrops++;
        return keep;
      });
      if (out.length < Math.max(4, Math.floor(despiked.length * 0.4))) out = despiked; // don't over-prune
    }
  }
  let maxGapS = 0;
  for (let i = 1; i < out.length; i++) maxGapS = Math.max(maxGapS, out[i].t - out[i - 1].t);
  return { pts: out, report: { input, kept: out.length, invalid, duplicates, spikes, staticDrops, reordered, maxGapS: Math.round(maxGapS * 1000) / 1000 } };
}

/** Issues for a cleaning report (main track only). */
export function cleanIssues(report) {
  if (!report || !report.input) return [];
  const staticDrops = report.staticDrops || 0;
  const removed = report.invalid + report.duplicates + report.spikes + staticDrops;
  const frac = removed / report.input;
  const out = [];
  if (frac > 0.25) out.push(issue("clean", "error", `${removed} of ${report.input} ball positions were unusable`, "Tracking locked onto noise. Re-film with the ball clearly visible."));
  else if (frac > 0.1 || report.spikes >= 3 || staticDrops >= 3) out.push(issue("clean", "warn", `${removed} bad ball positions removed`, `${report.spikes} jumps, ${staticDrops} stationary points, ${report.invalid} invalid, ${report.duplicates} repeated frames.`));
  if (report.maxGapS > 0.25) out.push(issue("gap", "warn", `Ball lost for ${Math.round(report.maxGapS * 1000)} ms`, "Part of the flight was not seen; numbers in that part are interpolated."));
  return out;
}

/**
 * Physical checks on the delivery in world metres (batter's stumps z = 0,
 * bowler's end z = pitchLen). Runs on the points before bat contact.
 * @returns {{ ok:boolean, issues:Array, vz:number|null }}
 */
export function flightCheck(world, { pitchLen = 20.12, contactT = null } = {}) {
  const pts = (Array.isArray(world) ? world : []).filter((p) => p && finiteAll(p.t, p.x, p.y, p.z));
  const pre = pts.filter((p) => contactT == null || p.t < contactT);
  if (pre.length < 5) return { ok: false, vz: null, issues: [issue("flight", "warn", "Delivery too short to check", "Fewer than 5 positions before contact.")] };
  const issues = [];
  // Heading: a delivery must travel from the bowler toward the batter (z falling).
  const n = pre.length, mt = pre.reduce((a, p) => a + p.t, 0) / n, mz = pre.reduce((a, p) => a + p.z, 0) / n;
  let num = 0, den = 0;
  for (const p of pre) { num += (p.t - mt) * (p.z - mz); den += (p.t - mt) ** 2; }
  const vz = den > 1e-9 ? num / den : 0;
  if (vz > -3) {
    issues.push(issue("heading", "error", vz > 3 ? "Ball travels away from the batter" : "Ball is not moving down the pitch",
      "Camera end is wrong or another object was tracked. Left/right and length cannot be trusted."));
  }
  const span = pre[pre.length - 1].t - pre[0].t;
  if (span < 0.2 || span > 2.2) issues.push(issue("span", "warn", `Delivery lasted ${span.toFixed(2)} s`, "A real delivery takes 0.4–1.5 s. Check the frame-rate setting."));
  const rz = pre[0].z;
  if (rz > pitchLen + 6 || rz < 0) issues.push(issue("release-z", "error", `Release ${rz.toFixed(1)} m from the stumps`, "Outside the pitch: camera setup is wrong."));
  else if (rz < pitchLen * 0.45) issues.push(issue("release-z", "warn", "Release not seen", "Tracking started mid-pitch: release height and angles are estimates."));
  const maxX = Math.max(...pre.map((p) => Math.abs(p.x)));
  if (maxX > 3) issues.push(issue("lateral", "warn", `Ball ${maxX.toFixed(1)} m off the middle stump line`, "Possibly a fielder or another object was tracked."));
  const ys = pre.map((p) => p.y);
  if (Math.min(...ys) < -0.4 || Math.max(...ys) > 4) issues.push(issue("height", "warn", "Ball height outside 0–4 m", "Camera height or tilt setting is probably off."));
  let reversals = 0, lastSign = 0;
  for (let i = 1; i < pre.length; i++) {
    const dz = pre[i].z - pre[i - 1].z;
    if (Math.abs(dz) < 0.3) continue;
    const s = Math.sign(dz);
    if (lastSign && s !== lastSign) reversals++;
    lastSign = s;
  }
  if (reversals > 2) issues.push(issue("depth-jitter", "warn", "Depth jumps back and forth", "Ball size is noisy in this clip; length and line are less precise."));
  return { ok: !issues.some((i) => i.level === "error"), vz: Math.round(vz * 10) / 10, issues };
}

/**
 * Can a delivery track and a separate shot track be one ball? The shot must
 * start after the bounce, soon after the delivery, near the batter.
 * @returns {{ ok:boolean, reason?:string, gapS?:number }}
 */
export function mergeCheck(delivery, shot) {
  const dPath = Array.isArray(delivery?.path) ? delivery.path : [];
  const sPath = Array.isArray(shot?.path) ? shot.path : [];
  if (!dPath.length || !sPath.length) return { ok: false, reason: "missing track" };
  const s0 = sPath[0];
  const bounceT = delivery.report?.bounce?.t ?? delivery.bowlReport?.bounce?.t;
  const dStart = dPath[0].t, dEnd = dPath[dPath.length - 1].t;
  if (!Number.isFinite(s0?.t)) return { ok: false, reason: "shot has no time" };
  if (s0.t < dStart) return { ok: false, reason: "shot starts before the delivery" };
  if (Number.isFinite(bounceT) && s0.t < bounceT - 0.02) return { ok: false, reason: "shot starts before the bounce" };
  const gapS = s0.t - dEnd;
  if (gapS > 0.6) return { ok: false, reason: `shot starts ${gapS.toFixed(2)} s after the delivery ends`, gapS };
  if (Number.isFinite(s0.z) && (s0.z < -2 || s0.z > 6)) return { ok: false, reason: `shot starts ${s0.z.toFixed(1)} m from the stumps, not at the batter`, gapS };
  return { ok: true, gapS: Math.round(Math.max(0, gapS) * 1000) / 1000 };
}

/** Contact time of a ball on the track clock, from whichever source it has. */
export function contactTimeOf(ball) {
  const t = ball?.angles?.bowl?.contactT;
  if (Number.isFinite(t)) return { t, source: "track" };
  if (ball?.contact && Number.isFinite(ball?.path?.[0]?.t)) return { t: ball.path[0].t, source: "shot-start" };
  return { t: null, source: null };
}

/**
 * Join pieces of ONE ball path that the tracker split (ball blurred at the
 * bounce, hidden by the bat at contact, a frame dropped). A piece is appended
 * only when it starts within `maxGapS` after the chain ends and close to where
 * the ball was: within a short hop plus what a fast ball covers in that time.
 * Everything not joined stays a separate track. Pixel tracks in, pixel tracks out.
 * @returns {{ tracks: Array<Array>, joined: number }} stitched chain first
 */
export function stitchTracks(tracks = [], { width = 1280, height = 720, maxGapS = 0.25 } = {}) {
  const list = (tracks || []).filter((t) => Array.isArray(t) && t.length >= 2).map((t) => [...t].sort((a, b) => a.t - b.t));
  if (list.length < 2) return { tracks: list, joined: 0 };
  const diag = Math.hypot(width, height);
  const hop = 0.04 * diag;                 // contact / bounce: the ball is right there
  const fast = 2.2 * diag;                 // px/s a hit ball can cover across the frame
  const used = new Set();
  // Grow from the longest piece (normally the delivery), forward then back.
  const order = list.map((t, i) => i).sort((a, b) => list[a][0].t - list[b][0].t);
  const seed = order.reduce((m, i) => (list[i].length > list[m].length ? i : m), order[0]);
  let chain = [...list[seed]];
  used.add(seed);
  let joined = 0;
  const near = (from, to, dt) => dt > 0 && dt <= maxGapS && Math.hypot(to.u - from.u, to.v - from.v) <= hop + fast * dt;
  for (;;) {                                    // forward: what came after
    const end = chain[chain.length - 1];
    let best = null;
    for (const i of order) {
      if (used.has(i) || list[i][0].t < end.t - 0.04) continue;   // long overlap: another object
      const first = list[i].find((p) => p.t > end.t);
      if (!first || !near(end, first, first.t - end.t)) continue;
      const cost = (first.t - end.t) * 1000 + Math.hypot(first.u - end.u, first.v - end.v);
      if (!best || cost < best.cost) best = { i, cost };
    }
    if (!best) break;
    used.add(best.i);
    for (const p of list[best.i]) if (p.t > chain[chain.length - 1].t) chain.push(p);
    joined++;
  }
  for (;;) {                                    // backward: what came before
    const start = chain[0];
    let best = null;
    for (const i of order) {
      if (used.has(i) || list[i][list[i].length - 1].t > start.t + 0.04) continue;
      const last = [...list[i]].reverse().find((p) => p.t < start.t);
      if (!last || !near(last, start, start.t - last.t)) continue;
      const cost = (start.t - last.t) * 1000 + Math.hypot(start.u - last.u, start.v - last.v);
      if (!best || cost < best.cost) best = { i, cost };
    }
    if (!best) break;
    used.add(best.i);
    chain = [...list[best.i].filter((p) => p.t < chain[0].t), ...chain];
    joined++;
  }
  return { tracks: [chain, ...order.filter((i) => !used.has(i)).map((i) => list[i])], joined };
}
