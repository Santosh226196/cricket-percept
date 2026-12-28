// match.js — pure match-scoring helpers. No DOM, no React: unit-testable.
// A dot ball is still a delivery: it is analysed, logged and counted in overs.

import { simulateRuns } from "./runModel.js";
import { carryOf } from "./battingCharts.js";

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const finite = (v) => (Number.isFinite(v) ? v : null);

/** The nine wagon-wheel sectors, in hand-relative degrees (0 = straight, + = off). */
export const WAGON = ["Fine leg", "Square leg", "Mid-wicket", "Mid-on", "Straight", "Mid-off", "Cover", "Point", "Third man"];
// Mirror images across the pitch: mid-on ↔ mid-off, mid-wicket ↔ cover,
// square leg ↔ point, fine leg ↔ third man (as the fielding positions in field.js).
export const WAGON_ZONES = [
  { key: "Fine leg", lo: -150, hi: -90 }, { key: "Square leg", lo: -90, hi: -60 },
  { key: "Mid-wicket", lo: -60, hi: -30 }, { key: "Mid-on", lo: -30, hi: -12 }, { key: "Straight", lo: -12, hi: 12 },
  { key: "Mid-off", lo: 12, hi: 30 }, { key: "Cover", lo: 30, hi: 60 },
  { key: "Point", lo: 60, hi: 90 }, { key: "Third man", lo: 90, hi: 150 },
];

/** Which fielding zone a hand-relative shot angle belongs to. */
export function fielderForAngle(angleDeg) {
  const a = clamp(finite(angleDeg) ?? 0, -180, 180);
  return WAGON_ZONES.find((z) => a >= z.lo && a < z.hi)?.key ?? (a < 0 ? "Fine leg" : "Third man");
}

const wagonKey = (d = {}) => {
  const a = finite(d.angleDeg) ?? finite(d.shotResult?.direction?.angleDeg);
  if (a != null) return fielderForAngle(a);
  const r = d.shot || "";
  if (!r || r === "DOT BALL" || r === "NO CONTACT") return null;
  if (/third man/i.test(r)) return "Third man";
  if (/behind square/i.test(r)) return "Fine leg";
  return WAGON.find((w) => r.includes(w)) || null;
};

/** Wagon wheel from measured angles, with a text fallback for older logs. */
export function wagonWheel(deliveries = []) {
  const map = Object.fromEntries(WAGON.map((k) => [k, { region: k, balls: 0, runs: 0, shots: [] }]));
  deliveries.forEach((d) => {
    const k = wagonKey(d);
    if (!k) return;
    const runs = Math.max(0, finite(d.runs) ?? 0);
    map[k].balls += 1;
    map[k].runs += runs;
    map[k].shots.push({
      id: d.id, runs, angleDeg: finite(d.angleDeg) ?? finite(d.shotResult?.direction?.angleDeg),
      carry: finite(d.carry), power: finite(d.power), region: k,
    });
  });
  return WAGON.map((k) => map[k]);
}

const RUN_LABEL = { 0: "DOT BALL", 1: "ONE", 4: "FOUR", 6: "SIX" };
const pct = (p) => `${Math.round(p * 100)}%`;

/**
 * Likely runs for a measured shot against the chosen field (see runModel.js).
 * `confidence` is the share of the shot's measurement error that gives this
 * score; `probs` lists the others. A shot with no measured carry has no run
 * value: that is unknown, not a dot ball.
 */
export function estimateRuns(shot, { ropeM = 65, fieldKey } = {}) {
  if (!shot) return { runs: 0, label: "DOT BALL", reason: "No bat contact", confidence: 0 };
  const carry = finite(shot.distance);
  if (carry == null) {
    // Entered by hand: the result was given, not measured.
    const given = { SIX: 6, FOUR: 4, SINGLE: 1 }[shot.label];
    return given ? { runs: given, label: RUN_LABEL[given], reason: "Entered result", confidence: 0.8 }
      : { runs: null, label: "unverified", reason: "Carry was not measured, so runs are unknown", confidence: 0, unverified: true };
  }
  const r = simulateRuns(shot, { ropeM, fieldKey });
  const by = fielderForAngle(shot.direction?.angleDeg);
  const hit = `${Math.round(carry)} m carry at ${Math.round(finite(shot.exitKmh) ?? 0)} km/h toward ${by}`;
  const vs = r.open ? "no fielders" : `${r.field} field`;
  let reason;
  if (r.runs === 6) reason = `${hit}: clears the ${ropeM} m rope`;
  else if (r.runs === 4 && r.open) reason = `${hit}: runs on to the ${ropeM} m boundary`;
  else if (r.runs === 4) reason = `${hit}: beats the ${vs} to the ${ropeM} m rope`;
  else if (r.runs === 0 && r.catchChance >= 0.35) reason = `${hit}: in the air near ${r.fielder}, a catching chance`;
  else if (r.runs === 0) reason = r.fielder ? `${hit}: ${r.fielder} ${r.open ? "picks it up" : "cuts it off"}, no run` : `${hit}: stays close to the bat`;
  else reason = `${hit}: ${r.fielder} fields it, time for ${r.runs}`;
  if (r.runs === 0 && r.catchChance >= 0.35) reason += ` (held ${pct(r.catchChance)} of the time, ${vs})`;
  else if (r.p < 0.95) reason += ` (${pct(r.p)} likely, ${vs})`;
  return { runs: r.runs, label: RUN_LABEL[r.runs] ?? `${r.runs} RUNS`, reason,
    confidence: Math.round(Math.min(0.95, r.p) * 100) / 100,
    probs: r.probs, expected: r.expected, boundaryChance: r.boundaryChance, catchChance: r.catchChance, nearest: r.fielder || by, field: r.field, open: r.open, rollM: r.rollM, stop: r.stop };
}

/** What `estimateRuns` and `shotHeight` need of a shot, small enough to keep with a logged ball. */
export function runInput(shot) {
  if (!shot) return undefined;
  const keep = {};
  for (const k of ["distance", "exitKmh", "launchAngle", "maxHeight", "flightTime", "landingMs", "landingDeg", "rollM", "drag", "grounded", "after", "seen", "direction", "directionQuality", "errors"]) if (shot[k] !== undefined) keep[k] = shot[k];
  return keep;
}

/** Runs for an analysed ball against a field, or null when they cannot be told. */
export function predictRuns(ball, { ropeM = 65, fieldKey } = {}) {
  if (!ball || ball.contact !== true || ball.missed || ball.untrusted || carryOf(ball) == null) return null;
  const shot = ball.shotResult || ball.runInput;
  if (!shot) return null;
  const r = estimateRuns(shot, { ropeM, fieldKey });
  return r.runs == null || r.unverified ? null : r;
}

/** The same ball scored against another field. Scores set by hand, wickets and extras stay. */
export function rescore(ball, opts) {
  if (!ball || ball.runsCorrected || ball.wicket || ball.extraType || ball.extras || ball.runUnverified || ball.runDetail?.unverified) return ball;
  const r = predictRuns(ball, opts);
  if (!r) return ball;
  const next = { ...ball, runs: r.runs, batterRuns: r.runs, dot: isDot(r.runs), runDetail: { ...(ball.runDetail || {}), ...r } };
  return { ...next, broadcast: broadcastCall(next) };
}

/** Auto result from the measured shot: boundaries, gaps, dots — not always 1. */
export function runsFromShot(shot, opts = {}) {
  return estimateRuns(shot, opts).runs;
}

/** Runs off the bat; -1 stays a wicket. Penalty runs and byes are not the batter's: a four off a no-ball is a four. */
export function batRunsOf(d) {
  if (d?.runs === -1) return -1;
  if (finite(d?.batterRuns) != null) return Math.max(0, d.batterRuns);
  return d?.extraType ? 0 : Math.max(0, finite(d?.runs) ?? 0);
}

export const isDot = (runs) => runs === 0;

// A named shot reads as itself; a bare field region needs "to".
const shotPhrase = (b) => (b.shotType || /not measured/i.test(b.shot) ? b.shot.toLowerCase() : `to ${b.shot.toLowerCase()}`);

/** Broadcast-style commentary line for a delivery (production scorecard feed). */
export function broadcastCall(b = {}) {
  if (!b.id && !b.n) return "Awaiting delivery…";
  const bits = [];
  // Camera moved or the flight was not seen: no measured numbers on air.
  const held = b.measurementsHeld || (b.fallbacks || []).some((f) => f.id === "server-camera-moving");
  if (held) {
    // nothing measured to say
  } else if (b.side === "bowling" || (b.side === "both" && !b.contact)) {
    if (b.speed) bits.push(`${b.speed} km/h`);
    if (b.lengthZone && b.lengthZone !== "–") bits.push(b.lengthZone.toLowerCase());
    if (b.line && b.line !== "–") bits.push(b.line.toLowerCase());
    if (b.movement && b.movement !== "–") bits.push(b.movement.toLowerCase());
  } else if (b.side === "both") {
    // Delivery and shot from the same ball: pace and length, then the shot.
    if (b.speed) bits.push(`${b.speed} km/h`);
    if (b.lengthZone && b.lengthZone !== "–") bits.push(b.lengthZone.toLowerCase());
    if (b.exitSpeed) bits.push(`${b.exitSpeed} km/h off the bat`);
    if (b.shot && b.shot !== "NO CONTACT" && b.shot !== "DOT BALL" && b.directionQuality?.ok !== false) bits.push(shotPhrase(b));
  } else {
    if (b.speed) bits.push(`${b.speed} km/h off the bat`);
    if (b.shot && b.shot !== "NO CONTACT" && b.shot !== "DOT BALL") {
      // Never say a region on air that the tracking cannot back up.
      const q = b.directionQuality;
      if (q && q.ok === false) {
        if (q.lateral === "clear" && Number.isFinite(b.angleDeg)) bits.push(b.angleDeg >= 0 ? "into the off side" : "into the leg side");
      } else bits.push(shotPhrase(b));
    }
    if (b.carry) bits.push(`${b.carry} m carry`);
  }
  if (b.power != null && !held) bits.push(`power ${b.power}/100`);
  const kind = b.wicket?.kind ? `${b.wicket.kind}` : "";
  bits.push(b.runs === -1 ? (kind ? `OUT, ${kind}${b.wicket.confirmed ? "" : " (to confirm)"}` : "wicket") : b.runs === 0 ? "no run" : b.runs == null ? "runs not verified" : `${b.runs} run${b.runs === 1 ? "" : "s"}`);
  return bits.join(" · ");
}

/** One-over production summary (the last 6 deliveries). */
export function lastOverAnalysis(deliveries = []) {
  const balls = deliveries.slice(-6);
  const sw = balls.filter((d) => Number.isFinite(d.moveCm));
  return {
    balls,
    count: balls.length,
    runs: balls.reduce((a, d) => a + Math.max(0, finite(d.runs) ?? 0), 0),
    dots: balls.filter((d) => d.runs === 0).length,
    avgSwingCm: sw.length ? Math.round(sw.reduce((a, d) => a + d.moveCm, 0) / sw.length) : null,
    avgSpeed: balls.filter((d) => d.speed).length
      ? Math.round(balls.filter((d) => d.speed).reduce((a, d) => a + d.speed, 0) / balls.filter((d) => d.speed).length)
      : null,
    wheel: wagonWheel(balls),
  };
}

const oversText = (balls) => `${Math.floor(balls / 6)}.${balls % 6}`;

/** Scorecard aggregate for a ball-by-ball delivery log. */
export function matchStats(deliveries = []) {
  const balls = deliveries.reduce((a, d) => a + (d.legalBall === false ? 0 : 1), 0);
  // A wicket is stored as -1 so it can be flagged, but it scores zero runs.
  const runs = deliveries.reduce((a, d) => a + Math.max(0, finite(d.runs) ?? 0), 0);
  const wickets = deliveries.filter((d) => d.runs === -1).length;
  const dots = deliveries.filter((d) => d.runs === 0).length;

  // Wides and no-balls add to the over but do not use a legal delivery.
  const perOver = [];
  let over = { over: 1, runs: 0, dots: 0, wickets: 0, legalBalls: 0 };
  deliveries.forEach((d) => {
    over.runs += Math.max(0, finite(d.runs) ?? 0);
    if (d.runs === 0 && d.legalBall !== false) over.dots++;
    if (d.runs === -1) over.wickets++;
    if (d.legalBall !== false) over.legalBalls++;
    if (over.legalBalls === 6) {
      perOver.push(over);
      over = { over: perOver.length + 1, runs: 0, dots: 0, wickets: 0, legalBalls: 0 };
    }
  });
  if (over.legalBalls || over.runs || over.wickets) perOver.push(over);

  return {
    runs, balls, wickets, dots, events: deliveries.length,
    overs: oversText(balls),
    runRate: balls ? runs / (balls / 6) : 0,
    extras: deliveries.reduce((a, d) => a + (d.extras || 0), 0),
    fours: deliveries.filter((d) => batRunsOf(d) === 4).length,
    sixes: deliveries.filter((d) => batRunsOf(d) === 6).length,
    avgMs: deliveries.length ? Math.round(deliveries.reduce((a, d) => a + (d.ms || 0), 0) / deliveries.length) : 0,
    perOver: perOver.reverse().slice(0, 4),
  };
}

/** Chip text for one ball: W, •, 4, 1wd, 1nb … */
export function ballChipText(d = {}) {
  if (d.runs === -1) return "W";
  if (d.extraType === "Wide") return `${Math.max(1, d.runs || 1)}wd`;
  if (d.extraType === "No-ball") return `${Math.max(1, d.runs || 1)}nb`;
  if (d.extraType === "Bye") return `${d.runs || 1}b`;
  if (d.extraType === "Leg-bye") return `${d.runs || 1}lb`;
  return d.runs > 0 ? String(d.runs) : "•";
}

/**
 * Per-ball scorecard grouped by over (wides / no-balls do not use up a ball).
 * @returns {Array<{over:number, runs:number, wickets:number, balls:Array<{label:string, chip:string, index:number, d:object}>}>}
 */
export function oversWithBalls(deliveries = []) {
  const overs = [];
  let cur = null, legal = 0;
  deliveries.forEach((d, index) => {
    const overNo = Math.floor(legal / 6) + 1;
    if (!cur || cur.over !== overNo) { cur = { over: overNo, runs: 0, wickets: 0, balls: [] }; overs.push(cur); }
    const isLegal = d.legalBall !== false;
    // An extra is scored against the ball that is then re-bowled (0.3wd, then 0.3).
    cur.balls.push({ label: `${overNo - 1}.${(legal % 6) + 1}`, chip: ballChipText(d), index, d });
    cur.runs += d.runs > 0 ? d.runs : 0;
    if (d.runs === -1) cur.wickets++;
    if (isLegal) legal++;
  });
  return overs;
}
