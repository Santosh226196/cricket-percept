// match.js — pure match-scoring helpers. No DOM, no React: unit-testable.
// A dot ball is still a delivery: it is analysed, logged and counted in overs.

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const finite = (v) => (Number.isFinite(v) ? v : null);

/** Standard fielding positions, metres from the batter's stumps.
 *  +x = off side for a right-hander, +z = toward the bowler. Shared with the 3D ground. */
export const FIELDERS = [
  { n: "Keeper", x: 0, z: -1.5 }, { n: "Slip", x: 1.1, z: -1 },
  { n: "Gully", x: 2.6, z: 1 }, { n: "Point", x: 6.5, z: 2.5 },
  { n: "Cover", x: 9, z: 9 }, { n: "Mid-off", x: 3.2, z: 17 },
  { n: "Mid-on", x: -3.2, z: 17 }, { n: "Mid-wicket", x: -9, z: 9 },
  { n: "Square leg", x: -6.5, z: 2.5 }, { n: "Fine leg", x: -2.5, z: -7 },
  { n: "Third man", x: 4, z: -7 },
];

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

/**
 * Production-style run estimate from the measured shot.
 * Boundaries come from the flight simulation (carry past the rope, or carry +
 * roll). Non-boundary runs are decided from carry, exit speed, launch and the
 * gap to the nearest fielder — so a mistimed chip is a dot/one and a ball into
 * a gap in the outfield is two or three, instead of always one.
 */
export function estimateRuns(shot, { ropeM = 65 } = {}) {
  if (!shot) return { runs: 0, label: "DOT BALL", reason: "No bat contact", confidence: 0 };
  const carry = Math.max(0, finite(shot.distance) ?? 0);
  const total = Math.max(carry, finite(shot.carryAndRoll) ?? carry);
  const exit = Math.max(0, finite(shot.exitKmh) ?? 0);
  const launch = Math.max(0, finite(shot.launchAngle) ?? 0);
  const angle = finite(shot.direction?.angleDeg) ?? 0;
  const rad = (angle * Math.PI) / 180;
  const land = shot.path?.[shot.path.length - 1];
  // Landing point in hand-relative terms (+x = off side), from the shot angle,
  // which already follows the batter's hand. Raw world x would mirror the gap
  // for a left-hander.
  const reach = (finite(land?.x) != null && finite(land?.z) != null) ? Math.hypot(land.x, land.z) : carry;
  const x = Math.sin(rad) * reach;
  const z = Math.cos(rad) * reach;
  const nearest = FIELDERS.reduce((best, f) => {
    const d = Math.hypot(x - f.x, z - f.z);
    return d < best.d ? { d, n: f.n } : best;
  }, { d: Infinity, n: "–" });

  if (shot.label === "SIX" || carry >= ropeM)
    return { runs: 6, label: "SIX", reason: `Carried ${Math.round(carry)} m over the ${ropeM} m rope`, confidence: .95, nearest: nearest.n };
  if (shot.label === "FOUR" || total >= ropeM)
    return { runs: 4, label: "FOUR", reason: `Landed ${Math.round(carry)} m and reached the rope after ${Math.round(total - carry)} m of roll`, confidence: .9, nearest: nearest.n };
  if (shot.label === "SINGLE")
    return { runs: 1, label: "ONE", reason: "Measured single", confidence: .8, nearest: nearest.n };

  let runs, reason;
  if (carry < 8 || exit < 55 || (launch < 8 && carry < 18)) {
    runs = 0; reason = `Mistimed: ${Math.round(carry)} m carry at ${Math.round(exit)} km/h — fielded close`;
  } else if (nearest.d > 8 && carry > ropeM * .82) {
    runs = 3; reason = `Deep into the ${nearest.n} gap (${Math.round(carry)} m carry)`;
  } else if (carry >= 27.43 || (nearest.d > 6 && carry > 16)) {
    runs = 2; reason = `Past the ${nearest.n} gap into the outfield (${Math.round(carry)} m carry)`;
  } else if (nearest.d < 2.5 && carry < 15) {
    runs = 0; reason = `Straight to ${nearest.n} (${Math.round(carry)} m carry)`;
  } else {
    runs = 1; reason = `${Math.round(carry)} m carry, ${nearest.d.toFixed(1)} m from ${nearest.n}`;
  }
  if (Math.abs(angle) > 90 && runs > 2) { runs = 2; reason += " · behind the wicket"; }
  return { runs, label: runs === 0 ? "DOT BALL" : runs === 1 ? "ONE" : `${runs} RUNS`, reason,
    confidence: clamp(.55 + carry / ropeM * .3 + (nearest.d > 5 ? .1 : 0), 0, .95), nearest: nearest.n };
}

/** Auto result from the measured shot: boundaries, gaps, dots — not always 1. */
export function runsFromShot(shot, { ropeM = 65 } = {}) {
  return estimateRuns(shot, { ropeM }).runs;
}

export const isDot = (runs) => runs === 0;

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
    if (b.shot && b.shot !== "NO CONTACT" && b.shot !== "DOT BALL" && b.directionQuality?.ok !== false) bits.push(`to ${b.shot.toLowerCase()}`);
  } else {
    if (b.speed) bits.push(`${b.speed} km/h off the bat`);
    if (b.shot && b.shot !== "NO CONTACT" && b.shot !== "DOT BALL") {
      // Never say a region on air that the tracking cannot back up.
      const q = b.directionQuality;
      if (q && q.ok === false) {
        if (q.lateral === "clear" && Number.isFinite(b.angleDeg)) bits.push(b.angleDeg >= 0 ? "into the off side" : "into the leg side");
      } else bits.push(`to ${b.shot.toLowerCase()}`);
    }
    if (b.carry) bits.push(`${b.carry} m carry`);
  }
  if (b.power != null && !held) bits.push(`power ${b.power}/100`);
  const kind = b.wicket?.kind ? `${b.wicket.kind}` : "";
  bits.push(b.runs === -1 ? (kind ? `OUT, ${kind}${b.wicket.confirmed ? "" : " (to confirm)"}` : "wicket") : b.runs === 0 ? "no run" : `${b.runs} run${b.runs === 1 ? "" : "s"}`);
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
    fours: deliveries.filter((d) => d.runs === 4).length,
    sixes: deliveries.filter((d) => d.runs === 6).length,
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
