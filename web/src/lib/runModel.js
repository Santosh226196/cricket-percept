// runModel.js — how many runs a tracked shot is worth against a set field.
// Pure: no DOM, no React.
//
// The ball is followed over the ground (flight, landing, bounces, roll). Every fielder
// runs to cut it off; the first who can reach it picks up and throws to the
// nearer end, and the batters take every run they can finish before that throw.
// Direction and speed from one camera carry error, so the shot is replayed
// across that error and the answer is the most likely score with its chance,
// not one number presented as certain.
import { groundRun, ROLL_DRAG, PITCH_M, G } from "./cricketMath.js";
import { fielderMetres, placedField } from "./field.js";

const fin = (v) => (Number.isFinite(v) ? v : null);
const RAD = Math.PI / 180;

/* Typical club figures. These are assumptions, not measurements of your players. */
export const RUN_ASSUMPTIONS = {
  reactS: 0.6,          // before a fielder moves
  runMs: 6,             // fielder's speed to the ball
  reachM: 1.2,          // dive or stretch either side
  bowlerReactS: 0.9,    // the bowler is still following through
  bowlerRunMs: 4,
  overheadM: 2.4,       // highest ball a fielder can stop
  pickupS: 0.7,         // gather and release
  turnS: 0.5,           // extra when chasing the ball toward the rope
  throwMs: 28,          // throw speed
  gatherS: 0.3,         // take the throw and break the wicket
  callS: 1,             // batters' call, plus the margin they leave
  perRunS: 3,           // one length of the pitch, turn included
  judgeRuns: 0.12,      // how sharply batters judge a run (share of one length)
  cleanMs: 22,          // ball speed a set fielder still stops cleanly half the time at full stretch
  catchReactS: 0.35,    // a catch seen for less than this is a reflex chance
  fetchMs: 1.5,         // with nobody in the field, the ball is only fetched once it is this slow
  deadM: 12,            // a ball that stops this close is not run on
  keeperM: 12,          // in front of the wicket the keeper only leaves the stumps this far
};
const A = RUN_ASSUMPTIONS;
const DT = 0.05;

/** Distance from the bat and height at each step until the ball stops or passes the rope. */
function ballTrack({ carry, air, vh, apex, y0, descent, grounded, after, drag = ROLL_DRAG }, ropeM) {
  const out = [];
  let t = 0;
  for (; t < air; t += DT) {
    const u = t / air;
    out.push({ s: carry * u, y: y0 * (1 - u) + 4 * apex * u * (1 - u) });
    if (carry * u >= ropeM) return out;
  }
  for (const p of groundRun(vh, descent, { drag, rolling: grounded, after, dt: DT, maxS: 14 })) {
    out.push({ s: carry + p.s, y: p.y });
    if (carry + p.s >= ropeM) break;
  }
  return out;
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

/**
 * Chance a fielder who gets there holds on to the ball or stops it. `stretch`
 * is how much of their reach they needed (0 = it came to them, 1 = full dive).
 */
function stopChance(stretch, speedMs) {
  return Math.max(0.35, Math.min(0.99, 1 - 0.5 * stretch ** 2 * Math.min(2, (speedMs / A.cleanMs) ** 2)));
}
function catchChance(stretch, t, speedMs, role) {
  const reflex = sigmoid((t - A.catchReactS) / 0.12);          // no time to see it
  const base = role === "keeper" || role === "close" ? 0.88 : 0.93;
  return base * reflex * (1 - 0.6 * stretch ** 2) * (1 - 0.25 * Math.min(1, speedMs / 45));
}

/** Runs the batters finish before the throw, with the chance of each. */
function runsFrom(fieldS) {
  const m = (fieldS - A.callS) / A.perRunS;                    // lengths they have time for
  const out = [];
  let left = 1;
  for (let k = 3; k >= 1; k--) {
    const p = sigmoid((m - k) / (A.judgeRuns / 1.7));
    const take = Math.max(0, p - (1 - left));
    if (take > 0) out.push({ runs: k, p: take });
    left -= take;
  }
  out.push({ runs: 0, p: left });
  return out;
}

/**
 * One shot, one direction, one speed: every way it can end, with its chance.
 * A fielder who misfields is out of the play and the ball runs on to the next.
 */
function play(flight, angleDeg, men, ropeM) {
  if (flight.carry >= ropeM) return [{ runs: 6, p: 1 }];
  const sin = Math.sin(angleDeg * RAD), cos = Math.cos(angleDeg * RAD);
  const track = ballTrack(flight, ropeM);
  if (track[track.length - 1].s < A.deadM) return [{ runs: 0, dead: true, p: 1 }];
  const out = [], beaten = new Set();
  let left = 1;
  for (let i = 0; i < track.length && left > 0.004; i++) {
    const now = track[i];
    if (now.s >= ropeM) { out.push({ runs: 4, p: left }); return out; }
    if (now.y > A.overheadM) continue;
    const spare = (m, j) => Math.hypot(sin * track[j].s - m.x, cos * track[j].s - m.z) - m.run * Math.max(0, j * DT - m.react);
    let who = null, best = Infinity;
    for (const m of men) {
      if (beaten.has(m)) continue;
      if (m.fetch && (i * DT < flight.air || (i ? now.s - track[i - 1].s : 1) / DT > A.fetchMs)) continue;
      // Somebody has to take the throw: a drive into the covers is not the keeper's ball.
      if (m.role === "keeper" && cos > 0 && now.s > A.keeperM) continue;
      const d = spare(m, i);
      if (d <= A.reachM && d < best) { best = d; who = m; }
    }
    if (!who) continue;
    // This is the first moment they can touch it, at full stretch. With the ball
    // still coming to them they wait for the easier take a step later.
    const air = i * DT < flight.air && flight.launch >= 10;
    let at = i;
    for (let j = i + 1; j <= i + 12 && j < track.length && best > 0; j++) {
      if (who.role === "keeper" && cos > 0 && track[j].s > A.keeperM) break;
      if (track[j].s >= ropeM || track[j].y > A.overheadM || (air && j * DT >= flight.air)) break;
      const d = spare(who, j);
      if (d < best) { best = d; at = j; }
    }
    const { s } = track[at], x = sin * s, z = cos * s, t = at * DT;
    const speed = at ? (s - track[at - 1].s) / DT : flight.vh;
    const stretch = Math.max(0, Math.min(1, best / A.reachM));
    beaten.add(who);
    if (air) {
      const held = left * Math.min(0.97, catchChance(stretch, t, speed, who.role) * who.hands);
      out.push({ runs: 0, who, caught: true, s, t, p: held });
      left -= held;
      // A dropped catch usually stays near the fielder: they gather and throw.
      const throwM = Math.min(Math.hypot(x, z), Math.hypot(x, z - PITCH_M));
      runsFrom(t + 1.2 + A.pickupS + throwM / A.throwMs + A.gatherS).forEach((r) => out.push({ ...r, who, dropped: true, s, t, p: r.p * left }));
      return out;
    }
    const chasing = s > Math.hypot(who.x, who.z) + 2;
    const throwM = Math.min(Math.hypot(x, z), Math.hypot(x, z - PITCH_M));
    const fieldS = t + A.pickupS + (chasing ? A.turnS : 0) + throwM / A.throwMs + A.gatherS;
    const clean = left * stopChance(stretch, speed);
    runsFrom(fieldS).forEach((r) => out.push({ ...r, who, s, t, p: r.p * clean }));
    left -= clean;
  }
  // The ball stopped with nobody on it after a misfield: they run what they can.
  if (left > 0) out.push({ runs: 2, p: left });
  return out;
}

/** Flight in the units `play` needs, from a shotReport() result. */
function flightOf(shot) {
  const carry = Math.max(0, shot.distance);
  const exit = Math.max(0, fin(shot.exitKmh) ?? 0) / 3.6;
  const launch = fin(shot.launchAngle) ?? 0;
  const up = Math.max(0, launch) * RAD;
  const air = fin(shot.flightTime) ?? Math.max((2 * exit * Math.sin(up)) / G, carry / Math.max(1, exit * Math.cos(up)));
  const vh = fin(shot.landingMs) ?? exit * Math.cos(up) * 0.85;      // air drag takes some speed
  const apex = Math.max(0, (fin(shot.maxHeight) ?? (exit * Math.sin(up)) ** 2 / (2 * G)));
  return { carry, launch, air: Math.max(DT, air), vh, apex, grounded: Boolean(shot.grounded), after: shot.after || null, drag: fin(shot.drag) ?? ROLL_DRAG, y0: 0.5, descent: fin(shot.landingDeg) ?? Math.max(4, launch * 1.1) };
}

const NODES = [-2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2];
const SPEEDS = [-1.4, -0.7, 0, 0.7, 1.4];
const weight = (z) => Math.exp(-0.5 * z * z);

/**
 * @param shot  shotReport() result (distance, exitKmh, launchAngle, direction …)
 * @returns {{ runs, p, probs:[{runs,p}], expected, boundaryChance, catchChance, fielder, field, rollM }}
 */
export function simulateRuns(shot, { ropeM = 65, fieldKey } = {}) {
  const field = placedField(fieldKey, ropeM);
  // Low, medium and high difficulty also say how good the fielders are.
  const skill = field.skill || { run: 1, react: 0, hands: 1 };
  // Angles are already relative to the batter's hand, and so is the field.
  const men = field.fielders.map((f) => ({
    name: f.name, role: f.role, ...fielderMetres(f, "right"),
    react: (f.role === "bowler" ? A.bowlerReactS : A.reactS) + skill.react,
    run: (f.role === "bowler" ? A.bowlerRunMs : A.runMs) * skill.run,
    hands: skill.hands, fetch: Boolean(field.open),
  }));
  const flight = flightOf(shot);
  const angle = fin(shot.direction?.angleDeg) ?? 0;
  // Direction error: a few degrees on a clear track, wide when depth was weak.
  // When the flight itself was fitted, its own error is used (never under 4° / 7 %).
  const err = shot.errors;
  const sigma = Math.max(shot.directionQuality?.ok === false ? 14 : err ? 4 : 5, fin(err?.angleDeg) ?? 0);
  const speedSd = fin(err?.speed) == null ? 0.1 : Math.max(0.07, err.speed);
  const tally = new Map(), who = new Map();
  let total = 0, caught = 0;
  const plays = [];
  for (const za of NODES) for (const zs of SPEEDS) {
    const k = 1 + zs * speedSd, w = weight(za) * weight(zs);
    const ends = play({ ...flight, carry: flight.carry * (flight.launch >= 10 ? k * k : k), air: flight.air * (flight.launch >= 10 ? k : 1), vh: flight.vh * k, after: flight.after && { ...flight.after, ms: flight.after.ms * k }, apex: flight.apex * k * k },
      angle + za * sigma, men, ropeM);
    total += w;
    for (const r of ends) {
      const share = w * r.p;
      if (!(share > 0)) continue;
      plays.push({ ...r, w: share });
      tally.set(r.runs, (tally.get(r.runs) || 0) + share);
      if (r.caught) caught += share;
      if (r.who) {
        const key = `${r.runs}|${r.who.name}`;
        who.set(key, (who.get(key) || 0) + share);
      }
    }
  }
  const probs = [...tally].map(([runs, w]) => ({ runs, p: Math.round((w / total) * 100) / 100 })).filter((r) => r.p >= 0.01).sort((a, b) => b.p - a.p);
  const expected = [...tally].reduce((a, [r, w]) => a + r * w, 0) / total;
  const boundaryChance = ((tally.get(4) || 0) + (tally.get(6) || 0)) / total;
  const runs = [...tally].sort((a, b) => b[1] - a[1])[0][0];
  const fielder = [...who].filter(([k]) => k.startsWith(`${runs}|`)).sort((a, b) => b[1] - a[1])[0]?.[0].split("|")[1] || null;
  // The replay shows the likeliest way that score happens: this fielder, this place.
  const shown = plays.filter((r) => r.runs === runs && (r.who?.name ?? null) === fielder).sort((a, b) => b.w - a.w)[0];
  const stop = shown?.who ? { name: shown.who.name, s: shown.s, t: shown.t, caught: Boolean(shown.caught) } : null;
  return { runs, stop, airS: flight.air, p: tally.get(runs) / total, probs, expected: Math.round(expected * 100) / 100, boundaryChance: Math.round(boundaryChance * 100) / 100, catchChance: Math.round((caught / total) * 100) / 100, fielder, field: field.short, open: Boolean(field.open),
    rollM: groundRun(flight.vh, flight.descent, { drag: flight.drag, rolling: flight.grounded, after: flight.after }).at(-1).s };
}
