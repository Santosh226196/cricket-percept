// liveBall.js — the broadcast panel's canonical ball record.
// One shape feeds the pitch map, wagon wheel, score strip and report. Existing
// auto-analysed deliveries are adapted into this shape, so manual and measured
// balls always stay in the same match log.
import { PITCH_M } from "./cricketMath.js";
import { lengthZone, lineZone, relativeX } from "./pitch.js";
import { WAGON_ZONES } from "./match.js";
import { getField, fielderMetres } from "./field.js";
import { RUN_ASSUMPTIONS as RUN } from "./runModel.js";

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
/** A number, or `fallback` when nothing was given (null and "" are "not given", not 0). */
const num = (v, fallback = 0) => (v != null && v !== "" && Number.isFinite(Number(v)) ? Number(v) : fallback);
const known = (v) => num(v, null);

export const EXTRA_LABELS = { wide: "Wd", noball: "Nb", bye: "B", legbye: "Lb" };
export const EXTRA_NAMES = { wide: "Wide", noball: "No-ball", bye: "Bye", legbye: "Leg-bye" };

export const RUN_COLORS = {
  "-1": "#f8fafc", 0: "#94a3b8", 1: "#8b5cf6", 2: "#a16207",
  3: "#eab308", 4: "#f8fafc", 6: "#ef4444",
};

export function normalizeExtra(extra) {
  const key = String(extra || "none").toLowerCase().replace(/[\s_-]/g, "");
  if (key === "wide") return "wide";
  if (key === "noball" || key === "no") return "noball";
  if (key === "bye") return "bye";
  if (key === "legbye" || key === "legbye") return "legbye";
  return "none";
}

export function extraIsIllegal(extra) {
  const key = normalizeExtra(extra);
  return key === "wide" || key === "noball";
}

export function overOf(ball, index = 0) {
  const n = Math.max(0, num(ball?.ball, index + 1));
  return Math.max(1, Math.floor((n - 1) / 6) + 1);
}

export function ballNumber(ball, index = 0) {
  return Math.max(1, Math.round(num(ball?.ball, index + 1)));
}

/** How a ball appears in the current-over chips. */
export function ballChip(ball) {
  if (!ball) return "–";
  if (ball.wicket) return "W";
  const extra = normalizeExtra(ball.extra);
  if (extra !== "none") {
    const code = EXTRA_LABELS[extra] || "Ex";
    const runs = ballTotalRuns(ball);
    if (runs < 2) return code;
    return extraIsIllegal(extra) ? `${code}+${runs - 1}` : `${runs}${code}`;
  }
  return String(Math.max(0, Math.round(num(ball.runs))));
}

export function ballTotalRuns(ball) {
  if (!ball || ball.wicket) return 0;
  return Math.max(0, Math.round(num(ball.runs))) + Math.max(0, Math.round(num(ball.extraRuns)));
}

/**
 * What a press on the score pad means. Runs on a wide are extras on top of the
 * one-run penalty, runs on a no-ball come off the bat, byes and leg-byes never do.
 */
export function manualResult({ runs = 0, extra = "none", wicket = false } = {}) {
  const n = Math.max(0, Math.round(num(runs))), kind = normalizeExtra(extra);
  if (wicket) return { wicket: true, runs: 0, extra: "none", extraRuns: 0 };
  if (kind === "wide") return { wicket: false, runs: 0, extra: kind, extraRuns: 1 + n };
  if (kind === "noball") return { wicket: false, runs: n, extra: kind, extraRuns: 1 };
  if (kind === "bye" || kind === "legbye") return { wicket: false, runs: 0, extra: kind, extraRuns: Math.max(1, n) };
  return { wicket: false, runs: n, extra: "none", extraRuns: 0 };
}

/** Over number of each ball: wides and no-balls are bowled again, so they do not use one up. */
export function overNumbers(balls = []) {
  let legal = 0;
  return balls.map((b) => {
    const over = Math.floor(legal / 6) + 1;
    if (!extraIsIllegal(b?.extra)) legal++;
    return over;
  });
}

export function shotZone(angle) {
  if (!Number.isFinite(angle)) return null;
  const a = angle;
  return WAGON_ZONES.find((z) => a >= z.lo && a < z.hi)?.key || "Other";
}

/** Convert a canonical ball into the delivery shape used by match.js. */
export function toDelivery(ball, index = 0, { hand = "right" } = {}) {
  if (!ball) return null;
  const n = ballNumber(ball, index);
  const extra = normalizeExtra(ball.extra);
  const battingRuns = Math.max(0, Math.round(num(ball.runs)));
  const extraRuns = Math.max(0, Math.round(num(ball.extraRuns)));
  const total = ball.wicket ? -1 : battingRuns + extraRuns;
  // Entered by hand: whatever was left empty stays unknown on every page.
  const lengthGiven = known(ball.lengthM) ?? known(ball.bounce?.z);
  const lengthM = lengthGiven == null ? null : clamp(lengthGiven, 0, PITCH_M);
  const lineM = known(ball.bounce?.x);   // already from the batter's side: + is off
  const length = lengthM == null ? null : lengthZone(lengthM);
  const line = lineM == null ? null : lineZone(lineM);
  const bouncer = lengthM == null || lineM == null ? null : { x: relativeX(lineM, ball.hand || hand), z: lengthM, xr: lineM };
  const release = {
    x: relativeX(ball.release?.x ?? 0, ball.hand || hand), y: 1.85,
    z: Number.isFinite(ball.release?.z) ? ball.release.z : PITCH_M,
  };
  const shotAngle = Number.isFinite(ball.shot?.angle) ? ball.shot.angle : null;
  const carry = ball.shot?.distance > 0 ? ball.shot.distance : null;
  const height = ["air", "ground"].includes(ball.shot?.height) ? ball.shot.height : null;
  const played = carry != null || shotAngle != null || battingRuns > 0;
  const extraCode = EXTRA_NAMES[extra] || undefined;
  return {
    id: ball.id ?? `manual-${Date.now()}-${index}`,
    n,
    side: played ? "both" : "bowling",   // `speed` below is the bowler's
    contact: played || undefined,
    runsCorrected: true,                 // the score was given: a new field or a check never changes it
    hand: ball.hand || hand,
    legalBall: !extraIsIllegal(extra),
    extras: extraRuns,
    extraType: extraCode,
    runs: total,
    batterRuns: battingRuns,
    dot: !ball.wicket && total === 0,
    wicket: Boolean(ball.wicket),
    shot: ball.shot?.name || (ball.wicket ? "WICKET" : null) || shotZone(shotAngle) || extraCode || (total ? `${total} ${total === 1 ? "run" : "runs"}` : "DOT BALL"),
    angleDeg: shotAngle,
    carry,
    height,
    power: ball.shot?.power > 0 ? ball.shot.power : null,
    speed: Number.isFinite(ball.speed) ? ball.speed : null,
    lengthM,
    lengthZone: length?.label ?? null,
    line: line?.label ?? null,
    lineSide: line?.side ?? null,
    movement: ball.swingLabel || (ball.swingCm ? `${Math.abs(ball.swingCm)} cm` : "Straight"),
    moveCm: Number.isFinite(ball.swingCm) ? ball.swingCm : null,
    swingKind: ball.swingKind || null,
    bounce: bouncer,
    report: bouncer && {
      release,
      bounce: bouncer,
      path: [],
      lengthM,
      length,
      line,
      direction: { label: ball.swingLabel || "Straight", cm: ball.swingCm ?? 0 },
    },
    runDetail: { runs: total, label: ball.wicket ? "WICKET" : `${total} RUNS`, reason: ball.source === "video" ? "Read from a saved match" : "Entered by hand", confidence: 1 },
    wire: { ...ball, hand: ball.hand || hand },
  };
}

/** Adapt an auto-analysed delivery into the canonical broadcast record. */
export function fromDelivery(delivery, index = 0, { hand: matchHand = "right" } = {}) {
  if (!delivery) return null;
  const hand = delivery.hand || matchHand;
  if (delivery.wire) {
    return {
      ...delivery.wire,
      hand: delivery.hand || delivery.wire.hand || matchHand,
      id: delivery.id ?? delivery.wire.id,
      ball: ballNumber(delivery.wire, index),
      over: overOf(delivery.wire, index),
      // The score may have been corrected since it was typed in.
      runs: Math.max(0, num(delivery.batterRuns)), extra: normalizeExtra(delivery.extraType),
      extraRuns: Math.max(0, num(delivery.extras)), wicket: delivery.runs === -1,
    };
  }
  const report = delivery.report || {};
  const bounce = delivery.bounce || report.bounce || null;
  const release = report.release || delivery.path?.[0] || null;
  const extra = normalizeExtra(delivery.extraType);
  const total = Math.max(0, Math.round(num(delivery.runs)));
  const bat = Math.max(0, Math.round(num(delivery.batterRuns, extra === "none" ? total : 0)));
  const extraRuns = Math.max(0, Math.round(num(delivery.extras, extra !== "none" ? Math.max(0, total - bat) : 0)));
  // A ball whose bounce was not seen has no length or line, not "0 m, middle stump".
  const lengthGiven = known(delivery.lengthM) ?? known(bounce?.z);
  const lengthM = lengthGiven == null ? null : clamp(lengthGiven, 0, PITCH_M);
  const lineM = known(bounce?.xr) ?? (known(bounce?.x) == null ? null : relativeX(bounce.x, hand));
  const shotAngle = Number.isFinite(delivery.angleDeg)
    ? delivery.angleDeg
    : delivery.shotResult?.direction?.angleDeg;
  const carry = Number.isFinite(delivery.carry) ? delivery.carry : delivery.shotResult?.distance;
  const launch = delivery.shotResult?.launchAngle;
  const height = delivery.height || (Number.isFinite(launch) ? (launch >= 10 ? "air" : "ground") : null);
  const releaseZ = Number.isFinite(release?.z) ? release.z : PITCH_M;
  const bowlAngle = Number.isFinite(bounce?.z) && lineM != null
    ? Math.atan2(lineM - relativeX(num(release?.x), hand), Math.max(.5, releaseZ - bounce.z)) * 180 / Math.PI
    : 0;
  return {
    id: delivery.id ?? `auto-${index}`,
    source: "video",
    ball: index + 1,
    over: overOf({ ball: index + 1 }, index),
    bowler: delivery.bowler || "",
    batsman: delivery.batsman || "",
    release: { x: relativeX(num(release?.x), hand), z: releaseZ },
    bounce: { x: lineM, z: lengthM },
    lengthM,
    lengthLabel: delivery.lengthZone || (lengthM == null ? null : lengthZone(lengthM).label),
    lineLabel: delivery.line || (lineM == null ? null : lineZone(lineM).label),
    lineSide: delivery.lineSide || (lineM == null ? null : lineZone(lineM).side),
    hand,
    bowlAngle,
    swingCm: Number.isFinite(delivery.moveCm) ? delivery.moveCm : null,
    swingLabel: delivery.movement || (delivery.swingKind ? delivery.movement : "Straight"),
    swingKind: delivery.swingKind || null,
    speed: Number.isFinite(delivery.speed) ? delivery.speed : null,
    runs: bat,
    extra,
    extraRuns,
    freeHit: Boolean(delivery.freeHit),
    wicket: delivery.runs === -1,
    shot: {
      name: typeof delivery.shot === "string" ? delivery.shot : null,
      angle: Number.isFinite(shotAngle) ? shotAngle : null,
      distance: Number.isFinite(carry) ? carry : 0,
      height,
      power: Number.isFinite(delivery.power) ? delivery.power : 0,
    },
    note: delivery.runDetail?.reason || delivery.shot || "",
  };
}

export function ballsFromDeliveries(deliveries = [], hand = "right") {
  const balls = (Array.isArray(deliveries) ? deliveries : [])
    .filter(Boolean)
    .map((d, i) => fromDelivery(d, i, { hand }))
    .filter(Boolean);
  const overs = overNumbers(balls);
  return balls.map((b, i) => ({ ...b, ball: i + 1, over: overs[i] }));
}

/** A fresh, fully populated manual entry. */
export function blankBall(overrides = {}) {
  const ball = {
    id: `ball-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
    ball: 1, over: 1, bowler: "", batsman: "",
    release: { x: 0, z: PITCH_M }, bounce: { x: 0, z: 5 },
    lengthM: 5, lengthLabel: "Good length", lineLabel: "Middle stump", lineSide: "middle",
    bowlAngle: 0, swingCm: 0, swingLabel: "Straight", swingKind: "straight",
    speed: null, runs: 0, extra: "none", extraRuns: 0, freeHit: false, wicket: false,
    shot: { angle: 0, distance: 0, height: "ground", power: 0 }, note: "Manual input",
  };
  return { ...ball, ...overrides, release: { ...ball.release, ...(overrides.release || {}) }, bounce: { ...ball.bounce, ...(overrides.bounce || {}) }, shot: { ...ball.shot, ...(overrides.shot || {}) } };
}

/** Safe import: accepts either a raw array or { balls: [...] }. */
export function normalizeBalls(input) {
  const rows = Array.isArray(input) ? input : Array.isArray(input?.balls) ? input.balls : [];
  return rows.map((raw, i) => {
    const base = blankBall();
    const extra = normalizeExtra(raw.extra);
    const bounceX = known(raw.bounce?.x) ?? known(raw.lineM);
    const rawZ = known(raw.bounce?.z) ?? known(raw.lengthM);
    const bounceZ = rawZ == null ? null : clamp(rawZ, 0, PITCH_M);
    return {
      ...base,
      ...raw,
      id: raw.id || `import-${Date.now()}-${i}`,
      ball: Math.max(1, Math.round(num(raw.ball, i + 1))),
      over: Math.max(1, Math.round(num(raw.over, Math.floor(i / 6) + 1))),
      release: { x: num(raw.release?.x), z: num(raw.release?.z, PITCH_M) },
      bounce: { x: bounceX, z: bounceZ },
      lengthM: known(raw.lengthM) == null ? bounceZ : clamp(num(raw.lengthM), 0, PITCH_M),
      runs: Math.max(0, Math.round(num(raw.runs))),
      extra,
      extraRuns: Math.max(0, Math.round(num(raw.extraRuns))),
      freeHit: Boolean(raw.freeHit),
      wicket: Boolean(raw.wicket),
      shot: {
        angle: known(raw.shot?.angle),
        distance: Math.max(0, num(raw.shot?.distance)),
        height: ["air", "ground"].includes(raw.shot?.height) ? raw.shot.height : null,
        power: clamp(num(raw.shot?.power), 0, 100),
      },
    };
  });
}

const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const nearestEnd = (p) => Math.min(Math.hypot(p.x, p.z), Math.hypot(p.x, p.z - PITCH_M));

/**
 * Chance a throw beats the batters, with the same running and throwing figures
 * as the run prediction. `nearestM`: fielder to ball, `throwM`: ball to the
 * nearer wicket, `hitM`: bat to ball. A throw in time still has to be taken or hit.
 */
export function runOutChance({ nearestM = 0, throwM = 25, hitM = throwM, runs = 1 } = {}) {
  if (!(runs > 0)) return { pct: 0, throwS: 0, runS: 0 };
  const there = Math.max(hitM / 18, RUN.reactS + Math.max(0, nearestM - RUN.reachM) / RUN.runMs);
  const throwS = there + RUN.pickupS + Math.max(0, throwM) / RUN.throwMs + RUN.gatherS;
  const runS = RUN.callS * 0.4 + Math.round(runs) * RUN.perRunS;
  return { pct: Math.round(sigmoid((runS - throwS) / 0.45) * 80), throwS, runS };
}

/** Run-out chance of a logged ball: only for runs actually run, off a shot whose direction and distance are known. */
export function runOutForBall(ball, { fieldKey, hand } = {}) {
  const runs = Math.max(0, Math.round(num(ball?.runs)));
  if (ball?.wicket || runs < 1 || runs > 3 || known(ball?.shot?.angle) == null || !(ball?.shot?.distance > 0)) return null;
  const side = ball.hand || hand;
  const nearest = nearestFielderForBall(ball, { fieldKey, hand: side });
  const a = (ball.shot.angle * Math.PI) / 180, d = ball.shot.distance;
  const throwM = nearestEnd({ x: Math.sin(a) * d, z: Math.cos(a) * d });
  return { nearest, ...runOutChance({ nearestM: nearest.d, throwM, hitM: d, runs }) };
}

/** Nearest fielder to the shot landing point, for the run-out probability. */
export function nearestFielderForBall(ball, { fieldKey = "attacking", hand = "right" } = {}) {
  const angle = (num(ball?.shot?.angle) * Math.PI) / 180;
  const dist = Math.max(0, num(ball?.shot?.distance));
  // Shot angles are from the batter's side (+ off); the field is drawn from the camera's.
  const land = { x: relativeX(Math.sin(angle) * dist, hand), z: Math.cos(angle) * dist };
  const field = getField(fieldKey);
  const best = field.fielders
    .filter((f) => f.role !== "bowler")
    .map((f) => {
      const p = fielderMetres(f, hand);
      const d = Math.hypot(land.x - p.x, land.z - p.z);
      return { name: f.name, d, role: f.role };
    })
    .sort((a, b) => a.d - b.d)[0];
  return best || { name: "–", d: 0, role: "outfield" };
}

export function reportFromBalls(balls = [], { fieldKey = "attacking", hand = "right", ropeM = 65 } = {}) {
  const rows = Array.isArray(balls) ? balls.filter(Boolean) : [];
  const legal = rows.filter((b) => !extraIsIllegal(b.extra));
  const dots = legal.filter((b) => !b.wicket && ballTotalRuns(b) === 0).length;
  const shots = rows.filter((b) => b.shot?.distance > 0);
  const zoneMap = Object.fromEntries(WAGON_ZONES.map((z) => [z.key, { zone: z.key, balls: 0, runs: 0 }]));
  rows.forEach((b) => {
    const zone = shotZone(b.shot?.angle);
    if (!zone) return;                       // direction not known: no zone to give it to
    if (!zoneMap[zone]) zoneMap[zone] = { zone, balls: 0, runs: 0 };
    zoneMap[zone].balls += 1;
    zoneMap[zone].runs += ballTotalRuns(b);
  });
  const runouts = rows.map((b) => ({ ball: b, ...runOutForBall(b, { fieldKey, hand }) })).filter((r) => r.nearest).sort((a, b) => b.pct - a.pct);
  const extras = rows.reduce((acc, b) => {
    const key = normalizeExtra(b.extra);
    if (key !== "none") acc[key] = (acc[key] || 0) + 1;
    return acc;
  }, { wide: 0, noball: 0, bye: 0, legbye: 0 });
  return {
    balls: rows.length,
    legalBalls: legal.length,
    runs: rows.reduce((a, b) => a + ballTotalRuns(b), 0),
    wickets: rows.filter((b) => b.wicket).length,
    dots,
    dotPct: legal.length ? Math.round((dots / legal.length) * 100) : 0,
    boundaries: rows.filter((b) => b.runs === 4 || b.runs === 6).length,
    avgShotM: shots.length ? shots.reduce((a, b) => a + b.shot.distance, 0) / shots.length : 0,
    maxShotM: shots.length ? Math.max(...shots.map((b) => b.shot.distance)) : 0,
    zones: Object.values(zoneMap),
    runouts,
    maxRunOut: runouts[0] || null,
    extras,
    ropeM,
  };
}
