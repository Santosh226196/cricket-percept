// liveBall.js — the broadcast panel's canonical ball record.
// One shape feeds the pitch map, wagon wheel, score strip and report. Existing
// auto-analysed deliveries are adapted into this shape, so manual and measured
// balls always stay in the same match log.
import { PITCH_M } from "./cricketMath.js";
import { lengthZone, lineZone, relativeX } from "./pitch.js";
import { WAGON_ZONES } from "./match.js";
import { getField, fielderMetres } from "./field.js";

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
const num = (v, fallback = 0) => (Number.isFinite(Number(v)) ? Number(v) : fallback);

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
    const runs = Math.max(0, num(ball.extraRuns));
    return runs > 1 ? `${code}+${runs - 1}` : code;
  }
  return String(Math.max(0, Math.round(num(ball.runs))));
}

export function ballTotalRuns(ball) {
  if (!ball || ball.wicket) return 0;
  return Math.max(0, Math.round(num(ball.runs))) + Math.max(0, Math.round(num(ball.extraRuns)));
}

export function shotZone(angle) {
  const a = Number.isFinite(angle) ? angle : 0;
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
  const lengthM = clamp(num(ball.lengthM, num(ball.bounce?.z, 0)), 0, PITCH_M);
  const lineM = relativeX(num(ball.bounce?.x), hand);
  const length = lengthZone(lengthM);
  const line = lineZone(lineM);
  const bouncer = { x: ball.bounce?.x ?? lineM, z: lengthM };
  const release = {
    x: ball.release?.x ?? 0, y: 1.85,
    z: Number.isFinite(ball.release?.z) ? ball.release.z : PITCH_M,
  };
  const shotAngle = Number.isFinite(ball.shot?.angle) ? ball.shot.angle : null;
  const carry = Number.isFinite(ball.shot?.distance) ? ball.shot.distance : null;
  const height = ball.shot?.height === "air" ? "air" : "ground";
  const extraCode = EXTRA_NAMES[extra] || undefined;
  return {
    id: ball.id ?? `manual-${Date.now()}-${index}`,
    n,
    side: carry != null ? "batting" : "bowling",
    legalBall: !extraIsIllegal(extra),
    extras: extraRuns,
    extraType: extraCode,
    runs: total,
    batterRuns: battingRuns,
    dot: !ball.wicket && total === 0,
    wicket: Boolean(ball.wicket),
    shot: ball.wicket ? "WICKET" : carry != null ? shotZone(shotAngle) : "DOT BALL",
    angleDeg: shotAngle,
    carry,
    height,
    power: Number.isFinite(ball.shot?.power) ? ball.shot.power : null,
    speed: Number.isFinite(ball.speed) ? ball.speed : null,
    lengthM,
    lengthZone: ball.lengthLabel || length.label,
    line: ball.lineLabel || line.label,
    lineSide: ball.lineSide || line.side,
    movement: ball.swingLabel || (ball.swingCm ? `${Math.abs(ball.swingCm)} cm` : "Straight"),
    moveCm: Number.isFinite(ball.swingCm) ? ball.swingCm : null,
    swingKind: ball.swingKind || null,
    bounce: { x: bouncer.x, z: bouncer.z, xr: bouncer.x },
    report: {
      release,
      bounce: { ...bouncer, xr: bouncer.x },
      path: [],
      lengthM,
      length,
      line,
      direction: { label: ball.swingLabel || "Straight", cm: ball.swingCm ?? 0 },
    },
    runDetail: { runs: total, label: ball.wicket ? "WICKET" : `${total} RUNS`, reason: "Manual / broadcast input", confidence: 1 },
    wire: ball,
  };
}

/** Adapt an auto-analysed delivery into the canonical broadcast record. */
export function fromDelivery(delivery, index = 0, { hand = "right" } = {}) {
  if (!delivery) return null;
  if (delivery.wire) {
    return {
      ...delivery.wire,
      id: delivery.id ?? delivery.wire.id,
      ball: ballNumber(delivery.wire, index),
      over: overOf(delivery.wire, index),
    };
  }
  const report = delivery.report || {};
  const bounce = delivery.bounce || report.bounce || null;
  const release = report.release || delivery.path?.[0] || null;
  const extra = normalizeExtra(delivery.extraType);
  const total = Math.max(0, Math.round(num(delivery.runs)));
  const bat = Math.max(0, Math.round(num(delivery.batterRuns, extra === "none" ? total : 0)));
  const extraRuns = Math.max(0, Math.round(num(delivery.extras, extra !== "none" ? Math.max(0, total - bat) : 0)));
  const lengthM = clamp(num(delivery.lengthM, num(bounce?.z, 0)), 0, PITCH_M);
  const lineM = Number.isFinite(bounce?.xr) ? bounce.xr : relativeX(num(bounce?.x), hand);
  const shotAngle = Number.isFinite(delivery.angleDeg)
    ? delivery.angleDeg
    : delivery.shotResult?.direction?.angleDeg;
  const carry = Number.isFinite(delivery.carry) ? delivery.carry : delivery.shotResult?.distance;
  const launch = delivery.shotResult?.launchAngle;
  const height = delivery.height || (Number.isFinite(launch) && launch >= 10 ? "air" : "ground");
  const releaseZ = Number.isFinite(release?.z) ? release.z : PITCH_M;
  const bowlAngle = Number.isFinite(bounce?.z)
    ? Math.atan2(lineM - relativeX(num(release?.x), hand), Math.max(.5, releaseZ - bounce.z)) * 180 / Math.PI
    : 0;
  return {
    id: delivery.id ?? `auto-${index}`,
    ball: index + 1,
    over: overOf({ ball: index + 1 }, index),
    bowler: delivery.bowler || "",
    batsman: delivery.batsman || "",
    release: { x: relativeX(num(release?.x), hand), z: releaseZ },
    bounce: { x: lineM, z: lengthM },
    lengthM,
    lengthLabel: delivery.lengthZone || lengthZone(lengthM).label,
    lineLabel: delivery.line || lineZone(lineM).label,
    lineSide: delivery.lineSide || lineZone(lineM).side,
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
      angle: Number.isFinite(shotAngle) ? shotAngle : 0,
      distance: Number.isFinite(carry) ? carry : 0,
      height,
      power: Number.isFinite(delivery.power) ? delivery.power : 0,
    },
    note: delivery.runDetail?.reason || delivery.shot || "",
  };
}

export function ballsFromDeliveries(deliveries = [], hand = "right") {
  return (Array.isArray(deliveries) ? deliveries : [])
    .filter(Boolean)
    .map((d, i) => fromDelivery(d, i, { hand }))
    .filter(Boolean);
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
    const bounceX = num(raw.bounce?.x, num(raw.lineM, 0));
    const bounceZ = clamp(num(raw.bounce?.z, num(raw.lengthM, 5)), 0, PITCH_M);
    return {
      ...base,
      ...raw,
      id: raw.id || `import-${Date.now()}-${i}`,
      ball: Math.max(1, Math.round(num(raw.ball, i + 1))),
      over: Math.max(1, Math.round(num(raw.over, Math.floor(i / 6) + 1))),
      release: { x: num(raw.release?.x), z: num(raw.release?.z, PITCH_M) },
      bounce: { x: bounceX, z: bounceZ },
      lengthM: clamp(num(raw.lengthM, bounceZ), 0, PITCH_M),
      runs: Math.max(0, Math.round(num(raw.runs))),
      extra,
      extraRuns: Math.max(0, Math.round(num(raw.extraRuns))),
      freeHit: Boolean(raw.freeHit),
      wicket: Boolean(raw.wicket),
      shot: {
        angle: num(raw.shot?.angle),
        distance: Math.max(0, num(raw.shot?.distance)),
        height: raw.shot?.height === "air" ? "air" : "ground",
        power: clamp(num(raw.shot?.power), 0, 100),
      },
    };
  });
}

/** Run-out model for the selected field. All distances in metres. */
export function runOutChance({ nearestM = 0, throwKmh = 110, runSpeed = 7.2, runs = 1 } = {}) {
  if (!(runs > 0)) return { pct: 0, throwS: 0, runS: 0 };
  const throwS = Math.max(0, nearestM) / Math.max(1, throwKmh / 3.6) + 0.22;
  const runS = Math.max(0.7, runs * 17.4 / Math.max(1, runSpeed));
  const edge = clamp((runS - throwS) / 1.45, 0, 1);
  return { pct: Math.round(edge * 100), throwS, runS };
}

/** Nearest fielder to the shot landing point, for the run-out probability. */
export function nearestFielderForBall(ball, { fieldKey = "attacking", hand = "right" } = {}) {
  const angle = (num(ball?.shot?.angle) * Math.PI) / 180;
  const dist = Math.max(0, num(ball?.shot?.distance));
  const land = { x: Math.sin(angle) * dist, z: Math.cos(angle) * dist };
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
  const scoring = rows.filter((b) => ballTotalRuns(b) > 0 && !b.wicket);
  const shots = rows.filter((b) => b.shot?.distance > 0);
  const zoneMap = Object.fromEntries(WAGON_ZONES.map((z) => [z.key, { zone: z.key, balls: 0, runs: 0 }]));
  rows.forEach((b) => {
    const zone = shotZone(b.shot?.angle);
    if (!zoneMap[zone]) zoneMap[zone] = { zone, balls: 0, runs: 0 };
    zoneMap[zone].balls += 1;
    zoneMap[zone].runs += ballTotalRuns(b);
  });
  const runouts = scoring.map((b) => {
    const nearest = nearestFielderForBall(b, { fieldKey, hand });
    const chance = runOutChance({ nearestM: nearest.d, runs: Math.max(1, Math.round(ballTotalRuns(b))) });
    return { ball: b, nearest, pct: chance.pct, throwS: chance.throwS, runS: chance.runS };
  }).sort((a, b) => b.pct - a.pct);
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
