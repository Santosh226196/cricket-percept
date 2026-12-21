// battingCharts.js — data for the batting dashboard charts, from logged balls.
//
// Every number here comes from the analysed deliveries (shot angle, carry,
// launch, bounce, crease crossing, the batter's tracked swing). Where a value
// is estimated rather than measured, the result says so (`src`), and the chart
// labels it. Pure: no DOM, no React.
import { beehivePoints, contactPoints } from "./hawkeye.js";

const fin = (n) => (Number.isFinite(n) ? n : null);
const DEG = 180 / Math.PI;

const firstFinite = (values) => {
  for (const v of values) {
    const f = fin(v);
    if (f != null) return f;
  }
  return null;
};

/** Hand-relative shot angle, including angles kept only in the stored flight. */
export function shotAngleOf(d) {
  return firstFinite([
    d?.angleDeg, d?.angle, d?.direction?.angleDeg,
    d?.track?.shot?.angleDeg, d?.shotResult?.direction?.angleDeg,
  ]);
}

/** Measured carry, including carries kept only in the stored flight.
 *  A stored flight marked `carryUnavailable` is deliberately ignored: the
 *  plausibility gate withdrew that measurement. */
export function carryOf(d) {
  if (d?.carryUnavailable || d?.track?.shot?.carryUnavailable ||
      d?.carryUnavailableReason || d?.angles?.bat?.carryUnavailable) return null;
  return firstFinite([
    d?.carry, d?.distance, d?.shotResult?.distance, d?.shotResult?.carry,
    d?.track?.shot?.distance,
  ]);
}

/** A ball the batter hit (a measured shot direction). */
export const isShot = (d) => shotAngleOf(d) != null && d?.shot !== "NO CONTACT" && d?.contact !== false;

/* ───────────── shot classification ───────────── */

/** Fixed order and colour (categorical slots, dark surface) — never re-ranked. */
export const SHOT_TYPES = [
  { key: "cover", label: "Cover drive", color: "#338ced" },
  { key: "straight", label: "Straight drive", color: "#e76624" },
  { key: "pull", label: "Pull shot", color: "#00a888" },
  { key: "cut", label: "Cut shot", color: "#d28e05" },
  { key: "lofted", label: "Lofted shot", color: "#e24d8b" },
  { key: "flick", label: "Flick", color: "#0aac23" },
  { key: "defensive", label: "Defensive", color: "#9887ef" },
  { key: "glance", label: "Glance / sweep", color: "#eb6263" },
];
const TYPE = Object.fromEntries(SHOT_TYPES.map((t) => [t.key, t]));

export function shotName(d) {
  const t = classifyShot(d);
  return t?.label || (d?.contact ? (d?.shot || "Shot") : "No shot");
}

/**
 * Shot type from what was measured: direction (hand-relative, + = off side),
 * launch angle, carry, exit speed, ball length and ball height at the hit.
 */
export function classifyShot(d) {
  if (!isShot(d)) return null;
  const a = shotAngleOf(d);
  const bat = d.angles?.bat || {};
  const launch = fin(bat.launchDeg) ?? 0;
  const carry = carryOf(d) ?? fin(d.shotDistance) ?? 0;
  const exit = fin(d.speed) ?? 0;
  const h = fin(bat.contactHeightM);
  const len = fin(d.lengthM);
  const short = (len != null && len >= 8) || (h != null && h >= 0.95);
  const full = len != null && len < 4;
  const good = len != null && len >= 4 && len < 8;
  const low = h != null && h < 0.45;
  const high = h != null && h > 0.95;
  const back = /back/i.test(bat.foot || d.batterMove?.footwork || "");
  const front = /front/i.test(bat.foot || d.batterMove?.footwork || "");
  const behind = Math.abs(a) > 100;
  const off = a > 0;
  const leg = a < 0;

  // Defensive / leave-like soft contact
  if (carry < 12 && exit < 55 && launch < 18) return TYPE.defensive;

  // Behind square / fine / third region
  if (behind) {
    if (launch >= 18 && carry >= 20) return off ? TYPE.cut : TYPE.glance; // upper/late style behind square
    return off ? TYPE.cut : TYPE.glance;
  }

  // Short ball responses
  if (short && leg && a <= -35) {
    if (launch >= 20 && carry >= 25) return TYPE.pull; // hook/pull loft tendency captured as pull/lofted below
    return TYPE.pull;
  }
  if (short && off && a >= 45) {
    if (launch >= 18) return TYPE.lofted;
    return TYPE.cut;
  }

  // Sweep/glance family on leg side
  if (leg && a <= -70) {
    if (low || (full && !high)) return TYPE.glance; // sweep/fine glance bucket
    return TYPE.flick;
  }

  // Lofted shots (front-foot lofted drives / slog-ish loft)
  if (launch >= 24 && carry >= 28) {
    if (Math.abs(a) <= 20) return TYPE.lofted;
    if (off && a < 70) return TYPE.lofted;
    if (leg && a > -70) return TYPE.lofted;
  }

  // Straight / on / off drives
  if (Math.abs(a) <= 15) {
    if (launch >= 12 && carry >= 20) return TYPE.lofted;
    return TYPE.straight;
  }

  // Off-side front-foot drives/cuts
  if (off) {
    if (a >= 75) return TYPE.cut;
    if (a >= 18 && a < 75) {
      if (back && !high && carry < 35) return TYPE.cut; // back-foot punch/cut bucket
      return TYPE.cover; // cover/extra-cover/off-drive bucket
    }
  }

  // Leg-side flicks / on-drive
  if (leg) {
    if (Math.abs(a) <= 35 && (front || good || full)) return TYPE.flick; // on-drive/flick bucket
    if (a <= -35 && a > -75) return TYPE.flick;
  }

  // Fallback by region
  if (off) return a > 55 ? TYPE.cut : TYPE.cover;
  return Math.abs(a) < 35 ? TYPE.flick : TYPE.glance;
}

/** Count of each shot type, fixed order, empty types dropped. */
export function shotMix(deliveries = []) {
  const counts = new Map();
  deliveries.forEach((d) => {
    const t = classifyShot(d);
    if (t) counts.set(t.key, (counts.get(t.key) || 0) + 1);
  });
  const total = [...counts.values()].reduce((s, n) => s + n, 0);
  return { total, rows: SHOT_TYPES.filter((t) => counts.get(t.key)).map((t) => ({ ...t, count: counts.get(t.key) })) };
}

/* ───────────── bat speed ───────────── */

// Ball-bat collision: v_exit ≈ q·v_pitch + (1 + q)·v_bat, with a collision
// efficiency q of about 0.2 for a cricket bat near the sweet spot.
const Q_BAT = 0.2;
const ASSUMED_PACE = 100;   // km/h, used only when the delivery's pace was not seen

/** Bat speed for one ball: tracked swing first, else from exit speed and pace. */
export function batSpeed(d) {
  if (!isShot(d)) return null;
  const measured = fin(d.batterMove?.batKmh);
  const okKmh = (v) => v >= 20 && v <= 170;
  // The ball's exit speed is the first witness: tracking the bat in one video
  // image misses the part of the swing toward or away from the camera (most of
  // it, filmed from behind the bowler), so a tracked figure reads low. Tracked
  // speed is used only when there is no exit speed.
  // A ball caught only coming back off a net has lost its speed there.
  const exit = d.shotFrom === "net rebound" ? null : fin(d.speed);
  const pace = fin(d.pace?.kmh) && d.pace.trusted !== false ? d.pace.kmh : ASSUMED_PACE;
  const v = exit && exit >= 15 ? (exit - Q_BAT * pace) / (1 + Q_BAT) : null;
  if (okKmh(v)) return { kmh: Math.round(v), src: fin(d.pace?.kmh) ? "exit + pace" : "exit speed" };
  if (okKmh(measured)) return { kmh: Math.round(measured), src: "tracked" };
  return null;
}

/** Bat speed per shot ball, in log order, with max and average. */
export function batSpeedSeries(deliveries = [], labelOf) {
  const pts = [];
  deliveries.forEach((d, i) => {
    const s = batSpeed(d);
    if (s) pts.push({ id: d.id, label: labelOf?.get?.(d.id) || String(i + 1), ...s, runs: d.runs });
  });
  const ks = pts.map((p) => p.kmh);
  return {
    points: pts,
    max: ks.length ? Math.max(...ks) : null,
    avg: ks.length ? Math.round(ks.reduce((s, k) => s + k, 0) / ks.length) : null,
    tracked: pts.filter((p) => p.src === "tracked").length,
  };
}

/* ───────────── bat swing path ───────────── */

const BAT_LEN = 0.86;    // full-size bat, handle to toe (m)

/** Least-squares circle through points {h, y} (Kåsa fit); null when degenerate. */
function fitCircle(pts) {
  const n = pts.length;
  if (n < 4) return null;
  const mh = pts.reduce((s, p) => s + p.h, 0) / n, my = pts.reduce((s, p) => s + p.y, 0) / n;
  let suu = 0, svv = 0, suv = 0, suuu = 0, svvv = 0, suvv = 0, svuu = 0;
  pts.forEach((p) => {
    const u = p.h - mh, v = p.y - my;
    suu += u * u; svv += v * v; suv += u * v;
    suuu += u * u * u; svvv += v * v * v; suvv += u * v * v; svuu += v * u * u;
  });
  const det = suu * svv - suv * suv;
  if (Math.abs(det) < 1e-9) return null;
  const b1 = 0.5 * (suuu + suvv), b2 = 0.5 * (svvv + svuu);
  const uc = (b1 * svv - b2 * suv) / det, vc = (b2 * suu - b1 * suv) / det;
  return { h: uc + mh, y: vc + my, r: Math.sqrt(uc * uc + vc * vc + (suu + svv) / n) };
}

/**
 * Side-on swing geometry from the tracked bat positions (batterMove.swing).
 * The swing is drawn in its own vertical plane: horizontal axis = the main
 * direction the bat moved over the ground, oriented so the hit is forward.
 * The hands (pivot) are the centre of the bat's arc, so the angles hold even
 * when the camera's scale or tilt is not known exactly.
 * Angles: bat angle 0° = vertical (straight bat, toe down), 90° = horizontal.
 */
export function swingGeometry(d) {
  const sw = (d?.batterMove?.swing || []).filter((p) => [p.t, p.x, p.y, p.z].every(Number.isFinite));
  if (sw.length < 4) return null;
  const feet = d.batterMove.atContact || d.batterMove.start || { x: sw[0].x, z: sw[0].z };
  // Main horizontal direction (2D principal axis of the bat positions).
  const mx = sw.reduce((s, p) => s + p.x, 0) / sw.length, mz = sw.reduce((s, p) => s + p.z, 0) / sw.length;
  let sxx = 0, szz = 0, sxz = 0;
  sw.forEach((p) => { const dx = p.x - mx, dz = p.z - mz; sxx += dx * dx; szz += dz * dz; sxz += dx * dz; });
  const th = 0.5 * Math.atan2(2 * sxz, sxx - szz);
  let ux = Math.cos(th), uz = Math.sin(th);
  const ct = fin(d.batterMove?.contactT) ?? fin(d.contactT);
  const impact = ct != null ? sw.reduce((b, p) => (Math.abs(p.t - ct) < Math.abs(b.t - ct) ? p : b)) : sw[sw.length - 1];
  const before = sw.filter((p) => p.t <= impact.t);
  const top = before.reduce((b, p) => (p.y > b.y ? p : b), before[0] || sw[0]);
  if ((impact.x - top.x) * ux + (impact.z - top.z) * uz < 0) { ux = -ux; uz = -uz; }
  const H = (p) => (p.x - feet.x) * ux + (p.z - feet.z) * uz;
  const pts = sw.map((p) => ({ t: p.t, h: H(p), y: p.y }));
  const used = pts.filter((p) => p.t <= impact.t + 0.05);
  const span = Math.max(0.2, Math.hypot(Math.max(...used.map((p) => p.h)) - Math.min(...used.map((p) => p.h)),
    Math.max(...used.map((p) => p.y)) - Math.min(...used.map((p) => p.y))));
  // Hands: centre of the arc. A poor fit (nearly straight path, huge radius)
  // falls back to a point above the middle of the swing.
  let pivot = fitCircle(used);
  if (!pivot || pivot.r > span * 1.5 || pivot.r < span * 0.15) {
    const lowY = Math.min(...used.map((p) => p.y));
    pivot = { h: used.reduce((s, p) => s + p.h, 0) / used.length, y: lowY + span * 0.6, r: span * 0.6 };
  }
  const ti = { h: H(top), y: top.y, t: top.t }, im = { h: H(impact), y: impact.y, t: impact.t };
  // Bat angle from vertical (toe down) through the bat point, seen from the hands.
  const angle = (p) => Math.atan2(Math.abs(p.h - pivot.h), pivot.y - p.y) * DEG;
  return {
    points: pts,
    pivot: { h: pivot.h, y: pivot.y },
    batLen: BAT_LEN,
    top: ti,
    impact: im,
    // How far the bat rose above horizontal at the top of the backlift.
    backliftDeg: Math.round(Math.max(0, Math.min(90, angle(ti) - 90))),
    impactDeg: Math.round(Math.min(90, angle(im))),
    durationMs: impact.t > top.t ? Math.round((impact.t - top.t) * 1000) : null,
    batKmh: fin(d.batterMove?.batKmh),
    swingDir: d.batterMove?.swingDir || null,
    footwork: d.batterMove?.footwork || null,
    src: d.batterMove?.src || null,
    heights: d.batterMove?.heights || "camera",
    confidence: d.batterMove?.confidence || "Low",
  };
}

/* ───────────── beehive & pitch map ───────────── */

/** Where each ball reached the batter: connected (bat contact) or missed. */
export function beehive(deliveries = []) {
  const hit = new Map(contactPoints(deliveries).map((p) => [p.id ?? `i${p.index}`, p]));
  const out = [];
  beehivePoints(deliveries).forEach((p) => {
    const k = p.id ?? `i${p.index}`;
    if (!hit.has(k) && !isShot(p.d)) out.push({ ...p, connected: false });
  });
  hit.forEach((p) => out.push({ ...p, connected: isShot(p.d) || p.d?.contact === true }));
  return out.filter((p) => p.y >= 0 && p.y < 2.6 && Math.abs(p.xr) < 2);
}

export const PITCH_BANDS = [
  { label: "Yorker", from: 0, to: 1.5 },
  { label: "Full length", from: 1.5, to: 4 },
  { label: "Good length", from: 4, to: 8 },
  { label: "Short ball", from: 8, to: 13 },
  { label: "Bouncer", from: 13, to: 16 },
];

/** Outcome bucket shared by the pitch map and the wagon wheel. */
export function outcome(d) {
  if (d.runs === -1) return "wicket";
  const r = Math.max(0, fin(d.runs) ?? 0);
  return r >= 6 ? "six" : r === 4 ? "four" : r > 0 ? "runs" : "dot";
}

/** Bounce points (hand-relative line, length from the batter's stumps). */
export function pitchMap(deliveries = []) {
  return deliveries.map((d, i) => {
    const xr = fin(d.bounce?.xr), L = fin(d.lengthM) ?? fin(d.bounce?.z);
    if (xr == null || L == null || L < 0 || L > 20) return null;
    return { id: d.id ?? i, index: i, xr, lengthM: L, kind: outcome(d), d };
  }).filter(Boolean);
}

/* ───────────── wagon wheel & shot distance ───────────── */

/** Spokes for scoring shots: angle (hand-relative) and how far out to draw. */
export function wagonSpokes(deliveries = [], ropeM = 65) {
  return deliveries.filter((d) => isShot(d) && fin(d.runs) > 0).map((d, i) => {
    const boundary = d.runs >= 4;
    const carry = carryOf(d) ?? 0;
    const reach = boundary ? 1 : Math.max(0.18, Math.min(0.92, carry / ropeM));
    return { id: d.id ?? i, angleDeg: shotAngleOf(d), runs: d.runs, reach, carry: Math.round(carry), region: d.shot, d };
  });
}

/**
 * Shot flights for the 3D distance view: landing point on the ground
 * (x = off side +, z = straight down the ground), peak height and launch.
 */
export function shotFlights(deliveries = []) {
  return deliveries.filter((d) => isShot(d) && (carryOf(d) ?? 0) > 0).map((d, i) => {
    const a = shotAngleOf(d) / DEG;
    const carry = carryOf(d);
    const launch = fin(d.angles?.bat?.launchDeg);
    let peak = fin(d.angles?.bat?.maxHeightM);
    // No measured peak: a drag-free parabola from launch angle and carry.
    if (peak == null) peak = launch != null && launch > 0 ? (carry * Math.tan(launch / DEG)) / 4 : 0.4;
    return {
      id: d.id ?? i, x: Math.sin(a) * carry, z: Math.cos(a) * carry, carry,
      peak: Math.max(0.2, Math.min(60, peak)), launch, runs: d.runs, kind: outcome(d), d,
    };
  });
}

export function flightStats(flights = []) {
  if (!flights.length) return null;
  const longest = flights.reduce((b, f) => (f.carry > b.carry ? f : b));
  const highest = flights.reduce((b, f) => (f.peak > b.peak ? f : b));
  return { longest, highest, launch: longest.launch };
}
