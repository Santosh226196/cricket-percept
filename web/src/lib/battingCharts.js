// battingCharts.js — data for the batting dashboard charts, from logged balls.
//
// Every number here comes from the analysed deliveries (shot angle, carry,
// launch, bounce, crease crossing, the batter's tracked swing). Where a value
// is estimated rather than measured, the result says so (`src`), and the chart
// labels it. Pure: no DOM, no React.
import { beehivePoints, contactPoints } from "./hawkeye.js";
import { batRunsOf } from "./match.js";
import { shotByLabel } from "./shotCatalog.js";
import { measuredShotType } from "./shotFusion.js";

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

/** Fixed order and colour (categorical slots, light surface) — never re-ranked. */
export const SHOT_TYPES = [
  { key: "cover", label: "Cover drive", color: "#257de0" },
  { key: "straight", label: "Straight drive", color: "#f47230" },
  { key: "pull", label: "Pull shot", color: "#00b894" },
  { key: "cut", label: "Cut shot", color: "#f2a600" },
  { key: "lofted", label: "Lofted shot", color: "#ee7fac" },
  { key: "flick", label: "Flick", color: "#008a17" },
  { key: "defensive", label: "Defensive", color: "#6a4ce2" },
  { key: "glance", label: "Glance / sweep", color: "#ec4647" },
  { key: "other", label: "Edge / scoop", color: "#9aa198" },
];
const TYPE = Object.fromEntries(SHOT_TYPES.map((t) => [t.key, t]));

/* Which chart slice each shot on the full list belongs to. */
const GROUP = {
  straight_drive: "straight", on_drive: "straight", back_foot_drive: "straight",
  off_drive: "cover", cover_drive: "cover", square_drive: "cover", back_foot_punch: "cover", inside_out_shot: "cover", drive_on_the_up: "cover", check_drive: "straight", back_foot_loft: "lofted",
  flick_shot: "flick", clip_shot: "flick", helicopter_shot: "flick", hip_tuck: "flick", leg_glance: "glance", pick_up_shot: "lofted", lofted_flick: "lofted",
  scoop_shot: "other", ramp_shot: "other", switch_hit: "other", outside_edge: "other", thick_outside_edge: "other", inside_edge: "other",
  leading_edge: "other", top_edge: "other", paddle_scoop: "other", reverse_scoop: "other",
};
const FAMILY_GROUP = { Cut: "cut", "Pull / hook": "pull", Sweep: "glance", Lofted: "lofted", Defence: "defensive" };

export function shotName(d) {
  const t = classifyShot(d);
  return t?.shot || (d?.contact ? (d?.shot || "Shot") : "No shot");
}

/**
 * Shot type for the charts: the slice (`key`, `label`, `color`) plus the exact
 * shot (`id`, `shot`) named by the same scorer as the result card, so the two
 * can never disagree. A shot the operator confirmed is used as it is.
 */
export function classifyShot(d) {
  if (!isShot(d)) return null;
  const said = shotByLabel(d.shotConfirmed);
  if (said?.id === "leave" || said?.id === "pad_play") return null;    // no stroke to chart
  const found = said || measuredShotType({
    ...d,
    contact: true,
    angleDeg: shotAngleOf(d),
    carry: carryOf(d) ?? fin(d.shotDistance),
    directionQuality: d.directionQuality?.ok === false ? { ok: false, approx: true } : d.directionQuality,
  });
  if (!found) return null;
  const type = TYPE[GROUP[found.id] || FAMILY_GROUP[found.family] || "other"];
  return { ...type, id: found.id, shot: found.label };
}

/**
 * Name (or re-name) the shot on an analysed ball. Call it last: footwork, a net
 * rebound or a withdrawn speed all change which shot the evidence supports.
 */
export function nameShot(ball) {
  if (!ball?.contact || ball.side === "bowling" || !Number.isFinite(ball.angleDeg)) return ball;
  const t = classifyShot(ball);
  return { ...ball, shot: shotByLabel(ball.shotConfirmed)?.label || t?.shot || ball.shotRegion || ball.shot, shotType: t?.key || null, shotId: t?.id || null };
}

/** Count of each shot type, fixed order, empty types dropped. */
export function shotMix(deliveries = []) {
  const counts = new Map();
  const names = new Map();                 // exact shots inside each slice
  deliveries.forEach((d) => {
    const t = classifyShot(d);
    if (!t) return;
    counts.set(t.key, (counts.get(t.key) || 0) + 1);
    const m = names.get(t.key) || new Map();
    m.set(t.shot, (m.get(t.shot) || 0) + 1);
    names.set(t.key, m);
  });
  const total = [...counts.values()].reduce((s, n) => s + n, 0);
  return { total, rows: SHOT_TYPES.filter((t) => counts.get(t.key)).map((t) => ({
    ...t, count: counts.get(t.key),
    shots: [...names.get(t.key)].map(([label, count]) => ({ label, count })).sort((a, b) => b.count - a.count),
  })) };
}

/* ───────────── bat speed ───────────── */

// Ball-bat collision: v_exit ≈ q·v_pitch + (1 + q)·v_bat, with a collision
// efficiency q of about 0.2 for a cricket bat near the sweet spot.
const Q_BAT = 0.2;
const ASSUMED_PACE = 100;   // km/h, used only when the delivery's pace was not seen

/** Bat speed for one ball: tracked swing first, else from exit speed and pace. */
export function batSpeed(d) {
  if (!isShot(d)) return null;
  // The swing worked out in space, as in the ball report, before the picture-only figure.
  if (fin(d.batSpeed?.kmh) != null) return { kmh: Math.round(d.batSpeed.kmh), src: "tracked" };
  const measured = fin(d.batterMove?.batKmh);
  const okKmh = (v) => v >= 20 && v <= 170;
  // The ball's exit speed is the first witness: tracking the bat in one video
  // image misses the part of the swing toward or away from the camera (most of
  // it, filmed from behind the bowler), so a tracked figure reads low. The exit
  // speed gives the least the bat can have been doing: a slower tracked figure is
  // wrong, a faster one is a ball that was not middled.
  // A ball caught only coming back off a net has lost its speed there.
  // `speed` is the shot's only on a shot-only ball; with the delivery seen it is the bowler's.
  if (d.wire) return null;                                   // typed in, nothing measured
  const bowled = d.side === "both" || d.side === "bowling";
  const exit = d.shotFrom === "net rebound" ? null : fin(d.exitSpeed) ?? (bowled ? null : fin(d.speed));
  const seen = fin(d.pace?.kmh) ?? (bowled ? fin(d.speed) : null);
  const pace = seen != null && d.pace?.trusted !== false ? seen : ASSUMED_PACE;
  const v = exit && exit >= 15 ? (exit - Q_BAT * pace) / (1 + Q_BAT) : null;
  if (okKmh(v) && !(okKmh(measured) && measured >= v)) return { kmh: Math.round(v), src: seen != null ? "exit + pace" : "exit speed" };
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
    // A downswing takes about a fifth of a second. Far less means the top of the
    // backlift was not seen, so there is no duration to report.
    durationMs: impact.t - top.t >= 0.08 ? Math.round((impact.t - top.t) * 1000) : null,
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
  const r = batRunsOf(d);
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
export function wagonSpokes(deliveries = [], ropeM = 65, { scoringOnly = true } = {}) {
  return deliveries.filter((d) => isShot(d) && (scoringOnly ? fin(d.runs) > 0 : fin(shotAngleOf(d)) != null)).map((d, i) => {
    const runs = batRunsOf(d), boundary = runs >= 4;
    const carry = carryOf(d) ?? 0;
    const reach = boundary ? 1 : Math.max(0.18, Math.min(0.92, carry / ropeM));
    return { id: d.id ?? i, angleDeg: shotAngleOf(d), runs, reach, carry: Math.round(carry), region: d.shot, d };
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

/** Metres shown around the bat: the whole ground for long hits, closer in when every hit stayed short. */
export function flightViewM(flights = [], ropeM = 65) {
  const far = Math.max(0, ...flights.map((f) => f.carry));
  const need = Math.max(25, Math.ceil((far * 1.3) / 5) * 5);
  return need >= ropeM * 0.8 ? ropeM : need;
}

export function flightStats(flights = []) {
  if (!flights.length) return null;
  const longest = flights.reduce((b, f) => (f.carry > b.carry ? f : b));
  const highest = flights.reduce((b, f) => (f.peak > b.peak ? f : b));
  return { longest, highest, launch: longest.launch };
}
