// matchGraphs.js — data for the innings graphs seen in a televised match:
// Manhattan, worm, run rate, scoring split, shots, areas, bowling lengths, pace.
//
// Everything is counted from the logged balls. Nothing is filled in: a ball with
// no measured direction is left out of the scoring areas and counted as such.
// Pure: no DOM, no React.
import { PITCH_BANDS, classifyShot, isShot, pitchMap, shotAngleOf } from "./battingCharts.js";
import { WAGON_ZONES, fielderForAngle, oversWithBalls } from "./match.js";
import { shotHeight } from "./shotHeight.js";

const fin = Number.isFinite;
const runsOf = (d) => Math.max(0, fin(d?.runs) ? d.runs : 0);
const isWicket = (d) => d?.runs === -1 || Boolean(d?.wicket);
const isLegal = (d) => d?.legalBall !== false;
/** Runs off the bat: extras are not the batter's. */
const batRuns = (d) => (fin(d?.batterRuns) ? Math.max(0, d.batterRuns) : d?.extraType ? 0 : runsOf(d));
const pct = (n, of) => (of ? Math.round((n / of) * 100) : 0);
const round1 = (v) => Math.round(v * 10) / 10;

/** Ball by ball: running total, wickets down and overs bowled after each one. */
export function innings(deliveries = []) {
  const out = [];
  let total = 0, wickets = 0, legal = 0;
  oversWithBalls(deliveries).forEach((o) => o.balls.forEach(({ d, label }) => {
    total += runsOf(d);
    if (isWicket(d)) wickets++;
    if (isLegal(d)) legal++;
    out.push({ label, over: o.over, overs: legal / 6, legal, runs: runsOf(d), wicket: isWicket(d), total, wickets, d });
  }));
  return out;
}

/** Runs in each over, boundary runs apart from the rest, with wickets. */
export function manhattan(deliveries = []) {
  return oversWithBalls(deliveries).map((o) => {
    const boundary = o.balls.reduce((a, b) => a + (batRuns(b.d) >= 4 ? runsOf(b.d) : 0), 0);
    return {
      over: o.over, runs: o.runs, wickets: o.balls.filter((b) => isWicket(b.d)).length, boundary, other: o.runs - boundary,
      balls: o.balls.map((b) => b.chip), complete: o.balls.filter((b) => isLegal(b.d)).length === 6,
    };
  });
}

/**
 * Run rate after every ball: the whole innings, the last two overs, and the rate
 * still needed when a target is set. The first over is left out: one ball in,
 * a rate says nothing.
 */
export function rateSeries(deliveries = [], { target = null, totalOvers = 20 } = {}) {
  const rows = innings(deliveries);
  return rows.filter((r) => r.legal >= 6 && isLegal(r.d)).map((r) => {
    const from = rows.filter((x) => x.legal <= r.legal - 12).at(-1);
    const span = r.legal - (from?.legal || 0);
    const ballsLeft = totalOvers * 6 - r.legal;
    const need = target != null ? target - r.total : null;
    return {
      label: r.label, overs: r.overs, innings: round1(r.total / r.overs), recent: round1(((r.total - (from?.total || 0)) / span) * 6),
      required: need == null || ballsLeft <= 0 ? null : need <= 0 ? 0 : round1((need / ballsLeft) * 6),
    };
  });
}

/** The figures a scoreboard shows beside the graphs. */
export function inningsSummary(deliveries = [], { target = null, totalOvers = 20 } = {}) {
  const rows = innings(deliveries), last = rows.at(-1);
  if (!last) return null;
  const legal = last.legal, faced = rows.filter((r) => isLegal(r.d));
  const rate = legal ? (last.total / legal) * 6 : 0;
  const fours = rows.filter((r) => batRuns(r.d) === 4).length, sixes = rows.filter((r) => batRuns(r.d) >= 6).length;
  const left = Math.max(0, totalOvers * 6 - legal);
  const last5 = rows.filter((r) => r.legal > legal - 30 || (legal < 30));
  const need = target != null ? Math.max(0, target - last.total) : null;
  return {
    runs: last.total, wickets: last.wickets, legal, rate: round1(rate),
    dotPct: pct(faced.filter((r) => r.runs === 0 && !r.wicket).length, legal),
    boundaryPct: pct(fours * 4 + sixes * 6, last.total), fours, sixes,
    ballsPerBoundary: fours + sixes ? round1(legal / (fours + sixes)) : null,
    recent: { balls: last5.filter((r) => isLegal(r.d)).length, runs: last5.reduce((a, r) => a + r.runs, 0), wickets: last5.filter((r) => r.wicket).length },
    // The same rate to the end of the innings: arithmetic, not a forecast.
    atThisRate: legal >= 6 ? Math.round(last.total + (rate * left) / 6) : null,
    need, ballsLeft: left, required: need == null || !left ? null : round1((need / left) * 6),
  };
}

const SPLIT = [["dot", "Dot balls", 0], ["one", "Singles", 1], ["two", "Twos", 2], ["three", "Threes", 3], ["four", "Fours", 4], ["six", "Sixes", 6]];
/** How the balls were scored off, and how many runs came each way. */
export function scoringSplit(deliveries = []) {
  const legal = deliveries.filter((d) => isLegal(d) && !isWicket(d) && !d.extraType && fin(d.runs));
  const rows = SPLIT.map(([key, label, r]) => {
    const balls = legal.filter((d) => (r === 6 ? d.runs >= 6 : r === 4 ? d.runs === 4 || d.runs === 5 : d.runs === r));
    return { key, label, balls: balls.length, runs: balls.reduce((a, d) => a + runsOf(d), 0) };
  });
  rows.push({ key: "extra", label: "Extras", balls: deliveries.filter((d) => d.extraType).length, runs: deliveries.filter((d) => d.extraType).reduce((a, d) => a + runsOf(d), 0) });
  rows.push({ key: "wicket", label: "Wickets", balls: deliveries.filter(isWicket).length, runs: 0 });
  const total = rows.reduce((a, r) => a + r.balls, 0);
  return { total, rows: rows.map((r) => ({ ...r, share: pct(r.balls, total) })) };
}

/** Balls, runs and strike rate of each named shot, most runs first. */
export function shotTable(deliveries = []) {
  const map = new Map();
  deliveries.forEach((d) => {
    const t = classifyShot(d);
    if (!t) return;
    const row = map.get(t.shot) || { shot: t.shot, type: t.label, balls: 0, runs: 0, boundaries: 0, outs: 0 };
    row.balls++; row.runs += batRuns(d);
    if (batRuns(d) >= 4) row.boundaries++;
    if (isWicket(d)) row.outs++;
    map.set(t.shot, row);
  });
  return [...map.values()].map((r) => ({ ...r, strikeRate: Math.round((r.runs / r.balls) * 100) })).sort((a, b) => b.runs - a.runs || b.balls - a.balls);
}

/** Runs into each part of the ground, with the off / leg share. */
export function scoringAreas(deliveries = []) {
  const hits = deliveries.filter((d) => isShot(d));
  const total = hits.reduce((a, d) => a + batRuns(d), 0);
  const areas = WAGON_ZONES.map((z) => {
    const inside = hits.filter((d) => fielderForAngle(shotAngleOf(d)) === z.key);
    const runs = inside.reduce((a, d) => a + batRuns(d), 0);
    return { ...z, balls: inside.length, runs, share: pct(runs, total) };
  });
  const side = (ok) => hits.filter((d) => ok(shotAngleOf(d))).reduce((a, d) => a + batRuns(d), 0);
  return { areas, total, hits: hits.length, offPct: pct(side((a) => a >= 0), total), legPct: total ? 100 - pct(side((a) => a >= 0), total) : 0,
    unplaced: deliveries.filter((d) => d.contact === true && !isShot(d)).length };
}

export const LINE_BANDS = [
  { label: "Leg side", lo: -9, hi: -0.115 }, { label: "Stumps", lo: -0.115, hi: 0.115 },
  { label: "Off side", lo: 0.115, hi: 0.5 }, { label: "Wide of off", lo: 0.5, hi: 9 },
];
/** Where the balls pitched (length × line) and what each spot cost. */
export function lengthLine(deliveries = []) {
  const pts = pitchMap(deliveries);
  const rows = PITCH_BANDS.map((b) => ({ label: b.label, from: b.from, to: b.to, cells: LINE_BANDS.map((l) => {
    const inside = pts.filter((p) => p.lengthM >= b.from && p.lengthM < b.to && p.xr >= l.lo && p.xr < l.hi);
    const runs = inside.reduce((a, p) => a + runsOf(p.d), 0);
    return { line: l.label, balls: inside.length, runs, wickets: inside.filter((p) => isWicket(p.d)).length, economy: inside.length ? round1((runs / inside.length) * 6) : null };
  }) }));
  return { rows, total: pts.length, max: Math.max(0, ...rows.flatMap((r) => r.cells.map((c) => c.balls))) };
}

/** Pace of each measured delivery, in order, with the average and the quickest. */
export function paceSeries(deliveries = [], labelOf) {
  const points = [];
  deliveries.forEach((d, i) => {
    if (d.side === "batting" || d.pace?.trusted === false) return;
    const kmh = fin(d.pace?.kmh) ? d.pace.kmh : fin(d.speed) ? d.speed : null;
    if (kmh != null && kmh > 0) points.push({ id: d.id ?? i, label: labelOf?.get?.(d.id) || String(i + 1), kmh: Math.round(kmh), wicket: isWicket(d), length: d.lengthZone || null });
  });
  const all = points.map((p) => p.kmh);
  return { points, avg: all.length ? Math.round(all.reduce((a, b) => a + b, 0) / all.length) : null, max: all.length ? Math.max(...all) : null, min: all.length ? Math.min(...all) : null };
}

/** Along the ground or in the air: balls, runs and how often each was out. */
export function groundOrAir(deliveries = [], { ropeM = 65 } = {}) {
  const rows = [["grounded", "Along the ground"], ["mixed", "In the air, then ground"], ["aerial", "In the air"]].map(([key, label]) => ({ key, label, balls: 0, runs: 0, outs: 0 }));
  let unclear = 0;
  deliveries.forEach((d) => {
    if (!isShot(d)) return;
    const row = rows.find((r) => r.key === shotHeight(d, { ropeM })?.kind);
    if (!row) { unclear++; return; }
    row.balls++; row.runs += batRuns(d);
    if (isWicket(d)) row.outs++;
  });
  return { rows: rows.map((r) => ({ ...r, strikeRate: r.balls ? Math.round((r.runs / r.balls) * 100) : null })), total: rows.reduce((a, r) => a + r.balls, 0), unclear };
}

/** Every figure that can be averaged over the innings, with how many balls it was read on. */
export function matchFigures(deliveries = [], labelOf) {
  const rows = [
    ["Ball speed", " km/h", 0, (d) => d.pace?.kmh ?? (d.side !== "batting" ? d.speed : null)],
    ["Bat speed", " km/h", 0, (d) => (Number.isFinite(d.batSpeed?.kmh) ? d.batSpeed.kmh : null)],
    ["Speed off the bat", " km/h", 0, (d) => (d.contact ? d.exitSpeed : null)],
    ["Launch angle", "°", 0, (d) => (d.contact ? d.angles?.bat?.launchDeg : null)],
    ["Contact height", " m", 2, (d) => (d.contact ? d.angles?.bat?.contactHeightM : null)],
    ["Carry", " m", 0, (d) => (d.contact ? d.carry : null)],
    ["Length from the stumps", " m", 1, (d) => d.lengthM],
    ["Swing in the air", " cm", 0, (d) => (d.swingKind || d.moveCm > 0 ? d.moveCm : null)],
  ];
  return rows.map(([label, unit, dp, read]) => {
    const got = deliveries.map((d, i) => ({ v: read(d), ball: labelOf?.get?.(d.id) ?? String(i + 1) })).filter((q) => Number.isFinite(q.v));
    if (!got.length) return { label, balls: 0 };
    const by = [...got].sort((a, b) => a.v - b.v), show = (v) => `${v.toFixed(dp)}${unit}`;
    return { label, balls: got.length, avg: show(got.reduce((s, q) => s + q.v, 0) / got.length), low: show(by[0].v), high: show(by.at(-1).v), highBall: by.at(-1).ball };
  });
}

/** What the umpire card would raise, counted over the innings; suggestions, not decisions. */
export function appealCounts(deliveries = [], judge) {
  const out = new Map();
  for (const d of deliveries) for (const c of judge(d)?.calls || []) {
    if (c.tone !== "bad" && c.tone !== "warn" && c.verdict !== "Full toss") continue;
    const e = out.get(c.label) || { label: c.label, clear: 0, close: 0 };
    e[c.tone === "warn" ? "close" : "clear"] += 1; out.set(c.label, e);
  }
  return [...out.values()];
}
