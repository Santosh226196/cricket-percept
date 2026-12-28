/**
 * One shot answer from two independent readings of the same ball:
 *
 *  1. the video model (EfficientNet + BiGRU) — scores 10 shot types from the
 *     frames. On front-camera footage it is unverified: it read every one of
 *     the IMG_3205–3209 net clips (all windows) as "Sweep" at 88–100 %, so its
 *     confidence alone is not evidence;
 *  2. the measured ball and batter — direction the ball went (angle), launch,
 *     carry, contact height, front/back foot.
 *
 * Each shot type has a direction it can physically go; a measured direction
 * that a shot cannot produce rules it out, however sure the model is. The
 * result says which readings were used and whether they agreed. Nothing is
 * invented: with no model and no measured direction there is no answer.
 */

import { rankShots, shotByLabel, shotFamilies } from "./shotCatalog.js";

const fin = (v) => typeof v === "number" && Number.isFinite(v);

/* Direction priors, degrees: 0 = straight back past the bowler, + = off side.
   centre / spread describe where the shot normally goes; `needs` are soft
   physical conditions (launch, contact height, foot) when they are measured. */
export const SHOT_PRIORS = {
  "Cover drive":    { centre: 42, spread: 20 },
  "Straight drive": { centre: 0, spread: 13 },
  "Flick":          { centre: -38, spread: 22 },
  "Pull shot":      { centre: -78, spread: 26, foot: "back", contact: "high" },
  "Hook":           { centre: -105, spread: 28, foot: "back", contact: "high" },
  "Square cut":     { centre: 86, spread: 20, foot: "back" },
  "Late cut":       { centre: 122, spread: 20 },
  "Sweep":          { centre: -100, spread: 32, contact: "low" },
  "Lofted shot":    { centre: 0, spread: 60, launch: "high" },
  "Defensive shot": { centre: 0, spread: 45, soft: true },
};
export const SHOT_LABELS = Object.keys(SHOT_PRIORS);

const FLOOR = 0.02;   // never fully zero: measurements have error too

const wrap = (a) => {
  let x = a % 360;
  if (x > 180) x -= 360;
  if (x < -180) x += 360;
  return x;
};

/** What was measured for this ball (only finite / known values). */
export function measuredEvidence(ball = {}) {
  const bat = ball.angles?.bat || {};
  // A saved ball keeps the short form of its shot (match.js runInput). Read either, so
  // the ball has the same name in the list, the report and the graphs.
  const flight = ball.shotResult || ball.runInput || {};
  const err = flight.errors || {};
  // A held ball contradicted itself: its numbers cannot name a shot.
  const angle = ball.contact === false || ball.untrusted ? null : (fin(ball.angleDeg) ? ball.angleDeg : null);
  // `ok:false` with `approx:true` means the lateral direction was clear but the
  // depth cue was weak. Keep it as *approximate* evidence, never as a firm one.
  const dirOk = angle != null && (ball.directionQuality?.ok !== false || ball.directionQuality?.approx === true);
  const angleApprox = Boolean(dirOk && ball.directionQuality?.ok === false && ball.directionQuality?.approx === true);
  // The tracked batter box, when stable, sees the feet; the other reading is
  // only where the ball was met, so it is the fallback.
  const move = ball.batterMove || {};
  const footText = String((move.footworkReliable ? move.footwork : null) || bat.foot || move.footwork || "");
  // A ball first seen coming back off a net says which side it was hit to, and
  // nothing about the height or pace it left the bat with.
  const rebound = ball.shotFrom === "net rebound";
  const swing = move.confidence && move.confidence !== "Low" ? String(move.swingDir || "") : "";
  // `speed` is the exit speed on a batting ball but the pace on the others.
  const exit = fin(ball.exitSpeed) ? ball.exitSpeed
    : ball.side !== "bowling" && ball.side !== "both" && fin(ball.speed) ? ball.speed
      : fin(flight.exitKmh) ? flight.exitKmh : null;
  return {
    angle: dirOk ? wrap(angle) : null,
    angleApprox,
    // No single flight explained a weak track: its error is unknown, so assume a wide one.
    angleSd: fin(err.angleDeg) ? err.angleDeg : angleApprox ? 12 : null,
    launchSd: fin(err.launchDeg) ? err.launchDeg : angleApprox ? 10 : null,
    launch: rebound ? null : fin(bat.launchDeg) ? bat.launchDeg : fin(ball.launchDeg) ? ball.launchDeg : null,
    // Read after the ball hit the ground: its pace off the bat was higher, how much is unknown.
    carry: !rebound && !flight.grounded && fin(ball.carry) && ball.carry > 0 ? ball.carry : null,
    exit: !rebound && !flight.grounded && exit > 0 ? exit : null,
    batSlope: !rebound && fin(ball.batSlopeDeg) ? ball.batSlopeDeg : null,
    batDeg: !rebound && fin(ball.batContactDeg) ? ball.batContactDeg : null,
    contactH: !rebound && fin(bat.contactHeightM) ? bat.contactHeightM : null,
    foot: /back/i.test(footText) ? "back" : /front|down the track/i.test(footText) ? "front" : null,
    lengthM: fin(ball.lengthM) ? ball.lengthM : null,
    pace: fin(ball.pace?.kmh) ? ball.pace.kmh : null,
    // A bat that met the ball lying flat did not come down straight, wherever it finished.
    swing: /straight/i.test(swing) ? (fin(ball.batContactDeg) && ball.batContactDeg >= 60 ? null : "straight") : /off side/i.test(swing) ? "off" : /leg side/i.test(swing) ? "leg" : null,
    contact: ball.contact === true,
  };
}

/** The measurements behind a shot name, in words. */
function evidenceText(ev) {
  const a = Math.round(Math.abs(ev.angle));
  const bits = [a < 3 ? "straight" : `${ev.angleApprox ? "about " : ""}${a}° ${ev.angle > 0 ? "off" : "leg"} side`];
  if (ev.launch != null) bits.push(ev.launch < 5 ? "along the ground" : `${Math.round(ev.launch)}° launch`);
  if (ev.contactH != null) bits.push(`met at ${ev.contactH.toFixed(1)} m`);
  if (ev.batDeg != null) bits.push(ev.batDeg >= 65 ? "horizontal bat" : ev.batDeg <= 45 ? "upright bat" : "bat at an angle");
  else if (ev.batSlope != null) bits.push(ev.batSlope < 32 ? "horizontal bat" : ev.batSlope > 36 ? "upright bat" : "bat at an angle");
  if (ev.exit != null) bits.push(`${Math.round(ev.exit)} km/h off the bat`);
  if (ev.foot) bits.push(`${ev.foot} foot`);
  if (ev.lengthM != null) bits.push(`pitched ${ev.lengthM.toFixed(1)} m out`);
  return bits.join(", ");
}

/**
 * Name the shot from the full list (shotCatalog.js) using measurements only,
 * or null when the direction is unknown or nothing on the list fits.
 * `confidence` is how clearly the measurements separate this shot from the
 * others. It is not an accuracy figure: no labelled footage backs one.
 * @param opts.within  keep to shots of one video-model class
 */
export function measuredShotType(ball = {}, { within = null } = {}) {
  const ev = measuredEvidence(ball);
  if (ev.angle == null || ball.contact === false) return null;
  const res = rankShots(ev);
  if (!res) return null;
  const rows = within ? res.ranked.filter((r) => r.shot.model === within) : res.ranked;
  const top = rows[0];
  if (!top || top.fit < 0.01) return null;
  const pct = (p) => Math.round(p * 1000) / 10;
  const next = rows[1];
  return {
    id: top.shot.id, label: top.shot.label, family: top.shot.family, model: top.shot.model,
    confidence: pct(top.p),
    familyShare: pct(res.families[top.shot.family] ?? top.p),
    close: Boolean(next && next.p > top.p * 0.7),
    alternatives: rows.slice(1, 4).filter((r) => r.p >= 0.05).map((r) => ({ id: r.shot.id, label: r.shot.label, p: pct(r.p) })),
    note: evidenceText(ev),
    used: res.used,
    missing: res.missing,
    basis: "measured ball flight (heuristic)",
  };
}

/**
 * Every shot in the catalogue with its share for this ball, grouped by family.
 * `state`: "top", "possible" (5 % or more), "unlikely", "blocked" (its evidence
 * was not measured or not there) or "manual" (named by you only).
 */
export function shotBoard(ball = null) {
  const hit = ball && ball.contact !== false && !ball.missed && !ball.players?.missed;
  const res = hit ? rankShots(measuredEvidence(ball)) : null;
  const topId = shotByLabel(ball?.shotConfirmed)?.id || (res && res.ranked[0].fit >= 0.01 ? res.ranked[0].shot.id : null);
  const share = new Map((res?.ranked || []).map((r) => [r.shot.id, r.p]));
  const needs = new Map((res?.blocked || []).map((r) => [r.shot.id, r.needs]));
  const rows = (shots) => shots.map((s) => {
    const p = Math.round((share.get(s.id) || 0) * 1000) / 10;
    const state = s.id === topId ? "top" : s.manual ? "manual" : !res ? "idle" : needs.has(s.id) ? "blocked" : p >= 5 ? "possible" : "unlikely";
    return { id: s.id, label: s.label, p, state, needs: needs.get(s.id) || [] };
  });
  return { measured: Boolean(res), topId, families: shotFamilies().map((g) => ({ family: g.family, shots: rows(g.shots) })) };
}

/** Likelihood of the measurements under one shot type, with the reasons. */
function likelihood(label, ev) {
  const p = SHOT_PRIORS[label];
  let l = 1;
  const why = [];
  if (ev.angle != null) {
    const d = wrap(ev.angle - p.centre);
    const g = Math.exp(-0.5 * (d / p.spread) ** 2);
    l *= FLOOR + (1 - FLOOR) * g;
    if (g < 0.05) why.push(`ball went ${Math.round(Math.abs(ev.angle))}° ${ev.angle >= 0 ? "off" : "leg"} side`);
  }
  if (p.launch === "high") {
    // "Lofted" is a claim about height: without a measured launch it stays a
    // weak option rather than tying with the ground stroke in that direction.
    if (ev.launch == null) l *= 0.4;
    else {
      const ok = ev.launch >= 18;
      l *= ok ? 1 : 0.15;
      if (!ok) why.push(`launch only ${Math.round(ev.launch)}°`);
    }
  } else if (label !== "Lofted shot" && ev.launch != null && ev.launch >= 30) {
    l *= 0.6;   // most ground strokes are not hit steeply up
  }
  if (p.contact === "high" && ev.contactH != null) {
    l *= ev.contactH >= 0.9 ? 1 : ev.contactH >= 0.7 ? 0.5 : 0.15;
    if (ev.contactH < 0.7) why.push(`contact low (${ev.contactH.toFixed(2)} m)`);
  }
  if (p.contact === "low" && ev.contactH != null) {
    l *= ev.contactH <= 0.5 ? 1 : ev.contactH <= 0.7 ? 0.4 : 0.08;
    if (ev.contactH > 0.7) why.push(`contact at ${ev.contactH.toFixed(2)} m, too high for a sweep`);
  }
  if (p.foot && ev.foot) {
    l *= ev.foot === p.foot ? 1 : 0.35;
  }
  if (p.soft) {
    const soft = (ev.carry == null || ev.carry < 15) && (ev.exit == null || ev.exit < 60);
    const measuredHard = (ev.carry != null && ev.carry >= 25) || (ev.exit != null && ev.exit >= 75);
    l *= measuredHard ? 0.05 : soft && (ev.carry != null || ev.exit != null) ? 1.5 : 1;
    if (measuredHard) why.push("hit too hard for a defensive shot");
  } else if (ev.carry != null && ev.carry < 8 && ev.exit != null && ev.exit < 40) {
    l *= 0.5;   // a dead-bat dab is rarely an attacking stroke
  }
  return { l, why };
}

/** Normalise model output: {label: percent} for our 10 labels, or null. */
function modelProbs(pred) {
  const src = pred?.probabilities;
  if (!src || typeof src !== "object") return null;
  const out = {};
  let sum = 0;
  for (const k of SHOT_LABELS) {
    const v = Number(src[k]);
    out[k] = fin(v) && v > 0 ? v : 0;
    sum += out[k];
  }
  if (sum <= 0) return null;
  for (const k of SHOT_LABELS) out[k] /= sum;
  return out;
}

/**
 * @param {object} ball   the logged / current ball (measurements)
 * @param {object} pred   /predict-shot result (optional)
 * @param {object} opts   { modelTrusted }: true when the user's own trained head is active
 * @returns {null | {label, confidence, source, agreement, model, measured, ruledOut, ranked, note}}
 */
export function fuseShot(ball = {}, pred = null, { modelTrusted = false } = {}) {
  // The ball went past the bat: there is no stroke to name, whatever the model says.
  if (ball?.missed === true && !ball.contact) return null;
  const ev = measuredEvidence(ball);
  const probs = modelProbs(pred);
  const hasMeasure = ev.angle != null;
  if (!probs && !hasMeasure) return null;

  // An unverified model gets a softened vote (probabilities^0.5 flattens a
  // 99 % that it gives to every clip); the user's own trained head counts fully.
  const w = modelTrusted ? 1 : 0.5;
  const rows = SHOT_LABELS.map((label) => {
    const m = probs ? Math.max(1e-4, probs[label]) ** w : 1;
    // An approximate direction is still a direction: the lateral cue was clear.
    // It is marked as approximate in the answer rather than silently discarded,
    // so an unverified model cannot win by default when the ball disagrees.
    const { l, why } = hasMeasure || ev.launch != null || ev.contactH != null ? likelihood(label, ev) : { l: 1, why: [] };
    return { label, model: probs ? probs[label] : null, fit: l, score: m * l, why };
  });
  const total = rows.reduce((s, r) => s + r.score, 0) || 1;
  rows.forEach((r) => { r.p = r.score / total; });
  rows.sort((a, b) => b.p - a.p);
  const top = rows[0];

  const modelTop = probs ? SHOT_LABELS.reduce((a, b) => (probs[b] > probs[a] ? b : a)) : null;
  const modelTopRow = modelTop ? rows.find((r) => r.label === modelTop) : null;
  const ruledOut = modelTopRow && hasMeasure && modelTopRow.fit < 0.1 ? { label: modelTop, why: modelTopRow.why } : null;

  let agreement;
  if (!probs) agreement = "measured-only";
  else if (!hasMeasure) agreement = "model-only";
  else agreement = modelTop === top.label ? "agree" : "disagree";

  const source = !probs ? "Measured ball" : !hasMeasure ? "Video model" : "Video model + measured ball";
  // Model-only answers on an unverified model are capped: they are a guess.
  const conf = agreement === "model-only" && !modelTrusted ? Math.min(top.p, 0.5) : top.p;
  let note = null;
  if (ruledOut) note = `The video model said ${ruledOut.label} (${Math.round((probs[ruledOut.label] || 0) * 100)}%), but ${ruledOut.why.join(", ") || "the measured ball rules it out"}.`;
  else if (agreement === "model-only" && !modelTrusted) note = "No measured shot direction to check the video model against; it is not yet verified on front-camera clips. Treat this as a guess, or train it with your own clips.";
  else if (agreement === "disagree") note = `Video model leaned ${modelTop}; the measured direction fits ${top.label} better.`;
  if (ev.angleApprox) note = `${note ? `${note} ` : ""}The ball direction is approximate (weak depth cue), so it only narrows the answer.`;

  // Finer name. A head trained on the user's own clips picks the class and the
  // measurements choose the shot inside it; an unverified model gets no say.
  let detailed = measuredShotType(ball);
  if (detailed && modelTrusted && probs && detailed.model && detailed.model !== top.label) {
    detailed = measuredShotType(ball, { within: top.label });
  }
  const confirmed = shotByLabel(ball.shotConfirmed);

  return {
    label: top.label,
    // What to call the shot: the operator's correction, else the finest name
    // the evidence supports, else the video model's class.
    name: confirmed?.label || detailed?.label || top.label,
    confirmed: Boolean(confirmed),
    confidence: Math.round(conf * 1000) / 10,
    source,
    agreement,
    model: probs ? { label: modelTop, confidence: Math.round(probs[modelTop] * 1000) / 10, trusted: modelTrusted } : null,
    measured: hasMeasure ? { angle: Math.round(ev.angle), angleApprox: ev.angleApprox, launch: ev.launch, carry: ev.carry, contactH: ev.contactH, foot: ev.foot } : null,
    detailed,
    ruledOut,
    ranked: rows.slice(0, 4).map((r) => ({ label: r.label, p: Math.round(r.p * 1000) / 10 })),
    note,
    estimate: true,
  };
}

/** Clip window for the video model: the swing, not the whole selection. */
export function shotWindow(ball = {}, { start = 0, end = null } = {}) {
  const t = fin(ball.contactT) ? ball.contactT : fin(ball.players?.swingT) ? ball.players.swingT : null;
  if (t == null) return { start, end };
  const s = Math.max(start, t - 1.0);
  const e = end != null ? Math.min(end, t + 0.8) : t + 0.8;
  return e - s >= 0.8 ? { start: s, end: e } : { start, end };
}
