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
  const angle = ball.contact === false ? null : (fin(ball.angleDeg) ? ball.angleDeg : null);
  const dirOk = angle != null && ball.directionQuality?.ok !== false;
  const footText = String(bat.foot || ball.batterMove?.footwork || "");
  return {
    angle: dirOk ? wrap(angle) : null,
    launch: fin(bat.launchDeg) ? bat.launchDeg : fin(ball.launchDeg) ? ball.launchDeg : null,
    carry: fin(ball.carry) && ball.carry > 0 ? ball.carry : null,
    exit: fin(ball.exitSpeed) ? ball.exitSpeed : (ball.side === "batting" && fin(ball.speed) ? ball.speed : null),
    contactH: fin(bat.contactHeightM) ? bat.contactHeightM : null,
    foot: /back/i.test(footText) ? "back" : /front/i.test(footText) ? "front" : null,
    contact: ball.contact === true,
  };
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
  const ev = measuredEvidence(ball);
  const probs = modelProbs(pred);
  const hasMeasure = ev.angle != null;
  if (!probs && !hasMeasure) return null;

  // An unverified model gets a softened vote (probabilities^0.5 flattens a
  // 99 % that it gives to every clip); the user's own trained head counts fully.
  const w = modelTrusted ? 1 : 0.5;
  const rows = SHOT_LABELS.map((label) => {
    const m = probs ? Math.max(1e-4, probs[label]) ** w : 1;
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

  return {
    label: top.label,
    confidence: Math.round(conf * 1000) / 10,
    source,
    agreement,
    model: probs ? { label: modelTop, confidence: Math.round(probs[modelTop] * 1000) / 10, trusted: modelTrusted } : null,
    measured: hasMeasure ? { angle: Math.round(ev.angle), launch: ev.launch, carry: ev.carry, contactH: ev.contactH, foot: ev.foot } : null,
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
