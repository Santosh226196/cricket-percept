// clipEvents.js — what the engine saw besides the ball's flight: the wicket,
// camera cuts and a moving TV camera. Pure: no DOM, no React.
//
// A detected wicket is a result, not a measurement: it is logged as W even
// when the ball itself could not be followed, and it always asks the operator
// to confirm (status "check"), because only lit LED stumps are detected.
import { issue } from "./trackGuard.js";
import { broadcastCall } from "./match.js";

export const WICKET_KINDS = { bowled: "Bowled" };

/** A wicket event from the engine that can be trusted enough to show. */
export function validWicket(w) {
  return Boolean(w && WICKET_KINDS[w.kind] && Number.isFinite(w.t) && w.t >= 0);
}

const wicketLabel = (w) => WICKET_KINDS[w.kind];

function wicketIssue(w) {
  return issue("wicket-auto", "warn", `Wicket detected: ${wicketLabel(w).toLowerCase()} — confirm`,
    `The stumps lit up at ${w.t.toFixed(2)} s (LED stumps / bails). Tap W to confirm, or correct the runs.`);
}

/**
 * Record an automatically detected wicket on a ball. A hand-corrected result
 * always wins; the detection then stays only as a note.
 */
export function applyWicket(ball, wicket) {
  if (!ball || !validWicket(wicket)) return ball;
  const w = {
    kind: wicket.kind, t: wicket.t, cue: wicket.cue || null,
    confidence: Number.isFinite(wicket.confidence) ? wicket.confidence : null,
    source: "auto", confirmed: Boolean(wicket.confirmed),
  };
  if (ball.runsCorrected) return { ...ball, wicket: ball.wicket ?? null };
  const label = wicketLabel(w);
  const next = {
    ...ball,
    wicket: w,
    runs: -1, batterRuns: 0, extras: 0, dot: false, legalBall: true,
    shot: ball.contact ? ball.shot : label.toUpperCase(),
    runDetail: { ...(ball.runDetail || {}), reason: `${label}: stumps lit at ${w.t.toFixed(2)} s (detected automatically)` },
    fallbacks: [...(ball.fallbacks || []).filter((f) => f.id !== "wicket-auto"), ...(w.confirmed ? [] : [wicketIssue(w)])],
  };
  next.broadcast = broadcastCall(next);
  return next;
}

/** The operator confirmed (W) or overruled (any other result) the detection. */
export function resolveWicket(ball, runs) {
  if (!ball?.wicket) return ball;
  const fallbacks = (ball.fallbacks || []).filter((f) => f.id !== "wicket-auto");
  return { ...ball, fallbacks, wicket: runs === -1 ? { ...ball.wicket, confirmed: true } : null };
}

/**
 * The stumps were seen being hit but the ball's flight was not: still log the
 * wicket, with every measurement left empty and the reason shown.
 */
export function wicketOnlyBall(wicket, { id, n, ms, side = "bowling", hand = "right", fallbacks = [] } = {}) {
  if (!validWicket(wicket)) return null;
  const base = {
    id: id ?? `${Date.now()}-${Math.random()}`, n, ms, side, hand,
    contact: false, speed: null, lengthM: null, lengthZone: "–", line: "–", movement: "–",
    measurementsHeld: true,
    fallbacks: [...fallbacks, issue("no-flight", "error", "Ball flight not measured",
      "The ball could not be followed in this footage, so speed, length, line and direction are not reported.")],
  };
  return applyWicket(base, wicket);
}

/** True when the engine said the camera moved: numbers are not to be read out. */
export function measurementsHeld(ball) {
  return Boolean(ball?.measurementsHeld || (ball?.fallbacks || []).some((f) => f.id === "server-camera-moving"));
}
