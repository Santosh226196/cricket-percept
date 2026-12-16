// shotFix.js — set a ball's shot direction by hand (tap on the ground).
// Used when tracking missed the shot or read the wrong direction. Everything
// that depends on the direction follows: region, side, carry, the run
// projection and, unless the runs were already corrected by hand, the runs.

import { regionForAngle } from "./pitch.js";
import { launchForTarget, predictRuns } from "./runPredict.js";

const flip = (deg) => (deg >= 0 ? "off" : "leg");

/**
 * @param ball    the logged ball
 * @param target  { angleDeg, distanceM, type } — angle hand-relative (0 = straight,
 *                + = off side), distance as the run calculator reads it
 * @param opts    { ropeM, fieldKey, level, pitchLen, source } — source "hand" (a tap,
 *                the default) or "bat-first" (read from the few frames after the bat)
 * @returns a new ball; the input is not changed
 */
export function applyShotDirection(ball, { angleDeg, distanceM, type = "ground" } = {}, { ropeM = 65, fieldKey, level, pitchLen, source = "hand" } = {}) {
  if (!ball || !Number.isFinite(angleDeg) || !Number.isFinite(distanceM)) return ball;
  const deg = Math.max(-180, Math.min(180, angleDeg));
  const region = regionForAngle(deg);
  const { launch, exitKmh } = launchForTarget({ angleDeg: deg, distanceM, type });
  const p = { ...predictRuns(launch, { ropeM, fieldKey, level, pitchLen }), exitKmh };

  const next = {
    ...ball,
    side: "batting",
    contact: true,
    angleDeg: Math.round(deg * 10) / 10,
    shot: region,
    shotFrom: source === "hand" ? "tapped" : source,
    directionSet: source === "hand",
    carry: p.carry,
    runDetail: {
      runs: p.runs, label: p.label, confidence: p.confidence, nearest: p.fielder?.name || "–",
      reason: source === "hand" ? `Direction set by hand: ${p.reason}` : p.reason, projection: p,
    },
  };
  if (ball.angles?.bat) next.angles = { ...ball.angles, bat: { ...ball.angles.bat, shotDeg: next.angleDeg, region, shotSide: flip(deg) } };
  if (ball.shotResult) {
    next.shotResult = {
      ...ball.shotResult,
      distance: p.carry,
      direction: { ...(ball.shotResult.direction || {}), angleDeg: next.angleDeg, region, side: flip(deg) },
      path: undefined,               // the tracked path pointed the other way
    };
  }
  // The 3D ground rebuilds the shot from the angle and carry, not the old track.
  if (ball.track?.shot) {
    const { shot, ...rest } = ball.track;
    next.track = rest.bowl ? rest : null;
  }
  // Runs follow the projection, unless they were set by hand or it was a wicket.
  if (!ball.runsCorrected && ball.runs !== -1 && !ball.extraType) {
    next.runs = p.runs;
    next.batterRuns = p.runs;
    next.dot = p.runs === 0;
  }
  return next;
}
