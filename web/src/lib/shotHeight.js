/**
 * Did the shot stay down, stay up, or both?
 *   grounded  hit into the ground, or never rises off the bat
 *   aerial    most of its travel is in the air
 *   mixed     in the air first, then runs along the ground
 * The way it goes is judged from the ball alone, not from where a fielder stops it.
 */
import { carryOf } from "./battingCharts.js";

const fin = Number.isFinite;
export const HEIGHT_LABEL = { grounded: "Grounded", aerial: "Aerial", mixed: "Mixed", unknown: "Not clear" };
const FLAT_DEG = 4, AIR_SHARE = 0.7, LAUNCH_ERR = 3;

export function shotHeight(ball, { ropeM = 65 } = {}) {
  if (!ball || ball.missed || ball.players?.missed || ball.contact !== true) return null;
  const s = ball.shotResult || ball.runInput || {};
  const unknown = (text) => ({ kind: "unknown", label: HEIGHT_LABEL.unknown, approx: true, airM: null, groundM: null, text });
  if (ball.untrusted) return unknown("The result was held, so the ball's height is not trusted.");
  if (ball.shotFrom === "net rebound") return unknown("The ball was only seen coming back off the net.");
  const made = (kind, approx, airM, groundM, text) => ({ kind, label: HEIGHT_LABEL[kind], approx: Boolean(approx), airM, groundM, text });
  // Seen on video landing within a quarter second of the bat.
  if (s.grounded) return made("grounded", false, null, null, "It hit the ground right after the bat.");
  const launch = [ball.angles?.bat?.launchDeg, ball.launchDeg, s.launchAngle].find(fin);
  if (!fin(launch)) return unknown("The ball's height off the bat was not measured.");
  const carry = carryOf(ball), weak = ball.directionQuality?.ok === false;
  const near = Math.abs(launch - FLAT_DEG) < LAUNCH_ERR;
  if (launch < FLAT_DEG) return made("grounded", near || weak, carry, null, `It left the bat at ${Math.round(launch)}°, so it stayed down.`);
  if (carry == null) {
    return launch >= 30 ? made("aerial", true, null, null, `It left the bat at ${Math.round(launch)}°. How far it carried was not measured.`)
      : unknown(`It left the bat at ${Math.round(launch)}°, but how far it carried was not measured.`);
  }
  const roll = Math.max(0, fin(ball.runDetail?.rollM) ? ball.runDetail.rollM : fin(s.rollM) ? s.rollM : 0);
  const total = Math.max(carry, Math.min(ropeM, carry + roll)), ground = total - carry, share = total > 0 ? carry / total : 1;
  const m = (v) => `${Math.round(v)} m`;
  if (carry >= ropeM || share >= AIR_SHARE) {
    return made("aerial", weak || near || (carry < ropeM && share < AIR_SHARE + 0.08), carry, ground,
      carry >= ropeM ? `In the air all the way over the ${ropeM} m rope.` : `${m(carry)} in the air${ground >= 1 ? `, only about ${m(ground)} along the ground` : ""}.`);
  }
  return made("mixed", weak || near || share > AIR_SHARE - 0.08, carry, ground, `${m(carry)} in the air, then about ${m(ground)} along the ground ${carry + roll > ropeM ? `to the ${ropeM} m boundary` : "before it stops"} if nobody fields it.`);
}
