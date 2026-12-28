// umpire.js — what an umpire would look at on this ball, one call at a time.
// Pure: no DOM, no React.
//
// Every call has a verdict, a confidence (0–1) and the reason for it, and may
// say "can't tell". Nothing here changes the score: `apply` names the button
// that would, for the person to press.
import { BALL_R, STUMP_W } from "./cricketMath.js";
import { hawkEyeDecision, impactZone } from "./hawkeye.js";
import { wicketZone } from "./angles.js";

const fin = Number.isFinite;
const PERSON_H = 1.6;
const BAT_LEN = 0.85, BAT_HALF = 0.054, PAD_HALF = 0.09, BODY_HALF = 0.16;
const WAIST_M = 1.05;            // waist of a batter standing upright at the crease (Law 41.7)
const WIDE_OFF_M = 0.89;         // the limited-overs guide line, 17 in inside the return crease
const HEAD_M = 1.8;
const HALF = STUMP_W / 2;
const r2 = (n) => Math.round(n * 100) / 100;
const cap = (n, lo = 0.05, hi = 0.95) => r2(Math.max(lo, Math.min(hi, n)));
const cm = (m) => `${Math.round(Math.abs(m) * 100)} cm`;

function segDist(p, a, b) {
  const dx = b[0] - a[0], dy = b[1] - a[1], n = dx * dx + dy * dy;
  const k = n > 0 ? Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / n)) : 0;
  return Math.hypot(p[0] - a[0] - k * dx, p[1] - a[1] - k * dy);
}

/**
 * What the ball met: bat, pad or body. Read twice, and the two must not
 * disagree: from the picture (which was nearest when the ball turned) and from
 * how it left (only a bat sends it back faster than it came).
 * @returns {{ surface:"bat"|"pad"|"body"|"unsure"|"none", confidence:number, why:string, distances?:object }}
 */
export function contactSurface(ball) {
  const pl = ball?.players, hit = pl?.contact;
  if (ball?.missed || pl?.missed || (!ball?.contact && !hit)) return { surface: "none", confidence: ball?.missed || pl?.missed ? 0.8 : 0.5, why: "The ball did not change direction at the batter." };
  const exit = ball.exitSpeed, pace = ball.pace?.kmh, launch = ball.angles?.bat?.launchDeg;
  // A pad deadens the ball; a bat can send it on fast, or up in the air.
  const fast = fin(exit) && (exit >= 45 || (fin(pace) && exit > 0.95 * pace));
  const struck = fast || (fin(exit) && fin(launch) && launch > 20 && exit > 24);
  const box = pl?.batter, list = (pl?.swing || []).filter((p) => Array.isArray(p.joints) && Array.isArray(p.hands));
  let seen = null;
  if (hit && fin(hit.u) && box && list.length) {
    const at = list.reduce((b, p) => (Math.abs(p.t - hit.t) < Math.abs(b.t - hit.t) ? p : b));
    const heights = (pl.batterTrack || []).map((b) => b.box[3] - b.box[1]).sort((a, b) => a - b);
    const pxm = Math.max(box[3] - box[1], heights[heights.length >> 1] || 0) / PERSON_H;
    if (Math.abs(at.t - hit.t) <= 0.05 && pxm > 5) {
      const p = [hit.u, hit.v], j = at.joints, m = (d) => d / pxm;
      const dir = [at.u - at.hands[0], at.v - at.hands[1]], n = Math.hypot(...dir) || 1;
      const tip = [at.hands[0] + (dir[0] / n) * BAT_LEN * pxm, at.hands[1] + (dir[1] / n) * BAT_LEN * pxm];
      const limb = (a, b, half) => (j[a] && j[b] ? m(segDist(p, j[a], j[b])) - half : Infinity);
      const bat = Math.max(0, m(segDist(p, at.hands, tip)) - BAT_HALF);
      const pad = Math.max(0, Math.min(limb(13, 15, PAD_HALF), limb(14, 16, PAD_HALF), limb(11, 13, PAD_HALF), limb(12, 14, PAD_HALF)));
      const body = Math.max(0, Math.min(limb(5, 11, BODY_HALF), limb(6, 12, BODY_HALF)));
      // The forearms show the bat only roughly; a detected bat counts for more.
      seen = { bat, pad, body, slack: at.bat && at.bat !== "arms" ? 0.1 : 0.22 };
      // Filmed from the bowler's end, what is seen is what is in front. A bat seen just before or
      // after, lying over the ball, is nearer the bowler than the pad behind it.
      seen.front = ball.camera?.end !== "batter" && list.some((q) => {
        if (q.bat !== "seen" || Math.abs(q.t - hit.t) > 0.04) return false;
        const d = [q.u - q.hands[0], q.v - q.hands[1]], k = Math.hypot(...d) || 1;
        const end = [q.hands[0] + (d[0] / k) * BAT_LEN * pxm, q.hands[1] + (d[1] / k) * BAT_LEN * pxm];
        return m(segDist(p, q.hands, end)) - BAT_HALF <= 0.02;
      });
    }
  }
  const distances = seen && { bat: r2(seen.bat), pad: fin(seen.pad) ? r2(seen.pad) : null, body: fin(seen.body) ? r2(seen.body) : null };
  if (struck) return fast
    ? { surface: "bat", confidence: 0.9, why: `It left at ${Math.round(exit)} km/h, too fast to have come off a pad.`, distances }
    : { surface: "bat", confidence: 0.8, why: `It went up at ${Math.round(launch)}° and ${Math.round(exit)} km/h; a pad does not lift the ball like that.`, distances };
  if (!seen) return { surface: "unsure", confidence: 0.3, why: "The batter's legs and bat were not traced at the moment of contact." };
  const other = Math.min(seen.pad, seen.body), name = seen.pad <= seen.body ? "pad" : "body";
  if (other <= 0.1 && seen.bat > other + seen.slack) {
    return { surface: name, confidence: cap(0.55 + (seen.bat - other - seen.slack) * 0.6, 0.4, 0.8), why: `The ball turned at the ${name}, ${cm(seen.bat)} from the bat.`, distances };
  }
  if (seen.bat + 0.05 <= other) return { surface: "bat", confidence: cap(0.65 + (other - seen.bat) * 0.4, 0.5, 0.85), why: "The bat was nearest when the ball turned.", distances };
  if (seen.front) return { surface: "bat", confidence: 0.65, why: "The bat was in front of the pad where the ball turned.", distances };
  return { surface: "unsure", confidence: 0.35, why: "Bat and pad were too close together to separate from one camera.", distances };
}

/** Where the ball passed the batter: hand-relative x (+ off) and height. */
function passing(ball) {
  const b = ball?.angles?.bowl;
  const at = b?.crease || (b?.impact?.source === "crease" ? b.impact : null) || b?.stumps;
  return at && fin(at.xr) && fin(at.y) ? at : null;
}

const call = (id, label, verdict, tone, confidence, reason, more = {}) => ({ id, label, verdict, tone, confidence: confidence == null ? null : cap(confidence), reason, ...more });
const unknown = (id, label, reason) => call(id, label, "Can't tell", "off", null, reason);

/** Full toss: the ball reached the batter without touching the ground. */
export function fullTossCall(ball) {
  const d = ball?.deliveryRead, b = ball?.angles?.bowl;
  if (d?.bounced || (fin(ball?.lengthM) && b?.frames?.bounce !== "projected")) {
    return call("fulltoss", "Full toss", "No, it bounced", "ok", 0.9, fin(ball?.lengthM) ? `Pitched ${ball.lengthM.toFixed(1)} m from the stumps.` : "The bounce was seen; the spot could not be measured.");
  }
  if (!d || !d.reached) return unknown("fulltoss", "Full toss", "The ball was not followed all the way to the batter.");
  if (d.seenS < 0.2) return unknown("fulltoss", "Full toss", "Too little of the delivery was seen to rule out a bounce.");
  // Met by the bat at this height, or gone past the batter at it.
  const met = ball.angles?.bat?.contactHeightM, h = fin(met) ? met : passing(ball)?.y;
  return call("fulltoss", "Full toss", "Full toss", "note", 0.5 + Math.min(0.35, d.seenS * 0.6), `Followed for ${d.seenS.toFixed(2)} s to the batter without a bounce${fin(h) ? `, ${fin(met) ? "met" : "past"} at ${h.toFixed(2)} m` : ""}.`, { heightM: fin(h) ? h : null });
}

/** No-ball: the front foot (Law 21.5) or a full toss above the waist (Law 41.7). */
export function noBallCall(ball, toss = fullTossCall(ball)) {
  if (toss.verdict === "Full toss" && fin(toss.heightM)) {
    if (toss.heightM > WAIST_M + 0.15) return call("noball", "No-ball", "No-ball: above waist", "bad", toss.confidence * 0.85, `A full toss at ${toss.heightM.toFixed(2)} m, above waist height.`, { apply: "No-ball" });
    if (toss.heightM > WAIST_M - 0.1) return call("noball", "No-ball", "Close: waist high", "warn", 0.45, `A full toss at ${toss.heightM.toFixed(2)} m, about waist height. Check the replay.`, { apply: "No-ball" });
  }
  const f = ball?.crease?.frontFoot, c = ball?.crease?.bowler;
  if (!f || f.status === "unavailable" || !fin(f.marginM)) {
    return unknown("noball", "No-ball", "The bowler's front foot and crease were not both in view when the ball was released.");
  }
  const trust = c?.confidence ?? 0.5, how = c?.status === "estimated" ? "estimated crease" : `${c?.status} crease`;
  if (f.status === "close") return call("noball", "No-ball", "Too close to call", "warn", 0.4, `The heel was within ${cm(f.unsureM)} of the ${how}.`, { apply: "No-ball" });
  return f.status === "over"
    ? call("noball", "No-ball", "No-ball: overstepped", "bad", trust * 0.85, `The heel landed about ${cm(f.marginM)} past the ${how}.`, { apply: "No-ball" })
    : call("noball", "No-ball", "Legal", "ok", trust * 0.95, `The heel landed about ${cm(f.marginM)} behind the ${how}.`);
}

/** The ball went between the batter's body and the stumps: never a wide, however far down leg. */
function insideBatter(ball) {
  const track = ball?.players?.batterTrack || [], path = (ball?.path || []).filter((p) => fin(p.u) && fin(p.t));
  const stumps = ball?.crease?.wickets?.striker?.x?.[1];
  if (!track.length || !path.length || !fin(stumps)) return false;
  const p = path[path.length - 1];      // the last sighting of a ball that was missed: as it went by
  const b = track.reduce((a, q) => (Math.abs(q.t - p.t) < Math.abs(a.t - p.t) ? q : a));
  if (Math.abs(b.t - p.t) > 0.06) return false;
  const body = (b.box[0] + b.box[2]) / 2;
  return (p.u - stumps) * (p.u - body) <= 0;
}

/** Wide, by the limited-overs guide lines. Never when the batter touched it. */
export function wideCall(ball, touch = contactSurface(ball)) {
  if (touch.surface !== "none" && (ball?.contact || touch.surface !== "unsure")) return call("wide", "Wide", "Not wide", "ok", Math.max(0.6, touch.confidence), `The ball met the ${touch.surface === "unsure" ? "batter" : touch.surface}.`);
  const at = passing(ball);
  if (!at) return unknown("wide", "Wide", "The ball was not followed past the batter.");
  const measured = ball.distanceFrom === "stumps" ? 1 : 0.7;
  const slack = ball.distanceFrom === "stumps" ? 0.1 : 0.25;
  const off = at.xr - BALL_R - WIDE_OFF_M, leg = -at.xr - BALL_R - HALF - 0.1;
  const side = at.xr >= 0 ? "off" : "leg", over = side === "off" ? off : leg;
  const where = `Passed ${cm(at.xr)} ${side === "off" ? "outside off" : "down leg"} at ${at.y.toFixed(2)} m`;
  if (at.y > HEAD_M + 0.2) return call("wide", "Wide", "Wide: over head height", "bad", 0.65 * measured, `${where}, above the batter's head.`, { apply: "Wide" });
  if (side === "leg" && over > -slack && insideBatter(ball)) return call("wide", "Wide", "Not wide", "ok", 0.7 * measured, `${where}, between the batter and the stumps.`);
  if (over > slack) return call("wide", "Wide", "Wide", "bad", (0.6 + Math.min(0.3, over)) * measured, `${where}, beyond the ${side === "off" ? "off-side guide line (89 cm)" : "leg stump"}.`, { apply: "Wide" });
  if (over > -slack) return call("wide", "Wide", "Close", "warn", 0.45 * measured, `${where}, near the ${side === "off" ? "guide line (89 cm)" : "leg stump"}.`, { apply: "Wide" });
  return call("wide", "Wide", "Not wide", "ok", 0.85 * measured, `${where}, within reach.`);
}

/** Bowled: only from the stumps themselves; the ball path alone is a projection. */
export function bowledCall(ball, touch = contactSurface(ball)) {
  const s = ball?.crease?.stumps, w = ball?.wicket, st = ball?.angles?.bowl?.stumps;
  const zone = st ? wicketZone(st.xr, st.y) : null;
  if (w?.kind === "bowled") return call("bowled", "Stumps hit", "Out: stumps lit up", "bad", w.confidence ?? 0.8, "The lights in the stumps came on.", { apply: "W" });
  if (s?.status === "broken") {
    const after = touch.surface === "bat" ? " after the bat touched it" : "";
    const near = !zone || zone !== "Missing" || touch.surface !== "none";
    return near ? call("bowled", "Stumps hit", "Out: stumps broken", "bad", zone === "Hitting" ? 0.85 : 0.65, `${s.down.length === 1 ? "A stump" : `${s.down.length} stumps`} moved when the ball arrived${after}.`, { apply: "W" })
      : call("bowled", "Stumps hit", "Check the replay", "warn", 0.4, "A stump moved, but the tracked ball was going past.", { apply: "W" });
  }
  if (s?.status === "standing") return call("bowled", "Stumps hit", "Not out", "ok", 0.6 + 0.1 * (s.stumps || 1), `${s.stumps} stump${s.stumps === 1 ? "" : "s"} seen still standing afterwards.`);
  if (touch.surface === "bat") return call("bowled", "Stumps hit", "No sign of it", "ok", 0.5, "The bat hit the ball away. The stumps were hidden afterwards.");
  if (zone && touch.surface === "none") {
    return zone === "Hitting" ? call("bowled", "Stumps hit", "Check the replay", "warn", 0.45, `The ball was heading for the stumps (${st.verdict.toLowerCase()}), but the stumps were hidden.`, { apply: "W" })
      : call("bowled", "Stumps hit", "Not out", "ok", 0.6, `${st.verdict}.`);
  }
  return unknown("bowled", "Stumps hit", "The stumps were hidden when the ball arrived.");
}

/** LBW: the ball-tracking review, but only once the ball met pad or body before any bat. */
export function lbwCall(ball, touch = contactSurface(ball), toss = null, noball = null) {
  if (touch.surface === "bat") return call("lbw", "LBW", "Not out: hit the bat", "ok", touch.confidence, touch.why);
  if (touch.surface === "none") return call("lbw", "LBW", "Not out: no pad contact", "ok", touch.confidence, touch.why);
  const bowl = ball?.angles?.bowl;
  let review = hawkEyeDecision(bowl, { contact: false });
  if (!review && toss?.verdict === "Full toss" && bowl?.impact && bowl?.stumps) {
    // Never pitched: only the impact and the stumps count.
    const impact = impactZone(bowl.impact.xr), zone = wicketZone(bowl.stumps.xr, bowl.stumps.y);
    const decision = impact.status === "bad" || zone === "Missing" ? "Not out" : impact.status === "uc" || zone === "Umpire's call" ? "Umpire's call" : "Out";
    review = { impact, wickets: { label: zone }, decision, reason: `Full toss, impact ${impact.label.toLowerCase()}, ${bowl.stumps.verdict.toLowerCase()}.` };
  }
  if (!review || review.decision === "No review") return unknown("lbw", "LBW", "The ball was not tracked far enough to project it to the stumps.");
  if (noball?.verdict.startsWith("No-ball")) return call("lbw", "LBW", "Not out: no-ball", "ok", noball.confidence, "A batter cannot be LBW off a no-ball.");
  const trust = (ball.distanceFrom === "stumps" ? 0.75 : 0.5) * (bowl.confidence === "High" ? 1 : bowl.confidence === "Medium" ? 0.85 : 0.6);
  if (review.decision === "Not out") return call("lbw", "LBW", "Not out", "ok", trust, review.reason, { review });
  if (touch.surface === "unsure") return call("lbw", "LBW", "Check: bat or pad?", "warn", trust * 0.5, `${review.reason} Out only if it hit the pad first.`, { review, apply: "W" });
  return review.decision === "Out"
    ? call("lbw", "LBW", "Out", "bad", trust * (0.5 + touch.confidence / 2), `${touch.why} ${review.reason}`, { review, apply: "W" })
    : call("lbw", "LBW", "Umpire's call", "warn", trust * 0.6, review.reason, { review, apply: "W" });
}

/** Caught: a chance from the flight and the field set in the app, never "out". */
export function caughtCall(ball, touch = contactSurface(ball)) {
  if (!ball?.contact || touch.surface === "pad" || touch.surface === "body") return call("caught", "Caught", "No chance", "ok", 0.7, touch.surface === "none" || !ball?.contact ? "No bat contact." : "It came off the pad or body.");
  const stop = ball.runDetail?.stop;
  if (stop?.caught) return call("caught", "Caught", `Chance: ${stop.name}`, "warn", ball.directionQuality?.approx ? 0.4 : 0.55, "In the air within reach of this fielder, if the field on screen is the real one.", { apply: "W" });
  return call("caught", "Caught", "No chance", "ok", 0.6, "The ball landed clear of every fielder in the field on screen, or ran along the ground.");
}

/** Leg bye or bye: which one it is if they run. */
export function byeCall(ball, touch = contactSurface(ball)) {
  if (touch.surface === "bat") return call("bye", "Bye / leg bye", "Neither: off the bat", "ok", touch.confidence, "Any runs go to the batter.");
  if (touch.surface === "pad" || touch.surface === "body") return call("bye", "Bye / leg bye", "Leg bye if they run", "note", touch.confidence, `It came off the ${touch.surface}.`, { apply: "Leg-bye" });
  if (touch.surface === "none") return call("bye", "Bye / leg bye", "Bye if they run", "note", touch.confidence, "It touched neither bat nor batter.", { apply: "Bye" });
  return unknown("bye", "Bye / leg bye", touch.why);
}

const HELD = [["lbw", "LBW"], ["caught", "Caught"], ["noball", "No-ball"], ["wide", "Wide"], ["fulltoss", "Full toss"], ["bye", "Bye / leg bye"]];
/** A held result has no ball path to judge by. Only the stumps, seen on their own, can still say something. */
function heldCalls(ball) {
  const touch = { surface: "unknown", confidence: null, why: "The ball was not followed well enough." };
  const calls = [ball.crease || ball.wicket ? bowledCall({ crease: ball.crease, wicket: ball.wicket }, touch) : unknown("bowled", "Stumps hit", "The stumps were not checked in this clip."),
    ...HELD.map(([id, label]) => unknown(id, label, "This result was held: the ball was not followed well enough to judge."))];
  const top = calls.find((c) => c.tone === "bad" || c.tone === "warn") || null;
  return { calls, touch, top, held: true, headline: top ? `${top.label}: ${top.verdict}` : "Result held, so nothing is called" };
}

/** Every call for one ball, plus the one that matters most. */
export function umpireCalls(ball) {
  if (!ball || ball.manual) return null;
  if (ball.untrusted) return heldCalls(ball);
  const touch = contactSurface(ball), toss = fullTossCall(ball), noball = noBallCall(ball, toss);
  const calls = [bowledCall(ball, touch), lbwCall(ball, touch, toss, noball), caughtCall(ball, touch), noball, wideCall(ball, touch), toss, byeCall(ball, touch)];
  const rank = (c) => (c.tone === "bad" ? 2 : c.tone === "warn" ? 1 : 0) + (c.confidence || 0) / 10;
  const top = calls.filter((c) => c.tone === "bad" || c.tone === "warn").sort((a, b) => rank(b) - rank(a))[0] || null;
  const hidden = calls.filter((c) => c.confidence == null).length;
  return { calls, touch, top, headline: top ? `${top.label}: ${top.verdict}` : hidden === calls.length ? "Nothing could be judged from this clip" : "Nothing to appeal for" };
}
