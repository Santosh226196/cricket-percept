// hawkeye.js — ball-tracking review (DRS style) and beehive / contact-map data.
// Pure functions; the SVG views live in components/BallTracking.jsx.
import { BALL_R, STUMP_W } from "./cricketMath.js";
import { CREASE_Z, STUMP_H, wicketZone } from "./angles.js";
import { compactTrack } from "./track3d.js";

const HALF = STUMP_W / 2;
const sign = (hand) => (hand === "left" ? -1 : 1);       // hand-relative (+ off) → world x
const ok = (p) => p && Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z);

/** Pitching zone: any part of the ball in line with the stumps counts as in line. */
export function pitchingZone(xr) {
  if (!Number.isFinite(xr)) return null;
  if (Math.abs(xr) <= HALF + BALL_R) return { label: "In line", status: "ok" };
  return xr > 0 ? { label: "Outside off", status: "warn" } : { label: "Outside leg", status: "bad" };
}

/** Impact zone: centre in line = in line; only part of the ball in line = umpire's call. */
export function impactZone(xr) {
  if (!Number.isFinite(xr)) return null;
  const a = Math.abs(xr);
  if (a <= HALF) return { label: "In line", status: "ok" };
  if (a <= HALF + BALL_R) return { label: "Umpire's call", status: "uc" };
  return { label: xr > 0 ? "Outside off" : "Outside leg", status: "bad" };
}

/**
 * DRS-style LBW review for one delivery.
 * @param bowl  ball.angles.bowl
 * @param opts.contact true when the bat hit the ball (LBW then does not apply)
 */
export function hawkEyeDecision(bowl, { contact = false } = {}) {
  if (!bowl?.points?.bounce) return null;
  const pitching = pitchingZone(bowl.points.bounce.xr);
  const impact = bowl.impact ? impactZone(bowl.impact.xr) : null;
  const wk = bowl.stumps ? (bowl.stumps.wickets || wicketZone(bowl.stumps.xr, bowl.stumps.y)) : null;
  const wickets = wk == null ? null
    : { label: wk, status: wk === "Hitting" ? "ok" : wk === "Umpire's call" ? "uc" : "bad" };

  let decision, reason;
  if (!impact || !wickets) {
    decision = "No review";
    reason = "The ball was not tracked far enough after the bounce to project it to the stumps.";
  } else if (contact) {
    decision = "Bat involved";
    reason = "Bat contact was detected, so LBW does not apply. The path shows where the ball was heading.";
  } else if (pitching.label === "Outside leg") {
    decision = "Not out"; reason = "Pitched outside leg stump.";
  } else if (impact.status === "bad") {
    decision = "Not out"; reason = `Impact ${impact.label.toLowerCase()}.`;
  } else if (wickets.status === "bad") {
    decision = "Not out"; reason = bowl.stumps?.verdict || "Missing the stumps.";
  } else if (impact.status === "uc" || wickets.status === "uc") {
    decision = "Umpire's call"; reason = "Less than half the ball in the zone — the on-field call stands.";
  } else {
    decision = "Out"; reason = `Pitched ${pitching.label.toLowerCase()}, impact in line, ${bowl.stumps?.verdict?.toLowerCase() || "hitting the stumps"}.`;
  }
  return { pitching, impact, wickets, decision, reason };
}

/** Before/after-bounce flight, cut at bat contact, plus the projection to the stumps. */
export function hawkPath(ball, { hand = "right" } = {}) {
  const bowl = ball?.angles?.bowl;
  if (!bowl?.points?.bounce) return null;
  const s = sign(hand);
  const track = (ball.track || compactTrack(ball) || {}).bowl;
  const stumps = bowl.stumps ? { x: bowl.stumps.xr * s, y: bowl.stumps.y, z: 0 } : null;
  const impactPt = bowl.impact ? { x: bowl.impact.xr * s, y: bowl.impact.y, z: bowl.impact.z ?? CREASE_Z } : null;

  let pre, post, bounce, synthetic = false;
  if (track?.path?.length >= 4 && track.bounce) {
    bounce = { ...track.bounce };
    const pts = track.path.filter(ok);
    pre = pts.filter((p) => p.t < bounce.t);
    post = [];
    for (const p of pts.filter((q) => q.t > bounce.t)) {
      if (bowl.contactT != null && p.t > bowl.contactT + 0.001) break;
      const last = post[post.length - 1] || bounce;
      if (p.z > last.z + 0.05) break;                  // ball heading back: that is the shot
      post.push(p);
    }
  } else {
    synthetic = true;
    const { release: r, bounce: b } = bowl.points;
    bounce = { x: b.xr * s, y: BALL_R, z: b.z };
    pre = Array.from({ length: 12 }, (_, i) => {
      const f = i / 12;
      return { x: (r.xr + (b.xr - r.xr) * f) * s, y: r.y * (1 - f) * (1 + 0.5 * f), z: r.z + (b.z - r.z) * f };
    });
    post = impactPt ? [impactPt] : [];
  }
  const from = post[post.length - 1] || bounce;
  const projected = stumps && from.z > 0.02 ? [from, stumps] : [];
  return { pre: [...pre, bounce], post: [bounce, ...post], projected, bounce, impact: impactPt, stumps, synthetic };
}

/** Beehive marks: where each delivery crossed the batting crease (from the bowler's view). */
export function beehivePoints(deliveries = []) {
  return deliveries.map((d, index) => {
    const b = d?.angles?.bowl;
    const at = b?.crease || (b?.impact?.source === "crease" ? b.impact : null) || b?.stumps;
    if (!at || !Number.isFinite(at.xr) || !Number.isFinite(at.y)) return null;
    return { id: d.id, index, xr: at.xr, y: at.y, d, source: b?.crease ? "crease" : "stumps" };
  }).filter(Boolean);
}

/** Contact map marks: where the batter met each ball. */
export function contactPoints(deliveries = []) {
  return deliveries.map((d, index) => {
    const bat = d?.angles?.bat;
    const imp = d?.angles?.bowl?.impact;
    const xr = bat?.contactXr ?? (imp?.source === "contact" ? imp.xr : null);
    const y = bat?.contactHeightM ?? (imp?.source === "contact" ? imp.y : null);
    if (!Number.isFinite(xr) || !Number.isFinite(y)) return null;
    return { id: d.id, index, xr, y, d };
  }).filter(Boolean);
}

/** Colour key shared by the beehive, contact map and run chips. */
export function runColor(d = {}) {
  if (d.runs === -1) return "#e5383b";
  if (d.extraType) return "#ffd166";
  if (d.runs >= 6) return "#b98cff";
  if (d.runs >= 4) return "#ff6b00";
  if (d.runs > 0) return "#5da9e9";
  return "#eaf2f7";
}

export { STUMP_H };
