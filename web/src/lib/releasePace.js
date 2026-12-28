// releasePace.js — how fast the ball left the bowler's hand.
// Pure: no DOM, no React.
//
// A speed gun reads the ball as it is released. Distance over time from the hand
// to the batter reads low: it averages in the slower ball after the bounce and
// leaves out the drop. So one flight (gravity and air drag) is fitted to the ball
// from its first sighting to the bounce, and its speed is read at the first
// sighting. The fall gives the scale: the same flight twice as far away would
// have to fall twice as fast.
import { fitFlight } from "./flightFit.js";
import { groundDepth } from "./pitch.js";

const LEAST_S = 0.15;       // seen for less than this, nothing is claimed
const BRIEF_S = 0.25;       // seen for less than this, the figure is rough
const LEAST_ERROR = 0.05;   // no phone video is better than this
const GROUND_SD = 0.15;     // where it pitched is known this well (m)
const BAT_SD = 0.6;         // the bat meets the ball this near the batter (m)
const KEPT = 0.58;          // speed a net ball kept at the bounce: the middle of nine measured ones, 50-75 %
const UP_ERROR = 0.25;      // more doubt than this and nothing is said about the way up
const ROUGH_ERROR = 0.2;    // more doubt than this and the figure is rough

/** When a ball that was missed went level with the batter: from there on it is smaller than a ball at his distance. */
function levelWithBatter(pts, cam, ballD) {
  const there = (cam.f * ballD) / cam.batterDist;
  const size = (i) => pts.slice(Math.max(0, i - 3), i + 4).map((p) => p.d).sort((a, b) => a - b)[Math.floor(Math.min(i + 4, pts.length) - Math.max(0, i - 3)) >> 1];
  let i = pts.length - 1;
  while (i > 0 && size(i) < there) i--;
  return pts[i].t + 0.005;
}

/**
 * One flight through the ball's way in, up to where it pitched, or to the bat or
 * past the batter when it did not pitch.
 * @returns {{ seen:object[], end:number, ground:number, fit:object, until:number, depth:(t)=>number }|null}   until: the flight holds up to here
 */
export function deliveryFlight(pts, cam, { bounceT = null, contactT = null, missed = false } = {}, make) {
  if (!pts?.length || !(cam?.batterDist > 1) || !make) return null;
  const pitched = Number.isFinite(bounceT);
  const end = pitched ? bounceT : Number.isFinite(contactT) ? contactT : missed ? levelWithBatter(pts, cam, make.ballD) : null;
  if (end == null) return null;
  const seen = pts.filter((p) => p.t < end - 0.004);
  if (seen.length < 6 || end - seen[0].t < LEAST_S) return null;
  const last = pts.reduce((a, p) => (Math.abs(p.t - end) < Math.abs(a.t - end) ? p : a));
  const ground = pitched ? groundDepth(last.v, cam) : cam.batterDist;
  if (!(ground > 1)) return null;
  // Run backwards from that end: its distance is the one that is known. Air drag then speeds the ball up.
  const fit = fitFlight(seen.map((p) => ({ ...p, t: -p.t })).reverse(), cam, { t0: -end, z0: ground, ballD: make.ballD, drag: -make.drag, ...(pitched ? { z0Sd: GROUND_SD } : {}) });
  return fit?.okPx && Number.isFinite(fit.vzSd) ? { seen, end, ground, fit, until: !pitched && !Number.isFinite(contactT) ? Infinity : end, depth: (t) => fit.depth(-t) } : null;
}

/**
 * How far away the ball was on its way down to the pitch and up again to the bat.
 * Each way is one flight that starts at the bounce, whose place the ground fixes.
 * @returns {{ down:(t)=>number, up:(t)=>number, upSd:number }|null}   either may be missing
 */
export function deliveryLegs(pts, cam, { bounceT, contactT = null, missed = false }, make) {
  // Missed: it went past the batter instead.
  if (!Number.isFinite(contactT) && missed) contactT = levelWithBatter(pts, cam, make.ballD);
  const into = deliveryFlight(pts, cam, { bounceT }, make);
  const at = pts.reduce((a, p) => (Math.abs(p.t - bounceT) < Math.abs(a.t - bounceT) ? p : a)), ground = groundDepth(at.v, cam);
  if (!(ground > 1)) return null;
  const downFit = into?.fit;
  const down = into && into.fit.vzSd < 6 && Math.abs(1 - ground / into.fit.depth(-bounceT)) < 0.25 ? (t) => into.fit.depth(-t) : null;
  let up = null, upFit = null;
  if (Number.isFinite(contactT) && contactT - bounceT >= 0.1) {
    const seen = pts.filter((p) => p.t > bounceT + 0.004 && p.t <= contactT);
    const fit = seen.length >= 6 ? fitFlight(seen, cam, { t0: bounceT, z0: ground, z0Sd: GROUND_SD, ballD: make.ballD, drag: make.drag, to: { t: contactT, z: cam.batterDist, sd: BAT_SD } }) : null;
    if (fit?.okPx && fit.vz > 0) { up = (t) => fit.depth(t); upFit = fit; }
  }
  return down || up ? { down, up, downFit, upFit, batT: contactT } : null;
}

/** Speed of a fitted flight at one moment (its own clock), m/s: all of it, and over the ground. back: that clock runs backwards. */
function speedOf(fit, cam, t, step = 0.01, back = false) {
  const th = ((cam.tiltDeg || 0) * Math.PI) / 180;
  const [a, b] = fit.seen(step > 0 ? [t, t + step] : [t + step, t]).map((q) => [((q.u - cam.cx) / cam.f) * q.z, ((q.v - cam.cy) / cam.f) * q.z, q.z]);
  const [x, y, z] = b.map((v, i) => ((back ? -1 : 1) * (v - a[i])) / Math.abs(step));
  const on = z * Math.cos(th) - y * Math.sin(th), up = -(y * Math.cos(th) + z * Math.sin(th)), flat = Math.hypot(x, on);
  return { all: Math.hypot(x, y, z), flat, upDeg: (Math.atan2(up, flat) * 180) / Math.PI, sideDeg: (Math.atan2(x, on) * 180) / Math.PI };
}

/**
 * The farthest the ball can have got from where it pitched when the bat met it: it
 * does not speed up on the way. A batter who came down the pitch met it nearer than he stood.
 */
export function batReach(pts, cam, { bounceT = null, contactT = null } = {}, make) {
  if (!(contactT > bounceT) || !Number.isFinite(bounceT) || contactT - bounceT > 0.3) return null;
  const legs = deliveryLegs(pts, cam, { bounceT }, make);
  if (!legs?.down) return null;
  const at = pts.reduce((a, p) => (Math.abs(p.t - bounceT) < Math.abs(a.t - bounceT) ? p : a));
  return groundDepth(at.v, cam) + speedOf(legs.downFit, cam, -bounceT, 0.01, true).flat * (contactT - bounceT);
}

/**
 * The same ball at the pitch and at the bat.
 * @returns {{ pitchKmh, offPitchKmh, batKmh, keptPct, toBatS, offErrKmh, inDeg, outDeg, turnDeg }|null}   turnDeg: + to the right in the picture;   each null when it was seen too briefly
 */
export function deliverySpeeds(pts, cam, { bounceT = null, contactT = null, missed = false } = {}, make) {
  if (!Number.isFinite(bounceT)) return null;
  const r = (v) => Math.round(v * 36) / 10, out = { pitchKmh: null, offPitchKmh: null, batKmh: null, keptPct: null, toBatS: null, offErrKmh: null, inDeg: null, outDeg: null, turnDeg: null };
  if (Number.isFinite(contactT) && contactT > bounceT) out.toBatS = Math.round((contactT - bounceT) * 100) / 100;
  const legs = deliveryLegs(pts, cam, { bounceT, contactT, missed }, make);
  const into = legs?.down ? speedOf(legs.downFit, cam, -bounceT, 0.01, true) : null;
  const deg = (v) => Math.round(v * 10) / 10;
  if (into) Object.assign(out, { pitchKmh: r(into.all), inDeg: deg(-into.upDeg) });
  if (legs?.up && legs.batT - bounceT >= LEAST_S) {
    const off = speedOf(legs.upFit, cam, bounceT + 0.001), share = legs.upFit.vzSd / Math.max(1, off.all);
    if (share <= UP_ERROR) {
      Object.assign(out, { offPitchKmh: r(off.all), batKmh: r(speedOf(legs.upFit, cam, legs.batT, -0.01).all), offErrKmh: Math.max(1, Math.round(off.all * 3.6 * Math.max(LEAST_ERROR, share))) });
      out.outDeg = deg(off.upDeg);
      if (into) Object.assign(out, { keptPct: Math.round((100 * off.flat) / into.flat), turnDeg: deg(off.sideDeg - into.sideDeg) });
    }
  }
  return out;
}

/**
 * @param pts  ball positions in the picture: [{ t, u, v, d }]
 * @param cam  calibrated camera with `batterDist`
 * @param path { bounceT, contactT, missed }
 * @param make { ballD, drag }
 * @returns the same shape as `bowlSpeed`, with `errKmh`; null when it cannot be told.
 */
export function releasePace(pts, cam, path, make) {
  const flight = deliveryFlight(pts, cam, path, make);
  if (!flight) return null;
  const { seen, end, ground, fit } = flight;
  const first = seen[0].t, dt = end - first, step = 0.01;
  const at = fit.seen([step, 0].map((k) => -first - k)).map((q) => [((q.u - cam.cx) / cam.f) * q.z, ((q.v - cam.cy) / cam.f) * q.z, q.z]);
  const gap = (a, b) => Math.hypot(...a.map((v, i) => v - b[i]));
  const ms = gap(at[0], at[1]) / step, kmh = ms * 3.6;
  // Two ways to the same distance, the ground and the fall: what they disagree by is the doubt.
  const share = Math.hypot(Math.max(LEAST_ERROR, Math.abs(1 - ground / fit.depth(-end))), fit.vzSd / ms);
  if (!(kmh >= 10 && kmh <= 190) || share > 0.45) return null;
  const r = (v, k) => Math.round(v * k) / k;
  return {
    kmh: r(kmh, 10), mph: r(ms * 2.23694, 10), ms: r(ms, 100), dt: r(dt, 1000), dist: r(Math.abs(fit.depth(-end) - fit.depth(-first)), 100),
    method: "release", points: seen.length, errKmh: Math.max(1, Math.round(kmh * share)),
    trusted: dt >= BRIEF_S && share <= ROUGH_ERROR, brief: dt < BRIEF_S || share > ROUGH_ERROR,
  };
}

/** The video starts as the ball pitches: its speed off the pitch says roughly how fast it came. */
export function paceFromBounce(speeds) {
  if (!(speeds?.offPitchKmh > 0)) return null;
  const kmh = Math.round(speeds.offPitchKmh / KEPT);
  return kmh >= 10 && kmh <= 160 ? { kmh, mph: Math.round(kmh * 0.621371), ms: Math.round(kmh / 0.36) / 10, method: "bounce", errKmh: Math.round(kmh * 0.25), trusted: false, brief: true } : null;
}
