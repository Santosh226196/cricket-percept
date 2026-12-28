// angles.js — bowling and batting angles from a tracked ball. Pure and testable.
//
// World frame (see pitch.js): batter's stumps at z = 0, bowler's end at z = pitch
// length, y up from the ground, x lateral. relativeX() makes + = off side for
// either batting hand, so every angle reads the same for right/left-handers.
import { BALL_R, G, STUMP_W } from "./cricketMath.js";
import { relativeX } from "./pitch.js";
import { heightBand } from "./batterMotion.js";

export const STUMP_H = 0.711;                    // 28 in
const DEG = 180 / Math.PI;
const r1 = (n) => (Number.isFinite(n) ? Math.round(n * 10) / 10 : null);
const r2 = (n) => (Number.isFinite(n) ? Math.round(n * 100) / 100 : null);
const finite = (p) => p && Number.isFinite(p.t) && Number.isFinite(p.x) && Number.isFinite(p.y) && Number.isFinite(p.z);

/** Least-squares line v = a + b t. */
function linfit(ts, vs) {
  const n = ts.length;
  const mt = ts.reduce((a, b) => a + b, 0) / n;
  const mv = vs.reduce((a, b) => a + b, 0) / n;
  let num = 0, den = 0;
  for (let i = 0; i < n; i++) { num += (ts[i] - mt) * (vs[i] - mv); den += (ts[i] - mt) ** 2; }
  const b = den > 1e-12 ? num / den : 0;
  return { a: mv - b * mt, b };
}

/** Velocity (m/s) of a short run of points, gravity removed from y. Times are relative to pts[0]. */
function velocity(pts) {
  if (!pts || pts.length < 3) return null;
  const t0 = pts[0].t;
  const ts = pts.map((p) => p.t - t0);
  if (ts[ts.length - 1] <= 0) return null;
  const fx = linfit(ts, pts.map((p) => p.x));
  const fz = linfit(ts, pts.map((p) => p.z));
  const fy = linfit(ts, pts.map((p, i) => p.y + 0.5 * G * ts[i] ** 2));
  return { x: fx.a, y: fy.a, z: fz.a, vx: fx.b, vy: fy.b, vz: fz.b, t0 };
}

const sideOf = (cm, tol = 2) => (Math.abs(cm) <= tol ? "" : cm > 0 ? " off side" : " leg side");

export const CREASE_Z = 1.22;                    // popping crease, 4 ft in front of the stumps

/** Ball position when the post-bounce flight reaches depth z (ball-tracking projection). */
export function predictAt(post, z, hand = "right") {
  const v = velocity(post);
  if (!v || v.vz >= -0.5) return null;            // not travelling toward the stumps
  const t = (z - v.z) / v.vz;
  if (!(t > -0.05 && t < 1.5)) return null;
  const x = relativeX(v.x + v.vx * t, hand);
  const y = v.y + v.vy * t - 0.5 * G * t * t;
  return { xr: r2(x), y: r2(Math.max(0, y)) };
}

/**
 * Wicket-zone verdict, DRS style. The ball's centre inside the stumps (width
 * and bail height) is "Hitting"; only clipping them (centre outside, but within
 * one ball radius) is "Umpire's call"; anything else is "Missing".
 */
export function wicketZone(xr, y) {
  if (!Number.isFinite(xr) || !Number.isFinite(y)) return null;
  const halfW = STUMP_W / 2;
  const insideW = Math.abs(xr) <= halfW, insideH = y <= STUMP_H;
  const touchW = Math.abs(xr) <= halfW + BALL_R, touchH = y <= STUMP_H + BALL_R;
  if (insideW && insideH) return "Hitting";
  if (touchW && touchH) return "Umpire's call";
  return "Missing";
}

/** Where the post-bounce ball would reach the stumps (ball-tracking style). */
function predictStumps(post, hand) {
  const at = predictAt(post, 0, hand);
  if (!at) return null;
  const { xr: x, y } = at;
  const wickets = wicketZone(x, y);
  let verdict;
  if (y > STUMP_H + BALL_R) verdict = "Going over the stumps";
  else if (wickets !== "Missing") {
    const where = Math.abs(x) <= STUMP_W / 6 ? "middle" : x > 0 ? "off" : "leg";
    verdict = wickets === "Hitting" ? `Hitting ${where} stump` : `Clipping ${where} stump`;
  } else verdict = x > 0 ? "Missing off stump" : "Missing leg stump";
  return { xr: x, y, verdict, wickets, hitting: wickets !== "Missing" };
}

/**
 * Bowling angles for one delivery.
 * @param bowl  bowlReport() result (needs bounce + release)
 * @param world full tracked points
 * @param opts.contactT  bat contact time; post-bounce flight stops there
 */
export function bowlingAngles(bowl, world, { hand = "right", contactT = null } = {}) {
  if (!bowl?.bounce || !Array.isArray(world)) return null;
  const pts = world.filter(finite);
  const b = bowl.bounce;
  const release = pts[0];
  if (!release) return null;
  const pre = pts.filter((p) => p.t < b.t);
  const post = pts.filter((p) => p.t > b.t + 0.005 && (contactT == null || p.t < contactT));

  const relX0 = relativeX(release.x, hand);
  const relXb = relativeX(b.x, hand);
  const dz = release.z - b.z;
  const dx = relXb - relX0;
  const horiz = Math.hypot(dz, dx);

  // Average descent from the hand to the pitch, and the steeper angle the ball
  // actually arrives at (from the last part of the flight before the bounce).
  const releaseDeg = horiz > 0.5 ? Math.atan2(release.y - b.y, horiz) * DEG : null;
  const vin = velocity(pre.slice(-6));
  const entryDeg = vin ? Math.atan2(-(vin.vy - G * (pre[pre.length - 1].t - vin.t0)), Math.hypot(vin.vx, vin.vz)) * DEG : null;
  const vout = velocity(post.slice(0, 6));
  const bounceDeg = vout ? Math.atan2(vout.vy, Math.hypot(vout.vx, vout.vz)) * DEG : null;

  // Horizontal angle across the pitch: + = angled toward off, - = angled into the pads.
  const approachDeg = dz > 0.5 ? Math.atan2(dx, dz) * DEG : null;
  let deviationDeg = null;
  if (vin && vout && vin.vz < 0 && vout.vz < 0) {
    const hIn = Math.atan2(relativeX(vin.vx, hand), -vin.vz) * DEG;
    const hOut = Math.atan2(relativeX(vout.vx, hand), -vout.vz) * DEG;
    deviationDeg = hOut - hIn;
  }
  // A full toss has no way up from the pitch: its last stretch in the air, once it got as far as the batter, does.
  const observed = b.method !== "projected", last = pre[pre.length - 1];
  const near = !observed && last?.z < 3.5 ? pre.filter((p) => p.z > CREASE_Z && (contactT == null || p.t < contactT)).slice(-8) : post.slice(0, 8);
  const stumps = predictStumps(near, hand);
  // Pitched past the crease: it crossed it on the way down.
  const crease = predictAt(observed && b.z < CREASE_Z ? pre.slice(-8) : near, CREASE_Z, hand);
  // Impact: the real point where the bat (or pad) met the ball, else the crease crossing.
  const hit = contactT != null ? pts.find((p) => p.t >= contactT) : null;
  const impact = hit
    ? { xr: r2(relativeX(hit.x, hand)), y: r2(hit.y), z: r2(hit.z), source: "contact" }
    : crease ? { ...crease, z: CREASE_Z, source: "crease" } : null;

  const score = (pre.length >= 8 ? 2 : pre.length >= 5 ? 1 : 0) + (post.length >= 4 ? 1 : 0) + (observed ? 1 : 0);
  const confidence = score >= 4 ? "High" : score >= 2 ? "Medium" : "Low";

  const releaseCm = Math.round(relX0 * 100);
  const devLabel = deviationDeg == null ? null
    : Math.abs(deviationDeg) < 0.5 ? "Held its line"
      : `${Math.abs(deviationDeg).toFixed(1)}° toward ${deviationDeg > 0 ? "off" : "leg"}`;
  const approachLabel = approachDeg == null ? null
    : Math.abs(approachDeg) < 0.4 ? "Straight down the pitch"
      : approachDeg > 0 ? "Angled across, toward off" : "Angled in, toward the pads";

  return {
    releaseHeightM: r2(release.y),
    releaseCm,
    releaseSide: `${Math.abs(releaseCm)} cm${sideOf(releaseCm) || " (in line with middle)"}`,
    releaseDeg: r1(releaseDeg),
    entryDeg: r1(entryDeg),
    bounceDeg: r1(bounceDeg),
    approachDeg: r1(approachDeg),
    approachLabel,
    deviationDeg: r1(deviationDeg),
    deviationLabel: devLabel,
    stumps,
    crease,
    impact,
    contactT: Number.isFinite(contactT) ? Math.round(contactT * 1000) / 1000 : null,   // same clock as the track
    confidence,
    frames: { pre: pre.length, post: post.length, bounce: observed ? "observed" : "projected" },
    // Key points for the diagrams; kept so logged balls still draw after reload.
    points: {
      release: { z: r2(release.z), y: r2(release.y), xr: r2(relX0) },
      bounce: { z: r2(b.z), xr: r2(relXb), t: r2(b.t - release.t) },
    },
  };
}

const shotPlane = (deg) => (deg < 5 ? "Along the ground" : deg < 18 ? "Uppish" : deg < 45 ? "Lofted" : "Skied");

/**
 * Batting angles for one shot.
 * @param shot shotReport() result
 * @param post tracked points from bat contact onward
 */
export function battingAngles(shot, post, hand = "right") {
  if (!shot?.direction) return null;
  const first = Array.isArray(post) ? post.find(finite) : null;
  const launchDeg = shot.launchAngle;
  const shotDeg = shot.direction.angleDeg;
  const contactZ = first?.z;
  // Ball height at the hit: the first tracked point after contact and the
  // fitted launch height agree when tracking is clean; use their mean, and the
  // one in a playable range when only one is.
  const hs = [first?.y, shot.launch?.y].filter((y) => Number.isFinite(y) && y > -0.2 && y < 3);
  const contactH = hs.length ? Math.max(0.04, hs.reduce((a, b) => a + b, 0) / hs.length) : null;
  // A ball met well in front of the stumps needs a step to it. One met near them says nothing
  // about the feet, and with one camera the batter is assumed to stand there.
  const foot = !Number.isFinite(contactZ) ? null
    : contactZ > 2.8 ? "Down the track" : contactZ >= 1.7 ? "Front foot" : null;
  const rms = shot.rms ?? shot.launch?.rms;
  const n = Array.isArray(post) ? post.length : 0;
  const confidence = n >= 10 && (rms ?? 1) < 0.25 ? "High" : n >= 5 && (rms ?? 1) < 0.6 ? "Medium" : "Low";
  return {
    shotDeg: r1(shotDeg),
    shotSide: shot.direction.side,
    region: shot.direction.region,
    launchDeg: r1(launchDeg),
    plane: Number.isFinite(launchDeg) ? shotPlane(launchDeg) : null,
    contactHeightM: r2(contactH),
    contactBand: heightBand(contactH),
    contactXr: first ? r2(relativeX(first.x, hand)) : null,
    contactFromStumpsM: Number.isFinite(contactZ) ? r2(contactZ) : null,
    foot,
    maxHeightM: r1(shot.maxHeight),
    hangS: r2(shot.flightTime),
    confidence,
  };
}
