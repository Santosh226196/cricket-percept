// flightFit.js — one physical flight through everything the camera saw.
// Pure: no DOM, no React.
//
// Ball size alone is a poor ruler for speed: a few pixels of blur turn a ball
// popped straight up into a 130 km/h drive. Its position in the picture is
// measured far better, and it also knows about depth: a ball flying at the
// camera has to spread away from the middle of the picture faster and faster.
// So one flight (gravity and air drag, six unknowns) is fitted to the picture
// path and the size together, starting where the bat was.
import { BALL_R, G } from "./cricketMath.js";
import { solve } from "./depth.js";

const STEP = 1 / 240;
const SIZE_SD = 0.1;        // one size reading, as a share of the size
const SCALE_SD = 0.08;      // every size off by the same share (soft edge, ball make)
const CONTACT_SD = 0.6;     // the bat meets the ball this near the batter (m)
const SPEED_SD = 25;        // no shot is ruled out, only the absurd (m/s)
// Seen for a few frames only: their sizes are little to go by, the picture and the ground are more.
const BRIEF = { least: 2, sizeSd: 0.25, speedSd: 20 };
const huber = (r) => (Math.abs(r) <= 2 ? r : Math.sign(r) * Math.sqrt(4 * Math.abs(r) - 4));

/**
 * How far off the direction (degrees) and speed (share) may be. Along the view
 * the speed is known worst, so that error is what turns the shot.
 */
export function flightErrors({ vx, vz, vzSd, speed } = {}) {
  const flat = vx * vx + vz * vz;
  if (!(flat > 0) || !Number.isFinite(vzSd) || !(speed > 0)) return null;
  return { angleDeg: Math.min(30, ((Math.abs(vx) * vzSd) / flat) * (180 / Math.PI)), speed: Math.min(0.4, (Math.abs(vz) * vzSd) / (speed * speed)) };
}

/** Camera-frame flight (x right, y down, z away) at the given times after the hit.
 *  ground: { height, sin, cos } of the camera; the ball then bounces low instead of falling through it. */
function fly([x, y, z, vx, vy, vz], times, gy, gz, drag, ground = null) {
  const out = [];
  let t = 0;
  out.landT = null;
  for (const at of times) {
    while (t < at - 1e-9) {
      const h = Math.min(STEP, at - t), k = drag * Math.hypot(vx, vy, vz);
      const ax = -k * vx, ay = gy - k * vy, az = gz - k * vz;
      x += vx * h + (ax * h * h) / 2; y += vy * h + (ay * h * h) / 2; z += vz * h + (az * h * h) / 2;
      vx += ax * h; vy += ay * h; vz += az * h;
      t += h;
      if (ground) {
        const under = BALL_R - (ground.height - y * ground.cos - z * ground.sin);
        if (under > 0) {
          const down = vy * ground.cos + vz * ground.sin;
          y -= under * ground.cos; z -= under * ground.sin;
          if (down > 0) { vy -= 1.5 * down * ground.cos; vz -= 1.5 * down * ground.sin; }
          out.landT ??= t;
        }
      }
    }
    out.push([x, y, z]);
  }
  return out;
}

/**
 * @param pts   ball positions after contact, in the air: [{ t, u, v, d }]
 * @param cam   { f, cx, cy, tiltDeg }
 * @param opts  { t0: contact time, z0: distance of the batter (m), ballD: ball diameter (m), drag }
 *              z0Sd: how well z0 is known (m); to: { t, z, sd } a second distance that is known
 *              brief: { u, v } where the bat met it, for a shot seen for two to five frames only
 * @returns {{ depth:(t)=>number, vz:number, vzSd:number, speed:number, rmsPx:number }|null}
 *          depth is metres from the camera; vz > 0 flies away from it.
 */
export function fitFlight(pts, cam, { t0, z0, ballD, drag, brief = null, z0Sd = CONTACT_SD, to = null }) {
  const list = (pts || []).filter((p) => p.t > t0 && p.d > 0);
  if (list.length < (brief ? BRIEF.least : 6) || !(z0 > 1) || !(cam?.f > 0)) return null;
  const { f, cx, cy } = cam, th = ((cam.tiltDeg || 0) * Math.PI) / 180;
  const gy = G * Math.cos(th), gz = G * Math.sin(th);
  const ts = list.map((p) => p.t - t0), pxSd = Math.max(1.5, f / 750);
  const ground = brief && cam.height > 0 ? { height: cam.height, sin: Math.sin(th), cos: Math.cos(th) } : null;
  const sizeSd = brief ? BRIEF.sizeSd : SIZE_SD, speedSd = brief ? BRIEF.speedSd : SPEED_SD;
  const first = brief ? { ...brief, t: t0 } : list[0], last = list[list.length - 1], span = last.t - first.t;
  const X = (p) => ((p.u - cx) / f) * z0, Y = (p) => ((p.v - cy) / f) * z0;
  const residuals = (q) => {
    const path = fly(q, ts, gy, gz, drag, ground), out = [];
    for (let i = 0; i < list.length; i++) {
      const [x, y, z] = path[i];
      if (!(z > 0.4)) return null;
      out.push(huber((cx + (f * x) / z - list[i].u) / pxSd), huber((cy + (f * y) / z - list[i].v) / pxSd),
        huber((Math.log((f * ballD) / z) + q[6] - Math.log(list[i].d)) / sizeSd));
    }
    // Where the bat met it is known to a few pixels, from the lines in and out.
    if (brief) out.push((cx + (f * q[0]) / q[2] - brief.u) / (3 * pxSd), (cy + (f * q[1]) / q[2] - brief.v) / (3 * pxSd));
    if (to) out.push((fly(q, [to.t - t0], gy, gz, drag, ground)[0][2] - to.z) / to.sd);
    out.push((q[2] - z0) / z0Sd, q[3] / speedSd, q[4] / speedSd, q[5] / speedSd, q[6] / SCALE_SD);
    return out;
  };
  const cost = (r) => r.reduce((a, v) => a + v * v, 0);
  const normal = (q, r) => {
    const J = q.map((v, k) => {
      const e = k === 6 ? 1e-4 : 1e-3, r2 = residuals(q.map((c, j) => (j === k ? c + e : c)));
      return r2 ? r2.map((v2, i) => (v2 - r[i]) / e) : null;
    });
    if (J.some((c) => !c)) return null;
    return { A: J.map((a) => J.map((b) => a.reduce((s, v, i) => s + v * b[i], 0))), g: J.map((a) => a.reduce((s, v, i) => s + v * r[i], 0)) };
  };
  let best = null;
  // Towards the camera and away from it can both look right at first: try both.
  for (const start of [0, -12, 12]) {
    let q = [X(first), Y(first), z0, (X(last) - X(first)) / span, (Y(last) - Y(first)) / span, start, 0];
    let r = residuals(q), lam = 1e-2;
    if (!r) continue;
    for (let it = 0; it < 40; it++) {
      const n = normal(q, r);
      if (!n) break;
      const s = solve(n.A.map((row, i) => row.map((v, j) => (i === j ? v * (1 + lam) + 1e-9 : v))), n.g);
      if (!s) break;
      const q2 = q.map((v, i) => v - s[i]), r2 = residuals(q2);
      if (r2 && cost(r2) < cost(r)) {
        const gain = cost(r) - cost(r2);
        q = q2; r = r2; lam = Math.max(1e-6, lam / 5);
        if (gain < 1e-4) break;
      } else if ((lam *= 5) > 1e6) break;
    }
    if (!best || cost(r) < cost(best.r)) best = { q, r };
  }
  if (!best) return null;
  const { q, r } = best;
  const path = fly(q, ts, gy, gz, drag, ground);
  const off = path.map(([x, y, z], i) => Math.hypot(cx + (f * x) / z - list[i].u, cy + (f * y) / z - list[i].v)).sort((a, b) => a - b);
  // The typical miss, so one stray position does not condemn a good flight.
  const rmsPx = off[Math.floor(off.length / 2)];
  const n = normal(q, r), unit = n && solve(n.A, [0, 0, 0, 0, 0, 1, 0]);
  return {
    depth: (t) => fly(q, [Math.max(0, t - t0)], gy, gz, drag, ground)[0][2],
    landT: path.landT == null ? null : t0 + path.landT,
    // The fitted flight in the picture: { t, u, v, z }.
    seen: (times) => fly(q, times.map((t) => Math.max(0, t - t0)), gy, gz, drag, ground)
      .map(([x, y, z], i) => ({ t: times[i], u: cx + (f * x) / z, v: cy + (f * y) / z, z })),
    vx: q[3], vz: q[5], vzSd: unit ? Math.sqrt(Math.max(0, unit[5])) : Infinity, speed: Math.hypot(q[3], q[4], q[5]), rmsPx, okPx: rmsPx <= 2.5 * pxSd,
  };
}
