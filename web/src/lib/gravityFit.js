// gravityFit.js — world positions for a far, tiny ball from a calibrated camera.
//
// Past ~15 m a ball is only 2–4 px wide, so depth from its size is noise. With
// the camera measured from the stumps (stumpCalib.js) there is a better ruler:
// gravity. A ball in flight falls 9.81 m/s², and how many pixels that fall
// takes in the picture fixes how far away the ball is. So:
//   1. the bounce is on the ground, and a ground pixel has an exact world spot;
//   2. each piece of the path (delivery, after the bounce, the shot) is an arc
//      from a known point: only its 3 velocity numbers are unknown, and they
//      are fitted to every tracked pixel of that piece.
// Drag is ignored (a short arc of a slow ball); spin is ignored.

import { BALL_D, G, project, toWorld } from "./cricketMath.js";
import { groundDepth } from "./pitch.js";

const GV = [0, -G, 0];

/** World point on the camera ray through pixel (u, v) at camera depth zc. */
function rayPoint(u, v, zc, cam, t) {
  return toWorld({ t, u, v, d: (cam.f * BALL_D) / zc }, cam);
}

/** World spot of a ground pixel (ball resting on the ground), or null. */
export function groundPoint(p, cam) {
  const zc = groundDepth(p.v, cam, p.u);
  return zc ? rayPoint(p.u, p.v, zc, cam, p.t) : null;
}

const at = (P0, V, dt) => ({
  x: P0.x + V[0] * dt,
  y: P0.y + V[1] * dt + 0.5 * GV[1] * dt * dt,
  z: P0.z + V[2] * dt,
});

function residuals(P0, t0, V, pts, cam) {
  const r = [];
  for (const p of pts) {
    const q = project(at(P0, V, p.t - t0), cam);
    if (!q) { r.push(1e3, 1e3); continue; }
    r.push(q.u - p.u, q.v - p.v);
  }
  return r;
}

const sumSq = (r) => r.reduce((a, b) => a + b * b, 0);

/** Solve a 3x3 system (normal equations); null when singular. */
function solve3(A, b) {
  const [a, c, e] = A;
  const det = a[0] * (c[1] * e[2] - c[2] * e[1]) - a[1] * (c[0] * e[2] - c[2] * e[0]) + a[2] * (c[0] * e[1] - c[1] * e[0]);
  if (Math.abs(det) < 1e-12) return null;
  const col = (k) => A.map((row, i) => row.map((v, j) => (j === k ? b[i] : v)));
  const d3 = (M) => M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
    + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
  return [d3(col(0)) / det, d3(col(1)) / det, d3(col(2)) / det];
}

/**
 * Velocity at t0 of the arc from the known point P0 that best matches the
 * pixels. Several starts along the pitch, then Gauss–Newton (Levenberg damped).
 * @returns { V, rmsPx } or null
 */
export function fitArc(P0, t0, pts, cam, { starts } = {}) {
  if (!P0 || pts.length < 4) return null;
  const tries = starts || [-25, -15, -8, -3, 3, 8, 15, 25].flatMap((vz) => [[0, 2, vz], [0, -2, vz]]);
  let best = null;
  for (const s of tries) {
    let V = [...s], r = residuals(P0, t0, V, pts, cam), e = sumSq(r), lam = 1e-3;
    for (let it = 0; it < 60; it++) {
      const J = [0, 1, 2].map((k) => {
        const h = 1e-4, W = [...V]; W[k] += h;
        const r2 = residuals(P0, t0, W, pts, cam);
        return r2.map((v, i) => (v - r[i]) / h);
      });
      const A = [0, 1, 2].map((i) => [0, 1, 2].map((j) => J[i].reduce((a, v, n) => a + v * J[j][n], 0) * (i === j ? 1 + lam : 1)));
      const g = [0, 1, 2].map((i) => -J[i].reduce((a, v, n) => a + v * r[n], 0));
      const step = solve3(A, g);
      if (!step) break;
      const W = V.map((v, i) => v + step[i]);
      const r2 = residuals(P0, t0, W, pts, cam), e2 = sumSq(r2);
      if (e2 < e) {
        V = W; r = r2; lam = Math.max(1e-7, lam / 3);
        if (e - e2 < 1e-6 * e) { e = e2; break; }
        e = e2;
      } else lam *= 10;
      if (lam > 1e6) break;
    }
    if (!best || e < best.e) best = { V, e };
  }
  return best ? { V: best.V, rmsPx: Math.sqrt(best.e / Math.max(1, pts.length)) } : null;
}

/** Index of the bounce: the lowest point in the picture with a fall before and a rise after. */
export function pixelBounce(pts, { minSide = 4 } = {}) {
  let bi = -1;
  for (let i = minSide; i < pts.length - minSide; i++) {
    const before = pts[i].v - pts[i - minSide].v, after = pts[i].v - pts[i + minSide].v;
    if (before > 3 && after > 3 && (bi < 0 || pts[i].v > pts[bi].v)) bi = i;
  }
  return bi;
}

function quadFit(pts, key, t0) {
  // Least squares a + b·dt + c·dt² (dt = t − t0).
  const S = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], r = [0, 0, 0];
  for (const p of pts) {
    const dt = p.t - t0, f = [1, dt, dt * dt];
    for (let i = 0; i < 3; i++) { r[i] += f[i] * p[key]; for (let j = 0; j < 3; j++) S[i][j] += f[i] * f[j]; }
  }
  const c = solve3(S, r);
  return c ? (t) => c[0] + c[1] * (t - t0) + c[2] * (t - t0) ** 2 : null;
}

/**
 * The bounce between frames: where the falling curve and the rising curve
 * meet. From a low phone the ground is seen at a grazing angle, so a bounce
 * read one frame off (the ball still a few cm up) lands metres away.
 */
export function refineBounce(P, bi, k = 8) {
  const a = P.slice(Math.max(0, bi - k), bi), c = P.slice(bi + 1, bi + 1 + k);
  if (a.length < 4 || c.length < 4) return P[bi];
  const t0 = P[bi].t;
  const va = quadFit(a, "v", t0), vc = quadFit(c, "v", t0), ua = quadFit(a, "u", t0), uc = quadFit(c, "u", t0);
  if (!va || !vc || !ua || !uc) return P[bi];
  const lo = P[bi - 1].t, hi = P[bi + 1].t;
  let best = null;
  for (let i = 0; i <= 80; i++) {
    const t = lo + ((hi - lo) * i) / 80, gap = Math.abs(va(t) - vc(t));
    if (!best || gap < best.gap) best = { t, gap };
  }
  const t = best.t, v = t <= t0 ? va(t) : vc(t), u = t <= t0 ? ua(t) : uc(t);
  // Only trust the crossing when it is close to the lowest tracked point.
  if (best.gap > 6 || Math.abs(v - P[bi].v) > 12 || Math.abs(u - P[bi].u) > 12) return P[bi];
  return { ...P[bi], t, u, v };
}

/** How far the next points fit the arc; the first run of misses is where the bat (or the ground) changed it. */
function arcEnd(P0, t0, fit, pts, cam, tol) {
  for (let i = 0; i < pts.length; i++) {
    const r = residuals(P0, t0, fit.V, [pts[i]], cam);
    const r2 = i + 1 < pts.length ? residuals(P0, t0, fit.V, [pts[i + 1]], cam) : [0, 0];
    if (Math.hypot(r[0], r[1]) > tol && Math.hypot(r2[0], r2[1]) > tol) return i;
  }
  return pts.length;
}

/** Fit an arc from P0 to the points nearest it first, then add points (in the given order) while they fit. */
function growArc(P0, t0, ordered, cam, tol, { firstS = 0.3, maxMs = 50 } = {}) {
  // Start from ~0.3 s of points: over a shorter span gravity barely bends the
  // path, and the fit can run off to any speed.
  let n = Math.max(Math.min(ordered.length, 8), ordered.filter((p) => Math.abs(p.t - t0) <= firstS).length);
  let fit = fitArc(P0, t0, ordered.slice(0, n), cam);
  if (fit && Math.hypot(...fit.V) > maxMs) return { fit: null, pts: [] };
  while (fit && n < ordered.length) {
    const end = n + arcEnd(P0, t0, fit, ordered.slice(n), cam, tol);
    if (end === n) break;
    n = end;
    fit = fitArc(P0, t0, ordered.slice(0, n), cam);
  }
  return { fit, pts: ordered.slice(0, n) };
}

/**
 * World track for a stumps-calibrated camera: delivery, bounce, the ball after
 * the bounce and the shot, each piece an arc under gravity.
 * @param pts  pixel track sorted by time ({ t, u, v, d })
 * @param cam  calibrated camera (calibForClip / camForEnd with calibrated:"stumps")
 * @returns { ok:true, world:[{t,x,y,z,u,v,d}], bounce, contactT, parts:{ delivery, afterBounce, shot } } | { ok:false, reason }
 */
export function gravityTrack(pts, cam, { tolPx = 6, pitchLen = 20.12 } = {}) {
  if (!cam || cam.calibrated !== "stumps") return { ok: false, reason: "needs stumps calibration" };
  const P = [...pts].filter((p) => Number.isFinite(p.t) && Number.isFinite(p.u) && Number.isFinite(p.v)).sort((a, b) => a.t - b.t);
  const bi = pixelBounce(P);
  if (bi < 0) return { ok: false, reason: "no bounce in the track" };
  const b = refineBounce(P, bi), B = groundPoint(b, cam);
  if (!B) return { ok: false, reason: "bounce not on the ground" };
  B.y = 0.035; // ball centre one radius above the ground
  // A bounce off the pitch (behind the batter, past the bowler, metres wide) is not a delivery.
  if (!(B.z > -1 && B.z < pitchLen + 1 && Math.abs(B.x) < 3)) return { ok: false, reason: "bounce is not on the pitch" };

  // Delivery: the arc that ends at the bounce, grown backwards in time from
  // the bounce while the points still fit it (a joined-on piece of the
  // bowler's run-up or other noise before the release is left out).
  const back = growArc(B, b.t, P.slice(0, bi).reverse(), cam, tolPx);
  const pre = back.pts.reverse();
  const delivery = back.fit;
  if (!delivery || delivery.rmsPx > 2 * tolPx) return { ok: false, reason: "delivery does not fit a flight" };
  // It must come from the bowler's end, at a speed a bowler can bowl.
  const R = at(B, delivery.V, pre[0].t - b.t);
  const kmh = Math.hypot(...delivery.V) * 3.6;
  // (World: the batter's stumps at z = 0, the bowler's at z = pitchLen.)
  if (!(R.z > B.z + 2) || kmh < 20 || kmh > 170 || R.y < 0 || R.y > 3.5) {
    return { ok: false, reason: "delivery does not come from the bowler" };
  }

  // After the bounce: an arc from the bounce until it stops fitting (the bat).
  const rest = P.slice(bi + 1);
  const fwd = growArc(B, b.t, rest, cam, tolPx);
  const after = fwd.fit, n = fwd.pts.length;
  if (!after || after.rmsPx > 2 * tolPx) return { ok: false, reason: "ball after the bounce does not fit a flight" };

  const world = [];
  const add = (p, P0, t0, V, part) => world.push({ ...at(P0, V, p.t - t0), t: p.t, u: p.u, v: p.v, d: p.d, part });
  pre.forEach((p) => add(p, B, b.t, delivery.V, "delivery"));
  world.push({ x: B.x, y: B.y, z: B.z, t: b.t, u: b.u, v: b.v, d: b.d, part: "bounce" });
  rest.slice(0, n).forEach((p) => add(p, B, b.t, after.V, "afterBounce"));

  // The shot: from where the ball met the bat, an arc fitted to what follows.
  let shot = null, contactT = null;
  const tail = rest.slice(n);
  if (tail.length >= 5 && tail[tail.length - 1].t - tail[0].t >= 0.12) {
    const last = rest[n - 1];
    // Contact: halfway through the gap between the last arc point and the shot.
    contactT = (last.t + tail[0].t) / 2;
    const C = at(B, after.V, contactT - b.t);
    shot = fitArc(C, contactT, tail, cam);
    if (shot && shot.rmsPx <= 2 * tolPx) {
      world.push({ ...C, t: contactT, u: null, v: null, d: null, part: "contact" });
      tail.forEach((p) => add(p, C, contactT, shot.V, "shot"));
    } else shot = null;
  }
  const speed = (V) => Math.hypot(V[0], V[1], V[2]);
  return {
    ok: true,
    world,
    bounce: { t: b.t, x: B.x, z: B.z },
    contactT,
    parts: {
      delivery: { V: delivery.V, rmsPx: delivery.rmsPx, kmh: speed(delivery.V) * 3.6 },
      afterBounce: { V: after.V, rmsPx: after.rmsPx },
      shot: shot ? { V: shot.V, rmsPx: shot.rmsPx, kmh: speed(shot.V) * 3.6 } : null,
    },
  };
}
