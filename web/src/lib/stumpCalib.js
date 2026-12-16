// stumpCalib.js — camera calibration from the two sets of stumps.
//
// The user taps the top and the base of the middle stump at both ends on one
// frame (4 taps). Stumps are 0.711 m tall and 20.12 m apart, so those 4 pixels
// fix the phone completely: zoom (focal length), distance behind the near
// stumps, height, downward tilt, and how far it sits off the pitch line,
// turned or not held level. Without this, depth comes only from ball size,
// which is noisy past ~20 m. This is how one-phone systems get accurate
// length, line and carry.

import { PITCH_M, project } from "./cricketMath.js";
import { STUMP_H } from "./angles.js";

export const TAP_ORDER = [
  { key: "batterTop", label: "Top of the batter's middle stump" },
  { key: "batterBase", label: "Base of the batter's middle stump" },
  { key: "bowlerTop", label: "Top of the bowler's middle stump" },
  { key: "bowlerBase", label: "Base of the bowler's middle stump" },
];

const DEG = Math.PI / 180;
const ok = (p) => p && Number.isFinite(p.u) && Number.isFinite(p.v);
const dist = (a, b) => Math.hypot(a.u - b.u, a.v - b.v);

/** Solve A x = b (small dense system) by Gaussian elimination with pivoting. */
function solve(A, b) {
  const n = b.length, M = A.map((r, i) => [...r, b[i]]);
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
    if (Math.abs(M[p][c]) < 1e-12) return null;
    [M[c], M[p]] = [M[p], M[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const k = M[r][c] / M[c][c];
      for (let j = c; j <= n; j++) M[r][j] -= k * M[c][j];
    }
  }
  return M.map((r, i) => r[n] / r[i]);
}

/**
 * @param taps   { batterTop, batterBase, bowlerTop, bowlerBase } pixels { u, v }
 * @param opts   { width, height, pitchLen }
 * @returns { ok:true, cam, end, distanceM, rmsPx, checks, width, height } | { ok:false, reason }
 */
export function calibrateFromStumps(taps = {}, { width, height, pitchLen = PITCH_M } = {}) {
  if (!(width > 0 && height > 0)) return { ok: false, reason: "No frame size." };
  if (!TAP_ORDER.every(({ key }) => ok(taps[key]))) return { ok: false, reason: "Tap all four points: top and base of the middle stump at both ends." };
  const hBat = dist(taps.batterTop, taps.batterBase), hBowl = dist(taps.bowlerTop, taps.bowlerBase);
  if (taps.batterTop.v >= taps.batterBase.v || taps.bowlerTop.v >= taps.bowlerBase.v) {
    return { ok: false, reason: "The top of a stump must be above its base. Tap the top first, then the base." };
  }
  if (hBat < 4 || hBowl < 4) return { ok: false, reason: "A stump is only a few pixels tall. Zoom in on the frame or move the phone closer." };
  // The bigger set is nearer the phone.
  const nearIsBowler = hBowl > hBat;
  const hn = Math.max(hBat, hBowl), hf = Math.min(hBat, hBowl);
  const k = hn / hf;
  if (k < 1.04) {
    return { ok: false, reason: "Both sets of stumps look the same size, so the phone is side-on or very far away. Film from behind the stumps, in line with the pitch." };
  }
  const L = pitchLen, cx = width / 2, cy = height / 2;
  const facing = nearIsBowler ? -1 : 1;
  const near = nearIsBowler ? { top: taps.bowlerTop, base: taps.bowlerBase } : { top: taps.batterTop, base: taps.batterBase };
  const world = [
    [taps.batterTop, { x: 0, y: STUMP_H, z: 0 }],
    [taps.batterBase, { x: 0, y: 0, z: 0 }],
    [taps.bowlerTop, { x: 0, y: STUMP_H, z: L }],
    [taps.bowlerBase, { x: 0, y: 0, z: L }],
  ];

  // Start: distance from the size ratio, zoom from the near stump, roll from
  // how the stumps lean, tilt from where the near base sits.
  const D0 = L / (k - 1);
  const f0 = (hn * D0) / STUMP_H;
  const lean = (s) => Math.atan2(s.top.u - s.base.u, s.base.v - s.top.v);
  const far = nearIsBowler ? { top: taps.batterTop, base: taps.batterBase } : { top: taps.bowlerTop, base: taps.bowlerBase };
  // Upright stumps lean together (only the phone's roll tilts them). One leaning
  // on its own is a mis-tap, whatever camera could be fitted to it.
  const leanGap = Math.abs(lean(near) - lean(far)) / DEG;
  if (leanGap > 6) {
    return { ok: false, reason: `The two stumps lean ${leanGap.toFixed(0)}° apart, so a tap is off. Tap the very top and the very base of each middle stump.` };
  }
  const roll0 = ((lean(near) + lean(far)) / 2) / DEG;
  const H0 = 1.5;
  const tilt0 = (Math.atan(H0 / D0) - Math.atan((near.base.v - cy) / f0)) / DEG;
  // p = [ln f, tiltDeg, height, D, x0, yawDeg, rollDeg]
  const camOf = (p) => ({
    f: Math.exp(p[0]), tiltDeg: p[1], height: p[2], x0: p[4], yawDeg: p[5], rollDeg: p[6],
    facing, z0: nearIsBowler ? L + p[3] : -p[3], cx, cy,
  });
  const resid = (p) => {
    const cam = camOf(p), r = [];
    for (const [px, w] of world) {
      const q = project(w, cam);
      if (!q) { r.push(1e4, 1e4); continue; }
      r.push(q.u - px.u, q.v - px.v);
    }
    // Weak pulls toward a phone in line and level: only to settle what the
    // 4 points leave loose, never to move a real off-line phone.
    r.push(p[4] * 0.05, p[5] * 0.02, p[6] * 0.02);
    return r;
  };
  const sq = (r) => r.reduce((a, b) => a + b * b, 0);

  let p = [Math.log(f0), tilt0, H0, D0, 0, 0, roll0];
  let r = resid(p), cost = sq(r), lambda = 1e-3;
  const steps = [1e-4, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3, 1e-3];
  for (let it = 0; it < 200; it++) {
    const J = steps.map((h, j) => {
      const q = [...p]; q[j] += h;
      return resid(q).map((v, i) => (v - r[i]) / h);
    });
    const n = p.length;
    const A = Array.from({ length: n }, (_, a) => Array.from({ length: n }, (_, b) => J[a].reduce((s, v, i) => s + v * J[b][i], 0)));
    const g = Array.from({ length: n }, (_, a) => J[a].reduce((s, v, i) => s + v * r[i], 0));
    let improved = false;
    for (let tries = 0; tries < 10; tries++) {
      const Al = A.map((row, i) => row.map((v, j) => (i === j ? v * (1 + lambda) + 1e-9 : v)));
      const d = solve(Al, g.map((v) => -v));
      if (!d) { lambda *= 10; continue; }
      const q = p.map((v, i) => v + d[i]);
      if (q[3] <= 0.2 || q[2] <= 0.05) { lambda *= 10; continue; }
      const rq = resid(q), cq = sq(rq);
      if (cq < cost) {
        const gain = cost - cq;
        p = q; r = rq; cost = cq; lambda = Math.max(1e-7, lambda / 3); improved = true;
        if (gain < 1e-9) it = 1e9;
        break;
      }
      lambda *= 10;
    }
    if (!improved) break;
  }

  const cam = { ...camOf(p), calibrated: "stumps" };
  const rmsPx = Math.sqrt(r.slice(0, 8).reduce((a, b) => a + b * b, 0) / 8);
  const distanceM = p[3];
  // How far 1 px of finger error (on each of the 4 taps) can move the distance.
  // The far stump is the weak point: few pixels tall when the phone is far back.
  const distErrM = distanceM * (k / (k - 1)) * Math.hypot(Math.SQRT2 / hf, Math.SQRT2 / hn);

  const checks = [];
  const add = (level, label, detail) => checks.push({ level, label, detail });
  if (rmsPx > Math.max(3, height * 0.006)) add("bad", "Taps don't match real stumps", `They are ${rmsPx.toFixed(1)} px off a real camera. Tap again: the very top and the very base of each middle stump.`);
  if (!(cam.f > 200 && cam.f < 40000) || !(distanceM > 0.5 && distanceM < 120) || !(cam.height > 0.1 && cam.height < 15)) {
    add("bad", "Camera position not believable", "Check that you tapped the right stumps in the right order.");
  }
  if (Math.abs(cam.x0) > 1.5) add("warn", "Phone off the pitch line", `${Math.abs(cam.x0).toFixed(1)} m to one side. Directions are corrected, but in line with the stumps is most accurate.`);
  if (Math.abs(cam.rollDeg) > 15) add("bad", "Phone tilted sideways", `${Math.abs(cam.rollDeg).toFixed(0)}°. Hold it level (landscape) and tap again.`);
  else if (Math.abs(cam.rollDeg) > 4) add("warn", "Phone not level", `Tilted ${Math.abs(cam.rollDeg).toFixed(0)}° sideways. Corrected, but level is best.`);
  if (distanceM > 25) add("warn", "Phone far behind the stumps", `${distanceM.toFixed(0)} m. The ball will be small; 5–12 m is best.`);
  if (hf < 15) add("warn", "Far stumps very small", `Only ${hf.toFixed(0)} px tall. Zoom the frame in while tapping, or film closer.`);
  if (distErrM != null && distErrM > 1.5) add("warn", "Distance uncertain", `One pixel of tap error moves the phone ±${distErrM.toFixed(1)} m. Tap carefully, zoomed in.`);
  const okAll = !checks.some((c) => c.level === "bad");
  return {
    ok: okAll,
    reason: okAll ? null : checks.find((c) => c.level === "bad").detail,
    cam, end: nearIsBowler ? "bowler" : "batter", distanceM, rmsPx, distErrM, checks, width, height,
    summary: `Phone ${distanceM.toFixed(1)} m behind the ${nearIsBowler ? "bowler's" : "batter's"} stumps, ${cam.height.toFixed(1)} m high, tilted ${cam.tiltDeg.toFixed(0)}° down`,
  };
}

/**
 * The calibrated camera for a clip of size w × h. Same aspect: scale the zoom.
 * A clip of another shape (portrait vs landscape) or from another session needs
 * a new calibration, so null.
 */
export function calibForClip(calib, w, h) {
  if (!calib?.ok || !calib.cam || !(w > 0 && h > 0)) return null;
  const s = w / calib.width;
  if (Math.abs(h / calib.height - s) > 0.02 * s) return null;
  return { ...calib.cam, f: calib.cam.f * s, cx: w / 2, cy: h / 2 };
}
