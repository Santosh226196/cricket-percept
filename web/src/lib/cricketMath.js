// cricketMath.js — pure functions, no React. Unit-test these first.

export const PITCH_M = 20.12;      // stump to stump
export const BALL_D = 0.0713;      // cricket ball diameter (m) ~ 71.3 mm
export const BALL_R = BALL_D / 2;
export const STUMP_W = 0.2286;     // 9 inches
export const G = 9.81;
export const DRAG_K = 0.006;             // 0.5*rho*Cd*A/m for a cricket ball (1/m)

/* ───────────── BOWLER: speed ─────────────
   Ball covers the pitch between release and the batting crease.
   release / arrival = { t: seconds }                                */
const num = (v) => (Number.isFinite(v) ? v : null);
const clampNum = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export function bowlerSpeed(release, arrival, pitchLen = PITCH_M) {
  const dt = arrival.t - release.t;
  if (dt <= 0) return null;
  const z0 = num(release.z), z1 = num(arrival.z);
  const moved = z0 != null && z1 != null ? Math.abs(z0 - z1) : 0;
  // Use the measured world distance when available. Dividing the whole pitch
  // by a short clip is what made speeds read far too high.
  const dist = moved > 1 ? clampNum(moved, pitchLen * .4, pitchLen * 1.2) : pitchLen;
  const ms = dist / dt;
  return { kmh: ms * 3.6, mph: ms * 2.23694, ms, dt, dist };
}

/**
 * Pace from a world-space track ({t, x, y, z}, sorted or unsorted).
 * The clip rarely covers the whole pitch, so we fit z(t), project to the
 * batting crease, and divide the release-to-crease distance by that time.
 * Never assume the tracked segment is the entire pitch.
 */
export function bowlSpeed(points, { pitchLen = PITCH_M, creaseZ = 1.22 } = {}) {
  if (!Array.isArray(points)) return null;
  const pts = points
    .filter((p) => p && num(p.t) != null && num(p.z) != null)
    .sort((a, b) => a.t - b.t);
  if (pts.length < 3) return null;
  const t0 = pts[0].t;
  const rel = pts.map((p) => ({ t: p.t - t0, z: p.z }));
  const target = clampNum(creaseZ, 0, Math.max(0, pts[0].z - 1));
  if (target >= pts[0].z - .5) return null;

  let dt = null, method = "projected";
  // Prefer an actually observed crease crossing (linear interpolation).
  for (let i = 1; i < rel.length; i++) {
    if (rel[i].z <= target && rel[i - 1].z > target) {
      const span = rel[i - 1].z - rel[i].z;
      dt = rel[i - 1].t + (span ? ((rel[i - 1].z - target) / span) * (rel[i].t - rel[i - 1].t) : rel[i].t - rel[i - 1].t);
      method = "observed";
      break;
    }
  }
  if (dt == null) {
    const { a, b } = linfit(rel.map((p) => p.t), rel.map((p) => p.z));
    if (b < -.05) dt = (target - a) / b;
  }
  if (dt == null || !Number.isFinite(dt) || dt <= .01 || dt > 3) return null;
  const dist = clampNum(pts[0].z - target, pitchLen * .4, pitchLen * 1.2);
  const ms = dist / dt;
  const kmh = ms * 3.6;
  return {
    kmh: Math.round(kmh * 10) / 10, mph: Math.round(ms * 2.23694 * 10) / 10,
    ms: Math.round(ms * 100) / 100, dt: Math.round(dt * 1000) / 1000,
    dist: Math.round(dist * 100) / 100, method, points: pts.length,
    trusted: kmh >= 30 && kmh <= 190 && pts.length >= 6,
  };
}

/* ───────────── Camera calibration ───────────── */
// focal length (px) from a known-size object at a known distance
export const focalFromStumps = (stumpWidthPx, distM) => (stumpWidthPx * distM) / STUMP_W;
// focal length (px) from diagonal field of view (phone main lens ~ 69°)
export const focalFromFov = (w, h, diagFovDeg = 69) =>
  Math.hypot(w, h) / 2 / Math.tan((diagFovDeg * Math.PI) / 360);

/* mark = { t, u, v, d }  → pixel centre (u,v), ball diameter in px
   cam  = { f, cx, cy, height, tiltDeg, z0, facing, x0?, yawDeg?, rollDeg? }
   World: origin = batter's stumps (ground), +z toward bowler, y up.
   facing = -1 camera behind bowler looking at batter, +1 behind batter.
   x0, yawDeg, rollDeg come from stump calibration (stumpCalib.js): the phone
   off the pitch line, turned left/right, or not held level. All default 0. */

/** Pixel with the phone's roll removed (as if it were held level). */
export function unroll(u, v, cam) {
  const r = ((cam.rollDeg || 0) * Math.PI) / 180;
  if (!r) return { u, v };
  const du = u - cam.cx, dv = v - cam.cy, c = Math.cos(r), s = Math.sin(r);
  return { u: cam.cx + du * c + dv * s, v: cam.cy - du * s + dv * c };
}

export function toWorld(mark, cam) {
  const { u, v } = unroll(mark.u, mark.v, cam);
  const zc = (cam.f * BALL_D) / mark.d;            // depth from ball size
  const xc = ((u - cam.cx) * zc) / cam.f;
  const yc = ((cam.cy - v) * zc) / cam.f;
  const th = (cam.tiltDeg * Math.PI) / 180;
  const fwd = yc * Math.sin(th) + zc * Math.cos(th);
  const ps = ((cam.yawDeg || 0) * Math.PI) / 180;
  const xh = xc * Math.cos(ps) + fwd * Math.sin(ps);
  const fh = -xc * Math.sin(ps) + fwd * Math.cos(ps);
  return {
    t: mark.t,
    x: (cam.x0 || 0) + cam.facing * xh,
    y: cam.height + yc * Math.cos(th) - zc * Math.sin(th),
    z: cam.z0 + cam.facing * fh,
  };
}

/** World point → pixel { u, v, zc } (the inverse of toWorld); null behind the camera. */
export function project(p, cam) {
  const dx = (p.x - (cam.x0 || 0)) * cam.facing, dz = (p.z - cam.z0) * cam.facing, dy = p.y - cam.height;
  const ps = ((cam.yawDeg || 0) * Math.PI) / 180, th = (cam.tiltDeg * Math.PI) / 180;
  const xc = dx * Math.cos(ps) - dz * Math.sin(ps);
  const fwd = dx * Math.sin(ps) + dz * Math.cos(ps);
  const yc = fwd * Math.sin(th) + dy * Math.cos(th);
  const zc = fwd * Math.cos(th) - dy * Math.sin(th);
  if (!(zc > 1e-3)) return null;
  const u0 = cam.cx + (cam.f * xc) / zc, v0 = cam.cy - (cam.f * yc) / zc;
  const r = ((cam.rollDeg || 0) * Math.PI) / 180;
  if (!r) return { u: u0, v: v0, zc };
  const du = u0 - cam.cx, dv = v0 - cam.cy, c = Math.cos(r), s = Math.sin(r);
  return { u: cam.cx + du * c - dv * s, v: cam.cy + du * s + dv * c, zc };
}

function linfit(ts, vs) {
  const n = ts.length;
  const mt = ts.reduce((a, b) => a + b, 0) / n;
  const mv = vs.reduce((a, b) => a + b, 0) / n;
  let num = 0, den = 0;
  ts.forEach((t, i) => { num += (t - mt) * (vs[i] - mv); den += (t - mt) ** 2; });
  const b = den ? num / den : 0;
  return { a: mv - b * mt, b };
}

/* ───────────── BATTER: launch state from post-contact points ───────────── */
export function fitLaunch(points) {
  const t0 = points[0].t;
  const ts = points.map((p) => p.t - t0);
  const fx = linfit(ts, points.map((p) => p.x));
  const fz = linfit(ts, points.map((p) => p.z));
  const fy = linfit(ts, points.map((p, i) => p.y + 0.5 * G * ts[i] ** 2)); // remove gravity
  const s = { x: fx.a, y: fy.a, z: fz.a, vx: fx.b, vy: fy.b, vz: fz.b };
  // residual (m) — a quality signal for the UI
  const rms = Math.sqrt(
    points.reduce((acc, p, i) => {
      const t = ts[i];
      return acc + (p.x - (s.x + s.vx * t)) ** 2
                 + (p.y - (s.y + s.vy * t - 0.5 * G * t * t)) ** 2
                 + (p.z - (s.z + s.vz * t)) ** 2;
    }, 0) / points.length
  );
  return { ...s, rms, t0 };
}

/* Integrate flight with air drag until the ball reaches the ground. */
export function simulateFlight(s, { dt = 0.002 } = {}) {
  let { x, y, z, vx, vy, vz } = s;
  let t = 0, maxH = y;
  const path = [{ x, y, z, t }];
  for (let i = 0; i < 30000; i++) {
    const sp = Math.hypot(vx, vy, vz);
    vx += -DRAG_K * sp * vx * dt;
    vy += (-G - DRAG_K * sp * vy) * dt;
    vz += -DRAG_K * sp * vz * dt;
    x += vx * dt; y += vy * dt; z += vz * dt; t += dt;
    maxH = Math.max(maxH, y);
    if (i % 25 === 0) path.push({ x, y, z, t });
    if (y <= BALL_R && vy < 0) { path.push({ x, y: BALL_R, z, t }); break; }
  }
  return { landing: { x, z }, vLand: { vx, vy, vz }, flightTime: t, maxHeight: maxH, path };
}

/* Bounce and roll after the ball lands. A ball skimming in keeps most of its
   speed; one dropping steeply out of the sky loses most of it. The outfield
   then slows it at a constant rate. Shared by the run predictor and shotResult. */
export const ROLL_DECEL = 2.2;     // m/s², an ordinary club outfield
export function rollAfterBounce({ vx = 0, vy = 0, vz = 0 } = {}) {
  const vh = Math.hypot(vx, vz);
  const steep = Math.atan2(Math.abs(vy), Math.max(1e-6, vh));
  const keep = clampNum(0.85 - 0.6 * Math.sin(steep), 0.35, 0.85);
  const v0 = vh * keep;
  return { v0, keep, decel: ROLL_DECEL, rollM: (v0 * v0) / (2 * ROLL_DECEL), rollS: v0 / ROLL_DECEL };
}

/* Distance from the batter's stumps + run classification. */
export function shotResult(points, { ropeM = 65 } = {}) {
  if (points.length < 3) return null;
  const launch = fitLaunch(points);
  const fl = simulateFlight(launch);
  const landDist = Math.hypot(fl.landing.x, fl.landing.z);
  const { rollM } = rollAfterBounce(fl.vLand);
  const exitMs = Math.hypot(launch.vx, launch.vy, launch.vz);
  let runs, label;
  if (landDist >= ropeM)             { runs = 6; label = "SIX"; }
  else if (landDist + rollM >= ropeM) { runs = 4; label = "FOUR"; }
  else                                { runs = null; label = "IN PLAY"; }
  return {
    distance: landDist,
    carryAndRoll: landDist + rollM,
    maxHeight: fl.maxHeight,
    exitKmh: exitMs * 3.6,
    launchAngle: (Math.atan2(launch.vy, Math.hypot(launch.vx, launch.vz)) * 180) / Math.PI,
    flightTime: fl.flightTime,
    rms: launch.rms,
    runs, label,
    path: fl.path,
  };
}
