// cricketMath.js — pure functions, no React. Unit-test these first.

export const PITCH_M = 20.12;      // stump to stump
export const BALL_D = 0.0713;      // cricket ball diameter (m) ~ 71.3 mm
export const BALL_R = BALL_D / 2;
export const STUMP_W = 0.2286;     // 9 inches
export const G = 9.81;
export const DRAG_K = 0.006;              // 0.5*rho*Cd*A/m for a cricket ball (1/m)
export const TENNIS_DRAG_K = 0.02; // same for a 58 g tennis ball: it slows three times faster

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
    // Timed over less than a quarter of a second, a small error in where the ball was is a large one in its speed.
    trusted: kmh >= 30 && kmh <= 190 && pts.length >= 6 && dt >= 0.25,
    brief: dt < 0.25,
  };
}

/* ───────────── Camera calibration ───────────── */
// focal length (px) from a known-size object at a known distance
export const focalFromStumps = (stumpWidthPx, distM) => (stumpWidthPx * distM) / STUMP_W;
// focal length (px) from diagonal field of view (phone main lens ~ 69°)
export const focalFromFov = (w, h, diagFovDeg = 69) =>
  Math.hypot(w, h) / 2 / Math.tan((diagFovDeg * Math.PI) / 360);

/* mark = { t, u, v, d }  → pixel centre (u,v), ball diameter in px
   cam  = { f, cx, cy, height, tiltDeg, z0, facing }
   World: origin = batter's stumps (ground), +z toward bowler, y up.
   facing = -1 camera behind bowler looking at batter, +1 behind batter.  */
export function toWorld(mark, cam) {
  const zc = (cam.f * BALL_D) / mark.d;            // depth from ball size
  const xc = ((mark.u - cam.cx) * zc) / cam.f;
  const yc = ((cam.cy - mark.v) * zc) / cam.f;
  const th = (cam.tiltDeg * Math.PI) / 180;
  const fwd = yc * Math.sin(th) + zc * Math.cos(th);
  // Sideways is measured from the middle stump. A calibrated camera knows where
  // the stumps are (`across`) and how the pitch runs through the view (`slant`).
  const z = cam.z0 + cam.facing * fwd;
  return {
    t: mark.t,
    x: cam.facing * (xc - (cam.across ?? 0) + (cam.slant ?? 0) * z),
    y: cam.height + yc * Math.cos(th) - zc * Math.sin(th),
    z,
  };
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
/** What air drag alone moved the ball by at the given times, for a launch s. `flat`: along the ground only. */
function dragShift(s, times, drag, flat) {
  const out = [], h = 1 / 240;
  let x = 0, y = 0, z = 0, vx = s.vx, vy = flat ? 0 : s.vy, vz = s.vz, t = 0;
  for (const at of times) {
    while (t < at - 1e-9) {
      const d = Math.min(h, at - t), k = drag * Math.hypot(vx, vy, vz);
      vx -= k * vx * d; vy -= flat ? 0 : (G + k * vy) * d; vz -= k * vz * d;
      x += vx * d; y += vy * d; z += vz * d; t += d;
    }
    out.push({ x: x - s.vx * at, y: y - (s.vy * at - 0.5 * G * at * at), z: z - s.vz * at });
  }
  return out;
}

/** `runOn`: the same ball followed past its first landing. The ground takes its
    height away, not its heading, so the longer path measures that better.
    `drag`: the speed wanted is the one off the bat. A straight line through a ball
    that is slowing gives its average, and the flight worked out from that slows it twice. */
export function fitLaunch(points, { runOn = null, drag = 0, after = null } = {}) {
  let s = fitLine(points, runOn);
  // Hit straight into the ground: two places where it touched say more than its size can.
  if (runOn?.length > points.length && Number.isFinite(after?.vx) && Number.isFinite(after?.vz)) return { ...s, vx: after.vx, vz: after.vz };
  if (!(drag > 0)) return s;
  const t0 = points[0].t, long = runOn?.length > points.length ? runOn : null;
  const less = (list, moved) => list.map((p, i) => ({ ...p, x: p.x - moved[i].x, y: p.y - moved[i].y, z: p.z - moved[i].z }));
  for (let k = 0; k < 4; k++) {
    const move = (list, flat) => less(list, dragShift(s, list.map((p) => p.t - t0), drag, flat));
    const next = fitLine(move(points, false), long && move(long, true));
    if (!(Math.hypot(next.vx, next.vy, next.vz) < 90)) break;      // wild points: the straight line is the safer answer
    s = next;
  }
  return s;
}

function fitLine(points, runOn) {
  const t0 = points[0].t;
  const ts = points.map((p) => p.t - t0);
  const flat = runOn?.length > points.length ? runOn : points, tf = flat.map((p) => p.t - t0);
  const fx = linfit(tf, flat.map((p) => p.x));
  const fz = linfit(tf, flat.map((p) => p.z));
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
export function simulateFlight(s, { dt = 0.002, drag = DRAG_K } = {}) {
  let { x, y, z, vx, vy, vz } = s;
  let t = 0, maxH = y;
  const path = [{ x, y, z, t }];
  for (let i = 0; i < 30000; i++) {
    const sp = Math.hypot(vx, vy, vz);
    vx += -drag * sp * vx * dt;
    vy += (-G - drag * sp * vy) * dt;
    vz += -drag * sp * vz * dt;
    x += vx * dt; y += vy * dt; z += vz * dt; t += dt;
    maxH = Math.max(maxH, y);
    if (i % 25 === 0) path.push({ x, y, z, t });
    if (y <= BALL_R && vy < 0) { path.push({ x, y: BALL_R, z, t }); break; }
  }
  return { landing: { x, z }, vLand: { vx, vy, vz }, flightTime: t, maxHeight: maxH, path };
}

/* Ball on the ground after its first landing. It does not simply roll: it
   bounces on. The first bounce scrapes speed off until the ball spins with the
   ground, and after that a bounce costs less; only when the bounces have
   died does the grass slow it.
   Tennis ball: read from our own clips, where the ball is seen after it lands
   (IMG_3341, IMG_3379): 56-60 % of its forward speed kept at the first bounce,
   and 0.65-0.75 of the falling speed returned. A later bounce took a quarter of its
   speed in IMG_3341 and nothing that could be seen in IMG_3379: in between is used.
   Leather ball: a solid sphere keeps 5/7, and grass returns less; typical
   figures, not measured here. So is the grass friction, for both balls. */
export const ROLL_FRICTION = 2.5;    // m/s²
export const ROLL_DRAG = DRAG_K;
const SCRAPE = 0.55;                 // sliding friction while the ball is not yet rolling
const LATER = { most: 0.15, grip: 0.2 };   // speed a later bounce takes: a share of it at most, less for a small hop
const BOUNCES = { tennis: { back: 0.7, keep: 0.6 }, leather: { back: 0.4, keep: 5 / 7 } };
export const ballOf = (drag = ROLL_DRAG) => (drag > 0.012 ? "tennis" : "leather");

/**
 * The ball from its first landing until it stops: [{ t, s, y }], s in metres
 * from where it landed. `rolling`: `vh` was already read after the first bounce.
 * `after`: { ms, upMs } as it left the ground there, when the video showed it.
 */
export function groundRun(vh, descentDeg = 20, { drag = ROLL_DRAG, rolling = false, after = null, dt = 0.05, maxS = 20 } = {}) {
  const { back, keep } = BOUNCES[ballOf(drag)];
  let v = Math.max(0, num(vh) ?? 0), down = v * Math.tan((clampNum(num(descentDeg) ?? 20, 0, 85) * Math.PI) / 180);
  let slip = rolling ? 0 : v * (1 - keep), up = 0, y = 0, s = 0, t = 0;
  const land = (later = false) => {
    const lost = Math.min(slip, SCRAPE * (1 + back) * down);
    slip -= lost; v -= lost;
    if (later) v -= Math.max(0, Math.min(LATER.most * v, LATER.grip * (1 + back) * down) - lost);
    up = back * down; if (up < 0.5) up = 0;                  // under 2 cm: it rolls
  };
  if (after?.ms > 0) { v = after.ms; up = Math.max(0, num(after.upMs) ?? 0); slip = 0; } else land();
  const out = [{ t, s, y }];
  const h = 0.005, every = Math.round(dt / h);
  for (let i = 1; t < maxS && v > 0.15; i++) {
    const air = y > 0 || up > 0;
    v = Math.max(0, v - (drag * v * v + (air ? 0 : ROLL_FRICTION)) * h);
    s += v * h; t += h;
    if (air) {
      y += up * h; up -= G * h;
      if (y <= 0 && up < 0) { down = -up; y = 0; land(true); }
    }
    if (i % every === 0) out.push({ t, s, y });
  }
  out.push({ t, s, y: 0 });
  return out;
}

/** Metres the ball runs on after landing if nobody stops it. */
export function rollDistance(vh, descentDeg, drag = ROLL_DRAG, { rolling = false, after = null } = {}) {
  return groundRun(vh, descentDeg, { drag, rolling, after, dt: 1 }).at(-1).s;
}

/* Distance from where the bat met the ball + run classification.
   `after`: the ball's speed along and up from the ground after it first landed, when that was seen. */
export function shotResult(points, { ropeM = 65, drag = DRAG_K, runOn = null, after = null } = {}) {
  if (points.length < 3) return null;
  const launch = fitLaunch(points, { runOn, drag, after });
  const fl = simulateFlight(launch, { drag });
  const landDist = Math.hypot(fl.landing.x - launch.x, fl.landing.z - launch.z);
  const vh = Math.hypot(fl.vLand.vx, fl.vLand.vz);
  const landingDeg = (Math.atan2(-fl.vLand.vy, vh) * 180) / Math.PI;
  // Estimate, if nobody fields it. With `runOn` the speed was read after it hit the ground.
  const rollM = rollDistance(vh, landingDeg, drag, { rolling: runOn?.length > points.length, after });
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
    landingMs: vh,
    landingDeg,
    rms: launch.rms,
    drag,
    ...(after ? { after } : {}),
    runs, label,
    path: fl.path,
  };
}
