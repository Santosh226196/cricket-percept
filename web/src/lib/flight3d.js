/**
 * One ball as a single timed 3D flight: delivery, bounce, bat, shot, roll.
 *
 * Built only from tracked points and the shot fitted to them. Anything that was
 * not measured is left out, never filled in. Axes match wagon3d.js: striker's
 * stumps at the origin, +z toward the bowler, a right-hander's off side at -x.
 */
import { compactTrack } from "./track3d.js";
import { boundaryDistance, groundPoint } from "./wagon3d.js";
import { placedField } from "./field.js";
import { carryOf, shotAngleOf } from "./battingCharts.js";
import { groundRun, PITCH_M, TENNIS_DRAG_K } from "./cricketMath.js";
import { RUN_ASSUMPTIONS as RUN } from "./runModel.js";

const fin = Number.isFinite;
const good = (p) => p && fin(p.t) && fin(p.x) && fin(p.y) && fin(p.z);
const show = (p, phase) => ({ t: p.t, x: -p.x, y: Math.max(0.04, p.y), z: p.z, phase });

/** Metres from the bat as drawn: the drawn rope is not one distance from the bat. */
export const drawnDistance = (deg, m, ropeM) => m * (1 + (boundaryDistance(deg, ropeM) / ropeM - 1) * Math.min(1, m / ropeM));

/** The chosen field in the drawing's metres. */
export function fieldersOnGround(fieldKey, { hand = "right", ropeM = 65 } = {}) {
  return placedField(fieldKey, ropeM).fielders.map((f) => ({ name: f.name, role: f.role, ...groundPoint(f.angle, drawnDistance(f.angle, f.distance, ropeM), hand) }));
}

/** `play`: estimateRuns() of this ball; with it the ball ends where it is fielded. */
export function ballFlight(ball, { hand = "right", ropeM = 65, play = null } = {}) {
  if (!ball) return null;
  const track = ball.track || compactTrack(ball) || {};
  const missed = Boolean(ball.missed || ball.players?.missed);
  const contactT = !missed && fin(ball.contactT) ? ball.contactT : null;
  const angle = shotAngleOf(ball);
  const hasShot = !missed && ball.contact !== false && angle != null;

  // Before the bat: the analysed delivery, else the tracked points themselves.
  const until = contactT ?? Infinity;
  const tracked = [track.bowl?.path, ball.worlds?.[0]].map((list) => (list || []).filter(good)
    .filter((p) => p.t <= until - 0.005 && p.z > -4 && p.z < 26)).find((list) => list.length >= 3) || [];
  const bowl = contactT == null && hasShot ? [] : tracked.map((p) => show(p, "bowl"));
  const pts = [...bowl];
  const bounceT = fin(track.bowl?.bounce?.t) && bowl.length && track.bowl.bounce.t < until ? track.bowl.bounce.t : null;

  let landT = null, rollEnd = null, fielded = null;
  const path = hasShot ? (track.shot?.path || []).filter(good) : [];
  if (path.length >= 2) {
    const t0 = contactT ?? 0, o = path[0];
    const known = carryOf(ball) != null;
    const grow = boundaryDistance(angle, ropeM) / ropeM;     // the drawn rope is not one distance from the bat
    const flat = path.map((p) => {
      const dx = p.x - o.x, dz = p.z - o.z, k = 1 + (grow - 1) * Math.min(1, Math.hypot(dx, dz) / ropeM);
      return show({ t: t0 + p.t - o.t, x: o.x + dx * k, y: p.y, z: o.z + dz * k }, "shot");
    });
    // Without a trusted distance only the first metres are drawn.
    const list = known ? flat : flat.filter((p) => Math.hypot(p.x - flat[0].x, p.z - flat[0].z) <= 9);
    pts.push(...(list.length >= 2 ? list : flat.slice(0, 2)));
    if (known) {
      const runs = play ? play.runs : ball.runs, stop = play?.stop || null;
      // Taken before it lands: the flight ends in the fielder's hands.
      if (stop) {
        const sTo = drawnDistance(angle, stop.s, ropeM);
        const cut = pts.findIndex((p, i) => i > bowl.length && Math.hypot(p.x, p.z) >= sTo);
        if (cut > 0 && (stop.caught || cut < pts.length - 1)) { pts.length = cut + 1; fielded = pts[cut]; }
      }
      const end = pts[pts.length - 1];
      if (!fielded) landT = end.t;
      const carry = Math.hypot(end.x, end.z), roll = play?.rollM ?? ball.runDetail?.rollM;
      const rope = boundaryDistance(angle, ropeM) - 0.4;
      const to = Math.min(rope, runs === 4 ? rope : stop ? drawnDistance(angle, stop.s, ropeM) : drawnDistance(angle, carryOf(ball) + (fin(roll) ? roll : 0), ropeM));
      if (!fielded && to > carry + 1 && runs !== 6) {
        // It bounces on and slows as measured (cricketMath groundRun), up to where it was stopped.
        const shot = ball.shotResult || ball.runInput || {}, exit = (shot.exitKmh ?? 60) / 3.6, g = groundPoint(angle, to, hand);
        const run = groundRun(shot.landingMs ?? exit * 0.8, shot.landingDeg ?? 20, { drag: shot.drag ?? TENNIS_DRAG_K, rolling: Boolean(shot.grounded), after: shot.after || null });
        const cut = run.findIndex((p) => p.s >= to - carry), part = cut > 0 ? run.slice(0, cut + 1) : run, last = part[part.length - 1];
        const dur = stop ? Math.max(0.3, Math.min(9, stop.t - (landT - t0))) : last.t, k = dur / Math.max(0.05, last.t);
        for (const p of part.slice(1)) {
          const u = Math.min(1, p.s / Math.max(0.1, last.s));
          pts.push({ t: landT + p.t * k, x: end.x + (g.x - end.x) * u, y: 0.06 + p.y, z: end.z + (g.z - end.z) * u, phase: "roll" });
        }
        rollEnd = pts[pts.length - 1];
      }
      if (stop && !fielded) fielded = pts[pts.length - 1];
    }
  }
  if (pts.length < 2) return null;
  const fieldedT = fielded?.t ?? null;
  const t0 = pts[0].t;
  const shift = (t) => (t == null ? null : t - t0);
  const points = pts.sort((a, b) => a.t - b.t).map((p) => ({ ...p, t: p.t - t0 }));
  const marks = [
    bowl.length ? { key: "start", label: bowl[0].z >= 7 ? "Release" : "First seen", t: 0 } : null,
    bounceT != null ? { key: "bounce", label: "Bounce", t: shift(bounceT) } : null,
    path.length ? { key: "bat", label: "Bat", t: contactT != null ? shift(contactT) : 0 } : null,
    landT != null ? { key: "land", label: "Lands", t: shift(landT) } : null,
    fielded ? { key: "field", label: play.stop.caught ? "Catch chance" : "Fielded", t: shift(fielded.t) } : null,
  ].filter(Boolean);
  const duration = points[points.length - 1].t, batT = path.length ? (contactT != null ? shift(contactT) : 0) : null;
  const after = play && batT != null ? afterwards({ batT, end: points[points.length - 1], runs: play.runs, stop: play.stop, fielded }) : null;
  return { t0, points, marks, after, total: Math.max(duration, after?.until ?? 0), duration, hasDelivery: bowl.length > 0, hasShot: path.length >= 2,
    peakM: path.length ? Math.max(...points.filter((p) => p.phase === "shot").map((p) => p.y)) : null, rolled: Boolean(rollEnd),
    fielded: fieldedT != null ? { name: play.stop.name, caught: play.stop.caught, t: shift(fieldedT) } : null };
}

/** The runs to replay: a score set by hand wins over the estimate. */
export function playToShow(ball, play) {
  if (!play || !ball?.runsCorrected || !Number.isFinite(ball.runs) || ball.runs === play.runs) return play;
  const runs = Math.max(0, ball.runs), out = ball.runs === -1;
  return { ...play, runs, out, stop: runs >= 4 || !play.stop ? null : { ...play.stop, caught: false } };
}

/**
 * What follows the hit, for the replay: the throw back to the stumps and the
 * batters' runs. Taken from the run estimate; nobody is seen running in the video.
 */
function afterwards({ batT, end, runs, stop, fielded }) {
  const go = batT + RUN.callS, caught = Boolean(stop?.caught);
  // On a boundary they set off, then see it reach the rope. A catch or a dot: they stay.
  const lengths = caught ? 0 : runs >= 1 && runs <= 3 ? runs : runs === 4 ? 1 : 0;
  let back = null;
  if (fielded && !caught) {
    const zTo = Math.hypot(end.x, end.z) <= Math.hypot(end.x, end.z - PITCH_M) ? 0.3 : PITCH_M - 0.3;
    const far = Math.hypot(end.x, end.z - zTo), from = end.t + RUN.pickupS, dur = Math.max(0.35, far / RUN.throwMs);
    if (far > 3) back = Array.from({ length: 21 }, (_, i) => {
      const u = i / 20;
      return { t: from + dur * u, x: end.x * (1 - u), y: 1.7 * (1 - u) + 0.6 * u + (far * 0.18) * u * (1 - u), z: end.z + (zTo - end.z) * u, phase: "throw" };
    });
  }
  const home = lengths ? go + lengths * RUN.perRunS : 0;
  return { runs, lengths, go, perRunS: RUN.perRunS, back, until: Math.max(home, back ? back[back.length - 1].t : 0) + (lengths || back ? 0.3 : 0) };
}

/**
 * Where a batter is `t` seconds into the replay: `z` between the creases, `way`
 * +1 running to the bowler's end, `done` lengths finished. They turn at each end.
 */
export function runnerAt(after, t, { from = 1.2, to = PITCH_M - 1.2 } = {}) {
  const u = after?.lengths ? Math.max(0, Math.min(after.lengths, (t - after.go) / after.perRunS)) : 0;
  const n = Math.min(Math.floor(u), Math.max(0, (after?.lengths || 1) - 1)), part = u - n;
  // Quick away, slowing into the turn.
  const e = part < 0.12 ? (part * part) / 0.24 / 0.94 : Math.min(1, (part - 0.06) / 0.94), out = n % 2 === 0;
  const share = out ? e : 1 - e;
  return { z: from + (to - from) * share, share, way: out ? 1 : -1, done: Math.floor(u + 1e-6), running: u > 0 && u < (after?.lengths || 0), metres: (n + e) * Math.abs(to - from) };
}

/** Position at time t (straight line between tracked points). */
export function flightAt(points, t) {
  if (t <= points[0].t) return points[0];
  for (let i = 1; i < points.length; i++) {
    if (points[i].t >= t) {
      const a = points[i - 1], b = points[i], u = b.t > a.t ? (t - a.t) / (b.t - a.t) : 1;
      return { t, x: a.x + (b.x - a.x) * u, y: a.y + (b.y - a.y) * u, z: a.z + (b.z - a.z) * u, phase: b.phase };
    }
  }
  return points[points.length - 1];
}
