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
      const to = Math.min(boundaryDistance(angle, ropeM) - 0.4, runs === 4 ? ropeM * 2 : stop ? drawnDistance(angle, stop.s, ropeM) : carry + (fin(roll) ? Math.min(roll, 60) : 0));
      if (!fielded && to > carry + 1 && runs !== 6) {
        const g = groundPoint(angle, to, hand), dur = stop ? Math.max(0.4, Math.min(6, stop.t - (landT - t0))) : Math.min(3, 0.4 + (to - carry) / 14);
        for (let k = 1; k <= 12; k++) {
          const u = k / 12, e = 1 - (1 - u) ** 2;            // slows as it rolls
          pts.push({ t: landT + dur * u, x: end.x + (g.x - end.x) * e, y: 0.06, z: end.z + (g.z - end.z) * e, phase: "roll" });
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
  return { t0, points, marks, duration: points[points.length - 1].t, hasDelivery: bowl.length > 0, hasShot: path.length >= 2,
    peakM: path.length ? Math.max(...points.filter((p) => p.phase === "shot").map((p) => p.y)) : null, rolled: Boolean(rollEnd),
    fielded: fieldedT != null ? { name: play.stop.name, caught: play.stop.caught, t: shift(fieldedT) } : null };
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
