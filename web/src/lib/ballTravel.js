/**
 * How far one hit ball travels, moment by moment: metres from the bat and speed
 * at every point of its replay, how much of it was in the air, and what ended it.
 *
 * It follows the same path the 3D view draws (flight3d.js), which comes from the
 * measured speed, direction and launch. A ball whose carry was not measured has
 * no distance: null, never a guess.
 */
import { carryOf } from "./battingCharts.js";
import { flightAt } from "./flight3d.js";

const fin = Number.isFinite;

export function ballTravel(ball, flight, { ropeM = 65, play = null } = {}) {
  const carry = ball ? carryOf(ball) : null;
  if (!flight?.hasShot || carry == null) return null;
  const hit = flight.points.filter((p) => p.phase === "shot"), roll = flight.points.filter((p) => p.phase === "roll");
  if (hit.length < 2) return null;
  const rollM = play?.rollM ?? ball.runDetail?.rollM, alone = carry + (fin(rollM) ? rollM : 0);
  const stop = play?.stop || null, runs = play ? play.runs : ball.runs;
  const over = runs === 6, four = runs === 4 && !stop;
  const total = over ? carry : four ? Math.max(ropeM, carry) : stop ? stop.s : roll.length ? Math.min(ropeM, alone) : carry;
  // Fielded before it landed: all of it was in the air.
  const airM = roll.length ? Math.min(carry, total) : total;

  // The drawing stretches distances a little to fit the oval, so each part is
  // measured as a share of its own real length.
  const samples = [], add = (list, from, to) => {
    const o = list[0], e = list[list.length - 1], len = Math.hypot(e.x - o.x, e.z - o.z) || 1;
    list.forEach((p, i) => { if (i || !samples.length) samples.push({ t: p.t, m: from + (to - from) * Math.min(1, Math.hypot(p.x - o.x, p.z - o.z) / len) }); });
  };
  add(hit, 0, airM);
  if (roll.length) add([hit[hit.length - 1], ...roll], airM, total);
  for (let i = 1; i < samples.length; i++) samples[i].m = Math.max(samples[i].m, samples[i - 1].m);

  const batT = hit[0].t, endT = samples[samples.length - 1].t;
  const shot = ball.shotResult || ball.runInput || {}, exit = fin(shot.exitKmh) ? shot.exitKmh : fin(ball.exitSpeed) ? ball.exitSpeed : null;
  const metresAt = (t) => {
    if (t <= batT) return 0;
    const i = samples.findIndex((s) => s.t >= t);
    if (i < 0) return total;
    const a = samples[i - 1], b = samples[i];
    return a.m + (b.m - a.m) * (b.t > a.t ? (t - a.t) / (b.t - a.t) : 1);
  };
  /** Speed over the ground, km/h: as it left the bat, then from the distance covered. */
  const speedAt = (t) => {
    if (t >= endT && (stop || over || four)) return 0;
    const a = Math.max(batT, t - 0.08), b = Math.min(endT, t + 0.08);
    if (b - a < 0.02) return t <= batT ? exit : 0;
    const v = ((metresAt(b) - metresAt(a)) / (b - a)) * 3.6;
    return exit == null ? v : Math.min(exit, v);
  };
  const step = ropeM <= 35 ? 5 : 10, marks = [];
  for (let m = step; m < total - 0.8; m += step) {
    const i = samples.findIndex((s) => s.m >= m), a = samples[i - 1], b = samples[i];
    const t = a.t + (b.t - a.t) * (b.m > a.m ? (m - a.m) / (b.m - a.m) : 1), p = flightAt(flight.points, t);
    marks.push({ m, t, x: p.x, z: p.z });
  }
  return {
    batT, endT, timeS: endT - batT, total, airM, groundM: Math.max(0, total - airM), alone, exit, step, marks, metresAt, speedAt,
    // The rope is reached at speed: say so instead of a stop.
    end: over ? "six" : four ? "four" : stop ? (stop.caught ? "caught" : "fielded") : "stopped",
    by: stop?.name || null,
  };
}

/** How loud the ground is at this moment, 0 to 1. A replay effect, not something heard in the video. */
export function cheerAt(travel, t, { ropeM = 65, runs = null, duration = 0 } = {}) {
  if (!travel || t < travel.batT) return 0.12;
  if (t < Math.max(travel.endT, duration) - 0.02) return 0.2 + 0.45 * Math.min(1, travel.metresAt(t) / ropeM);
  if (travel.end === "six" || travel.end === "four") return 1;
  const since = t - travel.endT;
  if (runs >= 1) return 0.5;
  return Math.max(0.15, 0.4 - since * 0.2);
}
