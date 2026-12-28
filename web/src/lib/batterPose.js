/**
 * The batter's movement for the 3D replay, traced from the video.
 *
 * The engine gives, per frame around contact, the body joints and the way the
 * bat points (from a detected bat, else from the forearms), all as seen from the
 * bowler's end. One camera cannot see depth, so the body moves in the plane
 * facing the bowler; the bat leans out of it by how short it looks (batHeld).
 * At a measured contact the bat is aimed from the hands to
 * the ball: those two positions are both measured.
 */
import { batHeld } from "./batFlow.js";

const fin = Number.isFinite;
const PERSON_M = 1.7;
export const BAT_M = 0.85;
/** COCO joint pairs drawn as limbs. */
export const LIMBS = [[5, 7], [7, 9], [6, 8], [8, 10], [11, 13], [13, 15], [12, 14], [14, 16]];

const median = (a) => { const s = [...a].sort((x, y) => x - y); return s.length ? s[Math.floor(s.length / 2)] : null; };
const turn = (a) => Math.atan2(Math.sin(a), Math.cos(a));

/** Time-weighted average of the readings near t; gaps are bridged, never extended by more than 0.12 s. */
function smooth(list, t, get, width = 0.022) {
  let w = 0, sum = null, near = Infinity;
  for (const p of list) {
    const v = get(p); if (!v) continue;
    const dt = Math.abs(p.t - t); near = Math.min(near, dt);
    const k = Math.exp(-0.5 * (dt / width) ** 2) + 1e-9 * Math.exp(-dt * 20);
    sum = sum ? sum.map((x, i) => x + v[i] * k) : v.map((x) => x * k); w += k;
  }
  return sum && near <= 0.12 ? sum.map((x) => x / w) : null;
}

/**
 * @param ball    analysed ball ({ players, contactT, … })
 * @param flight  ballFlight() of the same ball
 * @returns null when the batter was not traced, else
 *   { from, to, frames: [{ t, joints: [[x, y]|null ×17], hands: [x, y], bat: angle, dir: [x, y, z], seen }], contact }
 *   in metres and flight time; x to the right as the bowler sees it, y up,
 *   `bat` the angle the bat points in that plane (0 = right, π/2 = up), `dir` its direction
 *   in space (z towards the bowler), `seen` whether the video shows the bat at that moment.
 */
export function batterReplay(ball, flight, { hand = "right" } = {}) {
  const pl = ball?.players, box = pl?.batter;
  const list = (Array.isArray(pl?.swing) ? pl.swing : []).filter((p) => fin(p?.t) && Array.isArray(p.joints) && Array.isArray(p.hands));
  if (!flight || !Array.isArray(box) || list.length < 6) return null;
  const heights = (pl.batterTrack || []).map((b) => b.box?.[3] - b.box?.[1]).filter((h) => h > 0);
  const tall = Math.max(box[3] - box[1], median(heights) || 0);
  if (!(tall > 20)) return null;
  const m = PERSON_M / tall;
  const feet = list.flatMap((p) => [p.joints[15]?.[1], p.joints[16]?.[1]]).filter(fin);
  const ground = (feet.length ? median(feet) : box[3]) + 0.06 / m;
  const mark = flight.marks.find((k) => k.key === "bat");
  const missed = Boolean(ball.missed || pl.missed);
  const hit = !missed && mark && fin(pl.contact?.u) && fin(pl.contact?.v) ? pl.contact : null;

  // Side to side, the picture is pinned where the ball met the bat.
  let u0 = (box[0] + box[2]) / 2, x0 = hand === "left" ? -0.45 : 0.45, contact = null;
  if (hit) {
    const p = flight.points.reduce((b, q) => (Math.abs(q.t - mark.t) < Math.abs(b.t - mark.t) ? q : b));
    contact = { t: mark.t, x: p.x, y: p.y, z: p.z };
    u0 = hit.u; x0 = p.x;
  }
  const xy = ([u, v]) => [x0 + (u - u0) * m, Math.max(0.03, (ground - v) * m)];
  // The figure must hold the bat somewhere while the video hides it; see batHeld().
  const middle = fin(pl.contact?.t) && !missed ? pl.contact.t : fin(pl.swingT) ? pl.swingT : null;
  const held = batHeld(list, middle);
  const rows = held ? list.map((p, i) => ({ ...p, held: held[i] })) : list;
  const at = (t) => {
    const joints = Array.from({ length: 17 }, (_, i) => { const j = smooth(list, t, (p) => p.joints[i]); return j && xy(j); });
    const h = smooth(list, t, (p) => p.hands), d = smooth(rows, t, (p) => {
      if (p.held) return p.held.d;
      const dx = p.u - p.hands[0], dy = p.hands[1] - p.v, n = Math.hypot(dx, dy); return n > 0 ? [dx / n, dy / n, 0] : null;
    });
    return h && d ? { joints, hands: xy(h), bat: Math.atan2(d[1], d[0]), lean: d[2] / (Math.hypot(...d) || 1) } : null;
  };
  // Forearms and bat are not in one line: the error seen at contact is taken out around it.
  let fix = 0;
  if (contact) {
    const f = at(contact.t + flight.t0);
    if (f) fix = turn(Math.atan2(contact.y - f.hands[1], contact.x - f.hands[0]) - f.bat);
  }
  // A small error is only a wrist angle. A large one means the forearms do not show
  // the bat at all (a blocked ball), so the whole swing is turned with it.
  const followed = list.filter((p) => p.bat && p.bat !== "arms").length / list.length;
  const all = followed > 0.3 ? 0 : Math.max(0, Math.min(1, (Math.abs(fix) * 180 / Math.PI - 30) / 30));
  const from = list[0].t, to = list[list.length - 1].t, frames = [];
  for (let t = from; t <= to + 1e-6; t += 1 / 60) {
    const f = at(t); if (!f) continue;
    const near = contact ? all + (1 - all) * Math.exp(-0.5 * ((t - flight.t0 - contact.t) / 0.12) ** 2) : 0;
    const bat = f.bat + fix * near, last = frames.at(-1)?.bat;
    // Where it meets the ball the bat runs from the hands to the ball, both in one plane.
    const lean = f.lean * (contact ? 1 - Math.exp(-0.5 * ((t - flight.t0 - contact.t) / 0.02) ** 2) : 1), flat = Math.sqrt(Math.max(0, 1 - lean * lean));
    const seen = Boolean(held) && rows.some((p) => p.held.seen && Math.abs(p.t - t) <= 0.012);
    // A bat leaning back beside the head would pass through the figure: the hands hold it clear of the chest.
    const chest = f.joints[5] && f.joints[6] ? (f.joints[5][0] + f.joints[6][0]) / 2 : f.hands[0];
    const out = 0.45 * Math.max(0, -lean) * Math.max(0, Math.min(1, 1 - (Math.abs(f.hands[0] - chest) - 0.2) / 0.25));
    // Kept continuous, so a bat swinging past the horizontal never spins back.
    frames.push({ t: t - flight.t0, joints: f.joints, hands: f.hands, bat: last == null ? bat : last + turn(bat - last), dir: [Math.cos(bat) * flat, Math.sin(bat) * flat, lean], out, seen });
  }
  if (frames.length < 6) return null;
  return { from: frames[0].t, to: frames[frames.length - 1].t, frames, contact, missed, passT: !contact && middle != null ? middle - flight.t0 : null, turnDeg: Math.round((fix * 180) / Math.PI),
    batSeen: followed };
}

/** Pose at flight time t; held still before and after the traced part. */
export function poseAt(replay, t) {
  const f = replay.frames;
  if (t <= f[0].t) return f[0];
  const i = f.findIndex((p) => p.t >= t);
  if (i < 0) return f[f.length - 1];
  const a = f[i - 1], b = f[i], u = (t - a.t) / Math.max(1e-6, b.t - a.t);
  const mix = (p, q) => (p && q ? [p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u] : p || q);
  return { t, joints: a.joints.map((p, k) => mix(p, b.joints[k])), hands: mix(a.hands, b.hands), bat: a.bat + turn(b.bat - a.bat) * u, dir: a.dir && a.dir.map((v, k) => v + (b.dir[k] - v) * u), out: (a.out || 0) + ((b.out || 0) - (a.out || 0)) * u, seen: u < 0.5 ? a.seen : b.seen };
}

/**
 * The way the bat went, for a band drawn through the 3D view: from a little above the toe to
 * the toe at each moment. `seen` is false where the video hid the bat and the figure's is worked out.
 * @returns [{ t, inner: [x, y, z], toe: [x, y, z], seen }] with z measured from the hands
 */
export function batPath(replay, { before = 0.4, after = 0.35, steps = 4 } = {}) {
  if (!replay?.frames.some((f) => f.seen)) return [];
  const mid = replay.contact?.t ?? replay.passT ?? null, f = replay.frames, out = [];
  const a = mid == null ? f[0].t : Math.max(f[0].t, mid - before), b = mid == null ? f[f.length - 1].t : Math.min(f[f.length - 1].t, mid + after);
  for (let t = a; t <= b + 1e-6; t += 1 / (60 * steps)) {
    const p = poseAt(replay, t), n = Math.hypot(...p.dir) || 1, at = (len) => p.dir.map((v, i) => (i < 2 ? p.hands[i] : p.out) + (v / n) * len);
    out.push({ t, inner: at(BAT_M * 0.6), toe: at(BAT_M * 0.96), seen: p.seen });
  }
  return out;
}
