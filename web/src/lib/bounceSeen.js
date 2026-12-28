// bounceSeen.js — the moment and place the ball pitched, between two video frames.
// Pure: no DOM, no React.
//
// At 60 frames a second the ball is still a few centimetres up in the frame nearest
// the bounce, and a ball that is up looks farther away than it is: read from that
// frame the length comes out about half a metre too full. The path down and the path
// up cross where it really pitched.

const fin = Number.isFinite;
const median = (list) => { const s = [...list].sort((a, b) => a - b); return s[s.length >> 1]; };

/** Least squares v = a + b t (+ c t²). `c` given: only the line is fitted. */
function curve(list, key, c = null) {
  const y = list.map((p) => p[key] - (c ?? 0) * p.t * p.t), t = list.map((p) => p.t), n = list.length;
  const mt = t.reduce((a, b) => a + b, 0) / n, my = y.reduce((a, b) => a + b, 0) / n;
  const stt = t.reduce((a, q) => a + (q - mt) ** 2, 0);
  const line = (v, mv) => t.reduce((a, q, i) => a + (q - mt) * (v[i] - mv), 0) / stt;
  if (c != null) { const b = line(y, my); return { a: my - b * mt, b, c }; }
  // What of t² a line cannot carry gives the bend.
  const sq = t.map((q) => q * q), ms = sq.reduce((a, b) => a + b, 0) / n, bs = line(sq, ms), by = line(y, my);
  const rs = sq.map((q, i) => q - ms - bs * (t[i] - mt)), ry = y.map((q, i) => q - my - by * (t[i] - mt));
  const den = rs.reduce((a, q) => a + q * q, 0), bend = den > 1e-12 ? rs.reduce((a, q, i) => a + q * ry[i], 0) / den : 0;
  return curve(list, key, bend);
}
const at = (k, t) => k.a + k.b * t + k.c * t * t;

/**
 * @param pts   the ball in the picture: [{ t, u, v, d }]
 * @param path  { bounceT, contactT }: the frame it was seen to turn up in
 * @returns {{ t, u, v, d, between:boolean }|null}   null when it was not followed closely enough
 */
export function bounceMoment(pts, { bounceT = null, contactT = null } = {}) {
  if (!fin(bounceT) || !(pts?.length >= 5)) return null;
  const list = pts.filter((p) => [p.t, p.u, p.v, p.d].every(fin) && Math.abs(p.t - bounceT) < 0.2 && !(p.t > contactT && fin(contactT))).map((p) => ({ ...p, t: p.t - bounceT }));
  if (list.length < 5) return null;
  const gap = median(list.slice(1).map((p, i) => p.t - list[i].t));
  if (!(gap > 0 && gap < 0.045)) return null;
  const down = list.filter((p) => p.t < -gap * 0.5).slice(-8), up = list.filter((p) => p.t > gap * 0.5).slice(0, 6), mid = list.find((p) => Math.abs(p.t) <= gap * 0.5);
  if (down.length < 5 || down[down.length - 1].t < -2.5 * gap) return null;
  const v = curve(down, "v"), u = curve(down, "u", 0), d = median(list.filter((p) => Math.abs(p.t) <= 3.5 * gap).map((p) => p.d));
  const point = (t) => ({ t: t + bounceT, u: at(u, t), v: at(v, t), d, between: true });
  if (up.length >= 2 && up[0].t < 2.5 * gap) {
    const w = curve(up, "v", v.c), turn = v.b - w.b;
    const t = (w.a - v.a) / turn;
    // Seen lower than where the two paths cross: a frame is missing, and what was seen counts.
    if (turn > 0 && Math.abs(t) <= 1.3 * gap) return mid && mid.v > at(v, t) + 1.5 ? { ...mid, t: bounceT, d, between: false } : point(t);
  }
  // Hit as it pitched: is the frame of the bounce still on the way down, or on the way up?
  if (!mid) return null;
  return point(at(v, 0) - mid.v > 4 ? -gap / 4 : gap / 4);
}

/** The track with that point put in, and the time to use for the bounce. */
export function withBounce(pts, path) {
  const b = bounceMoment(pts, path);
  if (!b) return { pts, path };
  const { between, ...point } = b;
  // A frame at the same moment would only repeat it.
  const rest = pts.filter((p) => Math.abs(p.t - b.t) > 0.001);
  return { pts: [...rest, { ...point, between }].sort((x, y) => x.t - y.t), path: { ...path, bounceT: b.t } };
}
