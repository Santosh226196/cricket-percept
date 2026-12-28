// batFlow.js — the bat as it is seen in the video, frame by frame. Pure: no DOM, no React.
//
// The engine traces the bat in source pixels: the hands from the batter's pose, the
// direction and the end of the bat from where it is seen. Frames in which the bat is
// hidden, blurred away or pointing at the camera say so ("arms"): they are left out
// here. Nothing is moved into 3D and nothing is filled in.
const fin = Number.isFinite;
const DEG = 180 / Math.PI;
const HALF_M = 0.43;             // the engine's u, v lie half a bat (0.86 m) out from the hands
const GAP_S = 0.045;             // sightings further apart than this are not joined by a line
const turn = (a) => Math.atan2(Math.sin(a), Math.cos(a));

/** Was the bat itself found in this frame? Older rows without the flag were motion or box finds. */
export const batSeen = (p) => p?.bat !== "arms";

/** One frame's bat as [hands, tip] in video pixels, or null when it was not seen. */
export function batLine(p) {
  if (!Array.isArray(p?.hands) || !p.bat || !batSeen(p) || !fin(p.u) || !fin(p.v)) return null;
  const long = fin(p.reach) ? p.reach / HALF_M : 2;
  return [p.hands, [p.hands[0] + (p.u - p.hands[0]) * long, p.hands[1] + (p.v - p.hands[1]) * long]];
}

/** The traced bat around time t for the video overlay: this frame's bat, and the path of its end so far. */
export function batAt(swing, t, { windowS = 0.5, frameS = 0.012 } = {}) {
  const rows = (swing || []).filter((p) => p?.bat && Array.isArray(p.hands) && fin(p.t));
  if (!rows.length || !fin(t) || t < rows[0].t - frameS || t > rows[rows.length - 1].t + windowS) return null;
  const now = rows.reduce((b, p) => (Math.abs(p.t - t) < Math.abs(b.t - t) ? p : b));
  const on = Math.abs(now.t - t) <= frameS;
  const trail = [];
  for (const p of rows) {
    const line = p.t <= t + frameS && p.t >= t - windowS ? batLine(p) : null;
    if (!line) continue;
    const seg = trail[trail.length - 1], last = seg?.[seg.length - 1];
    if (last && p.t - last.t <= GAP_S) seg.push({ t: p.t, u: line[1][0], v: line[1][1] });
    else trail.push([{ t: p.t, u: line[1][0], v: line[1][1] }]);
  }
  return { traced: t <= rows[rows.length - 1].t + frameS, line: on ? batLine(now) : null, how: on ? now.bat : null, trail };
}

/**
 * The whole swing of one ball, in video pixels.
 * @returns null when the bat was seen in fewer than 4 frames, else
 *   frames: [{ t, ms, hands, tip, how }] (seen ones only, ms from contact), joined: runs of them without a gap,
 *   stills: [{ ms, img, frame }] pictures cut from the video, box: what part of the video they show,
 *   figures read off the picture: contactDeg (0 upright, 90 flat), downswingMs, seen and total frames.
 */
export function batFlow(ball) {
  const pl = ball?.players, rows = (pl?.swing || []).filter((p) => fin(p?.t) && p.bat && Array.isArray(p.hands)).sort((a, b) => a.t - b.t);
  const missed = Boolean(ball?.missed || pl?.missed);
  const contactT = fin(pl?.contact?.t) && !missed ? pl.contact.t : fin(pl?.swingT) ? pl.swingT : null;
  if (!fin(contactT)) return null;
  const frames = rows.map((p) => { const l = batLine(p); return l && { t: p.t, ms: Math.round((p.t - contactT) * 1000), hands: l[0], tip: l[1], how: p.bat, joints: p.joints || [] }; }).filter(Boolean);
  if (frames.length < 4) return null;
  const joined = [];
  for (const f of frames) {
    const run = joined[joined.length - 1];
    if (run && f.t - run[run.length - 1].t <= GAP_S) run.push(f); else joined.push([f]);
  }
  const angle = (f) => Math.atan2(f.hands[1] - f.tip[1], f.tip[0] - f.hands[0]);           // up is positive
  const hit = frames.reduce((b, f) => (Math.abs(f.ms) < Math.abs(b.ms) ? f : b));
  const contactDeg = Math.abs(hit.ms) <= 20 ? Math.round(Math.abs(turn(angle(hit) + Math.PI / 2)) * DEG) : null;
  // The downswing starts from the last frame in which the bat is still about as high as it was seen to go.
  const up = frames.filter((f) => f.ms <= -80), high = Math.max(...up.map((f) => Math.sin(angle(f))));
  const top = high > 0.5 ? up.filter((f) => Math.sin(angle(f)) > high - 0.06).at(-1) : null;
  const near = (t) => frames.reduce((b, f) => (Math.abs(f.t - t) < Math.abs(b.t - t) ? f : b));
  const stills = (pl.stills?.frames || []).filter((s) => fin(s?.t) && typeof s.img === "string" && s.img.startsWith("data:image/"))
    .map((s) => ({ ms: Math.round((s.t - contactT) * 1000), img: s.img, frame: near(s.t) }));
  const pts = [...frames.flatMap((f) => [f.hands, f.tip, ...f.joints.filter(Boolean)])];
  const pad = 0.1 * (Math.max(...pts.map((p) => p[1])) - Math.min(...pts.map((p) => p[1])));
  const round = [Math.min(...pts.map((p) => p[0])) - pad, Math.min(...pts.map((p) => p[1])) - pad, Math.max(...pts.map((p) => p[0])) + pad, Math.max(...pts.map((p) => p[1])) + pad];
  return {
    contactT, missed, frames, joined, hit, contactDeg, downswingMs: top ? -top.ms : null, seen: frames.length, total: rows.length,
    stills, box: stills.length && pl.stills.box?.length === 4 ? pl.stills.box : round,
  };
}

const LONG_M = 2 * HALF_M;       // hands to toe
const unit = (v) => { const n = Math.hypot(...v) || 1; return v.map((x) => x / n); };
const blend = (a, b, k) => unit(a.map((x, i) => x + (b[i] - x) * k));

/**
 * Where the bat points in space in every frame, for the 3D figure only.
 *
 * The picture gives the direction across it; how short the bat looks there gives how far
 * it leans towards or away from the camera, as for the bat speed: behind the hands before
 * the ball, ahead of them after it, and behind again once it has gone up over the shoulder.
 * The video loses the bat just when it points along the camera's view, so between two
 * sightings the figure's bat passes behind the hands on the way down and in front of them
 * on the way through. It is never turned round flat to the camera.
 * @param contactT when the ball was met or passed; without it the bat stays in the plane of the picture
 * @returns [{ d: [right, up, towards the camera], seen }], or null when the bat was hardly seen
 */
export function batHeld(rows, contactT = null) {
  const on = rows.map((p, i) => ({ i, t: p.t, a: Math.atan2(-(p.v - p.hands[1]), p.u - p.hands[0]), ok: Boolean(p.bat) && batSeen(p), long: fin(p.reach) ? p.reach : null })).filter((q) => q.ok);
  if (on.length < 4) return null;
  const timed = fin(contactT);
  // One short reading is a bat half found, not a lean: the middle one of those close by counts.
  const longAt = (q) => { const s = on.filter((o) => o.long != null && Math.abs(o.t - q.t) <= 0.04).map((o) => o.long).sort((a, b) => a - b); return s.length ? s[Math.floor(s.length / 2)] : LONG_M; };
  let over = false;
  for (const q of on) {
    const flat = timed ? Math.min(1, longAt(q) / LONG_M) : 1;
    if (timed && q.t > contactT && Math.sin(q.a) > 0.5 && flat > 0.85) over = true;
    const lean = Math.sqrt(1 - flat * flat) * (timed && q.t > contactT && !over ? 1 : -1);
    q.d = [Math.cos(q.a) * flat, Math.sin(q.a) * flat, lean || 0];
  }
  return rows.map((p, i) => {
    const n = on.findIndex((q) => q.i >= i), b = n < 0 ? on[on.length - 1] : on[n], a = n > 0 ? on[n - 1] : b;
    if (b.i === i || a === b) return { d: b.d, seen: b.i === i };
    const k = (p.t - a.t) / Math.max(1e-6, b.t - a.t), wide = Math.acos(Math.max(-1, Math.min(1, a.d.reduce((s, v, j) => s + v * b.d[j], 0))));
    if (wide < 0.9 || !timed) return { d: blend(a.d, b.d, k), seen: false };
    const way = (a.t + b.t) / 2 <= contactT ? -1 : 1;
    const via = unit([a.d[0] + b.d[0], a.d[1] + b.d[1], (a.d[2] + b.d[2]) / 2 + way * 1.2]);
    return { d: k < 0.5 ? blend(a.d, via, k * 2) : blend(via, b.d, k * 2 - 1), seen: false };
  });
}
