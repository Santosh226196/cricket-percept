// playerTrack.js — follow the batter, the bat and the ball through a clip.
//
// Pure logic, no DOM, so it is tested with `node --test`.
//
//  • buildTracks()   links person boxes frame to frame into tracks with stable ids
//                    (overlap + distance, greedy; a track survives short gaps).
//  • pickTrack()     the track under a click (or the one nearest a time/point).
//  • batLine()       the bat, from the forearms of a pose: grip at the wrists,
//                    bat axis along the forearms, length ≈ 0.86 m of a 1.75 m body.
//  • pathStats()     distance, net move and peak speed, in body-heights so the
//                    numbers mean the same thing near and far from the camera.
//  • ballTrail()     the ball's recent points for drawing a trail.

// A cricket bat is ~0.86 m; a batter standing is ~1.75 m. Used to size the bat
// from the person's box height.
export const BAT_TO_BODY = 0.86 / 1.75;

const LM = { lElbow: 13, rElbow: 14, lWrist: 15, rWrist: 16 };

const cx = (b) => b.x + b.w / 2;
const cy = (b) => b.y + b.h / 2;
const diag = (b) => Math.hypot(b.w, b.h) || 1;

/** Intersection over union of two {x,y,w,h} boxes. */
export function iou(a, b) {
  const ix = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x));
  const iy = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const inter = ix * iy;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

/**
 * Link detections across frames.
 * @param frames  [{ t, dets: [{ box:{x,y,w,h}, score, kp? }] }] in any order
 * @returns       [{ id, points: [{ t, box, score, kp }] }], id 1,2,3… in order of appearance
 */
export function buildTracks(frames = [], { minIou = 0.15, maxCentreDist = 0.8, maxGap = 0.5 } = {}) {
  const tracks = [];
  const sorted = [...frames].sort((a, b) => a.t - b.t);
  for (const fr of sorted) {
    const active = tracks.filter((tr) => fr.t - tr.points[tr.points.length - 1].t <= maxGap);
    const pairs = [];
    active.forEach((tr, i) => {
      const last = tr.points[tr.points.length - 1].box;
      (fr.dets || []).forEach((det, j) => {
        const o = iou(last, det.box);
        const d = Math.hypot(cx(last) - cx(det.box), cy(last) - cy(det.box)) / Math.max(diag(last), diag(det.box));
        if (o >= minIou || d <= maxCentreDist) pairs.push({ i, j, cost: d - o });
      });
    });
    pairs.sort((p, q) => p.cost - q.cost);
    const usedT = new Set(), usedD = new Set();
    for (const p of pairs) {
      if (usedT.has(p.i) || usedD.has(p.j)) continue;
      usedT.add(p.i); usedD.add(p.j);
      const det = fr.dets[p.j];
      active[p.i].points.push({ t: fr.t, box: det.box, score: det.score ?? 0, kp: det.kp || null });
    }
    (fr.dets || []).forEach((det, j) => {
      if (usedD.has(j)) return;
      tracks.push({ id: tracks.length + 1, points: [{ t: fr.t, box: det.box, score: det.score ?? 0, kp: det.kp || null }] });
    });
  }
  return tracks;
}

/** The point of a track nearest to time t, if within tol seconds. */
export function pointAt(track, t, tol = 0.3) {
  let best = null;
  for (const p of track?.points || []) {
    const dt = Math.abs(p.t - t);
    if (dt <= tol && (!best || dt < Math.abs(best.t - t))) best = p;
  }
  return best;
}

/**
 * Which track the user meant: the one whose box holds (x, y) at time t (smallest
 * box if several overlap). If none holds the point, the nearest box centre
 * within half a body. Returns the track id or null.
 */
export function pickTrack(tracks = [], x, y, t, tol = 0.3) {
  let inside = null, near = null;
  for (const tr of tracks) {
    const p = pointAt(tr, t, tol);
    if (!p) continue;
    const b = p.box;
    if (x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h) {
      const area = b.w * b.h;
      if (!inside || area < inside.area) inside = { id: tr.id, area };
    } else {
      const d = Math.hypot(cx(b) - x, cy(b) - y);
      if (d <= b.h * 0.5 && (!near || d < near.d)) near = { id: tr.id, d };
    }
  }
  return (inside || near)?.id ?? null;
}

/** Track whose box is nearest the point (x, y) at time t; ties to the lower one. */
export function trackNearest(tracks = [], x, y, t, tol = 0.3) {
  let best = null;
  for (const tr of tracks) {
    const p = pointAt(tr, t, tol);
    if (!p) continue;
    const d = Math.hypot(cx(p.box) - x, cy(p.box) - y);
    if (!best || d < best.d) best = { id: tr.id, d };
  }
  return best?.id ?? null;
}

/**
 * The bat from a pose. Grip = mean of the visible wrists; the bat lies along the
 * forearms (elbow → wrist, averaged over the visible arms) and is sized from the
 * person's box height.
 * @param kp    pose keypoints in pixels: [{x, y, v}] (MediaPipe index order)
 * @param boxH  height of the person's box in pixels
 * @returns     { grip:{x,y}, tip:{x,y}, lengthPx, angleDeg } or null
 */
export function batLine(kp, boxH) {
  if (!Array.isArray(kp) || !(boxH > 0)) return null;
  const arms = [[LM.lElbow, LM.lWrist], [LM.rElbow, LM.rWrist]]
    .map(([e, w]) => ({ e: kp[e], w: kp[w] }))
    .filter((a) => a.e && a.w && (a.w.v ?? 1) >= 0.3 && (a.e.v ?? 1) >= 0.3);
  if (!arms.length) return null;
  let gx = 0, gy = 0, dx = 0, dy = 0;
  for (const a of arms) {
    gx += a.w.x; gy += a.w.y;
    const vx = a.w.x - a.e.x, vy = a.w.y - a.e.y, n = Math.hypot(vx, vy);
    if (n > 1e-6) { dx += vx / n; dy += vy / n; }
  }
  gx /= arms.length; gy /= arms.length;
  const dn = Math.hypot(dx, dy);
  if (dn < 1e-6) return null;
  const ux = dx / dn, uy = dy / dn;
  const len = boxH * BAT_TO_BODY;
  return {
    grip: { x: gx, y: gy },
    tip: { x: gx + ux * len, y: gy + uy * len },
    lengthPx: len,
    angleDeg: Math.atan2(ux, uy) * 180 / Math.PI,   // 0 = straight down the arms
  };
}

/**
 * Motion of a path in body-heights. points: [{ t, x, y, h }] with x,y the centre
 * (px) and h the body height (px) at that time.
 */
export function pathStats(points = []) {
  const pts = [...points].filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y)).sort((a, b) => a.t - b.t);
  if (pts.length < 2) return { frames: pts.length, distance: 0, net: 0, maxSpeed: 0, meanH: 0 };
  const meanH = pts.reduce((s, p) => s + (p.h || 0), 0) / pts.length || 1;
  let dist = 0, maxSpeed = 0;
  for (let i = 1; i < pts.length; i++) {
    const a = pts[i - 1], b = pts[i];
    const step = Math.hypot(b.x - a.x, b.y - a.y) / meanH;
    dist += step;
    const dt = b.t - a.t;
    if (dt > 0 && dt <= 0.5) maxSpeed = Math.max(maxSpeed, step / dt);
  }
  const f = pts[0], l = pts[pts.length - 1];
  const net = Math.hypot(l.x - f.x, l.y - f.y) / meanH;
  const r = (v) => Math.round(v * 100) / 100;
  return { frames: pts.length, distance: r(dist), net: r(net), maxSpeed: r(maxSpeed), meanH: Math.round(meanH) };
}

/**
 * Bat direction at contact, as a wagon-wheel angle: 0 = straight back down the
 * pitch, + = off side for a right-hander. Uses the bat's grip→tip line in the
 * picture, so it is approximate: it assumes the camera looks down the pitch.
 * @param track    a track from buildTracks
 * @param contactT seconds of bat-ball contact
 * @param hand     "right" | "left"
 * @returns {{ angleDeg:number, t:number } | null}
 */
export function batDirection(track, contactT, hand = "right") {
  if (!track || !Number.isFinite(contactT)) return null;
  let best = null;
  for (const p of track.points) {
    if (!p.kp) continue;
    const dt = Math.abs(p.t - contactT);
    if (dt > 0.35) continue;
    const bat = batLine(p.kp, p.box.h);
    if (!bat) continue;
    if (!best || dt < best.dt) best = { dt, p, bat };
  }
  if (!best) return null;
  const dx = best.bat.tip.x - best.bat.grip.x;
  const dy = best.bat.tip.y - best.bat.grip.y;
  // Image x grows to the right; a right-hander's off side is to the left of the picture
  // when the camera is in front of the batter, so flip for the right-hander only.
  const sx = hand === "left" ? 1 : -1;
  const angleDeg = Math.round(Math.atan2(sx * dx, Math.abs(dy) || 1e-6) * 180 / Math.PI) || 0;
  return { angleDeg, t: best.p.t };
}

/** Ball points in (t - window, t], for a trail. Points are {t, u, v}. */
export function ballTrail(pts = [], t, window = 0.6) {
  return pts.filter((p) => Number.isFinite(p.t) && p.t <= t + 1e-6 && p.t >= t - window);
}
