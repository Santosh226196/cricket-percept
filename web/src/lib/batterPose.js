// batterPose.js — read the batter's body from pose landmarks (MediaPipe Pose,
// 33 points, the person's own left/right). Pure: no DOM, so the tests run it.
//
// What is read, and only when the pose is clear enough:
//   stance  RH / LH: which side of the body is nearer the camera. Filmed from
//           behind the bowler, a right-hander's LEFT shoulder and hip face the
//           camera; from behind the batter it is the right side.
//   footwork  front foot / back foot: the front ankle's stride toward or away
//           from the bowler before contact, in torso lengths.
//   head    over the front foot at contact, or falling away.
//   backlift  how high the hands went above the shoulders before contact.
// Every value carries how sure it is; nothing is guessed when the pose is weak.

export const L = {
  nose: 0, lShoulder: 11, rShoulder: 12, lElbow: 13, rElbow: 14, lWrist: 15, rWrist: 16,
  lHip: 23, rHip: 24, lKnee: 25, rKnee: 26, lAnkle: 27, rAnkle: 28,
};

const MIN_VIS = 0.5;
const ok = (p) => p && Number.isFinite(p.x) && Number.isFinite(p.y) && (p.visibility ?? 1) >= MIN_VIS;
const mid = (a, b) => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });
const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

/** Torso length (shoulder centre to hip centre) in image units, or null. */
export function torso(lm) {
  if (!lm) return null;
  const s = [lm[L.lShoulder], lm[L.rShoulder]], h = [lm[L.lHip], lm[L.rHip]];
  if (![...s, ...h].every(ok)) return null;
  const d = dist(mid(s[0], s[1]), mid(h[0], h[1]));
  return d > 0 ? d : null;
}

/** Centre of the body (hips and shoulders), normalised image units. */
export function bodyCentre(lm) {
  const pts = [L.lShoulder, L.rShoulder, L.lHip, L.rHip].map((i) => lm?.[i]).filter(ok);
  if (!pts.length) return null;
  return { x: pts.reduce((a, p) => a + p.x, 0) / pts.length, y: pts.reduce((a, p) => a + p.y, 0) / pts.length };
}

/**
 * The batter among several people: the one nearest to where the ball met the
 * bat (hint, normalised), else the biggest body. Fielders and the umpire lose.
 */
export function pickBatter(poses = [], hint = null) {
  let best = -1, bestScore = Infinity;
  poses.forEach((lm, i) => {
    if (!lm) return;   // ruled out by the caller
    const c = bodyCentre(lm), t = torso(lm);
    if (!c || !t) return;
    const score = hint && Number.isFinite(hint.x) ? dist(c, hint) / t : 1 / t;
    if (score < bestScore) { bestScore = score; best = i; }
  });
  // A hint far from everybody (> 4 torso lengths) means the batter was not found.
  if (hint && best >= 0 && bestScore > 4) return -1;
  return best;
}

/**
 * Stance from depth: which side faces the camera. Uses world landmarks (metres,
 * smaller z = nearer the camera) when given, else image z.
 * @returns {{hand:"right"|"left"|null, confidence:number, votes:number}}
 */
export function stanceFromFrames(frames = [], { cameraEnd = "bowler" } = {}) {
  const diffs = [];
  for (const f of frames) {
    const w = f?.world || f?.landmarks;
    if (!w) continue;
    const pairs = [[L.lShoulder, L.rShoulder], [L.lHip, L.rHip]]
      .filter(([a, b]) => ok(f.landmarks?.[a] ?? w[a]) && ok(f.landmarks?.[b] ?? w[b]) && Number.isFinite(w[a]?.z) && Number.isFinite(w[b]?.z));
    if (!pairs.length) continue;
    // Positive: the person's left side is nearer the camera.
    diffs.push(pairs.reduce((s, [a, b]) => s + (w[b].z - w[a].z), 0) / pairs.length);
  }
  if (diffs.length < 3) return { hand: null, confidence: 0, votes: diffs.length };
  const leftNear = diffs.filter((d) => d > 0.02).length, rightNear = diffs.filter((d) => d < -0.02).length;
  const agree = Math.max(leftNear, rightNear) / diffs.length;
  if (agree < 0.6) return { hand: null, confidence: Math.round(agree * 100) / 100, votes: diffs.length };
  const left = leftNear > rightNear;
  // From behind the bowler a right-hander shows the left side; behind the batter, the right.
  const hand = (cameraEnd === "batter") === left ? "left" : "right";
  return { hand, confidence: Math.round(agree * 100) / 100, votes: diffs.length };
}

/** Front-side landmarks for the hand: a right-hander leads with the left side. */
const front = (hand) => (hand === "left"
  ? { ankle: L.rAnkle, knee: L.rKnee } : { ankle: L.lAnkle, knee: L.lKnee });

/**
 * Footwork, head and backlift over the frames up to contact.
 * frames: [{t, landmarks}] (normalised image coords), sorted by t.
 */
export function techniqueFromFrames(frames = [], { contactT, hand = "right", cameraEnd = "bowler" } = {}) {
  const pre = frames.filter((f) => f.landmarks && (!Number.isFinite(contactT) || f.t <= contactT + 0.02));
  const usable = pre.filter((f) => torso(f.landmarks));
  if (usable.length < 3) return null;
  const T = usable.map((f) => torso(f.landmarks)).sort((a, b) => a - b)[Math.floor(usable.length / 2)];
  const fr = front(hand);
  const ankles = usable.map((f) => f.landmarks[fr.ankle]).filter(ok);
  let footwork = null;
  if (ankles.length >= 3) {
    // Toward the bowler: down the picture when the camera is behind the bowler
    // (the batter faces it), up the picture when it is behind the batter.
    const dir = cameraEnd === "batter" ? -1 : 1;
    const stride = (dir * (ankles[ankles.length - 1].y - ankles[0].y)) / T;
    footwork = {
      kind: stride > 0.18 ? "front foot" : stride < -0.12 ? "back foot" : "stayed in the crease",
      strideTorsos: Math.round(stride * 100) / 100,
    };
  }
  const last = usable[usable.length - 1].landmarks;
  let head = null;
  if (ok(last[L.nose]) && ok(last[fr.ankle])) {
    const off = Math.abs(last[L.nose].x - last[fr.ankle].x) / T;
    head = { overFrontFoot: off < 0.45, offsetTorsos: Math.round(off * 100) / 100 };
  }
  let backlift = null;
  const lifts = usable.map((f) => {
    const lm = f.landmarks;
    const sh = [lm[L.lShoulder], lm[L.rShoulder]].filter(ok), wr = [lm[L.lWrist], lm[L.rWrist]].filter(ok);
    if (!sh.length || !wr.length) return null;
    const shY = sh.reduce((a, p) => a + p.y, 0) / sh.length;
    return (shY - Math.min(...wr.map((p) => p.y))) / T;      // + = hands above the shoulders
  }).filter(Number.isFinite);
  if (lifts.length) {
    const top = Math.max(...lifts);
    backlift = { level: top > 0.25 ? "high" : top > -0.15 ? "medium" : "low", aboveShoulderTorsos: Math.round(top * 100) / 100 };
  }
  return { footwork, head, backlift, frames: usable.length };
}

/** One summary for the ball card; null when no batter was seen. */
export function summariseBatter(frames = [], opts = {}) {
  const seen = frames.filter((f) => f.landmarks);
  if (!seen.length) return null;
  const stance = stanceFromFrames(seen, opts);
  const tech = techniqueFromFrames(seen, { ...opts, hand: stance.hand || opts.hand || "right" });
  return {
    source: "mediapipe-pose",
    framesSeen: seen.length, framesTried: frames.length,
    seenRate: Math.round((seen.length / Math.max(1, frames.length)) * 100) / 100,
    stance, ...(tech || {}),
  };
}

/* ───────── boxes for the picture (like a detector's labelled boxes) ───────── */

const KEY = [L.nose, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];

/** How clearly the body was seen: mean visibility of the main points, in %. */
export function seenPct(lm) {
  const v = KEY.map((i) => lm[i]?.visibility ?? 1);
  return Math.round((100 * v.reduce((a, b) => a + b, 0)) / v.length);
}

/** Box around a body (picture pixels), with room for the head and feet. */
export function personBox(lm, w, h) {
  const pts = lm.filter((p) => (p.visibility ?? 1) >= 0.3);
  if (!pts.length) return null;
  let x0 = Math.min(...pts.map((p) => p.x)), x1 = Math.max(...pts.map((p) => p.x));
  let y0 = Math.min(...pts.map((p) => p.y)), y1 = Math.max(...pts.map((p) => p.y));
  const t = torso(lm) || (y1 - y0) / 3;
  x0 -= 0.25 * t; x1 += 0.25 * t; y0 -= 0.35 * t; y1 += 0.12 * t;   // head top above the nose, shoes below the ankles
  const c = (v, m) => Math.max(0, Math.min(m, v));
  return { x: c(x0 * w, w), y: c(y0 * h, h), w: c(x1 * w, w) - c(x0 * w, w), h: c(y1 * h, h) - c(y0 * h, h) };
}

/**
 * The bat, found from the hands: of all straight lines leaving the grip, the
 * one whose pixels stand out most from the pixels on either side of it. No
 * bat model is needed; returns null when no line stands out clearly.
 */
export function findBat(img, lm) {
  const { width: w, height: h, data } = img;
  const a = lm[15], b = lm[16];
  if (!a || !b || Math.min(a.visibility ?? 1, b.visibility ?? 1) < 0.3) return null;
  const gx = ((a.x + b.x) / 2) * w, gy = ((a.y + b.y) / 2) * h;
  const t = (torso(lm) || 0.2) * h;
  const len = 1.5 * t, off = Math.max(3, 0.12 * t);
  const lum = (x, y) => {
    const xi = Math.round(x), yi = Math.round(y);
    if (xi < 0 || yi < 0 || xi >= w || yi >= h) return null;
    const k = (yi * w + xi) * 4;
    return 0.299 * data[k] + 0.587 * data[k + 1] + 0.114 * data[k + 2];
  };
  let best = null;
  for (let deg = 0; deg < 360; deg += 4) {
    const r = (deg * Math.PI) / 180, dx = Math.cos(r), dy = Math.sin(r), nx = -dy, ny = dx;
    let on = 0, side = 0, n = 0, steps = 0;
    for (let s = 0.25 * len; s <= len; s += 1.5) {
      const x = gx + dx * s, y = gy + dy * s;
      const m = lum(x, y), l = lum(x + nx * off, y + ny * off), q = lum(x - nx * off, y - ny * off);
      steps++;
      if (m == null || l == null || q == null) continue;
      on += m; side += (l + q) / 2; n++;
    }
    if (n < 0.7 * steps || n < 6) continue;
    const contrast = Math.abs(on - side) / n;
    if (!best || contrast > best.contrast) best = { deg, contrast, dx, dy };
  }
  if (!best || best.contrast < 18) return null;
  const ex = gx + best.dx * len, ey = gy + best.dy * len, pad = off;
  const x0 = Math.max(0, Math.min(gx, ex) - pad), y0 = Math.max(0, Math.min(gy, ey) - pad);
  const x1 = Math.min(w, Math.max(gx, ex) + pad), y1 = Math.min(h, Math.max(gy, ey) + pad);
  return { box: { x: x0, y: y0, w: x1 - x0, h: y1 - y0 }, angleDeg: best.deg, contrast: best.contrast };
}
