/**
 * Vision overlay helpers.
 *
 * The service samples a handful of frames; the video plays at 60 fps. These
 * helpers rebuild a frame at the exact video time. A cubic Hermite curve gives
 * continuous velocity between samples, so boxes and ball/bat marks glide with
 * the footage instead of jumping or easing to a stop at every sample.
 */

const finite = (value) => Number.isFinite(Number(value));
const clamp = (value, low, high) => Math.min(high, Math.max(low, value));

function cubicValue(a, b, prev, next, r, hasPrev, hasNext) {
  if (!finite(a) || !finite(b)) return finite(b) ? Number(b) : Number(a) || 0;
  const from = Number(a);
  const to = Number(b);
  // With no neighbour on one side, use the full segment slope. That keeps the
  // common two-sample case exactly linear and avoids invented overshoot.
  const m0 = hasPrev && finite(prev) ? (to - Number(prev)) / 2 : to - from;
  const m1 = hasNext && finite(next) ? (Number(next) - from) / 2 : to - from;
  const r2 = r * r;
  const r3 = r2 * r;
  const value = (2 * r3 - 3 * r2 + 1) * from
    + (r3 - 2 * r2 + r) * m0
    + (-2 * r3 + 3 * r2) * to
    + (r3 - r2) * m1;
  return clamp(value, Math.min(from, to), Math.max(from, to));
}

function cubicArray(a, b, prev, next, r) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== b.length) return b || a || [];
  const hasPrev = Array.isArray(prev) && prev.length === a.length;
  const hasNext = Array.isArray(next) && next.length === a.length;
  return a.map((value, i) => (
    Array.isArray(value)
      ? cubicArray(value, b[i], hasPrev ? prev[i] : null, hasNext ? next[i] : null, r)
      : cubicValue(value, b[i], hasPrev ? prev[i] : null, hasNext ? next[i] : null,
        r, hasPrev, hasNext)
  ));
}

const entityKey = (item, i, kind) => `${kind}-${item?.trackId ?? item?.role ?? i}`;

// Never glide a box or skeleton across a long gap between samples: over
// 0.35 s a batter swings and a ball crosses the frame, so an interpolated
// mark drifts away from the picture. Show the nearest sample only while the
// video is within HOLD_S of it, else nothing.
export const MAX_BRIDGE_S = 0.35;
export const HOLD_S = 0.1;

function blendItem(a, b, prev, next, r, kind) {
  const out = { ...b, held: Boolean(a?.held && b?.held) };
  if (kind === "people") {
    return {
      ...out,
      box: cubicArray(a?.box, b.box, prev?.box, next?.box, r),
      keypoints: cubicArray(a?.keypoints, b.keypoints, prev?.keypoints, next?.keypoints, r),
      score: finite(a?.score) && finite(b.score)
        ? cubicValue(a.score, b.score, prev?.score, next?.score, r, !!prev, !!next)
        : (b.score ?? a?.score),
      role: b.role || a?.role || null,
    };
  }
  if (kind === "balls") {
    const number = (key) => cubicValue(a?.[key], b[key], prev?.[key], next?.[key], r, !!prev, !!next);
    return {
      ...out,
      u: number("u"),
      v: number("v"),
      d: Math.max(1, number("d")),
      conf: number("conf"),
    };
  }
  return {
    ...out,
    box: cubicArray(a?.box, b.box, prev?.box, next?.box, r),
    score: finite(a?.score) && finite(b.score)
      ? cubicValue(a.score, b.score, prev?.score, next?.score, r, !!prev, !!next)
      : (b.score ?? a?.score),
  };
}

function interpolateCollection(frames, time, collection, kind) {
  const series = new Map();
  frames.forEach((frame) => {
    (Array.isArray(frame?.[collection]) ? frame[collection] : []).forEach((item, i) => {
      const key = entityKey(item, i, kind);
      if (!series.has(key)) series.set(key, []);
      series.get(key).push({ t: Number(frame.t), item });
    });
  });

  const result = [];
  for (const samples of series.values()) {
    samples.sort((a, b) => a.t - b.t);
    const first = samples[0];
    const last = samples[samples.length - 1];
    // A tracked object must not appear before its first sighting or linger
    // after its last; the service already holds brief dropouts inside that span.
    if (time < first.t - HOLD_S || time > last.t + HOLD_S) continue;
    if (time <= first.t || time >= last.t || samples.length === 1) {
      const near = time <= first.t ? first : last;
      if (samples.length === 1 || Math.abs(time - near.t) <= HOLD_S || time === near.t) result.push(near.item);
      continue;
    }
    let i = 0;
    while (i < samples.length - 1 && samples[i + 1].t < time) i += 1;
    const a = samples[i];
    const b = samples[i + 1];
    const span = b.t - a.t;
    if (span > MAX_BRIDGE_S) {
      const near = time - a.t <= b.t - time ? a : b;
      if (Math.abs(time - near.t) <= HOLD_S) result.push(near.item);
      continue;
    }
    const r = span > 0 ? (time - a.t) / span : 0;
    result.push(blendItem(
      a.item,
      b.item,
      i > 0 ? samples[i - 1].item : null,
      i + 2 < samples.length ? samples[i + 2].item : null,
      r,
      kind,
    ));
  }
  return result;
}

/** Closest sampled vision frame to the video's current time. */
export function nearestVisionFrame(frames, t) {
  if (!Array.isArray(frames) || !frames.length || !finite(t)) return null;
  let best = null;
  for (const frame of frames) {
    const ft = Number(frame?.t);
    if (!finite(ft)) continue;
    if (!best || Math.abs(ft - t) < Math.abs(Number(best.t) - t)) best = frame;
  }
  return best;
}

/** A vision frame reconstructed at the exact video time, with smooth motion. */
export function interpolateVision(vision, t) {
  if (!vision || !Array.isArray(vision.frames) || !finite(t)) return null;
  const frames = vision.frames.filter((frame) => finite(frame?.t));
  if (!frames.length) return null;

  const time = Number(t);
  return {
    ...vision,
    t: time,
    people: interpolateCollection(frames, time, "people", "people"),
    balls: interpolateCollection(frames, time, "balls", "balls"),
    bats: interpolateCollection(frames, time, "bats", "bats"),
  };
}

/**
 * The recent flow of one tracked thing up to video time t: the ball centre or
 * the bat's far end (the toe, the corner of its box farthest from the batter's
 * hands) over the last `windowS` seconds. Breaks the trail where samples are
 * more than MAX_BRIDGE_S apart, so two separate sightings are never joined.
 * Returns [[{t,u,v}...], ...] segments, oldest first.
 */
export function motionTrail(vision, t, kind, { windowS = 0.6 } = {}) {
  if (!vision || !Array.isArray(vision.frames) || !finite(t)) return [];
  const pts = [];
  for (const frame of vision.frames) {
    const ft = Number(frame?.t);
    if (!finite(ft) || ft > t || ft < t - windowS) continue;
    if (kind === "ball") {
      const b = (frame.balls || []).find((x) => finite(x?.u) && finite(x?.v) && !x.held);
      if (b) pts.push({ t: ft, u: Number(b.u), v: Number(b.v) });
    } else if (kind === "bat") {
      const bat = (frame.bats || []).find((x) => Array.isArray(x?.box) && x.box.length === 4 && !x.held);
      if (!bat) continue;
      const tip = batTip(bat.box, frame.people || []);
      if (tip) pts.push({ t: ft, ...tip });
    }
  }
  pts.sort((a, b) => a.t - b.t);
  const segments = [];
  let seg = [];
  for (const p of pts) {
    if (seg.length && p.t - seg[seg.length - 1].t > MAX_BRIDGE_S) {
      if (seg.length > 1) segments.push(seg);
      seg = [];
    }
    seg.push(p);
  }
  if (seg.length > 1) segments.push(seg);
  return segments;
}

/** Far end of the bat: the box corner farthest from the batsman's wrists (or box centre). */
export function batTip(box, people = []) {
  const [x1, y1, x2, y2] = box.map(Number);
  if (![x1, y1, x2, y2].every(Number.isFinite)) return null;
  const batter = people.find((p) => String(p?.role).toLowerCase() === "batsman");
  let hu = null, hv = null;
  const k = batter?.keypoints || [];
  const wrists = [9, 10].map((i) => k[i]).filter((p) => Array.isArray(p) && (p[2] ?? 1) >= 0.25);
  if (wrists.length) {
    hu = wrists.reduce((s, p) => s + p[0], 0) / wrists.length;
    hv = wrists.reduce((s, p) => s + p[1], 0) / wrists.length;
  } else if (Array.isArray(batter?.box) && batter.box.length === 4) {
    hu = (batter.box[0] + batter.box[2]) / 2;
    hv = (batter.box[1] + batter.box[3]) / 2;
  }
  if (hu == null) return { u: (x1 + x2) / 2, v: (y1 + y2) / 2 };
  const corners = [[x1, y1], [x2, y1], [x1, y2], [x2, y2]];
  const far = corners.reduce((m, c) => (Math.hypot(c[0] - hu, c[1] - hv) > Math.hypot(m[0] - hu, m[1] - hv) ? c : m));
  return { u: far[0], v: far[1] };
}
