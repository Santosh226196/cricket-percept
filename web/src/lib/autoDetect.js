// autoDetect.js — automatic ball detection with no ML model.
// Pipeline: 3-frame differencing -> small blobs -> link blobs into tracks -> pick the most ball-like track.
// Pure functions (no DOM) so they can be unit-tested in Node.

/** Candidate blobs for frame `cur` (Uint8Array gray frames of size w*h). */
export function motionCandidates(prev, cur, next, w, h, { thr = 18 } = {}) {
  const n = w * h;
  const mask = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const c = cur[i];
    if (Math.abs(c - prev[i]) > thr && Math.abs(c - next[i]) > thr) mask[i] = 1;
  }
  // 1px close: join split motion-blur fragments (helps fast/small balls).
  const closed = new Uint8Array(n);
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (mask[i] !== 1) continue;
      for (let dy = -1; dy <= 1; dy++) {
        const yy = y + dy; if (yy < 0 || yy >= h) continue;
        for (let dx = -1; dx <= 1; dx++) {
          const xx = x + dx; if (xx < 0 || xx >= w) continue;
          closed[yy * w + xx] = 1;
        }
      }
    }
  }
  for (let i = 0; i < n; i++) if (closed[i]) mask[i] = mask[i] === 2 ? 2 : 1;

  const maxArea = Math.max(50, n * 0.0015);
  const out = [];
  const stack = [];
  for (let s = 0; s < n; s++) {
    if (mask[s] !== 1) continue;
    let area = 0, sx = 0, sy = 0, x0 = w, x1 = 0, y0 = h, y1 = 0, big = false;
    stack.push(s); mask[s] = 2;
    while (stack.length) {
      const p = stack.pop();
      const x = p % w, y = (p / w) | 0;
      area++; sx += x; sy += y;
      if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      if (area > maxArea) big = true;                      // keep flooding so the blob is consumed
      if (x > 0     && mask[p - 1] === 1) { mask[p - 1] = 2; stack.push(p - 1); }
      if (x < w - 1 && mask[p + 1] === 1) { mask[p + 1] = 2; stack.push(p + 1); }
      if (y > 0     && mask[p - w] === 1) { mask[p - w] = 2; stack.push(p - w); }
      if (y < h - 1 && mask[p + w] === 1) { mask[p + w] = 2; stack.push(p + w); }
    }
    if (big || area < 2) continue;
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
    const aspect = Math.max(bw, bh) / Math.min(bw, bh);
    const fill = area / (bw * bh);
    if (aspect > 7 || fill < 0.18) continue;              // people/edges are large/elongated
    // Motion blur stretches the blob along its path; the short side of the box
    // is the closer estimate of the true ball diameter (depth comes from it).
    out.push({ u: sx / area, v: sy / area, area, d: Math.min(Math.sqrt((4 * area) / Math.PI), Math.min(bw, bh)) });
  }
  return out;
}

/* least-squares quadratic fit, returns coefficient function */
function quadFit(ts, vs) {
  const n = ts.length;
  let s0 = n, s1 = 0, s2 = 0, s3 = 0, s4 = 0, b0 = 0, b1 = 0, b2 = 0;
  for (let i = 0; i < n; i++) {
    const t = ts[i], y = vs[i];
    s1 += t; s2 += t * t; s3 += t ** 3; s4 += t ** 4;
    b0 += y; b1 += y * t; b2 += y * t * t;
  }
  const M = [[s0, s1, s2, b0], [s1, s2, s3, b1], [s2, s3, s4, b2]];
  for (let i = 0; i < 3; i++) {
    let p = i;
    for (let r = i + 1; r < 3; r++) if (Math.abs(M[r][i]) > Math.abs(M[p][i])) p = r;
    [M[i], M[p]] = [M[p], M[i]];
    if (Math.abs(M[i][i]) < 1e-12) return (t) => vs[0];
    for (let r = i + 1; r < 3; r++) {
      const f = M[r][i] / M[i][i];
      for (let c = i; c < 4; c++) M[r][c] -= f * M[i][c];
    }
  }
  const c2 = M[2][3] / M[2][2];
  const c1 = (M[1][3] - M[1][2] * c2) / M[1][1];
  const c0 = (M[0][3] - M[0][1] * c1 - M[0][2] * c2) / M[0][0];
  return (t) => c0 + c1 * t + c2 * t * t;
}

/** Link per-frame candidates into tracks. frames[i] = candidates, times[i] = seconds. */
export function buildTracks(frames, times, { w, maxGap = 3, minPoints = 5 } = {}) {
  const maxStep = w * 0.22;                                // max px a ball moves between frames
  const tracks = [];
  for (let i = 0; i < frames.length; i++) {
    const cands = frames[i];
    const pairs = [];
    tracks.forEach((tr, ti) => {
      const last = tr.pts[tr.pts.length - 1];
      const gap = i - last.i;
      if (gap > maxGap) return;
      const prev = tr.pts[tr.pts.length - 2];
      let px = last.u, py = last.v, gate = maxStep * gap;
      if (prev) {
        const k = gap / (last.i - prev.i);
        px = last.u + (last.u - prev.u) * k;
        py = last.v + (last.v - prev.v) * k;
        const speed = Math.hypot(last.u - prev.u, last.v - prev.v) / (last.i - prev.i);
        // A noisy blob centroid can drift a few px between frames. The old gate
        // sat right on that jitter and split one clean delivery into several
        // short tracks (losing the bounce entirely). Keep a floor tied to frame
        // width and follow the predicted velocity more generously.
        gate = Math.max(w * 0.03, 0.7 * speed * gap + 8);
      }
      cands.forEach((c, ci) => {
        const dist = Math.hypot(c.u - px, c.v - py);
        if (dist <= gate) pairs.push([dist, ti, ci]);
      });
    });
    pairs.sort((a, b) => a[0] - b[0]);
    const usedT = new Set(), usedC = new Set();
    for (const [, ti, ci] of pairs) {
      if (usedT.has(ti) || usedC.has(ci)) continue;
      usedT.add(ti); usedC.add(ci);
      tracks[ti].pts.push({ ...cands[ci], i, t: times[i] });
    }
    cands.forEach((c, ci) => {
      if (!usedC.has(ci)) tracks.push({ pts: [{ ...c, i, t: times[i] }] });
    });
  }
  return tracks.filter((t) => t.pts.length >= minPoints);
}

/** Score every track, best first. Shared by auto-scan and manual picking. */
export function rankBallTracks(tracks, { w }) {
  const scored = [];
  for (const tr of tracks) {
    const p = tr.pts;
    const first = p[0], last = p[p.length - 1];
    const net = Math.hypot(last.u - first.u, last.v - first.v);
    let path = 0;
    for (let k = 1; k < p.length; k++) path += Math.hypot(p[k].u - p[k - 1].u, p[k].v - p[k - 1].v);
    // Cricket balls legitimately bend at the bounce and again at the bat, so a
    // single straight-line gate rejected real release-to-shot tracks. Keep a
    // curvature limit but allow a clear deflection.
    if (net < w * 0.10 || net / path < 0.55) continue;     // jitter and wandering objects
    const ts = p.map((q) => q.t - first.t);
    const fu = quadFit(ts, p.map((q) => q.u)), fv = quadFit(ts, p.map((q) => q.v));
    const rms = Math.sqrt(p.reduce((a, q, k) => a + (q.u - fu(ts[k])) ** 2 + (q.v - fv(ts[k])) ** 2, 0) / p.length);
    const span = last.i - first.i + 1;
    const coverage = p.length / span;
    const score = (p.length * net / w) * coverage / (1 + Math.min(rms, 24) / 4);
    scored.push({ pts: p, score, rms, coverage, net });
  }
  return scored.sort((a, b) => b.score - a.score);
}

/** Pick the most ball-like track: long, straight-ish, fast, small, smooth. */
export function pickBallTrack(tracks, { w }) {
  return rankBallTracks(tracks, { w })[0] || null;
}

/**
 * Join fragments of the same ball. A fast delivery, a bat strike or a few
 * missed detections can split one ball into two tracks; neither fragment then
 * contains a full release→bounce→shot flight. We link a track's end to the
 * start of another when their times are close and the next point lies near the
 * velocity-predicted continuation (a generous radius allows the bat kick).
 */
export function stitchTracks(tracks, { w, maxGapSec = 0.4 } = {}) {
  const list = (tracks || []).map((tr) => ({ ...tr, pts: [...tr.pts] }));
  let changed = true;
  while (changed) {
    changed = false;
    outer: for (let a = 0; a < list.length; a++) {
      const A = list[a];
      if (A.pts.length < 2) continue;
      const last = A.pts[A.pts.length - 1];
      const prev = A.pts[A.pts.length - 2];
      const dt = last.t - prev.t;
      if (!(dt > 1e-6)) continue;
      const vx = (last.u - prev.u) / dt;
      const vy = (last.v - prev.v) / dt;
      let bestB = -1, bestD = Infinity;
      for (let b = 0; b < list.length; b++) {
        if (b === a) continue;
        const first = list[b].pts[0];
        const gap = first.t - last.t;
        if (gap <= 0 || gap > maxGapSec) continue;
        const pu = last.u + vx * gap;
        const pv = last.v + vy * gap;
        const d = Math.hypot(first.u - pu, first.v - pv);
        // A bat strike changes direction sharply; allow a wide jump but never
        // link across the whole frame.
        const maxD = Math.min(w * 0.5, w * 0.14 + 260 * gap);
        if (d <= maxD && d < bestD) { bestD = d; bestB = b; }
      }
      if (bestB >= 0) {
        const B = list[bestB];
        const extra = B.pts.filter((p) => p.t > last.t);
        if (extra.length) {
          A.pts = [...A.pts, ...extra];
          list.splice(bestB, 1);
          changed = true;
          break outer;
        }
      }
    }
  }
  return list;
}

/** Rank tracks after joining fragments so a split ball can score as one. */
export function rankStitchedTracks(tracks, { w } = {}) {
  const joined = stitchTracks(tracks, { w });
  // Keep the originals too: a bad join must never throw away a good clean track.
  return rankBallTracks([...(tracks || []), ...joined], { w });
}

/** Whole pipeline on already-extracted frames. */
export function analyzeFrames(grays, times, w, h, opts = {}) {
  const cands = [[]];
  for (let i = 1; i < grays.length - 1; i++) cands.push(motionCandidates(grays[i - 1], grays[i], grays[i + 1], w, h, opts));
  cands.push([]);
  const tracks = buildTracks(cands, times, { w, ...opts });
  return rankStitchedTracks(tracks, { w, ...opts })[0] || null;
}
