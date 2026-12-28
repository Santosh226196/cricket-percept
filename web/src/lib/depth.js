// depth.js — steady ball depth for a single camera.
//
// Depth comes from the ball's size in pixels, which is the noisiest number in
// the whole pipeline (motion blur, compression, the blob mask). Per-frame noise
// in depth becomes noise in lateral position and, worse, can flip whether the
// ball is travelling toward or away from the camera — which flips the shot
// direction. Physically the ball's depth changes almost linearly with time
// (horizontal speed is near-constant), with a kink at bat contact and a small
// one at the bounce. So we fit a robust, continuous piecewise-linear model with
// up to two kinks and use that instead of the raw per-frame values.

/** Solve a small dense linear system (Gaussian elimination with pivoting). */
export function solve(A, b) {
  const n = b.length;
  const m = A.map((row, i) => [...row, b[i]]);
  for (let i = 0; i < n; i++) {
    let p = i;
    for (let r = i + 1; r < n; r++) if (Math.abs(m[r][i]) > Math.abs(m[p][i])) p = r;
    if (Math.abs(m[p][i]) < 1e-12) return null;
    [m[i], m[p]] = [m[p], m[i]];
    for (let r = 0; r < n; r++) {
      if (r === i) continue;
      const f = m[r][i] / m[i][i];
      for (let c = i; c <= n; c++) m[r][c] -= f * m[i][c];
    }
  }
  return m.map((row, i) => row[n] / row[i]);
}

const basis = (t, knots) => [1, t, ...knots.map((k) => Math.max(0, t - k))];

function lsq(ts, ys, knots, weights) {
  const p = knots.length + 2;
  const A = Array.from({ length: p }, () => new Array(p).fill(0));
  const b = new Array(p).fill(0);
  ts.forEach((t, i) => {
    const w = weights ? weights[i] : 1;
    if (!w) return;
    const row = basis(t, knots);
    for (let r = 0; r < p; r++) {
      b[r] += w * row[r] * ys[i];
      for (let c = 0; c < p; c++) A[r][c] += w * row[r] * row[c];
    }
  });
  const coef = solve(A, b);
  return coef ? (t) => basis(t, knots).reduce((acc, v, i) => acc + v * coef[i], 0) : null;
}

/** Trimmed fit: fit, drop the worst 20 % of points, refit. Returns predictor + trimmed MSE. */
function robustFit(ts, ys, knots) {
  let f = lsq(ts, ys, knots);
  if (!f) return null;
  const n = ts.length;
  const keep = Math.max(knots.length + 3, Math.floor(n * 0.8));
  const res = ts.map((t, i) => Math.abs(ys[i] - f(t)));
  const cut = [...res].sort((a, b) => a - b)[keep - 1];
  const w = res.map((r) => (r <= cut ? 1 : 0));
  f = lsq(ts, ys, knots, w) || f;
  const sq = ts.map((t, i) => (ys[i] - f(t)) ** 2).sort((a, b) => a - b).slice(0, keep);
  return { f, mse: sq.reduce((a, v) => a + v, 0) / sq.length, knots };
}

function bestKnot(ts, ys, knots) {
  let best = null;
  const n = ts.length;
  const step = Math.max(1, Math.floor(n / 40));
  for (let i = 3; i < n - 3; i += step) {
    const k = ts[i];
    if (knots.some((q) => Math.abs(q - k) < 0.04)) continue;
    const fit = robustFit(ts, ys, [...knots, k].sort((a, b) => a - b));
    if (fit && (!best || fit.mse < best.mse)) best = fit;
  }
  return best;
}

/**
 * Robust piecewise-linear fit of depth over time (0–2 kinks).
 * @returns {{ predict:(t)=>number, knots:number[], mse:number } | null}
 */
export function fitDepth(ts, zs, { maxKnots = 2, gain = 0.55 } = {}) {
  if (!Array.isArray(ts) || ts.length < 6) return null;
  let cur = robustFit(ts, zs, []);
  if (!cur) return null;
  for (let k = 0; k < maxKnots && ts.length >= 10 + 4 * k; k++) {
    const next = bestKnot(ts, zs, cur.knots);
    // Only add a kink when it explains the data much better (real contact /
    // bounce), never to chase noise.
    if (!next || next.mse > cur.mse * gain) break;
    cur = next;
  }
  return { predict: cur.f, knots: cur.knots, mse: cur.mse };
}

/**
 * The same model when the turning times are already known (bounce, bat contact,
 * landing measured from the pixel path): nothing to search for, so size noise
 * cannot place a kink where there was none.
 */
export function fitDepthAt(ts, zs, knots = []) {
  const inside = [...knots].filter((k) => Number.isFinite(k)
    && ts.filter((t) => t < k).length >= 3 && ts.filter((t) => t > k).length >= 3).sort((a, b) => a - b);
  const fit = robustFit(ts, zs, inside);
  return fit ? { predict: fit.f, knots: inside, mse: fit.mse } : null;
}

/**
 * Least-squares slope of log(size) against time with its t-statistic.
 * Positive slope = ball growing = coming toward the camera.
 */
export function sizeTrend(points) {
  const pts = (points || []).filter((p) => Number.isFinite(p?.t) && p?.d > 0);
  const n = pts.length;
  if (n < 4) return null;
  const ts = pts.map((p) => p.t), ys = pts.map((p) => Math.log(p.d));
  const mt = ts.reduce((a, v) => a + v, 0) / n, my = ys.reduce((a, v) => a + v, 0) / n;
  let sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) { sxx += (ts[i] - mt) ** 2; sxy += (ts[i] - mt) * (ys[i] - my); }
  if (sxx <= 1e-9) return null;
  const slope = sxy / sxx;
  const a = my - slope * mt;
  const sse = ys.reduce((acc, y, i) => acc + (y - (a + slope * ts[i])) ** 2, 0);
  const se = Math.sqrt(sse / Math.max(1, n - 2) / sxx);
  return { slope, se, t: se > 1e-9 ? slope / se : Math.sign(slope) * 99, n };
}
