// biomech.js — how the batter and the bat moved, from the traced joints.
// Pure: no DOM, no React.
//
// One camera behind the bowler sees across and up, not towards itself. Speeds
// are therefore "at least", and angles are as seen from the bowler's end.
import { batSeen } from "./batFlow.js";

const fin = Number.isFinite;
const DEG = 180 / Math.PI;
const PERSON_H = 1.6, BAT_LEN = 0.85, SHOULDER_M = 0.39, STUMP_H = 0.711;
const J = { nose: 0, eyeL: 1, eyeR: 2, shL: 5, shR: 6, elL: 7, elR: 8, wrL: 9, wrR: 10, hipL: 11, hipR: 12, knL: 13, knR: 14, anL: 15, anR: 16 };

const mid = (a, b) => (a && b ? [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2] : a || b || null);
const dist = (a, b) => (a && b ? Math.hypot(a[0] - b[0], a[1] - b[1]) : null);
const median = (l) => { const s = l.filter(fin).sort((a, b) => a - b); return s.length ? s[s.length >> 1] : null; };
const turn = (a) => Math.atan2(Math.sin(a), Math.cos(a));

/** Inside angle at b (degrees): 180 = straight. */
export function jointAngle(a, b, c) {
  if (!a || !b || !c) return null;
  const u = [a[0] - b[0], a[1] - b[1]], v = [c[0] - b[0], c[1] - b[1]], n = Math.hypot(...u) * Math.hypot(...v);
  return n > 0 ? Math.acos(Math.max(-1, Math.min(1, (u[0] * v[0] + u[1] * v[1]) / n))) * DEG : null;
}

const hip0 = (joints, i) => mid(joints.hipL[i], joints.hipR[i]);

/** Value and rate at each time from a straight line fitted to the readings within `half` seconds. */
function local(ts, vs, half = 0.042) {
  return ts.map((t) => {
    let n = 0, st = 0, sv = 0, stt = 0, stv = 0;
    ts.forEach((q, i) => {
      if (!fin(vs[i]) || Math.abs(q - t) > half) return;
      const d = q - t; n++; st += d; sv += vs[i]; stt += d * d; stv += d * vs[i];
    });
    const den = n * stt - st * st;
    if (n < 3 || den < 1e-12) return { v: null, r: null };
    const r = (n * stv - st * sv) / den;
    return { v: (sv - r * st) / n, r };
  });
}

function speedOf(ts, pts) {
  const x = local(ts, pts.map((p) => p?.[0])), y = local(ts, pts.map((p) => p?.[1]));
  return ts.map((_, i) => (fin(x[i].r) && fin(y[i].r) ? Math.hypot(x[i].r, y[i].r) * 3.6 : null));
}
const peak = (ts, vs, from, to) => ts.reduce((b, t, i) => (fin(vs[i]) && t >= from && t <= to && (!b || vs[i] > b.v) ? { t, v: vs[i] } : b), null);

/**
 * Speed of the bat's tip around the hands as it meets the ball.
 *
 * A bat swung at the ball turns mostly towards the camera, where a picture shows
 * no movement. But a bat that points at the camera looks short, and how short
 * gives its tilt: with the direction in the picture that is its direction in
 * space, and the change between sightings is its speed. Compared with the least
 * bat speed that could send the ball away as fast as it went.
 */
export function batSpeed3d(raw, contactT, ball) {
  const exit = ball?.exitSpeed, pace = fin(ball?.pace?.kmh) ? ball.pace.kmh : 80;
  const hit = !ball?.missed && fin(exit);
  // A bat's middle returns about a fifth of the closing speed on top of its own.
  const need = hit ? Math.max(0, Math.round((exit - 0.2 * pace) / 1.2)) : null;
  // Tilt towards the camera at each sighting: behind the hands before the ball, ahead of them after it.
  const sight = raw.filter((p) => fin(p.reach) && p.bat === "seen").map((p) => ({ t: p.t, tilt: Math.acos(Math.min(1, p.reach / BAT_LEN)) * (p.t < contactT ? -1 : 1) }));
  // A fast bat blurs out around the ball. Its direction was followed through the gap; its tilt is
  // carried across it, so the quickest part of the swing is not left out.
  const tiltAt = (t) => {
    const next = sight.findIndex((q) => q.t >= t - 1e-6);
    if (next < 0) return null;
    const b = sight[next], a = sight[Math.max(0, next - 1)];
    if (Math.abs(b.t - t) < 1e-6) return b.tilt;
    return next === 0 || b.t - a.t > 0.15 ? null : a.tilt + ((b.tilt - a.tilt) * (t - a.t)) / (b.t - a.t);
  };
  const seen = raw.filter((p) => p.bat && p.bat !== "arms" && Math.abs(p.t - contactT) <= 0.13).map((p) => {
    const a = Math.atan2(-(p.v - p.hands[1]), p.u - p.hands[0]), tilt = tiltAt(p.t);
    return tilt == null ? null : { t: p.t - contactT, d: [Math.cos(tilt) * Math.cos(a), Math.cos(tilt) * Math.sin(a), Math.sin(tilt)] };
  }).filter(Boolean);
  let speeds = [];
  for (let i = 0; i < seen.length; i++) for (let j = i + 1; j < seen.length; j++) {
    const dt = seen[j].t - seen[i].t, at = (seen[i].t + seen[j].t) / 2;
    if (dt < 0.03 || dt > 0.075 || at < -0.09 || at > 0.05) continue;
    const dot = seen[i].d.reduce((s, v, k) => s + v * seen[j].d[k], 0);
    speeds.push({ at, v: (Math.acos(Math.max(-1, Math.min(1, dot))) / dt) * BAT_LEN * 3.6 });
  }
  // The bat is still speeding up before the ball: use the readings nearest to it when there are enough.
  const close = speeds.filter((p) => Math.abs(p.at) <= 0.04);
  speeds = (close.length >= 3 ? close : speeds).map((p) => p.v).sort((a, b) => a - b);
  if (speeds.length < 3) return { kmh: null, low: null, high: null, n: speeds.length, need, agrees: null };
  const q = (k) => Math.round(speeds[Math.min(speeds.length - 1, Math.round(k * (speeds.length - 1)))]);
  // A bat too slow for the ball it hit was not followed well enough: that is no speed to show.
  const agrees = need == null ? null : q(0.85) >= need * 0.9;
  return { kmh: agrees === false ? null : q(0.5), low: q(0.15), high: q(0.85), n: speeds.length, need, agrees };
}

/**
 * @param ball analysed ball with `players` (engine) and `crease`
 * @returns null when the batter's joints were not traced, else grouped measures,
 *          the bat and body series for charts, and plain-language notes.
 */
export function biomechanics(ball, { hand = ball?.hand || "right" } = {}) {
  const pl = ball?.players;
  const raw = (pl?.swing || []).filter((p) => fin(p.t) && Array.isArray(p.hands) && Array.isArray(p.joints)).sort((a, b) => a.t - b.t);
  const box = pl?.batter;
  if (raw.length < 12 || !box || raw[raw.length - 1].t - raw[0].t < 0.25) return null;
  // Pixels per metre at the batter: from the stumps beside them when measured, else their own height.
  const w = ball.crease?.wickets?.striker, cam = ball.crease?.camera;
  const heights = (pl.batterTrack || []).map((b) => b.box[3] - b.box[1]);
  const byBody = Math.max(box[3] - box[1], median(heights) || 0) / PERSON_H;
  const byStumps = w && cam?.farM > 3 ? ((w.foot - w.top) / STUMP_H) * (cam.farM / (cam.farM - 1)) : null;
  const pxm = byStumps && byStumps / byBody > 0.7 && byStumps / byBody < 1.4 ? byStumps : byBody;
  const scale = pxm === byStumps ? "stumps" : "batter's height";
  const missed = Boolean(ball.missed || pl.missed);
  const contactT = fin(pl.contact?.t) && !missed ? pl.contact.t : fin(pl.swingT) ? pl.swingT : null;
  if (!fin(contactT)) return null;
  const ts = raw.map((p) => p.t);
  const m = (p) => (p ? [p[0] / pxm, -p[1] / pxm] : null);                    // metres, y up
  const at = (k) => raw.map((p) => m(p.joints[k]));
  const joints = Object.fromEntries(Object.entries(J).map(([name, k]) => [name, at(k)]));
  const hands = raw.map((p) => m(p.hands));
  // Bat direction, kept continuous, then smoothed.
  let last = null;
  const dirs = raw.map((p) => {
    if (!batSeen(p)) return null;                                            // not seen: no direction, not the forearms' one
    const a = Math.atan2(-(p.v - p.hands[1]), p.u - p.hands[0]);
    last = last == null ? a : last + turn(a - last);
    return last;
  });
  const dir = local(ts, dirs, 0.034);
  // A bat swung towards the camera looks short: the tip is where it is seen, not a bat's length away.
  const reach = ts.map((t) => median(raw.filter((p) => Math.abs(p.t - t) <= 0.051).map((p) => p.reach)));
  const measuredReach = reach.filter(fin).length / reach.length;
  const long = ts.map((t, i) => {
    if (fin(reach[i])) return Math.min(BAT_LEN, reach[i]);
    const k = ts.reduce((b, q, j) => (fin(reach[j]) && (b == null || Math.abs(q - t) < Math.abs(ts[b] - t)) ? j : b), null);
    return k == null ? BAT_LEN : Math.min(BAT_LEN, reach[k]);
  });
  const smoothLong = local(ts, long, 0.05).map((q, i) => (fin(q.v) ? q.v : long[i]));
  const tip = hands.map((h, i) => (h && fin(dir[i].v) ? [h[0] + smoothLong[i] * Math.cos(dir[i].v), h[1] + smoothLong[i] * Math.sin(dir[i].v)] : null));
  const seenShare = raw.filter((p) => p.bat && p.bat !== "arms").length / raw.length;
  const handKmh = speedOf(ts, hands);
  const idx = ts.reduce((b, t, i) => (Math.abs(t - contactT) < Math.abs(ts[b] - contactT) ? i : b), 0);
  const near = (list) => list[idx] ?? null;
  const upDeg = dir.map((d) => (fin(d.v) ? Math.asin(Math.sin(d.v)) * DEG : null));   // + = bat points up
  const pre = ts.map((t, i) => i).filter((i) => ts[i] <= contactT);
  const post = ts.map((t, i) => i).filter((i) => ts[i] >= contactT);
  const topI = pre.reduce((b, i) => (fin(upDeg[i]) && (b == null || upDeg[i] > upDeg[b]) ? i : b), null);
  // A turn is only known when the bat was followed all the way: half a turn looks the same either way round.
  const followed = (from, to) => { for (let i = from + 1, on = from; i <= to; i++) { if (!fin(dirs[i])) continue; if (ts[i] - ts[on] > 0.06 && Math.abs(dirs[i] - dirs[on]) > 1) return false; on = i; } return true; };
  const swept = (from, to) => (from != null && to != null && fin(dir[from]?.v) && fin(dir[to]?.v) ? Math.abs(followed(from, to) ? dir[to].v - dir[from].v : turn(dir[to].v - dir[from].v)) * DEG : null);

  // Front (lead) side: the left for a right-hander.
  const F = hand === "left" ? { sh: "shR", el: "elR", wr: "wrR", hip: "hipR", kn: "knR", an: "anR" } : { sh: "shL", el: "elL", wr: "wrL", hip: "hipL", kn: "knL", an: "anL" };
  const B = hand === "left" ? { hip: "hipL", kn: "knL", an: "anL" } : { hip: "hipR", kn: "knR", an: "anR" };
  const around = (f) => median([idx - 2, idx - 1, idx, idx + 1, idx + 2].filter((i) => i >= 0 && i < ts.length).map(f));
  // A limb pointing at the camera looks short, and its angle means nothing.
  const angle = (a, b, c, ab, bc) => around((i) => {
    const p = joints[a][i], q = joints[b][i], w2 = joints[c][i];
    return dist(p, q) >= 0.6 * ab && dist(q, w2) >= 0.6 * bc ? jointAngle(p, q, w2) : null;
  });
  const head = ts.map((_, i) => mid(joints.eyeL[i], joints.eyeR[i]) || joints.nose[i]);
  const calm = pre.filter((i) => ts[i] >= contactT - 0.25 && head[i]);
  const spread = (k) => (calm.length >= 5 ? Math.max(...calm.map((i) => head[i][k])) - Math.min(...calm.map((i) => head[i][k])) : null);
  const headAcross = spread(0), headDrop = spread(1);
  const baseX = around((i) => mid(joints.anL[i], joints.anR[i])?.[0]);
  const headX = around((i) => head[i]?.[0]);
  const lineTilt = (a, b) => around((i) => {
    const p = joints[a][i], q = joints[b][i];
    return p && q ? Math.atan2(p[1] - q[1], Math.abs(p[0] - q[0]) || 1e-6) * DEG : null;
  });
  // Side-on shoulders look narrow from the bowler's end, chest-on ones wide.
  const open = (i) => { const d = dist(joints.shL[i], joints.shR[i]); return fin(d) ? Math.asin(Math.min(1, d / SHOULDER_M)) * DEG : null; };
  const first = pre.slice(0, 6);
  const openStart = median(first.map(open)), openHit = around(open);

  const start = topI != null ? Math.min(ts[topI], contactT - 0.1) : contactT - 0.3;
  const speed = batSpeed3d(raw, contactT, ball);
  const r = (n, k = 0) => (fin(n) ? Math.round(n * 10 ** k) / 10 ** k : null);
  const cms = (n) => r(fin(n) ? n * 100 : null);

  const lifted = topI != null && swept(topI, idx) >= 45;                    // else the bat was already down
  const bat = {
    kmh: speed.kmh, lowKmh: speed.low, highKmh: speed.high, sightings: speed.n, needKmh: speed.need, agrees: speed.agrees,
    handsKmh: r(peak(ts, handKmh, start - 0.05, contactT + 0.08)?.v),
    backliftDeg: lifted ? r(upDeg[topI]) : null, downswingMs: lifted ? r((contactT - ts[topI]) * 1000) : null,
    sweepDeg: lifted && followed(topI, idx) ? r(swept(topI, idx)) : null, throughDeg: r(post.length > 6 && post.some((i) => i > idx + 3 && fin(dir[i].v)) && followed(idx, ts.length - 1) ? Math.max(...post.map((i) => swept(idx, i) || 0)) : null),
    contactDeg: r(around((i) => upDeg[i])), seenShare: r(seenShare, 2),
  };
  const body = {
    headAcrossCm: cms(headAcross), headDropCm: cms(headDrop),
    headOffCm: cms(fin(headX) && fin(baseX) ? (headX - baseX) * (hand === "left" ? 1 : -1) : null),
    frontKneeDeg: r(angle(F.hip, F.kn, F.an, 0.4, 0.38)), backKneeDeg: r(angle(B.hip, B.kn, B.an, 0.4, 0.38)), frontElbowDeg: r(angle(F.sh, F.el, F.wr, 0.27, 0.24)),
    shoulderTiltDeg: r(lineTilt(F.sh, F.sh === "shL" ? "shR" : "shL")), hipTiltDeg: r(lineTilt(F.hip, B.hip)),
    shoulderOpenDeg: r(openHit), shoulderTurnDeg: fin(openStart) && fin(openHit) ? r(openHit - openStart) : null,
    feetApartCm: cms(around((i) => { const a = joints.anL[i], b = joints.anR[i]; return a && b ? Math.abs(a[0] - b[0]) : null; })),
  };
  const jointShare = raw.reduce((s, p) => s + [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16].filter((k) => p.joints[k]).length / 12, 0) / raw.length;
  const small = byBody * PERSON_H < 220;
  const confidence = r(Math.max(0.2, Math.min(0.85, 0.2 + 0.2 * seenShare + 0.1 * measuredReach + 0.2 * jointShare + (scale === "stumps" ? 0.1 : 0) + (small ? 0 : 0.05) - (missed ? 0.1 : 0))), 2);

  const notes = [];
  if (fin(body.headAcrossCm)) notes.push(body.headAcrossCm <= 12 ? { tone: "good", text: `Head steady: ${body.headAcrossCm} cm sideways in the last quarter second.` } : { tone: "warn", text: `Head moved ${body.headAcrossCm} cm sideways in the last quarter second.` });
  if (fin(body.headOffCm) && Math.abs(body.headOffCm) >= 20) notes.push({ tone: "note", text: `At contact the head was ${Math.abs(body.headOffCm)} cm to the ${body.headOffCm > 0 ? "off" : "leg"} side of the feet.` });
  if (fin(body.frontKneeDeg)) notes.push(body.frontKneeDeg < 160 ? { tone: "note", text: `Front knee bent to ${body.frontKneeDeg}° at contact.` } : { tone: "note", text: `Front leg nearly straight at contact (${body.frontKneeDeg}°).` });

  // The body at contact, in metres from between the feet, for the drawing.
  const foot = [baseX ?? hip0(joints, idx)?.[0] ?? 0, Math.min(...[joints.anL[idx]?.[1], joints.anR[idx]?.[1]].filter(fin), Infinity)];
  const place = (q) => (q ? [r(q[0] - foot[0], 3), r(q[1] - (fin(foot[1]) ? foot[1] : 0) + 0.08, 3)] : null);

  return {
    contactT, missed, scale, confidence, bat, body, notes,
    figure: raw[idx].joints.map((q) => place(m(q))),
    series: ts.map((t, i) => ({ ms: r((t - contactT) * 1000), hands: r(handKmh[i]), up: r(upDeg[i]) })),
    path: ts.map((t, i) => ({ ms: r((t - contactT) * 1000), hands: place(hands[i]), tip: place(tip[i]), head: place(head[i]) })),
    limits: "Seen from one camera behind the bowler: movement straight towards or away from it is not visible, so hand speed is at least this value. Bat speed adds the tilt read from how short the bat looks, and is an estimate.",
  };
}
