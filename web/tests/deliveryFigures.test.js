// Every figure of a delivery whose truth is known: flown in metres, filmed by a made-up phone, only pixels go in.
import test from "node:test";
import assert from "node:assert/strict";
import { analyseClipTracks } from "../src/lib/clipAnalysis.js";
import { ballFigures } from "../src/lib/ballFigures.js";
import { bounceMoment } from "../src/lib/bounceSeen.js";

const W = 2160, H = 3840, F = 3000, CAM_H = 1.6, TILT = (-4 * Math.PI) / 180, STUMPS = 15, D = 0.067, G = 9.81, DRAG = 0.02, DEG = 180 / Math.PI;
const TALL = 1.6;                                  // the height the app takes a batter in the stance to be
const pixel = (x, y, z) => {
  const down = CAM_H - y, depth = z * Math.cos(TILT) + down * Math.sin(TILT), low = down * Math.cos(TILT) - z * Math.sin(TILT);
  return { u: W / 2 + (F * x) / depth, v: H / 2 + (F * low) / depth, d: (F * D) / depth };
};
/** phase: how far between two frames it is let go; turn: degrees toward off at the bounce; from: the video starts this many seconds in. */
function bowl({ kmh = 50, drop = -4, off = 0.2, phase = 0.4, turn = 0, from = 0, front = 1, jitter = 0.5 }) {
  const s = kmh / 3.6, a = drop / DEG, h = 1 / 4800, pts = [], T = { kmh };
  let p = [0, 2, 2.2], v = [(-off / 11.8) * s, -s * Math.sin(a), s * Math.cos(a)], t = 0, i = 0, contact = null;
  while (contact == null || t < contact + 0.4) {
    if (t >= (i + phase) / 60 - 1e-9) { const q = pixel(...p), j = i % 2 ? jitter : -jitter; if (t >= from) pts.push({ t: t - from, u: q.u + j, v: q.v - j, d: q.d }); i++; }
    if (contact == null && p[2] >= STUMPS - front) { contact = t; Object.assign(T, { contact: t - from, height: p[1] }); v = [2, 6, -14]; }
    const k = DRAG * Math.hypot(...v);
    v = [v[0] - k * v[0] * h, v[1] - (G + k * v[1]) * h, v[2] - k * v[2] * h]; p = p.map((c, n) => c + v[n] * h); t += h;
    if (p[1] < D / 2 && v[1] < 0 && T.bounce == null) {
      Object.assign(T, { bounce: t - from, length: STUMPS - p[2], line: -p[0], into: Math.hypot(...v) * 3.6, inDeg: Math.atan2(-v[1], v[2]) * DEG });
      v = [v[0] * 0.7 - v[2] * 0.7 * Math.tan(turn / DEG), -0.6 * v[1], v[2] * 0.7];
      Object.assign(T, { off: Math.hypot(...v) * 3.6, outDeg: Math.atan2(v[1], v[2]) * DEG });
    }
  }
  const near = (at) => pts.reduce((a, q) => (Math.abs(q.t - at) < Math.abs(a.t - at) ? q : a)), hit = near(T.contact);
  const foot = pixel(0.35, 0, STUMPS - 1), head = pixel(0.35, TALL, STUMPS - 1), half = (foot.v - head.v) * 0.18, box = [foot.u - half, head.v, foot.u + half, foot.v];
  return { T, pts, clip: { width: W, height: H, points: pts, pts, detector: "colour-path", lens: { focalPx: F },
    ballPath: { colour: "yellow", bounceT: near(T.bounce).t, contactT: hit.t, contactU: hit.u, contactV: hit.v, landT: null },
    players: { detector: "yolo", batter: box, ballReachedBatter: true, batterPick: { reliable: true }, batterTrack: pts.map((q) => ({ t: q.t, box })), swing: [], swingT: hit.t } } };
}
const analyse = (clip, hand = "right") => {
  const r = analyseClipTracks(clip, { cam: { f: 1068, height: 1.6, tiltDeg: 5, z0: 24.12, facing: -1 }, cameraEnd: "bowler", lockEnd: true, side: "both", hand, ropeM: 65, fieldKey: "open" });
  assert.ok(r.ok, r.reason);
  return r.ball;
};
const close = (got, want, by, what) => assert.ok(Math.abs(got - want) <= by, `${what}: ${got}, really ${want.toFixed(2)}`);

for (const o of [{ kmh: 45, drop: -8 }, { kmh: 50, phase: 0, turn: 5 }, { kmh: 60, drop: 1, phase: 0.9, turn: -6, off: -0.2 }]) {
  test(`${o.kmh} km/h: speeds, length, line and angles are what they were`, () => {
    const { T, clip } = bowl(o), b = analyse(clip), v = b.deliverySpeeds, a = b.angles.bowl;
    close(b.pace.kmh, T.kmh, T.kmh * 0.05, "release"); close(v.pitchKmh, T.into, T.into * 0.05, "into the pitch"); close(v.offPitchKmh, T.off, T.off * 0.1, "off the pitch");
    close(b.lengthM, T.length, 0.25, "length"); close(b.bounce.xr, T.line, 0.04, "line"); close(v.toBatS, T.contact - T.bounce, 0.02, "bounce to batter");
    close(a.entryDeg, T.inDeg, 1.5, "angle in"); close(a.bounceDeg, T.outDeg, 4, "angle out"); close(a.deviationDeg, o.turn ?? 0, 1.5, "turn"); close(a.impact.y, T.height, 0.1, "height at the bat");
  });
}
test("the length does not depend on where between two frames the ball pitched", () => {
  const miss = Array.from({ length: 8 }, (_, i) => { const { T, clip } = bowl({ phase: i / 8 }); return analyse(clip).lengthM - T.length; });
  assert.ok(Math.max(...miss.map(Math.abs)) < 0.2, miss.map((m) => m.toFixed(2)).join());
});
test("a video that starts just before the bounce still gives the length and a rough speed, and no release height", () => {
  const { T } = bowl({}), late = bowl({ from: T.bounce - 0.1 }), b = analyse(late.clip), a = b.angles.bowl;
  close(b.lengthM, late.T.length, 0.3, "length");
  assert.equal(b.pace.brief, true); close(b.pace.kmh, T.kmh, T.kmh * 0.35, "rough speed");
  assert.equal(a.releaseHeightM, null);
  const rows = Object.fromEntries(ballFigures(b)[0].rows.map((r) => [r.label, r]));
  assert.equal(rows["Release height"].kind, "none"); assert.equal(rows["Ball speed"].kind, "estimate"); assert.equal(rows.Length.kind, "measured");
});
test("hit as it pitched: no angle or speed off the pitch is made up", () => {
  const { T } = bowl({}), b = analyse(bowl({ front: T.length - 0.7 }).clip);
  assert.equal(b.angles.bowl.bounceDeg, null); assert.equal(b.angles.bowl.deviationDeg, null); assert.equal(b.deliverySpeeds.offPitchKmh, null);
  assert.ok(b.deliverySpeeds.pitchKmh > 0);
});
test("the turn is mirrored for a left-hander", () => {
  const { clip } = bowl({ turn: 6 });
  assert.ok(analyse(clip).angles.bowl.deviationDeg > 4); assert.ok(analyse(clip, "left").angles.bowl.deviationDeg < -4);
});
test("the bounce is placed between frames, and not at all from too few", () => {
  const { T, pts, clip } = bowl({ phase: 0.5 }), m = bounceMoment(pts, clip.ballPath);
  close(m.t, T.bounce, 0.003, "moment");
  assert.equal(bounceMoment(pts.slice(0, 4), clip.ballPath), null);
});
