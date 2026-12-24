// A hit ball seen for a few frames only, before the bowler's back hides it: it
// is still a hit, with an approximate direction, and never a dot ball.
import test from "node:test";
import assert from "node:assert/strict";
import { analyseClipTracks, briefShot } from "../src/lib/clipAnalysis.js";
import { fitFlight } from "../src/lib/flightFit.js";
import { rankShots } from "../src/lib/shotCatalog.js";

const W = 720, H = 1280, F = 998, CAM_H = 1.6, DIST = 10, Z0 = 11, D = 0.0713, FPS = 30, HORIZON = H / 2;
const px = (x, y, z, t) => { const zc = Z0 - z; return { t, u: W / 2 - (F * x) / zc, v: HORIZON + (F * (CAM_H - y)) / zc, d: (F * D) / zc }; };
const box = [W / 2 + 20, HORIZON, W / 2 + 75, HORIZON + (F * CAM_H) / DIST];
const TB = 0.5, TC = 0.81;

/** 10 m/s down the pitch, met at z = 0.9; `frames` of the shot are seen. */
function clip(shot, frames, sizeOff = 1) {
  const pts = [], at = (t) => {
    if (t < TB) return [0, 2 + ((0.04 - 2 + 4.905 * TB * TB) / TB) * t - 4.905 * t * t, 9 - 10 * t];
    if (t <= TC) { const s = t - TB; return [0, 0.04 + 3 * s - 4.905 * s * s, 4 - 10 * s]; }
    const s = t - TC, y0 = at(TC)[1];
    return [shot[0] * s, Math.max(0.04, y0 + shot[1] * s - 4.905 * s * s), 0.9 + shot[2] * s];
  };
  let seen = 0;
  for (let i = 0; seen < frames; i++) {
    const t = i / FPS, p = px(...at(t), t);
    if (t > TC) { seen++; p.d *= sizeOff; }
    pts.push(p);
  }
  const c = px(...at(TC), TC);
  return { pts, alternatives: [], width: W, height: H, lens: { focalPx: F },
    players: { detector: "yolo", batter: box, batterTrack: pts.map((p) => ({ t: p.t, box })), ballReachedBatter: true, contact: { t: TC } },
    ballPath: { colour: "white", bounceT: TB, contactT: TC, contactU: c.u, contactV: c.v, landT: null, missed: false } };
}
const opts = { cam: { f: 1068, height: CAM_H, tiltDeg: 5, z0: 24.12, facing: -1 }, cameraEnd: "bowler", lockEnd: true, side: "both", hand: "right", ropeM: 30, fieldKey: "open" };

for (const [name, shot, frames] of [["square on the off side", [20, 1, 1], 3], ["forward on the off side", [15, 1, 14], 3], ["to the leg side", [-18, 2, 6], 2]]) {
  test(`${frames} frames of a hit ${name} are a shot, marked approximate`, () => {
    const r = analyseClipTracks(clip(shot, frames), opts), b = r.ball;
    assert.ok(r.ok, r.reason);
    assert.equal(b.contact, true);
    assert.notEqual(b.shot, "DOT BALL");
    assert.equal(Math.sign(b.angleDeg), Math.sign(shot[0]), `angle ${b.angleDeg}`);
    const real = (Math.atan2(shot[0], shot[2]) * 180) / Math.PI, off = Math.abs(b.angleDeg - real);
    assert.ok(off <= 35, `${b.angleDeg} for ${real}`);
    assert.deepEqual([b.directionQuality.ok, b.directionQuality.approx, b.directionQuality.frames], [false, true, frames]);
    assert.match(b.directionQuality.reason, new RegExp(`only ${frames} frames`));
    assert.ok(b.shotResult.errors.angleDeg >= 15);
  });
}

test("wrong ball sizes do not send a ground ball behind the batter", () => {
  // Half hidden, the ball looks a third smaller: as if it flew far away.
  const r = analyseClipTracks(clip([14, -3, 12], 3, 0.65), opts);
  assert.ok(r.ok && Math.abs(r.ball.angleDeg) < 100, `angle ${r.ball?.angleDeg}`);
});

test("a hit seen for a single frame is not called a dot ball", () => {
  const b = analyseClipTracks(clip([20, 1, 1], 1), opts).ball;
  assert.equal(b.contact, true);
  assert.notEqual(b.shot, "DOT BALL");
  assert.equal(b.runs, null);
  assert.equal(b.dot, null);
});

test("the fit is only used for short looks", () => {
  const cam = { f: F, cx: W / 2, cy: H / 2, height: CAM_H, tiltDeg: 0, batterDist: DIST, calibrated: "lens" };
  const c = clip([20, 1, 1], 9);
  assert.equal(briefShot(c.pts, cam, c.ballPath), null);
  assert.equal(fitFlight(c.pts.slice(-3), cam, { t0: TC, z0: DIST, ballD: D, drag: 0.006 }), null);
});

test("a ball that left much faster than it came is not called an edge", () => {
  const ev = { angle: 79, angleApprox: true, angleSd: 24, launch: -4, contactH: 0.4, lengthM: 2 };
  const edge = (exit, pace) => rankShots({ ...ev, exit, pace }).ranked.find((r) => r.shot.id === "outside_edge");
  assert.equal(edge(86, 34.5), undefined);
  assert.ok(edge(86, 95));
});
