// Balls whose truth is known, thrown through the whole analysis: the flight is
// worked out in metres, filmed by a made-up phone, and only the pixels go in.
import test from "node:test";
import assert from "node:assert/strict";
import { analyseClipTracks } from "../src/lib/clipAnalysis.js";
import { umpireCalls } from "../src/lib/umpire.js";

const W = 2160, H = 3840, F = 3000, CAM_H = 1.6, TILT = (-4 * Math.PI) / 180, STUMPS = 15, D = 0.067, G = 9.81, DRAG = 0.02;
/** x right, y up, z metres from the camera -> pixels. */
const pixel = (x, y, z) => {
  const down = CAM_H - y, depth = z * Math.cos(TILT) + down * Math.sin(TILT), low = down * Math.cos(TILT) - z * Math.sin(TILT);
  return { u: W / 2 + (F * x) / depth, v: H / 2 + (F * low) / depth, d: (F * D) / depth };
};
/** Thrown from 2.2 m in front of the camera. Off is to the left for a right-hander seen from here. */
function throwBall({ kmh, drop = 0, off = 0, from = 2.0, jitter = 0.6, past = -0.2 }) {
  const speed = kmh / 3.6, th = (drop * Math.PI) / 180, flat = speed * Math.cos(th);
  const reach = STUMPS - 1 - 2.2;
  let p = [0, from, 2.2], v = [(-off / reach) * flat, -speed * Math.sin(th), flat], t = 0, bounceT = null, i = 0;
  const pts = [], h = 1 / 2400;
  const end = STUMPS + past;
  while (p[2] < end && t < 3) {
    if (t >= i / 60 - 1e-9) { const q = pixel(...p), j = jitter * (i % 2 ? 1 : -1); pts.push({ t: 0.5 + i / 60, u: q.u + j, v: q.v - j, d: q.d }); i++; }
    const k = DRAG * Math.hypot(...v);
    v = [v[0] - k * v[0] * h, v[1] - (G + k * v[1]) * h, v[2] - k * v[2] * h];
    p = p.map((c, n) => c + v[n] * h); t += h;
    if (p[1] < D / 2 && v[1] < 0) { p[1] = D / 2; v[1] *= -0.6; v[2] *= 0.85; bounceT ??= 0.5 + t; }
  }
  const foot = pixel(0.35, 0, STUMPS - 1), head = pixel(0.35, 1.6, STUMPS - 1), half = (foot.v - head.v) * 0.18;
  const box = [foot.u - half, head.v, foot.u + half, foot.v];
  const last = pts[pts.length - 1].t;
  return {
    width: W, height: H, points: pts, pts, detector: "colour-path", lens: { focalPx: F },
    ballPath: { colour: "yellow", bounceT, contactT: null, landT: null, missed: true },
    players: { detector: "yolo", batter: box, ballReachedBatter: true, missed: true, batterPick: { reliable: true },
      batterTrack: pts.map((q) => ({ t: q.t, box })), swing: [], swingT: last - 0.02 },
  };
}
const analyse = (ball) => {
  const r = analyseClipTracks(ball, { cam: { f: 1068, height: 1.6, tiltDeg: 5, z0: 24.12, facing: -1 }, cameraEnd: "bowler", lockEnd: true, side: "both", hand: "right", ropeM: 65, fieldKey: "medium" });
  assert.ok(r.ok, r.reason);
  r.ball.players ??= ball.players;
  const calls = Object.fromEntries(umpireCalls(r.ball).calls.map((c) => [c.id, c]));
  return { ball: r.ball, calls };
};

for (const kmh of [45, 60, 90, 120]) {
  test(`a ball let go at ${kmh} km/h reads as that speed, not its average over the pitch`, () => {
    const { ball } = analyse(throwBall({ kmh, drop: kmh > 80 ? 4 : 0 }));
    assert.equal(ball.pace.method, "release");
    assert.ok(Math.abs(ball.pace.kmh - kmh) < kmh * 0.06, `${ball.pace.kmh} km/h`);
    assert.equal(ball.speed, Math.round(ball.pace.kmh));
  });
}
test("a ball that pitches is not a full toss, and its length is where it pitched", () => {
  const { ball, calls } = analyse(throwBall({ kmh: 60, drop: 2 }));
  assert.match(calls.fulltoss.verdict, /bounced/);
  assert.ok(ball.lengthM > 1 && ball.lengthM < 9, `${ball.lengthM}`);
  assert.match(calls.bye.verdict, /Bye/);
});
test("a ball that never pitches is a full toss, and a low one is legal", () => {
  const { calls } = analyse(throwBall({ kmh: 100, drop: 1 }));
  assert.equal(calls.fulltoss.verdict, "Full toss");
  assert.ok(!/^No-ball/.test(calls.noball.verdict), calls.noball.verdict);
});
test("a full toss followed well past the batter keeps its speed, and is judged where it passed", () => {
  const { ball, calls } = analyse(throwBall({ kmh: 115, drop: 0, past: 3.5 }));
  assert.ok(Math.abs(ball.pace.kmh - 115) < 8, `${ball.pace.kmh} km/h`);
  assert.equal(calls.fulltoss.verdict, "Full toss");
  assert.equal(calls.wide.verdict, "Not wide");
  assert.match(analyse(throwBall({ kmh: 115, drop: 0, off: 1.5, past: 3.5 })).calls.wide.verdict, /^Wide/);
});
test("a full toss over the waist is a no-ball even when nobody hits it", () => {
  const { calls } = analyse(throwBall({ kmh: 110, drop: -2 }));
  assert.equal(calls.fulltoss.verdict, "Full toss");
  assert.match(calls.noball.verdict, /above waist/);
});
test("a full toss wide of off is a wide, and one down the middle is not", () => {
  assert.match(analyse(throwBall({ kmh: 100, drop: 1, off: 1.5 })).calls.wide.verdict, /^Wide/);
  assert.equal(analyse(throwBall({ kmh: 100, drop: 1, off: 0.2 })).calls.wide.verdict, "Not wide");
});
test("wide of off, wide of leg, and straight", () => {
  assert.match(analyse(throwBall({ kmh: 70, off: 1.4 })).calls.wide.verdict, /^Wide/);
  assert.match(analyse(throwBall({ kmh: 70, off: -1.1 })).calls.wide.verdict, /^Wide/);
  assert.equal(analyse(throwBall({ kmh: 70, off: 0.3 })).calls.wide.verdict, "Not wide");
});
