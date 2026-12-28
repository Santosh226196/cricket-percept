// Hits whose landing place is known, filmed by a made-up phone: only the pixels go in.
import test from "node:test";
import assert from "node:assert/strict";
import { analyseClipTracks } from "../src/lib/clipAnalysis.js";
import { ballFlight } from "../src/lib/flight3d.js";
import { ballTravel } from "../src/lib/ballTravel.js";
import { predictRuns } from "../src/lib/match.js";
import { fitLaunch, groundRun, shotResult } from "../src/lib/cricketMath.js";

const W = 2160, H = 3840, F = 3000, CAM_H = 1.6, TILT = (-4 * Math.PI) / 180, STUMPS = 15, D = 0.067, G = 9.81, DRAG = 0.02;
const pixel = (x, y, z) => {
  const down = CAM_H - y, depth = z * Math.cos(TILT) + down * Math.sin(TILT), low = down * Math.cos(TILT) - z * Math.sin(TILT);
  return { u: W / 2 + (F * x) / depth, v: H / 2 + (F * low) / depth, d: (F * D) / depth };
};
/** Bowled at 60 km/h, hit at `kmh` up at `up`, `side` degrees to the right of the camera; filmed for `film` s after. */
function hit({ kmh, up, side = 0, film = 0.5, jitter = 0.6, keep = 0.8, back = 0.65 }) {
  const pts = [], h = 1 / 2400, at = [0, 0.8, STUMPS - 1];
  let p = [0, 2, 2.2], v = [0, -0.6, 60 / 3.6], t = 0, i = 0, bounceT = null, contactT = null, landT = null, carry = null;
  const touch = [];
  while (t < 6 && (contactT == null || t < contactT + 4)) {
    if (t >= i / 60 - 1e-9) {
      const q = pixel(...p), j = jitter * (i % 2 ? 1 : -1);
      if (contactT == null || t <= contactT + film) pts.push({ t: i / 60, u: q.u + j, v: q.v - j, d: q.d });
      i++;
    }
    if (contactT == null && p[2] >= at[2]) {
      contactT = t; at[0] = p[0]; at[1] = p[1];
      const s = kmh / 3.6, a = (up * Math.PI) / 180, b = (side * Math.PI) / 180;
      v = [s * Math.cos(a) * Math.sin(b), s * Math.sin(a), -s * Math.cos(a) * Math.cos(b)];
    }
    const k = DRAG * Math.hypot(...v);
    v = [v[0] - k * v[0] * h, v[1] - (G + k * v[1]) * h, v[2] - k * v[2] * h];
    p = p.map((c, n) => c + v[n] * h); t += h;
    if (p[1] < D / 2 && v[1] < 0) {
      p[1] = D / 2; v[1] *= -back;
      if (contactT == null) { v[2] *= 0.85; bounceT ??= t; } else {
        v[0] *= keep; v[2] *= keep;
        const m = Math.hypot(p[0] - at[0], p[2] - at[2]);
        if (carry == null) { carry = m; landT = t; }
        touch.push({ t: t - contactT, m, ms: Math.hypot(v[0], v[2]) });
      }
    }
  }
  const box = [-0.35, 0.35].map((x) => pixel(x + 0.35, 0, STUMPS - 1)), head = pixel(0.35, 1.6, STUMPS - 1);
  const area = [box[0].u, head.v, box[1].u, box[0].v], c = pixel(...at);
  return { carry, touch, clip: {
    width: W, height: H, points: pts, pts, detector: "colour-path", lens: { focalPx: F },
    ballPath: { colour: "yellow", bounceT, contactT, contactU: c.u, contactV: c.v, landT: landT <= contactT + film - 0.05 ? landT : null },
    players: { detector: "yolo", batter: area, ballReachedBatter: true, batterPick: { reliable: true }, batterTrack: pts.map((q) => ({ t: q.t, box: area })), swing: [], swingT: contactT },
  } };
}
const analyse = (clip) => {
  const r = analyseClipTracks(clip, { cam: { f: 1068, height: 1.6, tiltDeg: 5, z0: 24.12, facing: -1 }, cameraEnd: "bowler", lockEnd: true, side: "both", hand: "right", ropeM: 65, fieldKey: "open" });
  assert.ok(r.ok, r.reason);
  return r.ball;
};

for (const o of [{ kmh: 60, up: 25 }, { kmh: 80, up: 20, side: 12 }, { kmh: 95, up: 30 }, { kmh: 45, up: 40, side: -20 }]) {
  test(`hit at ${o.kmh} km/h and ${o.up}°: the carry is where it came down, counted from the bat`, () => {
    const { carry, clip } = hit(o), s = analyse(clip).shotResult;
    assert.ok(Math.abs(s.exitKmh - o.kmh) < o.kmh * 0.06, `${s.exitKmh} km/h`);
    assert.ok(Math.abs(s.distance - carry) < Math.max(0.8, carry * 0.1), `${s.distance.toFixed(1)} m, really ${carry.toFixed(1)}`);
  });
}

test("the speed off the bat is not its average, so drag is counted once", () => {
  const h = 1 / 2400, pts = [];
  let x = 0, y = 0.8, z = 1, vx = 0, vy = 8, vz = 24;
  for (let n = 0; n <= 0.6 / h; n++) {
    if (n % 40 === 0) pts.push({ t: n * h, x, y, z });
    const k = DRAG * Math.hypot(vx, vy, vz);
    vx -= k * vx * h; vy -= (G + k * vy) * h; vz -= k * vz * h; x += vx * h; y += vy * h; z += vz * h;
  }
  const s = fitLaunch(pts, { drag: DRAG });
  assert.ok(Math.abs(Math.hypot(s.vy, s.vz) - Math.hypot(8, 24)) < 0.3);
  assert.ok(Math.hypot(fitLaunch(pts).vy, fitLaunch(pts).vz) < Math.hypot(8, 24) - 2);
});

test("a shot is not longer because the bat met the ball in front of the stumps", () => {
  const at = (z0) => Array.from({ length: 12 }, (_, i) => { const t = i / 60; return { t, x: 0, y: 0.8 + 5 * t - (G * t * t) / 2, z: z0 + 15 * t }; });
  assert.ok(Math.abs(shotResult(at(0)).distance - shotResult(at(2.5)).distance) < 0.05);
});

test("a ball seen to land and bounce again runs on at the speed the ground left it", () => {
  const { touch, clip } = hit({ kmh: 24, up: 12, side: 15, film: 1.2 });
  const ball = analyse(clip), s = ball.shotResult;
  assert.ok(s.after, "the second touch was used");
  assert.ok(Math.abs(s.after.ms - touch[0].ms) < touch[0].ms * 0.1, `${s.after.ms} m/s, really ${touch[0].ms}`);
  assert.equal(s.seen.ground, true);
  assert.ok(Math.abs(s.seen.m - touch[1].m) < 0.6, `${s.seen.m} m, really ${touch[1].m}`);
  const o = { ropeM: 65, fieldKey: "open" }, play = predictRuns(ball, o), travel = ballTravel(ball, ballFlight(ball, { ...o, play }), { ...o, play });
  assert.ok(Math.abs(travel.metresAt(travel.batT + touch[1].t) - touch[1].m) < 1, "the replay is where the ball really was");
});

test("without a second touch the ground is still an estimate", () => {
  const s = analyse(hit({ kmh: 60, up: 25 }).clip).shotResult;
  assert.equal(s.after, undefined); assert.equal(s.seen.ground, false);
});

test("later bounces cost speed too, and a hop starts as it was measured", () => {
  const run = groundRun(10, 30, { after: { ms: 7, upMs: 4 }, drag: 0, dt: 0.01 });
  const v = (t) => { const i = run.findIndex((p) => p.t >= t); return (run[i + 1].s - run[i].s) / (run[i + 1].t - run[i].t); };
  assert.ok(Math.abs(v(0.2) - 7) < 0.05);
  assert.ok(v(1.0) < 7 * 0.93 && v(1.0) > 7 * 0.8, `${v(1.0)}`);
});
