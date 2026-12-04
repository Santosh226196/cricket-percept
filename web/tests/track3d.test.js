import test from "node:test";
import assert from "node:assert/strict";
import { compactTrack, thin, view3D } from "../src/lib/track3d.js";
import { oversWithBalls, ballChipText } from "../src/lib/match.js";

test("thin keeps first and last and caps the count", () => {
  const pts = Array.from({ length: 200 }, (_, i) => ({ t: i / 100, x: i, y: 1, z: 20 - i / 10 }));
  const out = thin(pts, 30);
  assert.ok(out.length <= 31);
  assert.equal(out[0].x, 0);
  assert.equal(out[out.length - 1].x, 199);
});

test("compact track survives JSON and replays as a bowling view", () => {
  const path = Array.from({ length: 50 }, (_, i) => ({ t: i / 100, x: 0.1, y: Math.max(0.04, 2 - i * 0.05), z: 20 - i * 0.4 }));
  const ball = { side: "bowling", report: { path, bounce: { t: 0.39, x: 0.1, y: 0.04, z: 4.4 } }, path };
  const stored = JSON.parse(JSON.stringify({ ...ball, track: compactTrack(ball), report: undefined, path: undefined }));
  const v = view3D(stored);
  assert.equal(v.mode, "bowler");
  assert.equal(v.report.bounce.z, 4.4);
  assert.ok(v.report.path.length > 5);
  assert.equal(v.synthetic, false);
});

test("view3D rebuilds a flight from stored angles", () => {
  const ball = {
    side: "batting", carry: 40, angleDeg: 30, shot: "Mid-off",
    angles: {
      bowl: { points: { release: { z: 20.12, y: 2.2, xr: 0.3 }, bounce: { z: 6, xr: 0.05 } }, stumps: { xr: 0, y: 0.5 } },
      bat: { shotDeg: 30, maxHeightM: 6, hangS: 2 },
    },
  };
  const bat = view3D(ball, { hand: "right" });
  assert.equal(bat.mode, "batter");
  assert.equal(bat.synthetic, true);
  assert.ok(bat.report.path[bat.report.path.length - 1].z > 30);
  const bowl = view3D(ball, { hand: "left", want: "bowler" });
  assert.equal(bowl.mode, "bowler");
  assert.equal(bowl.report.path[0].x, -0.3, "left-hander mirrors x");
  assert.equal(view3D({ side: "bowling" }), null);
});

test("per-ball labels follow overs, extras do not use a ball", () => {
  const log = [
    { runs: 1 }, { runs: 0 }, { runs: 1, extraType: "Wide", legalBall: false }, { runs: 4 },
    { runs: -1 }, { runs: 6 }, { runs: 0 }, { runs: 2 },
  ];
  const overs = oversWithBalls(log);
  assert.equal(overs.length, 2);
  assert.deepEqual(overs[0].balls.map((b) => b.label), ["0.1", "0.2", "0.3", "0.3", "0.4", "0.5", "0.6"]);
  assert.deepEqual(overs[0].balls.map((b) => b.chip), ["1", "•", "1wd", "4", "W", "6", "•"]);
  assert.equal(overs[0].runs, 12);
  assert.equal(overs[0].wickets, 1);
  assert.equal(overs[1].balls[0].label, "1.1");
  assert.equal(ballChipText({ runs: 2, extraType: "Leg-bye" }), "2lb");
});
