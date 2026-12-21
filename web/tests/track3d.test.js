import test from "node:test";
import assert from "node:assert/strict";
import { compactTrack, flightPointAt, thin, view3D } from "../src/lib/track3d.js";
import { oversWithBalls, ballChipText } from "../src/lib/match.js";

test("thin keeps first and last and caps the count", () => {
  const pts = Array.from({ length: 200 }, (_, i) => ({ t: i / 100, x: i, y: 1, z: 20 - i / 10 }));
  const out = thin(pts, 30);
  assert.ok(out.length <= 31);
  assert.equal(out[0].x, 0);
  assert.equal(out[out.length - 1].x, 199);
});

test("3D replay interpolation follows flight timestamps and clamps its endpoints", () => {
  const path = [
    { t: 1, x: 0, y: 1, z: 2 },
    { t: 2, x: 10, y: 3, z: 4 },
    { t: 4, x: 20, y: 5, z: 8 },
  ];
  assert.deepEqual(flightPointAt(path, 0), { t: 1, x: 0, y: 1, z: 2 });
  assert.deepEqual(flightPointAt(path, 0.5), { t: 2.5, x: 12.5, y: 3.5, z: 5 });
  assert.deepEqual(flightPointAt(path, 1.5), { t: 4, x: 20, y: 5, z: 8 });
  assert.equal(flightPointAt([], 0.5), null);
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

test("a gated-away carry is not stored as a measured wagon landing", () => {
  const path = Array.from({ length: 30 }, (_, i) => ({ t: i / 100, x: 0.2 * i, y: 1, z: 0.4 * i }));
  const ball = { side: "batting", carry: null, angleDeg: 35,
    shotResult: { path, distance: 42, direction: { angleDeg: 35, region: "Cover" } } };
  const stored = compactTrack(ball);
  assert.equal(stored.shot.angleDeg, 35);
  assert.equal(stored.shot.distance, undefined);
  assert.equal(stored.shot.carryUnavailable, true);
});

test("view3D rebuilds a flight from stored angles", () => {
  const ball = {
    side: "batting", carry: 40, angleDeg: 30, shot: "Mid-off",
    pace: { kmh: 140 },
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

test("a rebuilt bowl needs measured pace: no fabricated default speed", () => {
  const ball = {
    side: "bowling",
    angles: { bowl: { points: { release: { z: 20.12, y: 2.2, xr: 0.3 }, bounce: { z: 6, xr: 0.05 } }, stumps: { xr: 0, y: 0.5 } } },
  };
  assert.equal(view3D(ball, { want: "bowler" }), null);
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

test("a shot stored with the camera end reversed is turned to start at the striker", async () => {
  const { fixReversedShot, shotReversed } = await import("../src/lib/track3d.js");
  // Logged from the wrong end: contact at z≈18 (bowler's end), angle −102°.
  const path = [{ t: 0, x: 0.2, y: 1, z: 18 }, { t: 0.5, x: -3.5, y: 3, z: 17.2 }, { t: 1, x: -7.3, y: 0.04, z: 16.4 }];
  const ball = { side: "batting", contact: true, angleDeg: -102, shot: "Behind square leg", carry: 18,
    track: { shot: { flight: [], path, angleDeg: -102, region: "Behind square leg", distance: 18 } } };
  assert.equal(shotReversed(path), true);
  const fixed = fixReversedShot(ball);
  assert.equal(fixed.angleDeg, 78);
  assert.equal(fixed.shot, "Point");
  assert.ok(fixed.track.shot.path[0].z < 3);
  assert.ok(Math.abs(fixed.carry - 8) <= 1, `carry ${fixed.carry}`);
  const v = view3D(fixed, { want: "batter" });
  assert.ok(v.report.path[0].z < 3);
  // A shot that already starts at the striker is untouched.
  assert.equal(fixReversedShot(fixed), fixed);
  // view3D repairs an unrepaired record on the fly too.
  assert.ok(view3D(ball, { want: "batter" }).report.path[0].z < 3);
});

test("shot path lands on the same bearing as the shot angle", async () => {
  const { alignShotToAngle } = await import("../src/lib/track3d.js");
  // Landing drifted to 0° (straight) while the shot was read at 40° off side.
  const path = [{ t: 0, x: 0, y: 1, z: 1 }, { t: 1, x: 0, y: 0.04, z: 21 }];
  for (const hand of ["right", "left"]) {
    const out = alignShotToAngle({ path, angleDeg: 40 }, hand);
    const l = out.path[1];
    const rel = (Math.atan2((hand === "left" ? -1 : 1) * l.x, l.z - 1) * 180) / Math.PI;
    assert.ok(Math.abs(rel - 40) < 0.5, `${hand}: ${rel}`);
    assert.ok(Math.abs(Math.hypot(l.x, l.z - 1) - 20) < 0.05);
  }
});
