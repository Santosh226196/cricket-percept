import test from "node:test";
import assert from "node:assert/strict";
import { applyShotDirection } from "../src/lib/shotFix.js";

const dotBall = { id: "b1", side: "batting", hand: "right", runs: 0, batterRuns: 0, dot: true, angleDeg: null, shot: "DOT BALL", contact: false };

test("a ball with no direction gets one from a tap", () => {
  const b = applyShotDirection(dotBall, { angleDeg: 18, distanceM: 30, type: "ground" });
  assert.equal(b.angleDeg, 18);
  assert.equal(b.shot, "Mid-off");
  assert.equal(b.contact, true);
  assert.equal(b.directionSet, true);
  assert.ok(b.runDetail.projection, "projection for the 3D ground and the card");
  assert.equal(b.runs, b.runDetail.runs);
  assert.equal(dotBall.angleDeg, null, "the input ball is not changed");
});

test("mid-on is leg side and mid-off is off side, for either hand", () => {
  for (const hand of ["right", "left"]) {
    const on = applyShotDirection({ ...dotBall, hand }, { angleDeg: -18, distanceM: 30 });
    const off = applyShotDirection({ ...dotBall, hand }, { angleDeg: 18, distanceM: 30 });
    assert.equal(on.shot, "Mid-on");
    assert.equal(off.shot, "Mid-off");
    assert.ok(on.runDetail.projection.landing.x < 0 && off.runDetail.projection.landing.x > 0);
  }
});

test("a wrong tracked direction is replaced everywhere it is stored", () => {
  const tracked = {
    ...dotBall, runs: 1, batterRuns: 1, dot: false, angleDeg: -20, shot: "Mid-on", contact: true,
    angles: { bat: { shotDeg: -20, region: "Mid-on", shotSide: "leg" } },
    shotResult: { distance: 20, direction: { angleDeg: -20, region: "Mid-on", side: "leg" }, path: [{ x: -1, z: 2 }] },
    track: { bowl: { path: [] }, shot: { angleDeg: -20, path: [] } },
  };
  const b = applyShotDirection(tracked, { angleDeg: 20, distanceM: 30 });
  assert.equal(b.angles.bat.shotDeg, 20);
  assert.equal(b.angles.bat.shotSide, "off");
  assert.equal(b.shotResult.direction.region, "Mid-off");
  assert.equal(b.shotResult.path, undefined);
  assert.equal(b.track.shot, undefined, "3D rebuilds the shot from the new angle");
  assert.ok(b.track.bowl, "the delivery is kept");
});

test("runs set by hand, wickets and extras keep their runs", () => {
  assert.equal(applyShotDirection({ ...dotBall, runs: 4, runsCorrected: true }, { angleDeg: 0, distanceM: 10 }).runs, 4);
  assert.equal(applyShotDirection({ ...dotBall, runs: -1 }, { angleDeg: 0, distanceM: 80, type: "high" }).runs, -1);
});

test("a big hit over the rope is a six", () => {
  const b = applyShotDirection(dotBall, { angleDeg: -30, distanceM: 80, type: "high" }, { ropeM: 65 });
  assert.equal(b.runs, 6);
});
