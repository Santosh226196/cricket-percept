import test from "node:test";
import assert from "node:assert/strict";
import { boundaryDistance, wagonShots, wagonSummary, STUB_M } from "../src/lib/wagon3d.js";
import { PITCH_M } from "../src/lib/cricketMath.js";

const dist = (p) => Math.hypot(p.x, p.z);

test("boundary is further straight down the ground than square (centred on the pitch)", () => {
  assert.ok(boundaryDistance(0, 65) > boundaryDistance(90, 65));
  assert.ok(Math.abs(boundaryDistance(90, 65) - 65) < 0.5);
  assert.ok(Math.abs(boundaryDistance(0, 65) - (Math.hypot(65, PITCH_M / 2) + PITCH_M / 2)) < 1e-6);
});

test("a measured carry equal to the rope distance lands on the drawn rope", () => {
  for (const deg of [0, 35, -70, 120]) {
    const [s] = wagonShots([{ id: 1, angleDeg: deg, carry: 65, runs: 6, contact: true }], { ropeM: 65 });
    assert.ok(Math.abs(dist(s.land) - boundaryDistance(deg, 65)) < 0.05, `${deg}°`);
  }
});

test("a compacted stored shot still draws at its measured carry", () => {
  const [s] = wagonShots([{ id: 7, runs: 2, contact: true,
    track: { shot: { angleDeg: -35, distance: 28 } } }], { ropeM: 65 });
  assert.equal(s.angle, -35);
  assert.equal(s.carryKnown, true);
  assert.equal(s.carry, 28);
  assert.ok(dist(s.land) > STUB_M);
});

test("no angle, no contact: nothing drawn", () => {
  const out = wagonShots([
    { id: 1, carry: 30, runs: 2 },
    { id: 2, angleDeg: 20, carry: 30, runs: 0, contact: false },
    { id: 3, angleDeg: 20, shot: "NO CONTACT" },
  ]);
  assert.equal(out.length, 0);
});

test("no measured carry: a short direction stub, no landing, no height", () => {
  const [s] = wagonShots([{ id: 1, angleDeg: 40, runs: 1, contact: true }]);
  assert.equal(s.carryKnown, false);
  assert.equal(s.land, null);
  assert.equal(s.heightKnown, false);
  assert.ok(dist(s.end) <= STUB_M + 1e-6);
});

test("off side is screen-left for a right-hander and screen-right for a left-hander", () => {
  const [r] = wagonShots([{ id: 1, angleDeg: 45, carry: 30, runs: 2, contact: true }], { hand: "right" });
  const [l] = wagonShots([{ id: 1, angleDeg: 45, carry: 30, runs: 2, contact: true }], { hand: "left" });
  assert.ok(r.land.x < 0 && l.land.x > 0);
});

test("height comes from the tracked flight only; a ground shot stays low", () => {
  const path = [{ x: 0, y: 1, z: 1 }, { x: 5, y: 9, z: 20 }, { x: 10, y: 0.04, z: 40 }];
  const [air] = wagonShots([{ id: 1, angleDeg: 10, carry: 45, runs: 4, contact: true, track: { shot: { path } } }]);
  const [ground] = wagonShots([{ id: 2, angleDeg: 10, carry: 45, runs: 4, contact: true }]);
  assert.equal(air.aerial, true);
  assert.ok(Math.abs(Math.max(...air.points.map((p) => p.y)) - 9) < 0.3);
  assert.equal(ground.heightKnown, false);
  assert.ok(Math.max(...ground.points.slice(10).map((p) => p.y)) < 0.1);
});

test("a four that carried short of the rope rolls to the rope; summary counts sides", () => {
  const shots = wagonShots([
    { id: 1, angleDeg: 45, carry: 30, runs: 4, contact: true },
    { id: 2, angleDeg: -60, carry: 20, runs: 1, contact: true },
  ], { ropeM: 65 });
  assert.ok(shots[0].rollTo && Math.abs(dist(shots[0].rollTo) - (boundaryDistance(45, 65) - 0.4)) < 0.05);
  assert.equal(shots[1].rollTo, null);
  const s = wagonSummary(shots);
  assert.equal(s.runs, 5); assert.equal(s.off, 4); assert.equal(s.leg, 1); assert.equal(s.fours, 1);
});

test("runs by area cover every angle once", async () => {
  const { zoneRuns } = await import("../src/lib/wagon3d.js");
  const shots = Array.from({ length: 72 }, (_, i) => ({ angle: i * 5 - 180, runs: i % 5 ? 1 : -1 }));
  const areas = zoneRuns(shots);
  assert.equal(areas.reduce((s, z) => s + z.shots, 0), 72);
  assert.equal(areas.reduce((s, z) => s + z.runs, 0), shots.filter((s) => s.runs > 0).length);
  assert.equal(zoneRuns([{ angle: 45, runs: 4 }]).find((z) => z.name === "Cover").runs, 4);
});
