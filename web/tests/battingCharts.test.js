import test from "node:test";
import assert from "node:assert/strict";
import {
  batSpeed, batSpeedSeries, beehive, classifyShot, flightStats, flightViewM, pitchMap,
  carryOf, shotAngleOf, shotFlights, shotMix, swingGeometry, wagonSpokes,
} from "../src/lib/battingCharts.js";

const shot = (angleDeg, o = {}) => ({
  id: o.id ?? angleDeg, angleDeg, shot: "x", carry: o.carry ?? 30, speed: o.speed ?? 90, runs: o.runs ?? 1,
  lengthM: o.lengthM ?? 6, angles: { bat: { launchDeg: o.launch ?? 8, contactHeightM: o.h ?? 0.6, maxHeightM: o.peak, contactXr: 0.1 } },
  ...o.extra,
});

test("shot types follow direction, length and launch", () => {
  assert.equal(classifyShot(shot(40)).label, "Cover drive");
  assert.equal(classifyShot(shot(3)).label, "Straight drive");
  assert.equal(classifyShot(shot(-60, { lengthM: 10, h: 1.2 })).label, "Pull shot");
  assert.equal(classifyShot(shot(75, { lengthM: 10 })).label, "Cut shot");
  assert.equal(classifyShot(shot(-45)).label, "Flick");
  assert.equal(classifyShot(shot(10, { launch: 35, carry: 70 })).label, "Lofted shot");
  assert.equal(classifyShot(shot(5, { carry: 4, speed: 25, launch: 2 })).label, "Defensive");
  assert.equal(classifyShot({ shot: "NO CONTACT", angleDeg: null }), null);
});

test("shot mix counts in fixed order", () => {
  const m = shotMix([shot(40), shot(45), shot(3), { shot: "NO CONTACT" }]);
  assert.equal(m.total, 3);
  assert.deepEqual(m.rows.map((r) => [r.label, r.count]), [["Cover drive", 2], ["Straight drive", 1]]);
});

test("bat speed: collision estimate from exit speed first, tracked swing without one", () => {
  assert.deepEqual(batSpeed(shot(0, { speed: 0, extra: { batterMove: { batKmh: 98, src: "bat model" } } })), { kmh: 98, src: "tracked" });
  assert.equal(batSpeed(shot(0, { speed: 120, extra: { batterMove: { batKmh: 30, src: "bat model" } } })).src, "exit speed");
  assert.deepEqual(batSpeed(shot(0, { speed: 0, extra: { batterMove: { batKmh: 60, src: "motion" } } })), { kmh: 60, src: "tracked" });
  // exit 120, pace 130: (120 - 26) / 1.2 = 78
  assert.deepEqual(batSpeed(shot(0, { speed: 120, extra: { pace: { kmh: 130, trusted: true } } })), { kmh: 78, src: "exit + pace" });
  assert.equal(batSpeed({ shot: "NO CONTACT" }), null);
  const s = batSpeedSeries([shot(0, { speed: 120 }), shot(1, { speed: 140 })]);
  assert.equal(s.points.length, 2);
  assert.equal(s.max, Math.round((140 - 20) / 1.2));
});

test("swing geometry: angles from the hands at the centre of the arc", () => {
  // Mid-bat on a 0.5 m arc around the hands at 1.0 m: from 150° (60° above
  // horizontal, behind) down to 10° in front of vertical at the hit.
  const angles = [150, 135, 115, 90, 60, 35, 10];
  const swing = angles.map((deg, i) => {
    const a = (deg * Math.PI) / 180, h = deg > 0 ? -0.5 * Math.sin(a) : 0;
    return { t: i * 0.05, x: 0, z: i === angles.length - 1 ? 0.5 * Math.sin(a) : h, y: 1.0 - 0.5 * Math.cos(a) };
  });
  const g = swingGeometry({ contactT: 0.3, batterMove: { swing, atContact: { x: 0, z: 0 } } });
  assert.ok(g);
  assert.ok(Math.abs(g.backliftDeg - 60) <= 3, `backlift ${g.backliftDeg}`);
  assert.ok(Math.abs(g.impactDeg - 10) <= 3, `impact ${g.impactDeg}`);
  assert.equal(g.durationMs, 300);
  assert.ok(g.impact.h > g.top.h, "hit is forward of the backlift");
  assert.equal(swingGeometry({ batterMove: { swing: [] } }), null);
});

test("beehive marks connected and missed balls", () => {
  const missed = { id: 1, shot: "NO CONTACT", angles: { bowl: { crease: { xr: 0.3, y: 0.5 } } } };
  const hit = shot(20, { id: 2 });
  const pts = beehive([missed, hit]);
  assert.deepEqual(pts.map((p) => [p.id, p.connected]).sort(), [[1, false], [2, true]]);
});

test("stored shots keep their angle and carry for the wagon wheel", () => {
  const stored = { id: 9, shot: "Cover drive", runs: 1, carry: null,
    track: { shot: { angleDeg: 42, distance: 24 } }, shotResult: { direction: { angleDeg: 42 }, distance: 24 } };
  assert.equal(shotAngleOf(stored), 42);
  assert.equal(carryOf(stored), 24);
  const sp = wagonSpokes([stored], 65);
  assert.equal(sp.length, 1);
  assert.equal(sp[0].angleDeg, 42);
  assert.equal(sp[0].carry, 24);
});

test("a gated shot keeps its direction but not the raw flight carry", () => {
  // IMG_3342: the gate withdrew carry after a 4-point track, but the raw flight
  // still held a 23 m estimate. Charts and the wagon must not re-read it.
  const gated = {
    id: 10, shot: "Straight drive", runs: 0, carry: null,
    carryUnavailableReason: "Track too short for speed/carry",
    angles: { bat: { carryUnavailable: true } },
    track: { shot: { angleDeg: 0, distance: 23.2, carryUnavailable: true } },
    shotResult: { direction: { angleDeg: 0 }, distance: 23.2 },
  };
  assert.equal(shotAngleOf(gated), 0);
  assert.equal(carryOf(gated), null);
  // No landing point is drawn from the raw 23 m estimate.
  assert.equal(shotFlights([gated]).length, 0);
});

test("pitch map, wagon spokes and flights", () => {
  const d = [{ id: 1, bounce: { xr: 0.2 }, lengthM: 5, runs: 6 }, { id: 2, lengthM: 5, runs: 0 }];
  assert.deepEqual(pitchMap(d).map((p) => [p.id, p.kind]), [[1, "six"]]);
  const sp = wagonSpokes([shot(30, { runs: 4, carry: 20 }), shot(-30, { runs: 1, carry: 26 }), shot(0, { runs: 0 })], 65);
  assert.equal(sp.length, 2);
  assert.equal(sp[0].reach, 1);
  assert.ok(Math.abs(sp[1].reach - 0.4) < 1e-9);
  const f = shotFlights([shot(0, { carry: 60, peak: 18 }), shot(90, { carry: 20, launch: 45 })]);
  assert.ok(Math.abs(f[1].x - 20) < 1e-9 && Math.abs(f[1].peak - 5) < 1e-9);
  assert.equal(flightStats(f).longest.carry, 60);
});

test("bat speed comes from the ball off the bat, never from the bowler's speed", () => {
  const both = { side: "both", contact: true, angleDeg: 40, speed: 80 };
  assert.equal(batSpeed(both), null, "no exit speed, no bat speed");
  assert.deepEqual(batSpeed({ ...both, exitSpeed: 100 }), { kmh: 70, src: "exit + pace" });
});

test("short hits are shown closer in, long ones against the rope", () => {
  assert.equal(flightViewM([{ carry: 18 }, { carry: 12 }], 65), 25);
  assert.equal(flightViewM([{ carry: 60 }], 65), 65);
});
