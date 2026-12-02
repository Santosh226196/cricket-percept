import test from "node:test";
import assert from "node:assert/strict";
import {
  batterPower, bowlReport, findBounce, lengthZone, lineZone, regionForAngle, shotDirection, trackToWorld,
} from "../src/lib/pitch.js";

const G = 9.81;
const sample = (fn, n = 80, dt = 1 / 120) =>
  Array.from({ length: n }, (_, i) => ({ t: i * dt, ...fn(i * dt) }));

test("length and line zones", () => {
  assert.equal(lengthZone(0.8).key, "yorker");
  assert.equal(lengthZone(2.5).label, "Full length");
  assert.equal(lengthZone(6).label, "Good length");
  assert.equal(lengthZone(10).label, "Short ball");
  assert.equal(lengthZone(16).label, "Bouncer");
  assert.equal(lineZone(0.5).label, "Just outside off");
  assert.equal(lineZone(-0.5).label, "Just outside leg");
  assert.equal(lineZone(-1.5).label, "Well down leg");
});

test("bounce is projected when the clip ends before ground contact", () => {
  const points = sample((t) => ({
    x: 0.9 - 0.6 * t,
    y: 2 - 0.5 * G * t * t,
    z: 20.12 - 28 * t,
  }), 66);                                        // 0.55 s of a 0.63 s flight
  const bounce = findBounce(points);
  assert.ok(bounce);
  assert.equal(bounce.method, "projected");
  assert.ok(Math.abs(bounce.z - 2.4) < 0.3, `bounce z was ${bounce.z}`);
  const report = bowlReport(points, { hand: "right" });
  assert.equal(report.length.label, "Full length");
  assert.equal(report.direction.kind, "in");
  assert.equal(report.line.side, "off");
});

test("bounce is read directly when it is visible", () => {
  const points = sample((t) => {
    const ground = 2 - 0.5 * G * t * t;
    const bounceAt = 0.633;
    return {
      x: 0.5,
      y: t < bounceAt ? Math.max(0.0357, ground) : 0.0357 + (t - bounceAt) * 5,
      z: 20.12 - 28 * t,
    };
  }, 85);
  const report = bowlReport(points);
  assert.ok(report);
  assert.equal(report.bounce.method, "observed");
  assert.equal(report.length.label, "Full length");
});

test("shot direction is handedness-relative", () => {
  assert.equal(regionForAngle(0), "Straight");
  assert.equal(regionForAngle(45), "Cover / extra cover");
  assert.equal(regionForAngle(-45), "Square leg");
  assert.equal(shotDirection({ vx: 20, vz: 20 }, "right").side, "off");
  assert.equal(shotDirection({ vx: -20, vz: 20 }, "left").side, "off");
  assert.equal(shotDirection({ vx: 20, vz: 20 }, "left").side, "leg");
});

test("batter power rises with a harder, longer, cleaner hit", () => {
  const base = { distance: 95, exitKmh: 135, launchAngle: 30, rms: 0.1, label: "SIX" };
  const good = batterPower(base);
  const soft = batterPower({ ...base, distance: 25, exitKmh: 60, launchAngle: 62, rms: 1 });
  assert.ok(good.score > soft.score, `${good.score} should beat ${soft.score}`);
  assert.equal(good.label, "Explosive");
  assert.equal(good.components.length, 4);
  assert.equal(good.components.reduce((a, c) => a + c.weight, 0), 100);
  assert.ok(good.quality.score > soft.quality.score);
  assert.equal(batterPower(null), null);
});

test("pixel track converts to finite world points", () => {
  const pts = sample((t) => ({ u: 300 + t * 150, v: 400 - t * 30, d: 12 }), 30, 1 / 60);
  const cam = { f: 1000, cx: 360, cy: 640, height: 1.6, tiltDeg: 5, z0: 24.12, facing: -1 };
  const world = trackToWorld(pts, cam);
  assert.equal(world.length, pts.length);
  assert.ok(world.every((p) => Number.isFinite(p.x) && Number.isFinite(p.z)));
});
