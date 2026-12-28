import test from "node:test";
import assert from "node:assert/strict";
import {
  batterPower, bowlReport, findBounce, lengthZone, lineZone, regionForAngle, shotDirection, trackToWorld,
  validateBowl, validateShot, findContact,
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
  assert.equal(report.direction.kind, "straight", "angled across the pitch in a straight line is not swing");
  assert.equal(report.line.side, "off");
});

test("swing is the bend in the flight, on top of the angle it was bowled at", () => {
  const kind = (bend, hand) => bowlReport(sample((t) => ({ x: 0.5 - 0.6 * t + bend * t * t, y: 2 - 0.5 * G * t * t, z: 20.12 - 28 * t }), 66), { hand }).direction;
  assert.equal(kind(-1.2, "right").kind, "in"); assert.equal(kind(-1.2, "left").kind, "out");
  assert.ok(Math.abs(kind(1.2, "right").cm - 48) < 6, `${kind(1.2, "right").cm} cm`);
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

test("bounce is the first valley, not a lower shot landing later", () => {
  // Release → bounce at z≈5 → bat → shot → landing lower than the pitch.
  const pts = [];
  for (let i = 0; i < 180; i++) {
    const t = i / 120;
    let y, z;
    if (t < 0.62) {                       // delivery descent to the bounce
      y = Math.max(0.036, 2 - 0.5 * G * t * t);
      z = 20.12 - 24 * t;
    } else if (t < 1.0) {                 // shot launch
      const s = t - 0.62;
      y = 0.036 + 9 * s - 0.5 * G * s * s;
      z = 5 + 22 * s;
    } else {                              // shot landing, dips below the bounce
      const s = t - 1.0;
      y = Math.max(0.02, 2.5 - 0.5 * G * s * s);
      z = 13.5 + 20 * s;
    }
    pts.push({ t, x: 0.4, y, z });
  }
  const b = findBounce(pts);
  assert.ok(b);
  assert.equal(b.method, "observed");
  assert.ok(Math.abs(b.z - 5) < 1.5, `bounce z was ${b.z}`);
});

test("shot direction is handedness-relative", () => {
  assert.equal(regionForAngle(0), "Straight");
  assert.equal(regionForAngle(45), "Cover / extra cover");
  assert.equal(regionForAngle(-45), "Mid-wicket");
  assert.equal(regionForAngle(-75), "Square leg");
  assert.equal(regionForAngle(-20), "Mid-on");
  assert.equal(regionForAngle(-120), "Fine leg");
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

test("a real delivery passes the delivery gate", () => {
  const points = sample((t) => ({
    x: 0.9 - 0.6 * t,
    y: 2 - 0.5 * G * t * t,
    z: 20.12 - 28 * t,
  }), 66);
  const report = bowlReport(points);
  const check = validateBowl(report, points);
  assert.equal(check.ok, true, check.reason);
});

test("a static or sideways track is rejected as no delivery", () => {
  const points = sample((t) => ({ x: 0.2, y: 1.6 - t * 2, z: 10 }), 40);
  const report = bowlReport(points);
  const check = validateBowl(report, points);
  assert.equal(check.ok, false);
  assert.match(check.reason, /travel/i);
});

test("a short motion clip is rejected as no delivery", () => {
  const points = sample((t) => ({ x: 0, y: 1.8, z: 20 - 20 * t }), 5);
  const report = bowlReport(points);
  assert.equal(validateBowl(report, points).ok, false);
});

test("shot validation rejects an unreal or noisy trajectory", () => {
  const good = { distance: 62, exitKmh: 120, launchAngle: 24, rms: 0.4 };
  assert.equal(validateShot(good).ok, true);
  assert.equal(validateShot(null).ok, false);
  assert.equal(validateShot({ ...good, distance: 0.4 }).ok, false);
  assert.equal(validateShot({ ...good, exitKmh: 240 }).ok, false);
  assert.equal(validateShot({ ...good, rms: 9 }).ok, false);
});

test("bat contact is the low point before a rising shot", () => {
  const rising = [1, .8, .6, .4, .3, .45, .7, 1.1, 1.4, 1.6]
    .map((y, i) => ({ t: i / 60, x: i * .1, y, z: i * .3 }));
  assert.equal(findContact(rising), 4);
  const flat = rising.map((p, i) => ({ ...p, y: i / 10 }));
  assert.equal(findContact(flat), 0);          // clip may start at contact
});

test("bat contact is found after a bounce even when the ball is struck low", () => {
  // Descend to the bounce, skid low, then launch off the bat. The old detector
  // skipped every y < 0.12 point and therefore rejected this exact shot.
  const ys = [1.8, 1.4, .9, .45, .15, .05, .12, .2, .16, .1, .08, .35, .8, 1.3, 1.8];
  const points = ys.map((y, i) => ({ t: i / 60, x: .05 * i, y, z: 14 - i * .6 }));
  const bounceT = points[5].t;                    // the bounce, not the bat
  const contact = findContact(points, { bounceT });
  assert.equal(contact, 10, "contact is the last low frame before the launch");
});

test("a measured batter contact is used when the shot has no sharp turn", () => {
  const ys = [1.8, 1.4, 1.0, .5, .12, .05, .11, .10, .09, .08, .07, .06];
  const points = ys.map((y, i) => ({ t: i / 60, x: .05 * i, y, z: 14 - i * .6 }));
  const bounceT = points[5].t;
  assert.equal(findContact(points, { bounceT }), null, "a checked ball leaves no geometric turn");
  assert.equal(findContact(points, { bounceT, contactT: points[9].t }), 9);
  assert.equal(findContact(points, { bounceT, contactT: points[5].t }), null, "the bounce is still rejected");
  assert.equal(findContact(points, { bounceT, contactT: points[9].t, noContact: true }), null,
    "a measured no-contact verdict outranks a pixel-path kink");
});

test("a ball that only bounces is not mistaken for a shot", () => {
  const ys = [1.8, 1.5, 1.0, .5, .12, .05, .1, .18, .3, .45, .6, .72];
  const points = ys.map((y, i) => ({ t: i / 60, x: 0, y, z: 16 - i * .7 }));
  assert.equal(findContact(points, { bounceT: points[5].t }), null);
});
